"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl

from .. import _rusket as _rust
from .._internal._type_utils import to_python_scalar
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int


class LightGCN(ImplicitRecommender):
    """LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

    A state-of-the-art collaborative filtering model that propagates embeddings
    over the user–item bipartite graph without non-linear transformations.

    Typical training time on ml-100k: < 0.5s/epoch.

    Parameters
    ----------
    factors : int
        Embedding dimensionality (latent factors).
    k_layers : int
        Number of graph-propagation layers (1–4).
    learning_rate : float
        Adam learning rate.
    lambda\\_ : float
        L2 regularization coefficient.
    iterations : int
        Number of training epochs.
    seed : int or None
        Seed for reproducible training.
    verbose : int
        Print training progress.
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    _external_id_recommend: bool = True

    def __init__(
        self,
        factors: int = 64,
        k_layers: int = 3,
        learning_rate: float = 1e-3,
        lambda_: float = 1e-4,
        ssl_ratio: float = 0.0,
        ssl_temp: float = 0.2,
        ssl_weight: float = 0.1,
        iterations: int = 20,
        seed: int | None = None,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.factors = factors
        self.k_layers = k_layers
        self.learning_rate = learning_rate
        self.lambda_ = lambda_
        self.ssl_ratio = ssl_ratio
        self.ssl_temp = ssl_temp
        self.ssl_weight = ssl_weight
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose

        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved)
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._user_map: dict[Any, int] = {}
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: dict[int, Any] = {}
        self._fit_indptr: np.ndarray | None = None
        self._fit_indices: np.ndarray | None = None
        self._n_users: int = 0
        self._n_items: int = 0
        self.fitted: bool = False
        self._pending_df: Any = None
        self._pending_user_col: str | None = None
        self._pending_item_col: str | None = None

    def __repr__(self) -> str:
        return (
            f"LightGCN(factors={self.factors}, k_layers={self.k_layers}, "
            f"learning_rate={self.learning_rate}, iterations={self.iterations})"
        )

    @classmethod
    def from_transactions(
        cls,
        data: pd.DataFrame | pl.DataFrame | Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> LightGCN:
        """Initialize the LightGCN model from a long-format DataFrame.

        Prepares the data but does **not** fit the model.
        Call ``.fit()`` explicitly to train.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing user IDs and item IDs.
        transaction_col : str, optional
            Column name identifying the user ID (aliases ``user_col``).
        item_col : str, optional
            Column name identifying the item ID.
        verbose : int, default=0
            Verbosity level.
        **kwargs
            Model hyperparameters (e.g., ``factors``, ``k_layers``).

        Returns
        -------
        LightGCN
            The configured (unfitted) model.
        """
        user_col = kwargs.pop("user_col", transaction_col)
        kwargs.pop("rating_col", None)
        inst = cls(verbose=verbose, **kwargs)
        inst._prepare_transactions(data, user_col, item_col)
        return inst

    def fit(self, interactions: Any = None) -> LightGCN:
        """Fit the model to a user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse.csr_matrix or numpy.ndarray, optional
            A sparse or dense user-item interaction matrix.
            If None, uses data prepared by ``from_transactions()``.

        Returns
        -------
        LightGCN
            The fitted model.
        """
        import numpy as np
        import scipy.sparse as sp

        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        pending = getattr(self, "_pending_df", None)
        if interactions is None and pending is not None:
            self._fit_from_df(pending, self._pending_user_col, self._pending_item_col)
            self._pending_df = None
            return self

        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        if sp.issparse(interactions):
            csr = sp.csr_matrix(interactions, dtype=np.float32)
        elif isinstance(interactions, np.ndarray):
            csr = sp.csr_matrix(interactions.astype(np.float32))
        else:
            raise TypeError(f"Expected scipy sparse matrix or numpy array, got {type(interactions)}")

        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        assert csr.shape is not None
        n_users, n_items = int(csr.shape[0]), int(csr.shape[1])

        iu = csr.T.tocsr()
        iu.sort_indices()
        u_ip = csr.indptr.astype(np.int64)
        u_ix = csr.indices.astype(np.int32)
        i_ip = iu.indptr.astype(np.int64)
        i_ix = iu.indices.astype(np.int32)
        seed_val = int(self.seed) if self.seed is not None else int(np.random.randint(1 << 31))

        eu, ei = _rust.lightgcn_fit(
            u_ip,
            u_ix,
            i_ip,
            i_ix,
            n_users,
            n_items,
            self.factors,
            self.k_layers,
            float(self.learning_rate),
            float(self.lambda_),
            float(self.ssl_ratio),
            float(self.ssl_temp),
            float(self.ssl_weight),
            self.iterations,
            seed_val,
            bool(self.verbose),
        )
        self._user_factors = np.asarray(eu, dtype=np.float32)
        self._item_factors = np.asarray(ei, dtype=np.float32)
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = u_ip
        self._fit_indices = u_ix

        if not self._user_map:
            if self._user_labels is not None and len(self._user_labels) == n_users:
                self._user_map = {to_python_scalar(u): i for i, u in enumerate(self._user_labels)}
            else:
                self._user_map = {i: i for i in range(n_users)}
        if not self._rev_item_map:
            if self._item_labels is not None and len(self._item_labels) == n_items:
                self._item_map = {to_python_scalar(it): i for i, it in enumerate(self._item_labels)}
                self._rev_item_map = {i: to_python_scalar(it) for i, it in enumerate(self._item_labels)}
            else:
                self._item_map = {i: i for i in range(n_items)}
                self._rev_item_map = {i: i for i in range(n_items)}

        self._prepared_interactions = None
        self.fitted = True
        return self

    def _fit_from_df(self, data: Any, user_col: str | None, item_col: str | None) -> None:
        """Internal: fit from a DataFrame with user/item columns."""
        import numpy as np
        import scipy.sparse as sp

        if hasattr(data, "to_pandas"):
            data = data.to_pandas()
        u_col = user_col or str(data.columns[0])
        i_col = item_col or str(data.columns[1])
        u_vals = np.asarray(data[u_col])
        i_vals = np.asarray(data[i_col])
        uniq_u = np.unique(u_vals.astype(object))
        uniq_i = np.unique(i_vals.astype(object))

        self._user_map = {u: idx for idx, u in enumerate(uniq_u)}
        self._item_map = {it: idx for idx, it in enumerate(uniq_i)}
        self._rev_item_map = {idx: it for it, idx in self._item_map.items()}

        u_idx = np.array([self._user_map[u] for u in u_vals], dtype=np.int32)
        i_idx = np.array([self._item_map[it] for it in i_vals], dtype=np.int32)
        csr = sp.csr_matrix((np.ones(len(u_idx)), (u_idx, i_idx)), shape=(len(uniq_u), len(uniq_i)))
        self.fit(csr)
        self._user_labels = [str(u) for u in uniq_u]
        self._item_labels = [str(it) for it in uniq_i]
        self.item_names = self._item_labels

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user.

        Parameters
        ----------
        user_id : int
            Original user ID (before encoding).
        n : int, default=10
            Number of recommendations.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices in ``[0, n_items)``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score with ascending
            internal item-ID tie breaking.
        """
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._user_factors is not None and self._item_factors is not None
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
        if limit == 0 or (mask is not None and not np.any(mask)):
            return empty

        uid = self._user_map.get(to_python_scalar(user_id))
        if uid is None:
            return empty

        scores: np.ndarray | None = None
        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                scores = np.asarray(
                    gpu_score_user(self._user_factors[uid], self._item_factors, backend, lib),
                    dtype=np.float32,
                ).copy()
        if scores is None:
            scores = (self._user_factors[uid] @ self._item_factors.T).astype(np.float32, copy=True)

        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            scores[self._fit_indices[lo:hi]] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf

        top_idx, top_sc = top_n_finite(scores, limit, index_dtype=np.intp)
        if top_idx.size == 0:
            return empty
        return np.array([self._rev_item_map[int(i)] for i in top_idx]), top_sc

    @property
    def user_factors(self) -> Any:
        """User factor matrix (n_users, factors)."""
        self._require_fitted()
        return self._user_factors

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, factors)."""
        self._require_fitted()
        return self._item_factors

    def _restore_lookup_maps(self) -> None:
        if not getattr(self, "_user_map", None):
            u_lbl = getattr(self, "_user_labels", None)
            self._user_map = (
                {to_python_scalar(u): i for i, u in enumerate(u_lbl)}
                if u_lbl is not None
                else {i: i for i in range(int(getattr(self, "_n_users", 0)))}
            )
        if not getattr(self, "_item_map", None):
            i_lbl = getattr(self, "_item_labels", None)
            self._item_map = (
                {to_python_scalar(it): i for i, it in enumerate(i_lbl)}
                if i_lbl is not None
                else {i: i for i in range(int(getattr(self, "_n_items", 0)))}
            )
        if not getattr(self, "_rev_item_map", None):
            self._rev_item_map = {idx: it for it, idx in self._item_map.items()}
