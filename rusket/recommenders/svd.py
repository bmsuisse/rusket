"""SVD (Funk SVD / Biased SGD Matrix Factorization) recommender."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id


def _interactions_to_svd_csr(interactions: Any) -> Any:
    import numpy as np

    try:
        import scipy.sparse as sp
    except ImportError:
        sp = None

    if sp is not None and sp.issparse(interactions):
        return sp.csr_matrix(interactions).astype(np.float32)
    if isinstance(interactions, np.ndarray):
        if sp is None:
            raise ImportError("scipy is required to convert dense arrays.")
        return sp.csr_matrix(interactions).astype(np.float32)

    from .._internal._type_utils import detect_dataframe_type

    kind = detect_dataframe_type(interactions)
    if kind == "polars" and hasattr(interactions, "columns"):
        if sp is None:
            raise ImportError("scipy is required to convert DataFrames.")
        cols = interactions.columns
        return sp.csr_matrix(
            (
                interactions[cols[2]].to_numpy().astype(np.float32),
                (
                    interactions[cols[0]].to_numpy().astype(np.int32),
                    interactions[cols[1]].to_numpy().astype(np.int32),
                ),
            )
        ).astype(np.float32)

    try:
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
    except ImportError:
        pd = None
    if pd is not None and isinstance(interactions, pd.DataFrame):
        if sp is None:
            raise ImportError("scipy is required to convert DataFrames.")
        return sp.csr_matrix(
            (
                interactions.iloc[:, 2].values.astype(np.float32),
                (
                    interactions.iloc[:, 0].values.astype(np.int32),
                    interactions.iloc[:, 1].values.astype(np.int32),
                ),
            )
        ).astype(np.float32)

    raise TypeError(f"Cannot convert {type(interactions).__name__} to CSR matrix.")


class SVD(ImplicitRecommender):
    """Funk SVD collaborative filtering model.

    Biased matrix factorization trained with SGD:
        r̂_ui = μ + b_u + b_i + p_u · q_i

    Parameters
    ----------
    factors : int
        Number of latent factors.
    learning_rate : float
        SGD learning rate.
    regularization : float
        L2 regularisation weight.
    iterations : int
        Number of SGD epochs.
    seed : int
        Random seed for reproducibility.
    verbose : int
        Verbosity level (0 = silent, 1+ = progress).
    use_cuda : bool
        If True, use CUDA acceleration (CuPy or PyTorch) for recommendation
        scoring. Falls back to CPU if no CUDA backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.005,
        regularization: float = 0.02,
        iterations: int = 20,
        seed: int = 42,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose

        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved)
        self._fitted: bool = False
        self._user_factors: Any = None
        self._item_factors: Any = None
        self._user_biases: Any = None
        self._item_biases: Any = None
        self._user_factors_flat: Any = None
        self._item_factors_flat: Any = None
        self._user_biases_f32: Any = None
        self._item_biases_f32: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._global_mean: float = 0.0
        self._interactions: Any = None

    def __repr__(self) -> str:
        return (
            f"SVD(factors={self.factors}, lr={self.learning_rate}, "
            f"reg={self.regularization}, iterations={self.iterations})"
        )

    def _seen_csr(self, exclude_seen: bool) -> tuple[Any, Any]:
        import numpy as np

        if not exclude_seen:
            return None, None
        inter = getattr(self, "_interactions", None)
        if inter is not None:
            return np.asarray(inter.indptr, dtype=np.int64), np.asarray(inter.indices, dtype=np.int32)
        ip = getattr(self, "_fit_indptr", None)
        ix = getattr(self, "_fit_indices", None)
        if ip is not None and ix is not None:
            return np.asarray(ip, dtype=np.int64), np.asarray(ix, dtype=np.int32)
        return None, None

    def fit(self, interactions: Any = None) -> SVD:
        """Fit the model to the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix, np.ndarray, pd.DataFrame, or polars DataFrame, optional
            User-item interaction matrix with explicit ratings.
            If None, uses the matrix prepared by ``from_transactions()``.

        Returns
        -------
        self
        """
        import numpy as np

        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        if self._fitted:
            raise RuntimeError("SVD model is already fitted. Create a new instance to refit.")

        csr = _interactions_to_svd_csr(interactions)
        n_users, n_items = csr.shape
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        uf, itf, ub, ib, gm = _rust.svd_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.learning_rate,
            self.regularization,
            self.iterations,
            self.seed,
            self.verbose > 0,
        )
        self._user_factors = np.asarray(uf, dtype=np.float32)
        self._item_factors = np.asarray(itf, dtype=np.float32)
        self._user_biases = np.asarray(ub, dtype=np.float32)
        self._item_biases = np.asarray(ib, dtype=np.float32)
        self._user_factors_flat = np.ascontiguousarray(self._user_factors.ravel(), dtype=np.float32)
        self._item_factors_flat = np.ascontiguousarray(self._item_factors.ravel(), dtype=np.float32)
        self._user_biases_f32 = np.ascontiguousarray(self._user_biases, dtype=np.float32)
        self._item_biases_f32 = np.ascontiguousarray(self._item_biases, dtype=np.float32)
        self._n_users = n_users
        self._n_items = n_items
        self._global_mean = gm
        self._interactions = csr
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fitted = True
        return self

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
            User index.
        n : int
            Number of items to recommend.
        exclude_seen : bool
            Whether to filter already-seen items.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (item_ids, scores)
        """
        import numpy as np

        self._require_fitted()
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        exc_ip, exc_ix = self._seen_csr(exclude_seen)
        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                from .._internal._validation import top_n_finite

                backend, lib = gpu
                scores = gpu_score_user(self._user_factors[uid], self._item_factors, backend, lib)
                scores = scores + self._global_mean + self._user_biases[uid] + self._item_biases
                if exc_ip is not None and exc_ix is not None:
                    scores[exc_ix[exc_ip[uid] : exc_ip[uid + 1]]] = -np.inf
                if mask is not None:
                    scores[~mask] = -np.inf
                return top_n_finite(scores, limit, index_dtype=np.int32)

        ids, scores = _rust.svd_recommend_items(
            self._user_factors_flat,
            self._item_factors_flat,
            self._user_biases_f32,
            self._item_biases_f32,
            self._global_mean,
            uid,
            limit,
            exc_ip,
            exc_ix,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the rating for a user-item pair.

        Parameters
        ----------
        user_id : int
            User index.
        item_id : int
            Item index.

        Returns
        -------
        float
            Predicted rating.
        """
        import numpy as np

        self._require_fitted()
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        iid = ensure_scalar_id(item_id, self._n_items, "item_id", bad_type=ValueError)
        return float(
            self._global_mean
            + self._user_biases[uid]
            + self._item_biases[iid]
            + np.dot(self._user_factors[uid], self._item_factors[iid])
        )

    def batch_recommend(
        self,
        n: int = 10,
        exclude_seen: bool = True,
        format: str = "polars",
        *,
        active_items: Any | None = None,
    ) -> Any:
        """Top-N items for all users efficiently computed in parallel.

        Parameters
        ----------
        n : int
            Number of items per user.
        exclude_seen : bool
            Whether to filter already-seen items.
        format : str
            Output format: "polars" or "pandas".
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        DataFrame
            A DataFrame with columns ``user_id``, ``item_id``, and ``score``.
        """
        import numpy as np

        from .._internal._dependencies import import_optional_dependency

        self._require_fitted()
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        exc_ip, exc_ix = self._seen_csr(exclude_seen)
        if exc_ip is None or exc_ix is None:
            exc_ip = np.zeros(self._n_users + 1, dtype=np.int64)
            exc_ix = np.empty(0, dtype=np.int32)

        if mask is None:
            u_ids, i_ids, sc = _rust.svd_recommend_all(
                self._user_factors_flat,
                self._item_factors_flat,
                self._user_biases_f32,
                self._item_biases_f32,
                self._global_mean,
                limit,
                exc_ip,
                exc_ix,
            )
            u_arr, i_arr, s_arr = np.asarray(u_ids), np.asarray(i_ids), np.asarray(sc)
        elif limit == 0 or not np.any(mask):
            u_arr = np.empty(0, dtype=np.int32)
            i_arr = np.empty(0, dtype=np.int32)
            s_arr = np.empty(0, dtype=np.float32)
        else:
            u_chunks: list[np.ndarray] = []
            i_chunks: list[np.ndarray] = []
            s_chunks: list[np.ndarray] = []
            for uid in range(self._n_users):
                r_ids, r_sc = _rust.svd_recommend_items(
                    self._user_factors_flat,
                    self._item_factors_flat,
                    self._user_biases_f32,
                    self._item_biases_f32,
                    self._global_mean,
                    uid,
                    limit,
                    exc_ip,
                    exc_ix,
                    mask,
                )
                if len(r_ids) > 0:
                    u_chunks.append(np.full(len(r_ids), uid, dtype=np.int32))
                    i_chunks.append(np.asarray(r_ids, dtype=np.int32))
                    s_chunks.append(np.asarray(r_sc, dtype=np.float32))
            if u_chunks:
                u_arr = np.concatenate(u_chunks)
                i_arr = np.concatenate(i_chunks)
                s_arr = np.concatenate(s_chunks)
            else:
                u_arr = np.empty(0, dtype=np.int32)
                i_arr = np.empty(0, dtype=np.int32)
                s_arr = np.empty(0, dtype=np.float32)

        u_lbl = getattr(self, "_user_labels", None)
        i_lbl = getattr(self, "_item_labels", None)
        has_u = u_lbl is not None and len(u_lbl) == self._n_users
        has_i = i_lbl is not None and len(i_lbl) == self._n_items

        if format == "polars":
            try:
                pl = import_optional_dependency("polars")
                df_pl = pl.DataFrame({"user_id": u_arr, "item_id": i_arr, "score": s_arr})
                if has_u and u_lbl is not None:
                    df_pl = df_pl.with_columns(pl.col("user_id").replace_strict(dict(enumerate(u_lbl))))
                if has_i and i_lbl is not None:
                    df_pl = df_pl.with_columns(pl.col("item_id").replace_strict(dict(enumerate(i_lbl))))
                return df_pl
            except ImportError:
                pass

        pd = import_optional_dependency("pandas")
        u_col: Any = np.asarray(u_lbl, dtype=object)[u_arr] if has_u and u_lbl is not None else u_arr
        i_col: Any = np.asarray(i_lbl, dtype=object)[i_arr] if has_i and i_lbl is not None else i_arr
        return pd.DataFrame({"user_id": u_col, "item_id": i_col, "score": s_arr})

    def recommend_users(self, item_id: int, n: int = 10) -> tuple[Any, Any]:
        """Top-N users for an item."""
        self._require_fitted()
        iid = ensure_scalar_id(item_id, self._n_items, "item_id", bad_type=ValueError)
        return _rust.svd_recommend_users(
            self._user_factors_flat,
            self._item_factors_flat,
            self._user_biases_f32,
            self._item_biases_f32,
            self._global_mean,
            iid,
            n,
        )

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

    @property
    def user_biases(self) -> Any:
        """User bias vector (n_users,)."""
        self._require_fitted()
        return self._user_biases

    @property
    def item_biases(self) -> Any:
        """Item bias vector (n_items,)."""
        self._require_fitted()
        return self._item_biases

    @property
    def global_mean(self) -> float:
        """Global mean rating from training data."""
        self._require_fitted()
        return self._global_mean

    @property
    def fitted(self) -> bool:
        """Whether the model has been fitted."""
        return self._fitted

    @fitted.setter
    def fitted(self, value: bool) -> None:
        self._fitted = bool(value)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
