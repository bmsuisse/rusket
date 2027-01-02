"""Non-negative Matrix Factorization (NMF) recommender."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id, resolve_csr_matrix


class NMF(ImplicitRecommender):
    """Non-negative Matrix Factorization for collaborative filtering.

    Decomposes the user-item interaction matrix **R** into two non-negative
    matrices **W** (users × factors) and **H** (factors × items) such that
    ``R ≈ W @ H``.  The multiplicative update rules guarantee non-negativity
    without a projection step.

    Parameters
    ----------
    factors : int, default=64
        Number of latent factors.
    iterations : int, default=100
        Number of multiplicative update iterations.
    regularization : float, default=0.01
        L2 regularisation penalty applied to both W and H.
    seed : int, default=42
        Random seed for initialisation.
    verbose : int, default=0
        Verbosity level.
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        iterations: int = 100,
        regularization: float = 0.01,
        seed: int = 42,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.factors = factors
        self.iterations = iterations
        self.regularization = float(regularization)
        self.seed = seed
        self.verbose = verbose

        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved)
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: np.ndarray | None = None
        self._fit_indices: np.ndarray | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return f"NMF(factors={self.factors}, iterations={self.iterations}, regularization={self.regularization})"

    def fit(self, interactions: Any = None) -> NMF:
        """Fit via multiplicative update rules (Rust-accelerated).

        Parameters
        ----------
        interactions : sparse matrix or numpy array, optional
            User-item interaction matrix.  If *None*, uses the matrix
            prepared by ``from_transactions()``.

        Returns
        -------
        NMF
            The fitted model.
        """
        import numpy as np

        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(
            self,
            interactions,
            dtype=np.float64,
            canonicalize=False,
        )
        uf, itf = _rust.nmf_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.iterations,
            self.regularization,
            self.seed,
            self.verbose > 0,
        )
        self._user_factors = uf
        self._item_factors = itf
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self.fitted = True
        if self.verbose:
            print("NMF fit complete.")
        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-N items for a user via W @ H^T.

        Parameters
        ----------
        user_id : int
            Internal user index.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude already-seen items.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score with ascending
            item-ID tie breaking.
        """
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._user_factors is not None and self._item_factors is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)

        scores: np.ndarray | None = None
        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                scores = gpu_score_user(self._user_factors[uid], self._item_factors, backend, lib)
        if scores is None:
            scores = self._user_factors[uid] @ self._item_factors.T

        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            scores[self._fit_indices[lo:hi]] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, limit, index_dtype=np.intp)

    @property
    def user_factors(self) -> np.ndarray:
        """User factor matrix (n_users, factors)."""
        self._require_fitted()
        assert self._user_factors is not None
        return self._user_factors

    @property
    def item_factors(self) -> np.ndarray:
        """Item factor matrix (n_items, factors)."""
        self._require_fitted()
        assert self._item_factors is not None
        return self._item_factors
