"""EASE (Embarrassingly Shallow Autoencoders) collaborative filtering recommender."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id, resolve_csr_matrix

# Two dense (n_items, n_items) f64 buffers are briefly live during Cholesky solve.
_EASE_DEFAULT_MAX_MEMORY_GB = 8.0
_PEAK_BYTES_PER_SQ_ITEM = 16.0


def _estimate_peak_bytes(n_items: int) -> float:
    return _PEAK_BYTES_PER_SQ_ITEM * float(n_items) ** 2


class EASE(ImplicitRecommender):
    """Embarrassingly Shallow Autoencoders for Sparse Data (EASE).

    An implicit collaborative filtering algorithm that computes a closed-form
    item-item similarity matrix by solving a ridge regression problem. EASE
    often achieves state-of-the-art recommendation quality and very fast
    inference, particularly on datasets with strong item-item correlations.

    Parameters
    ----------
    regularization : float
        L2 regularization weight (lambda). Higher values encourage smaller weights
        and reduce overfitting. Default is 500.0.
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        regularization: float = 500.0,
        verbose: int = 0,
        use_cuda: bool | None = None,
        *,
        diag_max: float | None = None,
        delta: float = 0.0,
        **kwargs: Any,
    ) -> None:
        resolved = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.regularization = float(regularization)
        self.diag_max = float(diag_max) if diag_max is not None else None
        self.delta = float(delta)
        self.verbose = verbose

        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved)
        self.item_weights: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return f"EASE(regularization={self.regularization}, diag_max={self.diag_max}, delta={self.delta})"

    def _ensure_fitted(self) -> None:
        if self.item_weights is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")

    def fit(
        self,
        interactions: Any = None,
        max_memory_gb: float = _EASE_DEFAULT_MAX_MEMORY_GB,
        content_prior: Any = None,
        delta: float | None = None,
    ) -> EASE:
        """Fit the model to the user-item interaction matrix (Rust-accelerated).

        Parameters
        ----------
        interactions : sparse matrix or numpy array, optional
            If None, uses the matrix prepared by ``from_transactions()``.
        max_memory_gb : float
            Safety cap on the estimated *peak transient* memory (GiB) EASE
            will need during the Cholesky solve, checked before any large
            allocation happens. EASE is inherently O(n_items^2) in memory:
            estimated peak bytes ~= 16 * n_items**2 (two dense
            n_items x n_items f64 matrices briefly alive at once inside the
            Rust solver). The default of 8 GiB caps this at ~22,000 items,
            which is safe on a typical dev machine and covers most
            catalogs. Raise this explicitly (e.g. to ~40 GiB) if you have a
            larger machine and truly need to fit EASE on a bigger catalog
            (the real 46,560-item production catalog needs ~32 GiB); on
            catalogs of that size, consider ItemKNN or ALS instead, which
            don't require a dense n_items^2 matrix.
        """
        import numpy as np

        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(self, interactions)
        est_gib = _estimate_peak_bytes(n_items) / (1024**3)
        if est_gib > max_memory_gb:
            raise MemoryError(
                f"EASE.fit() refused to start: {n_items} items would need an estimated "
                f"{est_gib:.1f} GiB of peak memory for the dense n_items x n_items "
                f"Gram matrix and Cholesky solve, which exceeds the max_memory_gb="
                f"{max_memory_gb:.1f} safety cap. EASE is O(n_items^2) in memory, so this "
                "only gets worse with more items. Options: (1) reduce the item catalog "
                "(e.g. drop long-tail items), (2) use ItemKNN or ALS instead, which scale "
                "far better with item count, or (3) if you have enough RAM and really need "
                "EASE at this size, pass a larger max_memory_gb explicitly to opt in."
            )

        if self.verbose:
            print(f"EASE fitting {n_items} items via Rust (Cholesky)...")

        eff_delta = float(self.delta if delta is None else delta)
        prior_arr = np.ascontiguousarray(content_prior, dtype=np.float32) if content_prior is not None else None
        self.item_weights = _rust.ease_fit(
            indptr,
            indices,
            data,
            n_items,
            float(self.regularization),
            self.diag_max,
            prior_arr,
            eff_delta,
        )
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True
        if self.verbose:
            print("EASE fit complete.")
        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user. Set exclude_seen=False to include already-seen items."""
        import numpy as np

        self._ensure_fitted()
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        k = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if k == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_sparse_dense_matmul

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                from .._internal._validation import top_n_finite

                backend, lib = gpu
                lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
                u_ix = self._fit_indices[lo:hi]
                u_dt = self._fit_data[lo:hi]
                scores = gpu_sparse_dense_matmul(
                    u_dt,
                    u_ix,
                    np.array([0, len(u_ix)], dtype=np.int64),
                    (1, self._n_items),
                    self.item_weights,
                    backend,
                    lib,
                ).ravel()
                if exclude_seen:
                    scores[u_ix] = -np.inf
                if mask is not None:
                    scores[~mask] = -np.inf
                return top_n_finite(scores, k, index_dtype=np.int32)

        ids, scores = _rust.ease_recommend_items(
            self.item_weights,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            uid,
            k,
            self._fit_indptr if exclude_seen else None,
            self._fit_indices if exclude_seen else None,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Score an explicit list of candidate item IDs directly via ``item_weights``.

        Parameters
        ----------
        user_id : int
            Zero-based user index.
        candidate_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.

        Returns
        -------
        np.ndarray of float32
            Predicted scores aligned 1:1 with ``candidate_ids``.
        """
        import numpy as np

        self._ensure_fitted()
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
        if lo == hi:
            return np.zeros(cids.size, dtype=np.float32)
        return np.asarray(
            self._fit_data[lo:hi] @ self.item_weights[self._fit_indices[lo:hi]][:, cids], dtype=np.float32
        )

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items from an ad-hoc item basket or weighted history.

        Parameters
        ----------
        items : Sequence[int] or np.ndarray
            Internal item indices representing the seed basket or history.
        n : int, default=10
            Number of recommendations to return.
        exclude_seen : bool, default=True
            Whether to exclude seed ``items`` from results.
        weights : Sequence[float] or np.ndarray, optional
            Optional finite per-item weights aligned with ``items``.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted by descending score with
            ascending item-ID tie breaking.
        """
        import numpy as np

        from .._internal._validation import top_n_finite

        self._ensure_fitted()
        k = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        ids_in, ws_in = self._canonicalize_item_weights(items, weights)
        if k == 0 or ids_in.size == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        scores = np.asarray(ws_in @ self.item_weights[ids_in], dtype=np.float32).copy()
        if exclude_seen:
            scores[ids_in] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, k, index_dtype=np.int32)

    def explain(
        self,
        user_or_items: Any,
        item_id: int,
        *,
        top_k: int = 5,
        weights: Any | None = None,
    ) -> Any:
        """Explain a predicted item score as additive history-item contributions.

        Parameters
        ----------
        user_or_items : int or Sequence[int] or np.ndarray
            Internal user index, or an ad-hoc sequence of seed item indices.
        item_id : int
            Target internal item index to explain.
        top_k : int, default=5
            Maximum number of contributing history items to return.
        weights : Sequence[float] or np.ndarray, optional
            Optional per-item weights when ``user_or_items`` is a sequence of items.

        Returns
        -------
        ScoreExplanation
            Exact additive score attribution over dense EASE weights.
        """
        import numpy as np

        from .graph_prior import _score_explanation_from_rust

        self._ensure_fitted()
        iid = ensure_scalar_id(item_id, self._n_items, "item_id", bad_type=ValueError)
        k = ensure_nonneg_int(top_k, "top_k")

        if isinstance(user_or_items, (int, np.integer)) and not isinstance(user_or_items, (bool, np.bool_)):
            if weights is not None:
                raise ValueError("weights cannot be provided when explaining by user_id.")
            uid = ensure_scalar_id(user_or_items, self._n_users, "user_id", bad_type=ValueError)
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            hist_ids = np.ascontiguousarray(self._fit_indices[lo:hi], dtype=np.int32)
            hist_ws = np.ascontiguousarray(self._fit_data[lo:hi], dtype=np.float32)
        else:
            hist_ids, hist_ws = self._canonicalize_item_weights(user_or_items, weights)

        raw = _rust.explain_dense_ease_score(
            np.ascontiguousarray(self.item_weights.ravel(), dtype=np.float32),
            int(self._n_items),
            hist_ids,
            hist_ws,
            iid,
            top_k=k,
            bias=0.0,
            sort_by_abs=True,
        )
        return _score_explanation_from_rust(raw, iid, item_labels=self._item_labels)

    @property
    def item_factors(self) -> Any:
        """Item factor matrix (n_items, n_items)."""
        self._ensure_fitted()
        return self.item_weights
