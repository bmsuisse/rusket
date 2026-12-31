"""SANSA (Scalable Approximations of Negative-weight Shallow Autoencoders) recommender."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender


def _validate_scalar_index(value: Any, upper: int, name: str) -> int:
    import numpy as np

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    idx = int(value)
    if idx < 0 or idx >= upper:
        raise ValueError(f"{name} {idx} is out of bounds for size {upper}.")
    return idx


def _canonicalize_basket(items: Any, weights: Any | None, n_items: int) -> tuple[Any, Any]:
    import numpy as np

    items_arr = np.asarray(items)
    if items_arr.ndim != 1:
        raise ValueError("items must be a 1-D sequence.")
    if items_arr.size == 0:
        if weights is not None:
            w_arr = np.asarray(weights)
            if w_arr.ndim != 1 or w_arr.size != 0:
                raise ValueError("weights must be a 1-D sequence with the same length as items.")
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    if items_arr.dtype == np.bool_ or not np.issubdtype(items_arr.dtype, np.integer):
        raise TypeError("items must contain integer item indices.")
    if np.any((items_arr < 0) | (items_arr >= n_items)):
        raise ValueError(f"items contain out-of-bounds indices for model with {n_items} items.")

    if weights is None:
        unique_idx = np.ascontiguousarray(np.unique(items_arr), dtype=np.int32)
        agg_w = np.ones(unique_idx.size, dtype=np.float32)
        return unique_idx, agg_w

    w_raw = np.asarray(weights)
    if w_raw.ndim != 1 or w_raw.size != items_arr.size:
        raise ValueError("weights must be a 1-D sequence with the same length as items.")
    if w_raw.dtype == np.bool_ or not np.issubdtype(w_raw.dtype, np.number):
        raise TypeError("weights must contain finite numeric values.")
    w_arr = np.asarray(w_raw, dtype=np.float64)
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("weights must be finite.")

    unique_idx_64, inv = np.unique(items_arr, return_inverse=True)
    agg_f64 = np.zeros(unique_idx_64.size, dtype=np.float64)
    np.add.at(agg_f64, inv, w_arr)
    agg_w = np.ascontiguousarray(agg_f64, dtype=np.float32)
    if not np.all(np.isfinite(agg_w)):
        raise ValueError("aggregated weights must be finite.")
    return np.ascontiguousarray(unique_idx_64, dtype=np.int32), agg_w


def _validate_id_array(ids: Any, upper: int, name: str, out_dtype: Any) -> Any:
    import numpy as np

    arr = np.asarray(ids)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D sequence.")
    if arr.size == 0:
        return np.array([], dtype=out_dtype)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices.")
    if np.any((arr < 0) | (arr >= upper)):
        raise ValueError(f"{name} contain out-of-bounds indices for size {upper}.")
    return np.ascontiguousarray(arr, dtype=out_dtype)


class SANSA(ImplicitRecommender):
    """Scalable Approximations of Negative-weight Shallow Autoencoders (SANSA).

    Implements Spišák et al. (RecSys 2023), approximating the closed-form EASE
    precision matrix :math:`P = (X^T X + \\lambda I)^{-1} \\approx M^T M` with a
    sparse Incomplete Cholesky factorization followed by iterative sparse
    triangular refinement.

    Parameters
    ----------
    l2 : float, default=100.0
        L2 regularization strength ``lambda > 0``.
    density : float, default=0.01
        Target density fraction in ``(0, 1]`` for sparse factor retention.
    target_nnz_per_row : int, default=64
        Hard upper bound on non-zeros kept per factor row.
    refinement_steps : int, default=2
        Number of Neumann refinement steps for :math:`M \\approx L^{-1}`.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        l2: float = 100.0,
        density: float = 0.01,
        target_nnz_per_row: int = 64,
        refinement_steps: int = 2,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.l2 = float(l2)
        self.density = float(density)
        self.target_nnz_per_row = int(target_nnz_per_row)
        self.refinement_steps = int(refinement_steps)
        self.verbose = verbose

        self.w1_indptr: Any = None
        self.w1_indices: Any = None
        self.w1_data: Any = None
        self.w2_indptr: Any = None
        self.w2_indices: Any = None
        self.w2_data: Any = None
        self.diag_inv: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"SANSA(l2={self.l2}, density={self.density}, "
            f"target_nnz_per_row={self.target_nnz_per_row}, refinement_steps={self.refinement_steps})"
        )

    def fit(self, interactions: Any = None) -> SANSA:
        """Fit the SANSA sparse factored autoencoder on the interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix or numpy.ndarray, optional
            Interaction matrix of shape ``(n_users, n_items)``. If None, uses
            the matrix prepared by :meth:`from_transactions`.

        Returns
        -------
        SANSA
            The fitted recommender instance.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        import numpy as np
        from scipy import sparse as sp

        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        from .._internal._validation import canonicalize_csr

        if sp.issparse(interactions):
            csr = canonicalize_csr(interactions, dtype=np.float32)
        elif isinstance(interactions, np.ndarray):
            csr = sp.csr_matrix(interactions.astype(np.float32))
            csr.eliminate_zeros()
        else:
            raise TypeError(f"Expected scipy sparse matrix or numpy array, got {type(interactions)}")

        n_users, n_items = typing.cast(tuple[int, int], csr.shape)
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        if self.verbose:
            print(f"SANSA fitting ({n_users} x {n_items}, l2={self.l2}) via Rust...")

        (
            w1_indptr,
            w1_indices,
            w1_data,
            w2_indptr,
            w2_indices,
            w2_data,
            diag_inv,
        ) = _rust.sansa_fit(  # type: ignore[attr-defined]
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.l2,
            self.density,
            self.target_nnz_per_row,
            self.refinement_steps,
        )

        self.w1_indptr = w1_indptr
        self.w1_indices = w1_indices
        self.w1_data = w1_data
        self.w2_indptr = w2_indptr
        self.w2_indices = w2_indices
        self.w2_data = w2_data
        self.diag_inv = diag_inv
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True

        if self.verbose:
            print("SANSA fit complete.")

        return self

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items for a single user.

        Parameters
        ----------
        user_id : int
            Zero-based user index.
        n : int, default=10
            Number of recommendations to return.
        exclude_seen : bool, default=True
            Whether to mask items the user already interacted with.
        active_items : array-like, optional
            Optional allow-list or boolean mask restricting eligible items.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score.
        """
        import numpy as np

        self._check_fitted()
        uid = _validate_scalar_index(user_id, self._n_users, "user_id")
        if n < 0:
            raise ValueError("n must be >= 0.")
        active_mask = self._resolve_active_mask(active_items)  # type: ignore[attr-defined]

        if exclude_seen:
            exc_indptr: Any = self._fit_indptr
            exc_indices: Any = self._fit_indices
        else:
            exc_indptr = None
            exc_indices = None

        ids, scores = _rust.sansa_recommend_items(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            uid,
            int(n),
            exc_indptr,
            exc_indices,
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items from an unordered basket or weighted item history.

        Parameters
        ----------
        items : 1-D array-like of int
            Zero-based item indices in the query basket or history.
        n : int, default=10
            Number of recommendations to return.
        exclude_seen : bool, default=True
            Whether to exclude items present in ``items``.
        weights : 1-D array-like of float, optional
            Optional finite weights aligned with ``items``. Duplicate items sum their
            weights when provided, and are deduplicated with weight ``1.0`` otherwise.
        active_items : array-like, optional
            Optional allow-list or boolean mask restricting eligible items.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score.
        """
        import numpy as np

        self._check_fitted()
        if n < 0:
            raise ValueError("n must be >= 0.")
        active_mask = self._resolve_active_mask(active_items)  # type: ignore[attr-defined]
        unique_idx, agg_w = _canonicalize_basket(items, weights, self._n_items)
        if n == 0 or unique_idx.size == 0 or self._n_items == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        row_indptr = np.array([0, unique_idx.size], dtype=np.int64)
        exc_indptr: Any = row_indptr if exclude_seen else None
        exc_indices: Any = unique_idx if exclude_seen else None
        ids, scores = _rust.sansa_recommend_items(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            row_indptr,
            unique_idx,
            agg_w,
            0,
            int(n),
            exc_indptr,
            exc_indices,
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def recommend_batch(
        self,
        user_ids: Any,
        n: int = 10,
        exclude_seen: bool = True,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items for a batch of users.

        Parameters
        ----------
        user_ids : array-like of int
            Sequence of zero-based user indices.
        n : int, default=10
            Number of recommendations per user.
        exclude_seen : bool, default=True
            Whether to mask items each user already interacted with.
        active_items : array-like, optional
            Optional allow-list or boolean mask restricting eligible items.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``.
        """
        import numpy as np

        self._check_fitted()
        if n < 0:
            raise ValueError("n must be >= 0.")
        active_mask = self._resolve_active_mask(active_items)  # type: ignore[attr-defined]
        u_arr = np.ascontiguousarray(user_ids, dtype=np.int64)
        ids, scores = _rust.sansa_recommend_batch(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            u_arr,
            int(n),
            bool(exclude_seen),
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def similar_items(
        self,
        item_id: int,
        n: int = 10,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Return the top-N most similar items to ``item_id``.

        Parameters
        ----------
        item_id : int
            Zero-based item index.
        n : int, default=10
            Number of similar items to return.
        active_items : array-like, optional
            Optional allow-list or boolean mask restricting eligible neighbors.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` excluding ``item_id``.
        """
        import numpy as np

        self._check_fitted()
        iid = _validate_scalar_index(item_id, self._n_items, "item_id")
        if n < 0:
            raise ValueError("n must be >= 0.")
        active_mask = self._resolve_active_mask(active_items)  # type: ignore[attr-defined]

        ids, scores = _rust.sansa_similar_items(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            iid,
            int(n),
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def similar_items_batch(
        self,
        item_ids: Any,
        n: int = 10,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Return top-N similar items for a batch of query items.

        Parameters
        ----------
        item_ids : 1-D array-like of int
            Zero-based item indices.
        n : int, default=10
            Number of neighbors per query item.
        active_items : array-like, optional
            Optional allow-list or boolean mask restricting eligible neighbors.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with
            ``-1`` and ``-inf``.
        """
        import numpy as np

        self._check_fitted()
        if n < 0:
            raise ValueError("n must be >= 0.")
        active_mask = self._resolve_active_mask(active_items)  # type: ignore[attr-defined]
        i_arr = _validate_id_array(item_ids, self._n_items, "item_ids", np.int64)
        ids, scores = _rust.sansa_similar_items_batch(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            i_arr,
            int(n),
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Compute exact SANSA scores for an explicit list of candidate items.

        Parameters
        ----------
        user_id : int
            Zero-based user index.
        candidate_ids : 1-D array-like of int
            Candidate item indices; output preserves exact input order and duplicates.

        Returns
        -------
        np.ndarray
            1-D ``float32`` array aligned with ``candidate_ids``.
        """
        import numpy as np

        self._check_fitted()
        uid = _validate_scalar_index(user_id, self._n_users, "user_id")
        cand_i32 = _validate_id_array(candidate_ids, self._n_items, "candidate_ids", np.int32)
        if cand_i32.size == 0:
            return np.array([], dtype=np.float32)
        scores = _rust.sansa_score_candidates(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            uid,
            cand_i32,
        )
        return np.asarray(scores, dtype=np.float32)

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
