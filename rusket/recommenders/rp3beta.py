"""RP3beta (3-step bipartite random walk) collaborative filtering recommender."""

from __future__ import annotations

import math
import typing
from collections.abc import Sequence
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


class RP3Beta(ImplicitRecommender):
    """RP3beta graph-based implicit collaborative filtering recommender.

    Computes the 3-step bipartite random walk transition probabilities
    ``P_ui = A_ui / d_u`` and ``P_iu = A_ui / d_i``, then builds the
    popularity-debiased sparse item-item similarity matrix:

    .. math::

        W_{ij} = \\frac{(P_{iu}^T P_{ui})_{ij}^{\\alpha}}{d_j^{\\beta}}, \\quad i \\neq j

    Parameters
    ----------
    alpha : float, default=0.85
        Exponent applied to the 3-step random walk transition probabilities.
    beta : float, default=0.4
        Popularity debiasing exponent applied to destination item degrees.
    top_k : int, default=100
        Maximum number of neighbors retained per item row.
    normalize_similarity : bool, default=False
        If True, L1-normalize each row of the similarity matrix after top-K pruning.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        alpha: float = 0.85,
        beta: float = 0.4,
        top_k: int = 100,
        normalize_similarity: bool = False,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.top_k = int(top_k)
        self.normalize_similarity = bool(normalize_similarity)
        self.verbose = verbose

        self.w_indptr: Any = None
        self.w_indices: Any = None
        self.w_data: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self._prior: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"RP3Beta(alpha={self.alpha}, beta={self.beta}, "
            f"top_k={self.top_k}, normalize_similarity={self.normalize_similarity})"
        )

    def fit(self, interactions: Any = None) -> RP3Beta:
        """Fit the RP3beta similarity graph on the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix or numpy.ndarray, optional
            Interaction matrix of shape ``(n_users, n_items)``. If None, uses
            the matrix prepared by :meth:`from_transactions`.

        Returns
        -------
        RP3Beta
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
            print(f"RP3Beta fitting ({n_users} x {n_items}) via Rust...")

        w_indptr, w_indices, w_data = _rust.rp3beta_fit(  # type: ignore[attr-defined]
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.alpha,
            self.beta,
            self.top_k,
            self.normalize_similarity,
        )

        self.w_indptr = w_indptr
        self.w_indices = w_indices
        self.w_data = w_data
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self._prior = None
        self.fitted = True

        if self.verbose:
            print("RP3Beta fit complete.")

        return self

    def apply_prior(
        self,
        prior: Any,
        weight: float = 0.2,
        row_norm: str | None = None,
    ) -> RP3Beta:
        """Blend a sparse item-item prior graph into the fitted RP3beta CSR matrix in place.

        Parameters
        ----------
        prior : SparsePrior
            Directed sparse prior graph aligned with the model's item indices.
        weight : float, default=0.2
            Convex blend weight in ``[0.0, 1.0]`` assigned to ``prior``.
        row_norm : {"l1", "l2", "none"} or None, default=None
            Optional post-blend row normalization mode. ``None`` keeps the exact
            convex combination with the prior's baked-in normalization.

        Returns
        -------
        RP3Beta
            ``self`` after updating ``w_indptr``, ``w_indices``, and ``w_data`` in place.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If ``weight`` is non-finite or outside ``[0.0, 1.0]``, or ``row_norm`` is invalid.
        """
        import numpy as np

        self._check_fitted()
        w = float(weight)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError(f"weight must be finite and in [0.0, 1.0], got {weight!r}.")
        if row_norm is not None and row_norm not in ("l1", "l2", "none"):
            raise ValueError(f"row_norm must be one of 'l1', 'l2', 'none', or None, got {row_norm!r}.")

        prior_inner = getattr(prior, "_inner", prior)
        w_indptr, w_indices, w_data = _rust.blend_csr_graphs(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._n_items,
            prior_inner,
            weight=w,
            row_norm=row_norm,
            top_k=None,
            preserve_empty_prior_rows=True,
            sort_by_score_desc=False,
        )
        self.w_indptr = np.asarray(w_indptr, dtype=np.int64)
        self.w_indices = np.asarray(w_indices, dtype=np.int32)
        self.w_data = np.asarray(w_data, dtype=np.float32)
        self._prior = prior
        return self

    def explain(
        self,
        user_or_items: int | Sequence[int] | Any,
        item_id: int,
        *,
        top_k: int = 5,
        weights: Any | None = None,
    ) -> Any:
        """Explain the predicted RP3beta score for ``item_id`` via history-item attribution.

        Parameters
        ----------
        user_or_items : int or 1-D sequence of int
            Either a zero-based user index or a basket/history of item indices.
        item_id : int
            Target zero-based item index to explain.
        top_k : int, default=5
            Maximum number of contributing history items to return.
        weights : 1-D array-like of float, optional
            Optional finite weights aligned with ``user_or_items`` when passing item IDs.

        Returns
        -------
        ScoreExplanation
            Exact additive score attribution including prior relation provenance when available.
        """
        import numpy as np

        self._check_fitted()
        target = _validate_scalar_index(item_id, self._n_items, "item_id")
        if top_k < 0:
            raise ValueError("top_k must be >= 0.")

        if isinstance(user_or_items, (int, np.integer)) and not isinstance(user_or_items, bool):
            if weights is not None:
                raise ValueError("weights cannot be provided when explaining by user_id.")
            uid = _validate_scalar_index(user_or_items, self._n_users, "user_id")
            start = int(self._fit_indptr[uid])
            end = int(self._fit_indptr[uid + 1])
            hist_idx = np.ascontiguousarray(self._fit_indices[start:end], dtype=np.int32)
            hist_w = np.ascontiguousarray(self._fit_data[start:end], dtype=np.float32)
        else:
            hist_idx, hist_w = _canonicalize_basket(user_or_items, weights, self._n_items)

        prior_inner = getattr(self._prior, "_inner", self._prior) if self._prior is not None else None
        raw = _rust.explain_csr_score(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            hist_idx,
            hist_w,
            target,
            top_k=int(top_k),
            prior=prior_inner,
            bias=0.0,
            sort_by_abs=True,
        )

        from .graph_prior import _score_explanation_from_rust

        return _score_explanation_from_rust(raw, target, item_labels=self._item_labels)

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
            ``(item_ids, scores)`` sorted by descending finite score.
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

        ids, scores = _rust.rp3beta_recommend_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            uid,
            int(n),
            exc_indptr,
            exc_indices,
            self._n_items,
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
            ``(item_ids, scores)`` sorted by descending finite score (zeros and negatives kept).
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
        ids, scores = _rust.rp3beta_recommend_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            row_indptr,
            unique_idx,
            agg_w,
            0,
            int(n),
            exc_indptr,
            exc_indices,
            self._n_items,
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
        ids, scores = _rust.rp3beta_recommend_batch(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            u_arr,
            int(n),
            bool(exclude_seen),
            self._n_items,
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

        ids, scores = _rust.rp3beta_similar_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            iid,
            int(n),
            self._n_items,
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
        ids, scores = _rust.rp3beta_similar_items_batch(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            i_arr,
            int(n),
            self._n_items,
            active_mask,
        )
        return np.asarray(ids), np.asarray(scores)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Compute exact RP3beta scores for an explicit list of candidate items.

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
        scores = _rust.rp3beta_score_candidates(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            uid,
            cand_i32,
            self._n_items,
        )
        return np.asarray(scores, dtype=np.float32)

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
