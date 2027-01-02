"""RP3beta (3-step bipartite random walk) collaborative filtering recommender."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import (
    aggregate_basket,
    ensure_nonneg_int,
    ensure_scalar_id,
    graph_recommend,
    graph_recommend_batch,
    graph_recommend_from_items,
    graph_score_candidates,
    graph_similar,
    graph_similar_batch,
    resolve_csr_matrix,
)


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

    def _state(self) -> tuple[Any, Any, Any]:
        return (self.w_indptr, self.w_indices, self.w_data)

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
        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(self, interactions)
        if self.verbose:
            print(f"RP3Beta fitting ({n_users} x {n_items}) via Rust...")
        self.w_indptr, self.w_indices, self.w_data = _rust.rp3beta_fit(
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

        self._require_fitted()
        w = float(weight)
        if not math.isfinite(w) or not (0.0 <= w <= 1.0):
            raise ValueError(f"weight must be finite and in [0.0, 1.0], got {weight!r}.")
        if row_norm is not None and row_norm not in ("l1", "l2", "none"):
            raise ValueError(f"row_norm must be 'l1', 'l2', 'none', or None, got {row_norm!r}.")

        ip, ix, dt = _rust.blend_csr_graphs(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._n_items,
            getattr(prior, "_inner", prior),
            weight=w,
            row_norm=row_norm,
            top_k=None,
            preserve_empty_prior_rows=True,
            sort_by_score_desc=False,
        )
        self.w_indptr = np.asarray(ip, dtype=np.int64)
        self.w_indices = np.asarray(ix, dtype=np.int32)
        self.w_data = np.asarray(dt, dtype=np.float32)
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

        from .graph_prior import _score_explanation_from_rust

        self._require_fitted()
        target = ensure_scalar_id(item_id, self._n_items, "item_id")
        k = ensure_nonneg_int(top_k, "top_k", negative_msg="top_k must be >= 0.")

        if isinstance(user_or_items, (int, np.integer)) and not isinstance(user_or_items, (bool, np.bool_)):
            if weights is not None:
                raise ValueError("weights cannot be provided when explaining by user_id.")
            uid = ensure_scalar_id(user_or_items, self._n_users, "user_id")
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            hist_idx = np.ascontiguousarray(self._fit_indices[lo:hi], dtype=np.int32)
            hist_w = np.ascontiguousarray(self._fit_data[lo:hi], dtype=np.float32)
        else:
            hist_idx, hist_w = aggregate_basket(user_or_items, weights, self._n_items)

        prior_inner = getattr(self._prior, "_inner", self._prior) if self._prior is not None else None
        raw = _rust.explain_csr_score(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            hist_idx,
            hist_w,
            target,
            top_k=k,
            prior=prior_inner,
            bias=0.0,
            sort_by_abs=True,
        )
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
        return graph_recommend(
            self,
            _rust.rp3beta_recommend_items,
            self._state(),
            user_id,
            n,
            exclude_seen,
            active_items,
            pass_n_items=True,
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
        return graph_recommend_from_items(
            self,
            _rust.rp3beta_recommend_items,
            self._state(),
            items,
            n,
            exclude_seen,
            weights,
            active_items,
            pass_n_items=True,
        )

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
        return graph_recommend_batch(
            self,
            _rust.rp3beta_recommend_batch,
            self._state(),
            user_ids,
            n,
            exclude_seen,
            active_items,
            pass_n_items=True,
        )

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
        return graph_similar(
            self,
            _rust.rp3beta_similar_items,
            self._state(),
            item_id,
            n,
            active_items,
            pass_n_items=True,
        )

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
        return graph_similar_batch(
            self,
            _rust.rp3beta_similar_items_batch,
            self._state(),
            item_ids,
            n,
            active_items,
            pass_n_items=True,
        )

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
        return graph_score_candidates(
            self,
            _rust.rp3beta_score_candidates,
            self._state(),
            user_id,
            candidate_ids,
            pass_n_items=True,
        )
