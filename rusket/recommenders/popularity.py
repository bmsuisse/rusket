"""Popularity-based baseline recommender."""

from __future__ import annotations

import typing
from typing import Any

import numpy as np

from ..model import ImplicitRecommender


class PopularityRecommender(ImplicitRecommender):
    """Recommend items by global popularity (interaction count).

    A non-personalised baseline that ranks every item by the total number
    of interactions it received.  Useful as a sanity-check baseline when
    evaluating more sophisticated models.

    Parameters
    ----------
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(self, verbose: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.verbose = verbose
        self._item_scores: np.ndarray | None = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: np.ndarray | None = None
        self._fit_indices: np.ndarray | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return "PopularityRecommender()"

    # ── fit ────────────────────────────────────────────────────────────

    def fit(self, interactions: Any = None) -> PopularityRecommender:
        """Fit the model by counting interactions per item.

        Parameters
        ----------
        interactions : sparse matrix or numpy array, optional
            User-item interaction matrix.  If *None*, uses the matrix
            prepared by ``from_transactions()``.

        Returns
        -------
        PopularityRecommender
            The fitted model.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        from scipy import sparse as sp

        if self.fitted:
            raise RuntimeError("Model is already fitted. Create a new instance to refit.")

        if sp.issparse(interactions):
            csr = sp.csr_matrix(interactions, dtype=np.float32)
        elif isinstance(interactions, np.ndarray):
            csr = sp.csr_matrix(interactions.astype(np.float32))
        else:
            raise TypeError(f"Expected scipy sparse matrix or numpy array, got {type(interactions)}")

        if not isinstance(csr, sp.csr_matrix):
            csr = csr.tocsr()

        n_users, n_items = typing.cast(tuple[int, int], csr.shape)

        # Global popularity = sum of interactions per item (column-wise)
        self._item_scores = np.asarray(csr.sum(axis=0), dtype=np.float64).ravel()

        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = np.asarray(csr.indptr, dtype=np.int64)
        self._fit_indices = np.asarray(csr.indices, dtype=np.int32)
        self.fitted = True

        if self.verbose:
            top_score = float(self._item_scores.max()) if n_items > 0 else 0.0
            print(f"PopularityRecommender fitted: {n_items} items, top score={top_score:.0f}")

        return self

    # ── recommend ──────────────────────────────────────────────────────

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the *n* most popular items for a user.

        Parameters
        ----------
        user_id : int
            Internal user index.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending popularity with
            ascending item-ID tie breaking.
        """
        self._check_fitted()
        assert self._item_scores is not None  # for type narrowing

        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.intp), np.array([], dtype=np.float32)

        from .._internal._validation import top_n_finite

        scores = self._item_scores.copy()

        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            start = self._fit_indptr[user_id]
            end = self._fit_indptr[user_id + 1]
            seen = self._fit_indices[start:end]
            scores[seen] = -np.inf
        if active_mask is not None:
            scores[~active_mask] = -np.inf

        return top_n_finite(scores, n, index_dtype=np.intp)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> np.ndarray:
        """Return global popularity scores for an explicit list of candidates.

        Parameters
        ----------
        user_id : int
            Internal user index.
        candidate_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.

        Returns
        -------
        np.ndarray of float32
            Popularity scores aligned 1:1 with ``candidate_ids``.
        """
        self._check_fitted()
        assert self._item_scores is not None
        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= self._n_users:
            raise ValueError(f"user_id {uid} is out of bounds for model with {self._n_users} users.")
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        return np.asarray(self._item_scores[cids], dtype=np.float32)

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-N popular items, optionally excluding ``items`` and inactive items.

        Parameters
        ----------
        items : Sequence[int] or np.ndarray
            Internal item indices treated as already seen when ``exclude_seen=True``.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude ``items`` from results.
        weights : Sequence[float] or np.ndarray, optional
            Validated if provided (unused by global popularity ranking).
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted by descending popularity
            with ascending item-ID tie breaking.
        """
        from .._internal._validation import top_n_finite

        self._check_fitted()
        assert self._item_scores is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        item_ids, _ = self._canonicalize_item_weights(items, weights)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
        scores = np.asarray(self._item_scores, dtype=np.float32).copy()
        if exclude_seen and item_ids.size > 0:
            scores[item_ids] = -np.inf
        if active_mask is not None:
            scores[~active_mask] = -np.inf
        return top_n_finite(scores, n, index_dtype=np.int32)

    # ── helpers ────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")

    @property
    def item_popularity(self) -> np.ndarray:
        """Raw item popularity scores (interaction counts)."""
        self._check_fitted()
        assert self._item_scores is not None
        return self._item_scores
