"""Popularity-based baseline recommender."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id, resolve_csr_matrix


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
        import numpy as np

        csr, n_users, n_items, indptr, indices, _ = resolve_csr_matrix(
            self,
            interactions,
            dtype=np.float32,
            canonicalize=False,
        )
        self._item_scores = np.asarray(csr.sum(axis=0), dtype=np.float64).ravel()
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self.fitted = True
        if self.verbose:
            peak = float(self._item_scores.max()) if n_items > 0 else 0.0
            print(f"PopularityRecommender fitted: {n_items} items, top score={peak:.0f}")
        return self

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
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._item_scores is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        limit = ensure_nonneg_int(n, "n", negative_msg=f"n must be non-negative, got {n}.")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)

        scores = self._item_scores.copy()
        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
            scores[self._fit_indices[lo:hi]] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, limit, index_dtype=np.intp)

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
        import numpy as np

        self._require_fitted()
        assert self._item_scores is not None
        ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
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
        import numpy as np

        from .._internal._validation import top_n_finite

        self._require_fitted()
        assert self._item_scores is not None
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        ids_in, _ = self._canonicalize_item_weights(items, weights)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        scores = np.asarray(self._item_scores, dtype=np.float32).copy()
        if exclude_seen and ids_in.size > 0:
            scores[ids_in] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, limit, index_dtype=np.int32)

    @property
    def item_popularity(self) -> np.ndarray:
        """Raw item popularity scores (interaction counts)."""
        self._require_fitted()
        assert self._item_scores is not None
        return self._item_scores
