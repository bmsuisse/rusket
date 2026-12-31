"""UserKNN — User-Based K-Nearest Neighbors collaborative filtering recommender."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from .item_knn import _bm25_weight, _tfidf_weight


def _row_cosine_weight(X: Any) -> Any:
    """L2-normalize rows (users) for user-user cosine similarity X @ X^T."""
    import numpy as np
    import scipy.sparse as sp

    if X.shape[0] == 0 or X.shape[1] == 0 or X.nnz == 0:
        return X.copy()

    row_norms = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    row_norms = np.sqrt(row_norms)
    row_norms[row_norms == 0] = 1.0

    X_coo = X.tocoo()
    data = X_coo.data / row_norms[X_coo.row]
    return sp.csr_matrix((data, (X_coo.row, X_coo.col)), shape=X.shape)


class UserKNN(ImplicitRecommender):
    """User-Based K-Nearest Neighbors Recommender.

    Computes a user-user similarity matrix and recommends items that similar
    users have interacted with. Similarity methods include BM25, TF-IDF,
    Cosine, or unweighted Count.

    Parameters
    ----------
    method : {'bm25', 'tfidf', 'cosine', 'count'}, default='cosine'
        Weighting scheme applied to the interaction matrix before computing
        user-user similarity.
    k : int, default=20
        Number of nearest neighbors to retain per user.
    bm25_k1 : float, default=1.2
        BM25 term-frequency saturation parameter (only used when method='bm25').
    bm25_b : float, default=0.75
        BM25 length-normalization parameter (only used when method='bm25').
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        method: Literal["bm25", "tfidf", "cosine", "count"] = "cosine",
        k: int = 20,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ):
        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        self.method = method
        self.k = k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)

        self.w_indptr: np.ndarray | None = None
        self.w_indices: np.ndarray | None = None
        self.w_data: np.ndarray | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return f"UserKNN(method='{self.method}', k={self.k})"

    def fit(self, interactions: Any = None) -> UserKNN:
        """Fit the UserKNN model.

        Parameters
        ----------
        interactions : scipy.sparse.csr_matrix, optional
            A sparse matrix of shape (n_users, n_items).
            If None, uses the matrix prepared by ``from_transactions()``.

        Returns
        -------
        UserKNN
            The fitted model.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        import numpy as np
        import scipy.sparse as sp

        from .._internal._validation import canonicalize_csr

        interactions = canonicalize_csr(interactions)

        # Apply weighting
        if self.method == "bm25":
            X_weighted = _bm25_weight(interactions, K1=self.bm25_k1, B=self.bm25_b)
        elif self.method == "tfidf":
            X_weighted = _tfidf_weight(interactions)
        elif self.method == "cosine":
            X_weighted = _row_cosine_weight(interactions)
        elif self.method == "count":
            X_weighted = interactions
        else:
            raise ValueError(f"Unknown method {self.method}")

        # Compute user-user similarity W = X * X^T (note: ItemKNN uses X^T * X), fused
        # with the top-K prune in Rust so the full n_users x n_users Gram matrix is
        # never materialised in Python/scipy.
        if self.method == "cosine":
            b = X_weighted
        else:
            b = interactions
        if not sp.isspmatrix_csr(b):
            b = b.tocsr()
        b.eliminate_zeros()

        n_users, n_items = interactions.shape
        ip, ix, dt = _rust.userknn_gram_top_k(  # type: ignore[attr-defined]
            X_weighted.indptr.astype(np.int64),
            X_weighted.indices.astype(np.int32),
            X_weighted.data.astype(np.float32),
            b.indptr.astype(np.int64),
            b.indices.astype(np.int32),
            b.data.astype(np.float32),
            n_users,
            n_items,
            self.k,
        )

        # userknn_gram_top_k already returns exact dtypes (int64/int32/float32); no cast needed.
        self.w_indptr = ip
        self.w_indices = ix
        self.w_data = dt
        self._n_users = interactions.shape[0]
        self._n_items = interactions.shape[1]

        # Store fit interactions for recommendations and exclude_seen.
        # Cast ONCE here (not per-call in recommend_items) to the exact dtypes Rust
        # wants, so PyReadonlyArray1 is zero-copy on every recommend_items() call.
        self._fit_indptr = interactions.indptr.astype(np.int64)
        self._fit_indices = interactions.indices.astype(np.int32)
        self._fit_data = interactions.data.astype(np.float32)
        self.fitted = True

        return self

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

    def _fit_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import numpy as np

        fit_indptr = getattr(self, "_fit_indptr", None)
        fit_indices = getattr(self, "_fit_indices", None)
        if fit_indptr is None:
            fit_indptr = np.zeros(self._n_users + 1, dtype=np.int64)
        if fit_indices is None:
            fit_indices = np.array([], dtype=np.int32)
        fit_data = getattr(self, "_fit_data", None)
        if fit_data is None:
            fit_data = np.ones_like(fit_indices, dtype=np.float32)
        return fit_indptr, fit_indices, fit_data

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Top-N items for a user based on similar users.

        Parameters
        ----------
        user_id : int
            The user ID to generate recommendations for.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score with ascending
            item-ID tie breaking (strictly positive scores only).
        """
        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None

        import numpy as np

        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        fit_indptr, fit_indices, user_data = self._fit_csr_arrays()
        exc_indptr = fit_indptr if exclude_seen else None
        exc_indices = fit_indices if exclude_seen else None

        ids, scores = _rust.userknn_recommend_items(  # type: ignore[call-arg]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_indptr,
            fit_indices,
            user_data,
            user_id,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
            active_mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Score an explicit list of candidate item IDs for a user.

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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= self._n_users:
            raise ValueError(f"user_id {uid} is out of bounds for model with {self._n_users} users.")
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)

        fit_indptr, fit_indices, fit_data = self._fit_csr_arrays()
        ws, we = int(self.w_indptr[uid]), int(self.w_indptr[uid + 1])
        acc: dict[int, float] = {int(c): 0.0 for c in cids}
        for v_raw, sim_raw in zip(self.w_indices[ws:we], self.w_data[ws:we], strict=False):
            v = int(v_raw)
            sim = float(sim_raw)
            if sim == 0.0 or v < 0 or v >= self._n_users:
                continue
            us, ue = int(fit_indptr[v]), int(fit_indptr[v + 1])
            for i_raw, val_raw in zip(fit_indices[us:ue], fit_data[us:ue], strict=False):
                i_int = int(i_raw)
                if i_int in acc:
                    acc[i_int] += sim * float(val_raw)
        return np.array([acc[int(c)] for c in cids], dtype=np.float32)

    def recommend_from_items(
        self,
        items: Any,
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Any | None = None,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Recommend top-N items by matching an ad-hoc basket against fitted users.

        Finds up to ``k`` users with highest positive overlap against the seed
        items and aggregates their interaction rows.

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
            ascending item-ID tie breaking (strictly positive scores only).
        """
        import numpy as np
        import scipy.sparse as sp

        from .._internal._validation import top_n_finite

        self._check_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        item_ids, item_weights = self._canonicalize_item_weights(items, weights)
        if n == 0 or item_ids.size == 0 or self.k <= 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        fit_indptr, fit_indices, fit_data = self._fit_csr_arrays()
        X = sp.csr_matrix((fit_data, fit_indices, fit_indptr), shape=(self._n_users, self._n_items))
        q = sp.csr_matrix(
            (item_weights, (item_ids, np.zeros(item_ids.size, dtype=np.int32))),
            shape=(self._n_items, 1),
        )
        u_sim = np.asarray((X @ q).toarray(), dtype=np.float32).ravel()
        pos_users = np.flatnonzero(np.isfinite(u_sim) & (u_sim > 0.0))
        if pos_users.size == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
        order = np.lexsort((pos_users, -u_sim[pos_users]))[: self.k]
        nbr_users = pos_users[order]
        nbr_weights = u_sim[nbr_users].astype(np.float32, copy=False)

        raw_scores = np.asarray(X[nbr_users].T.dot(nbr_weights), dtype=np.float32).ravel().copy()
        raw_scores[~(np.isfinite(raw_scores) & (raw_scores > 0.0))] = -np.inf
        if exclude_seen:
            raw_scores[item_ids] = -np.inf
        if active_mask is not None:
            raw_scores[~active_mask] = -np.inf
        return top_n_finite(raw_scores, n, index_dtype=np.int32)
