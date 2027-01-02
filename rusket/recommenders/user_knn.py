"""UserKNN — User-Based K-Nearest Neighbors collaborative filtering recommender."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import ensure_nonneg_int, ensure_scalar_id, read_fit_csr
from .item_knn import _bm25_weight, _tfidf_weight


def _row_l2_weight(mat: Any) -> Any:
    import numpy as np
    import scipy.sparse as sp

    if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
        return mat.copy()
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    coo = mat.tocoo()
    return sp.csr_matrix((coo.data / norms[coo.row], (coo.row, coo.col)), shape=mat.shape)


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
        resolved = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.method = method
        self.k = k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.verbose = verbose

        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved)
        self.w_indptr: np.ndarray | None = None
        self.w_indices: np.ndarray | None = None
        self.w_data: np.ndarray | None = None
        self._n_users: int = 0
        self._n_items: int = 0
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
        import numpy as np
        import scipy.sparse as sp

        from .._internal._validation import canonicalize_csr

        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        csr = canonicalize_csr(interactions)
        if self.method == "bm25":
            weighted = _bm25_weight(csr, K1=self.bm25_k1, B=self.bm25_b)
        elif self.method == "tfidf":
            weighted = _tfidf_weight(csr)
        elif self.method == "cosine":
            weighted = _row_l2_weight(csr)
        elif self.method == "count":
            weighted = csr
        else:
            raise ValueError(f"Unknown method {self.method}")

        rhs = weighted if self.method == "cosine" else csr
        if not sp.isspmatrix_csr(rhs):
            rhs = rhs.tocsr()
        rhs.eliminate_zeros()

        n_users, n_items = csr.shape
        self.w_indptr, self.w_indices, self.w_data = _rust.userknn_gram_top_k(
            weighted.indptr.astype(np.int64),
            weighted.indices.astype(np.int32),
            weighted.data.astype(np.float32),
            rhs.indptr.astype(np.int64),
            rhs.indices.astype(np.int32),
            rhs.data.astype(np.float32),
            n_users,
            n_items,
            self.k,
        )
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = csr.indptr.astype(np.int64)
        self._fit_indices = csr.indices.astype(np.int32)
        self._fit_data = csr.data.astype(np.float32)
        self.fitted = True
        return self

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
        import numpy as np

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        if limit == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        f_ip, f_ix, f_dt = read_fit_csr(self)
        ids, scores = _rust.userknn_recommend_items(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            f_ip,
            f_ix,
            f_dt,
            uid,
            limit,
            f_ip if exclude_seen else None,
            f_ix if exclude_seen else None,
            self._n_items,
            mask,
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

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        uid = ensure_scalar_id(user_id, self._n_users, "user_id", bad_type=ValueError)
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)

        f_ip, f_ix, f_dt = read_fit_csr(self)
        w_lo, w_hi = int(self.w_indptr[uid]), int(self.w_indptr[uid + 1])
        totals: dict[int, float] = {int(c): 0.0 for c in cids}
        for nbr_raw, sim_raw in zip(self.w_indices[w_lo:w_hi], self.w_data[w_lo:w_hi], strict=False):
            nbr = int(nbr_raw)
            sim = float(sim_raw)
            if sim == 0.0 or not (0 <= nbr < self._n_users):
                continue
            u_lo, u_hi = int(f_ip[nbr]), int(f_ip[nbr + 1])
            for item_raw, val_raw in zip(f_ix[u_lo:u_hi], f_dt[u_lo:u_hi], strict=False):
                item = int(item_raw)
                if item in totals:
                    totals[item] += sim * float(val_raw)
        return np.array([totals[int(c)] for c in cids], dtype=np.float32)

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

        self._require_fitted()
        limit = ensure_nonneg_int(n, "n")
        mask = self._resolve_active_mask(active_items)
        ids_in, ws_in = self._canonicalize_item_weights(items, weights)
        if limit == 0 or ids_in.size == 0 or self.k <= 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        f_ip, f_ix, f_dt = read_fit_csr(self)
        mat = sp.csr_matrix((f_dt, f_ix, f_ip), shape=(self._n_users, self._n_items))
        query = sp.csr_matrix(
            (ws_in, (ids_in, np.zeros(ids_in.size, dtype=np.int32))),
            shape=(self._n_items, 1),
        )
        user_sim = np.asarray((mat @ query).toarray(), dtype=np.float32).ravel()
        pos = np.flatnonzero(np.isfinite(user_sim) & (user_sim > 0.0))
        if pos.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        top_pos = pos[np.lexsort((pos, -user_sim[pos]))[: self.k]]
        scores = np.asarray(mat[top_pos].T.dot(user_sim[top_pos]), dtype=np.float32).ravel().copy()
        scores[~(np.isfinite(scores) & (scores > 0.0))] = -np.inf
        if exclude_seen:
            scores[ids_in] = -np.inf
        if mask is not None:
            scores[~mask] = -np.inf
        return top_n_finite(scores, limit, index_dtype=np.int32)
