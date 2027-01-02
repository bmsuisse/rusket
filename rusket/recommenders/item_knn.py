from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    import scipy.sparse as sp

from .. import _rusket as _rust
from ..model import ImplicitRecommender


def _bm25_weight(X: sp.csr_matrix, K1: float = 1.2, B: float = 0.75) -> sp.csr_matrix:
    """Weighs each item-user interaction by BM25."""
    import numpy as np
    import scipy.sparse as sp

    coo = X.tocoo()
    n_rows, n_cols = coo.shape
    df = np.bincount(coo.col, minlength=n_cols)
    idf = np.log((float(n_rows) - df + 0.5) / (df + 0.5) + 1.0)
    row_lens = np.bincount(coo.row, minlength=n_rows)
    mean_len = float(row_lens.mean()) or 1.0
    tf = (coo.data * (K1 + 1.0)) / (coo.data + K1 * (1.0 - B + B * row_lens[coo.row] / mean_len))
    return sp.csr_matrix((tf * idf[coo.col], (coo.row, coo.col)), shape=coo.shape)


def _tfidf_weight(X: sp.csr_matrix) -> sp.csr_matrix:
    """Weighs each item-user interaction by TF-IDF."""
    import numpy as np
    import scipy.sparse as sp

    coo = X.tocoo()
    n_rows, n_cols = coo.shape
    df = np.bincount(coo.col, minlength=n_cols)
    idf = np.log(float(n_rows) / (df + 1.0)) + 1.0
    return sp.csr_matrix((coo.data * idf[coo.col], (coo.row, coo.col)), shape=coo.shape)


def _cosine_weight(X: sp.csr_matrix) -> sp.csr_matrix:
    """L2-normalize columns (items) for item-item cosine similarity X^T X."""
    import numpy as np
    import scipy.sparse as sp

    if X.shape[0] == 0 or X.shape[1] == 0 or X.nnz == 0:
        return X.copy()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    coo = X.tocoo()
    return sp.csr_matrix((coo.data / norms[coo.col], (coo.row, coo.col)), shape=X.shape)


def _require_int_id(val: Any, name: str, upper: int, np: Any) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if iv < 0 or iv >= upper:
        raise ValueError(
            f"{name} {iv} is out of bounds for model with {upper} {'users' if 'user' in name else 'items'}."
        )
    return iv


class ItemKNN(ImplicitRecommender):
    """Ultra-fast Sparse Item-Item K-Nearest Neighbors Recommender.

    Computes an item-item similarity matrix and only retains the top-K neighbors
    per item. Similarity methods include BM25, TF-IDF, Cosine, or unweighted Count.
    """

    def __init__(
        self,
        method: Literal["bm25", "tfidf", "cosine", "count"] = "bm25",
        k: int = 20,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ):
        resolved_cuda = kwargs.pop("use_gpu", use_cuda)
        super().__init__(**kwargs)
        self.method = method
        self.k = k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(resolved_cuda)
        self.w_indptr: np.ndarray | None = None
        self.w_indices: np.ndarray | None = None
        self.w_data: np.ndarray | None = None
        self._prior: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        return f"ItemKNN(method='{self.method}', k={self.k})"

    def fit(self, interactions: Any = None) -> ItemKNN:
        """Fit the ItemKNN model.

        Parameters
        ----------
        interactions : scipy.sparse.csr_matrix, optional
            A sparse matrix of shape (n_users, n_items).
            If None, uses the matrix prepared by ``from_transactions()``.

        Returns
        -------
        ItemKNN
            The fitted model.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        import numpy as np
        import scipy.sparse as sp

        from .._internal._validation import canonicalize_csr

        csr = canonicalize_csr(interactions)
        if self.method == "bm25":
            weighted = _bm25_weight(csr, K1=self.bm25_k1, B=self.bm25_b)
        elif self.method == "tfidf":
            weighted = _tfidf_weight(csr)
        elif self.method == "cosine":
            weighted = _cosine_weight(csr)
        elif self.method == "count":
            weighted = csr
        else:
            raise ValueError(f"Unknown method {self.method}")

        rhs = weighted if self.method == "cosine" else csr
        if not sp.isspmatrix_csr(rhs):
            rhs = rhs.tocsr()
        rhs.eliminate_zeros()

        n_users, n_items = csr.shape
        ip, ix, dt = _rust.itemknn_gram_top_k(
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

        self.w_indptr = ip
        self.w_indices = ix
        self.w_data = dt
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = csr.indptr.astype(np.int64)
        self._fit_indices = csr.indices.astype(np.int32)
        self._fit_data = csr.data.astype(np.float32)
        self._prior = None
        self.fitted = True
        return self

    def _fit_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import numpy as np

        ip = getattr(self, "_fit_indptr", None)
        ix = getattr(self, "_fit_indices", None)
        dt = getattr(self, "_fit_data", None)
        if ip is None:
            ip = np.zeros(self._n_users + 1, dtype=np.int64)
        if ix is None:
            ix = np.empty(0, dtype=np.int32)
        if dt is None:
            dt = np.ones_like(ix, dtype=np.float32)
        return ip, ix, dt

    def similar_items(
        self,
        item_id: int,
        n: int = 10,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Return the top-N most similar items to ``item_id`` from the similarity graph.

        Retains strictly positive finite similarities, excludes ``item_id``, and
        breaks ties deterministically by ascending item ID.

        Parameters
        ----------
        item_id : int
            Zero-based item index.
        n : int, default=10
            Number of similar items to return.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids_int32, scores_float32)`` sorted descending by score with
            ascending item-ID tie breaking.
        """
        import numpy as np

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        iid = _require_int_id(item_id, "item_id", self._n_items, np)
        mask = self._resolve_active_mask(active_items)
        if n <= 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        ids, scores = _rust.itemknn_similar_items(
            self.w_indptr, self.w_indices, self.w_data, iid, int(n), self._n_items, mask
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def similar_items_batch(
        self,
        item_ids: Any,
        n: int = 10,
        *,
        active_items: Any | None = None,
    ) -> tuple[Any, Any]:
        """Return top-N similar items for a batch of query item IDs.

        Parameters
        ----------
        item_ids : Sequence[int] or np.ndarray
            1-D sequence of internal item indices in ``[0, n_items)``.
        n : int, default=10
            Number of neighbors returned per query item.
        active_items : Iterable[int], optional
            Optional allowlist of eligible internal item indices.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(neighbor_ids, neighbor_scores)`` of shape ``(len(item_ids), n)``
            with dtypes ``(int32, float32)``, padded with ``-1`` and ``-inf``.
        """
        import numpy as np

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        q_ids = self._validate_candidate_ids(item_ids)
        mask = self._resolve_active_mask(active_items)
        if q_ids.size == 0 or n == 0 or (mask is not None and not np.any(mask)):
            return (
                np.full((q_ids.size, n), -1, dtype=np.int32),
                np.full((q_ids.size, n), -np.inf, dtype=np.float32),
            )
        ids, scores = _rust.itemknn_similar_items_batch(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            np.ascontiguousarray(q_ids, dtype=np.int64),
            int(n),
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
        uid = _require_int_id(user_id, "user_id", self._n_users, np)
        cids = self._validate_candidate_ids(candidate_ids)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        fit_ip, fit_ix, fit_dt = self._fit_csr_arrays()
        scores = _rust.itemknn_score_candidates(
            self.w_indptr, self.w_indices, self.w_data, fit_ip, fit_ix, fit_dt, uid, cids, self._n_items
        )
        return np.asarray(scores, dtype=np.float32)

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
        uid = _require_int_id(user_id, "user_id", self._n_users, np)
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        mask = self._resolve_active_mask(active_items)
        if n == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        fit_ip, fit_ix, fit_dt = self._fit_csr_arrays()
        ids, scores = _rust.itemknn_recommend_items(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_ip,
            fit_ix,
            fit_dt,
            uid,
            n,
            fit_ip if exclude_seen else None,
            fit_ix if exclude_seen else None,
            self._n_items,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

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
            ascending item-ID tie breaking (strictly positive scores only).
        """
        import numpy as np

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        mask = self._resolve_active_mask(active_items)
        ids_in, ws_in = self._canonicalize_item_weights(items, weights)
        if n == 0 or ids_in.size == 0 or (mask is not None and not np.any(mask)):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        row_ip = np.array([0, ids_in.size], dtype=np.int64)
        ids, scores = _rust.itemknn_recommend_items(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            row_ip,
            ids_in,
            ws_in,
            0,
            n,
            row_ip if exclude_seen else None,
            ids_in if exclude_seen else None,
            self._n_items,
            mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def apply_prior(
        self,
        prior: Any,
        weight: float = 0.2,
        row_norm: str | None = None,
    ) -> ItemKNN:
        """Blend a directed :class:`SparsePrior` into the similarity graph in place.

        Updates ``w_indptr``, ``w_indices``, and ``w_data`` in place so ONNX
        export and persistence stay consistent, and records ``prior`` for
        relation provenance during :meth:`explain`.

        Parameters
        ----------
        prior : SparsePrior
            Directed sparse typed item-item prior graph aligned with this catalog.
        weight : float, default=0.2
            Convex blend weight in ``[0.0, 1.0]`` assigned to ``prior``.
        row_norm : {"none", "l1", "l2"} or None, default=None
            Optional per-row normalization applied after blending. ``None`` keeps
            the exact convex combination with the prior's baked-in normalization.

        Returns
        -------
        ItemKNN
            ``self``, updated in place.
        """
        import numpy as np

        from .graph_prior import SparsePrior

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if not isinstance(prior, SparsePrior):
            raise TypeError(f"Expected SparsePrior, got {type(prior).__name__}.")
        if prior.n_items != self._n_items:
            raise ValueError(f"prior.n_items ({prior.n_items}) must match model n_items ({self._n_items}).")

        out_ip, out_ix, out_dt = _rust.blend_csr_graphs(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._n_items,
            getattr(prior, "_inner", prior),
            weight=float(weight),
            row_norm=row_norm,
            top_k=None,
            preserve_empty_prior_rows=True,
            sort_by_score_desc=False,
        )
        self.w_indptr = np.asarray(out_ip, dtype=np.int64)
        self.w_indices = np.asarray(out_ix, dtype=np.int32)
        self.w_data = np.asarray(out_dt, dtype=np.float32)
        self._prior = prior
        return self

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
            Exact additive score attribution with optional prior relation provenance.
        """
        import numpy as np

        from .graph_prior import _score_explanation_from_rust

        self._require_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        iid = _require_int_id(item_id, "item_id", self._n_items, np)
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")

        if isinstance(user_or_items, (int, np.integer)) and not isinstance(user_or_items, (bool, np.bool_)):
            if weights is not None:
                raise ValueError("weights cannot be provided when explaining by user_id.")
            uid = _require_int_id(user_or_items, "user_id", self._n_users, np)
            fit_ip, fit_ix, fit_dt = self._fit_csr_arrays()
            lo, hi = int(fit_ip[uid]), int(fit_ip[uid + 1])
            hist_ids = np.ascontiguousarray(fit_ix[lo:hi], dtype=np.int32)
            hist_ws = np.ascontiguousarray(fit_dt[lo:hi], dtype=np.float32)
        else:
            hist_ids, hist_ws = self._canonicalize_item_weights(user_or_items, weights)

        prior = getattr(self, "_prior", None)
        prior_inner = getattr(prior, "_inner", prior) if prior is not None else None
        raw = _rust.explain_csr_score(
            self.w_indptr,
            self.w_indices,
            self.w_data,
            hist_ids,
            hist_ws,
            iid,
            top_k=int(top_k),
            prior=prior_inner,
            bias=0.0,
            sort_by_abs=True,
        )
        return _score_explanation_from_rust(raw, iid, item_labels=self._item_labels)
