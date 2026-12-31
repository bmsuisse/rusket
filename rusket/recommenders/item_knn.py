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

    X_coo = X.tocoo()

    # Calculate item frequencies
    N = float(X_coo.shape[0])  # type: ignore[index]
    item_counts = np.bincount(X_coo.col, minlength=X_coo.shape[1])  # type: ignore[index]
    idf = np.log((N - item_counts + 0.5) / (item_counts + 0.5) + 1.0)

    # Calculate user frequencies
    user_lens = np.bincount(X_coo.row, minlength=X_coo.shape[0])  # type: ignore[index]
    avg_len = user_lens.mean()
    if avg_len == 0:
        avg_len = 1.0

    # Weight
    weight = (X_coo.data * (K1 + 1.0)) / (X_coo.data + K1 * (1.0 - B + B * user_lens[X_coo.row] / avg_len))
    weight = weight * idf[X_coo.col]

    return sp.csr_matrix((weight, (X_coo.row, X_coo.col)), shape=X_coo.shape)


def _tfidf_weight(X: sp.csr_matrix) -> sp.csr_matrix:
    """Weighs each item-user interaction by TF-IDF."""
    import numpy as np
    import scipy.sparse as sp

    X_coo = X.tocoo()

    N = float(X_coo.shape[0])  # type: ignore[index]
    item_counts = np.bincount(X_coo.col, minlength=X_coo.shape[1])  # type: ignore[index]
    # Standard IDF
    idf = np.log(N / (item_counts + 1.0)) + 1.0

    weight = X_coo.data * idf[X_coo.col]

    return sp.csr_matrix((weight, (X_coo.row, X_coo.col)), shape=X_coo.shape)


def _cosine_weight(X: sp.csr_matrix) -> sp.csr_matrix:
    """L2-normalize columns (items) for item-item cosine similarity X^T X."""
    import numpy as np
    import scipy.sparse as sp

    assert X.shape is not None
    if X.shape[0] == 0 or X.shape[1] == 0 or X.nnz == 0:
        return X.copy()

    col_norms = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    col_norms = np.sqrt(col_norms)
    col_norms[col_norms == 0] = 1.0

    X_coo = X.tocoo()
    data = X_coo.data / col_norms[X_coo.col]
    return sp.csr_matrix((data, (X_coo.row, X_coo.col)), shape=X.shape)


class ItemKNN(ImplicitRecommender):
    """
    Ultra-fast Sparse Item-Item K-Nearest Neighbors Recommender.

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

        interactions = canonicalize_csr(interactions)

        # Apply weighting
        if self.method == "bm25":
            X_weighted = _bm25_weight(interactions, K1=self.bm25_k1, B=self.bm25_b)
        elif self.method == "tfidf":
            X_weighted = _tfidf_weight(interactions)
        elif self.method == "cosine":
            X_weighted = _cosine_weight(interactions)
        elif self.method == "count":
            X_weighted = interactions
        else:
            raise ValueError(f"Unknown method {self.method}")

        # Compute item-item similarity W = X^T * X (or X^T * interactions), fused with
        # the top-K prune in Rust so the full n_items x n_items Gram matrix (which can
        # be tens of GB dense-equivalent) is never materialised in Python/scipy.
        # For Cosine, both operands are the column-normalized X_weighted so X^T X
        # computes exact item-item cosine similarity; for the other methods, the
        # right-hand operand is the raw (unweighted) interactions.
        if self.method == "cosine":
            b = X_weighted
        else:
            b = interactions
        if not sp.isspmatrix_csr(b):
            b = b.tocsr()
        b.eliminate_zeros()

        n_users, n_items = interactions.shape
        ip, ix, dt = _rust.itemknn_gram_top_k(  # type: ignore[attr-defined]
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

        # itemknn_gram_top_k already returns exact dtypes (int64/int32/float32); no cast needed.
        self.w_indptr = ip
        self.w_indices = ix
        self.w_data = dt
        self._n_users = interactions.shape[0]
        self._n_items = interactions.shape[1]

        # Store fit interactions to omit seen items in recommend_items.
        # Cast ONCE here (not per-call in recommend_items) to the exact dtypes Rust
        # wants, so PyReadonlyArray1 is zero-copy on every recommend_items() call.
        self._fit_indptr = interactions.indptr.astype(np.int64)
        self._fit_indices = interactions.indices.astype(np.int32)
        self._fit_data = interactions.data.astype(np.float32)
        self._prior = None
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if isinstance(item_id, (bool, np.bool_)) or not isinstance(item_id, (int, np.integer)):
            raise ValueError(f"item_id must be an integer, got {type(item_id).__name__}.")
        iid = int(item_id)
        if iid < 0 or iid >= self._n_items:
            raise ValueError(f"item_id {iid} is out of bounds for model with {self._n_items} items.")
        active_mask = self._resolve_active_mask(active_items)
        if n <= 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        ids, scores = _rust.itemknn_similar_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            iid,
            int(n),
            self._n_items,
            active_mask,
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        q_ids = self._validate_candidate_ids(item_ids)
        active_mask = self._resolve_active_mask(active_items)
        if q_ids.size == 0 or n == 0 or (active_mask is not None and not np.any(active_mask)):
            return (
                np.full((q_ids.size, n), -1, dtype=np.int32),
                np.full((q_ids.size, n), -np.inf, dtype=np.float32),
            )
        ids, scores = _rust.itemknn_similar_items_batch(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            np.ascontiguousarray(q_ids, dtype=np.int64),
            int(n),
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
        fit_indptr, fit_indices, user_data = self._fit_csr_arrays()
        scores = _rust.itemknn_score_candidates(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_indptr,
            fit_indices,
            user_data,
            uid,
            cids,
            self._n_items,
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if isinstance(user_id, (bool, np.bool_)) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}.")
        uid = int(user_id)
        if uid < 0 or uid >= self._n_users:
            raise ValueError(f"user_id {uid} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        fit_indptr, fit_indices, user_data = self._fit_csr_arrays()
        exc_indptr = fit_indptr if exclude_seen else None
        exc_indices = fit_indices if exclude_seen else None

        ids, scores = _rust.itemknn_recommend_items(  # type: ignore[call-arg]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            fit_indptr,
            fit_indices,
            user_data,
            uid,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
            active_mask,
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        item_ids, item_weights = self._canonicalize_item_weights(items, weights)
        if n == 0 or item_ids.size == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        row_indptr = np.array([0, item_ids.size], dtype=np.int64)
        exc_indptr = row_indptr if exclude_seen else None
        exc_indices = item_ids if exclude_seen else None
        ids, scores = _rust.itemknn_recommend_items(  # type: ignore[call-arg]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            row_indptr,
            item_ids,
            item_weights,
            0,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
            active_mask,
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if not isinstance(prior, SparsePrior):
            raise TypeError(f"Expected SparsePrior, got {type(prior).__name__}.")
        if prior.n_items != self._n_items:
            raise ValueError(f"prior.n_items ({prior.n_items}) must match model n_items ({self._n_items}).")
        prior_inner = getattr(prior, "_inner", prior)
        out_ip, out_ix, out_dt = _rust.blend_csr_graphs(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._n_items,
            prior_inner,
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

        self._check_fitted()
        assert self.w_indptr is not None and self.w_indices is not None and self.w_data is not None
        if isinstance(item_id, (bool, np.bool_)) or not isinstance(item_id, (int, np.integer)):
            raise ValueError(f"item_id must be an integer, got {type(item_id).__name__}.")
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")
        iid = int(item_id)
        if iid < 0 or iid >= self._n_items:
            raise ValueError(f"item_id {iid} is out of bounds for model with {self._n_items} items.")

        if isinstance(user_or_items, (int, np.integer)) and not isinstance(user_or_items, (bool, np.bool_)):
            if weights is not None:
                raise ValueError("weights cannot be provided when explaining by user_id.")
            uid = int(user_or_items)
            if uid < 0 or uid >= self._n_users:
                raise ValueError(f"user_id {uid} is out of bounds for model with {self._n_users} users.")
            fit_indptr, fit_indices, fit_data = self._fit_csr_arrays()
            s, e = int(fit_indptr[uid]), int(fit_indptr[uid + 1])
            hist_ids = np.ascontiguousarray(fit_indices[s:e], dtype=np.int32)
            hist_weights = np.ascontiguousarray(fit_data[s:e], dtype=np.float32)
        else:
            hist_ids, hist_weights = self._canonicalize_item_weights(user_or_items, weights)

        prior_obj = getattr(self, "_prior", None)
        prior_inner = getattr(prior_obj, "_inner", prior_obj) if prior_obj is not None else None
        raw = _rust.explain_csr_score(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            hist_ids,
            hist_weights,
            iid,
            top_k=int(top_k),
            prior=prior_inner,
            bias=0.0,
            sort_by_abs=True,
        )
        return _score_explanation_from_rust(raw, iid, item_labels=self._item_labels)
