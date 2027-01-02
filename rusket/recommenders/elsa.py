"""ELSA (Scalable Linear Shallow Autoencoders) collaborative filtering recommender."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import (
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


class ELSA(ImplicitRecommender):
    """Scalable Linear Shallow Autoencoder (ELSA) for collaborative filtering.

    Implements Vančura et al. (RecSys 2022), learning unit-row-normalized item
    embeddings :math:`A \\in \\mathbb{R}^{|\\mathcal{I}| \\times k}` such that
    the zero-diagonal similarity matrix is :math:`W = A A^T - I`.

    Memory and inference scale as :math:`O(|\\mathcal{I}| \\cdot k)` rather than
    :math:`O(|\\mathcal{I}|^2)`.

    Parameters
    ----------
    factors : int, default=64
        Latent embedding rank ``k``.
    iterations : int, default=5
        Number of training epochs over all users.
    learning_rate : float, default=0.01
        Adam optimizer learning rate.
    batch_size : int, default=1024
        Mini-batch size (number of users per optimization step).
    seed : int, default=42
        Deterministic PRNG seed for initialization and batch shuffling.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        factors: int = 64,
        iterations: int = 5,
        learning_rate: float = 0.01,
        batch_size: int = 1024,
        seed: int = 42,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.factors = int(factors)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.verbose = verbose

        self.item_weights: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"ELSA(factors={self.factors}, iterations={self.iterations}, "
            f"learning_rate={self.learning_rate}, batch_size={self.batch_size}, seed={self.seed})"
        )

    def fit(self, interactions: Any = None) -> ELSA:
        """Fit the ELSA model on the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix or numpy.ndarray, optional
            Interaction matrix of shape ``(n_users, n_items)``. If None, uses
            the matrix prepared by :meth:`from_transactions`.

        Returns
        -------
        ELSA
            The fitted recommender instance.
        """
        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(self, interactions)
        if self.verbose:
            print(f"ELSA fitting ({n_users} x {n_items}, rank={self.factors}) via Rust...")
        self.item_weights = _rust.elsa_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.iterations,
            self.learning_rate,
            self.batch_size,
            self.seed,
        )
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True
        if self.verbose:
            print("ELSA fit complete.")
        return self

    def explain(self, user_or_items: Any, item_id: int, *, top_k: int = 5) -> Any:
        """Explain the predicted ELSA score for ``(user_or_items, item_id)`` by latent factor coordinates.

        Computes the exact decomposition of ``dot(x_u @ A, A[item_id]) - x_{u, item_id}``,
        passing ``-x_{u, item_id}`` as the additive user bias term.

        Parameters
        ----------
        user_or_items : int
            Zero-based user index.
        item_id : int
            Target zero-based item index.
        top_k : int, default=5
            Maximum number of contributing latent factors to return.

        Returns
        -------
        FactorExplanation
            Exact additive latent-factor explanation.
        """
        import numpy as np

        from .graph_prior import _factor_explanation_from_rust

        self._require_fitted()
        uid = ensure_scalar_id(user_or_items, self._n_users, "user_id")
        target = ensure_scalar_id(item_id, self._n_items, "item_id")
        k = ensure_nonneg_int(top_k, "top_k", negative_msg="top_k must be >= 0.")

        lo, hi = int(self._fit_indptr[uid]), int(self._fit_indptr[uid + 1])
        u_ix = self._fit_indices[lo:hi]
        u_val = self._fit_data[lo:hi]
        dim = int(self.item_weights.shape[1])
        if u_ix.size > 0 and dim > 0:
            user_proj = np.ascontiguousarray(u_val @ self.item_weights[u_ix], dtype=np.float32)
            # Zero-diagonal constraint W = A @ A^T - I subtracts x_{u, target} from dot(x_u @ A, A[target]).
            self_weight = float(np.sum(u_val[u_ix == target], dtype=np.float64))
        else:
            user_proj = np.zeros(dim, dtype=np.float32)
            self_weight = 0.0

        raw = _rust.explain_factor_score(
            user_proj,
            np.ascontiguousarray(self.item_weights[target], dtype=np.float32),
            top_k=k,
            bias=-self_weight,
            item_id=target,
            sort_by_abs=True,
        )
        return _factor_explanation_from_rust(raw, target, item_labels=self._item_labels)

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
        return graph_recommend(
            self,
            _rust.elsa_recommend_items,
            (self.item_weights,),
            user_id,
            n,
            exclude_seen,
            active_items,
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
            ``(item_ids, scores)`` sorted by descending score.
        """
        return graph_recommend_from_items(
            self,
            _rust.elsa_recommend_items,
            (self.item_weights,),
            items,
            n,
            exclude_seen,
            weights,
            active_items,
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
            _rust.elsa_recommend_batch,
            (self.item_weights,),
            user_ids,
            n,
            exclude_seen,
            active_items,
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
        return graph_similar(self, _rust.elsa_similar_items, (self.item_weights,), item_id, n, active_items)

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
            _rust.elsa_similar_items_batch,
            (self.item_weights,),
            item_ids,
            n,
            active_items,
        )

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Compute exact ELSA scores for an explicit list of candidate items.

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
        return graph_score_candidates(self, _rust.elsa_score_candidates, (self.item_weights,), user_id, candidate_ids)

    @property
    def item_factors(self) -> Any:
        """Unit-row-normalized item factor matrix of shape ``(n_items, n_factors)``."""
        self._require_fitted()
        return self.item_weights
