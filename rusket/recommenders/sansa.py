"""SANSA (Scalable Approximations of Negative-weight Shallow Autoencoders) recommender."""

from __future__ import annotations

from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender
from ._linear_graph_ops import (
    graph_recommend,
    graph_recommend_batch,
    graph_recommend_from_items,
    graph_score_candidates,
    graph_similar,
    graph_similar_batch,
    resolve_csr_matrix,
)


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

    def _state(self) -> tuple[Any, ...]:
        return (
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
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
        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(self, interactions)
        if self.verbose:
            print(f"SANSA fitting ({n_users} x {n_items}, l2={self.l2}) via Rust...")
        (
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
        ) = _rust.sansa_fit(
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
        return graph_recommend(
            self,
            _rust.sansa_recommend_items,
            self._state(),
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
            _rust.sansa_recommend_items,
            self._state(),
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
            _rust.sansa_recommend_batch,
            self._state(),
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
        return graph_similar(self, _rust.sansa_similar_items, self._state(), item_id, n, active_items)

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
        return graph_similar_batch(self, _rust.sansa_similar_items_batch, self._state(), item_ids, n, active_items)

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
        return graph_score_candidates(self, _rust.sansa_score_candidates, self._state(), user_id, candidate_ids)
