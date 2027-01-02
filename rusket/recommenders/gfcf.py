"""GF-CF (Graph Signal Processing / Linear Graph Convolution) recommender."""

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


class GFCF(ImplicitRecommender):
    """Graph Signal Processing Collaborative Filtering (GF-CF).

    Implements Shen et al. (CIKM 2021), combining an exact sparse 2-hop linear
    graph filter on the degree-normalized bipartite adjacency
    :math:`A_{\\text{norm}} = D_U^{-1/2} R D_I^{-1/2}` with an ideal low-pass
    spectral filter computed via QR-stabilized randomized SVD:

    .. math::

        F = \\alpha (A_{\\text{norm}}^T A_{\\text{norm}}) + (1 - \\alpha) (V_k V_k^T)

    Parameters
    ----------
    factors : int, default=64
        Number of right singular vectors ``k`` retained for the low-pass filter.
    alpha : float, default=0.5
        Mixing weight in ``[0, 1]`` between the 2-hop linear filter and the
        low-pass spectral filter.
    n_iter : int, default=2
        Number of QR-stabilized power iterations in randomized SVD.
    seed : int, default=42
        Deterministic PRNG seed for the random Gaussian sketch.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        factors: int = 64,
        alpha: float = 0.5,
        n_iter: int = 2,
        seed: int = 42,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.factors = int(factors)
        self.alpha = float(alpha)
        self.n_iter = int(n_iter)
        self.seed = int(seed)
        self.verbose = verbose

        self.user_norm: Any = None
        self.item_norm: Any = None
        self.v_k: Any = None
        self.a_norm_indptr: Any = None
        self.a_norm_indices: Any = None
        self.a_norm_data: Any = None
        self.a_norm_t_indptr: Any = None
        self.a_norm_t_indices: Any = None
        self.a_norm_t_data: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return f"GFCF(factors={self.factors}, alpha={self.alpha}, n_iter={self.n_iter}, seed={self.seed})"

    def _state(self) -> tuple[Any, ...]:
        return (
            self.user_norm,
            self.item_norm,
            self.v_k,
            self.a_norm_indptr,
            self.a_norm_indices,
            self.a_norm_data,
            self.a_norm_t_indptr,
            self.a_norm_t_indices,
            self.a_norm_t_data,
            self.alpha,
        )

    def fit(self, interactions: Any = None) -> GFCF:
        """Fit the GF-CF graph filter model on the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix or numpy.ndarray, optional
            Interaction matrix of shape ``(n_users, n_items)``. If None, uses
            the matrix prepared by :meth:`from_transactions`.

        Returns
        -------
        GFCF
            The fitted recommender instance.
        """
        _, n_users, n_items, indptr, indices, data = resolve_csr_matrix(self, interactions)
        if self.verbose:
            print(f"GFCF fitting ({n_users} x {n_items}, factors={self.factors}, alpha={self.alpha}) via Rust...")
        (
            self.user_norm,
            self.item_norm,
            self.v_k,
            self.a_norm_indptr,
            self.a_norm_indices,
            self.a_norm_data,
            self.a_norm_t_indptr,
            self.a_norm_t_indices,
            self.a_norm_t_data,
        ) = _rust.gfcf_fit(
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.factors,
            self.alpha,
            self.n_iter,
            self.seed,
        )
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True
        if self.verbose:
            print("GFCF fit complete.")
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
            _rust.gfcf_recommend_items,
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
            _rust.gfcf_recommend_items,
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
            _rust.gfcf_recommend_batch,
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
        return graph_similar(self, _rust.gfcf_similar_items, self._state(), item_id, n, active_items)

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
        return graph_similar_batch(self, _rust.gfcf_similar_items_batch, self._state(), item_ids, n, active_items)

    def score_candidates(self, user_id: int, candidate_ids: Any) -> Any:
        """Compute exact GF-CF scores for an explicit list of candidate items.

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
        return graph_score_candidates(self, _rust.gfcf_score_candidates, self._state(), user_id, candidate_ids)

    @property
    def item_factors(self) -> Any:
        """Right singular vectors ``V_k`` of shape ``(n_items, n_factors)``."""
        self._require_fitted()
        return self.v_k
