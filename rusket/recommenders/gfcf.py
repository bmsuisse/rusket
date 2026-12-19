"""GF-CF (Graph Signal Processing / Linear Graph Convolution) recommender."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust  # type: ignore
from ..model import ImplicitRecommender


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
        super().__init__(data=None, **kwargs)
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
        return (
            f"GFCF(factors={self.factors}, alpha={self.alpha}, "
            f"n_iter={self.n_iter}, seed={self.seed})"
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
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")

        import numpy as np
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
        csr.eliminate_zeros()

        n_users, n_items = typing.cast(tuple[int, int], csr.shape)
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        if self.verbose:
            print(f"GFCF fitting ({n_users} x {n_items}, factors={self.factors}, alpha={self.alpha}) via Rust...")

        (
            user_norm,
            item_norm,
            v_k,
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
        ) = _rust.gfcf_fit(  # type: ignore[attr-defined]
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

        self.user_norm = user_norm
        self.item_norm = item_norm
        self.v_k = v_k
        self.a_norm_indptr = a_norm_indptr
        self.a_norm_indices = a_norm_indices
        self.a_norm_data = a_norm_data
        self.a_norm_t_indptr = a_norm_t_indptr
        self.a_norm_t_indices = a_norm_t_indices
        self.a_norm_t_data = a_norm_t_data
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

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` sorted by descending score.
        """
        import numpy as np

        self._check_fitted()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")

        if exclude_seen:
            exc_indptr = self._fit_indptr
            exc_indices = self._fit_indices
        else:
            exc_indptr = np.zeros(self._n_users + 1, dtype=np.int64)
            exc_indices = np.array([], dtype=np.int32)

        ids, scores = _rust.gfcf_recommend_items(  # type: ignore[attr-defined]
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
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            user_id,
            n,
            exc_indptr,
            exc_indices,
        )
        return np.asarray(ids), np.asarray(scores)

    def recommend_batch(
        self,
        user_ids: Any,
        n: int = 10,
        exclude_seen: bool = True,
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

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` arrays for the requested users.
        """
        import numpy as np

        self._check_fitted()
        u_arr = np.asarray(user_ids, dtype=np.int64)
        ids, scores = _rust.gfcf_recommend_batch(  # type: ignore[attr-defined]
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
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            u_arr,
            n,
            bool(exclude_seen),
        )
        return np.asarray(ids), np.asarray(scores)

    def similar_items(self, item_id: int, n: int = 10) -> tuple[Any, Any]:
        """Return the top-N most similar items to ``item_id``.

        Parameters
        ----------
        item_id : int
            Zero-based item index.
        n : int, default=10
            Number of similar items to return.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` excluding ``item_id``.
        """
        import numpy as np

        self._check_fitted()
        if item_id < 0 or item_id >= self._n_items:
            raise ValueError(f"item_id {item_id} is out of bounds for model with {self._n_items} items.")

        ids, scores = _rust.gfcf_similar_items(  # type: ignore[attr-defined]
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
            item_id,
            n,
        )
        return np.asarray(ids), np.asarray(scores)

    @property
    def item_factors(self) -> Any:
        """Right singular vectors ``V_k`` of shape ``(n_items, n_factors)``."""
        self._check_fitted()
        return self.v_k

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
