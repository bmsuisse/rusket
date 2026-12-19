"""SANSA (Scalable Approximations of Negative-weight Shallow Autoencoders) recommender."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust  # type: ignore
from ..model import ImplicitRecommender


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
        super().__init__(data=None, **kwargs)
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
            print(f"SANSA fitting ({n_users} x {n_items}, l2={self.l2}) via Rust...")

        (
            w1_indptr,
            w1_indices,
            w1_data,
            w2_indptr,
            w2_indices,
            w2_data,
            diag_inv,
        ) = _rust.sansa_fit(  # type: ignore[attr-defined]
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

        self.w1_indptr = w1_indptr
        self.w1_indices = w1_indices
        self.w1_data = w1_data
        self.w2_indptr = w2_indptr
        self.w2_indices = w2_indices
        self.w2_data = w2_data
        self.diag_inv = diag_inv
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

        ids, scores = _rust.sansa_recommend_items(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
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
        ids, scores = _rust.sansa_recommend_batch(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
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

        ids, scores = _rust.sansa_similar_items(  # type: ignore[attr-defined]
            self.w1_indptr,
            self.w1_indices,
            self.w1_data,
            self.w2_indptr,
            self.w2_indices,
            self.w2_data,
            self.diag_inv,
            item_id,
            n,
        )
        return np.asarray(ids), np.asarray(scores)

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
