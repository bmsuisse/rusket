"""RP3beta (3-step bipartite random walk) collaborative filtering recommender."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust  # type: ignore
from ..model import ImplicitRecommender


class RP3Beta(ImplicitRecommender):
    """RP3beta graph-based implicit collaborative filtering recommender.

    Computes the 3-step bipartite random walk transition probabilities
    ``P_ui = A_ui / d_u`` and ``P_iu = A_ui / d_i``, then builds the
    popularity-debiased sparse item-item similarity matrix:

    .. math::

        W_{ij} = \\frac{(P_{iu}^T P_{ui})_{ij}^{\\alpha}}{d_j^{\\beta}}, \\quad i \\neq j

    Parameters
    ----------
    alpha : float, default=0.85
        Exponent applied to the 3-step random walk transition probabilities.
    beta : float, default=0.4
        Popularity debiasing exponent applied to destination item degrees.
    top_k : int, default=100
        Maximum number of neighbors retained per item row.
    normalize_similarity : bool, default=False
        If True, L1-normalize each row of the similarity matrix after top-K pruning.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        alpha: float = 0.85,
        beta: float = 0.4,
        top_k: int = 100,
        normalize_similarity: bool = False,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(data=None, **kwargs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.top_k = int(top_k)
        self.normalize_similarity = bool(normalize_similarity)
        self.verbose = verbose

        self.w_indptr: Any = None
        self.w_indices: Any = None
        self.w_data: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._fit_data: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"RP3Beta(alpha={self.alpha}, beta={self.beta}, "
            f"top_k={self.top_k}, normalize_similarity={self.normalize_similarity})"
        )

    def fit(self, interactions: Any = None) -> RP3Beta:
        """Fit the RP3beta similarity graph on the user-item interaction matrix.

        Parameters
        ----------
        interactions : scipy.sparse matrix or numpy.ndarray, optional
            Interaction matrix of shape ``(n_users, n_items)``. If None, uses
            the matrix prepared by :meth:`from_transactions`.

        Returns
        -------
        RP3Beta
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
            print(f"RP3Beta fitting ({n_users} x {n_items}) via Rust...")

        w_indptr, w_indices, w_data = _rust.rp3beta_fit(  # type: ignore[attr-defined]
            indptr,
            indices,
            data,
            n_users,
            n_items,
            self.alpha,
            self.beta,
            self.top_k,
            self.normalize_similarity,
        )

        self.w_indptr = w_indptr
        self.w_indices = w_indices
        self.w_data = w_data
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
        self._fit_data = data
        self.fitted = True

        if self.verbose:
            print("RP3Beta fit complete.")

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

        ids, scores = _rust.rp3beta_recommend_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            user_id,
            n,
            exc_indptr,
            exc_indices,
            self._n_items,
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
        ids, scores = _rust.rp3beta_recommend_batch(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            self._fit_indptr,
            self._fit_indices,
            self._fit_data,
            u_arr,
            n,
            bool(exclude_seen),
            self._n_items,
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

        ids, scores = _rust.rp3beta_similar_items(  # type: ignore[attr-defined]
            self.w_indptr,
            self.w_indices,
            self.w_data,
            item_id,
            n,
            self._n_items,
        )
        return np.asarray(ids), np.asarray(scores)

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
