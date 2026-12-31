"""Bayesian Personalized Ranking (BPR) implicit recommender."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust
from ..model import ImplicitRecommender


class BPR(ImplicitRecommender):
    """Bayesian Personalized Ranking (BPR) model for implicit feedback.

    BPR optimizes for ranking rather than reconstruction error (like ALS).
    It works by drawing positive items the user interacted with, and negative items
    they haven't, and adjusting latent factors to ensure the positive item scores higher.

    Parameters
    ----------
    factors : int
        Number of latent factors (default: 64).
    learning_rate : float
        SGD learning rate (default: 0.05).
    regularization : float
        L2 regularization weight (default: 0.01).
    iterations : int
        Number of passes over the entire interaction dataset (default: 150).
    seed : int
        Random seed for Hogwild! SGD sampling (default: 42).
    use_cuda : bool
        If True, use CUDA acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no CUDA backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.05,
        regularization: float = 0.01,
        iterations: int = 150,
        seed: int = 42,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        _use_cuda = kwargs.pop("use_gpu", use_cuda)  # backward compat
        super().__init__(**kwargs)
        self.factors = factors
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        from .._internal._config import _resolve_cuda

        self.use_cuda = _resolve_cuda(_use_cuda)
        self._user_factors: Any = None
        self._item_factors: Any = None
        self._n_users: int = 0
        self._n_items: int = 0
        self._fit_indptr: Any = None
        self._fit_indices: Any = None
        self._user_labels: list[Any] | None = None
        self._item_labels: list[Any] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"BPR(factors={self.factors}, learning_rate={self.learning_rate}, "
            f"regularization={self.regularization}, iterations={self.iterations})"
        )

    def fit(self, interactions: Any = None) -> BPR:
        """Fit the BPR model to the user-item interaction matrix.

        Parameters
        ----------
        interactions : sparse matrix or numpy array, optional
            If None, uses the matrix prepared by ``from_transactions()``.

        Raises
        ------
        RuntimeError
            If the model is already fitted.
        TypeError
            If the input matrix is not a recognizable sparse matrix or numpy array.
        ArithmeticError
            If ``interactions`` contains non-finite (``NaN`` or ``Inf``) values.
        """
        if interactions is None:
            interactions = getattr(self, "_prepared_interactions", None)
            if interactions is None:
                raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
        import numpy as np
        from scipy import sparse as sp

        from .._internal._validation import canonicalize_csr

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if sp.issparse(interactions):
            csr = canonicalize_csr(interactions, dtype=np.float32)
        elif isinstance(interactions, np.ndarray):
            csr = sp.csr_matrix(interactions.astype(np.float32))
            csr.eliminate_zeros()
        else:
            raise TypeError(f"Expected scipy sparse matrix or numpy array, got {type(interactions)}")

        n_users, n_items = typing.cast(tuple[int, int], csr.shape)
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int32)
        data = np.asarray(csr.data, dtype=np.float32)

        self._user_factors, self._item_factors = _rust.bpr_fit_implicit(
            indptr,
            indices,
            n_users,
            n_items,
            self.factors,
            self.learning_rate,
            self.regularization,
            self.iterations,
            self.seed,
            bool(self.verbose),
            data=data,
        )
        self._n_users = n_users
        self._n_items = n_items
        self._fit_indptr = indptr
        self._fit_indices = indices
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
        """Top-N items for a user."""
        import numpy as np

        self._check_fitted()
        if user_id < 0 or user_id >= self._n_users:
            raise ValueError(f"user_id {user_id} is out of bounds for model with {self._n_users} users.")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        active_mask = self._resolve_active_mask(active_items)
        if n == 0 or (active_mask is not None and not np.any(active_mask)):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        if self.use_cuda:
            from ..integrations.cuda import get_cuda_backend_safe, gpu_score_user

            gpu = get_cuda_backend_safe()
            if gpu is not None:
                backend, lib = gpu
                scores = gpu_score_user(
                    self._user_factors[user_id],
                    self._item_factors,
                    backend,
                    lib,
                )
                if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
                    start = self._fit_indptr[user_id]
                    end = self._fit_indptr[user_id + 1]
                    seen = self._fit_indices[start:end]
                    scores[seen] = -np.inf
                if active_mask is not None:
                    scores[~active_mask] = -np.inf
                from .._internal._validation import top_n_finite

                return top_n_finite(scores, n, index_dtype=np.int32)

        if exclude_seen and self._fit_indptr is not None and self._fit_indices is not None:
            exc_indptr = self._fit_indptr
            exc_indices = self._fit_indices
        else:
            exc_indptr = None
            exc_indices = None

        ids, scores = _rust.als_recommend_items(  # type: ignore[call-arg]
            self._user_factors,
            self._item_factors,
            user_id,
            n,
            exc_indptr,
            exc_indices,
            0.0,
            None,
            None,
            active_mask,
        )
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)

    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")

    @property
    def user_factors(self) -> Any:
        self._check_fitted()
        return self._user_factors

    @property
    def item_factors(self) -> Any:
        self._check_fitted()
        return self._item_factors
