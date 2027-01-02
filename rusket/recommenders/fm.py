"""Factorization Machines (FM) for Context-aware Recommendation."""

from __future__ import annotations

import typing
from typing import Any

from .. import _rusket as _rust
from ..model import BaseModel


def _to_feature_csr(X: Any) -> tuple[Any, int, int]:
    import numpy as np
    from scipy import sparse as sp

    from .._internal._validation import canonicalize_csr

    if sp.issparse(X):
        csr = canonicalize_csr(X, dtype=np.float32)
    elif isinstance(X, np.ndarray):
        csr = canonicalize_csr(sp.csr_matrix(X.astype(np.float32)), dtype=np.float32)
    else:
        raise TypeError(f"Expected scipy sparse matrix or numpy array for X, got {type(X)}")
    n_samples, n_features = typing.cast(tuple[int, int], csr.shape)
    return csr, n_samples, n_features


class FM(BaseModel):
    """Factorization Machines (FM) context-aware model for predictive tasks (e.g. CTR).

    This model supports binary classification tasks using Log Loss (Binary Cross Entropy).
    Inputs should be formatted as a scipy sparse CSR matrix where features are binary (0/1).
    Each row is a sample consisting of User, Item, and Context features.

    Parameters
    ----------
    factors : int
        Number of latent factors for the cross terms (default: 8).
    learning_rate : float
        SGD learning rate (default: 0.05).
    regularization : float
        L2 regularization weight (default: 0.01).
    iterations : int
        Number of training epochs (default: 100).
    seed : int
        Random seed for SGD sampling (default: 42).
    verbose : bool
        Whether to print training progress (default: False).
    use_gpu : bool
        If True, use GPU acceleration (CuPy or PyTorch) for recommendation.
        Falls back to CPU if no GPU backend found. Default False.
    """

    def __init__(
        self,
        factors: int = 8,
        learning_rate: float = 0.05,
        regularization: float = 0.01,
        iterations: int = 100,
        seed: int = 42,
        verbose: int = 0,
        use_cuda: bool | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = kwargs.pop("use_gpu", use_cuda)
        from .._internal._config import _resolve_cuda
        from ..model._base import _reject_unknown_kwargs

        _reject_unknown_kwargs(f"{type(self).__name__}.__init__", kwargs)
        super().__init__()
        self.factors = factors
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.iterations = iterations
        self.seed = seed
        self.verbose = verbose
        self.use_cuda = _resolve_cuda(resolved)

        self.w0_: float | None = None
        self.w_: Any = None
        self.v_: Any = None
        self._n_features: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"FM(factors={self.factors}, learning_rate={self.learning_rate}, "
            f"regularization={self.regularization}, iterations={self.iterations})"
        )

    @classmethod
    def from_transactions(cls, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("FM requires an explicit feature matrix. Use .fit(X, y) instead.")

    def fit(self, X: Any, y: Any) -> FM:
        """Fit the FM model to Context-aware Data.

        Parameters
        ----------
        X : scipy.sparse.csr_matrix or numpy array
            Sparse binary feature matrix of shape (n_samples, n_features).
            Each row represents a single interaction with all its context features.
        y : numpy.ndarray
            Binary target labels (0.0 or 1.0) of shape (n_samples,).
        """
        import numpy as np

        if self.fitted:
            raise RuntimeError("Model is already fitted.")
        csr, n_samples, n_features = _to_feature_csr(X)
        target = np.asarray(y, dtype=np.float32)
        if len(target) != n_samples:
            raise ValueError(f"X has {n_samples} samples but y has {len(target)} labels.")

        self.w0_, self.w_, self.v_ = _rust.fm_fit(
            np.asarray(csr.indptr, dtype=np.int64),
            np.asarray(csr.indices, dtype=np.int32),
            target,
            n_samples,
            n_features,
            self.factors,
            self.learning_rate,
            self.regularization,
            self.iterations,
            self.seed,
            bool(self.verbose),
        )
        self._n_features = n_features
        self.fitted = True
        return self

    def predict_proba(self, X: Any) -> Any:
        """Predict the probability (CTR) of interactions.

        Parameters
        ----------
        X : scipy.sparse.csr_matrix or numpy array
            Sparse binary feature matrix of shape (n_samples, n_features).

        Returns
        -------
        numpy.ndarray
            Predicted probabilities of shape (n_samples,).
        """
        import numpy as np

        if not self.fitted or self.w0_ is None or self.w_ is None or self.v_ is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
        csr, n_samples, n_features = _to_feature_csr(X)
        if n_features != self._n_features:
            raise ValueError(f"X has {n_features} features, but model expects {self._n_features}.")
        return _rust.fm_predict(
            np.asarray(csr.indptr, dtype=np.int64),
            np.asarray(csr.indices, dtype=np.int32),
            self.w0_,
            self.w_,
            self.v_,
            self.factors,
            n_samples,
        )

    def predict(self, X: Any) -> Any:
        """Alias for :meth:`predict_proba`."""
        return self.predict_proba(X)
