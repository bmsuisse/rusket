"""Incremental Principal Component Analysis (IPCA) backed by Rust."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from .._rusket import RustIncrementalPCA
from .pca import _as_2d_f32

__all__ = ["IncrementalPCA"]


class IncrementalPCA:
    """Incremental Principal Component Analysis (IPCA).

    Linear dimensionality reduction using Singular Value Decomposition of the
    data, keeping only the most significant singular vectors to project the
    data to a lower dimensional space. The input data is centered but not scaled
    for each feature before applying the SVD.

    Depends on a custom fast Rust implementation for online SVD aggregation,
    enabling out-of-core scaling for extremely large datasets.

    Parameters
    ----------
    n_components : int
        Number of components to keep.
    batch_size : int or None, default=None
        The number of samples to use for each batch. Only used when calling
        ``fit``. If ``None``, defaults to ``max(5 * n_features, 1024)``.

    Attributes
    ----------
    components_ : np.ndarray
        Principal axes in feature space, shape ``(n_components, n_features)``.
    singular_values_ : np.ndarray
        Singular values corresponding to each of the selected components.
    mean_ : np.ndarray
        Per-feature empirical mean estimated from the training set.
    explained_variance_ : np.ndarray
        The amount of variance explained by each of the selected components.
    explained_variance_ratio_ : np.ndarray
        Percentage of variance explained by each of the selected components.
    n_samples_seen_ : int
        The number of samples processed by the estimator.
    """

    def __init__(self, n_components: int, batch_size: int | None = None) -> None:
        self.n_components = n_components
        self.batch_size = batch_size
        self._state: RustIncrementalPCA | None = None
        self.n_samples_seen_: int = 0

    def __repr__(self) -> str:
        return f"IncrementalPCA(n_components={self.n_components}, batch_size={self.batch_size})"

    def _require_state(self) -> RustIncrementalPCA:
        if self._state is None or self.n_samples_seen_ == 0:
            raise RuntimeError("IncrementalPCA has not been fitted yet. Call .fit() or .partial_fit() first.")
        return self._state

    def partial_fit(self, X: npt.NDArray[Any], y: Any = None) -> IncrementalPCA:
        """Incremental fit with ``X``. All of ``X`` is processed as a single batch.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data batch.
        y : Any, default=None
            Ignored.

        Returns
        -------
        self : IncrementalPCA
            Returns the instance itself.
        """
        batch = _as_2d_f32(X)
        if self._state is None:
            self._state = RustIncrementalPCA(self.n_components, batch.shape[1])
        self._state.partial_fit(batch)
        self.n_samples_seen_ = int(self._state.n_samples_seen)
        return self

    def fit(self, X: npt.NDArray[Any], y: Any = None) -> IncrementalPCA:
        """Fit the model with ``X``, using minibatches of size ``batch_size``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : Any, default=None
            Ignored.

        Returns
        -------
        self : IncrementalPCA
            Returns the instance itself.
        """
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
        n_rows, n_cols = arr.shape
        step = self.batch_size or max(5 * n_cols, 1024)
        for start in range(0, n_rows, step):
            self.partial_fit(arr[start : start + step])
        return self

    def transform(self, X: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        """Apply dimensionality reduction to ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to project.

        Returns
        -------
        X_new : np.ndarray of shape (n_samples, n_components)
            Projected data.
        """
        state = self._require_state()
        mat = _as_2d_f32(X)
        return np.dot(mat - state.mean, state.components.T)

    def fit_transform(self, X: npt.NDArray[Any], y: Any = None) -> npt.NDArray[np.float32]:
        """Fit the model with ``X`` and apply dimensionality reduction on ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : Any, default=None
            Ignored.

        Returns
        -------
        X_new : np.ndarray of shape (n_samples, n_components)
            Projected data.
        """
        return self.fit(X, y).transform(X)

    @property
    def components_(self) -> npt.NDArray[np.float32]:
        """Principal axes in feature space, representing the directions of maximum variance."""
        return self._require_state().components

    @property
    def singular_values_(self) -> npt.NDArray[np.float32]:
        """Singular values corresponding to each of the selected components."""
        return self._require_state().singular_values

    @property
    def mean_(self) -> npt.NDArray[np.float32]:
        """Per-feature empirical mean estimated from the training set."""
        return self._require_state().mean

    @property
    def explained_variance_(self) -> npt.NDArray[np.float32]:
        """Variance explained by each of the selected components."""
        return self._require_state().explained_variance

    @property
    def explained_variance_ratio_(self) -> npt.NDArray[np.float32]:
        """Fraction of total variance explained by each of the selected components."""
        return self._require_state().explained_variance_ratio
