"""Incremental Principal Component Analysis (IPCA) backed by Rust."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from .._rusket import RustIncrementalPCA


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
        self._ipca: RustIncrementalPCA | None = None
        self.n_samples_seen_: int = 0

    def __repr__(self) -> str:
        return f"IncrementalPCA(n_components={self.n_components}, batch_size={self.batch_size})"

    def _check_fitted(self) -> RustIncrementalPCA:
        if self._ipca is None or self.n_samples_seen_ == 0:
            raise RuntimeError("IncrementalPCA has not been fitted yet. Call .fit() or .partial_fit() first.")
        return self._ipca

    def partial_fit(self, X: npt.NDArray[Any], y: Any = None) -> IncrementalPCA:  # noqa: ARG002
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
        arr = np.ascontiguousarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
        n_features = arr.shape[1]

        if self._ipca is None:
            self._ipca = RustIncrementalPCA(self.n_components, n_features)

        self._ipca.partial_fit(arr)
        self.n_samples_seen_ = int(self._ipca.n_samples_seen)
        return self

    def fit(self, X: npt.NDArray[Any], y: Any = None) -> IncrementalPCA:  # noqa: ARG002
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
        n_samples, n_features = arr.shape
        batch_size = self.batch_size or max(5 * n_features, 1024)

        for i in range(0, n_samples, batch_size):
            self.partial_fit(arr[i : i + batch_size])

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
        self._check_fitted()
        arr = np.ascontiguousarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
        return np.dot(arr - self.mean_, self.components_.T)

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
        return self._check_fitted().components

    @property
    def singular_values_(self) -> npt.NDArray[np.float32]:
        """Singular values corresponding to each of the selected components."""
        return self._check_fitted().singular_values

    @property
    def mean_(self) -> npt.NDArray[np.float32]:
        """Per-feature empirical mean estimated from the training set."""
        return self._check_fitted().mean

    @property
    def explained_variance_(self) -> npt.NDArray[np.float32]:
        """Variance explained by each of the selected components."""
        return self._check_fitted().explained_variance

    @property
    def explained_variance_ratio_(self) -> npt.NDArray[np.float32]:
        """Fraction of total variance explained by each of the selected components."""
        return self._check_fitted().explained_variance_ratio
