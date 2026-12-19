from __future__ import annotations

import numpy as np

from .._rusket import AnnIndex as _AnnIndex

_VALID_METRICS = ("euclidean", "cosine", "inner_product")


class ApproximateNearestNeighbors:
    """Approximate Nearest Neighbors using Random Projection Forests.

    Wraps the native Rust implementation of Random Projection Forests for fast
    approximate nearest neighbor search. Builds multiple trees and queries them
    in parallel to achieve high recall with low latency.

    Parameters
    ----------
    n_trees : int, default=10
        Number of random projection trees to build. More trees increase recall
        at the cost of memory and build time.
    leaf_size : int, default=30
        Maximum number of points in a leaf node.
    seed : int, default=42
        Random seed for reproducibility.
    metric : {"euclidean", "cosine", "inner_product"}, default="euclidean"
        Distance or similarity metric used by the underlying Rust index.
    """

    def __init__(
        self,
        n_trees: int = 10,
        leaf_size: int = 30,
        seed: int = 42,
        metric: str = "euclidean",
    ) -> None:
        if metric not in _VALID_METRICS:
            raise ValueError(f"Unknown metric {metric!r}. Must be one of {_VALID_METRICS}.")
        self.n_trees = n_trees
        self.leaf_size = leaf_size
        self.seed = seed
        self.metric = metric
        self._index = None

    @property
    def fitted(self) -> bool:
        """Whether the index has been built via :meth:`fit`."""
        return self._index is not None

    def __repr__(self) -> str:
        return (
            f"ApproximateNearestNeighbors("
            f"n_trees={self.n_trees}, leaf_size={self.leaf_size}, "
            f"seed={self.seed}, metric={self.metric!r}, fitted={self.fitted})"
        )

    def fit(self, X: np.ndarray) -> ApproximateNearestNeighbors:
        """Build the index on the data matrix ``X``.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training points. Data is not copied if it is already C-contiguous
            ``float32``; otherwise a copy is made.

        Returns
        -------
        self : ApproximateNearestNeighbors
            The fitted index instance.
        """
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        self._index = _AnnIndex(
            data=X,
            n_trees=self.n_trees,
            leaf_size=self.leaf_size,
            seed=self.seed,
            metric=self.metric,
        )
        return self

    def kneighbors(
        self,
        X: np.ndarray,
        n_neighbors: int,
        search_k: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find the K-nearest neighbors of query points in ``X``.

        Parameters
        ----------
        X : ndarray of shape (n_queries, n_features)
            Query points.
        n_neighbors : int
            Number of neighbors to return per query point.
        search_k : int | None, default=None
            Maximum number of nodes to search across all trees. Higher values
            yield better recall at the cost of search time. If ``None``,
            defaults to ``n_neighbors * n_trees * 2``.

        Returns
        -------
        indices : ndarray of shape (n_queries, n_neighbors)
            Indices of the nearest neighbors.
        distances : ndarray of shape (n_queries, n_neighbors)
            Distances to the nearest neighbors under the configured metric.
        """
        if self._index is None:
            raise RuntimeError("Index has not been built. Call fit() first.")

        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        indices, distances = self._index.kneighbors(X, n_neighbors, search_k)
        return indices, distances
