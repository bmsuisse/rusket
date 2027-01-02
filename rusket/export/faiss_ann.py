"""FAISS-based Approximate Nearest Neighbor index for latent factor retrieval.

This is an **optional** module — requires ``pip install faiss-cpu`` or ``faiss-gpu``.
For a zero-dependency alternative, use :class:`rusket.ApproximateNearestNeighbors`
which uses a native Rust random-projection forest.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def _require_faiss() -> Any:
    try:
        return importlib.import_module("faiss")
    except ImportError as exc:
        raise ImportError(
            "FAISS is required for this feature. Install it via `pip install faiss-cpu` or `faiss-gpu`."
        ) from exc


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / safe, dtype=np.float32)


class FAISSIndex:
    """Wrapper around a FAISS index for sub-millisecond top-K retrieval.

    Parameters
    ----------
    index_type : str
        Index type to build. One of:

        - ``"flat"`` — exact brute-force (baseline, no approximation)
        - ``"hnsw"`` — Hierarchical Navigable Small Worlds (recommended)
        - ``"ivfflat"`` — Inverted File with flat quantizer
        - ``"ivfpq"`` — Inverted File with Product Quantization (smallest memory)

    hnsw_m : int
        Number of neighbors per HNSW layer (default 32). Higher = better recall
        but slower build.
    hnsw_ef_construction : int
        Search depth during construction (default 200).
    hnsw_ef_search : int
        Search depth during query (default 128). Higher = better recall.
    nlist : int
        Number of Voronoi cells for IVF indexes (default 100).
    nprobe : int
        Number of cells to search for IVF indexes (default 10).
    pq_m : int
        Number of sub-quantizers for IVF-PQ (default 8).
    """

    def __init__(
        self,
        index_type: str = "hnsw",
        hnsw_m: int = 32,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 128,
        nlist: int = 100,
        nprobe: int = 10,
        pq_m: int = 8,
        normalize: bool = False,
    ) -> None:
        self.index_type = index_type
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef_search = hnsw_ef_search
        self.nlist = nlist
        self.nprobe = nprobe
        self.pq_m = pq_m
        self.normalize = normalize
        self._index: Any = None
        self._dim: int = 0

    def build(self, factors: np.ndarray) -> FAISSIndex:
        """Build the FAISS index from a factor matrix.

        Parameters
        ----------
        factors : ndarray of shape (n, d)
            The latent factor matrix (e.g. ``model.item_factors``).

        Returns
        -------
        self
        """
        faiss = _require_faiss()
        mat = np.ascontiguousarray(factors, dtype=np.float32)
        if self.normalize:
            mat = _unit_rows(mat)
        n_rows, dim = mat.shape
        self._dim = dim

        if self.index_type == "flat":
            idx = faiss.IndexFlatIP(dim)
        elif self.index_type == "hnsw":
            idx = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.hnsw_ef_construction
            idx.hnsw.efSearch = self.hnsw_ef_search
        elif self.index_type in ("ivfflat", "ivfpq"):
            cells = min(self.nlist, n_rows // 2) if n_rows > 1 else 1
            quantizer = faiss.IndexFlatIP(dim)
            if self.index_type == "ivfflat":
                idx = faiss.IndexIVFFlat(quantizer, dim, cells, faiss.METRIC_INNER_PRODUCT)
            else:
                idx = faiss.IndexIVFPQ(quantizer, dim, cells, min(self.pq_m, dim), 8, faiss.METRIC_INNER_PRODUCT)
            idx.nprobe = self.nprobe
            idx.train(mat)
        else:
            raise ValueError(
                f"Unknown index_type: '{self.index_type}'. Must be one of: 'flat', 'hnsw', 'ivfflat', 'ivfpq'."
            )

        idx.add(mat)
        self._index = idx
        return self

    def query(self, vectors: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Find the top-K nearest items for each query vector.

        Parameters
        ----------
        vectors : ndarray of shape (n_queries, d) or (d,)
            Query vector(s). For ALS, this is typically ``model.user_factors[uid]``.
        k : int
            Number of nearest neighbors to return.

        Returns
        -------
        ids : ndarray of shape (n_queries, k)
            Indices of the nearest items.
        scores : ndarray of shape (n_queries, k)
            Inner-product scores (higher = more similar).
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build() first.")
        q = np.ascontiguousarray(vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.ndim != 2:
            raise ValueError(f"Expected 1D or 2D query array, got shape {q.shape}.")
        if q.shape[1] != self._dim:
            raise ValueError(f"Query dimension mismatch: expected {self._dim}, got {q.shape[1]}.")
        if self.normalize:
            q = _unit_rows(q)
        scores, ids = self._index.search(q, k)
        return ids.astype(np.int32), scores.astype(np.float32)

    def save(self, path: str) -> None:
        """Save the index to disk."""
        faiss = _require_faiss()
        if self._index is None:
            raise RuntimeError("Index not built. Call build() first.")
        faiss.write_index(self._index, path)

    @classmethod
    def load(cls, path: str, *, normalize: bool = False) -> FAISSIndex:
        """Load a serialized FAISS index from disk."""
        faiss = _require_faiss()
        obj = cls(normalize=normalize)
        obj._index = faiss.read_index(path)
        obj._dim = obj._index.d
        return obj


def build_faiss_index(
    factors: np.ndarray,
    index_type: str = "hnsw",
    **kwargs: Any,
) -> FAISSIndex:
    """Build a FAISS index from a latent factor matrix.

    Convenience function — equivalent to ``FAISSIndex(index_type, **kwargs).build(factors)``.

    Parameters
    ----------
    factors : ndarray of shape (n, d)
        Latent factor matrix.
    index_type : str
        One of ``"flat"``, ``"hnsw"``, ``"ivfflat"``, ``"ivfpq"``.
    **kwargs
        Passed to :class:`FAISSIndex`.

    Returns
    -------
    FAISSIndex
    """
    return FAISSIndex(index_type=index_type, **kwargs).build(factors)
