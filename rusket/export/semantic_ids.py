"""SemanticIDTokenizer / RQKMeans — Pure-Rust RQ-KMeans & PRQ-KMeans tokenizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..model._persistence import PersistenceMixin


class SemanticIDTokenizer(PersistenceMixin):
    """Hierarchical Semantic ID tokenizer using pure-Rust **RQ-KMeans** / **PRQ-KMeans**.

    Maps dense item/content embeddings (e.g. from ``ALS``, ``LightGCN``, ``ContentBased``,
    or external embedding models) into discrete hierarchical code tuples compatible with
    generative recommendation architectures (TIGER, OneRec, GRID).

    Parameters
    ----------
    n_levels : int, default=3
        Number of residual quantization levels.
    codebook_size : int, default=256
        Number of centroids per level.
    max_iter : int, default=25
        Maximum Lloyd iterations per level.
    projected : bool, default=True
        If ``True``, uses **PRQ-KMeans** (L2-normalization, global mean removal,
        and orthogonal residual projection). If ``False``, uses classic RQ-KMeans.
    deduplicate : bool, default=False
        If ``True``, ``encode()`` defaults to collision-free tuples via ``encode_unique()``.
    seed : int, default=42
        Deterministic PRNG seed.
    """

    def __init__(
        self,
        n_levels: int = 3,
        codebook_size: int = 256,
        max_iter: int = 25,
        projected: bool = True,
        deduplicate: bool = False,
        seed: int = 42,
    ) -> None:
        self.n_levels = int(n_levels)
        self.codebook_size = int(codebook_size)
        self.max_iter = int(max_iter)
        self.projected = bool(projected)
        self.deduplicate = bool(deduplicate)
        self.seed = int(seed)

        self._rust_model: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"SemanticIDTokenizer(n_levels={self.n_levels}, codebook_size={self.codebook_size}, "
            f"projected={self.projected}, deduplicate={self.deduplicate})"
        )

    def fit(self, embeddings: np.ndarray) -> SemanticIDTokenizer:
        """Fit residual codebooks on a 2-D float32 embedding matrix ``(n_samples, dim)``."""
        from .._rusket import rq_kmeans_fit  # type: ignore[attr-defined]

        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D embeddings array, got shape {arr.shape}.")
        self._rust_model = rq_kmeans_fit(
            arr,
            n_levels=self.n_levels,
            codebook_size=self.codebook_size,
            max_iter=self.max_iter,
            projected=self.projected,
            deduplicate=self.deduplicate,
            seed=self.seed,
        )
        self.fitted = True
        return self

    def encode(self, embeddings: np.ndarray, *, unique: bool | None = None) -> np.ndarray:
        """Encode embeddings into integer Semantic ID tuples."""
        self._check_fitted()
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        use_unique = self.deduplicate if unique is None else unique
        if use_unique:
            return np.asarray(self._rust_model.encode_unique(arr), dtype=np.int32)
        return np.asarray(self._rust_model.encode(arr), dtype=np.int32)

    def encode_unique(self, embeddings: np.ndarray) -> np.ndarray:
        """Encode embeddings into strictly collision-free tuples ``(n_samples, n_levels + 1)``."""
        self._check_fitted()
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        return np.asarray(self._rust_model.encode_unique(arr), dtype=np.int32)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Decode Semantic ID tuples ``(n_samples, n_levels)`` back to dense vectors."""
        self._check_fitted()
        arr = np.ascontiguousarray(codes, dtype=np.int32)
        return np.asarray(self._rust_model.decode(arr), dtype=np.float32)

    def reconstruction_error(self, embeddings: np.ndarray) -> float:
        """Return mean squared reconstruction error on ``embeddings``."""
        self._check_fitted()
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        return float(self._rust_model.reconstruction_error(arr))

    @property
    def codebooks_(self) -> list[np.ndarray]:
        """List of ``n_levels`` codebook arrays, each of shape ``(codebook_size, dim)``."""
        self._check_fitted()
        return [np.asarray(cb, dtype=np.float32) for cb in self._rust_model.codebooks()]

    def _check_fitted(self) -> None:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Tokenizer has not been fitted. Call .fit() first.")


RQKMeans = SemanticIDTokenizer
