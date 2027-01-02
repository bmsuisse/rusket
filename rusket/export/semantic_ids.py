"""SemanticIDTokenizer / RQKMeans — Pure-Rust RQ-KMeans & PRQ-KMeans tokenizer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..model._persistence import PersistenceMixin

__all__ = ["RQKMeans", "SemanticIDTokenizer", "to_prefix_tokens"]


def _as_2d(data: Any, dtype: Any, label: str) -> np.ndarray:
    arr = np.ascontiguousarray(data, dtype=dtype)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D {label} array, got shape {arr.shape}.")
    return arr


def to_prefix_tokens(
    codes: np.ndarray,
    *,
    n_levels: int | None = None,
    prefix: str = "sid",
    include_suffix: bool = False,
) -> list[list[str]]:
    """Convert Semantic ID code tuples into cumulative hierarchical prefix tokens.

    Each row emits ``["{prefix}_0_{c0}", "{prefix}_1_{c0}_{c1}", ...]`` across
    ``n_levels``, and appends ``"{prefix}_s_{c0}_..._{c_{L-1}}_{suffix}"`` when
    ``include_suffix=True``.

    Parameters
    ----------
    codes : array-like of shape (n_samples, stride)
        Integer Semantic ID matrix.
    n_levels : int | None, default=None
        Number of quantization levels to emit. When ``None``, defaults to
        ``stride - 1`` if ``include_suffix=True`` else ``stride``.
    prefix : str, default="sid"
        Token namespace prefix.
    include_suffix : bool, default=False
        Whether to append a disambiguation token using column ``n_levels``.

    Returns
    -------
    list[list[str]]
        Hierarchical token list per row.
    """
    from .._rusket import to_prefix_tokens as _rust_prefix_tokens  # type: ignore[attr-defined]

    mat = _as_2d(codes, np.int32, "codes")
    return _rust_prefix_tokens(mat, n_levels=n_levels, prefix=prefix, include_suffix=bool(include_suffix))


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

    def _require_model(self) -> Any:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Tokenizer has not been fitted. Call .fit() first.")
        return self._rust_model

    def fit(self, embeddings: np.ndarray) -> SemanticIDTokenizer:
        """Fit residual codebooks on a 2-D float32 embedding matrix ``(n_samples, dim)``."""
        from .._rusket import rq_kmeans_fit  # type: ignore[attr-defined]

        mat = _as_2d(embeddings, np.float32, "embeddings")
        self._rust_model = rq_kmeans_fit(
            mat,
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
        model = self._require_model()
        mat = np.ascontiguousarray(embeddings, dtype=np.float32)
        fn = model.encode_unique if (self.deduplicate if unique is None else unique) else model.encode
        return np.asarray(fn(mat), dtype=np.int32)

    def encode_unique(self, embeddings: np.ndarray) -> np.ndarray:
        """Encode embeddings into strictly collision-free tuples ``(n_samples, n_levels + 1)``."""
        model = self._require_model()
        mat = np.ascontiguousarray(embeddings, dtype=np.float32)
        return np.asarray(model.encode_unique(mat), dtype=np.int32)

    def assign_unique_codes(self, item_keys: Sequence[str], embeddings: np.ndarray) -> np.ndarray:
        """Assign persistent, collision-free Semantic IDs ``(len(item_keys), n_levels + 1)``.

        Known keys retain their previously assigned codes even if their embeddings
        change, duplicate keys within a batch reuse the first assignment, and suffix
        counters only increment.

        Parameters
        ----------
        item_keys : Sequence[str]
            Non-empty string keys identifying each row.
        embeddings : array-like of shape (n_samples, dim)
            Finite float32 embedding matrix.

        Returns
        -------
        np.ndarray
            Assigned ``int32`` code matrix of shape ``(n_samples, n_levels + 1)``.
        """
        model = self._require_model()
        if isinstance(item_keys, (str, bytes)):
            raise TypeError("item_keys must be a sequence of strings, not str or bytes.")
        mat = _as_2d(embeddings, np.float32, "embeddings")
        return np.asarray(model.assign_unique_codes(list(item_keys), mat), dtype=np.int32)

    @property
    def assigned_count(self) -> int:
        """Number of item keys stored in the persistent collision registry."""
        return int(self._require_model().assigned_count())

    def get_assigned_code(self, item_key: str) -> np.ndarray | None:
        """Return the persistently assigned code (including suffix) for ``item_key``.

        Parameters
        ----------
        item_key : str
            Item key previously passed to :meth:`assign_unique_codes`.

        Returns
        -------
        np.ndarray | None
            1-D ``int32`` array of length ``n_levels + 1``, or ``None`` if unassigned.
        """
        raw = self._require_model().get_assigned_code(item_key)
        return None if raw is None else np.asarray(raw, dtype=np.int32)

    def to_prefix_tokens(
        self,
        codes: np.ndarray,
        *,
        prefix: str = "sid",
        include_suffix: bool = False,
    ) -> list[list[str]]:
        """Convert Semantic ID tuples into cumulative hierarchical prefix tokens.

        Parameters
        ----------
        codes : array-like of shape (n_samples, n_levels) or (n_samples, n_levels + 1)
            Integer Semantic ID matrix.
        prefix : str, default="sid"
            Token namespace prefix.
        include_suffix : bool, default=False
            Whether to append the collision-disambiguation suffix token.

        Returns
        -------
        list[list[str]]
            Hierarchical token list per row.
        """
        self._require_model()
        return to_prefix_tokens(codes, n_levels=self.n_levels, prefix=prefix, include_suffix=include_suffix)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Decode Semantic ID tuples back to dense vectors.

        Accepts both ``(n_samples, n_levels)`` and ``(n_samples, n_levels + 1)``
        arrays (any trailing collision-disambiguation suffix column is ignored).
        """
        model = self._require_model()
        mat = _as_2d(codes, np.int32, "codes")
        return np.asarray(model.decode(mat), dtype=np.float32)

    def reconstruction_error(self, embeddings: np.ndarray) -> float:
        """Return mean squared reconstruction error on ``embeddings``."""
        model = self._require_model()
        mat = np.ascontiguousarray(embeddings, dtype=np.float32)
        return float(model.reconstruction_error(mat))

    @property
    def codebooks_(self) -> list[np.ndarray]:
        """List of ``n_levels`` codebook arrays, each of shape ``(codebook_size, dim)``."""
        return [np.asarray(cb, dtype=np.float32) for cb in self._require_model().codebooks()]


RQKMeans = SemanticIDTokenizer
