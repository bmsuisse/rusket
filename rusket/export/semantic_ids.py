"""SemanticIDTokenizer / RQKMeans — Pure-Rust RQ-KMeans & PRQ-KMeans tokenizer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..model._persistence import PersistenceMixin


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
    from .._rusket import to_prefix_tokens as _rs_to_prefix_tokens  # type: ignore[attr-defined]

    arr = np.ascontiguousarray(codes, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D codes array, got shape {arr.shape}.")
    return _rs_to_prefix_tokens(
        arr,
        n_levels=n_levels,
        prefix=prefix,
        include_suffix=bool(include_suffix),
    )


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
        self._check_fitted()
        if isinstance(item_keys, (str, bytes)):
            raise TypeError("item_keys must be a sequence of strings, not str or bytes.")
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D embeddings array, got shape {arr.shape}.")
        return np.asarray(self._rust_model.assign_unique_codes(list(item_keys), arr), dtype=np.int32)

    @property
    def assigned_count(self) -> int:
        """Number of item keys stored in the persistent collision registry."""
        self._check_fitted()
        return int(self._rust_model.assigned_count())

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
        self._check_fitted()
        code = self._rust_model.get_assigned_code(item_key)
        if code is None:
            return None
        return np.asarray(code, dtype=np.int32)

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
        self._check_fitted()
        return to_prefix_tokens(
            codes,
            n_levels=self.n_levels,
            prefix=prefix,
            include_suffix=include_suffix,
        )

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Decode Semantic ID tuples back to dense vectors.

        Accepts both ``(n_samples, n_levels)`` and ``(n_samples, n_levels + 1)``
        arrays (any trailing collision-disambiguation suffix column is ignored).
        """
        self._check_fitted()
        arr = np.ascontiguousarray(codes, dtype=np.int32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D codes array, got shape {arr.shape}.")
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
