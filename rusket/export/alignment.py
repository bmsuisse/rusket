"""Closed-form embedding alignment, cold/warm blending, MIPS-to-Cosine, and RRF utilities."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..model._persistence import PersistenceMixin

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "EmbeddingAligner",
    "align_embeddings",
    "blend_embeddings",
    "l2_normalize_rows",
    "mips_to_cosine_items",
    "mips_to_cosine_queries",
    "rrf_fuse",
]


def _f32_array(data: Any, ndim: int, name: str) -> np.ndarray:
    import numpy as np

    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim != ndim:
        raise ValueError(f"Expected {ndim}-D array for '{name}', got shape {arr.shape}.")
    return arr


def _normalize_rankings(rankings: Sequence[Sequence[int] | np.ndarray]) -> list[list[int]]:
    import numpy as np

    if isinstance(rankings, (str, bytes)):
        raise TypeError("rankings must be a sequence of integer sequences, not str or bytes.")
    parsed: list[list[int]] = []
    for idx, seq in enumerate(rankings):
        if isinstance(seq, (str, bytes)):
            raise TypeError(f"rankings[{idx}] must be a sequence of integers, not str or bytes.")
        if hasattr(seq, "ndim"):
            arr = np.asarray(seq)
            if arr.ndim != 1:
                raise ValueError(f"rankings[{idx}] must be 1-D, got shape {arr.shape}.")
            if arr.size > 0 and arr.dtype.kind not in ("i", "u"):
                raise ValueError(f"rankings[{idx}] must contain integers, got dtype {arr.dtype}.")
            parsed.append([int(x) for x in arr.tolist()])
            continue
        items: list[int] = []
        for elem in seq:
            if isinstance(elem, bool):
                raise TypeError(f"rankings[{idx}] must contain integer item IDs, not bool.")
            items.append(operator.index(elem))
        parsed.append(items)
    return parsed


class EmbeddingAligner(PersistenceMixin):
    """Weighted ridge projection aligning semantic embeddings into collaborative factor space.

    Solves the regularized multivariate linear projection in ``f64`` inside Rust,
    automatically choosing the primal or dual Cholesky formulation.

    Parameters
    ----------
    regularization : float, default=1.0
        Positive L2 ridge penalty ``lambda``.
    fit_intercept : bool, default=True
        Whether to fit an unregularized intercept vector.
    normalize_weights : bool, default=True
        Whether to rescale active sample weights to sum to ``n_effective``.
    """

    def __init__(
        self,
        *,
        regularization: float = 1.0,
        fit_intercept: bool = True,
        normalize_weights: bool = True,
    ) -> None:
        self.regularization = float(regularization)
        self.fit_intercept = bool(fit_intercept)
        self.normalize_weights = bool(normalize_weights)
        self._rust_model: Any = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"EmbeddingAligner(regularization={self.regularization}, "
            f"fit_intercept={self.fit_intercept}, "
            f"normalize_weights={self.normalize_weights})"
        )

    @property
    def model_(self) -> Any | None:
        """Underlying fitted Rust ``EmbeddingAlignerModel``, or ``None`` if unfitted."""
        return self._rust_model

    def _ensure_fitted(self) -> Any:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("EmbeddingAligner has not been fitted. Call .fit() first.")
        return self._rust_model

    def fit(
        self,
        semantic_embeddings: Any,
        cf_factors: Any,
        *,
        weights: Any | None = None,
    ) -> EmbeddingAligner:
        """Fit the projection from ``semantic_embeddings`` to ``cf_factors``.

        Parameters
        ----------
        semantic_embeddings : array-like of shape (n_samples, semantic_dim)
            Source content or LLM embeddings.
        cf_factors : array-like of shape (n_samples, cf_dim)
            Target collaborative filtering factors.
        weights : array-like of shape (n_samples,) | None, default=None
            Optional non-negative sample weights (zero-weight rows are excluded).

        Returns
        -------
        EmbeddingAligner
            This fitted aligner instance.
        """
        from .._rusket import align_embeddings_fit  # type: ignore[attr-defined]

        src = _f32_array(semantic_embeddings, 2, "semantic_embeddings")
        tgt = _f32_array(cf_factors, 2, "cf_factors")
        w = _f32_array(weights, 1, "weights") if weights is not None else None
        self._rust_model = align_embeddings_fit(
            src,
            tgt,
            weights=w,
            regularization=self.regularization,
            fit_intercept=self.fit_intercept,
            normalize_weights=self.normalize_weights,
        )
        self.fitted = True
        return self

    def transform(self, semantic_embeddings: Any) -> np.ndarray:
        """Project ``semantic_embeddings`` into collaborative factor space.

        Parameters
        ----------
        semantic_embeddings : array-like of shape (n_samples, semantic_dim)
            Source embeddings to project.

        Returns
        -------
        np.ndarray
            Projected ``float32`` matrix of shape ``(n_samples, cf_dim)``.
        """
        import numpy as np

        rust_model = self._ensure_fitted()
        src = _f32_array(semantic_embeddings, 2, "semantic_embeddings")
        return np.asarray(rust_model.transform(src), dtype=np.float32)

    def fit_transform(
        self,
        semantic_embeddings: Any,
        cf_factors: Any,
        *,
        weights: Any | None = None,
    ) -> np.ndarray:
        """Fit on ``(semantic_embeddings, cf_factors)`` and return aligned factors.

        Parameters
        ----------
        semantic_embeddings : array-like of shape (n_samples, semantic_dim)
            Source embeddings.
        cf_factors : array-like of shape (n_samples, cf_dim)
            Target collaborative factors.
        weights : array-like of shape (n_samples,) | None, default=None
            Optional non-negative sample weights.

        Returns
        -------
        np.ndarray
            Projected ``float32`` matrix of shape ``(n_samples, cf_dim)``.
        """
        return self.fit(semantic_embeddings, cf_factors, weights=weights).transform(semantic_embeddings)

    def blend(
        self,
        observed_factors: Any,
        semantic_embeddings: Any,
        interaction_counts: Any,
        *,
        prior_strength: float = 10.0,
    ) -> np.ndarray:
        """Project ``semantic_embeddings`` and blend with ``observed_factors``.

        Uses empirical-Bayes shrinkage ``alpha = count / (count + prior_strength)``.
        Rows with ``interaction_counts[i] == 0`` return the projected semantic vector
        directly without reading ``observed_factors[i]`` (safe for ``NaN``/``Inf`` rows).
        For already-aligned vectors, call :func:`blend_embeddings`.

        Parameters
        ----------
        observed_factors : array-like of shape (n_items, cf_dim)
            Observed collaborative item factors (may contain ``NaN``/``Inf`` on zero-count rows).
        semantic_embeddings : array-like of shape (n_items, semantic_dim)
            Unprojected source embeddings to transform before blending.
        interaction_counts : array-like of shape (n_items,)
            Non-negative interaction counts per item.
        prior_strength : float, default=10.0
            Shrinkage prior count strength ``>= 0``.

        Returns
        -------
        np.ndarray
            Blended ``float32`` matrix of shape ``(n_items, cf_dim)``.
        """
        import numpy as np

        rust_model = self._ensure_fitted()
        obs = _f32_array(observed_factors, 2, "observed_factors")
        src = _f32_array(semantic_embeddings, 2, "semantic_embeddings")
        cnt = _f32_array(interaction_counts, 1, "interaction_counts")
        out = rust_model.blend(obs, src, cnt, prior_strength=float(prior_strength))
        return np.asarray(out, dtype=np.float32)


def align_embeddings(
    semantic_embeddings: Any,
    cf_factors: Any,
    *,
    weights: Any | None = None,
    regularization: float = 1.0,
    fit_intercept: bool = True,
    normalize_weights: bool = True,
) -> EmbeddingAligner:
    """Fit and return an :class:`EmbeddingAligner` projection model.

    Parameters
    ----------
    semantic_embeddings : array-like of shape (n_samples, semantic_dim)
        Source content or LLM embeddings.
    cf_factors : array-like of shape (n_samples, cf_dim)
        Target collaborative filtering factors.
    weights : array-like of shape (n_samples,) | None, default=None
        Optional non-negative sample weights.
    regularization : float, default=1.0
        Positive L2 ridge penalty.
    fit_intercept : bool, default=True
        Whether to fit an unregularized intercept vector.
    normalize_weights : bool, default=True
        Whether to rescale active sample weights to sum to ``n_effective``.

    Returns
    -------
    EmbeddingAligner
        Fitted aligner instance.
    """
    return EmbeddingAligner(
        regularization=regularization,
        fit_intercept=fit_intercept,
        normalize_weights=normalize_weights,
    ).fit(semantic_embeddings, cf_factors, weights=weights)


def blend_embeddings(
    observed_factors: Any,
    aligned_factors: Any,
    interaction_counts: Any,
    *,
    prior_strength: float = 10.0,
) -> np.ndarray:
    """Blend ``observed_factors`` with pre-aligned ``aligned_factors``.

    Rows with ``interaction_counts[i] == 0`` copy ``aligned_factors[i]`` directly
    without reading ``observed_factors[i]`` (safe for ``NaN``/``Inf`` cold rows).

    Parameters
    ----------
    observed_factors : array-like of shape (n_items, dim)
        Observed collaborative factors.
    aligned_factors : array-like of shape (n_items, dim)
        Already-aligned semantic embeddings.
    interaction_counts : array-like of shape (n_items,)
        Non-negative interaction counts per item.
    prior_strength : float, default=10.0
        Shrinkage prior count strength ``>= 0``.

    Returns
    -------
    np.ndarray
        Blended ``float32`` matrix of shape ``(n_items, dim)``.
    """
    import numpy as np

    from .._rusket import blend_embeddings as _rust_blend  # type: ignore[attr-defined]

    obs = _f32_array(observed_factors, 2, "observed_factors")
    aligned = _f32_array(aligned_factors, 2, "aligned_factors")
    cnt = _f32_array(interaction_counts, 1, "interaction_counts")
    return np.asarray(_rust_blend(obs, aligned, cnt, prior_strength=float(prior_strength)), dtype=np.float32)


def mips_to_cosine_items(
    item_factors: Any,
    *,
    item_biases: Any | None = None,
    max_norm: float | None = None,
    headroom: float = 1.05,
) -> tuple[np.ndarray, float]:
    """Transform item factor vectors into asymmetric MIPS-to-Cosine space.

    Parameters
    ----------
    item_factors : array-like of shape (n_items, dim)
        Finite item factor matrix.
    item_biases : array-like of shape (n_items,) | None, default=None
        Optional item bias terms appended before normalization.
    max_norm : float | None, default=None
        Optional persisted catalog-wide norm bound ``M``.
    headroom : float, default=1.05
        Safety multiplier ``>= 1.0`` used when computing ``M`` automatically.

    Returns
    -------
    tuple[np.ndarray, float]
        ``(augmented_items, max_norm_used)`` where ``augmented_items`` has dtype
        ``float32`` and width ``dim + (2 if item_biases is not None else 1)``.
    """
    import numpy as np

    from .._rusket import mips_to_cosine_items as _rust_mips_items  # type: ignore[attr-defined]

    fac = _f32_array(item_factors, 2, "item_factors")
    biases = _f32_array(item_biases, 1, "item_biases") if item_biases is not None else None
    aug, bound = _rust_mips_items(
        fac,
        item_biases=biases,
        max_norm=None if max_norm is None else float(max_norm),
        headroom=float(headroom),
    )
    return np.asarray(aug, dtype=np.float32), float(bound)


def mips_to_cosine_queries(
    user_factors: Any,
    *,
    has_bias: bool = False,
) -> np.ndarray:
    """Transform 2-D user factor vectors into asymmetric MIPS-to-Cosine query space.

    Parameters
    ----------
    user_factors : array-like of shape (n_users, dim)
        Finite 2-D user factor matrix.
    has_bias : bool, default=False
        Whether item vectors were augmented with item biases.

    Returns
    -------
    np.ndarray
        Augmented ``float32`` query matrix of shape
        ``(n_users, dim + (2 if has_bias else 1))``.
    """
    import numpy as np

    from .._rusket import mips_to_cosine_queries as _rust_mips_queries  # type: ignore[attr-defined]

    users = _f32_array(user_factors, 2, "user_factors")
    return np.asarray(_rust_mips_queries(users, has_bias=bool(has_bias)), dtype=np.float32)


def l2_normalize_rows(matrix: Any) -> np.ndarray:
    """L2-normalize each row of a 2-D float32 matrix (zero rows remain zero).

    Parameters
    ----------
    matrix : array-like of shape (n_rows, dim)
        Finite 2-D matrix.

    Returns
    -------
    np.ndarray
        Row-normalized ``float32`` matrix with the same shape.
    """
    import numpy as np

    from .._rusket import l2_normalize_rows as _rust_l2_rows  # type: ignore[attr-defined]

    return np.asarray(_rust_l2_rows(_f32_array(matrix, 2, "matrix")), dtype=np.float32)


def rrf_fuse(
    rankings: Sequence[Sequence[int] | np.ndarray],
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    rrf_k: float = 60.0,
    top_n: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine multiple ranked item lists via weighted Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    rankings : Sequence[Sequence[int] | np.ndarray]
        Ranked lists of non-negative integer item IDs (negative IDs ignored;
        duplicates within a list count at their first occurrence).
    weights : Sequence[float] | np.ndarray | None, default=None
        Optional non-negative per-list weights (defaults to ``1.0`` each).
    rrf_k : float, default=60.0
        Positive smoothing constant ``k`` in ``w / (k + rank)``.
    top_n : int, default=10
        Maximum number of fused results to return.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(item_ids, scores)`` with dtypes ``(int32, float32)``.
    """
    import numpy as np

    from .._rusket import rrf_fuse as _rust_rrf  # type: ignore[attr-defined]

    if isinstance(top_n, bool) or top_n < 0:
        raise ValueError(f"top_n must be a non-negative integer, got {top_n!r}.")
    lists = _normalize_rankings(rankings)
    w_vals: list[float] | None = None
    if weights is not None:
        if isinstance(weights, (str, bytes)):
            raise TypeError("weights must be a sequence of floats, not str or bytes.")
        w_arr = np.asarray(weights, dtype=np.float32)
        if w_arr.ndim != 1:
            raise ValueError(f"Expected 1-D weights, got shape {w_arr.shape}.")
        w_vals = [float(v) for v in w_arr.tolist()]
    ids, scores = _rust_rrf(lists, weights=w_vals, rrf_k=float(rrf_k), top_n=int(top_n))
    return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float32)
