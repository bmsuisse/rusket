"""Hybrid recommender that blends scores from multiple models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


class HybridRecommender:
    """Weighted ensemble of multiple recommendation models.

    Blends the output of several pre-fitted models by combining their
    ``recommend_items`` scores with configurable weights.

    Parameters
    ----------
    models_and_weights : list[tuple[Any, float]]
        List of ``(model, weight)`` pairs.  Each model must implement
        ``recommend_items(user_id, n, exclude_seen) -> (ids, scores)``.

    Example
    -------
    >>> hybrid = HybridRecommender([
    ...     (als_model, 0.7),
    ...     (bpr_model, 0.3),
    ... ])
    >>> ids, scores = hybrid.recommend_items(user_id=42, n=10)
    """

    def __init__(self, models_and_weights: list[tuple[Any, float]]) -> None:
        if not models_and_weights:
            raise ValueError("At least one (model, weight) pair is required.")
        self.models_and_weights = models_and_weights

        raw = [float(w) for _, w in models_and_weights]
        if any(not math.isfinite(w) or w < 0.0 for w in raw):
            raise ValueError("All ensemble weights must be finite and non-negative.")
        peak = max(raw)
        if peak <= 0.0:
            raise ValueError("Total weight must be positive.")
        # Divide by max first to avoid float overflow on huge weights.
        scaled = [w / peak for w in raw]
        denom = sum(scaled)
        self._normalised_weights = [s / denom for s in scaled]

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{type(m).__name__}(w={w:.2f})"
            for (m, _), w in zip(self.models_and_weights, self._normalised_weights, strict=False)
        )
        return f"HybridRecommender([{parts}])"

    def recommend_items(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend recommendations from all constituent models.

        For each model, requests a large candidate set (``n * 3``), maps item
        scores into a shared score vector, applies the weight, and returns the
        top-*n* from the blended result.

        Parameters
        ----------
        user_id : int
            Internal user index.
        n : int, default=10
            Number of items to return.
        exclude_seen : bool, default=True
            Whether to exclude items already seen.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, blended_scores)`` sorted by descending score.
        """
        import numpy as np

        n_items = max((int(getattr(m, "_n_items", 0)) for m, _ in self.models_and_weights), default=0)
        if n_items == 0:
            raise RuntimeError("Cannot determine item space size from constituent models.")

        pool = min(n * 3, n_items)
        blended: dict[int, float] = {}
        for (model, _), weight in zip(self.models_and_weights, self._normalised_weights, strict=False):
            ids, scores = model.recommend_items(user_id, n=pool, exclude_seen=exclude_seen)
            ids_arr = np.asarray(ids)
            sc_arr = np.asarray(scores, dtype=np.float64)
            keep = np.isfinite(sc_arr)
            ids_arr, sc_arr = ids_arr[keep], sc_arr[keep]
            if sc_arr.size == 0:
                continue

            lo, hi = float(sc_arr.min()), float(sc_arr.max())
            norm = (sc_arr - lo) / (hi - lo) if hi > lo else np.ones_like(sc_arr)
            for raw_id, val in zip(ids_arr, norm, strict=False):
                iid = int(raw_id)
                if 0 <= iid < n_items:
                    blended[iid] = blended.get(iid, 0.0) + weight * float(val)

        if not blended:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float32)

        top = sorted(blended.items(), key=lambda pair: pair[1], reverse=True)[:n]
        return (
            np.array([k for k, _ in top], dtype=np.intp),
            np.array([v for _, v in top], dtype=np.float32),
        )

    def fit(self) -> HybridRecommender:
        """No-op — constituent models must be pre-fitted."""
        return self
