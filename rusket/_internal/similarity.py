from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .typing import SupportsItemFactors


def similar_items(
    model: SupportsItemFactors,
    item_id: int,
    n: int = 5,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the most similar items to a given item ID based on latent factors.

    Computes cosine similarity between the specified item's latent vector
    and all other item vectors in the ``item_factors`` matrix. Ties break
    deterministically by ascending item index.

    Parameters
    ----------
    model : SupportsItemFactors
        A fitted model instance with an ``item_factors`` property.
    item_id : int
        The internal integer index of the target item.
    n : int, default=5
        Number of most similar items to return.
    active_mask : np.ndarray of bool, optional
        Optional 1-D boolean mask of length ``n_items`` where ``True`` marks
        eligible items.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(item_ids, cosine_similarities)`` sorted in descending order with
        ascending item-ID tie breaking.
    """
    import numpy as np

    factors = model.item_factors  # raises if not fitted
    n_items, _ = factors.shape

    if item_id < 0 or item_id >= n_items:
        raise ValueError(f"item_id {item_id} out of bounds for {n_items} items.")

    mask_arr: np.ndarray | None = None
    if active_mask is not None:
        mask_arr = np.asarray(active_mask)
        if mask_arr.ndim != 1 or mask_arr.dtype != np.bool_ or mask_arr.shape[0] != n_items:
            raise ValueError(f"active_mask must be a 1-D bool array of length {n_items}, got shape {mask_arr.shape}.")

    if n <= 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    target = factors[item_id]
    target_norm = float(np.linalg.norm(target))
    if not np.isfinite(target_norm) or target_norm == 0.0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    scores = np.asarray(np.dot(factors, target), dtype=np.float64)
    norms = np.asarray(np.linalg.norm(factors, axis=1), dtype=np.float64)

    valid = np.isfinite(norms) & (norms > 0.0)
    scores[valid] = scores[valid] / (norms[valid] * target_norm)
    scores[~valid] = 0.0
    scores[item_id] = -np.inf
    if mask_arr is not None:
        scores[~mask_arr] = -np.inf

    eligible = np.flatnonzero(np.isfinite(scores))
    if eligible.size == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    e_scores = scores[eligible].astype(np.float32)
    order = np.lexsort((eligible, -e_scores))[:n]
    top_indices = eligible[order]
    return top_indices.astype(np.int32), e_scores[order]
