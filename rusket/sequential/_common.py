from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def ensure_fitted(fitted: bool, rust_model: Any = True) -> None:
    if not fitted or rust_model is None:
        raise RuntimeError("Model has not been fitted yet. Call .fit() first.")


def is_missing(value: Any) -> bool:
    if value is None or type(value).__name__ == "NAType":
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def is_typed_event(event: Any) -> bool:
    return isinstance(event, tuple) and len(event) == 2


def resolve_seed(seed: int | None) -> int:
    return int(seed) if seed is not None else int(np.random.randint(1 << 31))


def resolve_weight_decay(lambda_: float | None, weight_decay: float | None) -> tuple[float, float]:
    if lambda_ is not None:
        lam_f = float(lambda_)
        if not math.isfinite(lam_f) or lam_f < 0.0:
            raise ValueError(f"lambda_ must be finite and >= 0, got {lambda_}.")
    else:
        lam_f = None

    wd_f = float(weight_decay) if weight_decay is not None else (lam_f if lam_f is not None else 1e-4)
    if not math.isfinite(wd_f) or wd_f < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {wd_f}.")
    return (lam_f if lam_f is not None else wd_f), wd_f


def to_pandas_frame(data: Any) -> Any:
    from .._internal._compat import to_dataframe

    frame = to_dataframe(data)
    if hasattr(frame, "to_pandas") and not hasattr(frame, "iloc"):
        return frame.to_pandas()
    return frame


def encode_active_items(
    active_items: Sequence[Any] | set[Any] | None,
    item_map: dict[Any, int],
) -> list[int] | None:
    if active_items is None:
        return None
    return [item_map[item] for item in active_items if item in item_map]


def unpack_batch_results(
    ids: np.ndarray,
    scores: np.ndarray,
    rev_item_map: Sequence[Any],
) -> tuple[list[list[Any]], np.ndarray]:
    items_out: list[list[Any]] = []
    score_rows: list[np.ndarray] = []
    for row_ids, row_scores in zip(ids, scores, strict=False):
        keep = row_ids >= 0
        items_out.append([rev_item_map[int(idx)] for idx in row_ids[keep]])
        score_rows.append(row_scores[keep])
    if len({len(row) for row in score_rows}) > 1:
        return items_out, np.array(score_rows, dtype=object)
    return items_out, np.asarray(score_rows, dtype=np.float32)


def make_recs_table(
    items_batch: Sequence[Sequence[Any]],
    scores_batch: Any,
    users: Sequence[Any] | None,
) -> Any:
    from .. import _rusket

    flat_users: list[str] = []
    flat_items: list[str] = []
    flat_scores: list[float] = []
    for row_idx, (row_items, row_scores) in enumerate(zip(items_batch, scores_batch, strict=False)):
        user_label = str(users[row_idx]) if users is not None and users[row_idx] is not None else str(row_idx)
        for item, score in zip(row_items, row_scores, strict=False):
            flat_users.append(user_label)
            flat_items.append(str(item))
            flat_scores.append(float(score))
    return _rusket.make_recommendations_table(flat_users, flat_items, flat_scores)
