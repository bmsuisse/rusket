"""Evaluation metrics for recommendation models."""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Literal

from .. import _rusket

MetricName = Literal["ndcg", "hr", "precision", "recall"]


def _extract_user_item_columns(test_interactions: Any) -> tuple[Any, Any]:
    import numpy as np

    try:
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
    except ImportError:
        pd = None

    if pd is not None and isinstance(test_interactions, pd.DataFrame):
        if "user" not in test_interactions.columns or "item" not in test_interactions.columns:
            raise ValueError("When passing a DataFrame to evaluate(), it must contain 'user' and 'item' columns.")
        return test_interactions["user"].to_numpy(), test_interactions["item"].to_numpy()

    if hasattr(test_interactions, "columns") and hasattr(test_interactions, "__getitem__"):
        cols = test_interactions.columns
        if "user" not in cols or "item" not in cols:
            raise ValueError("When passing a DataFrame to evaluate(), it must contain 'user' and 'item' columns.")
        u_col, i_col = test_interactions["user"], test_interactions["item"]
        return (
            u_col.to_numpy() if hasattr(u_col, "to_numpy") else np.asarray(u_col),
            i_col.to_numpy() if hasattr(i_col, "to_numpy") else np.asarray(i_col),
        )

    if hasattr(test_interactions, "column_names") and hasattr(test_interactions, "column"):
        cols = test_interactions.column_names
        if "user" not in cols or "item" not in cols:
            raise ValueError("When passing a Table to evaluate(), it must contain 'user' and 'item' columns.")
        return test_interactions.column("user").to_numpy(), test_interactions.column("item").to_numpy()

    arr = np.asarray(test_interactions)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected test_interactions to have shape (N, 2).")
    return arr[:, 0], arr[:, 1]


def _lookup_index(val: Any, mapping: dict[Any, int], allow_str_fallback: bool = True) -> int | None:
    idx = mapping.get(val)
    if idx is None and allow_str_fallback:
        idx = mapping.get(str(val))
    return idx


def _batch_predictions(
    model: Any,
    eval_users: list[int],
    k: int,
    user_to_idx: dict[Any, int] | None,
    item_to_idx: dict[Any, int] | None,
) -> list[list[int]]:
    df = model.batch_recommend(n=k, exclude_seen=True, format="pandas")
    by_user: dict[int, list[int]] = {}
    for raw_u, raw_i in zip(df["user_id"].to_numpy(), df["item_id"].to_numpy(), strict=False):
        if user_to_idx is not None:
            u_idx = user_to_idx.get(raw_u)
            if u_idx is None:
                continue
        else:
            u_idx = int(raw_u)

        if item_to_idx is not None:
            i_idx = _lookup_index(raw_i, item_to_idx, allow_str_fallback=not isinstance(raw_i, str))
            if i_idx is None:
                continue
        else:
            i_idx = int(raw_i)

        by_user.setdefault(u_idx, []).append(i_idx)
    return [by_user.get(u, []) for u in eval_users]


def _per_user_predictions(
    model: Any,
    eval_users: list[int],
    k: int,
    user_labels: list[Any] | None,
    item_to_idx: dict[Any, int] | None,
) -> list[list[int]]:
    use_external = bool(getattr(model, "_external_id_recommend", False))
    user_map = getattr(model, "_user_map", None)
    preds: list[list[int]] = []
    for u in eval_users:
        if use_external and user_map is not None and user_labels is not None and u < len(user_labels):
            lbl = user_labels[u]
            query_u = lbl if lbl in user_map else next((key for key in user_map if str(key) == str(lbl)), lbl)
            rec_items, _ = model.recommend_items(query_u, n=k, exclude_seen=True)
            raw_list = rec_items.tolist()
            if item_to_idx is not None:
                mapped = [idx for it in raw_list if (idx := _lookup_index(it, item_to_idx)) is not None]
                preds.append(mapped)
            else:
                preds.append([int(it) for it in raw_list])
        else:
            rec_items, _ = model.recommend_items(u, n=k, exclude_seen=True)
            preds.append(rec_items.tolist())
    return preds


def evaluate(
    model: Any,
    test_interactions: Any,
    k: int = 10,
    metrics: list[MetricName] | None = None,
) -> dict[str, float]:
    """Evaluate a trained recommendation model on a test set.

    Compute metrics like NDCG@k, Hit Rate@k, Precision@k, and Recall@k using
    fast natively-backed Rust evaluation loops.

    When a model has ``_user_labels`` / ``_item_labels`` (set by
    ``from_transactions()``), the test IDs are automatically mapped to
    internal 0-based indices so that ``recommend_items()`` receives valid
    indices and the recommended item indices can be compared with the
    ground truth.

    Parameters
    ----------
    model : Any
        A trained recommendation model supporting ``recommend_items(user_id, k, exclude_seen)``.
    test_interactions : np.ndarray or pd.DataFrame
        Ground truth test interactions. Must either have columns "user" and "item",
        or be a 2D array format.
    k : int, default=10
        The cutoff rank for evaluation.
    metrics : list of str, optional
        Metrics to compute. Default: ["ndcg", "hr", "precision", "recall"].

    Returns
    -------
    dict[str, float]
        Dictionary of averaged metric values.
    """
    import numpy as np

    requested: list[MetricName] = ["ndcg", "hr", "precision", "recall"] if metrics is None else metrics
    users, items = _extract_user_item_columns(test_interactions)

    user_labels: list[Any] | None = getattr(model, "_user_labels", None)
    item_labels: list[Any] | None = getattr(model, "_item_labels", None)
    user_to_idx: dict[Any, int] | None = None
    item_to_idx: dict[Any, int] | None = None
    if user_labels is not None and item_labels is not None:
        user_to_idx = {lbl: idx for idx, lbl in enumerate(user_labels)}
        item_to_idx = {lbl: idx for idx, lbl in enumerate(item_labels)}

    truth_by_user: dict[int, list[int]] = {}
    skipped_u = 0
    skipped_i = 0
    for u, i in zip(users, items, strict=False):
        if user_to_idx is not None:
            u_idx = _lookup_index(u, user_to_idx)
            if u_idx is None:
                skipped_u += 1
                continue
        else:
            u_idx = int(u)

        if item_to_idx is not None:
            i_idx = _lookup_index(i, item_to_idx)
            if i_idx is None:
                skipped_i += 1
                continue
        else:
            i_idx = int(i)

        truth_by_user.setdefault(u_idx, []).append(i_idx)

    if skipped_u > 0:
        warnings.warn(
            f"evaluate: skipped {skipped_u}/{len(users)} interactions with unknown user labels.",
            stacklevel=2,
        )
    if skipped_i > 0:
        warnings.warn(
            f"evaluate: skipped {skipped_i}/{len(items)} interactions with unknown item labels.",
            stacklevel=2,
        )

    if not hasattr(model, "recommend_items"):
        raise TypeError("Model must support `recommend_items(user_id, n, exclude_seen)`.")

    eval_users = list(truth_by_user.keys())
    all_pred: list[list[int]] | None = None
    if hasattr(model, "batch_recommend"):
        try:
            all_pred = _batch_predictions(model, eval_users, k, user_to_idx, item_to_idx)
        except (TypeError, ValueError, ImportError, AttributeError):
            all_pred = None
    if all_pred is None:
        all_pred = _per_user_predictions(model, eval_users, k, user_labels, item_to_idx)

    if not eval_users:
        return dict.fromkeys(requested, 0.0)

    n_users = len(eval_users)
    actual_lists = [truth_by_user[u] for u in eval_users]
    indptr = np.zeros(n_users + 1, dtype=np.int64)
    for idx, grp in enumerate(actual_lists):
        indptr[idx + 1] = indptr[idx] + len(grp)
    flat_actual = np.fromiter(
        (item for grp in actual_lists for item in grp),
        dtype=np.int32,
        count=int(indptr[-1]),
    )

    pred_mat = np.full((n_users, k), -1, dtype=np.int32)
    for idx, pred in enumerate(all_pred):
        clipped = pred[:k]
        if clipped:
            pred_mat[idx, : len(clipped)] = clipped

    ndcg, hr, prec, rec = _rusket.metrics_batch(indptr, flat_actual, pred_mat, k)
    computed = {"ndcg": ndcg, "hr": hr, "precision": prec, "recall": rec}
    return {m: (float(computed[m].mean()) if m in computed else 0.0) for m in requested}


def coverage_at_k(all_pred: list[list[int]], n_unique_items: int) -> float:
    """Compute the catalog coverage at k.

    Coverage is the proportion of the total item catalog that is recommended
    to at least one user in the top-k list.

    Parameters
    ----------
    all_pred : list of list of int
        The top-k recommended item indices for each user.
    n_unique_items : int
        The total number of unique items in the catalog.

    Returns
    -------
    float
        The coverage at k (between 0.0 and 1.0).
    """
    if not all_pred or n_unique_items <= 0:
        return 0.0
    covered: set[int] = set()
    for row in all_pred:
        covered.update(row)
    return len(covered) / n_unique_items


def novelty_at_k(all_pred: list[list[int]], item_popularity: dict[int, int], total_users: int) -> float:
    """Compute the mean novelty at k.

    Novelty is calculated as the mean self-information of the recommended items.
    Items that are rarely interacted with in the training set have higher self-information
    (-log2(p)), indicating higher novelty.

    Parameters
    ----------
    all_pred : list of list of int
        The top-k recommended item indices for each user.
    item_popularity : dict[int, int]
        A mapping from item index to its frequency in the training set.
    total_users : int
        The total number of users in the training set (used to compute item probability p).

    Returns
    -------
    float
        The mean novelty of the recommendations.
    """
    if not all_pred or total_users <= 0:
        return 0.0
    denom = total_users + 1
    sum_nov = 0.0
    counted = 0
    for row in all_pred:
        if not row:
            continue
        user_nov = sum(-math.log2((item_popularity.get(item, 0) + 1) / denom) for item in row)
        sum_nov += user_nov / len(row)
        counted += 1
    return 0.0 if counted == 0 else sum_nov / counted


def _format_context_label(ctx: Any) -> str:
    if isinstance(ctx, Mapping):
        return ",".join(f"{k}={v}" for k, v in sorted(ctx.items(), key=lambda kv: str(kv[0])))
    return str(ctx)


def evaluate_next_item(
    model: Any,
    sequences: Any,
    k: int = 5,
    *,
    users: Any = None,
    contexts: Any = None,
    profiles: Any = None,
    boosts: Any = None,
    exclude_seen: bool = False,
    max_positions: int | None = None,
    active_targets: set[Any] | None = None,
) -> dict[str, dict[str, int | float]]:
    """Evaluate a next-item predictor across all prefix positions with sliced metrics.

    Computes ``hit_at_1``, ``hit_at_{k}``, ``mrr_at_{k}``, ``count``, and
    ``unseen_item`` for slices: ``all``, ``first``, ``first_five``,
    ``second`` / ``third`` / ``fourth``, and per-context slices when
    ``contexts`` is supplied.

    Parameters
    ----------
    model : GRU4Rec | NextItemTransition | Any
        Fitted sequential model exposing ``recommend_batch(...)``.
    sequences : sequence of sequences
        Held-out item sequences.
    k : int, default=5
        Cutoff rank for Hit@k and MRR@k.
    users, contexts, profiles, boosts : sequence, optional
        Per-sequence optional conditioning inputs forwarded to ``recommend_batch``.
    exclude_seen : bool, default=False
        Whether to exclude prefix items from predictions.
    max_positions : int, optional
        If provided, only evaluates positions ``0..min(len(seq), max_positions)``.
    active_targets : set, optional
        If provided, only evaluates targets belonging to this active catalog set.

    Returns
    -------
    dict[str, dict[str, int | float]]
        Mapping from slice name to metric dictionary.
    """
    known_items: set[Any] = set(getattr(model, "_item_map", {}).keys())
    target_event_type = getattr(model, "_target_event_type", None)

    raw_max_seq = getattr(model, "max_seq", None) if (not exclude_seen and type(model).__name__ == "GRU4Rec") else None
    prefix_window = int(raw_max_seq) if (raw_max_seq is not None and int(raw_max_seq) > 0) else None

    ordinals = ("first", "second", "third", "fourth")
    hit_k_key = f"hit_at_{k}"
    mrr_k_key = f"mrr_at_{k}"
    chunk_size = 4096

    # Per-slice accumulators: [count, hit1, hitk, rr_sum, unseen]
    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    evaluated_any = False

    buf_prefixes: list[list[Any]] = []
    buf_targets: list[Any] = []
    buf_positions: list[int] = []
    opt_sources = {
        "users": users,
        "contexts": contexts,
        "profiles": profiles,
        "boosts": boosts,
    }
    opt_buffers: dict[str, list[Any]] = {name: [] for name, src in opt_sources.items() if src is not None}

    def flush() -> None:
        nonlocal evaluated_any
        if not buf_prefixes:
            return
        evaluated_any = True
        call_kwargs: dict[str, Any] = {"exclude_seen": exclude_seen, **opt_buffers}
        pred_batch, _ = model.recommend_batch(buf_prefixes, n=k, **call_kwargs)
        ctx_buf = opt_buffers.get("contexts")

        for i, (target, pos, recs) in enumerate(zip(buf_targets, buf_positions, pred_batch, strict=True)):
            slices = ["all"]
            if pos < 5:
                slices.append("first_five")
            if pos < len(ordinals):
                slices.append(ordinals[pos])
            if ctx_buf is not None:
                lbl = _format_context_label(ctx_buf[i])
                slices.append(f"context_{lbl}")
                if pos < len(ordinals):
                    slices.append(f"{ordinals[pos]}_{lbl}")

            hit1 = 1.0 if (len(recs) > 0 and recs[0] == target) else 0.0
            rank = next((r for r, item in enumerate(recs[:k], 1) if item == target), None)
            hitk = 1.0 if rank is not None else 0.0
            rr = 1.0 / rank if rank is not None else 0.0
            unseen = 1.0 if (known_items and target not in known_items) else 0.0

            for sl in slices:
                acc = stats[sl]
                acc[0] += 1.0
                acc[1] += hit1
                acc[2] += hitk
                acc[3] += rr
                acc[4] += unseen

        buf_prefixes.clear()
        buf_targets.clear()
        buf_positions.clear()
        for buf in opt_buffers.values():
            buf.clear()

    for seq_idx, seq in enumerate(sequences):
        stop = len(seq) if max_positions is None else min(len(seq), max_positions)
        for pos in range(stop):
            ev = seq[pos]
            if target_event_type is not None and isinstance(ev, tuple) and len(ev) == 2:
                ev_type, target = ev
                if ev_type != target_event_type:
                    continue
            else:
                target = ev
            if active_targets is not None and target not in active_targets:
                continue

            lo = max(0, pos - prefix_window) if prefix_window is not None else 0
            buf_prefixes.append(list(seq[lo:pos]))
            buf_targets.append(target)
            buf_positions.append(pos)
            for name, buf in opt_buffers.items():
                buf.append(opt_sources[name][seq_idx])

            if len(buf_prefixes) >= chunk_size:
                flush()

    flush()
    if not evaluated_any:
        return {}

    return {
        name: {
            "count": int(acc[0]),
            "hit_at_1": acc[1] / acc[0],
            hit_k_key: acc[2] / acc[0],
            mrr_k_key: acc[3] / acc[0],
            "unseen_item": int(acc[4]),
        }
        for name, acc in stats.items()
    }
