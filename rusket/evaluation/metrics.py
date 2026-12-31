"""Evaluation metrics for recommendation models."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    pass

from .. import _rusket

MetricName = Literal["ndcg", "hr", "precision", "recall"]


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
    if metrics is None:
        metrics = ["ndcg", "hr", "precision", "recall"]

    import numpy as np

    try:
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
    except ImportError:
        pd = None

    if pd is not None and isinstance(test_interactions, pd.DataFrame):
        if "user" not in test_interactions.columns or "item" not in test_interactions.columns:
            raise ValueError("When passing a DataFrame to evaluate(), it must contain 'user' and 'item' columns.")
        users = test_interactions["user"].to_numpy()
        items = test_interactions["item"].to_numpy()
    elif hasattr(test_interactions, "columns") and hasattr(test_interactions, "__getitem__"):
        # Polars / Arrow-compatible DataFrame
        cols = test_interactions.columns
        if "user" not in cols or "item" not in cols:
            raise ValueError("When passing a DataFrame to evaluate(), it must contain 'user' and 'item' columns.")
        user_col = test_interactions["user"]
        item_col = test_interactions["item"]
        users = user_col.to_numpy() if hasattr(user_col, "to_numpy") else np.asarray(user_col)
        items = item_col.to_numpy() if hasattr(item_col, "to_numpy") else np.asarray(item_col)
    elif hasattr(test_interactions, "column_names") and hasattr(test_interactions, "column"):
        # PyArrow Table
        cols = test_interactions.column_names
        if "user" not in cols or "item" not in cols:
            raise ValueError("When passing a Table to evaluate(), it must contain 'user' and 'item' columns.")
        users = test_interactions.column("user").to_numpy()
        items = test_interactions.column("item").to_numpy()
    else:
        interactions = np.asarray(test_interactions)
        if interactions.ndim != 2 or interactions.shape[1] < 2:
            raise ValueError("Expected test_interactions to have shape (N, 2).")
        users = interactions[:, 0]
        items = interactions[:, 1]

    # ── Build label → internal-index lookups (exact keys only) ────────
    user_labels: list[Any] | None = getattr(model, "_user_labels", None)
    item_labels: list[Any] | None = getattr(model, "_item_labels", None)
    has_label_maps = user_labels is not None and item_labels is not None

    user_to_idx: dict[Any, int] | None = None
    item_to_idx: dict[Any, int] | None = None

    if has_label_maps:
        user_to_idx = {lbl: idx for idx, lbl in enumerate(user_labels)}  # type: ignore[arg-type]
        item_to_idx = {lbl: idx for idx, lbl in enumerate(item_labels)}  # type: ignore[arg-type]

    # ── Group test items by user (mapped to internal indices) ─────────
    user_test_items: dict[int, list[int]] = {}
    skipped_users = 0
    skipped_items = 0

    for u, i in zip(users, items, strict=False):
        # Map user label → internal index
        if user_to_idx is not None:
            u_idx = user_to_idx.get(u)
            if u_idx is None:
                u_idx = user_to_idx.get(str(u))
            if u_idx is None:
                skipped_users += 1
                continue
        else:
            u_idx = int(u)

        # Map item label → internal index
        if item_to_idx is not None:
            i_idx = item_to_idx.get(i)
            if i_idx is None:
                # Also try str(i) since _item_labels stores strings
                i_idx = item_to_idx.get(str(i))
            if i_idx is None:
                skipped_items += 1
                continue
        else:
            i_idx = int(i)

        user_test_items.setdefault(u_idx, []).append(i_idx)

    if skipped_users > 0:
        total = len(users)
        warnings.warn(
            f"evaluate: skipped {skipped_users}/{total} interactions with unknown user labels.",
            stacklevel=2,
        )
    if skipped_items > 0:
        total = len(items)
        warnings.warn(
            f"evaluate: skipped {skipped_items}/{total} interactions with unknown item labels.",
            stacklevel=2,
        )

    unique_users = list(user_test_items.keys())

    if not hasattr(model, "recommend_items"):
        raise TypeError("Model must support `recommend_items(user_id, n, exclude_seen)`.")

    # Collect predictions for all users. Prefer a single `batch_recommend()`
    # call (ALS, SVD) over one `recommend_items()` FFI round trip per user,
    # mapping external labels back to internal indices when label maps exist.
    all_pred: list[list[int]] | None = None
    if hasattr(model, "batch_recommend"):
        try:
            all_pred = _predictions_via_batch_recommend(
                model,
                unique_users,
                k,
                user_to_idx=user_to_idx,
                item_to_idx=item_to_idx,
            )
        except (TypeError, ValueError, ImportError, AttributeError):
            all_pred = None

    if all_pred is None:
        all_pred = []
        external_id_rec = bool(getattr(model, "_external_id_recommend", False))
        user_map = getattr(model, "_user_map", None)
        for u in unique_users:
            if external_id_rec and user_map is not None and user_labels is not None and u < len(user_labels):
                u_lbl = user_labels[u]
                u_arg = u_lbl if u_lbl in user_map else next((k for k in user_map if str(k) == str(u_lbl)), u_lbl)
                r_items, _r_scores = model.recommend_items(u_arg, n=k, exclude_seen=True)
                mapped: list[int] = []
                if item_to_idx is not None:
                    for it in r_items.tolist():
                        i_idx = item_to_idx.get(it)
                        if i_idx is None:
                            i_idx = item_to_idx.get(str(it))
                        if i_idx is not None:
                            mapped.append(i_idx)
                    all_pred.append(mapped)
                else:
                    all_pred.append([int(it) for it in r_items.tolist()])
            else:
                r_items, _r_scores = model.recommend_items(u, n=k, exclude_seen=True)
                all_pred.append(r_items.tolist())

    all_actual: list[list[int]] = [user_test_items[u] for u in unique_users]

    n_users = len(all_actual)
    if n_users == 0:
        return dict.fromkeys(metrics, 0.0)

    # Batch-compute all metrics for all users in a single FFI call.
    actual_indptr = np.zeros(n_users + 1, dtype=np.int64)
    for idx, actual in enumerate(all_actual):
        actual_indptr[idx + 1] = actual_indptr[idx] + len(actual)
    actual_flat = np.fromiter(
        (item for actual in all_actual for item in actual),
        dtype=np.int32,
        count=int(actual_indptr[-1]),
    )

    pred_arr = np.full((n_users, k), -1, dtype=np.int32)
    for idx, pred in enumerate(all_pred):
        row = pred[:k]
        if row:
            pred_arr[idx, : len(row)] = row

    ndcg, hit_rate, precision, recall = _rusket.metrics_batch(actual_indptr, actual_flat, pred_arr, k)
    metric_arrays: dict[str, Any] = {
        "ndcg": ndcg,
        "hr": hit_rate,
        "precision": precision,
        "recall": recall,
    }

    results: dict[str, float] = {}
    for m in metrics:
        arr = metric_arrays.get(m)
        results[m] = float(arr.mean()) if arr is not None else 0.0

    return results


def _predictions_via_batch_recommend(
    model: Any,
    unique_users: list[int],
    k: int,
    user_to_idx: dict[Any, int] | None = None,
    item_to_idx: dict[Any, int] | None = None,
) -> list[list[int]]:
    """Get top-k predictions for `unique_users` via a single `batch_recommend()` call.

    When the model has label maps (``_user_labels`` / ``_item_labels``),
    ``user_to_idx`` and ``item_to_idx`` are used to map the external IDs
    returned by ``batch_recommend()`` back to internal 0-based indices.
    """
    df = model.batch_recommend(n=k, exclude_seen=True, format="pandas")

    preds: dict[int, list[int]] = {}
    for u, i in zip(df["user_id"].to_numpy(), df["item_id"].to_numpy(), strict=False):
        if user_to_idx is not None:
            u_idx = user_to_idx.get(u)
            if u_idx is None:
                continue
        else:
            u_idx = int(u)

        if item_to_idx is not None:
            i_idx = item_to_idx.get(i)
            if i_idx is None and not isinstance(i, str):
                i_idx = item_to_idx.get(str(i))
            if i_idx is None:
                continue
        else:
            i_idx = int(i)

        preds.setdefault(u_idx, []).append(i_idx)

    return [preds.get(u, []) for u in unique_users]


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

    recommended_items = set()
    for pred in all_pred:
        recommended_items.update(pred)

    return len(recommended_items) / n_unique_items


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
    import math

    if not all_pred or total_users <= 0:
        return 0.0

    total_novelty = 0.0
    valid_users = 0

    for pred in all_pred:
        if not pred:
            continue

        user_novelty = 0.0
        for item in pred:
            freq = item_popularity.get(item, 0)
            # Add smoothing (1) to prevent log2(0) and p > 1
            p = (freq + 1) / (total_users + 1)
            user_novelty += -math.log2(p)

        total_novelty += user_novelty / len(pred)
        valid_users += 1

    if valid_users == 0:
        return 0.0

    return total_novelty / valid_users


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
    from collections import defaultdict
    from collections.abc import Mapping

    known_items: set[Any] = set(getattr(model, "_item_map", {}).keys())
    target_ev_type = getattr(model, "_target_event_type", None)

    prefixes: list[list[Any]] = []
    targets: list[Any] = []
    positions: list[int] = []
    ex_users: list[Any] | None = [] if users is not None else None
    ex_contexts: list[Any] | None = [] if contexts is not None else None
    ex_profiles: list[Any] | None = [] if profiles is not None else None
    ex_boosts: list[Any] | None = [] if boosts is not None else None

    max_seq_raw = getattr(model, "max_seq", None) if (not exclude_seen and type(model).__name__ == "GRU4Rec") else None
    max_seq = int(max_seq_raw) if (max_seq_raw is not None and int(max_seq_raw) > 0) else None
    batch_limit = 4096

    # Accumulators: [count, hit1, hitk, rr_sum, unseen]
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    ordinals = ("first", "second", "third", "fourth")
    hit_k_key = f"hit_at_{k}"
    mrr_k_key = f"mrr_at_{k}"
    any_evaluated = False

    def _flush() -> None:
        nonlocal any_evaluated
        if not prefixes:
            return
        any_evaluated = True
        kwargs: dict[str, Any] = {"exclude_seen": exclude_seen}
        if ex_users is not None:
            kwargs["users"] = ex_users
        if ex_contexts is not None:
            kwargs["contexts"] = ex_contexts
        if ex_profiles is not None:
            kwargs["profiles"] = ex_profiles
        if ex_boosts is not None:
            kwargs["boosts"] = ex_boosts

        preds, _ = model.recommend_batch(prefixes, n=k, **kwargs)

        for b_idx, (target, pos, rec_items) in enumerate(zip(targets, positions, preds, strict=True)):
            slices = ["all"]
            if pos < 5:
                slices.append("first_five")
            if pos < len(ordinals):
                slices.append(ordinals[pos])
            if ex_contexts is not None:
                ctx_val = ex_contexts[b_idx]
                if isinstance(ctx_val, Mapping):
                    ctx_lbl = ",".join(f"{k_}={v_}" for k_, v_ in sorted(ctx_val.items(), key=lambda kv: str(kv[0])))
                else:
                    ctx_lbl = str(ctx_val)
                slices.append(f"context_{ctx_lbl}")
                if pos < len(ordinals):
                    slices.append(f"{ordinals[pos]}_{ctx_lbl}")

            is_hit1 = 1.0 if (len(rec_items) > 0 and rec_items[0] == target) else 0.0
            rank = None
            for r_idx, item in enumerate(rec_items[:k], 1):
                if item == target:
                    rank = r_idx
                    break
            is_hitk = 1.0 if rank is not None else 0.0
            rr = 1.0 / rank if rank is not None else 0.0
            is_unseen = 1.0 if (known_items and target not in known_items) else 0.0

            for name in slices:
                acc = totals[name]
                acc[0] += 1.0
                acc[1] += is_hit1
                acc[2] += is_hitk
                acc[3] += rr
                acc[4] += is_unseen

        prefixes.clear()
        targets.clear()
        positions.clear()
        if ex_users is not None:
            ex_users.clear()
        if ex_contexts is not None:
            ex_contexts.clear()
        if ex_profiles is not None:
            ex_profiles.clear()
        if ex_boosts is not None:
            ex_boosts.clear()

    for idx, seq in enumerate(sequences):
        limit = len(seq) if max_positions is None else min(len(seq), max_positions)
        for pos in range(limit):
            ev = seq[pos]
            if target_ev_type is not None and isinstance(ev, tuple) and len(ev) == 2:
                ev_type, val = ev
                if ev_type != target_ev_type:
                    continue
                target = val
            else:
                target = ev
            if active_targets is not None and target not in active_targets:
                continue
            start = max(0, pos - int(max_seq)) if max_seq is not None else 0
            prefixes.append(list(seq[start:pos]))
            targets.append(target)
            positions.append(pos)
            if ex_users is not None and users is not None:
                ex_users.append(users[idx])
            if ex_contexts is not None and contexts is not None:
                ex_contexts.append(contexts[idx])
            if ex_profiles is not None and profiles is not None:
                ex_profiles.append(profiles[idx])
            if ex_boosts is not None and boosts is not None:
                ex_boosts.append(boosts[idx])
            if len(prefixes) >= batch_limit:
                _flush()

    _flush()
    if not any_evaluated:
        return {}

    return {
        name: {
            "count": int(acc[0]),
            "hit_at_1": acc[1] / acc[0],
            hit_k_key: acc[2] / acc[0],
            mrr_k_key: acc[3] / acc[0],
            "unseen_item": int(acc[4]),
        }
        for name, acc in totals.items()
    }
