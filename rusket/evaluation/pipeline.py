"""Multi-stage recommendation pipeline: retrieve → rerank → filter.

Inspired by Twitter/X's recommendation architecture, this module provides a
composable ``Pipeline`` that chains multiple recommendation models into a
production-style funnel.

Example
-------
>>> from rusket import ALS, BPR, ItemKNN, Pipeline
>>>
>>> als = ALS(factors=64).from_transactions(df, user_col="user", item_col="item").fit()
>>> bpr = BPR(factors=64).from_transactions(df, user_col="user", item_col="item").fit()
>>> knn = ItemKNN(k=50).from_transactions(df, user_col="user", item_col="item").fit()
>>>
>>> pipeline = Pipeline(
...     retrieve=[als, knn],           # cheap candidate generation
...     rerank=bpr,                    # expensive re-scoring
...     rules=rule_model,              # business rules (injected at the top)
...     filter=lambda ids, sc: (       # availability / block filter
...         [i for i in ids if i not in blocked],
...         [s for i, s in zip(ids, sc) if i not in blocked],
...     ),
... )
>>> items, scores = pipeline.recommend(user_id=42, n=10)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    """Return ``getattr(obj, name, default)``, catching property errors."""
    try:
        return getattr(obj, name, default)
    except (AttributeError, NotImplementedError, ValueError, RuntimeError):
        return default


def _as_valid_int(val: Any, upper: int | None = None) -> int | None:
    """Convert a non-bool integer-valued scalar to ``int`` within ``[0, upper)``."""
    import numpy as np

    if isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        ival = int(val)
    elif isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval) or fval != int(fval):
            return None
        ival = int(fval)
    else:
        return None
    return ival if (ival >= 0 and (upper is None or ival < upper)) else None


def _get_factor_arrays(model: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Safely extract 2D ``(user_factors, item_factors)`` numpy arrays if available."""
    import numpy as np

    try:
        uf, itf = model.user_factors, model.item_factors
    except (AttributeError, NotImplementedError, ValueError, RuntimeError):
        return None
    if not (isinstance(uf, np.ndarray) and isinstance(itf, np.ndarray)):
        return None
    return (uf, itf) if (uf.ndim == 2 and itf.ndim == 2 and uf.shape[1] == itf.shape[1]) else None


def _extract_biases(model: Any, n_users: int, n_items: int) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Extract ``(global_bias, user_biases, item_biases)`` from a model."""
    import numpy as np

    gb_raw = None
    for attr in ("global_bias", "global_mean", "_global_bias", "_global_mean"):
        gb_raw = _safe_getattr(model, attr, None)
        if gb_raw is not None:
            break
    vecs: list[np.ndarray | None] = []
    for pub, priv, expected in (("user_biases", "_user_biases", n_users), ("item_biases", "_item_biases", n_items)):
        raw = _safe_getattr(model, pub, None)
        if raw is None:
            raw = _safe_getattr(model, priv, None)
        if raw is None:
            vecs.append(None)
            continue
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != expected:
            raise ValueError(f"{type(model).__name__} {pub} shape {arr.shape} != expected ({expected},).")
        vecs.append(arr)
    return (float(gb_raw) if gb_raw is not None else 0.0), vecs[0], vecs[1]


def _score_from_factors(
    model: Any,
    user_id: int | Any,
    cids: np.ndarray,
    fill_value: float,
) -> np.ndarray | None:
    """Score ``cids`` using factor arrays and biases; ``None`` if unavailable."""
    import numpy as np

    factors = _get_factor_arrays(model)
    if factors is None:
        return None
    user_factors, item_factors = factors
    n_users, n_items = int(user_factors.shape[0]), int(item_factors.shape[0])
    uid = _as_valid_int(user_id, n_users)
    if uid is None:
        return None
    out = np.full(len(cids), fill_value, dtype=np.float64)
    valid_mask = (cids >= 0) & (cids < n_items)
    valid_ids = cids[valid_mask]
    if len(valid_ids) == 0:
        return out
    global_bias, user_biases, item_biases = _extract_biases(model, n_users, n_items)
    scored = np.asarray(item_factors[valid_ids], dtype=np.float64) @ np.asarray(user_factors[uid], dtype=np.float64)
    scored = scored + global_bias
    if user_biases is not None:
        scored = scored + float(user_biases[uid])
    if item_biases is not None:
        scored = scored + np.asarray(item_biases[valid_ids], dtype=np.float64)
    out[valid_mask] = scored
    return out


def _get_model_n_items(model: Any) -> int | None:
    """Return a model's item count when available, without raising on properties."""
    fitted = bool(_safe_getattr(model, "fitted", False))
    for attr in ("_n_items", "n_items"):
        n = _as_valid_int(_safe_getattr(model, attr, None))
        if n is not None and (n > 0 or fitted):
            return n
    factors = _get_factor_arrays(model)
    if factors is not None:
        return int(factors[1].shape[0])
    labels = _safe_getattr(model, "_item_labels", None)
    if labels is not None:
        try:
            length = len(labels)
        except TypeError:
            return None
        if length > 0 or fitted:
            return int(length)
    return None


def _get_model_item_labels(model: Any) -> list[Any] | None:
    """Return a model's ``_item_labels`` as a list when available."""
    labels = _safe_getattr(model, "_item_labels", None)
    return None if labels is None else list(labels)


def _top_n_deterministic(ids: np.ndarray, scores: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Filter non-finite scores and select top-``n`` by score desc, item ID asc."""
    import numpy as np

    id_arr, sc_arr = np.asarray(ids, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    if n <= 0 or len(id_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    mask = np.isfinite(sc_arr)
    if not np.all(mask):
        id_arr, sc_arr = id_arr[mask], sc_arr[mask]
    if len(id_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    order = np.lexsort((id_arr, -sc_arr))[:n]
    return id_arr[order], sc_arr[order]


def _normalize_retrievers(
    retrieve: Any | Mapping[str, Any] | Sequence[tuple[str, Any]] | Sequence[Any] | None,
) -> tuple[tuple[str, ...], list[Any]]:
    """Normalize retriever input into unique ``(names, models)``."""
    if retrieve is None:
        raise ValueError("At least one retriever model is required.")
    if isinstance(retrieve, (str, bytes)):
        raise TypeError("retrieve must be a model, mapping, or sequence of models, not str/bytes.")
    if isinstance(retrieve, Mapping):
        if not retrieve:
            raise ValueError("At least one retriever model is required.")
        for name in retrieve:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Retriever name must be a non-empty string, got {name!r}.")
        return tuple(retrieve.keys()), list(retrieve.values())
    if isinstance(retrieve, Sequence):
        if not retrieve:
            raise ValueError("At least one retriever model is required.")
        is_pair = [isinstance(el, tuple) and len(el) == 2 and isinstance(el[0], str) for el in retrieve]
        if all(is_pair):
            names: list[str] = []
            models: list[Any] = []
            seen: set[str] = set()
            for name, model in retrieve:
                if not name.strip():
                    raise ValueError(f"Retriever name must be a non-empty string, got {name!r}.")
                if name in seen:
                    raise ValueError(f"Duplicate retriever name: {name!r}.")
                seen.add(name)
                names.append(name)
                models.append(model)
            return tuple(names), models
        if any(is_pair):
            raise ValueError("Mixed named (str, model) pairs and unnamed retrievers are not supported.")
        models = list(retrieve)
        bases = [type(m).__name__.lower() or "retriever" for m in models]
        counts, next_idx, used, names = Counter(bases), defaultdict(int), set(), []
        for base in bases:
            if counts[base] == 1 and base not in used:
                candidate = base
            else:
                idx = next_idx[base]
                while (candidate := f"{base}_{idx}") in used:
                    idx += 1
                next_idx[base] = idx + 1
            used.add(candidate)
            names.append(candidate)
        return tuple(names), models
    return (type(retrieve).__name__.lower() or "retriever",), [retrieve]


def _validate_item_id_array(values: Any, name: str, n_items: int | None) -> np.ndarray:
    """Validate a 1D collection of non-negative integer item IDs."""
    import numpy as np

    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a 1D sequence of non-negative integers, not str/bytes.")
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")

    validated: list[int] = []
    for raw in arr.tolist():
        item_id = _as_valid_int(raw, n_items)
        if item_id is None:
            bound_msg = f" and < {n_items}" if n_items is not None else ""
            raise ValueError(f"Invalid item ID {raw!r} in {name}; expected integer >= 0{bound_msg}.")
        validated.append(item_id)
    return np.asarray(validated, dtype=np.int64)


def _get_seen_items(model: Any, user_id: Any) -> set[int]:
    """Return seen item indices from CSR fit arrays when available."""
    indptr, indices = _safe_getattr(model, "_fit_indptr", None), _safe_getattr(model, "_fit_indices", None)
    if indptr is None or indices is None:
        return set()
    try:
        uid = _as_valid_int(user_id, len(indptr) - 1)
    except TypeError:
        return set()
    if uid is None:
        return set()
    start, end = int(indptr[uid]), int(indptr[uid + 1])
    return set() if (start < 0 or end < start) else {int(i) for i in indices[start:end]}


def _score_candidates_for_model(model: Any, user_id: int | Any, candidate_ids: np.ndarray) -> np.ndarray:
    """Score explicit ``candidate_ids`` with ``model``, preferring ``score_candidates``."""
    import numpy as np

    cids = np.asarray(candidate_ids, dtype=np.int64)
    if len(cids) == 0:
        return np.array([], dtype=np.float64)

    score_fn = _safe_getattr(model, "score_candidates", None)
    if callable(score_fn):
        scores = np.asarray(score_fn(user_id, cids), dtype=np.float64)
        if scores.shape != (len(cids),):
            raise ValueError(
                f"{type(model).__name__}.score_candidates returned shape {scores.shape}, expected ({len(cids)},)."
            )
        return scores

    scored = _score_from_factors(model, user_id, cids, fill_value=float("nan"))
    if scored is not None:
        return scored

    n_all = _get_model_n_items(model)
    if n_all is not None and n_all > 0:
        try:
            ids, sc = model.recommend_items(user_id=user_id, n=n_all, exclude_seen=False)
            score_map = {int(i): float(s) for i, s in zip(ids, sc, strict=False)}
            return np.asarray([score_map.get(int(cid), np.nan) for cid in cids], dtype=np.float64)
        except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
            pass

    return np.full(len(cids), np.nan, dtype=np.float64)


def _retrieve_candidates(
    model: Any,
    user_id: int | Any,
    n_candidates: int,
    exclude_seen: bool,
    active_ids: np.ndarray | None,
) -> tuple[list[int], list[float]]:
    """Retrieve top-``n_candidates`` from one model, honoring ``active_items``."""
    import numpy as np

    if n_candidates <= 0:
        return [], []

    if active_ids is None:
        ids, scores = model.recommend_items(user_id=user_id, n=n_candidates, exclude_seen=exclude_seen)
        return [int(i) for i in ids], [float(s) for s in scores]

    if len(active_ids) == 0:
        return [], []

    active_list = active_ids.tolist()
    try:
        ids, scores = model.recommend_items(
            user_id=user_id,
            n=n_candidates,
            exclude_seen=exclude_seen,
            active_items=active_list,
        )
        return [int(i) for i in ids], [float(s) for s in scores]
    except TypeError:
        pass

    eligible = active_ids
    if exclude_seen:
        seen = _get_seen_items(model, user_id)
        if seen:
            eligible = np.asarray([int(i) for i in eligible if int(i) not in seen], dtype=np.int64)
    if len(eligible) == 0:
        return [], []

    scored = _score_candidates_for_model(model, user_id, eligible)
    if np.all(np.isnan(scored)):
        active_set = set(active_list)
        n_all = _get_model_n_items(model)
        ask_n = max(n_candidates, n_all) if n_all is not None else n_candidates
        ids, scores = model.recommend_items(user_id=user_id, n=ask_n, exclude_seen=exclude_seen)
        f_ids = [int(i) for i in ids if int(i) in active_set]
        f_scores = [float(s) for i, s in zip(ids, scores, strict=False) if int(i) in active_set]
        top_i, top_s = _top_n_deterministic(np.asarray(f_ids), np.asarray(f_scores), n_candidates)
        return top_i.tolist(), top_s.tolist()

    top_i, top_s = _top_n_deterministic(eligible, scored, n_candidates)
    return top_i.tolist(), top_s.tolist()


class Pipeline:
    """Multi-stage recommendation pipeline.

    Composes multiple recommendation models into a **retrieve → rerank → filter**
    funnel, following the architecture used by production recommendation systems
    at Twitter/X, YouTube, and Spotify.

    Parameters
    ----------
    retrieve : model, mapping, sequence of (name, model), or sequence of models
        One or more ``ImplicitRecommender`` instances used for candidate
        generation.  Accepts a single model, a sequence of models, a
        ``Mapping[str, model]``, or a sequence of ``(name, model)`` pairs.
        Unique names are stored in ``self.retriever_names``.
    rerank : model, optional
        An ``ImplicitRecommender`` used to re-score the merged candidate set.
        Typically a heavier model (e.g. BPR or LightGCN) that produces
        higher-quality rankings on a smaller candidate pool.
    rules : model or list, optional
        One or more ``RuleBasedRecommender`` instances.  Rules are evaluated for
        the user's history and injected into the candidate set *after* re-ranking,
        with an artificially boosted score (e.g., +1,000,000) to ensure they
        always surface at the very top of the final recommendations.
    filter : callable, optional
        A function ``(item_ids, scores) -> (filtered_ids, filtered_scores)``
        applied at the very end.  Use for block lists, category restrictions,
        recency filters, NSFW removal, etc.
    merge_strategy : {'max', 'mean', 'sum', 'rrf'}, default='max'
        How to combine scores when multiple retrievers return the same item.
        ``'rrf'`` uses Reciprocal Rank Fusion with ``k=60``.

    Examples
    --------
    >>> pipeline = Pipeline(
    ...     retrieve=[als, item_knn],
    ...     rerank=bpr,
    ...     rules=my_curated_rules,
    ...     filter=lambda ids, sc: (
    ...         [i for i in ids if i not in blocked_set],
    ...         [s for i, s in zip(ids, sc) if i not in blocked_set],
    ...     ),
    ... )
    >>> items, scores = pipeline.recommend(user_id=42, n=10)
    """

    def __init__(
        self,
        retrieve: Any | Mapping[str, Any] | Sequence[tuple[str, Any]] | Sequence[Any] | None = None,
        rerank: Any | None = None,
        rules: Any | list[Any] | None = None,
        filter: Callable[[list[Any], list[float]], tuple[list[Any], list[float]]] | None = None,
        merge_strategy: Literal["max", "mean", "sum", "rrf"] = "max",
    ) -> None:
        self.retriever_names: tuple[str, ...]
        self.retrievers: list[Any]
        self.retriever_names, self.retrievers = _normalize_retrievers(retrieve)
        self.reranker: Any | None = rerank
        self.rules: list[Any] = (
            list(rules) if isinstance(rules, (list, tuple)) else ([rules] if rules is not None else [])
        )
        self.filter_fn: Callable[[list[Any], list[float]], tuple[list[Any], list[float]]] | None = filter
        self.merge_strategy: str = merge_strategy
        self._validate_item_alignment()

    def _validate_item_alignment(self) -> None:
        """Validate matching ``n_items`` and ``_item_labels`` across all stages."""
        models = list(zip(self.retriever_names, self.retrievers, strict=True))
        if self.reranker is not None:
            models.append(("reranker", self.reranker))
        ref_n_name = ref_lbl_name = None
        ref_n_items: int | None = None
        ref_labels: list[Any] | None = None
        for label, model in models:
            n_items = _get_model_n_items(model)
            if n_items is not None:
                if ref_n_items is None:
                    ref_n_name, ref_n_items = label, n_items
                elif n_items != ref_n_items:
                    raise ValueError(
                        f"Item ID alignment mismatch: '{label}' has n_items={n_items}, "
                        f"expected {ref_n_items} (from '{ref_n_name}')."
                    )
            item_labels = _get_model_item_labels(model)
            if item_labels is not None:
                if ref_labels is None:
                    ref_lbl_name, ref_labels = label, item_labels
                elif len(item_labels) != len(ref_labels) or item_labels != ref_labels:
                    raise ValueError(
                        f"Item ID alignment mismatch: '{label}' _item_labels do not match "
                        f"'{ref_lbl_name}' _item_labels order/contents."
                    )

    def __repr__(self) -> str:
        retriever_desc = [
            f"{name}:{type(r).__name__}" for name, r in zip(self.retriever_names, self.retrievers, strict=True)
        ]
        reranker_name = type(self.reranker).__name__ if self.reranker else "None"
        rules_name = [type(r).__name__ for r in self.rules] if self.rules else "None"
        filter_name = "custom" if self.filter_fn else "None"
        return (
            f"Pipeline(retrieve={retriever_desc}, "
            f"rerank={reranker_name}, rules={rules_name}, filter={filter_name}, "
            f"merge={self.merge_strategy})"
        )

    def recommend(
        self,
        user_id: int | Any,
        n: int = 10,
        exclude_seen: bool = True,
        retrieve_k: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the full pipeline for a single user.

        Parameters
        ----------
        user_id : int or any
            The user to generate recommendations for.
        n : int, default=10
            Number of final items to return.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with.
        retrieve_k : int, optional
            Number of candidates per retriever.  Defaults to ``n * 10``
            to produce a wide candidate pool for re-ranking.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(item_ids, scores)`` arrays, sorted by descending score.
        """
        import numpy as np

        k = retrieve_k or n * 10

        # ── Stage 1: Retrieve ──────────────────────────────────────────────
        merged = self._retrieve(user_id, k, exclude_seen)

        if not merged:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        candidate_ids = np.array(list(merged.keys()), dtype=np.int64)
        candidate_scores = np.array(list(merged.values()), dtype=np.float64)

        # ── Stage 2: Rerank ────────────────────────────────────────────────
        if self.reranker is not None:
            candidate_scores = self._rerank_for_user(user_id, candidate_ids, candidate_scores)

        # ── Stage 3: Rules ─────────────────────────────────────────────────
        if self.rules:
            candidate_ids, candidate_scores = self._inject_rules(
                user_id, candidate_ids, candidate_scores, n, exclude_seen
            )

        # ── Stage 4: Filter ────────────────────────────────────────────────
        if self.filter_fn is not None:
            candidate_ids, candidate_scores = self._filter(candidate_ids, candidate_scores)
            if len(candidate_ids) == 0:
                return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        # ── Final: deterministic finite-filtered sort and top-N ───────────
        return _top_n_deterministic(candidate_ids, candidate_scores, n)

    def candidate_features(
        self,
        user_id: int,
        *,
        n_candidates: int = 100,
        exclude_seen: bool = True,
        active_items: Any | None = None,
        candidate_ids: Any | None = None,
        rrf_k: float = 60.0,
    ) -> pd.DataFrame:
        """Build a per-candidate feature table across all retrievers and optional reranker.

        Parameters
        ----------
        user_id : int
            Target user index (or user ID accepted by the component models).
        n_candidates : int, default=100
            Number of top candidates to retrieve from each retriever.
        exclude_seen : bool, default=True
            Whether to exclude items the user has already interacted with during retrieval.
        active_items : sequence of int, optional
            Restrict retrieved candidates to these non-negative item IDs when
            ``candidate_ids`` is ``None`` (and when computing per-retriever ranks/RRF).
        candidate_ids : sequence of int, optional
            Explicit candidate item IDs to score. When ``None``, uses the sorted
            unique union of candidates retrieved by all retrievers.
        rrf_k : float, default=60.0
            Reciprocal Rank Fusion smoothing constant. Must be finite and ``>= 0.0``.

        Returns
        -------
        pd.DataFrame
            Columns ``["item_id", *per_retriever_cols, "rrf_score", ...]`` where
            each named retriever contributes ``"{name}_score"``, ``"{name}_rank"``
            (1-based ``float``, ``np.nan`` if not retrieved), and ``"{name}_rrf"``
            (``1.0 / (rrf_k + rank)`` if retrieved, else ``0.0``). Includes
            ``"reranker_score"`` when ``self.reranker is not None``. Sorted by
            ``reranker_score`` (if present) or ``rrf_score`` descending, breaking
            ties by ascending ``item_id``.

        Raises
        ------
        ValueError
            If ``rrf_k``, ``n_candidates``, ``active_items``, or ``candidate_ids``
            are invalid, or if a retriever name collides with reserved columns.
        """
        import numpy as np

        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")

        if isinstance(rrf_k, bool) or not math.isfinite(float(rrf_k)) or float(rrf_k) < 0.0:
            raise ValueError(f"rrf_k must be finite and >= 0.0, got {rrf_k!r}.")
        rrf_k_f = float(rrf_k)

        n_cands = _as_valid_int(n_candidates)
        if n_cands is None:
            raise ValueError(f"n_candidates must be a non-negative integer, got {n_candidates!r}.")

        for name in self.retriever_names:
            if name == "rrf" or (self.reranker is not None and name == "reranker"):
                raise ValueError(f"Retriever name {name!r} collides with a reserved candidate_features column.")

        n_items: int | None = None
        for model in (*self.retrievers, *((self.reranker,) if self.reranker is not None else ())):
            n_items = _get_model_n_items(model)
            if n_items is not None:
                break

        active_ids: np.ndarray | None = None
        if active_items is not None:
            active_ids = np.unique(_validate_item_id_array(active_items, "active_items", n_items))

        # Gather per-retriever ranked lists for rank/RRF features (and union when needed).
        per_ret_ranks: list[dict[int, int]] = []
        union_ids: set[int] = set()
        for model in self.retrievers:
            ret_ids, _ret_scores = _retrieve_candidates(model, user_id, n_cands, exclude_seen, active_ids)
            rank_map: dict[int, int] = {}
            for rank, item_id in enumerate(ret_ids, start=1):
                if item_id not in rank_map:
                    rank_map[item_id] = rank
            per_ret_ranks.append(rank_map)
            if candidate_ids is None:
                union_ids.update(rank_map.keys())

        if candidate_ids is None:
            cids = np.asarray(sorted(union_ids), dtype=np.int64)
        else:
            cids = np.unique(_validate_item_id_array(candidate_ids, "candidate_ids", n_items))

        columns: list[str] = ["item_id"]
        for name in self.retriever_names:
            columns.extend((f"{name}_score", f"{name}_rank", f"{name}_rrf"))
        columns.append("rrf_score")
        if self.reranker is not None:
            columns.append("reranker_score")

        if len(cids) == 0:
            empty_data: dict[str, Any] = {
                col: pd.Series([], dtype="int64" if col == "item_id" else "float64") for col in columns
            }
            return pd.DataFrame(empty_data, columns=columns)

        data: dict[str, np.ndarray] = {"item_id": cids}
        rrf_total = np.zeros(len(cids), dtype=np.float64)
        cids_list = cids.tolist()

        for name, model, rank_map in zip(self.retriever_names, self.retrievers, per_ret_ranks, strict=True):
            scores = _score_candidates_for_model(model, user_id, cids)
            ranks = np.asarray(
                [float(rank_map[cid]) if cid in rank_map else np.nan for cid in cids_list], dtype=np.float64
            )
            rrfs = np.asarray(
                [1.0 / (rrf_k_f + rank_map[cid]) if cid in rank_map else 0.0 for cid in cids_list],
                dtype=np.float64,
            )
            data[f"{name}_score"] = scores
            data[f"{name}_rank"] = ranks
            data[f"{name}_rrf"] = rrfs
            rrf_total = rrf_total + rrfs

        data["rrf_score"] = rrf_total
        sort_col = "rrf_score"
        if self.reranker is not None:
            data["reranker_score"] = _score_candidates_for_model(self.reranker, user_id, cids)
            sort_col = "reranker_score"

        sort_vals = data[sort_col]
        sort_key = np.where(np.isfinite(sort_vals), -sort_vals, np.inf)
        order = np.lexsort((cids, sort_key))
        sorted_data = {col: data[col][order] for col in columns}
        return pd.DataFrame(sorted_data, columns=columns)

    def recommend_batch(
        self,
        user_ids: list[int | Any] | np.ndarray | None = None,
        n: int = 10,
        exclude_seen: bool = True,
        retrieve_k: int | None = None,
        format: str = "pandas",
    ) -> Any:
        """Batch recommendations for multiple users.

        Uses the **Rust-accelerated** fast path when all models expose
        ``user_factors`` / ``item_factors`` and share the same user indexing.
        Falls back to the Python per-user loop otherwise.

        Parameters
        ----------
        user_ids : list or array, optional
            Users to score.  If None, uses all users from the first retriever.
        n : int, default=10
            Items per user.
        exclude_seen : bool, default=True
            Whether to exclude items users have already interacted with.
        retrieve_k : int, optional
            Candidates per retriever (default: ``n * 10``).
        format : str, default='pandas'
            Output format: ``'pandas'``, ``'polars'``, or ``'records'``.

        Returns
        -------
        DataFrame or list of dicts
            Columns: ``user_id``, ``item_ids``, ``scores``.
        """
        if user_ids is None:
            first = self.retrievers[0]
            n_users = _safe_getattr(first, "_n_users", None)
            if n_users is None:
                uf = _safe_getattr(first, "user_factors", None)
                if uf is not None:
                    n_users = uf.shape[0]  # type: ignore[union-attr]
            if n_users is None:
                raise ValueError("Cannot infer user_ids — pass them explicitly.")
            user_ids = list(range(n_users))

        k = retrieve_k or n * 10

        # ── Try Rust fast path ─────────────────────────────────────────────
        result = self._try_rust_batch(list(user_ids), n, k, exclude_seen)
        if result is not None:
            return self._format_batch_result(result, format)

        # ── Python fallback ────────────────────────────────────────────────
        records: list[dict[str, Any]] = []
        for uid in user_ids:
            ids, scores = self.recommend(uid, n=n, exclude_seen=exclude_seen, retrieve_k=retrieve_k)
            records.append(
                {
                    "user_id": uid,
                    "item_ids": ids.tolist(),
                    "scores": scores.tolist(),
                }
            )

        return self._format_batch_result(records, format)

    def _try_rust_batch(
        self,
        user_ids: list[Any],
        n: int,
        retrieve_k: int,
        exclude_seen: bool,
    ) -> list[dict[str, Any]] | None:
        """Attempt Rust-accelerated batch scoring.

        Returns None if models don't support the fast path.
        """
        import numpy as np

        # All models must expose user_factors/item_factors numpy arrays
        try:
            retriever_uf, retriever_if, n_items_list, k_factors_list = [], [], [], []
            retriever_gb, retriever_ub, retriever_ib = [], [], []
            n_users: int | None = None
            for model in self.retrievers:
                factors = _get_factor_arrays(model)
                if factors is None:
                    return None
                uf, itf = factors
                if n_users is None:
                    n_users = int(uf.shape[0])
                elif uf.shape[0] != n_users:
                    return None
                n_items_i, k_i = int(itf.shape[0]), int(itf.shape[1])
                gb, ub, ib = _extract_biases(model, n_users, n_items_i)
                retriever_uf.append(np.ascontiguousarray(uf, dtype=np.float32))
                retriever_if.append(np.ascontiguousarray(itf, dtype=np.float32))
                n_items_list.append(n_items_i)
                k_factors_list.append(k_i)
                retriever_gb.append(float(gb))
                retriever_ub.append(None if ub is None else np.ascontiguousarray(ub, dtype=np.float32))
                retriever_ib.append(None if ib is None else np.ascontiguousarray(ib, dtype=np.float32))
            if n_users is None:
                return None

            indptr_raw = _safe_getattr(self.retrievers[0], "_fit_indptr", None)
            indices_raw = _safe_getattr(self.retrievers[0], "_fit_indices", None)
            if exclude_seen and indptr_raw is not None and indices_raw is not None:
                indptr, indices = np.asarray(indptr_raw, dtype=np.int64), np.asarray(indices_raw, dtype=np.int32)
            else:
                indptr, indices = np.zeros(n_users + 1, dtype=np.int64), np.array([], dtype=np.int32)

            reranker_uf = reranker_if = reranker_ub = reranker_ib = None
            n_reranker_items = k_rerank = 0
            reranker_gb = 0.0
            if self.reranker is not None:
                rr_factors = _get_factor_arrays(self.reranker)
                if rr_factors is None or rr_factors[0].shape[0] != n_users:
                    return None
                ruf, rif = rr_factors
                reranker_uf = np.ascontiguousarray(ruf, dtype=np.float32)
                reranker_if = np.ascontiguousarray(rif, dtype=np.float32)
                n_reranker_items, k_rerank = int(rif.shape[0]), int(rif.shape[1])
                rgb, rub, rib = _extract_biases(self.reranker, n_users, n_reranker_items)
                reranker_gb = float(rgb)
                reranker_ub = None if rub is None else np.ascontiguousarray(rub, dtype=np.float32)
                reranker_ib = None if rib is None else np.ascontiguousarray(rib, dtype=np.float32)

            merge_map = {"max": 0, "sum": 1, "mean": 2, "rrf": 3}
            if self.merge_strategy not in merge_map:
                return None
            if n <= 0 or retrieve_k <= 0:
                return [{"user_id": uid, "item_ids": [], "scores": []} for uid in user_ids]
            rust_top_k = max(n, retrieve_k) if (self.filter_fn is not None or self.rules) else n

            unique_uids: list[int] = []
            seen_uids: set[int] = set()
            for uid in user_ids:
                u_int = _as_valid_int(uid, n_users)
                if u_int is None:
                    return None
                if u_int not in seen_uids:
                    seen_uids.add(u_int)
                    unique_uids.append(u_int)

            from .. import _rusket as _rust  # type: ignore[attr-defined]

            all_uids, all_iids, all_scores = _rust.pipeline_batch_recommend(
                retriever_uf,
                retriever_if,
                n_users,
                n_items_list,
                k_factors_list,
                rust_top_k,
                retrieve_k,
                merge_map[self.merge_strategy],
                indptr,
                indices,
                reranker_uf,
                reranker_if,
                n_reranker_items,
                k_rerank,
                np.asarray(unique_uids, dtype=np.uintp),
                budget_bytes=67_108_864,
                retriever_global_biases=retriever_gb,
                retriever_user_biases_list=retriever_ub,
                retriever_item_biases_list=retriever_ib,
                reranker_global_bias=reranker_gb,
                reranker_user_biases=reranker_ub,
                reranker_item_biases=reranker_ib,
            )
            all_uids, all_iids, all_scores_arr = np.asarray(all_uids), np.asarray(all_iids), np.asarray(all_scores)
            if len(all_uids) == 0:
                return [{"user_id": uid, "item_ids": [], "scores": []} for uid in user_ids]

            requested = set(user_ids)
            user_results: dict[int, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
            for i in range(len(all_uids)):
                uid = int(all_uids[i])
                if uid in requested:
                    user_results[uid][0].append(int(all_iids[i]))
                    user_results[uid][1].append(float(all_scores_arr[i]))

            records: list[dict[str, Any]] = []
            for uid in user_ids:
                raw_items, raw_scores = user_results.get(int(uid), ([], []))
                item_ids, scores = list(raw_items), list(raw_scores)
                if self.rules and item_ids:
                    new_i, new_s = self._inject_rules(
                        uid, np.array(item_ids, dtype=np.int64), np.array(scores, dtype=np.float64), n, exclude_seen
                    )
                    item_ids, scores = new_i.tolist(), new_s.tolist()
                if self.filter_fn is not None and item_ids:
                    item_ids, scores = self.filter_fn(item_ids, scores)
                if n <= 0:
                    item_ids, scores = [], []
                elif self.rules or self.filter_fn is not None or len(item_ids) > n:
                    top_i, top_s = _top_n_deterministic(
                        np.asarray(item_ids, dtype=np.int64), np.asarray(scores, dtype=np.float64), n
                    )
                    item_ids, scores = top_i.tolist(), top_s.tolist()
                records.append({"user_id": uid, "item_ids": list(item_ids), "scores": list(scores)})
            return records

        except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
            return None

    @staticmethod
    def _format_batch_result(records: list[dict[str, Any]], format: str) -> Any:
        """Format batch results into the requested output type."""
        if format == "records":
            return records
        from .._internal._dependencies import import_optional_dependency

        mod = import_optional_dependency("polars" if format == "polars" else "pandas")
        return mod.DataFrame(records)

    # ── Internal stages ────────────────────────────────────────────────────

    def _retrieve(
        self,
        user_id: int | Any,
        k: int,
        exclude_seen: bool,
    ) -> dict[int, float]:
        """Merge candidates from all retrievers.

        Returns a dict of ``{item_id: merged_score}``.
        """
        import math

        merged: dict[int, list[float]] = {}
        rrf_scores: dict[int, float] = {}
        rrf_k = 60.0

        for model in self.retrievers:
            try:
                ids, scores = model.recommend_items(user_id=user_id, n=k, exclude_seen=exclude_seen)
            except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
                continue

            for rank, (item_id, score) in enumerate(zip(ids, scores, strict=False), start=1):
                item_key = int(item_id)
                f_score = float(score)
                if self.merge_strategy == "rrf":
                    rrf_scores[item_key] = rrf_scores.get(item_key, 0.0) + 1.0 / (rrf_k + rank)
                elif math.isfinite(f_score):
                    merged.setdefault(item_key, []).append(f_score)

        if self.merge_strategy == "rrf":
            return rrf_scores

        # Aggregate per merge strategy
        if self.merge_strategy == "sum":
            return {item_id: sum(sc) for item_id, sc in merged.items()}
        if self.merge_strategy == "mean":
            return {item_id: sum(sc) / len(sc) for item_id, sc in merged.items()}
        return {item_id: max(sc) for item_id, sc in merged.items()}

    def _rerank_for_user(
        self,
        user_id: int | Any,
        candidate_ids: np.ndarray,
        candidate_scores: np.ndarray,
    ) -> np.ndarray:
        """Re-score candidates using the reranker (preferring ``score_candidates``)."""
        import numpy as np

        reranker = self.reranker
        if reranker is None:
            return candidate_scores
        ids, base_scores = np.asarray(candidate_ids, dtype=np.int64), np.asarray(candidate_scores, dtype=np.float64)
        if len(ids) == 0:
            return base_scores
        n_items = _get_model_n_items(reranker)
        valid_mask = ids >= 0 if n_items is None else (ids >= 0) & (ids < n_items)
        new_scores = np.full(len(ids), -np.inf, dtype=np.float64)
        valid_ids = ids[valid_mask]
        if len(valid_ids) == 0:
            return new_scores
        score_fn = _safe_getattr(reranker, "score_candidates", None)
        if callable(score_fn):
            try:
                sc = np.asarray(score_fn(user_id, valid_ids), dtype=np.float64)
                if sc.shape == (len(valid_ids),):
                    new_scores[valid_mask] = sc
                    return new_scores
            except (AttributeError, NotImplementedError, TypeError, ValueError, IndexError, RuntimeError):
                pass
        scored = _score_from_factors(reranker, user_id, ids, fill_value=-np.inf)
        return base_scores if scored is None else scored

    def _inject_rules(
        self,
        user_id: int | Any,
        candidate_ids: np.ndarray,
        candidate_scores: np.ndarray,
        n: int,
        exclude_seen: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inject curated rules with a +1,000,000 score boost so they surface first."""
        import numpy as np

        if not self.rules:
            return candidate_ids, candidate_scores
        rule_merged: dict[int, float] = {}
        for r_model in self.rules:
            try:
                ids, scores = r_model.recommend_items(user_id=user_id, n=n, exclude_seen=exclude_seen)
                for item_id, score in zip(ids, scores, strict=False):
                    item_key, rule_score = int(item_id), float(score) + 1_000_000.0
                    if item_key not in rule_merged or rule_score > rule_merged[item_key]:
                        rule_merged[item_key] = rule_score
            except Exception:
                continue
        if not rule_merged:
            return candidate_ids, candidate_scores
        final_ids, final_scores = candidate_ids.tolist(), candidate_scores.tolist()
        existing_map = {int(_id): idx for idx, _id in enumerate(final_ids)}
        for rule_id, rule_score in rule_merged.items():
            if rule_id in existing_map:
                final_scores[existing_map[rule_id]] = rule_score
            else:
                final_ids.append(rule_id)
                final_scores.append(rule_score)
        return np.array(final_ids, dtype=np.int64), np.array(final_scores, dtype=np.float64)

    def _filter(self, candidate_ids: np.ndarray, candidate_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the user-supplied filter function."""
        import numpy as np

        if self.filter_fn is None:
            return candidate_ids, candidate_scores
        filtered_ids, filtered_scores = self.filter_fn(candidate_ids.tolist(), [float(s) for s in candidate_scores])
        return np.array(filtered_ids, dtype=np.int64), np.array(filtered_scores, dtype=np.float64)
