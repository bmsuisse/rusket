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

_MERGE_CODES = {"max": 0, "sum": 1, "mean": 2, "rrf": 3}
_RULE_BOOST = 1_000_000.0


def _try_getattr(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        return getattr(obj, attr, default)
    except (AttributeError, NotImplementedError, ValueError, RuntimeError):
        return default


def _parse_nonneg_int(val: Any, upper: int | None = None) -> int | None:
    import numpy as np

    if isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or fv != int(fv):
            return None
        iv = int(fv)
    else:
        return None
    return iv if (iv >= 0 and (upper is None or iv < upper)) else None


def _extract_factors(model: Any) -> tuple[np.ndarray, np.ndarray] | None:
    import numpy as np

    try:
        uf, itf = model.user_factors, model.item_factors
    except (AttributeError, NotImplementedError, ValueError, RuntimeError):
        return None
    if not (isinstance(uf, np.ndarray) and isinstance(itf, np.ndarray)):
        return None
    if uf.ndim != 2 or itf.ndim != 2 or uf.shape[1] != itf.shape[1]:
        return None
    return uf, itf


def _extract_model_biases(
    model: Any,
    n_users: int,
    n_items: int,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    import numpy as np

    gb = 0.0
    for attr in ("global_bias", "global_mean", "_global_bias", "_global_mean"):
        raw = _try_getattr(model, attr)
        if raw is not None:
            gb = float(raw)
            break

    def _bias_vec(pub: str, priv: str, expected: int) -> np.ndarray | None:
        raw = _try_getattr(model, pub)
        if raw is None:
            raw = _try_getattr(model, priv)
        if raw is None:
            return None
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != expected:
            raise ValueError(f"{type(model).__name__} {pub} shape {arr.shape} != expected ({expected},).")
        return arr

    return gb, _bias_vec("user_biases", "_user_biases", n_users), _bias_vec("item_biases", "_item_biases", n_items)


def _dot_score_candidates(
    model: Any,
    user_id: Any,
    cids: np.ndarray,
    fill_value: float,
) -> np.ndarray | None:
    import numpy as np

    factors = _extract_factors(model)
    if factors is None:
        return None
    uf, itf = factors
    n_users, n_items = int(uf.shape[0]), int(itf.shape[0])
    uid = _parse_nonneg_int(user_id, n_users)
    if uid is None:
        return None

    scores = np.full(len(cids), fill_value, dtype=np.float64)
    in_bounds = (cids >= 0) & (cids < n_items)
    valid = cids[in_bounds]
    if len(valid) == 0:
        return scores

    gb, ub, ib = _extract_model_biases(model, n_users, n_items)
    vals = np.asarray(itf[valid], dtype=np.float64) @ np.asarray(uf[uid], dtype=np.float64) + gb
    if ub is not None:
        vals = vals + float(ub[uid])
    if ib is not None:
        vals = vals + ib[valid]
    scores[in_bounds] = vals
    return scores


def _model_item_count(model: Any) -> int | None:
    fitted = bool(_try_getattr(model, "fitted", False))
    for attr in ("_n_items", "n_items"):
        n = _parse_nonneg_int(_try_getattr(model, attr))
        if n is not None and (n > 0 or fitted):
            return n
    factors = _extract_factors(model)
    if factors is not None:
        return int(factors[1].shape[0])
    labels = _try_getattr(model, "_item_labels")
    if labels is not None:
        try:
            length = len(labels)
        except TypeError:
            return None
        if length > 0 or fitted:
            return int(length)
    return None


def _select_top_n(ids: np.ndarray, scores: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    id_arr = np.asarray(ids, dtype=np.int64)
    sc_arr = np.asarray(scores, dtype=np.float64)
    if n <= 0 or len(id_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    finite = np.isfinite(sc_arr)
    if not np.all(finite):
        id_arr, sc_arr = id_arr[finite], sc_arr[finite]
    if len(id_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    order = np.lexsort((id_arr, -sc_arr))[:n]
    return id_arr[order], sc_arr[order]


def _parse_retrievers(
    retrieve: Any | Mapping[str, Any] | Sequence[tuple[str, Any]] | Sequence[Any] | None,
) -> tuple[tuple[str, ...], list[Any]]:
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
        pair_flags = [isinstance(el, tuple) and len(el) == 2 and isinstance(el[0], str) for el in retrieve]
        if all(pair_flags):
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
        if any(pair_flags):
            raise ValueError("Mixed named (str, model) pairs and unnamed retrievers are not supported.")

        models = list(retrieve)
        bases = [type(m).__name__.lower() or "retriever" for m in models]
        freq = Counter(bases)
        next_num: dict[str, int] = defaultdict(int)
        used: set[str] = set()
        out_names: list[str] = []
        for base in bases:
            if freq[base] == 1 and base not in used:
                label = base
            else:
                idx = next_num[base]
                while (label := f"{base}_{idx}") in used:
                    idx += 1
                next_num[base] = idx + 1
            used.add(label)
            out_names.append(label)
        return tuple(out_names), models

    return (type(retrieve).__name__.lower() or "retriever",), [retrieve]


def _validate_id_list(values: Any, label: str, n_items: int | None) -> np.ndarray:
    import numpy as np

    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a 1D sequence of non-negative integers, not str/bytes.")
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1D, got shape {arr.shape}.")
    checked: list[int] = []
    bound_text = f" and < {n_items}" if n_items is not None else ""
    for item in arr.tolist():
        parsed = _parse_nonneg_int(item, n_items)
        if parsed is None:
            raise ValueError(f"Invalid item ID {item!r} in {label}; expected integer >= 0{bound_text}.")
        checked.append(parsed)
    return np.asarray(checked, dtype=np.int64)


def _user_seen_items(model: Any, user_id: Any) -> set[int]:
    indptr = _try_getattr(model, "_fit_indptr")
    indices = _try_getattr(model, "_fit_indices")
    if indptr is None or indices is None:
        return set()
    try:
        uid = _parse_nonneg_int(user_id, len(indptr) - 1)
    except TypeError:
        return set()
    if uid is None:
        return set()
    lo, hi = int(indptr[uid]), int(indptr[uid + 1])
    return set() if (lo < 0 or hi < lo) else {int(i) for i in indices[lo:hi]}


def _score_model_candidates(model: Any, user_id: Any, cids: np.ndarray) -> np.ndarray:
    import numpy as np

    ids = np.asarray(cids, dtype=np.int64)
    if len(ids) == 0:
        return np.array([], dtype=np.float64)

    scorer = _try_getattr(model, "score_candidates")
    if callable(scorer):
        out = np.asarray(scorer(user_id, ids), dtype=np.float64)
        if out.shape != (len(ids),):
            raise ValueError(
                f"{type(model).__name__}.score_candidates returned shape {out.shape}, expected ({len(ids)},)."
            )
        return out

    dot_scores = _dot_score_candidates(model, user_id, ids, fill_value=float("nan"))
    if dot_scores is not None:
        return dot_scores

    n_all = _model_item_count(model)
    if n_all is not None and n_all > 0:
        try:
            rec_ids, rec_scores = model.recommend_items(user_id=user_id, n=n_all, exclude_seen=False)
            lookup = {int(i): float(s) for i, s in zip(rec_ids, rec_scores, strict=False)}
            return np.asarray([lookup.get(int(cid), np.nan) for cid in ids], dtype=np.float64)
        except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
            pass

    return np.full(len(ids), np.nan, dtype=np.float64)


def _fetch_retriever_candidates(
    model: Any,
    user_id: Any,
    n_candidates: int,
    exclude_seen: bool,
    active_ids: np.ndarray | None,
) -> tuple[list[int], list[float]]:
    import numpy as np

    if n_candidates <= 0:
        return [], []
    if active_ids is None:
        ids, sc = model.recommend_items(user_id=user_id, n=n_candidates, exclude_seen=exclude_seen)
        return [int(i) for i in ids], [float(s) for s in sc]
    if len(active_ids) == 0:
        return [], []

    active_list = active_ids.tolist()
    try:
        ids, sc = model.recommend_items(
            user_id=user_id,
            n=n_candidates,
            exclude_seen=exclude_seen,
            active_items=active_list,
        )
        return [int(i) for i in ids], [float(s) for s in sc]
    except TypeError:
        pass

    eligible = active_ids
    if exclude_seen:
        seen = _user_seen_items(model, user_id)
        if seen:
            eligible = np.asarray([int(i) for i in eligible if int(i) not in seen], dtype=np.int64)
    if len(eligible) == 0:
        return [], []

    scored = _score_model_candidates(model, user_id, eligible)
    if np.all(np.isnan(scored)):
        allowed = set(active_list)
        n_all = _model_item_count(model)
        req_n = max(n_candidates, n_all) if n_all is not None else n_candidates
        ids, sc = model.recommend_items(user_id=user_id, n=req_n, exclude_seen=exclude_seen)
        kept_ids = [int(i) for i in ids if int(i) in allowed]
        kept_sc = [float(s) for i, s in zip(ids, sc, strict=False) if int(i) in allowed]
        top_i, top_s = _select_top_n(np.asarray(kept_ids), np.asarray(kept_sc), n_candidates)
        return top_i.tolist(), top_s.tolist()

    top_i, top_s = _select_top_n(eligible, scored, n_candidates)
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
        self.retriever_names, self.retrievers = _parse_retrievers(retrieve)
        self.reranker: Any | None = rerank
        self.rules: list[Any] = (
            list(rules) if isinstance(rules, (list, tuple)) else ([rules] if rules is not None else [])
        )
        self.filter_fn = filter
        self.merge_strategy: str = merge_strategy
        self._check_stage_alignment()

    def _check_stage_alignment(self) -> None:
        stages = list(zip(self.retriever_names, self.retrievers, strict=True))
        if self.reranker is not None:
            stages.append(("reranker", self.reranker))

        ref_n: tuple[str, int] | None = None
        ref_lbl: tuple[str, list[Any]] | None = None
        for name, model in stages:
            n_items = _model_item_count(model)
            if n_items is not None:
                if ref_n is None:
                    ref_n = (name, n_items)
                elif n_items != ref_n[1]:
                    raise ValueError(
                        f"Item ID alignment mismatch: '{name}' has n_items={n_items}, "
                        f"expected {ref_n[1]} (from '{ref_n[0]}')."
                    )
            raw_labels = _try_getattr(model, "_item_labels")
            if raw_labels is not None:
                labels = list(raw_labels)
                if ref_lbl is None:
                    ref_lbl = (name, labels)
                elif labels != ref_lbl[1]:
                    raise ValueError(
                        f"Item ID alignment mismatch: '{name}' _item_labels do not match "
                        f"'{ref_lbl[0]}' _item_labels order/contents."
                    )

    def __repr__(self) -> str:
        ret_str = [f"{name}:{type(m).__name__}" for name, m in zip(self.retriever_names, self.retrievers, strict=True)]
        rr_str = type(self.reranker).__name__ if self.reranker else "None"
        rules_str = [type(r).__name__ for r in self.rules] if self.rules else "None"
        filt_str = "custom" if self.filter_fn else "None"
        return (
            f"Pipeline(retrieve={ret_str}, rerank={rr_str}, rules={rules_str}, "
            f"filter={filt_str}, merge={self.merge_strategy})"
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

        pool = self._retrieve_user(user_id, retrieve_k or n * 10, exclude_seen)
        if not pool:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        cand_ids = np.array(list(pool.keys()), dtype=np.int64)
        cand_scores = np.array(list(pool.values()), dtype=np.float64)

        if self.reranker is not None:
            cand_scores = self._rerank_user(user_id, cand_ids, cand_scores)
        if self.rules:
            cand_ids, cand_scores = self._apply_rules(user_id, cand_ids, cand_scores, n, exclude_seen)
        if self.filter_fn is not None:
            f_ids, f_sc = self.filter_fn(cand_ids.tolist(), [float(s) for s in cand_scores])
            cand_ids = np.array(f_ids, dtype=np.int64)
            cand_scores = np.array(f_sc, dtype=np.float64)
            if len(cand_ids) == 0:
                return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        return _select_top_n(cand_ids, cand_scores, n)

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

        pd_mod = import_optional_dependency("pandas")

        if isinstance(rrf_k, bool) or not math.isfinite(float(rrf_k)) or float(rrf_k) < 0.0:
            raise ValueError(f"rrf_k must be finite and >= 0.0, got {rrf_k!r}.")
        rrf_k_val = float(rrf_k)

        n_cands = _parse_nonneg_int(n_candidates)
        if n_cands is None:
            raise ValueError(f"n_candidates must be a non-negative integer, got {n_candidates!r}.")

        for name in self.retriever_names:
            if name == "rrf" or (self.reranker is not None and name == "reranker"):
                raise ValueError(f"Retriever name {name!r} collides with a reserved candidate_features column.")

        all_stages = (*self.retrievers, *((self.reranker,) if self.reranker is not None else ()))
        n_items = next((n for m in all_stages if (n := _model_item_count(m)) is not None), None)

        active_arr = (
            None if active_items is None else np.unique(_validate_id_list(active_items, "active_items", n_items))
        )

        rank_maps: list[dict[int, int]] = []
        union_ids: set[int] = set()
        for model in self.retrievers:
            ret_ids, _ = _fetch_retriever_candidates(model, user_id, n_cands, exclude_seen, active_arr)
            rmap: dict[int, int] = {}
            for rank, item_id in enumerate(ret_ids, start=1):
                rmap.setdefault(item_id, rank)
            rank_maps.append(rmap)
            if candidate_ids is None:
                union_ids.update(rmap.keys())

        cids = (
            np.asarray(sorted(union_ids), dtype=np.int64)
            if candidate_ids is None
            else np.unique(_validate_id_list(candidate_ids, "candidate_ids", n_items))
        )

        cols = ["item_id"]
        for name in self.retriever_names:
            cols.extend((f"{name}_score", f"{name}_rank", f"{name}_rrf"))
        cols.append("rrf_score")
        if self.reranker is not None:
            cols.append("reranker_score")

        if len(cids) == 0:
            return pd_mod.DataFrame(
                {c: pd_mod.Series([], dtype="int64" if c == "item_id" else "float64") for c in cols},
                columns=cols,
            )

        table: dict[str, np.ndarray] = {"item_id": cids}
        rrf_sum = np.zeros(len(cids), dtype=np.float64)
        cid_list = cids.tolist()

        for name, model, rmap in zip(self.retriever_names, self.retrievers, rank_maps, strict=True):
            table[f"{name}_score"] = _score_model_candidates(model, user_id, cids)
            table[f"{name}_rank"] = np.asarray(
                [float(rmap[c]) if c in rmap else np.nan for c in cid_list], dtype=np.float64
            )
            rrf_col = np.asarray(
                [1.0 / (rrf_k_val + rmap[c]) if c in rmap else 0.0 for c in cid_list], dtype=np.float64
            )
            table[f"{name}_rrf"] = rrf_col
            rrf_sum = rrf_sum + rrf_col

        table["rrf_score"] = rrf_sum
        primary = "rrf_score"
        if self.reranker is not None:
            table["reranker_score"] = _score_model_candidates(self.reranker, user_id, cids)
            primary = "reranker_score"

        key_vals = table[primary]
        sort_key = np.where(np.isfinite(key_vals), -key_vals, np.inf)
        order = np.lexsort((cids, sort_key))
        return pd_mod.DataFrame({c: table[c][order] for c in cols}, columns=cols)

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
            n_users = _try_getattr(first, "_n_users")
            if n_users is None:
                uf = _try_getattr(first, "user_factors")
                if uf is not None:
                    n_users = uf.shape[0]
            if n_users is None:
                raise ValueError("Cannot infer user_ids — pass them explicitly.")
            uid_list: list[Any] = list(range(n_users))
        else:
            uid_list = list(user_ids)

        k = retrieve_k or n * 10
        fast = self._try_rust_batch(uid_list, n, k, exclude_seen)
        if fast is not None:
            return self._format_batch(fast, format)

        rows: list[dict[str, Any]] = []
        for uid in uid_list:
            ids, sc = self.recommend(uid, n=n, exclude_seen=exclude_seen, retrieve_k=retrieve_k)
            rows.append({"user_id": uid, "item_ids": ids.tolist(), "scores": sc.tolist()})
        return self._format_batch(rows, format)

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

        if self.merge_strategy not in _MERGE_CODES:
            return None
        try:
            ret_uf: list[np.ndarray] = []
            ret_if: list[np.ndarray] = []
            ret_n_items: list[int] = []
            ret_k: list[int] = []
            ret_gb: list[float] = []
            ret_ub: list[np.ndarray | None] = []
            ret_ib: list[np.ndarray | None] = []
            n_users: int | None = None

            for model in self.retrievers:
                factors = _extract_factors(model)
                if factors is None:
                    return None
                uf, itf = factors
                if n_users is None:
                    n_users = int(uf.shape[0])
                elif uf.shape[0] != n_users:
                    return None
                ni, kf = int(itf.shape[0]), int(itf.shape[1])
                gb, ub, ib = _extract_model_biases(model, n_users, ni)
                ret_uf.append(np.ascontiguousarray(uf, dtype=np.float32))
                ret_if.append(np.ascontiguousarray(itf, dtype=np.float32))
                ret_n_items.append(ni)
                ret_k.append(kf)
                ret_gb.append(gb)
                ret_ub.append(None if ub is None else np.ascontiguousarray(ub, dtype=np.float32))
                ret_ib.append(None if ib is None else np.ascontiguousarray(ib, dtype=np.float32))
            if n_users is None:
                return None

            raw_ip = _try_getattr(self.retrievers[0], "_fit_indptr")
            raw_ix = _try_getattr(self.retrievers[0], "_fit_indices")
            if exclude_seen and raw_ip is not None and raw_ix is not None:
                indptr = np.asarray(raw_ip, dtype=np.int64)
                indices = np.asarray(raw_ix, dtype=np.int32)
            else:
                indptr = np.zeros(n_users + 1, dtype=np.int64)
                indices = np.array([], dtype=np.int32)

            rr_uf = rr_if = rr_ub = rr_ib = None
            rr_ni = rr_k = 0
            rr_gb = 0.0
            if self.reranker is not None:
                rr_factors = _extract_factors(self.reranker)
                if rr_factors is None or rr_factors[0].shape[0] != n_users:
                    return None
                ruf, rif = rr_factors
                rr_uf = np.ascontiguousarray(ruf, dtype=np.float32)
                rr_if = np.ascontiguousarray(rif, dtype=np.float32)
                rr_ni, rr_k = int(rif.shape[0]), int(rif.shape[1])
                rr_gb, rub, rib = _extract_model_biases(self.reranker, n_users, rr_ni)
                rr_ub = None if rub is None else np.ascontiguousarray(rub, dtype=np.float32)
                rr_ib = None if rib is None else np.ascontiguousarray(rib, dtype=np.float32)

            if n <= 0 or retrieve_k <= 0:
                return [{"user_id": u, "item_ids": [], "scores": []} for u in user_ids]

            unique_uids: list[int] = []
            seen_uids: set[int] = set()
            for uid in user_ids:
                iv = _parse_nonneg_int(uid, n_users)
                if iv is None:
                    return None
                if iv not in seen_uids:
                    seen_uids.add(iv)
                    unique_uids.append(iv)

            from .. import _rusket as _rust

            rust_top_k = max(n, retrieve_k) if (self.filter_fn is not None or self.rules) else n
            out_u, out_i, out_s = _rust.pipeline_batch_recommend(
                ret_uf,
                ret_if,
                n_users,
                ret_n_items,
                ret_k,
                rust_top_k,
                retrieve_k,
                _MERGE_CODES[self.merge_strategy],
                indptr,
                indices,
                rr_uf,
                rr_if,
                rr_ni,
                rr_k,
                np.asarray(unique_uids, dtype=np.uintp),
                budget_bytes=67_108_864,
                retriever_global_biases=ret_gb,
                retriever_user_biases_list=ret_ub,
                retriever_item_biases_list=ret_ib,
                reranker_global_bias=rr_gb,
                reranker_user_biases=rr_ub,
                reranker_item_biases=rr_ib,
            )
            arr_u, arr_i, arr_s = np.asarray(out_u), np.asarray(out_i), np.asarray(out_s)
            if len(arr_u) == 0:
                return [{"user_id": u, "item_ids": [], "scores": []} for u in user_ids]

            by_user: dict[int, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
            for u_val, i_val, s_val in zip(arr_u.tolist(), arr_i.tolist(), arr_s.tolist(), strict=True):
                if u_val in seen_uids:
                    by_user[u_val][0].append(int(i_val))
                    by_user[u_val][1].append(float(s_val))

            records: list[dict[str, Any]] = []
            for uid in user_ids:
                raw_i, raw_s = by_user.get(int(uid), ([], []))
                item_ids, scores = list(raw_i), list(raw_s)
                if self.rules and item_ids:
                    ni_arr, ns_arr = self._apply_rules(
                        uid, np.array(item_ids, dtype=np.int64), np.array(scores, dtype=np.float64), n, exclude_seen
                    )
                    item_ids, scores = ni_arr.tolist(), ns_arr.tolist()
                if self.filter_fn is not None and item_ids:
                    item_ids, scores = self.filter_fn(item_ids, scores)
                if n <= 0:
                    item_ids, scores = [], []
                elif self.rules or self.filter_fn is not None or len(item_ids) > n:
                    ti, ts = _select_top_n(
                        np.asarray(item_ids, dtype=np.int64), np.asarray(scores, dtype=np.float64), n
                    )
                    item_ids, scores = ti.tolist(), ts.tolist()
                records.append({"user_id": uid, "item_ids": list(item_ids), "scores": list(scores)})
            return records
        except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
            return None

    @staticmethod
    def _format_batch(records: list[dict[str, Any]], fmt: str) -> Any:
        if fmt == "records":
            return records
        from .._internal._dependencies import import_optional_dependency

        return import_optional_dependency("polars" if fmt == "polars" else "pandas").DataFrame(records)

    def _retrieve_user(self, user_id: Any, k: int, exclude_seen: bool) -> dict[int, float]:
        rrf_mode = self.merge_strategy == "rrf"
        rrf_acc: dict[int, float] = {}
        score_lists: dict[int, list[float]] = {}

        for model in self.retrievers:
            try:
                ids, scores = model.recommend_items(user_id=user_id, n=k, exclude_seen=exclude_seen)
            except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
                continue
            for rank, (item_id, score) in enumerate(zip(ids, scores, strict=False), start=1):
                key = int(item_id)
                if rrf_mode:
                    rrf_acc[key] = rrf_acc.get(key, 0.0) + 1.0 / (60.0 + rank)
                else:
                    val = float(score)
                    if math.isfinite(val):
                        score_lists.setdefault(key, []).append(val)

        if rrf_mode:
            return rrf_acc
        if self.merge_strategy == "sum":
            return {i: sum(vals) for i, vals in score_lists.items()}
        if self.merge_strategy == "mean":
            return {i: sum(vals) / len(vals) for i, vals in score_lists.items()}
        return {i: max(vals) for i, vals in score_lists.items()}

    def _rerank_user(self, user_id: Any, candidate_ids: np.ndarray, candidate_scores: np.ndarray) -> np.ndarray:
        import numpy as np

        if self.reranker is None or len(candidate_ids) == 0:
            return candidate_scores
        ids = np.asarray(candidate_ids, dtype=np.int64)
        base = np.asarray(candidate_scores, dtype=np.float64)

        n_items = _model_item_count(self.reranker)
        valid_mask = ids >= 0 if n_items is None else (ids >= 0) & (ids < n_items)
        out = np.full(len(ids), -np.inf, dtype=np.float64)
        valid_ids = ids[valid_mask]
        if len(valid_ids) == 0:
            return out

        scorer = _try_getattr(self.reranker, "score_candidates")
        if callable(scorer):
            try:
                sc = np.asarray(scorer(user_id, valid_ids), dtype=np.float64)
                if sc.shape == (len(valid_ids),):
                    out[valid_mask] = sc
                    return out
            except (AttributeError, NotImplementedError, TypeError, ValueError, IndexError, RuntimeError):
                pass

        dot_sc = _dot_score_candidates(self.reranker, user_id, ids, fill_value=-np.inf)
        return base if dot_sc is None else dot_sc

    def _apply_rules(
        self,
        user_id: Any,
        candidate_ids: np.ndarray,
        candidate_scores: np.ndarray,
        n: int,
        exclude_seen: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        import numpy as np

        boosted: dict[int, float] = {}
        for rule_model in self.rules:
            try:
                r_ids, r_scores = rule_model.recommend_items(user_id=user_id, n=n, exclude_seen=exclude_seen)
            except Exception:
                continue
            for item_id, score in zip(r_ids, r_scores, strict=False):
                key = int(item_id)
                val = float(score) + _RULE_BOOST
                if key not in boosted or val > boosted[key]:
                    boosted[key] = val

        if not boosted:
            return candidate_ids, candidate_scores

        out_ids = candidate_ids.tolist()
        out_scores = candidate_scores.tolist()
        pos_map = {int(i): idx for idx, i in enumerate(out_ids)}
        for rule_id, rule_score in boosted.items():
            if rule_id in pos_map:
                out_scores[pos_map[rule_id]] = rule_score
            else:
                out_ids.append(rule_id)
                out_scores.append(rule_score)
        return np.array(out_ids, dtype=np.int64), np.array(out_scores, dtype=np.float64)
