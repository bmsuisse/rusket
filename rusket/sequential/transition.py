"""NextItemTransition — Pure-Rust multi-order transition next-item recommender."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..model import SequentialRecommender


def _join_key(values: Sequence[Any]) -> str | None:
    """Format a composite profile key string; returns ``None`` if any component is missing."""
    parts: list[str] = []
    for v in values:
        if v is None:
            return None
        s = str(v)
        if not s or s == "nan" or s == "None":
            return None
        parts.append(s)
    return "\x1f".join(parts)


class NextItemTransition(SequentialRecommender):
    """Multi-order distance-decayed transition recommender with cold-start profiles.

    Combines:
    - Distance-decayed Markov transitions over the latest ``window`` items (``1 / distance^decay``).
    - Optional position-specific first-item anchor transitions.
    - Recurring item & user group eligibility filtering (``min_item_groups``, ``min_user_groups``).
    - Hierarchical recency-decayed cold-start backoff profiles and Reciprocal-Rank Fusion
      (RRF) secondary context boosts for empty prefixes (``[]``).
    - Active-catalog filtering at inference time.
    - Empirical sequence termination estimator (:meth:`predict_end_probability`).

    Parameters
    ----------
    window : int, default=4
        Look-back window length for Markov transitions.
    distance_decay : float, default=1.0
        Decay exponent ``p`` in ``1 / distance^p``.
    first_item_weight : float, default=0.0
        Weight for ``(position, first_item) -> next`` anchor transitions.
    anchor_positions : int, default=3
        Number of follow-up positions covered by first-item anchors.
    user_weight : float, default=0.50
        Weight on user start-item distribution prior.
    context_weight : float, default=0.20
        Weight on context start-item distribution prior.
    start_weight : float, default=0.05
        Weight on global start-item distribution prior.
    popularity_weight : float, default=0.01
        Weight on global item popularity prior.
    min_item_groups : int, default=1
        Minimum distinct groups an item must appear in to be eligible.
    min_user_groups : int, default=1
        Minimum distinct groups a user must appear in to be eligible.
    recency_half_life : float, default=90.0
        Half-life for exponential recency decay in days (when timestamps are datetimes)
        or native numeric units.
    profile_top_k : int, default=20
        Maximum items stored per cold-start profile key.
    user_purchase_weight : float, default=0.0
        Weight on user full-history purchase-share lift over transition candidates
        for non-empty prefixes. Must be finite and ``>= 0.0``.
    """

    def __init__(
        self,
        window: int = 4,
        distance_decay: float = 1.0,
        first_item_weight: float = 0.0,
        anchor_positions: int = 3,
        user_weight: float = 0.50,
        context_weight: float = 0.20,
        start_weight: float = 0.05,
        popularity_weight: float = 0.01,
        min_item_groups: int = 1,
        min_user_groups: int = 1,
        recency_half_life: float = 90.0,
        profile_top_k: int = 20,
        verbose: int = 0,
        user_purchase_weight: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not math.isfinite(user_purchase_weight) or user_purchase_weight < 0.0:
            raise ValueError("user_purchase_weight must be finite and >= 0")
        self.verbose = verbose
        self.window = window
        self.distance_decay = distance_decay
        self.first_item_weight = first_item_weight
        self.anchor_positions = anchor_positions
        self.user_weight = user_weight
        self.user_purchase_weight = float(user_purchase_weight)
        self.context_weight = context_weight
        self.start_weight = start_weight
        self.popularity_weight = popularity_weight
        self.min_item_groups = min_item_groups
        self.min_user_groups = min_user_groups
        self.recency_half_life = recency_half_life
        self.profile_top_k = profile_top_k

        self._rust_model: Any = None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: list[Any] = []
        self._user_map: dict[Any, int] = {}
        self._user_labels: list[Any] | None = []
        self._context_map: dict[Any, int] = {}
        self._context_labels: list[Any] = []
        self._profile_cols: list[tuple[str, ...]] = []
        self._profile_min_counts: list[int] = []
        self._boost_cols: list[tuple[tuple[str, ...], float, int]] = []

        self._pending_sequences: list[list[Any]] | None = None
        self._pending_users: list[Any] | None = None
        self._pending_contexts: list[Any] | None = None
        self._pending_groups: list[Any] | None = None
        self._pending_timestamps: list[float] | None = None
        self._pending_profile_tiers: list[tuple[int, list[str | None]]] | None = None
        self._pending_boost_profiles: list[tuple[float, int, list[str | None]]] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"NextItemTransition(window={self.window}, distance_decay={self.distance_decay}, "
            f"first_item_weight={self.first_item_weight}, min_item_groups={self.min_item_groups}, "
            f"user_purchase_weight={self.user_purchase_weight})"
        )

    @classmethod
    def from_transactions(  # ty: ignore[incompatible-method-override]
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        timestamp_col: str | None = None,
        user_col: str | None = None,
        context_col: str | None = None,
        group_col: str | None = None,
        profile_cols: Sequence[tuple[str, ...] | str] | None = None,
        profile_min_counts: Sequence[int] | None = None,
        boost_cols: Mapping[str | tuple[str, ...], tuple[float, int]] | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> NextItemTransition:
        """Prepare :class:`NextItemTransition` from a DataFrame or DuckDB relation.

        Does **not** auto-fit — chain ``.fit()`` explicitly.
        """
        from .._internal._compat import to_dataframe
        from .._internal._type_utils import to_python_scalar

        df = to_dataframe(data)
        if hasattr(df, "to_pandas") and not hasattr(df, "iloc"):
            df = df.to_pandas()

        txn_col = transaction_col or str(df.columns[0])
        it_col = item_col or str(df.columns[1])

        sort_cols = [txn_col]
        if timestamp_col is not None:
            sort_cols.append(timestamp_col)
        df = df.sort_values(sort_cols, kind="stable")

        model = cls(verbose=verbose, **kwargs)

        # Normalize profile tier specs.
        norm_tiers: list[tuple[str, ...]] = []
        if profile_cols is not None:
            for spec in profile_cols:
                norm_tiers.append((spec,) if isinstance(spec, str) else tuple(spec))
        model._profile_cols = norm_tiers
        if profile_min_counts is not None:
            model._profile_min_counts = list(profile_min_counts)
        else:
            model._profile_min_counts = [1] * len(norm_tiers)

        # Normalize boost specs.
        norm_boosts: list[tuple[tuple[str, ...], float, int]] = []
        if boost_cols is not None:
            for key_spec, (weight, min_count) in boost_cols.items():
                cols_tuple = (key_spec,) if isinstance(key_spec, str) else tuple(key_spec)
                norm_boosts.append((cols_tuple, float(weight), int(min_count)))
        model._boost_cols = norm_boosts

        # Convert timestamps to days if datetime-like (handles timezone-aware dtypes too).
        ts_is_datetime = False
        if timestamp_col is not None:
            import pandas as pd

            ts_is_datetime = bool(pd.api.types.is_datetime64_any_dtype(df[timestamp_col].dtype))

        seqs: list[list[Any]] = []
        users: list[Any] | None = [] if user_col is not None else None
        contexts: list[Any] | None = [] if context_col is not None else None
        groups: list[Any] | None = [] if group_col is not None else None
        timestamps: list[float] | None = [] if timestamp_col is not None else None
        tier_rows: list[list[str | None]] = [[] for _ in norm_tiers]
        boost_rows: list[list[str | None]] = [[] for _ in norm_boosts]

        for _, g in df.groupby(txn_col, sort=False):
            seqs.append([to_python_scalar(v) for v in g[it_col].tolist()])
            first_row = g.iloc[0]
            if users is not None and user_col is not None:
                users.append(to_python_scalar(first_row[user_col]))
            if contexts is not None and context_col is not None:
                contexts.append(to_python_scalar(first_row[context_col]))
            if groups is not None and group_col is not None:
                groups.append(to_python_scalar(first_row[group_col]))
            if timestamps is not None and timestamp_col is not None:
                val = first_row[timestamp_col]
                if ts_is_datetime:
                    import pandas as pd

                    timestamps.append(0.0 if pd.isna(val) else float(val.timestamp()) / 86_400.0)
                else:
                    timestamps.append(float(val))
            for t_idx, cols_t in enumerate(norm_tiers):
                tier_rows[t_idx].append(_join_key([first_row[c] for c in cols_t]))
            for b_idx, (cols_b, _, _) in enumerate(norm_boosts):
                boost_rows[b_idx].append(_join_key([first_row[c] for c in cols_b]))

        model._pending_sequences = seqs
        model._pending_users = users
        model._pending_contexts = contexts
        model._pending_groups = groups
        model._pending_timestamps = timestamps
        model._pending_profile_tiers = (
            [(model._profile_min_counts[i], tier_rows[i]) for i in range(len(norm_tiers))] if norm_tiers else None
        )
        model._pending_boost_profiles = (
            [(norm_boosts[i][1], norm_boosts[i][2], boost_rows[i]) for i in range(len(norm_boosts))]
            if norm_boosts
            else None
        )
        return model

    def fit(
        self,
        sequences: Sequence[Sequence[Any]] | None = None,
        *,
        users: Sequence[Any] | None = None,
        contexts: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
        timestamps: Sequence[float] | None = None,
        profile_tiers: Sequence[tuple[int, Sequence[str | None]]] | None = None,
        boost_profiles: Sequence[tuple[float, int, Sequence[str | None]]] | None = None,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> NextItemTransition:
        """Fit the pure-Rust multi-order transition model."""
        from .._rusket import transition_fit_model  # type: ignore[attr-defined]

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if sequences is None:
            if self._pending_sequences is None:
                raise ValueError("No sequences provided. Pass sequences or call from_transactions() first.")
            raw_seqs = self._pending_sequences
            raw_users = users if users is not None else self._pending_users
            raw_contexts = contexts if contexts is not None else self._pending_contexts
            raw_groups = groups if groups is not None else self._pending_groups
            raw_ts = timestamps if timestamps is not None else self._pending_timestamps
            raw_tiers = profile_tiers if profile_tiers is not None else self._pending_profile_tiers
            raw_boosts = boost_profiles if boost_profiles is not None else self._pending_boost_profiles
        else:
            raw_seqs = [list(s) for s in sequences]
            raw_users = list(users) if users is not None else None
            raw_contexts = list(contexts) if contexts is not None else None
            raw_groups = list(groups) if groups is not None else None
            raw_ts = [float(t) for t in timestamps] if timestamps is not None else None
            raw_tiers = profile_tiers
            raw_boosts = boost_profiles

        all_items = sorted({it for seq in raw_seqs for it in seq}, key=lambda x: str(x))
        if not all_items:
            raise ValueError("Cannot fit NextItemTransition on empty sequences.")
        self._rev_item_map = all_items
        self._item_map = {it: idx for idx, it in enumerate(all_items)}
        self._item_labels = list(all_items)
        self.item_names = list(all_items)
        n_items = len(all_items)

        enc_seqs = [[self._item_map[it] for it in seq] for seq in raw_seqs]

        enc_users: list[int] | None = None
        if raw_users is not None:
            uniq_users = sorted({u for u in raw_users if u is not None}, key=lambda x: str(x))
            self._user_labels = list(uniq_users)
            self._user_map = {u: idx + 1 for idx, u in enumerate(uniq_users)}
            enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in raw_users]

        enc_contexts: list[int] | None = None
        if raw_contexts is not None:
            uniq_ctx = sorted({c for c in raw_contexts if c is not None}, key=lambda x: str(x))
            self._context_labels = list(uniq_ctx)
            # 1-based; 0 reserved strictly for unknown/missing contexts.
            self._context_map = {c: idx + 1 for idx, c in enumerate(uniq_ctx)}
            enc_contexts = [self._context_map.get(c, 0) if c is not None else 0 for c in raw_contexts]

        enc_groups: list[int] | None = None
        if raw_groups is not None:
            gmap: dict[Any, int] = {}
            enc_groups = []
            for g in raw_groups:
                if g not in gmap:
                    gmap[g] = len(gmap)
                enc_groups.append(gmap[g])

        enc_tiers: list[tuple[int, list[str | None]]] | None = None
        if raw_tiers is not None:
            enc_tiers = [(int(mc), list(keys)) for mc, keys in raw_tiers]

        enc_boosts: list[tuple[float, int, list[str | None]]] | None = None
        if raw_boosts is not None:
            enc_boosts = [(float(w), int(mc), list(keys)) for w, mc, keys in raw_boosts]

        enc_active = (
            [self._item_map[it] for it in active_items if it in self._item_map] if active_items is not None else None
        )

        self._rust_model = transition_fit_model(
            enc_seqs,
            n_items,
            window=self.window,
            distance_decay=float(self.distance_decay),
            first_item_weight=float(self.first_item_weight),
            anchor_positions=self.anchor_positions,
            user_weight=float(self.user_weight),
            context_weight=float(self.context_weight),
            start_weight=float(self.start_weight),
            popularity_weight=float(self.popularity_weight),
            min_item_groups=self.min_item_groups,
            min_user_groups=self.min_user_groups,
            recency_half_life=float(self.recency_half_life),
            profile_top_k=self.profile_top_k,
            users=enc_users,
            contexts=enc_contexts,
            groups=enc_groups,
            timestamps=[float(t) for t in raw_ts] if raw_ts is not None else None,
            profile_tiers=enc_tiers,
            boost_profiles=enc_boosts,
            active_items=enc_active,
            user_purchase_weight=float(self.user_purchase_weight),
        )
        self._pending_sequences = None
        self._pending_users = None
        self._pending_contexts = None
        self._pending_groups = None
        self._pending_timestamps = None
        self._pending_profile_tiers = None
        self._pending_boost_profiles = None
        self.fitted = True
        return self

    def set_active_items(self, active_items: Sequence[Any] | set[Any] | None) -> None:
        """Update or clear the default active-catalog filter."""
        self._check_fitted()
        enc_active = (
            [self._item_map[it] for it in active_items if it in self._item_map] if active_items is not None else None
        )
        self._rust_model.set_active_items(enc_active)

    @property
    def eligible_items(self) -> list[Any]:
        """Item labels retained after ``min_item_groups`` filtering."""
        self._check_fitted()
        return [self._rev_item_map[i] for i in self._rust_model.eligible_items()]

    def _encode_profile_row(self, values: Mapping[str, Any] | Sequence[str | None] | None) -> list[str | None]:
        if values is None:
            return []
        if isinstance(values, Mapping):
            return [_join_key([values.get(c) for c in cols_t]) for cols_t in self._profile_cols]
        return list(values)

    def _encode_boost_row(self, values: Mapping[str, Any] | Sequence[str | None] | None) -> list[str | None]:
        if values is None:
            return []
        if isinstance(values, Mapping):
            return [_join_key([values.get(c) for c in cols_b]) for cols_b, _, _ in self._boost_cols]
        return list(values)

    def recommend_items(
        self,
        sequence: Sequence[Any],
        n: int = 10,
        *,
        user: Any = None,
        context: Any = None,
        profile: Mapping[str, Any] | Sequence[str | None] | None = None,
        boost: Mapping[str, Any] | Sequence[str | None] | None = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recommend top-N next items for a single prefix sequence (may be empty ``[]``)."""
        self._check_fitted()
        items_list, scores_arr = self.recommend_batch(
            [sequence],
            n=n,
            users=[user] if user is not None else None,
            contexts=[context] if context is not None else None,
            profiles=[profile] if profile is not None else None,
            boosts=[boost] if boost is not None else None,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
        return np.array(items_list[0]), scores_arr[0]

    def recommend_batch(
        self,
        sequences: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        contexts: Sequence[Any] | None = None,
        profiles: Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None = None,
        boosts: Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N next items for a batch of prefix sequences in parallel Rust."""
        self._check_fitted()
        n_items = len(self._rev_item_map)
        enc_seqs = [[self._item_map.get(it, n_items) for it in seq] for seq in sequences]
        enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in users] if users is not None else None
        enc_contexts = (
            [self._context_map.get(c, 0) if c is not None else 0 for c in contexts] if contexts is not None else None
        )
        enc_profiles = [self._encode_profile_row(p) for p in profiles] if profiles is not None else None
        enc_boosts = [self._encode_boost_row(b) for b in boosts] if boosts is not None else None
        enc_active = (
            [self._item_map[it] for it in active_items if it in self._item_map] if active_items is not None else None
        )

        ids, scores = self._rust_model.recommend_batch(
            enc_seqs,
            n,
            users=enc_users,
            contexts=enc_contexts,
            profile_keys=enc_profiles,
            boost_keys=enc_boosts,
            exclude_seen=exclude_seen,
            active_items=enc_active,
        )
        out_items: list[list[Any]] = []
        out_scores: list[np.ndarray] = []
        for row_ids, row_scores in zip(ids, scores, strict=False):
            valid = row_ids >= 0
            out_items.append([self._rev_item_map[int(i)] for i in row_ids[valid]])
            out_scores.append(row_scores[valid])
        return out_items, np.array(out_scores, dtype=object) if len({len(s) for s in out_scores}) > 1 else np.asarray(
            out_scores, dtype=np.float32
        )

    def recommend_table(
        self,
        sequences: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        contexts: Sequence[Any] | None = None,
        profiles: Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None = None,
        boosts: Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`."""
        from .. import _rusket as _rust  # type: ignore[attr-defined]

        items_batch, scores_batch = self.recommend_batch(
            sequences,
            n=n,
            users=users,
            contexts=contexts,
            profiles=profiles,
            boosts=boosts,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
        out_users: list[str] = []
        out_items: list[str] = []
        out_scores: list[float] = []
        for idx, (row_items, row_scores) in enumerate(zip(items_batch, scores_batch, strict=False)):
            u_str = str(users[idx]) if users is not None and users[idx] is not None else str(idx)
            for it, sc in zip(row_items, row_scores, strict=False):
                out_users.append(u_str)
                out_items.append(str(it))
                out_scores.append(float(sc))
        return _rust.make_recommendations_table(out_users, out_items, out_scores)

    def predict_end_probability(self, sequence: Sequence[Any], *, context: Any = None) -> float:
        """Estimate the probability in ``[0, 1]`` that the sequence ends after ``sequence``."""
        self._check_fitted()
        probs = self.predict_end_probabilities([sequence], contexts=[context] if context is not None else None)
        return float(probs[0])

    def predict_end_probabilities(
        self, sequences: Sequence[Sequence[Any]], *, contexts: Sequence[Any] | None = None
    ) -> np.ndarray:
        """Estimate termination probabilities in ``[0, 1]`` for a batch of prefixes."""
        self._check_fitted()
        n_items = len(self._rev_item_map)
        enc_seqs = [[self._item_map.get(it, n_items) for it in seq] for seq in sequences]
        enc_contexts = (
            [self._context_map.get(c, 0) if c is not None else 0 for c in contexts] if contexts is not None else None
        )
        return np.asarray(self._rust_model.predict_end_probabilities(enc_seqs, contexts=enc_contexts), dtype=np.float32)

    @property
    def item_factors(self) -> Any:
        raise NotImplementedError("NextItemTransition is a count-based model and has no dense item_factors.")

    def _restore_lookup_maps(self) -> None:
        """Rebuild typed lookup dicts from ordered label lists after portable ``.rusket`` load."""
        rev_item_map = getattr(self, "_rev_item_map", None)
        if rev_item_map:
            self._item_map = {it: idx for idx, it in enumerate(rev_item_map)}
            self._item_labels = list(rev_item_map)
            self.item_names = list(rev_item_map)
        elif not hasattr(self, "_item_map"):
            self._item_map = {}
        user_labels = getattr(self, "_user_labels", None)
        if user_labels:
            self._user_map = {u: idx + 1 for idx, u in enumerate(user_labels)}
        elif not hasattr(self, "_user_map"):
            self._user_map = {}
        context_labels = getattr(self, "_context_labels", None)
        if context_labels:
            self._context_map = {c: idx + 1 for idx, c in enumerate(context_labels)}
        elif not hasattr(self, "_context_map"):
            self._context_map = {}
        self._profile_cols = [tuple(cols) for cols in getattr(self, "_profile_cols", [])]
        self._boost_cols = [(tuple(cols), float(w), int(mc)) for cols, w, mc in getattr(self, "_boost_cols", [])]
        if not hasattr(self, "user_purchase_weight"):
            self.user_purchase_weight = 0.0

    def _check_fitted(self) -> None:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
