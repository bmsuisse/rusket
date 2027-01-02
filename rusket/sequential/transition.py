"""NextItemTransition — Pure-Rust multi-order transition next-item recommender."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..model import SequentialRecommender
from ._common import (
    encode_active_items,
    ensure_fitted,
    is_missing,
    make_recs_table,
    to_pandas_frame,
    unpack_batch_results,
)


def _format_composite_key(values: Sequence[Any]) -> str | None:
    parts: list[str] = []
    for val in values:
        if is_missing(val):
            return None
        text = str(val)
        if not text or text in ("nan", "None"):
            return None
        parts.append(text)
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
        user_weight: float = 0.5,
        context_weight: float = 0.2,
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
        from .._internal._type_utils import to_python_scalar

        frame = to_pandas_frame(data)
        txn_col = transaction_col or str(frame.columns[0])
        it_col = item_col or str(frame.columns[1])
        order_cols = [txn_col, timestamp_col] if timestamp_col is not None else [txn_col]
        frame = frame.sort_values(order_cols, kind="stable")

        model = cls(verbose=verbose, **kwargs)

        tier_specs = [(spec,) if isinstance(spec, str) else tuple(spec) for spec in (profile_cols or ())]
        model._profile_cols = tier_specs
        model._profile_min_counts = (
            list(profile_min_counts) if profile_min_counts is not None else [1] * len(tier_specs)
        )

        boost_specs = [
            ((key,) if isinstance(key, str) else tuple(key), float(w), int(mc))
            for key, (w, mc) in (boost_cols or {}).items()
        ]
        model._boost_cols = boost_specs

        pd_mod = None
        is_dt = False
        if timestamp_col is not None:
            import pandas as pd

            pd_mod = pd
            is_dt = bool(pd.api.types.is_datetime64_any_dtype(frame[timestamp_col].dtype))

        seqs: list[list[Any]] = []
        users: list[Any] | None = [] if user_col is not None else None
        contexts: list[Any] | None = [] if context_col is not None else None
        groups: list[Any] | None = [] if group_col is not None else None
        timestamps: list[float] | None = [] if timestamp_col is not None else None
        tier_rows: list[list[str | None]] = [[] for _ in tier_specs]
        boost_rows: list[list[str | None]] = [[] for _ in boost_specs]

        for _, grp in frame.groupby(txn_col, sort=False):
            seqs.append([to_python_scalar(v) for v in grp[it_col].tolist()])
            first = grp.iloc[0]
            if users is not None and user_col is not None:
                users.append(to_python_scalar(first[user_col]))
            if contexts is not None and context_col is not None:
                contexts.append(to_python_scalar(first[context_col]))
            if groups is not None and group_col is not None:
                groups.append(to_python_scalar(first[group_col]))
            if timestamps is not None and timestamp_col is not None:
                val = first[timestamp_col]
                if is_dt and pd_mod is not None:
                    timestamps.append(0.0 if pd_mod.isna(val) else float(val.timestamp()) / 86_400.0)
                else:
                    timestamps.append(float(val))
            for idx, cols_t in enumerate(tier_specs):
                tier_rows[idx].append(_format_composite_key([first[c] for c in cols_t]))
            for idx, (cols_b, _, _) in enumerate(boost_specs):
                boost_rows[idx].append(_format_composite_key([first[c] for c in cols_b]))

        model._pending_sequences = seqs
        model._pending_users = users
        model._pending_contexts = contexts
        model._pending_groups = groups
        model._pending_timestamps = timestamps
        model._pending_profile_tiers = (
            [(model._profile_min_counts[i], tier_rows[i]) for i in range(len(tier_specs))] if tier_specs else None
        )
        model._pending_boost_profiles = (
            [(boost_specs[i][1], boost_specs[i][2], boost_rows[i]) for i in range(len(boost_specs))]
            if boost_specs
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
        from .._rusket import transition_fit_model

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
            raw_seqs = [list(row) for row in sequences]
            raw_users = list(users) if users is not None else None
            raw_contexts = list(contexts) if contexts is not None else None
            raw_groups = list(groups) if groups is not None else None
            raw_ts = [float(t) for t in timestamps] if timestamps is not None else None
            raw_tiers = profile_tiers
            raw_boosts = boost_profiles

        vocab = sorted({item for row in raw_seqs for item in row}, key=str)
        if not vocab:
            raise ValueError("Cannot fit NextItemTransition on empty sequences.")

        self._rev_item_map = vocab
        self._item_map = {item: idx for idx, item in enumerate(vocab)}
        self._item_labels = list(vocab)
        self.item_names = list(vocab)
        n_items = len(vocab)
        self._n_items = n_items

        enc_seqs = [[self._item_map[item] for item in row] for row in raw_seqs]

        enc_users: list[int] | None = None
        if raw_users is not None:
            uniq_u = sorted({u for u in raw_users if u is not None}, key=str)
            self._user_labels = list(uniq_u)
            self._user_map = {u: idx + 1 for idx, u in enumerate(uniq_u)}
            enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in raw_users]

        enc_contexts: list[int] | None = None
        if raw_contexts is not None:
            uniq_c = sorted({c for c in raw_contexts if c is not None}, key=str)
            self._context_labels = list(uniq_c)
            # 1-based; 0 reserved for unknown/missing contexts.
            self._context_map = {c: idx + 1 for idx, c in enumerate(uniq_c)}
            enc_contexts = [self._context_map.get(c, 0) if c is not None else 0 for c in raw_contexts]

        enc_groups: list[int] | None = None
        if raw_groups is not None:
            group_map: dict[Any, int] = {}
            enc_groups = [group_map.setdefault(g, len(group_map)) for g in raw_groups]

        enc_tiers = [(int(mc), list(keys)) for mc, keys in raw_tiers] if raw_tiers is not None else None
        enc_boosts = [(float(w), int(mc), list(keys)) for w, mc, keys in raw_boosts] if raw_boosts is not None else None
        enc_active = encode_active_items(active_items, self._item_map)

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
        ensure_fitted(self.fitted, self._rust_model)
        self._rust_model.set_active_items(encode_active_items(active_items, self._item_map))

    @property
    def eligible_items(self) -> list[Any]:
        """Item labels retained after ``min_item_groups`` filtering."""
        ensure_fitted(self.fitted, self._rust_model)
        return [self._rev_item_map[idx] for idx in self._rust_model.eligible_items()]

    def _encode_key_row(
        self,
        values: Mapping[str, Any] | Sequence[str | None] | None,
        specs: Sequence[tuple[str, ...]],
    ) -> list[str | None]:
        if values is None:
            return []
        if isinstance(values, Mapping):
            return [_format_composite_key([values.get(col) for col in cols]) for cols in specs]
        return list(values)

    def _encode_sequences_and_contexts(
        self,
        sequences: Sequence[Sequence[Any]],
        contexts: Sequence[Any] | None,
    ) -> tuple[list[list[int]], list[int] | None]:
        oov = len(self._rev_item_map)
        enc_seqs = [[self._item_map.get(item, oov) for item in row] for row in sequences]
        enc_ctx = (
            [self._context_map.get(c, 0) if c is not None else 0 for c in contexts] if contexts is not None else None
        )
        return enc_seqs, enc_ctx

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
        ensure_fitted(self.fitted, self._rust_model)
        items_batch, scores_batch = self.recommend_batch(
            [sequence],
            n=n,
            users=[user] if user is not None else None,
            contexts=[context] if context is not None else None,
            profiles=[profile] if profile is not None else None,
            boosts=[boost] if boost is not None else None,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
        return np.array(items_batch[0]), scores_batch[0]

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
        ensure_fitted(self.fitted, self._rust_model)
        enc_seqs, enc_ctx = self._encode_sequences_and_contexts(sequences, contexts)
        enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in users] if users is not None else None
        enc_profiles = [self._encode_key_row(p, self._profile_cols) for p in profiles] if profiles is not None else None
        boost_specs = [cols for cols, _, _ in self._boost_cols]
        enc_boosts = [self._encode_key_row(b, boost_specs) for b in boosts] if boosts is not None else None
        enc_active = encode_active_items(active_items, self._item_map)

        ids, scores = self._rust_model.recommend_batch(
            enc_seqs,
            n,
            users=enc_users,
            contexts=enc_ctx,
            profile_keys=enc_profiles,
            boost_keys=enc_boosts,
            exclude_seen=exclude_seen,
            active_items=enc_active,
        )
        return unpack_batch_results(ids, scores, self._rev_item_map)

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
        return make_recs_table(items_batch, scores_batch, users)

    def predict_end_probability(self, sequence: Sequence[Any], *, context: Any = None) -> float:
        """Estimate the probability in ``[0, 1]`` that the sequence ends after ``sequence``."""
        ensure_fitted(self.fitted, self._rust_model)
        probs = self.predict_end_probabilities([sequence], contexts=[context] if context is not None else None)
        return float(probs[0])

    def predict_end_probabilities(
        self,
        sequences: Sequence[Sequence[Any]],
        *,
        contexts: Sequence[Any] | None = None,
    ) -> np.ndarray:
        """Estimate termination probabilities in ``[0, 1]`` for a batch of prefixes."""
        ensure_fitted(self.fitted, self._rust_model)
        enc_seqs, enc_ctx = self._encode_sequences_and_contexts(sequences, contexts)
        return np.asarray(
            self._rust_model.predict_end_probabilities(enc_seqs, contexts=enc_ctx),
            dtype=np.float32,
        )

    @property
    def item_factors(self) -> Any:
        raise NotImplementedError("NextItemTransition is a count-based model and has no dense item_factors.")

    def _restore_lookup_maps(self) -> None:
        """Rebuild typed lookup dicts from ordered label lists after portable ``.rusket`` load."""
        rev_items = getattr(self, "_rev_item_map", None)
        if rev_items:
            self._item_map = {item: idx for idx, item in enumerate(rev_items)}
            self._item_labels = list(rev_items)
            self.item_names = list(rev_items)
            self._n_items = len(rev_items)
        elif not hasattr(self, "_item_map"):
            self._item_map = {}

        user_labels = getattr(self, "_user_labels", None)
        if user_labels:
            self._user_map = {u: idx + 1 for idx, u in enumerate(user_labels)}
        elif not hasattr(self, "_user_map"):
            self._user_map = {}

        ctx_labels = getattr(self, "_context_labels", None)
        if ctx_labels:
            self._context_map = {c: idx + 1 for idx, c in enumerate(ctx_labels)}
        elif not hasattr(self, "_context_map"):
            self._context_map = {}

        self._profile_cols = [tuple(cols) for cols in getattr(self, "_profile_cols", [])]
        self._boost_cols = [(tuple(cols), float(w), int(mc)) for cols, w, mc in getattr(self, "_boost_cols", [])]
        if not hasattr(self, "user_purchase_weight"):
            self.user_purchase_weight = 0.0
