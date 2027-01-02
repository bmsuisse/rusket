"""GRU4Rec — Pure-Rust weight-tied GRU next-item predictor with typed events, EOS head, and multi-context."""

from __future__ import annotations

import copy
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..model import SequentialRecommender
from ._common import (
    encode_active_items,
    ensure_fitted,
    is_missing,
    is_typed_event,
    make_recs_table,
    to_pandas_frame,
    unpack_batch_results,
)


def _select_prefix(
    primary: Sequence[Any] | None,
    alias: Sequence[Any] | None,
    primary_name: str,
    alias_name: str,
) -> Sequence[Any]:
    if primary is not None and alias is not None:
        raise TypeError(f"Pass either '{primary_name}' or '{alias_name}', not both.")
    chosen = alias if primary is None else primary
    if chosen is None:
        raise TypeError(f"Missing required argument: pass '{primary_name}' or '{alias_name}'.")
    return chosen


def _match_lookup(new_map: dict[Any, int], old_map: dict[Any, int]) -> list[tuple[int, int]]:
    return [(new_id, old_map[lbl]) for lbl, new_id in new_map.items() if lbl in old_map]


class GRU4Rec(SequentialRecommender):
    """Weight-tied 1-layer GRU sequential next-item predictor written in pure Rust.

    Supports:
    - Position-0 cold-start prediction from an empty prefix ``[]`` via a learned ``BOS`` token.
    - Typed / heterogeneous sequence events (non-target auxiliary tokens condition ``h_t`` and
      receive BPTT gradients without entering the target softmax or top-K output).
    - Native binary ``EOS`` stop-probability head via :meth:`predict_end_probability`.
    - Single- or multi-slot categorical header context conditioning
      ``h_0 = user_emb[u] + sum_k context_emb_k[c_k]`` with per-slot ``context_dropout``.
    - Warm-starting from a previously fitted :class:`GRU4Rec` model (transfers GRU weights,
      EOS head, target/aux embeddings, users, and context slots matched by name and label).
    - Optional symmetric per-row INT8 quantization (:meth:`quantize_int8`) and ONNX export.

    Parameters
    ----------
    factors : int, default=64
        Embedding and GRU hidden dimension.
    max_seq : int, default=32
        Maximum history prefix length (older items are dropped).
    epochs : int, default=10
        Number of training epochs.
    batch_size : int, default=64
        Mini-batch size of prefix examples per AdamW step.
    learning_rate : float, default=0.003
        AdamW learning rate.
    weight_decay : float, default=1e-4
        Decoupled AdamW weight decay coefficient.
    n_negatives : int, default=256
        Number of negative samples used when sampled softmax is active.
    sampled_softmax_threshold : int, default=1024
        Switch from full softmax to sampled softmax when ``n_items > threshold``.
    unknown_dropout : float, default=0.05
        Probability of masking an input token to ``UNK`` during training.
    context_dropout : float, default=0.15
        Probability of independently dropping user and context slots during training.
    max_grad_norm : float, default=5.0
        Global L2 gradient clipping threshold (``<= 0`` disables clipping).
    min_item_groups : int, default=1
        Minimum distinct sequences/groups a target item must appear in to enter the vocab.
    min_user_groups : int, default=1
        Minimum distinct sequences/groups a user must appear in to enter the vocab.
    predict_end : bool, default=True
        Whether to train a binary ``EOS`` stop-probability head alongside next-item prediction.
    target_event_type : Any, optional
        When sequences contain ``(event_type, value)`` tuples, only tokens matching this
        event type enter the target prediction loss and output head; all other event types
        act as conditioning-only auxiliary tokens.
    seed : int, default=42
        Deterministic PRNG seed.
    """

    def __init__(
        self,
        factors: int = 64,
        max_seq: int = 32,
        epochs: int = 10,
        batch_size: int = 64,
        learning_rate: float = 0.003,
        weight_decay: float = 0.0001,
        n_negatives: int = 256,
        sampled_softmax_threshold: int = 1024,
        unknown_dropout: float = 0.05,
        context_dropout: float = 0.15,
        max_grad_norm: float = 5.0,
        min_item_groups: int = 1,
        min_user_groups: int = 1,
        seed: int = 42,
        verbose: int = 0,
        *,
        predict_end: bool = True,
        target_event_type: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.verbose = verbose
        self.factors = factors
        self.max_seq = max_seq
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.n_negatives = n_negatives
        self.sampled_softmax_threshold = sampled_softmax_threshold
        self.unknown_dropout = unknown_dropout
        self.context_dropout = context_dropout
        self.max_grad_norm = max_grad_norm
        self.min_item_groups = min_item_groups
        self.min_user_groups = min_user_groups
        self.predict_end = predict_end
        self.target_event_type = target_event_type
        self.seed = seed

        self._rust_model: Any = None
        self._target_event_type: Any = target_event_type
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: list[Any] = []
        self._aux_labels: list[tuple[Any, Any]] = []
        self._aux_map: dict[tuple[Any, Any], int] = {}
        self._user_map: dict[Any, int] = {}  # 1-based; 0 = unknown
        self._user_labels: list[Any] | None = []
        self._context_map: dict[Any, int] = {}  # slot-0 legacy mirror; 1-based, 0 = missing
        self._context_labels: list[Any] = []
        self._context_slot_names: list[str] = []
        self._context_slot_labels: list[list[Any]] = []
        self._context_slot_maps: list[dict[Any, int]] = []
        self._context_slots_explicit: bool = False
        self._external_id_recommend: bool = True

        self._pending_sequences: list[list[Any]] | None = None
        self._pending_users: list[Any] | None = None
        self._pending_contexts: Any = None
        self._pending_context_cols: list[str] | None = None
        self._pending_target_event_type: Any = None
        self._pending_groups: list[Any] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"GRU4Rec(factors={self.factors}, max_seq={self.max_seq}, "
            f"epochs={self.epochs}, batch_size={self.batch_size}, "
            f"learning_rate={self.learning_rate}, predict_end={self.predict_end})"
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
        verbose: int = 0,
        *,
        context_cols: Sequence[str] | None = None,
        event_type_col: str | None = None,
        target_event_type: Any = None,
        **kwargs: Any,
    ) -> GRU4Rec:
        """Prepare :class:`GRU4Rec` from a long-format DataFrame or DuckDB relation.

        Accepts Pandas, Polars, PyArrow, Spark, or DuckDB relations. Does **not**
        auto-fit — chain ``.fit()`` explicitly.
        """
        from .._internal._type_utils import to_python_scalar

        if context_col is not None and context_cols is not None:
            raise ValueError("Pass either 'context_col' or 'context_cols', not both.")
        if event_type_col is not None and target_event_type is None:
            raise ValueError("'target_event_type' is required when 'event_type_col' is specified.")

        slot_names: list[str] | None = None
        if context_cols is not None:
            slot_names = [str(c) for c in context_cols]
            if len(set(slot_names)) != len(slot_names):
                raise ValueError("'context_cols' must not contain duplicate column names.")
        elif context_col is not None:
            slot_names = [str(context_col)]

        frame = to_pandas_frame(data)
        txn_col = transaction_col or str(frame.columns[0])
        it_col = item_col or str(frame.columns[1])
        order_cols = [txn_col, timestamp_col] if timestamp_col is not None else [txn_col]
        frame = frame.sort_values(order_cols, kind="stable")

        model = cls(verbose=verbose, target_event_type=target_event_type, **kwargs)

        seqs: list[list[Any]] = []
        users: list[Any] | None = [] if user_col is not None else None
        use_multi = context_cols is not None and bool(slot_names)
        contexts: list[Any] | None = [] if (use_multi or context_col is not None) else None
        groups: list[Any] | None = [] if group_col is not None else None

        for _, grp in frame.groupby(txn_col, sort=False):
            if event_type_col is not None:
                seqs.append(
                    [
                        (to_python_scalar(et), to_python_scalar(it))
                        for et, it in zip(grp[event_type_col].tolist(), grp[it_col].tolist(), strict=True)
                    ]
                )
            else:
                seqs.append([to_python_scalar(it) for it in grp[it_col].tolist()])

            first = grp.iloc[0]
            if users is not None and user_col is not None:
                users.append(to_python_scalar(first[user_col]))
            if contexts is not None:
                if use_multi and slot_names is not None:
                    contexts.append({col: to_python_scalar(first[col]) for col in slot_names})
                elif context_col is not None:
                    contexts.append(to_python_scalar(first[context_col]))
            if groups is not None and group_col is not None:
                groups.append(to_python_scalar(first[group_col]))

        model._pending_sequences = seqs
        model._pending_users = users
        model._pending_contexts = contexts
        model._pending_context_cols = slot_names or None
        model._pending_target_event_type = target_event_type
        model._pending_groups = groups
        return model

    def _parse_fit_contexts(
        self,
        raw_contexts: Any,
        n_seqs: int,
    ) -> tuple[list[str], list[list[Any]], list[dict[Any, int]], list[list[int]] | None, list[int], bool]:
        """Parse scalar, column-dict, or row-dicts contexts into multi-slot encodings."""
        if raw_contexts is None:
            return [], [], [], None, [0], False

        if isinstance(raw_contexts, Mapping):
            slot_names = [str(k) for k in raw_contexts]
            if not slot_names:
                return [], [], [], None, [0], False
            columns: list[list[Any]] = []
            for key in raw_contexts:
                col_vals = list(raw_contexts[key])
                if len(col_vals) != n_seqs:
                    raise ValueError(f"Context column {key!r} length {len(col_vals)} != number of sequences {n_seqs}.")
                columns.append(col_vals)
            explicit_names = True
        else:
            rows = list(raw_contexts)
            if len(rows) != n_seqs:
                raise ValueError(f"contexts length {len(rows)} != number of sequences {n_seqs}.")
            if n_seqs > 0 and any(isinstance(row, Mapping) for row in rows):
                if not all(row is None or isinstance(row, Mapping) for row in rows):
                    raise ValueError("Row-oriented contexts must contain only mappings or None.")
                explicit_names = True
                if self._pending_context_cols:
                    slot_names = list(self._pending_context_cols)
                else:
                    discovered = {str(k) for row in rows if row is not None for k in row}
                    slot_names = sorted(discovered)
                if not slot_names:
                    return [], [], [], None, [0], False
                columns = [[row.get(name) if row is not None else None for row in rows] for name in slot_names]
            else:
                if self._pending_context_cols:
                    slot_names = [self._pending_context_cols[0]]
                    explicit_names = True
                else:
                    slot_names = ["context"]
                    explicit_names = False
                columns = [rows]

        slot_labels: list[list[Any]] = []
        slot_maps: list[dict[Any, int]] = []
        slot_sizes: list[int] = []
        for col_vals in columns:
            uniq = sorted({v for v in col_vals if not is_missing(v)}, key=str)
            slot_labels.append(uniq)
            slot_maps.append({val: idx + 1 for idx, val in enumerate(uniq)})
            slot_sizes.append(len(uniq))

        n_slots = len(slot_names)
        encoded = [
            [0 if is_missing(columns[s][r]) else slot_maps[s].get(columns[s][r], 0) for s in range(n_slots)]
            for r in range(n_seqs)
        ]
        return slot_names, slot_labels, slot_maps, encoded, slot_sizes, explicit_names

    def _build_warm_start_args(
        self,
        warm_start: GRU4Rec,
    ) -> tuple[
        Any,
        list[tuple[int, int]],
        list[tuple[int, int]],
        list[tuple[int, int]],
        list[tuple[int, int, list[tuple[int, int]]]],
    ]:
        if not warm_start.fitted or warm_start._rust_model is None:
            raise ValueError("warm_start model must be fitted first.")

        item_matches = _match_lookup(self._item_map, warm_start._item_map)
        ws_aux_map = getattr(warm_start, "_aux_map", {})
        ws_n_items = len(getattr(warm_start, "_rev_item_map", []))
        aux_matches = [
            (new_idx, ws_aux_map[lbl] - ws_n_items) for new_idx, lbl in enumerate(self._aux_labels) if lbl in ws_aux_map
        ]
        user_matches = _match_lookup(self._user_map, warm_start._user_map)

        ws_names = list(getattr(warm_start, "_context_slot_names", []))
        ws_maps = list(getattr(warm_start, "_context_slot_maps", []))
        ws_explicit = bool(getattr(warm_start, "_context_slots_explicit", False))
        ws_name_idx = {name: idx for idx, name in enumerate(ws_names)}

        ctx_matches: list[tuple[int, int, list[tuple[int, int]]]] = []
        for new_slot, name in enumerate(self._context_slot_names):
            new_map = self._context_slot_maps[new_slot]
            if name in ws_name_idx:
                old_slot = ws_name_idx[name]
                old_map = ws_maps[old_slot]
            elif (
                new_slot == 0
                and len(self._context_slot_names) == 1
                and len(ws_names) <= 1
                and not (self._context_slots_explicit and ws_explicit)
                and warm_start._context_map
            ):
                old_slot = 0
                old_map = warm_start._context_map
            else:
                continue
            pairs = _match_lookup(new_map, old_map)
            if pairs:
                ctx_matches.append((new_slot, old_slot, pairs))

        return warm_start._rust_model, item_matches, aux_matches, user_matches, ctx_matches

    def fit(
        self,
        sequences: Sequence[Sequence[Any]] | None = None,
        *,
        users: Sequence[Any] | None = None,
        contexts: Any = None,
        groups: Sequence[Any] | None = None,
        warm_start: GRU4Rec | None = None,
        target_event_type: Any = None,
    ) -> GRU4Rec:
        """Fit the pure-Rust GRU4Rec model.

        Parameters
        ----------
        sequences : sequence of sequences, optional
            Training sequences of items or ``(event_type, value)`` tuples when
            ``target_event_type`` is specified. When omitted, uses data loaded
            via :meth:`from_transactions`.
        users : sequence, optional
            Per-sequence user IDs (optional conditioning / cold-start).
        contexts : sequence or mapping, optional
            Per-sequence context labels (single-slot list), row-oriented list of
            ``{slot: value}`` dicts, or column-oriented ``{slot: [values...]}`` dict.
        groups : sequence, optional
            Per-sequence group IDs used for ``min_item_groups`` / ``min_user_groups``.
        warm_start : GRU4Rec, optional
            Previously fitted model with the same ``factors`` to transfer weights from.
        target_event_type : Any, optional
            Event type tag treated as target items when sequences contain
            ``(event_type, value)`` pairs.
        """
        from .._rusket import gru4rec_fit_model

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if sequences is None:
            if self._pending_sequences is None:
                raise ValueError("No sequences provided. Pass sequences or call from_transactions() first.")
            raw_seqs = self._pending_sequences
            raw_users = users if users is not None else self._pending_users
            raw_contexts = contexts if contexts is not None else self._pending_contexts
            raw_groups = groups if groups is not None else self._pending_groups
        else:
            raw_seqs = [list(row) for row in sequences]
            raw_users = list(users) if users is not None else None
            raw_contexts = contexts
            raw_groups = list(groups) if groups is not None else None

        eff_target = target_event_type
        if eff_target is None:
            eff_target = (
                self._pending_target_event_type
                if self._pending_target_event_type is not None
                else self.target_event_type
            )
        self._target_event_type = eff_target

        item_groups: dict[Any, set[Any]] = defaultdict(set)
        aux_seen: set[tuple[Any, Any]] = set()
        for seq_idx, row in enumerate(raw_seqs):
            gid = raw_groups[seq_idx] if raw_groups is not None else seq_idx
            for ev in row:
                if eff_target is not None and is_typed_event(ev):
                    ev_type, val = ev
                    if ev_type == eff_target:
                        item_groups[val].add(gid)
                    else:
                        aux_seen.add((ev_type, val))
                else:
                    item_groups[ev].add(gid)

        eligible_items = sorted((it for it, gs in item_groups.items() if len(gs) >= self.min_item_groups), key=str)
        if not eligible_items:
            raise ValueError("No eligible items found after applying min_item_groups.")

        self._rev_item_map = list(eligible_items)
        self._item_map = {it: idx for idx, it in enumerate(self._rev_item_map)}
        self._item_labels = list(self._rev_item_map)
        self.item_names = list(self._rev_item_map)
        n_items = len(self._rev_item_map)
        self._n_items = n_items

        self._aux_labels = sorted(aux_seen, key=lambda pair: (str(pair[0]), str(pair[1])))
        self._aux_map = {lbl: n_items + idx for idx, lbl in enumerate(self._aux_labels)}
        n_aux = len(self._aux_labels)

        enc_users: list[int] | None = None
        n_users = 0
        if raw_users is not None:
            if len(raw_users) != len(raw_seqs):
                raise ValueError(f"users length {len(raw_users)} != number of sequences {len(raw_seqs)}.")
            user_groups: dict[Any, set[Any]] = defaultdict(set)
            for seq_idx, u in enumerate(raw_users):
                if is_missing(u):
                    continue
                gid = raw_groups[seq_idx] if raw_groups is not None else seq_idx
                user_groups[u].add(gid)
            eligible_users = sorted((u for u, gs in user_groups.items() if len(gs) >= self.min_user_groups), key=str)
            self._user_labels = list(eligible_users)
            self._user_map = {u: idx + 1 for idx, u in enumerate(eligible_users)}
            n_users = len(eligible_users)
            enc_users = [0 if is_missing(u) else self._user_map.get(u, 0) for u in raw_users]

        slot_names, slot_labels, slot_maps, enc_multi, slot_sizes, explicit_names = self._parse_fit_contexts(
            raw_contexts, len(raw_seqs)
        )
        self._context_slot_names = slot_names
        self._context_slot_labels = slot_labels
        self._context_slot_maps = slot_maps
        self._context_slots_explicit = explicit_names
        self._context_labels = list(slot_labels[0]) if slot_labels else []
        self._context_map = dict(slot_maps[0]) if slot_maps else {}

        enc_seqs = [self._encode_sequence(row) for row in raw_seqs]

        ws_model = None
        item_matches = None
        aux_matches = None
        user_matches = None
        ctx_matches = None
        if warm_start is not None:
            ws_model, item_matches, aux_matches, user_matches, ctx_matches = self._build_warm_start_args(warm_start)

        self._rust_model = gru4rec_fit_model(
            enc_seqs,
            n_items,
            factors=self.factors,
            max_seq=self.max_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            n_negatives=self.n_negatives,
            sampled_softmax_threshold=self.sampled_softmax_threshold,
            unknown_dropout=float(self.unknown_dropout),
            context_dropout=float(self.context_dropout),
            max_grad_norm=float(self.max_grad_norm),
            seed=int(self.seed),
            users=enc_users,
            n_users=n_users,
            contexts=None,
            n_contexts=slot_sizes[0],
            warm_start_model=ws_model,
            item_matches=item_matches,
            user_matches=user_matches,
            context_matches=None,
            n_aux_tokens=n_aux,
            predict_end=bool(self.predict_end),
            multi_contexts=enc_multi,
            context_slot_sizes=slot_sizes,
            aux_matches=aux_matches,
            context_slot_matches=ctx_matches,
        )

        self._pending_sequences = None
        self._pending_users = None
        self._pending_contexts = None
        self._pending_context_cols = None
        self._pending_target_event_type = None
        self._pending_groups = None
        self.fitted = True
        return self

    def _encode_sequence(self, seq: Sequence[Any]) -> list[int]:
        unk_id = len(self._rev_item_map) + len(self._aux_labels)
        target_type = self._target_event_type
        if target_type is None:
            return [self._item_map.get(item, unk_id) for item in seq]

        encoded: list[int] = []
        for ev in seq:
            if is_typed_event(ev):
                ev_type, val = ev
                if ev_type == target_type:
                    encoded.append(self._item_map.get(val, unk_id))
                else:
                    encoded.append(self._aux_map.get((ev_type, val), unk_id))
            else:
                encoded.append(self._item_map.get(ev, unk_id))
        return encoded

    def _encode_single_context(self, context: Any, contexts: Any) -> list[int] | None:
        if context is not None and contexts is not None:
            raise ValueError("Pass either 'context' or 'contexts', not both.")
        n_slots = len(self._context_slot_names)
        if context is not None:
            if n_slots > 1:
                raise ValueError(
                    f"Model has {n_slots} context slots ({self._context_slot_names}); "
                    "pass 'contexts={...}' instead of singular 'context='."
                )
            if n_slots == 0 or is_missing(context):
                return [0]
            return [self._context_slot_maps[0].get(context, 0)]

        if contexts is None:
            return None
        if n_slots == 0:
            return [0]
        if isinstance(contexts, Mapping):
            return [
                0 if is_missing(contexts.get(name)) else self._context_slot_maps[s].get(contexts.get(name), 0)
                for s, name in enumerate(self._context_slot_names)
            ]
        if isinstance(contexts, Sequence) and not isinstance(contexts, (str, bytes)):
            vals = list(contexts)
            if len(vals) != n_slots:
                raise ValueError(f"Expected {n_slots} context slot values, got {len(vals)}.")
            return [0 if is_missing(vals[s]) else self._context_slot_maps[s].get(vals[s], 0) for s in range(n_slots)]
        raise ValueError("Single-row 'contexts' must be a mapping {slot: value} or a sequence of slot values.")

    def _encode_batch_contexts(self, contexts: Any, n_rows: int) -> list[list[int]] | None:
        if contexts is None:
            return None
        n_slots = len(self._context_slot_names)
        if n_slots == 0:
            return [[0] for _ in range(n_rows)]

        if isinstance(contexts, Mapping):
            cols = {str(k): list(v) for k, v in contexts.items()}
            for name, values in cols.items():
                if len(values) != n_rows:
                    raise ValueError(f"Context column {name!r} length {len(values)} != batch size {n_rows}.")
            return [
                [
                    0
                    if name not in cols or is_missing(cols[name][r])
                    else self._context_slot_maps[s].get(cols[name][r], 0)
                    for s, name in enumerate(self._context_slot_names)
                ]
                for r in range(n_rows)
            ]

        rows = list(contexts)
        if len(rows) != n_rows:
            raise ValueError(f"contexts length {len(rows)} != batch size {n_rows}.")
        if n_rows > 0 and all(is_missing(c) for c in rows):
            return [[0] * n_slots for _ in range(n_rows)]
        if n_rows > 0 and any(isinstance(c, Mapping) for c in rows):
            if not all(is_missing(c) or isinstance(c, Mapping) for c in rows):
                raise ValueError("Row-oriented contexts must contain only mappings or None.")
            return [
                [
                    0
                    if is_missing(row) or is_missing(row.get(name))
                    else self._context_slot_maps[s].get(row.get(name), 0)
                    for s, name in enumerate(self._context_slot_names)
                ]
                for row in rows
            ]
        if n_slots > 1:
            raise ValueError(
                f"Model has {n_slots} context slots ({self._context_slot_names}); "
                "pass row-oriented list of dicts or column-oriented dict."
            )
        return [[0 if is_missing(c) else self._context_slot_maps[0].get(c, 0)] for c in rows]

    def _encode_batch_inputs(
        self,
        sequences: Sequence[Sequence[Any]],
        users: Sequence[Any] | None,
        contexts: Any,
        active_items: Sequence[Any] | set[Any] | None,
    ) -> tuple[list[list[int]], list[int] | None, list[list[int]] | None, list[int] | None]:
        enc_seqs = [self._encode_sequence(row) for row in sequences]
        enc_users = [0 if is_missing(u) else self._user_map.get(u, 0) for u in users] if users is not None else None
        enc_multi = self._encode_batch_contexts(contexts, len(sequences))
        enc_active = encode_active_items(active_items, self._item_map)
        return enc_seqs, enc_users, enc_multi, enc_active

    def recommend_items(
        self,
        sequence: Sequence[Any] | None = None,
        n: int = 10,
        *,
        prefix: Sequence[Any] | None = None,
        user: Any = None,
        context: Any = None,
        contexts: Mapping[str, Any] | Sequence[Any] | None = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recommend top-N next target items for a single prefix (may be empty ``[]``)."""
        ensure_fitted(self.fitted, self._rust_model)
        seq = _select_prefix(sequence, prefix, "sequence", "prefix")
        enc_ctx = self._encode_single_context(context, contexts)
        enc_seq = self._encode_sequence(seq)
        enc_user = [0 if is_missing(user) else self._user_map.get(user, 0)] if user is not None else None
        enc_active = encode_active_items(active_items, self._item_map)

        ids, scores = self._rust_model.recommend_batch(
            [enc_seq],
            n,
            users=enc_user,
            multi_contexts=[enc_ctx] if enc_ctx is not None else None,
            exclude_seen=exclude_seen,
            active_items=enc_active,
        )
        keep = ids[0] >= 0
        return (
            np.array([self._rev_item_map[int(idx)] for idx in ids[0][keep]]),
            np.asarray(scores[0][keep], dtype=np.float32),
        )

    def recommend_batch(
        self,
        sequences: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        contexts: Any = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N next target items for a batch of prefix sequences in parallel Rust."""
        ensure_fitted(self.fitted, self._rust_model)
        enc_seqs, enc_users, enc_multi, enc_active = self._encode_batch_inputs(sequences, users, contexts, active_items)
        ids, scores = self._rust_model.recommend_batch(
            enc_seqs,
            n,
            users=enc_users,
            multi_contexts=enc_multi,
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
        contexts: Any = None,
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

        Directly queryable in DuckDB SQL via ``FROM recs JOIN products USING (item_id)``.
        """
        items_batch, scores_batch = self.recommend_batch(
            sequences,
            n=n,
            users=users,
            contexts=contexts,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
        return make_recs_table(items_batch, scores_batch, users)

    def _ensure_eos_head(self) -> None:
        ensure_fitted(self.fitted, self._rust_model)
        if not self._rust_model.has_eos_head():
            raise RuntimeError("GRU4Rec model was trained without an EOS head (predict_end=False).")

    def predict_end_probability(
        self,
        prefix: Sequence[Any] | None = None,
        *,
        sequence: Sequence[Any] | None = None,
        user: Any = None,
        context: Any = None,
        contexts: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> float:
        """Predict the probability in ``[0.0, 1.0]`` that the session ends after ``prefix``."""
        self._ensure_eos_head()
        seq = _select_prefix(prefix, sequence, "prefix", "sequence")
        enc_seq = self._encode_sequence(seq)
        enc_user = [0 if is_missing(user) else self._user_map.get(user, 0)] if user is not None else None
        enc_ctx = self._encode_single_context(context, contexts)
        probs = self._rust_model.predict_end_probabilities(
            [enc_seq],
            users=enc_user,
            multi_contexts=[enc_ctx] if enc_ctx is not None else None,
        )
        return float(probs[0])

    def predict_end_probabilities(
        self,
        sequences: Sequence[Sequence[Any]],
        *,
        users: Sequence[Any] | None = None,
        contexts: Any = None,
    ) -> np.ndarray:
        """Predict termination probabilities in ``[0.0, 1.0]`` for a batch of prefixes."""
        self._ensure_eos_head()
        enc_seqs, enc_users, enc_multi, _ = self._encode_batch_inputs(sequences, users, contexts, None)
        return np.asarray(
            self._rust_model.predict_end_probabilities(enc_seqs, users=enc_users, multi_contexts=enc_multi),
            dtype=np.float32,
        )

    def quantize_int8(self, *, inplace: bool = False) -> GRU4Rec:
        """Quantize embeddings and GRU matrices to symmetric per-row INT8 for CPU serving."""
        ensure_fitted(self.fitted, self._rust_model)
        if inplace:
            self._rust_model.quantize_int8_inplace()
            return self
        cloned = copy.copy(self)
        cloned._rust_model = self._rust_model.quantize_int8()
        return cloned

    @property
    def item_factors(self) -> np.ndarray:
        # Rows 0..2 are PAD/BOS/UNK; target items occupy 3..3+n_items.
        """Catalog-aligned target item embedding matrix of shape ``(n_items, factors)``."""
        ensure_fitted(self.fitted, self._rust_model)
        n_items = len(self._rev_item_map)
        return np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)[3 : 3 + n_items]

    @property
    def aux_token_embeddings(self) -> np.ndarray:
        """Auxiliary non-target token embedding matrix of shape ``(n_aux_tokens, factors)``."""
        ensure_fitted(self.fitted, self._rust_model)
        n_items = len(self._rev_item_map)
        return np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)[3 + n_items :]

    @property
    def raw_item_embeddings(self) -> np.ndarray:
        """Full embedding matrix ``(n_items + n_aux_tokens + 3, factors)`` (rows 0..2 are PAD/BOS/UNK)."""
        ensure_fitted(self.fitted, self._rust_model)
        return np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)

    @property
    def user_factors(self) -> np.ndarray:
        """User embedding matrix of shape ``(n_users + 1, factors)`` (row 0 is unknown user)."""
        ensure_fitted(self.fitted, self._rust_model)
        return np.asarray(self._rust_model.user_embeddings(), dtype=np.float32)

    @property
    def context_slot_names(self) -> list[str]:
        """Ordered names of fitted context slots."""
        return list(self._context_slot_names)

    @property
    def is_quantized(self) -> bool:
        """Whether symmetric INT8 quantized inference weights are active."""
        if not self.fitted or self._rust_model is None:
            return False
        return bool(self._rust_model.is_quantized_int8())

    def _restore_lookup_maps(self) -> None:
        """Rebuild typed lookup dicts from ordered label lists after portable ``.rusket`` load."""
        rev_items = getattr(self, "_rev_item_map", None)
        if rev_items:
            self._item_map = {it: idx for idx, it in enumerate(rev_items)}
            self._item_labels = list(rev_items)
            self.item_names = list(rev_items)
            self._n_items = len(rev_items)
        elif not hasattr(self, "_item_map"):
            self._item_map = {}

        n_items = len(rev_items) if rev_items else 0
        raw_aux = getattr(self, "_aux_labels", None)
        if raw_aux:
            self._aux_labels = [tuple(pair) for pair in raw_aux]
            self._aux_map = {lbl: n_items + idx for idx, lbl in enumerate(self._aux_labels)}
        else:
            self._aux_labels = []
            self._aux_map = {}

        if not hasattr(self, "_target_event_type"):
            self._target_event_type = None
        if not hasattr(self, "target_event_type"):
            self.target_event_type = self._target_event_type
        if not hasattr(self, "predict_end"):
            self.predict_end = bool(self._rust_model.has_eos_head()) if self._rust_model is not None else False
        if not hasattr(self, "_context_slots_explicit"):
            self._context_slots_explicit = False
        self._external_id_recommend = True

        user_labels = getattr(self, "_user_labels", None)
        if user_labels:
            self._user_map = {u: idx + 1 for idx, u in enumerate(user_labels)}
        elif not hasattr(self, "_user_map"):
            self._user_map = {}

        slot_names = getattr(self, "_context_slot_names", None)
        slot_labels = getattr(self, "_context_slot_labels", None)
        if slot_names and slot_labels is not None:
            self._context_slot_names = [str(name) for name in slot_names]
            self._context_slot_labels = [list(lbls) for lbls in slot_labels]
            self._context_slot_maps = [{c: idx + 1 for idx, c in enumerate(lbls)} for lbls in self._context_slot_labels]
            self._context_labels = list(self._context_slot_labels[0]) if self._context_slot_labels else []
            self._context_map = dict(self._context_slot_maps[0]) if self._context_slot_maps else {}
        else:
            legacy_ctx = getattr(self, "_context_labels", None)
            if legacy_ctx:
                self._context_labels = list(legacy_ctx)
                self._context_map = {c: idx + 1 for idx, c in enumerate(self._context_labels)}
                self._context_slot_names = ["context"]
                self._context_slot_labels = [list(self._context_labels)]
                self._context_slot_maps = [dict(self._context_map)]
            else:
                self._context_labels = []
                self._context_map = {}
                self._context_slot_names = []
                self._context_slot_labels = []
                self._context_slot_maps = []
