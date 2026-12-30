"""GRU4Rec — Pure-Rust weight-tied GRU next-item predictor with BOS/UNK cold start."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..model import SequentialRecommender


class GRU4Rec(SequentialRecommender):
    """Weight-tied 1-layer GRU sequential next-item predictor written in pure Rust.

    Supports position-0 cold-start prediction from an empty prefix ``[]`` via a
    learned ``BOS`` token and optional user/context conditioning that initializes
    the hidden state ``h_0 = user_emb[u] + context_emb[c]``.

    Also supports warm-starting from a previously fitted :class:`GRU4Rec` model
    when vocabularies grow over time (transfers GRU weights and matched item,
    user, and context embedding rows by original label).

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
        Probability of dropping user/context conditioning during training.
    max_grad_norm : float, default=5.0
        Global L2 gradient clipping threshold (``<= 0`` disables clipping).
    min_item_groups : int, default=1
        Minimum distinct sequences/groups an item must appear in to enter the vocab.
    min_user_groups : int, default=1
        Minimum distinct sequences/groups a user must appear in to enter the vocab.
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
        weight_decay: float = 1e-4,
        n_negatives: int = 256,
        sampled_softmax_threshold: int = 1024,
        unknown_dropout: float = 0.05,
        context_dropout: float = 0.15,
        max_grad_norm: float = 5.0,
        min_item_groups: int = 1,
        min_user_groups: int = 1,
        seed: int = 42,
        verbose: int = 0,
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
        self.seed = seed

        self._rust_model: Any = None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: list[Any] = []
        self._user_map: dict[Any, int] = {}  # 1-based; 0 = unknown
        self._user_labels: list[Any] | None = []
        self._context_map: dict[Any, int] = {}  # 1-based; 0 = unknown/missing
        self._context_labels: list[Any] = []
        self._pending_sequences: list[list[Any]] | None = None
        self._pending_users: list[Any] | None = None
        self._pending_contexts: list[Any] | None = None
        self._pending_groups: list[Any] | None = None
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"GRU4Rec(factors={self.factors}, max_seq={self.max_seq}, "
            f"epochs={self.epochs}, batch_size={self.batch_size}, "
            f"learning_rate={self.learning_rate})"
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
        **kwargs: Any,
    ) -> GRU4Rec:
        """Prepare :class:`GRU4Rec` from a long-format DataFrame or DuckDB relation.

        Accepts Pandas, Polars, PyArrow, Spark, or DuckDB relations. Does **not**
        auto-fit — chain ``.fit()`` explicitly.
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
        grouped = df.groupby(txn_col, sort=False)

        seqs: list[list[Any]] = []
        users: list[Any] | None = [] if user_col is not None else None
        contexts: list[Any] | None = [] if context_col is not None else None
        groups: list[Any] | None = [] if group_col is not None else None

        for _, g in grouped:
            seqs.append([to_python_scalar(v) for v in g[it_col].tolist()])
            if users is not None and user_col is not None:
                users.append(to_python_scalar(g[user_col].iloc[0]))
            if contexts is not None and context_col is not None:
                contexts.append(to_python_scalar(g[context_col].iloc[0]))
            if groups is not None and group_col is not None:
                groups.append(to_python_scalar(g[group_col].iloc[0]))

        model._pending_sequences = seqs
        model._pending_users = users
        model._pending_contexts = contexts
        model._pending_groups = groups
        return model

    def fit(
        self,
        sequences: Sequence[Sequence[Any]] | None = None,
        *,
        users: Sequence[Any] | None = None,
        contexts: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
        warm_start: GRU4Rec | None = None,
    ) -> GRU4Rec:
        """Fit the pure-Rust GRU4Rec model.

        Parameters
        ----------
        sequences : sequence of sequences, optional
            Training item sequences (each inner sequence may contain strings or ints).
            When omitted, uses data loaded via :meth:`from_transactions`.
        users : sequence, optional
            Per-sequence user IDs (optional conditioning / cold-start).
        contexts : sequence, optional
            Per-sequence context labels (e.g. document type or channel).
        groups : sequence, optional
            Per-sequence group IDs used for ``min_item_groups`` / ``min_user_groups``.
        warm_start : GRU4Rec, optional
            Previously fitted model with the same ``factors`` to transfer weights from.
        """
        from .._rusket import gru4rec_fit_model  # type: ignore[attr-defined]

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
            raw_seqs = [list(s) for s in sequences]
            raw_users = list(users) if users is not None else None
            raw_contexts = list(contexts) if contexts is not None else None
            raw_groups = list(groups) if groups is not None else None

        # Determine eligible items by distinct group count.
        item_groups: dict[Any, set[Any]] = defaultdict(set)
        for s_idx, seq in enumerate(raw_seqs):
            gid = raw_groups[s_idx] if raw_groups is not None else s_idx
            for it in seq:
                item_groups[it].add(gid)

        eligible_items = sorted(
            (it for it, gs in item_groups.items() if len(gs) >= self.min_item_groups),
            key=lambda x: str(x),
        )
        if not eligible_items:
            raise ValueError("No eligible items found after applying min_item_groups.")

        self._rev_item_map = list(eligible_items)
        self._item_map = {it: idx for idx, it in enumerate(self._rev_item_map)}
        self._item_labels = list(self._rev_item_map)
        self.item_names = list(self._rev_item_map)
        n_items = len(self._rev_item_map)

        # Encode users (1-based; 0 reserved for unknown/missing).
        enc_users: list[int] | None = None
        n_users = 0
        if raw_users is not None:
            user_groups: dict[Any, set[Any]] = defaultdict(set)
            for s_idx, u in enumerate(raw_users):
                if u is None:
                    continue
                gid = raw_groups[s_idx] if raw_groups is not None else s_idx
                user_groups[u].add(gid)
            eligible_users = sorted(
                (u for u, gs in user_groups.items() if len(gs) >= self.min_user_groups),
                key=lambda x: str(x),
            )
            self._user_labels = list(eligible_users)
            self._user_map = {u: idx + 1 for idx, u in enumerate(eligible_users)}
            n_users = len(eligible_users)
            enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in raw_users]

        # Encode contexts (1-based; 0 reserved strictly for unknown/missing contexts).
        enc_contexts: list[int] | None = None
        n_contexts = 0
        if raw_contexts is not None:
            unique_ctx = sorted({c for c in raw_contexts if c is not None}, key=lambda x: str(x))
            self._context_labels = list(unique_ctx)
            self._context_map = {c: idx + 1 for idx, c in enumerate(unique_ctx)}
            n_contexts = len(unique_ctx)
            enc_contexts = [self._context_map.get(c, 0) if c is not None else 0 for c in raw_contexts]

        # Map items to 0-based indices; keep sequences with only eligible items.
        # Unknown items (filtered by min_item_groups) are encoded as n_items -> UNK in Rust.
        enc_seqs: list[list[int]] = [[self._item_map.get(it, n_items) for it in seq] for seq in raw_seqs]

        ws_model = None
        item_matches: list[tuple[int, int]] | None = None
        user_matches: list[tuple[int, int]] | None = None
        context_matches: list[tuple[int, int]] | None = None
        if warm_start is not None:
            if not warm_start.fitted or warm_start._rust_model is None:
                raise ValueError("warm_start model must be fitted first.")
            ws_model = warm_start._rust_model
            item_matches = [
                (new_i, warm_start._item_map[lbl])
                for lbl, new_i in self._item_map.items()
                if lbl in warm_start._item_map
            ]
            user_matches = [
                (new_u, warm_start._user_map[lbl])
                for lbl, new_u in self._user_map.items()
                if lbl in warm_start._user_map
            ]
            context_matches = [
                (new_c, warm_start._context_map[lbl])
                for lbl, new_c in self._context_map.items()
                if lbl in warm_start._context_map
            ]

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
            contexts=enc_contexts,
            n_contexts=n_contexts,
            warm_start_model=ws_model,
            item_matches=item_matches,
            user_matches=user_matches,
            context_matches=context_matches,
        )
        self._pending_sequences = None
        self._pending_users = None
        self._pending_contexts = None
        self._pending_groups = None
        self.fitted = True
        return self

    def _encode_inputs(
        self,
        sequences: Sequence[Sequence[Any]],
        users: Sequence[Any] | None = None,
        contexts: Sequence[Any] | None = None,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[list[list[int]], list[int] | None, list[int] | None, list[int] | None]:
        n_items = len(self._rev_item_map)
        enc_seqs = [[self._item_map.get(it, n_items) for it in seq] for seq in sequences]
        enc_users = [self._user_map.get(u, 0) if u is not None else 0 for u in users] if users is not None else None
        enc_contexts = (
            [self._context_map.get(c, 0) if c is not None else 0 for c in contexts] if contexts is not None else None
        )
        enc_active = (
            [self._item_map[it] for it in active_items if it in self._item_map] if active_items is not None else None
        )
        return enc_seqs, enc_users, enc_contexts, enc_active

    def recommend_items(
        self,
        sequence: Sequence[Any],
        n: int = 10,
        *,
        user: Any = None,
        context: Any = None,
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
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N next items for a batch of prefix sequences in parallel Rust."""
        self._check_fitted()
        enc_seqs, enc_users, enc_contexts, enc_active = self._encode_inputs(sequences, users, contexts, active_items)
        ids, scores = self._rust_model.recommend_batch(
            enc_seqs,
            n,
            users=enc_users,
            contexts=enc_contexts,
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
        exclude_seen: bool = False,
        active_items: Sequence[Any] | set[Any] | None = None,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

        Directly queryable in DuckDB SQL via ``FROM recs JOIN products USING (item_id)``.
        """
        from .. import _rusket as _rust  # type: ignore[attr-defined]

        items_batch, scores_batch = self.recommend_batch(
            sequences,
            n=n,
            users=users,
            contexts=contexts,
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

    @property
    def item_factors(self) -> np.ndarray:
        """Catalog-aligned item embedding matrix of shape ``(n_items, factors)``."""
        self._check_fitted()
        return np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)[3:]

    @property
    def raw_item_embeddings(self) -> np.ndarray:
        """Full item embedding matrix of shape ``(n_items + 3, factors)`` (rows 0..2 are PAD/BOS/UNK)."""
        self._check_fitted()
        return np.asarray(self._rust_model.item_embeddings(), dtype=np.float32)

    @property
    def user_factors(self) -> np.ndarray:
        """User embedding matrix of shape ``(n_users + 1, factors)`` (row 0 is unknown user)."""
        self._check_fitted()
        return np.asarray(self._rust_model.user_embeddings(), dtype=np.float32)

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

    def _check_fitted(self) -> None:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
