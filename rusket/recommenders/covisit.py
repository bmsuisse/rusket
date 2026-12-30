"""CoVisitation — Multi-event, time-decayed, popularity-debiased sparse recommender."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ..model import SequentialRecommender


class CoVisitation(SequentialRecommender):
    """Multi-event, time-decayed, popularity-debiased sparse Co-Visitation recommender.

    Implements the sparse top-K co-visitation blueprint popularized by Kaggle
    OTTO and KDD Cup winning pipelines — entirely in parallel pure Rust with
    zero GPU requirement.

    Parameters
    ----------
    max_time_gap : float, default=86400.0
        Maximum allowed gap between paired events in the same session (``<= 0`` disables).
    time_decay : {"inverse", "exponential"}, default="inverse"
        Pairwise time decay kernel.
    time_decay_tau : float, default=3600.0
        Decay scale parameter in the same units as timestamps.
    recency_half_life : float, default=0.0
        Half-life for global recency decay relative to the latest timestamp (``<= 0`` disables).
    alpha : float, default=0.5
        Source item degree debiasing exponent ``d_i^alpha``.
    beta : float, default=0.5
        Target item degree debiasing exponent ``d_j^beta``.
    top_k_neighbors : int, default=50
        Maximum co-visited neighbors retained per item row.
    max_session_len : int, default=50
        Cap pair generation to the newest ``max_session_len`` events per session.
    symmetric : bool, default=False
        If ``True``, accumulate undirected pairs ``(i, j)`` and ``(j, i)``.
    event_weights : dict[tuple[str | int, str | int], float], optional
        Optional ``(src_event, dst_event) -> weight`` multipliers.
    """

    def __init__(
        self,
        max_time_gap: float = 86_400.0,
        time_decay: Literal["inverse", "exponential"] = "inverse",
        time_decay_tau: float = 3_600.0,
        recency_half_life: float = 0.0,
        alpha: float = 0.5,
        beta: float = 0.5,
        top_k_neighbors: int = 50,
        max_session_len: int = 50,
        symmetric: bool = False,
        event_weights: dict[tuple[Any, Any], float] | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.verbose = verbose
        self.max_time_gap = float(max_time_gap)
        self.time_decay = time_decay
        self.time_decay_tau = float(time_decay_tau)
        self.recency_half_life = float(recency_half_life)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.top_k_neighbors = int(top_k_neighbors)
        self.max_session_len = int(max_session_len)
        self.symmetric = bool(symmetric)
        self.event_weights = dict(event_weights) if event_weights is not None else None

        self._rust_model: Any = None
        self._item_map: dict[Any, int] = {}
        self._rev_item_map: list[Any] = []
        self._event_map: dict[Any, int] = {}
        self._event_labels: list[Any] = []
        self._pending_sessions: list[list[Any]] | None = None
        self._pending_times: list[list[float]] | None = None
        self._pending_events: list[list[Any]] | None = None
        self._n_items: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"CoVisitation(time_decay={self.time_decay!r}, top_k_neighbors={self.top_k_neighbors}, "
            f"alpha={self.alpha}, beta={self.beta})"
        )

    @classmethod
    def from_transactions(  # ty: ignore[incompatible-method-override]
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        timestamp_col: str | None = None,
        event_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> CoVisitation:
        """Prepare :class:`CoVisitation` from Pandas, Polars, PyArrow, Spark, or DuckDB."""
        from .._internal._compat import to_dataframe
        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        user_col = kwargs.pop("user_col", None)
        if transaction_col is None:
            transaction_col = user_col

        df = to_dataframe(data)
        if hasattr(df, "to_pandas") and not hasattr(df, "iloc"):
            df = df.to_pandas()

        txn_col = transaction_col or str(df.columns[0])
        it_col = item_col or str(df.columns[1])

        sort_cols = [txn_col]
        if timestamp_col is not None:
            sort_cols.append(timestamp_col)
        df = df.sort_values(sort_cols, kind="stable")

        ts_is_dt = False
        epoch_ts: Any = None
        if timestamp_col is not None:
            import pandas as pd

            ts_is_dt = bool(pd.api.types.is_datetime64_any_dtype(df[timestamp_col].dtype))
            if ts_is_dt:
                epoch_ts = series_to_epoch_seconds(df[timestamp_col])

        sessions: list[list[Any]] = []
        times: list[list[float]] | None = [] if timestamp_col is not None else None
        events: list[list[Any]] | None = [] if event_col is not None else None

        offset = 0
        for _, g in df.groupby(txn_col, sort=False):
            g_len = len(g)
            sessions.append([to_python_scalar(v) for v in g[it_col].tolist()])
            if times is not None and timestamp_col is not None:
                if ts_is_dt and epoch_ts is not None:
                    times.append([float(v) for v in epoch_ts[offset : offset + g_len]])
                else:
                    times.append(g[timestamp_col].astype("float64").tolist())
            if events is not None and event_col is not None:
                events.append([to_python_scalar(v) for v in g[event_col].tolist()])
            offset += g_len

        model = cls(verbose=verbose, **kwargs)
        model._pending_sessions = sessions
        model._pending_times = times
        model._pending_events = events
        return model

    def fit(
        self,
        sessions: Sequence[Sequence[Any]] | None = None,
        *,
        session_times: Sequence[Sequence[float]] | None = None,
        session_events: Sequence[Sequence[Any]] | None = None,
    ) -> CoVisitation:
        """Fit the sparse top-K Co-Visitation index in parallel Rust."""
        from .._rusket import covisit_fit_model  # type: ignore[attr-defined]

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if sessions is None:
            if self._pending_sessions is None:
                raise ValueError("No sessions provided. Pass sessions or call from_transactions() first.")
            raw_sessions = self._pending_sessions
            raw_times = session_times if session_times is not None else self._pending_times
            raw_events = session_events if session_events is not None else self._pending_events
        else:
            raw_sessions = [list(s) for s in sessions]
            raw_times = [list(t) for t in session_times] if session_times is not None else None
            raw_events = [list(e) for e in session_events] if session_events is not None else None

        all_items = sorted({it for s in raw_sessions for it in s}, key=lambda x: str(x))
        if not all_items:
            raise ValueError("Cannot fit CoVisitation on empty sessions.")

        self._rev_item_map = all_items
        self._item_map = {it: idx for idx, it in enumerate(all_items)}
        self._item_labels = list(all_items)
        self.item_names = list(all_items)
        self._n_items = len(all_items)

        enc_sessions = [[self._item_map[it] for it in s] for s in raw_sessions]
        enc_times = [[float(t) for t in ts] for ts in raw_times] if raw_times is not None else None

        enc_events: list[list[int]] | None = None
        enc_weights: list[tuple[int, int, float]] | None = None
        if raw_events is not None:
            unique_ev = sorted({e for evs in raw_events for e in evs}, key=lambda x: str(x))
            self._event_labels = unique_ev
            self._event_map = {e: idx for idx, e in enumerate(unique_ev)}
            enc_events = [[self._event_map[e] for e in evs] for evs in raw_events]
            if self.event_weights:
                enc_weights = [
                    (self._event_map[e1], self._event_map[e2], float(w))
                    for (e1, e2), w in self.event_weights.items()
                    if e1 in self._event_map and e2 in self._event_map
                ]

        self._rust_model = covisit_fit_model(
            enc_sessions,
            self._n_items,
            session_times=enc_times,
            session_events=enc_events,
            max_time_gap=self.max_time_gap,
            time_decay=self.time_decay,
            time_decay_tau=self.time_decay_tau,
            recency_half_life=self.recency_half_life,
            alpha=self.alpha,
            beta=self.beta,
            top_k_neighbors=self.top_k_neighbors,
            max_session_len=self.max_session_len,
            symmetric=self.symmetric,
            event_weights=enc_weights,
        )
        self._pending_sessions = None
        self._pending_times = None
        self._pending_events = None
        self.fitted = True
        return self

    def recommend_items(  # type: ignore[override]
        self,
        history: Sequence[Any],
        n: int = 10,
        *,
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recommend top-N next items given a session history."""
        self._check_fitted()
        if history_times is not None and len(history_times) != len(history):
            raise ValueError(f"history_times length ({len(history_times)}) must match history length ({len(history)}).")
        if history_events is not None and len(history_events) != len(history):
            raise ValueError(
                f"history_events length ({len(history_events)}) must match history length ({len(history)})."
            )
        enc_items: list[int] = []
        enc_times: list[float] | None = [] if history_times is not None else None
        enc_events: list[int] | None = [] if history_events is not None else None
        for idx, it in enumerate(history):
            item_idx = self._item_map.get(it)
            if item_idx is None:
                continue
            enc_items.append(item_idx)
            if enc_times is not None and history_times is not None:
                enc_times.append(float(history_times[idx]))
            if enc_events is not None and history_events is not None:
                enc_events.append(self._event_map.get(history_events[idx], 0))
        ids, scores = self._rust_model.recommend_items(
            enc_items,
            n,
            history_times=enc_times,
            history_events=enc_events,
            exclude_seen=exclude_seen,
        )
        labels = np.array([self._rev_item_map[int(i)] for i in ids])
        return labels, np.asarray(scores, dtype=np.float32)

    def recommend_batch(
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        exclude_seen: bool = True,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N items for a batch of histories in parallel Rust."""
        self._check_fitted()
        enc = [[self._item_map[it] for it in h if it in self._item_map] for h in histories]
        ids, scores = self._rust_model.recommend_batch(enc, n, exclude_seen=exclude_seen)
        out_items: list[list[Any]] = []
        out_scores: list[np.ndarray] = []
        for row_ids, row_sc in zip(ids, scores, strict=False):
            valid = row_ids >= 0
            out_items.append([self._rev_item_map[int(i)] for i in row_ids[valid]])
            out_scores.append(row_sc[valid])
        return out_items, np.array(out_scores, dtype=object) if len({len(s) for s in out_scores}) > 1 else np.asarray(
            out_scores, dtype=np.float32
        )

    def recommend_table(  # type: ignore[override]
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        exclude_seen: bool = True,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`."""
        from .. import _rusket as _rust  # type: ignore[attr-defined]

        items_batch, scores_batch = self.recommend_batch(histories, n=n, exclude_seen=exclude_seen)
        out_users: list[str] = []
        out_items: list[str] = []
        out_scores: list[float] = []
        for idx, (row_items, row_scores) in enumerate(zip(items_batch, scores_batch, strict=False)):
            u_str = str(users[idx]) if users is not None else str(idx)
            for it, sc in zip(row_items, row_scores, strict=False):
                out_users.append(u_str)
                out_items.append(str(it))
                out_scores.append(float(sc))
        return _rust.make_recommendations_table(out_users, out_items, out_scores)

    def similar_items(self, item_id: Any, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Return top-N co-visited neighbor items for ``item_id``."""
        self._check_fitted()
        if item_id not in self._item_map:
            return np.array([]), np.array([], dtype=np.float32)
        ids, scores = self._rust_model.similar_items(self._item_map[item_id], n)
        return np.array([self._rev_item_map[int(i)] for i in ids]), np.asarray(scores, dtype=np.float32)

    def _restore_lookup_maps(self) -> None:
        if self._rev_item_map:
            self._item_map = {it: idx for idx, it in enumerate(self._rev_item_map)}
            self._item_labels = list(self._rev_item_map)
            self.item_names = list(self._rev_item_map)
        if self._event_labels:
            self._event_map = {e: idx for idx, e in enumerate(self._event_labels)}

    def _check_fitted(self) -> None:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
