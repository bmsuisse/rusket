"""CoVisitation — Multi-event, time-decayed, popularity-debiased sparse recommender."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from ..model import SequentialRecommender
from ._linear_graph_ops import ensure_nonneg_int
from .graph_prior import ScoreExplanation, SparsePrior, _build_active_mask, _score_explanation_from_rust


def _pack_score_rows(rows: list[np.ndarray]) -> np.ndarray:
    import numpy as np

    if len({len(r) for r in rows}) > 1:
        return np.array(rows, dtype=object)
    return np.asarray(rows, dtype=np.float32)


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
        self._prior: SparsePrior | None = None
        self._prior_weight: float | None = None
        self._n_items: int = 0
        self.fitted: bool = False

    def __repr__(self) -> str:
        return (
            f"CoVisitation(time_decay={self.time_decay!r}, top_k_neighbors={self.top_k_neighbors}, "
            f"alpha={self.alpha}, beta={self.beta})"
        )

    def _require_ready(self) -> None:
        if not self.fitted or self._rust_model is None:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")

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
        from .._internal._dependencies import import_optional_dependency
        from .._internal._type_utils import series_to_epoch_seconds, to_python_scalar

        txn_col_opt = transaction_col if transaction_col is not None else kwargs.pop("user_col", None)
        if transaction_col is not None:
            kwargs.pop("user_col", None)

        frame = to_dataframe(data)
        if hasattr(frame, "to_pandas") and not hasattr(frame, "iloc"):
            frame = frame.to_pandas()

        txn_col = txn_col_opt or str(frame.columns[0])
        it_col = item_col or str(frame.columns[1])
        order_cols = [txn_col, timestamp_col] if timestamp_col is not None else [txn_col]
        frame = frame.sort_values(order_cols, kind="stable")

        epoch_ts: Any = None
        if timestamp_col is not None:
            pd = import_optional_dependency("pandas")
            if pd.api.types.is_datetime64_any_dtype(frame[timestamp_col].dtype):
                epoch_ts = series_to_epoch_seconds(frame[timestamp_col])

        sessions: list[list[Any]] = []
        times: list[list[float]] | None = [] if timestamp_col is not None else None
        events: list[list[Any]] | None = [] if event_col is not None else None
        pos = 0
        for _, grp in frame.groupby(txn_col, sort=False):
            glen = len(grp)
            sessions.append([to_python_scalar(v) for v in grp[it_col].tolist()])
            if times is not None and timestamp_col is not None:
                if epoch_ts is not None:
                    times.append([float(v) for v in epoch_ts[pos : pos + glen]])
                else:
                    times.append(grp[timestamp_col].astype("float64").tolist())
            if events is not None and event_col is not None:
                events.append([to_python_scalar(v) for v in grp[event_col].tolist()])
            pos += glen

        inst = cls(verbose=verbose, **kwargs)
        inst._pending_sessions = sessions
        inst._pending_times = times
        inst._pending_events = events
        return inst

    def fit(
        self,
        sessions: Sequence[Sequence[Any]] | None = None,
        *,
        session_times: Sequence[Sequence[float]] | None = None,
        session_events: Sequence[Sequence[Any]] | None = None,
    ) -> CoVisitation:
        """Fit the sparse top-K Co-Visitation index in parallel Rust."""
        from .._rusket import covisit_fit_model

        if self.fitted:
            raise RuntimeError("Model is already fitted.")

        if sessions is None:
            if self._pending_sessions is None:
                raise ValueError("No sessions provided. Pass sessions or call from_transactions() first.")
            raw_s = self._pending_sessions
            raw_t = session_times if session_times is not None else self._pending_times
            raw_e = session_events if session_events is not None else self._pending_events
        else:
            raw_s = [list(s) for s in sessions]
            raw_t = [list(t) for t in session_times] if session_times is not None else None
            raw_e = [list(e) for e in session_events] if session_events is not None else None

        vocab = sorted({it for s in raw_s for it in s}, key=str)
        if not vocab:
            raise ValueError("Cannot fit CoVisitation on empty sessions.")

        self._rev_item_map = vocab
        self._item_map = {it: i for i, it in enumerate(vocab)}
        self._item_labels = list(vocab)
        self.item_names = list(vocab)
        self._n_items = len(vocab)

        enc_s = [[self._item_map[it] for it in s] for s in raw_s]
        enc_t = [[float(t) for t in ts] for ts in raw_t] if raw_t is not None else None
        enc_e: list[list[int]] | None = None
        enc_w: list[tuple[int, int, float]] | None = None
        if raw_e is not None:
            ev_vocab = sorted({ev for row in raw_e for ev in row}, key=str)
            self._event_labels = ev_vocab
            self._event_map = {ev: i for i, ev in enumerate(ev_vocab)}
            enc_e = [[self._event_map[ev] for ev in row] for row in raw_e]
            if self.event_weights:
                enc_w = [
                    (self._event_map[a], self._event_map[b], float(w))
                    for (a, b), w in self.event_weights.items()
                    if a in self._event_map and b in self._event_map
                ]

        self._rust_model = covisit_fit_model(
            enc_s,
            self._n_items,
            session_times=enc_t,
            session_events=enc_e,
            max_time_gap=self.max_time_gap,
            time_decay=self.time_decay,
            time_decay_tau=self.time_decay_tau,
            recency_half_life=self.recency_half_life,
            alpha=self.alpha,
            beta=self.beta,
            top_k_neighbors=self.top_k_neighbors,
            max_session_len=self.max_session_len,
            symmetric=self.symmetric,
            event_weights=enc_w,
        )
        self._pending_sessions = None
        self._pending_times = None
        self._pending_events = None
        self.fitted = True
        return self

    def apply_prior(
        self,
        prior: SparsePrior,
        weight: float = 0.2,
        row_norm: str | None = None,
        *,
        top_k: int | None = None,
        preserve_empty_prior_rows: bool = True,
    ) -> CoVisitation:
        """Blend a directed :class:`SparsePrior` into this fitted model in place.

        Parameters
        ----------
        prior : SparsePrior
            Directed sparse prior graph aligned with this model's item universe.
        weight : float, default=0.2
            Blending coefficient in ``[0.0, 1.0]`` assigned to ``prior``.
        row_norm : {"none", "l1", "l2"} | None, default=None
            Optional assertion validated against ``prior.row_norm``. When ``None``,
            the normalization baked into ``prior`` is used directly.
        top_k : int | None, default=None
            Optional per-row neighbor cap after blending.
        preserve_empty_prior_rows : bool, default=True
            If ``True``, keep CF rows unscaled where the prior has no outgoing edges.

        Returns
        -------
        CoVisitation
            ``self`` with the blended sparse matrix installed.
        """
        self._require_ready()
        if prior.n_items != self._n_items:
            raise ValueError(f"prior.n_items ({prior.n_items}) must match model n_items ({self._n_items}).")
        self._rust_model.blend_prior(
            getattr(prior, "_inner", prior),
            weight=float(weight),
            top_k=top_k,
            preserve_empty_prior_rows=bool(preserve_empty_prior_rows),
            row_norm=row_norm,
        )
        self._prior = prior
        self._prior_weight = float(weight)
        return self

    def _encode_history(
        self,
        history: Sequence[Any],
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
    ) -> tuple[list[int], list[float] | None, list[int] | None]:
        n_hist = len(history)
        if history_times is not None and len(history_times) != n_hist:
            raise ValueError(f"history_times length ({len(history_times)}) != history length ({n_hist}).")
        if history_events is not None and len(history_events) != n_hist:
            raise ValueError(f"history_events length ({len(history_events)}) != history length ({n_hist}).")

        items_out: list[int] = []
        times_out: list[float] | None = [] if history_times is not None else None
        events_out: list[int] | None = [] if history_events is not None else None
        for i, lbl in enumerate(history):
            idx = self._item_map.get(lbl)
            if idx is None:
                continue
            items_out.append(idx)
            if times_out is not None and history_times is not None:
                times_out.append(float(history_times[i]))
            if events_out is not None and history_events is not None:
                events_out.append(self._event_map.get(history_events[i], 0))
        return items_out, times_out, events_out

    def _unpack_rows(self, ids: np.ndarray, scores: np.ndarray) -> tuple[list[list[Any]], np.ndarray]:
        items_list: list[list[Any]] = []
        score_rows: list[np.ndarray] = []
        for r_ids, r_sc in zip(ids, scores, strict=False):
            keep = r_ids >= 0
            items_list.append([self._rev_item_map[int(i)] for i in r_ids[keep]])
            score_rows.append(r_sc[keep])
        return items_list, _pack_score_rows(score_rows)

    def recommend_items(
        self,
        history: Sequence[Any],
        n: int = 10,
        *,
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
        exclude_seen: bool = True,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recommend top-N next items given a session history.

        Parameters
        ----------
        history : Sequence[Any]
            Ordered session item labels.
        n : int, default=10
            Number of items to recommend.
        history_times : Sequence[float] | None, default=None
            Optional timestamps aligned with ``history``.
        history_events : Sequence[Any] | None, default=None
            Optional event labels aligned with ``history``.
        exclude_seen : bool, default=True
            Exclude items present in ``history`` from recommendations.
        active_items : Sequence[Any] | set[Any] | frozenset[Any] | numpy.ndarray | None, default=None
            Optional allowlist of eligible item labels or boolean mask of length ``n_items``.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            ``(items, scores)`` arrays sorted by descending score.
        """
        import numpy as np

        self._require_ready()
        enc_i, enc_t, enc_e = self._encode_history(history, history_times, history_events)
        mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.recommend_items(
            enc_i,
            n,
            history_times=enc_t,
            history_events=enc_e,
            exclude_seen=exclude_seen,
            active_mask=mask,
        )
        return np.array([self._rev_item_map[int(i)] for i in ids]), np.asarray(scores, dtype=np.float32)

    def recommend_from_items(
        self,
        items: Sequence[Any],
        n: int = 10,
        exclude_seen: bool = True,
        *,
        weights: Sequence[float] | None = None,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
        positive_only: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recommend top-N completion items from an unordered or weighted item basket.

        Parameters
        ----------
        items : Sequence[Any]
            Basket item labels. Unknown items are skipped.
        n : int, default=10
            Maximum number of items to return.
        exclude_seen : bool, default=True
            Exclude basket items from recommendations.
        weights : Sequence[float] | None, default=None
            Optional weights aligned with ``items``. When omitted, duplicate items are
            deduplicated with unit weight; when supplied, duplicate weights are summed.
        active_items : Sequence[Any] | set[Any] | frozenset[Any] | numpy.ndarray | None, default=None
            Optional allowlist of eligible item labels or boolean mask of length ``n_items``.
        positive_only : bool, default=True
            When ``True``, return only strictly positive scores.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            ``(items, scores)`` arrays sorted by descending score.
        """
        import numpy as np

        from .._rusket import recommend_from_items_csr

        self._require_ready()
        if weights is not None and len(weights) != len(items):
            raise ValueError(f"weights length ({len(weights)}) != items length ({len(items)}).")

        enc_i: list[int] = []
        enc_w: list[float] | None = [] if weights is not None else None
        for pos, lbl in enumerate(items):
            idx = self._item_map.get(lbl)
            if idx is None:
                continue
            enc_i.append(idx)
            if enc_w is not None and weights is not None:
                enc_w.append(float(weights[pos]))

        if not enc_i or n == 0:
            return np.array([]), np.empty(0, dtype=np.float32)

        ip, ix, dt, n_items = self._rust_model.csr()
        mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = recommend_from_items_csr(
            ip,
            ix,
            dt,
            int(n_items),
            np.ascontiguousarray(enc_i, dtype=np.int32),
            np.ascontiguousarray(enc_w, dtype=np.float32) if enc_w is not None else None,
            int(n),
            exclude_seen=exclude_seen,
            active_mask=mask,
            positive_only=positive_only,
        )
        return np.array([self._rev_item_map[int(i)] for i in ids]), np.asarray(scores, dtype=np.float32)

    def recommend_batch(
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N items for a batch of histories in parallel Rust."""
        self._require_ready()
        encoded = [[self._item_map[it] for it in h if it in self._item_map] for h in histories]
        mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.recommend_batch(encoded, n, exclude_seen=exclude_seen, active_mask=mask)
        return self._unpack_rows(ids, scores)

    def recommend_table(
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        exclude_seen: bool = True,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`."""
        from .. import _rusket as _rust

        items_rows, scores_rows = self.recommend_batch(
            histories,
            n=n,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
        u_col: list[str] = []
        i_col: list[str] = []
        s_col: list[float] = []
        for r, (r_items, r_scores) in enumerate(zip(items_rows, scores_rows, strict=False)):
            u_lbl = str(users[r]) if users is not None else str(r)
            for it, sc in zip(r_items, r_scores, strict=False):
                u_col.append(u_lbl)
                i_col.append(str(it))
                s_col.append(float(sc))
        return _rust.make_recommendations_table(u_col, i_col, s_col)

    def similar_items(
        self,
        item_id: Any,
        n: int = 5,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-N co-visited neighbor items for ``item_id``."""
        import numpy as np

        self._require_ready()
        idx = self._item_map.get(item_id)
        if idx is None:
            return np.array([]), np.empty(0, dtype=np.float32)
        mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.similar_items(idx, n, active_mask=mask)
        return np.array([self._rev_item_map[int(i)] for i in ids]), np.asarray(scores, dtype=np.float32)

    def similar_items_batch(
        self,
        item_ids: Sequence[Any],
        n: int = 5,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Return top-N co-visited neighbors for a batch of items.

        Parameters
        ----------
        item_ids : Sequence[Any]
            Query item labels. Unknown labels produce empty rows.
        n : int, default=5
            Maximum neighbors per query item.
        active_items : Sequence[Any] | set[Any] | frozenset[Any] | numpy.ndarray | None, default=None
            Optional allowlist of eligible item labels or boolean mask of length ``n_items``.

        Returns
        -------
        tuple[list[list[Any]], numpy.ndarray]
            ``(neighbor_lists, scores)`` aligned with ``item_ids``.
        """
        import numpy as np

        self._require_ready()
        n_q = len(item_ids)
        if n_q == 0:
            return [], np.empty((0, 0), dtype=np.float32)

        hits = [(pos, self._item_map[lbl]) for pos, lbl in enumerate(item_ids) if lbl in self._item_map]
        out_items: list[list[Any]] = [[] for _ in range(n_q)]
        out_scores: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n_q)]
        if hits:
            mask = _build_active_mask(active_items, self._item_map, self._n_items)
            ids, scores = self._rust_model.similar_items_batch([idx for _, idx in hits], n, active_mask=mask)
            k_items, k_scores = self._unpack_rows(ids, scores)
            for (pos, _), r_items, r_scores in zip(hits, k_items, k_scores, strict=False):
                out_items[pos] = r_items
                out_scores[pos] = np.asarray(r_scores, dtype=np.float32)
        return out_items, _pack_score_rows(out_scores)

    def export_neighbors(
        self,
        n: int = 10,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
        include_labels: bool = True,
    ) -> Any:
        """Export the top-N neighbors for every item as a pandas DataFrame.

        Parameters
        ----------
        n : int, default=10
            Maximum number of neighbors exported per item.
        active_items : Sequence[Any] | set[Any] | frozenset[Any] | numpy.ndarray | None, default=None
            Optional allowlist of eligible item labels or boolean mask of length ``n_items``.
        include_labels : bool, default=True
            Map integer indices through the fitted item vocabulary when ``True``.

        Returns
        -------
        pandas.DataFrame
            DataFrame with columns ``["item_id", "neighbor_id", "score"]``.
        """
        import numpy as np

        from .._internal._dependencies import import_optional_dependency

        self._require_ready()
        k = ensure_nonneg_int(n, "n")
        pd = import_optional_dependency("pandas")
        mask = _build_active_mask(active_items, self._item_map, self._n_items)
        if k == 0 or self._n_items == 0:
            id_dtype = object if include_labels else np.int32
            return pd.DataFrame(
                {
                    "item_id": np.empty(0, dtype=id_dtype),
                    "neighbor_id": np.empty(0, dtype=id_dtype),
                    "score": np.empty(0, dtype=np.float32),
                }
            )

        ids_raw, scores_raw = self._rust_model.similar_items_batch(list(range(self._n_items)), k, active_mask=mask)
        ids_mat = np.asarray(ids_raw, dtype=np.int32)
        sc_mat = np.asarray(scores_raw, dtype=np.float32)
        keep = ids_mat >= 0
        src = np.repeat(np.arange(self._n_items, dtype=np.int32), k)[keep.ravel()]
        dst = ids_mat[keep]
        vals = sc_mat[keep].astype(np.float32, copy=False)
        if include_labels and self._rev_item_map:
            lbls = np.asarray(self._rev_item_map, dtype=object)
            return pd.DataFrame({"item_id": lbls[src], "neighbor_id": lbls[dst], "score": vals})
        return pd.DataFrame({"item_id": src, "neighbor_id": dst, "score": vals})

    def score_candidates(
        self,
        history: Sequence[Any],
        candidate_ids: Sequence[Any],
        *,
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
    ) -> np.ndarray:
        """Score an explicit sequence of candidate item labels for a session history.

        Parameters
        ----------
        history : Sequence[Any]
            Ordered session item labels.
        candidate_ids : Sequence[Any]
            Candidate item labels to score. Unknown items receive score ``0.0``.
        history_times : Sequence[float] | None, default=None
            Optional timestamps aligned with ``history``.
        history_events : Sequence[Any] | None, default=None
            Optional event labels aligned with ``history``.

        Returns
        -------
        numpy.ndarray
            1-D ``float32`` array aligned with ``candidate_ids``.
        """
        import numpy as np

        self._require_ready()
        enc_i, enc_t, enc_e = self._encode_history(history, history_times, history_events)
        n_c = len(candidate_ids)
        if n_c == 0:
            return np.empty(0, dtype=np.float32)

        out = np.zeros(n_c, dtype=np.float32)
        hits = [(pos, self._item_map[c]) for pos, c in enumerate(candidate_ids) if c in self._item_map]
        if not hits or not enc_i:
            return out
        scored = np.asarray(
            self._rust_model.score_candidates(
                enc_i,
                [idx for _, idx in hits],
                history_times=enc_t,
                history_events=enc_e,
            ),
            dtype=np.float32,
        )
        out[np.asarray([pos for pos, _ in hits], dtype=np.int64)] = scored
        return out

    def rank_candidates(
        self,
        history: Sequence[Any],
        candidate_ids: Sequence[Any],
        *,
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
        n: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rank an explicit sequence of candidate items by descending co-visitation score.

        Parameters
        ----------
        history : Sequence[Any]
            Ordered session item labels.
        candidate_ids : Sequence[Any]
            Candidate item labels to score and rank.
        history_times : Sequence[float] | None, default=None
            Optional timestamps aligned with ``history``.
        history_events : Sequence[Any] | None, default=None
            Optional event labels aligned with ``history``.
        n : int | None, default=None
            Optional cap on returned candidates.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            ``(ranked_items, ranked_scores)`` sorted by descending score (stable tie breaking).
        """
        import numpy as np

        limit = ensure_nonneg_int(n, "n", negative_msg=f"n must be >= 0, got {n}.") if n is not None else None
        scores = self.score_candidates(
            history,
            candidate_ids,
            history_times=history_times,
            history_events=history_events,
        )
        if scores.size == 0 or limit == 0:
            return np.array([]), np.empty(0, dtype=np.float32)

        finite = [i for i, sc in enumerate(scores) if np.isfinite(sc)]
        if not finite:
            return np.array([]), np.empty(0, dtype=np.float32)
        finite.sort(key=lambda i: (-float(scores[i]), str(candidate_ids[i])))
        if limit is not None:
            finite = finite[:limit]
        return np.array([candidate_ids[i] for i in finite]), scores[np.asarray(finite, dtype=np.int64)]

    def explain(
        self,
        history: Sequence[Any],
        item_id: Any,
        *,
        top_k: int = 5,
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
        sort_by_abs: bool = True,
    ) -> ScoreExplanation:
        """Explain the predicted score for ``item_id`` given ``history``.

        When :meth:`apply_prior` has been called, relation provenance from the attached
        :class:`SparsePrior` is automatically populated on each contribution.

        Parameters
        ----------
        history : Sequence[Any]
            Ordered session item labels.
        item_id : Any
            Target item label to explain.
        top_k : int, default=5
            Maximum number of contributing history items returned.
        history_times : Sequence[float] | None, default=None
            Optional timestamps aligned with ``history``.
        history_events : Sequence[Any] | None, default=None
            Optional event labels aligned with ``history``.
        sort_by_abs : bool, default=True
            Sort contributions by descending absolute value when ``True``, else signed value.

        Returns
        -------
        ScoreExplanation
            Exact additive score attribution with ``.to_dict()`` JSON serialization.
        """
        self._require_ready()
        enc_i, enc_t, enc_e = self._encode_history(history, history_times, history_events)
        target = self._item_map.get(item_id)
        if target is None:
            return ScoreExplanation(
                item_id=-1,
                item_label=item_id,
                total_score=0.0,
                bias=0.0,
                residual=0.0,
                contributions=(),
            )
        prior_inner = getattr(self._prior, "_inner", self._prior) if self._prior is not None else None
        raw = self._rust_model.explain_score(
            enc_i,
            target,
            top_k=int(top_k),
            history_times=enc_t,
            history_events=enc_e,
            prior=prior_inner,
            sort_by_abs=bool(sort_by_abs),
        )
        return _score_explanation_from_rust(raw, target, item_labels=self._rev_item_map)

    def _restore_lookup_maps(self) -> None:
        if self._rev_item_map:
            self._item_map = {it: i for i, it in enumerate(self._rev_item_map)}
            self._item_labels = list(self._rev_item_map)
            self.item_names = list(self._rev_item_map)
        if self._event_labels:
            self._event_map = {ev: i for i, ev in enumerate(self._event_labels)}
