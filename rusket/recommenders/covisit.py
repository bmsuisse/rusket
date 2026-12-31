"""CoVisitation — Multi-event, time-decayed, popularity-debiased sparse recommender."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

from ..model import SequentialRecommender
from .graph_prior import ScoreExplanation, SparsePrior, _build_active_mask, _score_explanation_from_rust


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
        self._check_fitted()
        if prior.n_items != self._n_items:
            raise ValueError(f"prior.n_items ({prior.n_items}) must match model n_items ({self._n_items}).")
        prior_inner = getattr(prior, "_inner", prior)
        self._rust_model.blend_prior(
            prior_inner,
            weight=float(weight),
            top_k=top_k,
            preserve_empty_prior_rows=bool(preserve_empty_prior_rows),
            row_norm=row_norm,
        )
        self._prior = prior
        self._prior_weight = float(weight)
        return self

    def recommend_items(  # type: ignore[override]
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

        self._check_fitted()
        enc_items, enc_times, enc_events = self._encode_history(history, history_times, history_events)
        active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.recommend_items(
            enc_items,
            n,
            history_times=enc_times,
            history_events=enc_events,
            exclude_seen=exclude_seen,
            active_mask=active_mask,
        )
        labels = np.array([self._rev_item_map[int(i)] for i in ids])
        return labels, np.asarray(scores, dtype=np.float32)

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

        from .._rusket import recommend_from_items_csr  # type: ignore[attr-defined]

        self._check_fitted()
        if weights is not None and len(weights) != len(items):
            raise ValueError(f"weights length ({len(weights)}) must match items length ({len(items)}).")
        enc_items: list[int] = []
        enc_weights: list[float] | None = [] if weights is not None else None
        for idx, it in enumerate(items):
            item_idx = self._item_map.get(it)
            if item_idx is None:
                continue
            enc_items.append(item_idx)
            if enc_weights is not None and weights is not None:
                enc_weights.append(float(weights[idx]))
        if not enc_items or n == 0:
            return np.array([]), np.array([], dtype=np.float32)

        indptr, indices, data, n_items = self._rust_model.csr()
        hist_indices = np.ascontiguousarray(enc_items, dtype=np.int32)
        hist_weights = np.ascontiguousarray(enc_weights, dtype=np.float32) if enc_weights is not None else None
        active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = recommend_from_items_csr(
            indptr,
            indices,
            data,
            int(n_items),
            hist_indices,
            hist_weights,
            int(n),
            exclude_seen=exclude_seen,
            active_mask=active_mask,
            positive_only=positive_only,
        )
        labels = np.array([self._rev_item_map[int(i)] for i in ids])
        return labels, np.asarray(scores, dtype=np.float32)

    def recommend_batch(
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        exclude_seen: bool = True,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[list[list[Any]], np.ndarray]:
        """Recommend top-N items for a batch of histories in parallel Rust."""
        self._check_fitted()
        enc = [[self._item_map[it] for it in h if it in self._item_map] for h in histories]
        active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.recommend_batch(enc, n, exclude_seen=exclude_seen, active_mask=active_mask)
        return self._unpack_batch_pairs(ids, scores)

    def recommend_table(  # type: ignore[override]
        self,
        histories: Sequence[Sequence[Any]],
        n: int = 10,
        *,
        users: Sequence[Any] | None = None,
        exclude_seen: bool = True,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> Any:
        """Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`."""
        from .. import _rusket as _rust  # type: ignore[attr-defined]

        items_batch, scores_batch = self.recommend_batch(
            histories,
            n=n,
            exclude_seen=exclude_seen,
            active_items=active_items,
        )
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

    def similar_items(
        self,
        item_id: Any,
        n: int = 5,
        *,
        active_items: Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return top-N co-visited neighbor items for ``item_id``."""
        import numpy as np

        self._check_fitted()
        if item_id not in self._item_map:
            return np.array([]), np.array([], dtype=np.float32)
        active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
        ids, scores = self._rust_model.similar_items(self._item_map[item_id], n, active_mask=active_mask)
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

        self._check_fitted()
        n_queries = len(item_ids)
        if n_queries == 0:
            return [], np.empty((0, 0), dtype=np.float32)

        known_positions: list[int] = []
        known_enc: list[int] = []
        for pos, it in enumerate(item_ids):
            item_idx = self._item_map.get(it)
            if item_idx is not None:
                known_positions.append(pos)
                known_enc.append(item_idx)

        out_items: list[list[Any]] = [[] for _ in range(n_queries)]
        out_scores: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n_queries)]
        if known_enc:
            active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
            ids, scores = self._rust_model.similar_items_batch(known_enc, n, active_mask=active_mask)
            known_items, known_scores = self._unpack_batch_pairs(ids, scores)
            for pos, row_items, row_scores in zip(known_positions, known_items, known_scores, strict=False):
                out_items[pos] = row_items
                out_scores[pos] = np.asarray(row_scores, dtype=np.float32)

        packed = (
            np.array(out_scores, dtype=object)
            if len({len(s) for s in out_scores}) > 1
            else np.asarray(out_scores, dtype=np.float32)
        )
        return out_items, packed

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

        self._check_fitted()
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")
        pd = import_optional_dependency("pandas")
        active_mask = _build_active_mask(active_items, self._item_map, self._n_items)
        all_items = np.arange(self._n_items, dtype=np.int32)
        if n == 0 or self._n_items == 0:
            return pd.DataFrame(
                {
                    "item_id": np.empty(0, dtype=object if include_labels else np.int32),
                    "neighbor_id": np.empty(0, dtype=object if include_labels else np.int32),
                    "score": np.empty(0, dtype=np.float32),
                }
            )
        ids, scores = self._rust_model.similar_items_batch(list(range(self._n_items)), n, active_mask=active_mask)
        ids_arr = np.asarray(ids, dtype=np.int32)
        scores_arr = np.asarray(scores, dtype=np.float32)
        valid_mask = ids_arr >= 0
        src_col = np.repeat(all_items, n)[valid_mask.ravel()]
        dst_col = ids_arr[valid_mask]
        score_col = scores_arr[valid_mask].astype(np.float32, copy=False)
        if include_labels and self._rev_item_map:
            labels_arr = np.asarray(self._rev_item_map, dtype=object)
            item_out: Any = labels_arr[src_col]
            nbr_out: Any = labels_arr[dst_col]
        else:
            item_out = src_col.astype(np.int32, copy=False)
            nbr_out = dst_col.astype(np.int32, copy=False)
        return pd.DataFrame({"item_id": item_out, "neighbor_id": nbr_out, "score": score_col})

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

        self._check_fitted()
        enc_items, enc_times, enc_events = self._encode_history(history, history_times, history_events)
        n_cands = len(candidate_ids)
        if n_cands == 0:
            return np.empty(0, dtype=np.float32)
        out = np.zeros(n_cands, dtype=np.float32)
        known_positions: list[int] = []
        known_enc: list[int] = []
        for pos, cand in enumerate(candidate_ids):
            item_idx = self._item_map.get(cand)
            if item_idx is not None:
                known_positions.append(pos)
                known_enc.append(item_idx)
        if not known_enc or not enc_items:
            return out
        scores = np.asarray(
            self._rust_model.score_candidates(
                enc_items,
                known_enc,
                history_times=enc_times,
                history_events=enc_events,
            ),
            dtype=np.float32,
        )
        out[np.asarray(known_positions, dtype=np.int64)] = scores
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

        if n is not None and n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        scores = self.score_candidates(
            history,
            candidate_ids,
            history_times=history_times,
            history_events=history_events,
        )
        if scores.size == 0 or n == 0:
            return np.array([]), np.array([], dtype=np.float32)
        finite_indices = [i for i, s in enumerate(scores) if np.isfinite(s)]
        if not finite_indices:
            return np.array([]), np.array([], dtype=np.float32)
        finite_indices.sort(key=lambda i: (-float(scores[i]), str(candidate_ids[i])))
        if n is not None:
            finite_indices = finite_indices[:n]
        order = np.asarray(finite_indices, dtype=np.int64)
        ranked_labels = np.array([candidate_ids[i] for i in finite_indices])
        return ranked_labels, scores[order]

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
        self._check_fitted()
        enc_items, enc_times, enc_events = self._encode_history(history, history_times, history_events)
        target_idx = self._item_map.get(item_id)
        if target_idx is None:
            return ScoreExplanation(
                item_id=-1,
                item_label=item_id,
                total_score=0.0,
                bias=0.0,
                residual=0.0,
                contributions=(),
            )
        prior = getattr(self, "_prior", None)
        prior_inner = getattr(prior, "_inner", prior) if prior is not None else None
        raw = self._rust_model.explain_score(
            enc_items,
            target_idx,
            top_k=int(top_k),
            history_times=enc_times,
            history_events=enc_events,
            prior=prior_inner,
            sort_by_abs=bool(sort_by_abs),
        )
        return _score_explanation_from_rust(raw, target_idx, item_labels=self._rev_item_map)

    def _encode_history(
        self,
        history: Sequence[Any],
        history_times: Sequence[float] | None = None,
        history_events: Sequence[Any] | None = None,
    ) -> tuple[list[int], list[float] | None, list[int] | None]:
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
        return enc_items, enc_times, enc_events

    def _unpack_batch_pairs(self, ids: np.ndarray, scores: np.ndarray) -> tuple[list[list[Any]], np.ndarray]:
        import numpy as np

        out_items: list[list[Any]] = []
        out_scores: list[np.ndarray] = []
        for row_ids, row_sc in zip(ids, scores, strict=False):
            valid = row_ids >= 0
            out_items.append([self._rev_item_map[int(i)] for i in row_ids[valid]])
            out_scores.append(row_sc[valid])
        packed = (
            np.array(out_scores, dtype=object)
            if len({len(s) for s in out_scores}) > 1
            else np.asarray(out_scores, dtype=np.float32)
        )
        return out_items, packed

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
