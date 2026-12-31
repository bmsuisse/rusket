"""Hybrid Meilisearch retriever supporting filter-safe reranking and RRF fusion."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .meilisearch import (
    _DEFAULT_SEMANTIC_ID_FIELD,
    _DEFAULT_TIMEOUT_MS,
    _coerce_finite_matrix,
    _coerce_finite_vector_1d,
    _coerce_ids,
    _is_real_array,
    _prepare_dual_cf_vectors,
    _sync_docs_and_settings,
)

if TYPE_CHECKING:
    import numpy as np


def _safe_factor_attr(obj: Any, attr: str) -> Any:
    if obj is None:
        return None
    try:
        return getattr(obj, attr, None)
    except (AttributeError, NotImplementedError):
        return None


def _extract_hits(response: Any) -> list[dict[str, Any]]:
    raw = response.get("hits", ()) if isinstance(response, Mapping) else getattr(response, "hits", ())
    return [dict(h) for h in raw] if raw is not None else []


def _stable_rank_desc(positions: Sequence[int], scores: Sequence[float]) -> list[int]:
    indexed = [
        (float(s) if math.isfinite(float(s)) else float("-inf"), idx, pos)
        for idx, (pos, s) in enumerate(zip(positions, scores, strict=True))
    ]
    indexed.sort(key=lambda item: (-item[0], item[1]))
    return [pos for _, _, pos in indexed]


def _make_search_leg(
    index_name: str,
    query: str,
    limit: int,
    *,
    filter_expr: str | list[Any] | None = None,
    vector: list[float] | None = None,
    embedder: str | None = None,
    semantic_ratio: float | None = None,
) -> dict[str, Any]:
    leg: dict[str, Any] = {"indexUid": index_name, "q": query, "limit": limit}
    if filter_expr is not None:
        leg["filter"] = filter_expr
    if vector is not None and embedder is not None:
        leg["vector"] = vector
        hybrid: dict[str, Any] = {"embedder": embedder}
        if semantic_ratio is not None:
            hybrid["semanticRatio"] = semantic_ratio
        leg["hybrid"] = hybrid
    return leg


class MeilisearchRetriever:
    """Coordinate non-destructive model syncing and hybrid Meilisearch retrieval.

    Parameters
    ----------
    client : Any
        Initialized Meilisearch client.
    index_name : str
        Target Meilisearch index UID.
    model : Any | None, default=None
        Fitted ``rusket`` recommender model.
    id_to_item_idx : Mapping[str, int] | None, default=None
        Optional mapping from document IDs to 0-based model item indices.
    item_idx_to_id : Sequence[Any] | Mapping[int, Any] | None, default=None
        Optional inverse mapping from item indices to document IDs.
    primary_key : str, default="id"
        Index primary key field name.
    text_embedder : str | None, default=None
        Optional semantic text embedder name.
    cf_mips_embedder, cf_cos_embedder : str
        Embedder names for MIPS-to-Cosine retrieval and ``/similar``.
    rrf_k : float, default=60.0
        Reciprocal Rank Fusion smoothing constant.
    timeout_ms : int, default=30_000
        Task wait timeout in milliseconds for ``sync_model``.
    """

    def __init__(
        self,
        client: Any,
        index_name: str,
        *,
        model: Any | None = None,
        id_to_item_idx: Mapping[str, int] | None = None,
        item_idx_to_id: Sequence[Any] | Mapping[int, Any] | None = None,
        primary_key: str = "id",
        text_embedder: str | None = None,
        cf_mips_embedder: str = "cf_mips",
        cf_cos_embedder: str = "cf_cos",
        rrf_k: float = 60.0,
        timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k!r}.")
        self.client = client
        self.index_name = index_name
        self.model = model
        self.primary_key = primary_key
        self.text_embedder = text_embedder
        self.cf_mips_embedder = cf_mips_embedder
        self.cf_cos_embedder = cf_cos_embedder
        self.rrf_k = float(rrf_k)
        self.timeout_ms = timeout_ms
        self._has_bias: bool | None = None
        self._max_norm: float | None = None

        self.id_to_item_idx = {str(k): int(v) for k, v in id_to_item_idx.items()} if id_to_item_idx else {}
        if item_idx_to_id is None:
            self.item_idx_to_id: dict[int, Any] = {}
        elif isinstance(item_idx_to_id, Mapping):
            self.item_idx_to_id = {int(k): v for k, v in item_idx_to_id.items()}
        else:
            self.item_idx_to_id = dict(enumerate(item_idx_to_id))

        if not self.item_idx_to_id and self.id_to_item_idx:
            self.item_idx_to_id = {idx: doc_id for doc_id, idx in self.id_to_item_idx.items()}
        if not self.id_to_item_idx and self.item_idx_to_id:
            self.id_to_item_idx = {str(doc_id): idx for idx, doc_id in self.item_idx_to_id.items()}

    def _default_ids(self, ids: Sequence[Any] | np.ndarray | None, n_rows: int) -> list[Any]:
        if ids is None and len(self.item_idx_to_id) == n_rows and all(i in self.item_idx_to_id for i in range(n_rows)):
            ids = [self.item_idx_to_id[i] for i in range(n_rows)]
        return _coerce_ids(n_rows, ids)

    def _register_id_mapping(self, ids_list: list[Any]) -> None:
        self.item_idx_to_id = dict(enumerate(ids_list))
        self.id_to_item_idx = {str(doc_id): idx for idx, doc_id in enumerate(ids_list)}

    def _map_doc_to_idx(self, doc_id: Any) -> int | None:
        if doc_id is None:
            return None
        if self.id_to_item_idx:
            return self.id_to_item_idx.get(str(doc_id))
        if isinstance(doc_id, int) and not isinstance(doc_id, bool):
            return doc_id if doc_id >= 0 else None
        return int(doc_id) if isinstance(doc_id, str) and doc_id.isdigit() else None

    def _resolve_seen_items(self, user_id_or_history: Any) -> tuple[set[int], set[str]]:
        seen_idx: set[int] = set()
        seen_keys: set[str] = set()
        if user_id_or_history is None or isinstance(user_id_or_history, (str, bytes)):
            return seen_idx, seen_keys
        is_1d_arr = (
            hasattr(user_id_or_history, "tolist")
            and isinstance(getattr(user_id_or_history, "ndim", None), int)
            and user_id_or_history.ndim == 1
        )
        if isinstance(user_id_or_history, (Sequence, set, frozenset)) or is_1d_arr:
            for item in user_id_or_history:
                key = str(item)
                seen_keys.add(key)
                if isinstance(item, int) and not isinstance(item, bool):
                    seen_idx.add(item)
                elif key in self.id_to_item_idx:
                    seen_idx.add(self.id_to_item_idx[key])
            return seen_idx, seen_keys
        if isinstance(user_id_or_history, int) and not isinstance(user_id_or_history, bool) and self.model is not None:
            indptr, indices = getattr(self.model, "_fit_indptr", None), getattr(self.model, "_fit_indices", None)
            if (
                indptr is not None
                and indices is not None
                and _is_real_array(indptr, ndim=1)
                and _is_real_array(indices, ndim=1)
                and 0 <= user_id_or_history < len(indptr) - 1
            ):
                for raw_idx in indices[int(indptr[user_id_or_history]) : int(indptr[user_id_or_history + 1])]:
                    idx = int(raw_idx)
                    seen_idx.add(idx)
                    if idx in self.item_idx_to_id:
                        seen_keys.add(str(self.item_idx_to_id[idx]))
        return seen_idx, seen_keys

    def _score_candidates(
        self, candidate_indices: list[int], user_id_or_history: Any | None, user_vector: Any | None
    ) -> list[float] | None:
        import numpy as np

        if not candidate_indices:
            return None
        if user_vector is not None:
            factors = _safe_factor_attr(self.model, "item_factors")
            if factors is None or not _is_real_array(factors, ndim=2):
                raise ValueError("user_vector reranking requires a model with item_factors.")
            u_vec = _coerce_finite_vector_1d(user_vector, "user_vector", expected_len=int(factors.shape[1]))
            idx_arr = np.asarray(candidate_indices, dtype=np.int64)
            scores = np.asarray(factors[idx_arr], dtype=np.float32) @ u_vec
            biases = _safe_factor_attr(self.model, "item_biases")
            if biases is not None and _is_real_array(biases, ndim=1):
                scores = scores + np.asarray(biases, dtype=np.float32)[idx_arr]
            return scores.tolist()
        if user_id_or_history is not None and self.model is not None:
            score_fn = getattr(self.model, "score_candidates", None)
            if callable(score_fn):
                scores = np.asarray(score_fn(user_id_or_history, candidate_indices), dtype=np.float32)
                if scores.ndim != 1 or scores.shape[0] != len(candidate_indices):
                    raise ValueError(
                        f"model.score_candidates returned shape {scores.shape}; expected ({len(candidate_indices)},)."
                    )
                return scores.tolist()
        return None

    def sync_model(
        self,
        model: Any | None = None,
        *,
        ids: Sequence[Any] | np.ndarray | None = None,
        payloads: Sequence[Mapping[str, Any]] | None = None,
        text_vectors: Any | None = None,
        text_embedder: str = "text",
        item_biases: Any | None = None,
        max_norm: float | None = None,
        headroom: float = 1.05,
        semantic_id_tokens: Sequence[Sequence[str]] | None = None,
        filterable_attributes: Sequence[str] | None = None,
        batch_size: int = 1000,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Non-destructively sync model vectors and metadata to Meilisearch.

        Parameters
        ----------
        model : Any | None, default=None
            Optional model to sync (defaults to ``self.model``).
        ids, payloads, filterable_attributes, batch_size, wait
            Optional export controls (always merges via ``update_documents``).
        text_vectors : Any | None, default=None
            Optional 2-D semantic embeddings stored under *text_embedder*.
        text_embedder : str, default="text"
            Embedder name for *text_vectors*.
        item_biases, max_norm, headroom
            Optional MIPS-to-Cosine controls for ``cf_mips``.
        semantic_id_tokens : Sequence[Sequence[str]] | None, default=None
            Optional filterable semantic ID token lists (``"semantic_ids"``).

        Returns
        -------
        dict[str, Any]
            Summary with ``count``, ``embedders``, and optional CF metadata.
        """
        eff_model = self.model if model is None else model
        if model is not None:
            self.model = model
        named_vectors: dict[str, np.ndarray] = {}
        cf_meta: dict[str, Any] = {}
        n_rows: int | None = None

        item_factors = _safe_factor_attr(eff_model, "item_factors")
        if item_factors is not None and _is_real_array(item_factors, ndim=2):
            if self.cf_mips_embedder == self.cf_cos_embedder:
                raise ValueError("cf_mips_embedder and cf_cos_embedder must be distinct.")
            model_biases = _safe_factor_attr(eff_model, "item_biases")
            eff_biases = (
                item_biases
                if item_biases is not None
                else (model_biases if model_biases is not None and _is_real_array(model_biases, ndim=1) else None)
            )
            cf_mips, cf_cos, m_norm, has_bias = _prepare_dual_cf_vectors(
                item_factors, item_biases=eff_biases, max_norm=max_norm, headroom=headroom
            )
            named_vectors[self.cf_mips_embedder], named_vectors[self.cf_cos_embedder] = cf_mips, cf_cos
            self._has_bias, self._max_norm, n_rows = has_bias, m_norm, int(cf_mips.shape[0])
            cf_meta = {
                "max_norm": m_norm,
                "cf_mips_dim": int(cf_mips.shape[1]),
                "cf_cos_dim": int(cf_cos.shape[1]),
                "has_bias": has_bias,
            }

        if text_vectors is not None:
            text_arr = _coerce_finite_matrix(text_vectors, text_embedder)
            named_vectors[text_embedder] = text_arr
            if self.text_embedder is None:
                self.text_embedder = text_embedder
            if n_rows is None:
                n_rows = int(text_arr.shape[0])
            elif int(text_arr.shape[0]) != n_rows:
                raise ValueError(
                    f"Row count mismatch: expected {n_rows} rows for '{text_embedder}', got {text_arr.shape[0]}."
                )

        if not named_vectors and semantic_id_tokens is None:
            raise ValueError(
                "Nothing to sync: model has no 'item_factors' and neither text_vectors nor "
                "semantic_id_tokens were provided."
            )
        if n_rows is None:
            assert semantic_id_tokens is not None
            if isinstance(semantic_id_tokens, (str, bytes)):
                raise TypeError("semantic_id_tokens must be a sequence of token sequences, not a string or bytes.")
            n_rows = len(semantic_id_tokens)

        eff_ids = self._default_ids(ids, n_rows)
        count = _sync_docs_and_settings(
            self.client,
            self.index_name,
            n_rows,
            eff_ids,
            named_vectors=named_vectors or None,
            payloads=payloads,
            batch_size=batch_size,
            recreate=False,
            replace_documents=False,
            primary_key=self.primary_key,
            wait=wait,
            timeout_ms=self.timeout_ms,
            distributions=None,
            filterable_attributes=filterable_attributes,
            semantic_id_tokens=semantic_id_tokens,
            semantic_id_field=_DEFAULT_SEMANTIC_ID_FIELD,
        )
        if ids is not None or not self.id_to_item_idx:
            self._register_id_mapping(eff_ids)
        summary: dict[str, Any] = {"count": count, "embedders": list(named_vectors.keys()), **cf_meta}
        if semantic_id_tokens is not None:
            summary["semantic_id_field"] = _DEFAULT_SEMANTIC_ID_FIELD
        return summary

    def recommend_hybrid(
        self,
        query: str,
        user_id_or_history: Any | None = None,
        *,
        n: int = 10,
        candidate_k: int = 200,
        filter: str | list[Any] | None = None,
        strategy: str = "rerank",
        query_text_vector: Any | None = None,
        user_vector: Any | None = None,
        rrf_weights: Sequence[float] | None = None,
        exclude_seen: bool = True,
        active_items: Sequence[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve hybrid search + CF recommendations fused with RRF.

        Parameters
        ----------
        query : str
            Keyword query string sent to Meilisearch.
        user_id_or_history : Any | None, default=None
            Internal user ID or interaction history list.
        n, candidate_k : int
            Output limit and per-leg candidate pool size.
        filter : str | list[Any] | None, default=None
            Mandatory Meilisearch filter applied to every leg.
        strategy : {"rerank", "multi_search"}, default="rerank"
            ``"rerank"`` scores filtered hits via ``model.score_candidates`` or
            ``user_vector``; ``"multi_search"`` runs independent legs with *filter*.
        query_text_vector, user_vector : Any | None, default=None
            Optional 1-D semantic query vector and raw CF user factor vector.
        rrf_weights : Sequence[float] | None, default=None
            Optional per-leg weights for ``rrf_fuse``.
        exclude_seen : bool, default=True
            Exclude seen items from results.
        active_items : Sequence[Any] | None, default=None
            Optional allow-list of external IDs or internal indices.

        Returns
        -------
        list[dict[str, Any]]
            Ranked list of ``{"id": doc_id, "score": float, "hit": dict}``.
        """
        if n <= 0:
            return []
        if candidate_k <= 0:
            raise ValueError(f"candidate_k must be positive, got {candidate_k!r}.")
        if strategy not in ("rerank", "multi_search"):
            raise ValueError(f"Unknown strategy {strategy!r}. Expected 'rerank' or 'multi_search'.")

        from .alignment import rrf_fuse

        seen_idx, seen_keys = self._resolve_seen_items(user_id_or_history) if exclude_seen else (set(), set())
        active_raw = set(active_items) if active_items is not None else None
        active_keys = {str(x) for x in active_items} if active_items is not None else None
        pos_to_doc_id: list[Any] = []
        pos_to_hit: dict[int, dict[str, Any]] = {}
        doc_key_to_pos: dict[str, int] = {}

        def _collect_leg(hits: Sequence[dict[str, Any]]) -> list[int]:
            ranking: list[int] = []
            seen_in_leg: set[int] = set()
            for hit in hits:
                doc_id = hit.get(self.primary_key)
                if doc_id is None:
                    continue
                key, idx = str(doc_id), self._map_doc_to_idx(doc_id)
                if key in seen_keys or (idx is not None and idx in seen_idx):
                    continue
                if active_raw is not None and active_keys is not None:
                    if doc_id not in active_raw and key not in active_keys and (idx is None or idx not in active_raw):
                        continue
                pos = doc_key_to_pos.get(key)
                if pos is None:
                    pos = len(pos_to_doc_id)
                    doc_key_to_pos[key] = pos
                    pos_to_doc_id.append(doc_id)
                    pos_to_hit[pos] = hit
                if pos not in seen_in_leg:
                    seen_in_leg.add(pos)
                    ranking.append(pos)
            return ranking

        if strategy == "rerank":
            search_opt: dict[str, Any] = {"limit": candidate_k}
            if filter is not None:
                search_opt["filter"] = filter
            if query_text_vector is not None:
                if self.text_embedder is None:
                    raise ValueError("query_text_vector requires text_embedder to be configured.")
                search_opt["vector"] = _coerce_finite_vector_1d(query_text_vector, "query_text_vector").tolist()
                search_opt["hybrid"] = {"embedder": self.text_embedder}
            search_ranking = _collect_leg(_extract_hits(self.client.index(self.index_name).search(query, search_opt)))
            if not search_ranking:
                return []
            cand_pos: list[int] = []
            cand_idx: list[int] = []
            for pos in search_ranking:
                idx = self._map_doc_to_idx(pos_to_doc_id[pos])
                if idx is not None:
                    cand_pos.append(pos)
                    cand_idx.append(idx)
            rankings = [search_ranking]
            cf_scores = self._score_candidates(cand_idx, user_id_or_history, user_vector)
            if cf_scores is not None:
                rankings.append(_stable_rank_desc(cand_pos, cf_scores))
        else:
            queries = [_make_search_leg(self.index_name, query, candidate_k, filter_expr=filter)]
            if query_text_vector is not None:
                if self.text_embedder is None:
                    raise ValueError("query_text_vector requires text_embedder to be configured.")
                text_q = _coerce_finite_vector_1d(query_text_vector, "query_text_vector").tolist()
                queries.append(
                    _make_search_leg(
                        self.index_name,
                        "",
                        candidate_k,
                        filter_expr=filter,
                        vector=text_q,
                        embedder=self.text_embedder,
                        semantic_ratio=1.0,
                    )
                )
            eff_user_vec = user_vector
            if (
                eff_user_vec is None
                and isinstance(user_id_or_history, int)
                and not isinstance(user_id_or_history, bool)
                and self.model is not None
            ):
                u_factors = _safe_factor_attr(self.model, "user_factors")
                if (
                    u_factors is not None
                    and _is_real_array(u_factors, ndim=2)
                    and 0 <= user_id_or_history < u_factors.shape[0]
                ):
                    eff_user_vec = u_factors[user_id_or_history]
            if eff_user_vec is not None:
                from .alignment import mips_to_cosine_queries

                u_vec_1d = _coerce_finite_vector_1d(eff_user_vec, "user_vector")
                has_bias = (
                    self._has_bias
                    if self._has_bias is not None
                    else (
                        self.model is not None and _is_real_array(_safe_factor_attr(self.model, "item_biases"), ndim=1)
                    )
                )
                q_mips = mips_to_cosine_queries(u_vec_1d.reshape(1, -1), has_bias=bool(has_bias))[0]
                queries.append(
                    _make_search_leg(
                        self.index_name,
                        "",
                        candidate_k,
                        filter_expr=filter,
                        vector=q_mips.tolist(),
                        embedder=self.cf_mips_embedder,
                        semantic_ratio=1.0,
                    )
                )
            ms_res = self.client.multi_search(queries)
            raw_results = ms_res.get("results", ()) if isinstance(ms_res, Mapping) else getattr(ms_res, "results", ())
            rankings = [_collect_leg(_extract_hits(leg_res)) for leg_res in raw_results]
            if not any(rankings):
                return []

        if rrf_weights is not None and len(rrf_weights) != len(rankings):
            raise ValueError(
                f"Length mismatch for rrf_weights: got {len(rrf_weights)} weights for {len(rankings)} ranking legs."
            )
        fused_ids, fused_scores = rrf_fuse(rankings, weights=rrf_weights, rrf_k=self.rrf_k, top_n=n)
        return [
            {"id": pos_to_doc_id[int(pos)], "score": float(score), "hit": pos_to_hit[int(pos)]}
            for pos, score in zip(fused_ids, fused_scores, strict=True)
        ]

    def similar_items(
        self,
        item_id: Any,
        *,
        n: int = 10,
        embedder: str | None = None,
        filter: str | list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve similar items using the L2-normalized cosine CF embedder.

        Parameters
        ----------
        item_id : Any
            Seed document ID.
        n : int, default=10
            Maximum number of similar items to return.
        embedder : str | None, default=None
            Target embedder name (defaults to ``self.cf_cos_embedder``).
        filter : str | list[Any] | None, default=None
            Optional Meilisearch filter expression.

        Returns
        -------
        list[dict[str, Any]]
            Ranked list of ``{"id": doc_id, "score": float, "hit": dict}``.

        Raises
        ------
        ValueError
            If *embedder* equals ``self.cf_mips_embedder``.
        """
        eff_embedder = self.cf_cos_embedder if embedder is None else embedder
        if eff_embedder == self.cf_mips_embedder:
            raise ValueError(
                f"Cannot use MIPS embedder '{self.cf_mips_embedder}' for /similar; "
                f"use L2-normalized cosine embedder '{self.cf_cos_embedder}' instead."
            )
        if n <= 0:
            return []
        params: dict[str, Any] = {"id": str(item_id), "embedder": eff_embedder, "limit": n}
        if filter is not None:
            params["filter"] = filter
        hits = _extract_hits(self.client.index(self.index_name).get_similar_documents(params))
        return [
            {"id": hit.get(self.primary_key), "score": float(hit.get("_rankingScore", 0.0)), "hit": hit} for hit in hits
        ]
