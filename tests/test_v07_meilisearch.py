"""Unit tests for v0.7.0 MIPS-to-Cosine, RRF fusion, and Meilisearch export/retrieval."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rusket.export.alignment import (
    l2_normalize_rows,
    mips_to_cosine_items,
    mips_to_cosine_queries,
    rrf_fuse,
)
from rusket.export.meilisearch import (
    MeilisearchRetriever,
    _ensure_user_provided_embedders,
    export_meilisearch,
    export_meilisearch_dual_cf,
    export_meilisearch_multi,
)
from rusket.export.vector_export import export_multi_vectors, export_vectors


class _FakeIndexNotFoundError(Exception):
    code = "index_not_found"
    status_code = 404


class _FakeMeilisearchIndex:
    """In-memory fake Meilisearch index tracking settings, writes, and searches."""

    def __init__(self, client: _FakeMeilisearchClient, uid: str, primary_key: str = "id") -> None:
        self._client = client
        self.uid = uid
        self.primary_key = primary_key
        self.docs: dict[str, dict[str, Any]] = {}
        self.embedders: dict[str, Any] = {}
        self.filterable_attributes: list[str] | None = []
        self.searchable_attributes: list[str] | None = ["*"]

        self.update_documents_calls: list[tuple[list[dict[str, Any]], str | None]] = []
        self.add_documents_calls: list[tuple[list[dict[str, Any]], str | None]] = []
        self.update_embedders_calls: list[dict[str, Any]] = []
        self.update_filterable_attributes_calls: list[list[str]] = []
        self.update_searchable_attributes_calls: list[list[str]] = []
        self.search_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.similar_calls: list[dict[str, Any]] = []

        self.search_handler: Callable[[str, dict[str, Any] | None], dict[str, Any]] | None = None
        self.similar_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    def get_embedders(self) -> dict[str, Any]:
        return {k: dict(v) if isinstance(v, dict) else v for k, v in self.embedders.items()}

    def update_embedders(self, embedders: dict[str, Any]) -> dict[str, Any]:
        copied = {k: dict(v) if isinstance(v, dict) else v for k, v in embedders.items()}
        self.embedders = copied
        self.update_embedders_calls.append(copied)
        return self._client._enqueue_task()

    def get_filterable_attributes(self) -> list[str]:
        return list(self.filterable_attributes) if self.filterable_attributes is not None else []

    def update_filterable_attributes(self, attributes: list[str]) -> dict[str, Any]:
        copied = list(attributes)
        self.filterable_attributes = copied
        self.update_filterable_attributes_calls.append(copied)
        return self._client._enqueue_task()

    def get_searchable_attributes(self) -> list[str]:
        return list(self.searchable_attributes) if self.searchable_attributes is not None else ["*"]

    def update_searchable_attributes(self, attributes: list[str]) -> dict[str, Any]:
        copied = list(attributes)
        self.searchable_attributes = copied
        self.update_searchable_attributes_calls.append(copied)
        return self._client._enqueue_task()

    def update_documents(
        self,
        documents: list[dict[str, Any]],
        primary_key: str | None = None,
    ) -> dict[str, Any]:
        pk = primary_key or self.primary_key
        copied = [dict(doc) for doc in documents]
        self.update_documents_calls.append((copied, primary_key))
        for doc in copied:
            key = str(doc[pk])
            existing = self.docs.get(key, {})
            self.docs[key] = {**existing, **doc}
        return self._client._enqueue_task()

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        primary_key: str | None = None,
    ) -> dict[str, Any]:
        pk = primary_key or self.primary_key
        copied = [dict(doc) for doc in documents]
        self.add_documents_calls.append((copied, primary_key))
        for doc in copied:
            self.docs[str(doc[pk])] = dict(doc)
        return self._client._enqueue_task()

    def search(self, query: str, opt_params: dict[str, Any] | None = None) -> dict[str, Any]:
        copied_opt = dict(opt_params) if opt_params is not None else None
        self.search_calls.append((query, copied_opt))
        if self.search_handler is not None:
            return self.search_handler(query, copied_opt)
        return {"hits": []}

    def get_similar_documents(self, parameters: dict[str, Any]) -> dict[str, Any]:
        copied = dict(parameters)
        self.similar_calls.append(copied)
        if self.similar_handler is not None:
            return self.similar_handler(copied)
        return {"hits": []}


class _FakeMeilisearchClient:
    """In-memory fake Meilisearch client with module set to ``meilisearch.client``."""

    def __init__(self) -> None:
        self.indexes: dict[str, _FakeMeilisearchIndex] = {}
        self.delete_index_calls: list[str] = []
        self.create_index_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.multi_search_calls: list[list[dict[str, Any]]] = []
        self.wait_for_task_calls: list[tuple[int | str, int | None]] = []
        self._tasks: dict[int | str, dict[str, Any]] = {}
        self._next_uid = 1
        self.next_task_status: str = "succeeded"
        self.next_task_error: dict[str, Any] | None = None
        self.multi_search_handler: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None

    def _enqueue_task(self) -> dict[str, Any]:
        uid = self._next_uid
        self._next_uid += 1
        result: dict[str, Any] = {"taskUid": uid, "status": self.next_task_status}
        if self.next_task_error is not None:
            result["error"] = dict(self.next_task_error)
        self._tasks[uid] = result
        return {"taskUid": uid, "status": "enqueued"}

    def wait_for_task(self, uid: int | str, timeout_in_ms: int | None = None) -> dict[str, Any]:
        self.wait_for_task_calls.append((uid, timeout_in_ms))
        return self._tasks[uid]

    def index(self, uid: str) -> _FakeMeilisearchIndex:
        if uid not in self.indexes:
            self.indexes[uid] = _FakeMeilisearchIndex(self, uid)
        return self.indexes[uid]

    def delete_index(self, uid: str) -> dict[str, Any]:
        self.delete_index_calls.append(uid)
        if uid not in self.indexes:
            raise _FakeIndexNotFoundError(f"Index '{uid}' not found")
        del self.indexes[uid]
        return self._enqueue_task()

    def create_index(self, uid: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        pk = options.get("primaryKey", "id") if options is not None else "id"
        self.create_index_calls.append((uid, dict(options) if options is not None else None))
        self.indexes[uid] = _FakeMeilisearchIndex(self, uid, primary_key=str(pk))
        return self._enqueue_task()

    def multi_search(self, queries: list[dict[str, Any]]) -> dict[str, Any]:
        copied = [dict(q) for q in queries]
        self.multi_search_calls.append(copied)
        if self.multi_search_handler is not None:
            return self.multi_search_handler(copied)
        return {"results": [{"hits": []} for _ in copied]}


_FakeMeilisearchClient.__module__ = "meilisearch.client"


class _FakeQdrantClient:
    """Minimal fake Qdrant client with module set to ``qdrant_client``."""

    def __init__(self, exists: bool = True) -> None:
        self._exists = exists
        self.delete_calls: list[str] = []
        self.create_calls: list[tuple[str, Any]] = []
        self.upsert_calls: list[tuple[str, list[Any]]] = []

    def collection_exists(self, *, collection_name: str) -> bool:
        return self._exists

    def delete_collection(self, *, collection_name: str) -> None:
        self.delete_calls.append(collection_name)
        self._exists = False

    def create_collection(self, *, collection_name: str, vectors_config: Any) -> None:
        self.create_calls.append((collection_name, vectors_config))
        self._exists = True

    def upsert(self, *, collection_name: str, points: list[Any]) -> None:
        self.upsert_calls.append((collection_name, list(points)))


_FakeQdrantClient.__module__ = "qdrant_client"


def _install_fake_qdrant_models(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_models = SimpleNamespace(
        Distance=SimpleNamespace(DOT="Dot", COSINE="Cosine", EUCLID="Euclid"),
        PointStruct=lambda **kwargs: dict(kwargs),
        VectorParams=lambda **kwargs: dict(kwargs),
    )
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)


def _cosine_matrix(queries: np.ndarray, items: np.ndarray) -> np.ndarray:
    q_norms = np.linalg.norm(queries.astype(np.float64), axis=1, keepdims=True)
    i_norms = np.linalg.norm(items.astype(np.float64), axis=1, keepdims=True)
    denom = q_norms @ i_norms.T
    raw = queries.astype(np.float64) @ items.astype(np.float64).T
    return np.where(denom > 0.0, raw / np.where(denom > 0.0, denom, 1.0), 0.0)


class _FakeModel:
    """Simple collaborative filtering model double for MeilisearchRetriever tests."""

    def __init__(
        self,
        item_factors: np.ndarray,
        *,
        user_factors: np.ndarray | None = None,
        item_biases: np.ndarray | None = None,
        indptr: np.ndarray | None = None,
        indices: np.ndarray | None = None,
    ) -> None:
        self.item_factors = np.asarray(item_factors, dtype=np.float32)
        self.user_factors = np.asarray(user_factors, dtype=np.float32) if user_factors is not None else None
        self.item_biases = np.asarray(item_biases, dtype=np.float32) if item_biases is not None else None
        self._fit_indptr = indptr
        self._fit_indices = indices
        self.score_calls: list[tuple[Any, list[int]]] = []

    def score_candidates(self, user_id: Any, candidate_indices: list[int]) -> np.ndarray:
        self.score_calls.append((user_id, list(candidate_indices)))
        if self.user_factors is None:
            raise ValueError("user_factors not configured")
        u = self.user_factors[int(user_id)]
        idx_arr = np.asarray(candidate_indices, dtype=np.int64)
        scores = self.item_factors[idx_arr] @ u
        if self.item_biases is not None:
            scores = scores + self.item_biases[idx_arr]
        return np.asarray(scores, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. MIPS-to-Cosine, L2 normalization, and RRF fusion
# ---------------------------------------------------------------------------


def test_mips_to_cosine_preserves_biased_and_unbiased_inner_product_ranking() -> None:
    item_factors = np.array(
        [
            [1.2, -0.4, 0.3],
            [0.1, 0.1, 0.0],
            [-0.5, 1.8, 0.9],
            [0.0, 0.0, 0.0],
            [2.0, 0.7, -1.1],
        ],
        dtype=np.float32,
    )
    item_biases = np.array([0.8, 2.5, -0.6, 0.2, -1.3], dtype=np.float32)
    user_factors = np.array(
        [
            [1.0, 0.5, -0.2],
            [-0.8, 1.3, 0.4],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    for use_bias in (False, True):
        biases = item_biases if use_bias else None
        aug_items, m_norm = mips_to_cosine_items(item_factors, item_biases=biases, headroom=1.05)
        aug_queries = mips_to_cosine_queries(user_factors, has_bias=use_bias)

        expected_dim = item_factors.shape[1] + (2 if use_bias else 1)
        assert aug_items.dtype == np.float32
        assert aug_queries.dtype == np.float32
        assert aug_items.shape == (item_factors.shape[0], expected_dim)
        assert aug_queries.shape == (user_factors.shape[0], expected_dim)
        assert np.allclose(np.linalg.norm(aug_items, axis=1), 1.0, atol=1e-5)
        assert np.all(aug_queries[:, -1] == 0.0)

        # Verify exact affine relation: cos(q', z') == (u @ v + b_i) / (M * ||q_u||).
        cos_scores = _cosine_matrix(aug_queries, aug_items)
        raw_dots = user_factors.astype(np.float64) @ item_factors.astype(np.float64).T
        if use_bias:
            raw_dots = raw_dots + item_biases.astype(np.float64)[None, :]
            q_norms = np.sqrt(np.sum(user_factors.astype(np.float64) ** 2, axis=1) + 1.0)
        else:
            q_norms = np.linalg.norm(user_factors.astype(np.float64), axis=1)

        for u_idx in range(user_factors.shape[0]):
            if q_norms[u_idx] == 0.0:
                assert np.all(aug_queries[u_idx] == 0.0)
                assert np.all(cos_scores[u_idx] == 0.0)
                continue
            expected_cos = raw_dots[u_idx] / (float(m_norm) * q_norms[u_idx])
            assert np.allclose(cos_scores[u_idx], expected_cos, atol=1e-5)
            assert list(np.argsort(-cos_scores[u_idx])) == list(np.argsort(-raw_dots[u_idx]))


def test_mips_to_cosine_catalog_max_norm_and_validation() -> None:
    items = np.array([[3.0, 4.0], [0.5, 0.5]], dtype=np.float32)
    biases = np.array([0.0, 1.0], dtype=np.float32)

    aug_full, m_full = mips_to_cosine_items(items, item_biases=biases, headroom=1.1)
    assert math.isclose(m_full, 5.0 * 1.1, rel_tol=1e-5)

    # Reusing persisted M on a subset yields identical vectors for that subset.
    aug_sub, m_sub = mips_to_cosine_items(items[1:], item_biases=biases[1:], max_norm=m_full)
    assert math.isclose(m_sub, m_full, rel_tol=1e-6)
    assert np.allclose(aug_sub, aug_full[1:], atol=1e-6)

    # Empty catalog preserves expected width and finite max_norm.
    empty_aug, empty_m = mips_to_cosine_items(
        np.empty((0, 3), dtype=np.float32),
        item_biases=np.empty((0,), dtype=np.float32),
    )
    assert empty_aug.shape == (0, 5)
    assert empty_m == 1.0

    with pytest.raises(ValueError, match="max_norm"):
        mips_to_cosine_items(items, item_biases=biases, max_norm=2.0)
    with pytest.raises(ValueError, match="headroom"):
        mips_to_cosine_items(items, headroom=0.9)
    with pytest.raises(ValueError, match="finite"):
        mips_to_cosine_items(np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        mips_to_cosine_queries(np.array([[np.inf, 1.0]], dtype=np.float32))


def test_l2_normalize_rows_unit_norm_and_zero_rows() -> None:
    mat = np.array(
        [
            [3.0, 4.0],
            [0.0, 0.0],
            [-1.0, 2.0],
            [0.0, -5.0],
        ],
        dtype=np.float32,
    )
    normed = l2_normalize_rows(mat)
    assert normed.dtype == np.float32
    assert normed.shape == mat.shape
    assert np.all(np.isfinite(normed))
    assert np.allclose(normed[0], [0.6, 0.8], atol=1e-6)
    assert np.array_equal(normed[1], [0.0, 0.0])
    assert np.allclose(np.linalg.norm(normed[[0, 2, 3]], axis=1), 1.0, atol=1e-6)
    assert np.allclose(normed[3], [0.0, -1.0], atol=1e-6)

    with pytest.raises(ValueError, match="finite"):
        l2_normalize_rows(np.array([[1.0, np.nan]], dtype=np.float32))


def test_rrf_fuse_exact_dedup_weights_ties_and_validation() -> None:
    # Negative IDs and intra-list duplicates are ignored without advancing rank.
    r1 = [-1, 10, 20, 10, 30]
    r2 = np.array([20, 10, 40, -5], dtype=np.int32)
    ids, scores = rrf_fuse([r1, r2], weights=[1.0, 2.0], rrf_k=60.0, top_n=4)

    assert ids.dtype == np.int32
    assert scores.dtype == np.float32
    assert ids.tolist() == [20, 10, 40, 30]
    expected = np.array(
        [
            1.0 / 62.0 + 2.0 / 61.0,
            1.0 / 61.0 + 2.0 / 62.0,
            2.0 / 63.0,
            1.0 / 63.0,
        ],
        dtype=np.float32,
    )
    assert np.allclose(scores, expected, atol=1e-6)

    # Zero-weight list contributes nothing.
    z_ids, z_scores = rrf_fuse([r1, [99, 100]], weights=[0.0, 1.5], rrf_k=10.0, top_n=5)
    assert z_ids.tolist() == [99, 100]
    assert np.allclose(z_scores, [1.5 / 11.0, 1.5 / 12.0], atol=1e-6)

    # Ties break ascending by item ID.
    tie_ids, tie_scores = rrf_fuse([[5, 2], [2, 5]], rrf_k=60.0, top_n=2)
    assert tie_ids.tolist() == [2, 5]
    assert math.isclose(float(tie_scores[0]), float(tie_scores[1]), rel_tol=1e-7)

    # Empty / top_n=0.
    e_ids, e_scores = rrf_fuse([r1], top_n=0)
    assert e_ids.shape == (0,) and e_ids.dtype == np.int32
    assert e_scores.shape == (0,) and e_scores.dtype == np.float32

    with pytest.raises(ValueError, match="rrf_k"):
        rrf_fuse([[1, 2]], rrf_k=0.0)
    with pytest.raises(ValueError, match="rrf_k"):
        rrf_fuse([[1, 2]], rrf_k=float("nan"))
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse([[1, 2]], weights=[-0.5])
    with pytest.raises(ValueError, match="weights"):
        rrf_fuse([[1, 2]], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="top_n"):
        rrf_fuse([[1, 2]], top_n=-1)
    with pytest.raises(ValueError, match="top_n"):
        rrf_fuse([[1, 2]], top_n=True)
    bad_rankings: Any = "123"
    with pytest.raises(TypeError):
        rrf_fuse(bad_rankings)
    with pytest.raises(TypeError):
        rrf_fuse([[True, 1]])
    with pytest.raises(ValueError, match="integers"):
        rrf_fuse([np.array([1.0, 2.0], dtype=np.float32)])


# ---------------------------------------------------------------------------
# 2. Non-destructive export_vectors / export_multi_vectors defaults
# ---------------------------------------------------------------------------


def test_export_vectors_recreate_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    # Meilisearch: recreate=None defaults to False (never calls delete_index).
    meili = _FakeMeilisearchClient()
    meili.index("items").docs["0"] = {"id": 0, "title": "Existing"}
    count = export_vectors(vectors, meili, "items", embedder_name="cf")
    assert count == 2
    assert meili.delete_index_calls == []
    assert meili.create_index_calls == []
    assert len(meili.index("items").update_documents_calls) == 1
    assert meili.index("items").add_documents_calls == []
    assert meili.index("items").docs["0"]["title"] == "Existing"

    # Meilisearch: explicit recreate=True still deletes and recreates the index.
    recreated = export_vectors(vectors, meili, "items", recreate=True, primary_key="sku", ids=["a", "b"])
    assert recreated == 2
    assert meili.delete_index_calls == ["items"]
    assert meili.create_index_calls == [("items", {"primaryKey": "sku"})]

    # export_multi_vectors follows the same non-destructive default for Meilisearch.
    meili_multi = _FakeMeilisearchClient()
    assert export_multi_vectors({"cf": vectors, "alt": vectors}, meili_multi, "catalog") == 2
    assert meili_multi.delete_index_calls == []
    assert meili_multi.create_index_calls == []

    # Qdrant: recreate=None defaults to True (deletes & recreates).
    _install_fake_qdrant_models(monkeypatch)
    qdrant = _FakeQdrantClient(exists=True)
    assert export_vectors(vectors, qdrant, "items") == 2
    assert qdrant.delete_calls == ["items"]
    assert len(qdrant.create_calls) == 1
    assert len(qdrant.upsert_calls) == 1

    # Qdrant: explicit recreate=False skips deletion/recreation.
    qdrant_keep = _FakeQdrantClient(exists=True)
    assert export_vectors(vectors, qdrant_keep, "items", recreate=False) == 2
    assert qdrant_keep.delete_calls == []
    assert qdrant_keep.create_calls == []

    # Qdrant multi-vector export also defaults recreate=None -> True.
    qdrant_multi = _FakeQdrantClient(exists=True)
    assert export_multi_vectors({"cf": vectors}, qdrant_multi, "multi_items") == 2
    assert qdrant_multi.delete_calls == ["multi_items"]
    assert len(qdrant_multi.create_calls) == 1


# ---------------------------------------------------------------------------
# 3. export_meilisearch, export_meilisearch_multi, export_meilisearch_dual_cf
# ---------------------------------------------------------------------------


def test_export_meilisearch_update_vs_replace_documents() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("products")
    idx.docs["10"] = {"id": 10, "title": "Widget", "price": 9.99}
    vecs = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)

    # Default merge preserves existing sibling fields and never calls add_documents.
    assert export_meilisearch(vecs, client, "products", ids=[10, 20], embedder_name="cf") == 2
    assert len(idx.update_documents_calls) == 1
    assert idx.add_documents_calls == []
    assert idx.docs["10"]["title"] == "Widget"
    assert idx.docs["10"]["price"] == 9.99
    assert "cf" in idx.docs["10"]["_vectors"]

    # export_meilisearch_multi also defaults to update_documents.
    assert export_meilisearch_multi({"extra": vecs}, client, "products", ids=[10, 20]) == 2
    assert len(idx.update_documents_calls) == 2
    assert idx.add_documents_calls == []

    # replace_documents=True uses add_documents.
    assert (
        export_meilisearch(
            vecs,
            client,
            "products",
            ids=[10, 20],
            embedder_name="cf",
            replace_documents=True,
        )
        == 2
    )
    assert len(idx.add_documents_calls) == 1
    assert idx.add_documents_calls[0][1] is None
    assert "title" not in idx.docs["10"]

    # Custom primary_key is forwarded to add_documents when replacing.
    assert (
        export_meilisearch_multi(
            {"cf": vecs},
            client,
            "sku_index",
            ids=["s1", "s2"],
            primary_key="sku",
            replace_documents=True,
        )
        == 2
    )
    sku_idx = client.index("sku_index")
    assert len(sku_idx.add_documents_calls) == 1
    assert sku_idx.add_documents_calls[0][1] == "sku"


def test_ensure_user_provided_embedders_preserves_siblings_and_validates() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("catalog")
    idx.embedders = {
        "text_e5": {"source": "huggingFace", "model": "intfloat/e5-small-v2"},
        "cf_existing": {"source": "userProvided", "dimensions": 4},
    }

    merged = _ensure_user_provided_embedders(
        idx,
        client,
        {"cf_existing": 4, "cf_mips": 6, "cf_cos": 4},
        distributions={"cf_mips": {"mean": 0.5, "sigma": 0.1}},
    )
    assert merged["text_e5"] == {"source": "huggingFace", "model": "intfloat/e5-small-v2"}
    assert merged["cf_existing"] == {"source": "userProvided", "dimensions": 4}
    assert merged["cf_mips"] == {
        "source": "userProvided",
        "dimensions": 6,
        "distribution": {"mean": 0.5, "sigma": 0.1},
    }
    assert merged["cf_cos"] == {"source": "userProvided", "dimensions": 4}
    assert len(idx.update_embedders_calls) == 1

    # Re-running with compatible embedders is a no-op.
    _ensure_user_provided_embedders(idx, client, {"cf_mips": 6, "cf_cos": 4})
    assert len(idx.update_embedders_calls) == 1

    # Incompatible source or dimensions raises ValueError without mutating settings.
    with pytest.raises(ValueError, match="userProvided"):
        _ensure_user_provided_embedders(idx, client, {"text_e5": 384})
    with pytest.raises(ValueError, match="dimensions"):
        _ensure_user_provided_embedders(idx, client, {"cf_cos": 8})
    assert len(idx.update_embedders_calls) == 1


def test_export_meilisearch_task_failure_and_cancellation_raise_runtime_error() -> None:
    vecs = np.array([[1.0, 2.0]], dtype=np.float32)

    client_fail = _FakeMeilisearchClient()
    client_fail.next_task_status = "failed"
    client_fail.next_task_error = {"message": "invalid embedder dimensions"}
    with pytest.raises(RuntimeError, match="invalid embedder dimensions"):
        export_meilisearch(vecs, client_fail, "items", embedder_name="cf")

    client_cancel = _FakeMeilisearchClient()
    client_cancel.next_task_status = "canceled"
    with pytest.raises(RuntimeError, match="canceled"):
        export_meilisearch(vecs, client_cancel, "items", embedder_name="cf")

    client_unknown = _FakeMeilisearchClient()
    client_unknown.next_task_status = "enqueued"
    with pytest.raises(RuntimeError, match="did not succeed"):
        export_meilisearch(vecs, client_unknown, "items", embedder_name="cf")


def test_export_meilisearch_dual_cf_and_semantic_id_settings() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("items")
    idx.embedders = {"text_e5": {"source": "rest", "url": "http://embedder.local"}}
    idx.filterable_attributes = ["category"]
    idx.searchable_attributes = ["title", "semantic_ids", "description"]

    factors = np.array([[1.0, 0.5, -0.2], [0.2, 0.1, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    biases = np.array([0.4, -0.2, 0.1], dtype=np.float32)

    with pytest.raises(ValueError, match="distinct"):
        export_meilisearch_dual_cf(client, "items", factors, mips_embedder="dup", cos_embedder="dup")

    meta = export_meilisearch_dual_cf(
        client,
        "items",
        factors,
        ids=["p0", "p1", "p2"],
        item_biases=biases,
        headroom=1.05,
        filterable_attributes=["in_stock"],
    )
    expected_mips, expected_m = mips_to_cosine_items(factors, item_biases=biases, headroom=1.05)
    expected_cos = l2_normalize_rows(factors)

    assert meta["count"] == 3
    assert meta["cf_mips_dim"] == 5
    assert meta["cf_cos_dim"] == 3
    assert meta["has_bias"] is True
    assert math.isclose(meta["max_norm"], expected_m, rel_tol=1e-6)
    assert client.delete_index_calls == []
    assert idx.add_documents_calls == []
    assert "text_e5" in idx.embedders
    assert idx.embedders["cf_mips"] == {"source": "userProvided", "dimensions": 5}
    assert idx.embedders["cf_cos"] == {"source": "userProvided", "dimensions": 3}
    assert idx.filterable_attributes == ["category", "in_stock"]

    for i, doc_id in enumerate(("p0", "p1", "p2")):
        assert np.allclose(idx.docs[doc_id]["_vectors"]["cf_mips"], expected_mips[i], atol=1e-6)
        assert np.allclose(idx.docs[doc_id]["_vectors"]["cf_cos"], expected_cos[i], atol=1e-6)

    # semantic_id_tokens registers filterable attribute and strips explicit searchable field.
    export_meilisearch_multi(
        {"cf_cos": expected_cos},
        client,
        "items",
        ids=["p0", "p1", "p2"],
        semantic_id_tokens=[["c0", "c1"], ["c0", "c2"], ["c1", "c0"]],
    )
    assert "semantic_ids" in (idx.filterable_attributes or [])
    assert idx.searchable_attributes == ["title", "description"]
    assert idx.docs["p1"]["semantic_ids"] == ["c0", "c2"]

    # Unbiased dual export omits the extra bias dimension.
    meta_unbiased = export_meilisearch_dual_cf(client, "unbiased", factors, ids=[0, 1, 2])
    assert meta_unbiased["cf_mips_dim"] == 4
    assert meta_unbiased["cf_cos_dim"] == 3
    assert meta_unbiased["has_bias"] is False

    # Wildcard searchableAttributes ["*"] is never altered.
    wc_idx = client.index("wildcard")
    wc_idx.searchable_attributes = ["*"]
    export_meilisearch_multi(
        {"cf_cos": expected_cos},
        client,
        "wildcard",
        ids=[0, 1, 2],
        semantic_id_tokens=[["a"], ["b"], ["c"]],
    )
    assert wc_idx.searchable_attributes == ["*"]
    assert wc_idx.update_searchable_attributes_calls == []


def test_export_meilisearch_mips_uses_single_catalog_wide_max_norm_across_batches() -> None:
    # Put small-norm items in batch 0 and a dominant-norm item in batch 1.
    factors = np.array(
        [
            [0.2, 0.1],
            [0.1, 0.2],
            [6.0, 8.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    biases = np.array([0.1, -0.1, 0.0, 0.2], dtype=np.float32)

    with pytest.raises(ValueError, match="mips_to_cosine=True"):
        export_meilisearch(factors, _FakeMeilisearchClient(), "items", item_biases=biases, mips_to_cosine=False)

    client = _FakeMeilisearchClient()
    count = export_meilisearch(
        factors,
        client,
        "items",
        ids=[0, 1, 2, 3],
        batch_size=2,
        embedder_name="cf_mips",
        mips_to_cosine=True,
        item_biases=biases,
        headroom=1.05,
    )
    assert count == 4
    idx = client.index("items")
    assert len(idx.update_documents_calls) == 2

    expected, _m_norm = mips_to_cosine_items(factors, item_biases=biases, headroom=1.05)
    for i in range(4):
        exported = np.asarray(idx.docs[str(i)]["_vectors"]["cf_mips"], dtype=np.float32)
        assert np.allclose(exported, expected[i], atol=1e-6)
        assert math.isclose(float(np.linalg.norm(exported)), 1.0, rel_tol=1e-5)


def test_export_meilisearch_recreate_ignores_missing_index() -> None:
    client = _FakeMeilisearchClient()
    vecs = np.array([[1.0, 2.0]], dtype=np.float32)
    assert export_meilisearch(vecs, client, "fresh", recreate=True, embedder_name="cf") == 1
    assert client.delete_index_calls == ["fresh"]
    assert client.create_index_calls == [("fresh", {"primaryKey": "id"})]


# ---------------------------------------------------------------------------
# 4. MeilisearchRetriever
# ---------------------------------------------------------------------------


def test_retriever_sync_model_non_destructive_with_text_and_semantic_ids() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("catalog")
    idx.embedders = {"legacy": {"source": "huggingFace", "model": "BAAI/bge-small-en-v1.5"}}
    idx.docs["sku-1"] = {"id": "sku-1", "title": "Running Shoe"}
    idx.searchable_attributes = ["title", "semantic_ids"]

    model = _FakeModel(
        item_factors=np.array([[1.0, 0.2], [0.3, 1.5], [0.0, 0.0]], dtype=np.float32),
        item_biases=np.array([0.2, -0.1, 0.5], dtype=np.float32),
    )
    text_vecs = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    sem_tokens = [["L0_1", "L1_2"], ["L0_1", "L1_3"], ["L0_2", "L1_0"]]

    retriever = MeilisearchRetriever(client, "catalog", model=model)
    summary = retriever.sync_model(
        ids=["sku-1", "sku-2", "sku-3"],
        text_vectors=text_vecs,
        text_embedder="text_e5",
        semantic_id_tokens=sem_tokens,
        filterable_attributes=["brand"],
    )

    assert summary["count"] == 3
    assert summary["embedders"] == ["cf_mips", "cf_cos", "text_e5"]
    assert summary["cf_mips_dim"] == 4
    assert summary["cf_cos_dim"] == 2
    assert summary["has_bias"] is True
    assert summary["semantic_id_field"] == "semantic_ids"
    assert retriever.text_embedder == "text_e5"
    assert retriever.id_to_item_idx == {"sku-1": 0, "sku-2": 1, "sku-3": 2}
    assert client.delete_index_calls == []
    assert idx.add_documents_calls == []
    assert "legacy" in idx.embedders
    assert idx.docs["sku-1"]["title"] == "Running Shoe"
    assert idx.docs["sku-1"]["semantic_ids"] == ["L0_1", "L1_2"]
    assert idx.searchable_attributes == ["title"]
    assert idx.filterable_attributes == ["brand", "semantic_ids"]


def test_retriever_rerank_respects_filter_scores_user_vector_and_user_id() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("catalog")
    item_factors = np.array(
        [
            [1.0, 0.0],  # sku-0
            [0.25, 2.0],  # sku-1
            [3.0, 0.5],  # sku-2
            [0.5, 1.5],  # sku-3 (seen for user 0)
        ],
        dtype=np.float32,
    )
    user_factors = np.array([[1.0, 2.0]], dtype=np.float32)
    item_biases = np.array([0.1, 0.0, 0.25, 10.0], dtype=np.float32)
    model = _FakeModel(
        item_factors,
        user_factors=user_factors,
        item_biases=item_biases,
        indptr=np.array([0, 1], dtype=np.int32),
        indices=np.array([3], dtype=np.int32),
    )
    retriever = MeilisearchRetriever(
        client,
        "catalog",
        model=model,
        item_idx_to_id=["sku-0", "sku-1", "sku-2", "sku-3"],
        text_embedder="text_e5",
        rrf_k=60.0,
    )

    def _search_handler(_query: str, opt: dict[str, Any] | None) -> dict[str, Any]:
        assert opt is not None and opt.get("filter") == "in_stock = true"
        return {
            "hits": [
                {"id": "sku-0", "title": "A"},
                {"id": "sku-3", "title": "Seen"},
                {"id": "sku-1", "title": "B"},
                {"id": "sku-2", "title": "C"},
            ]
        }

    idx.search_handler = _search_handler

    # user_id path: sku-3 is excluded as seen; remaining candidates are scored via model.score_candidates.
    # Scores: sku-0 = 1.1; sku-1 = 0.25+4.0+0.0 = 4.25; sku-2 = 3.0+1.0+0.25 = 4.25 (exact tie -> sku-1 first).
    res_uid = retriever.recommend_hybrid(
        "shoes",
        0,
        n=3,
        candidate_k=50,
        filter="in_stock = true",
        strategy="rerank",
        rrf_weights=[0.0, 1.0],
    )
    assert [r["id"] for r in res_uid] == ["sku-1", "sku-2", "sku-0"]
    assert model.score_calls == [(0, [0, 1, 2])]
    assert idx.search_calls[0][1] == {"limit": 50, "filter": "in_stock = true"}

    # user_vector path with query_text_vector and full RRF fusion.
    # u_vec = [0.0, 1.0] -> scores with bias: sku-0=0.1, sku-1=2.0, sku-2=0.75 -> CF order: [sku-1, sku-2, sku-0].
    # Search order (excluding seen sku-3): [sku-0, sku-1, sku-2].
    res_vec = retriever.recommend_hybrid(
        "shoes",
        [3],
        n=3,
        candidate_k=50,
        filter="in_stock = true",
        strategy="rerank",
        user_vector=np.array([0.0, 1.0], dtype=np.float32),
        query_text_vector=np.array([0.2, 0.8], dtype=np.float32),
    )
    assert idx.search_calls[1][1] == {
        "limit": 50,
        "filter": "in_stock = true",
        "vector": pytest.approx([0.2, 0.8]),
        "hybrid": {"embedder": "text_e5"},
    }
    assert [r["id"] for r in res_vec] == ["sku-1", "sku-0", "sku-2"]
    assert math.isclose(res_vec[0]["score"], 1.0 / 62.0 + 1.0 / 61.0, rel_tol=1e-6)
    assert math.isclose(res_vec[1]["score"], 1.0 / 61.0 + 1.0 / 63.0, rel_tol=1e-6)
    assert math.isclose(res_vec[2]["score"], 1.0 / 63.0 + 1.0 / 62.0, rel_tol=1e-6)


def test_retriever_multi_search_sends_mips_query_leg_and_fuses_with_rrf() -> None:
    client = _FakeMeilisearchClient()
    item_factors = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    item_biases = np.array([0.2, 0.5, 0.0], dtype=np.float32)
    user_factors = np.array([[1.0, 2.0]], dtype=np.float32)
    model = _FakeModel(item_factors, user_factors=user_factors, item_biases=item_biases)
    retriever = MeilisearchRetriever(client, "catalog", model=model, text_embedder="text_e5", rrf_k=60.0)
    retriever.sync_model(ids=["a", "b", "c"])

    def _ms_handler(queries: list[dict[str, Any]]) -> dict[str, Any]:
        assert len(queries) == 3
        for leg in queries:
            assert leg["indexUid"] == "catalog"
            assert leg["filter"] == "category = 'running'"
            assert leg["limit"] == 25
        return {
            "results": [
                {"hits": [{"id": "a"}, {"id": "b"}]},  # lexical
                {"hits": [{"id": "c"}, {"id": "a"}]},  # text
                {"hits": [{"id": "b"}, {"id": "c"}]},  # cf_mips
            ]
        }

    client.multi_search_handler = _ms_handler
    results = retriever.recommend_hybrid(
        "marathon",
        0,
        n=3,
        candidate_k=25,
        filter="category = 'running'",
        strategy="multi_search",
        query_text_vector=np.array([0.1, 0.9], dtype=np.float32),
        rrf_weights=[1.0, 2.0, 3.0],
    )

    sent_legs = client.multi_search_calls[0]
    assert sent_legs[0]["q"] == "marathon"
    assert "vector" not in sent_legs[0]
    assert sent_legs[1]["hybrid"] == {"embedder": "text_e5", "semanticRatio": 1.0}
    assert sent_legs[1]["vector"] == pytest.approx([0.1, 0.9])
    expected_q_mips = mips_to_cosine_queries(user_factors, has_bias=True)[0]
    assert sent_legs[2]["hybrid"] == {"embedder": "cf_mips", "semanticRatio": 1.0}
    assert np.allclose(sent_legs[2]["vector"], expected_q_mips, atol=1e-6)

    # b: 1/62 + 3/61, c: 2/61 + 3/62, a: 1/61 + 2/62
    expected_scores = {
        "b": 1.0 / 62.0 + 3.0 / 61.0,
        "c": 2.0 / 61.0 + 3.0 / 62.0,
        "a": 1.0 / 61.0 + 2.0 / 62.0,
    }
    ordered = sorted(expected_scores.items(), key=lambda item: -item[1])
    assert [r["id"] for r in results] == [doc_id for doc_id, _ in ordered]
    for row, (_, exp_score) in zip(results, ordered, strict=True):
        assert math.isclose(row["score"], exp_score, rel_tol=1e-6)


def test_retriever_similar_items_empty_hits_and_validation() -> None:
    client = _FakeMeilisearchClient()
    idx = client.index("catalog")
    retriever = MeilisearchRetriever(client, "catalog", cf_mips_embedder="cf_mips", cf_cos_embedder="cf_cos")

    with pytest.raises(ValueError, match="cf_mips"):
        retriever.similar_items("item-1", embedder="cf_mips")

    idx.similar_handler = lambda params: {
        "hits": [
            {"id": "item-2", "_rankingScore": 0.92},
            {"id": "item-3", "_rankingScore": 0.77},
        ]
    }
    sims = retriever.similar_items("item-1", n=2, filter="in_stock = true")
    assert idx.similar_calls[0] == {
        "id": "item-1",
        "embedder": "cf_cos",
        "limit": 2,
        "filter": "in_stock = true",
    }
    assert [(s["id"], round(s["score"], 2)) for s in sims] == [("item-2", 0.92), ("item-3", 0.77)]

    # Empty hits across all paths return [].
    idx.search_handler = lambda _q, _opt: {"hits": []}
    idx.similar_handler = lambda _params: {"hits": []}
    client.multi_search_handler = lambda qs: {"results": [{"hits": []} for _ in qs]}

    assert retriever.recommend_hybrid("nothing", strategy="rerank") == []
    assert retriever.recommend_hybrid("nothing", strategy="multi_search") == []
    assert retriever.similar_items("item-1", n=5) == []
    assert retriever.recommend_hybrid("anything", n=0) == []

    # Invalid configuration / strategy.
    with pytest.raises(ValueError, match="rrf_k"):
        MeilisearchRetriever(client, "catalog", rrf_k=0.0)
    with pytest.raises(ValueError, match="Unknown strategy"):
        retriever.recommend_hybrid("q", strategy="invalid")
    with pytest.raises(ValueError, match="rrf_weights"):
        idx.search_handler = lambda _q, _opt: {"hits": [{"id": "a"}]}
        retriever.recommend_hybrid("q", strategy="rerank", rrf_weights=[1.0, 2.0])
