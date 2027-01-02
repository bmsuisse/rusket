"""Export latent factor vectors to external vector databases.

Provides a single ``export_vectors()`` function that auto-detects the
vector DB backend from the client/connection object you pass in.

Supported backends:

- **Qdrant** — ``pip install qdrant-client``
- **Meilisearch** — ``pip install meilisearch``
- **pgvector** — ``pip install psycopg2-binary`` (or ``psycopg``)
- **ChromaDB** — ``pip install chromadb``
- **Pinecone** — ``pip install pinecone-client``
- **Weaviate** — ``pip install weaviate-client``
- **Milvus** — ``pip install pymilvus``
- **Elasticsearch / OpenSearch** — ``pip install elasticsearch`` (or ``opensearch-py``)
- **MongoDB Atlas** — ``pip install pymongo``
- **LanceDB** — ``pip install lancedb``
- **Typesense** — ``pip install typesense``
"""

from __future__ import annotations

import importlib
import json
import re
from typing import Any

import numpy as np

__all__ = ["export_multi_vectors", "export_vectors"]

_PG_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
_MULTI_BACKENDS = frozenset({"qdrant", "meilisearch", "weaviate"})
_BACKEND_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("qdrant_client",), "qdrant"),
    (("meilisearch",), "meilisearch"),
    (("psycopg2", "psycopg"), "pgvector"),
    (("chromadb",), "chromadb"),
    (("pinecone",), "pinecone"),
    (("weaviate",), "weaviate"),
    (("pymilvus",), "milvus"),
    (("elasticsearch", "opensearchpy"), "elasticsearch"),
    (("pymongo",), "mongodb"),
    (("lancedb",), "lancedb"),
    (("typesense",), "typesense"),
)


def _prepare_ids(n: int, ids: list[Any] | np.ndarray | None, payloads: list[dict[str, Any]] | None) -> list[Any]:
    if ids is None:
        id_list = list(range(n))
    elif isinstance(ids, np.ndarray):
        id_list = ids.tolist()
    else:
        id_list = list(ids)
    if len(id_list) != n:
        raise ValueError(f"Length mismatch: expected {n} ids, got {len(id_list)}.")
    if payloads is not None and len(payloads) != n:
        raise ValueError(f"Length mismatch: expected {n} payloads, got {len(payloads)}.")
    return id_list


def _detect_backend(client: Any) -> str:
    """Auto-detect which vector DB the client belongs to."""
    mod = type(client).__module__
    for needles, backend in _BACKEND_HINTS:
        if any(needle in mod for needle in needles):
            return backend
    if hasattr(client, "cursor") and hasattr(client, "commit"):
        return "pgvector"
    supported = (
        "QdrantClient, meilisearch.Client, psycopg2 connection, chromadb.Client, "
        "pinecone.Index, weaviate.Client, pymilvus.Collection, elasticsearch.Elasticsearch, "
        "pymongo.database.Database, lancedb.DBConnection, typesense.Client"
    )
    raise TypeError(f"Unsupported client type: {type(client).__qualname__} (module: {mod}). Supported: {supported}.")


def _qdrant_reset(client: Any, collection_name: str, vectors_config: Any) -> None:
    if hasattr(client, "collection_exists"):
        if client.collection_exists(collection_name=collection_name):
            client.delete_collection(collection_name=collection_name)
    else:
        try:
            client.delete_collection(collection_name=collection_name)
        except Exception:
            pass
    client.create_collection(collection_name=collection_name, vectors_config=vectors_config)


def _qdrant_distance(distance: str) -> Any:
    models = importlib.import_module("qdrant_client.models")
    mapping = {"Dot": models.Distance.DOT, "Cosine": models.Distance.COSINE, "Euclid": models.Distance.EUCLID}
    if distance not in mapping:
        raise ValueError(f"Unknown distance '{distance}'. Must be one of {list(mapping)}")
    return models, mapping[distance]


def _export_qdrant(
    factors: np.ndarray,
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    distance: str = "Dot",
    **_kw: Any,
) -> int:
    models, dist_enum = _qdrant_distance(distance)
    n, d = factors.shape
    if recreate:
        _qdrant_reset(client, collection_name, models.VectorParams(size=d, distance=dist_enum))
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pts = [
            models.PointStruct(id=ids[i], vector=factors[i].tolist(), payload=payloads[i] if payloads else {})
            for i in range(start, end)
        ]
        client.upsert(collection_name=collection_name, points=pts)
    return n


def _export_qdrant_multi(
    named_vectors: dict[str, np.ndarray],
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    distance: str = "Dot",
    **_kw: Any,
) -> int:
    """Export named vectors to Qdrant (one vector space per embedding type)."""
    models, dist_enum = _qdrant_distance(distance)
    n = next(iter(named_vectors.values())).shape[0]
    if recreate:
        cfg = {name: models.VectorParams(size=mat.shape[1], distance=dist_enum) for name, mat in named_vectors.items()}
        _qdrant_reset(client, collection_name, cfg)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pts = [
            models.PointStruct(
                id=ids[i],
                vector={name: mat[i].tolist() for name, mat in named_vectors.items()},
                payload=payloads[i] if payloads else {},
            )
            for i in range(start, end)
        ]
        client.upsert(collection_name=collection_name, points=pts)
    return n


def _export_meilisearch(
    factors: np.ndarray,
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    embedder_name: str = "default",
    **kwargs: Any,
) -> int:
    from .meilisearch import export_meilisearch

    return export_meilisearch(
        factors,
        client,
        collection_name,
        ids=ids,
        payloads=payloads,
        batch_size=batch_size,
        recreate=recreate,
        embedder_name=embedder_name,
        **kwargs,
    )


def _export_meilisearch_multi(
    named_vectors: dict[str, np.ndarray],
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **kwargs: Any,
) -> int:
    """Export multiple named embedders to Meilisearch."""
    from .meilisearch import export_meilisearch_multi

    return export_meilisearch_multi(
        named_vectors,
        client,
        collection_name,
        ids=ids,
        payloads=payloads,
        batch_size=batch_size,
        recreate=recreate,
        **kwargs,
    )


def _safe_pg_ident(table_name: str, conn_mod: str) -> tuple[Any, Any]:
    if not _PG_IDENT.match(table_name):
        raise ValueError(
            f"Invalid SQL table name {table_name!r}. "
            "Must contain only letters, digits, and underscores (optionally schema-qualified)."
        )
    parts = table_name.split(".")
    for pkg in ("psycopg2", "psycopg"):
        if pkg in conn_mod:
            try:
                sql = importlib.import_module(f"{pkg}.sql")
                return sql.SQL(".").join(sql.Identifier(p) for p in parts), sql
            except ImportError:
                pass
    return ".".join(f'"{p}"' for p in parts), None


def _export_pgvector(
    factors: np.ndarray,
    conn: Any,
    table_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export to pgvector via a psycopg (v3) / psycopg2 DB-API connection."""
    n, d = factors.shape
    dim = int(d)
    quoted, sql = _safe_pg_ident(table_name, type(conn).__module__)

    cur = conn.cursor()
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        if recreate:
            if sql is not None:
                cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(quoted))
                cur.execute(
                    sql.SQL(
                        "CREATE TABLE {} (id TEXT PRIMARY KEY, embedding vector({}), payload JSONB DEFAULT '{{}}')"
                    ).format(quoted, sql.Literal(dim))
                )
            else:
                cur.execute(f"DROP TABLE IF EXISTS {quoted}")
                cur.execute(
                    f"CREATE TABLE {quoted} (id TEXT PRIMARY KEY, embedding vector({dim}), payload JSONB DEFAULT '{{}}')"
                )
            conn.commit()

        upsert_tmpl = (
            "INSERT INTO {} (id, embedding, payload) VALUES (%s, %s::vector, %s::jsonb) "
            "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, payload = EXCLUDED.payload"
        )
        stmt = sql.SQL(upsert_tmpl).format(quoted) if sql is not None else upsert_tmpl.format(quoted)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            rows = [
                (
                    str(ids[i]),
                    "[" + ",".join(f"{v:.6f}" for v in factors[i]) + "]",
                    json.dumps(payloads[i]) if payloads is not None else "{}",
                )
                for i in range(start, end)
            ]
            cur.executemany(stmt, rows)
        conn.commit()
    finally:
        cur.close()
    return n


def _export_chromadb(
    factors: np.ndarray,
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    if recreate:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
    col = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "ip"})
    n = factors.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        col.upsert(
            ids=[str(ids[i]) for i in range(start, end)],
            embeddings=factors[start:end].tolist(),
            metadatas=[payloads[i] for i in range(start, end)] if payloads else None,
        )
    return n


def _export_pinecone(
    factors: np.ndarray,
    index: Any,
    _collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    _recreate: bool,
    **_kw: Any,
) -> int:
    """Export to a Pinecone Index object."""
    n = factors.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        recs = []
        for i in range(start, end):
            entry: dict[str, Any] = {"id": str(ids[i]), "values": factors[i].tolist()}
            if payloads and i < len(payloads):
                entry["metadata"] = payloads[i]
            recs.append(entry)
        index.upsert(vectors=recs)
    return n


def _weaviate_v4_collection(client: Any, collection_name: str, recreate: bool) -> Any:
    if recreate:
        try:
            client.collections.delete(collection_name)
        except Exception:
            pass
        return client.collections.create(name=collection_name)
    if client.collections.exists(collection_name):
        return client.collections.get(collection_name)
    return client.collections.create(name=collection_name)


def _export_weaviate(
    factors: np.ndarray,
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    _batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    n = factors.shape[0]
    if hasattr(client, "collections"):
        col = _weaviate_v4_collection(client, collection_name, recreate)
        with col.batch.dynamic() as batch:
            for i in range(n):
                props = payloads[i] if payloads and i < len(payloads) else {}
                batch.add_object(properties=props, vector=factors[i].tolist(), uuid=str(ids[i]))
    else:
        with client.batch as batch:
            for i in range(n):
                props = payloads[i] if payloads and i < len(payloads) else {}
                batch.add_data_object(
                    data_object=props,
                    class_name=collection_name,
                    vector=factors[i].tolist(),
                    uuid=str(ids[i]),
                )
    return n


def _export_weaviate_multi(
    named_vectors: dict[str, np.ndarray],
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    _batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export named vectors to Weaviate v4."""
    if not hasattr(client, "collections"):
        raise NotImplementedError("Multi-vector export requires Weaviate v4 client (with client.collections API).")
    n = next(iter(named_vectors.values())).shape[0]
    col = _weaviate_v4_collection(client, collection_name, recreate)
    with col.batch.dynamic() as batch:
        for i in range(n):
            props = payloads[i] if payloads and i < len(payloads) else {}
            batch.add_object(
                properties=props,
                vector={name: mat[i].tolist() for name, mat in named_vectors.items()},
                uuid=str(ids[i]),
            )
    return n


def _export_milvus(
    factors: np.ndarray,
    collection: Any,
    _collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    _recreate: bool,
    **_kw: Any,
) -> int:
    """Export to a pymilvus Collection object (must already be created)."""
    n = factors.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        cols: list[Any] = [[ids[i] for i in range(start, end)], factors[start:end].tolist()]
        if payloads:
            cols.append([json.dumps(payloads[i]) for i in range(start, end)])
        collection.insert(cols)
    collection.flush()
    return n


def _export_elasticsearch(
    factors: np.ndarray,
    client: Any,
    index_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export to Elasticsearch or OpenSearch using kNN dense_vector fields."""
    n, d = factors.shape
    if recreate:
        try:
            client.indices.delete(index=index_name)
        except Exception:
            pass
        client.indices.create(
            index=index_name,
            body={
                "mappings": {
                    "properties": {
                        "embedding": {"type": "dense_vector", "dims": d, "index": True, "similarity": "dot_product"},
                        "payload": {"type": "object", "enabled": False},
                    }
                }
            },
        )
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ops: list[Any] = []
        for i in range(start, end):
            ops.append({"index": {"_index": index_name, "_id": str(ids[i])}})
            doc: dict[str, Any] = {"embedding": factors[i].tolist()}
            if payloads and i < len(payloads):
                doc["payload"] = payloads[i]
            ops.append(doc)
        client.bulk(body=ops)
    return n


def _export_mongodb(
    factors: np.ndarray,
    db: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export to MongoDB Atlas (expects a pymongo.database.Database)."""
    if recreate:
        db.drop_collection(collection_name)
    col = db[collection_name]
    n = factors.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        docs = []
        for i in range(start, end):
            doc: dict[str, Any] = {"_id": ids[i], "embedding": factors[i].tolist()}
            if payloads and i < len(payloads):
                doc["payload"] = payloads[i]
            docs.append(doc)
        col.insert_many(docs, ordered=False)
    return n


def _export_lancedb(
    factors: np.ndarray,
    db: Any,
    table_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export to LanceDB (expects a lancedb.DBConnection)."""
    pa = importlib.import_module("pyarrow")
    n, d = factors.shape

    def _chunk_table(start: int, end: int) -> Any:
        chunk = np.ascontiguousarray(factors[start:end], dtype=np.float32)
        vecs = pa.FixedSizeListArray.from_arrays(pa.array(chunk.ravel(), type=pa.float32()), d)
        cols: dict[str, Any] = {"id": [str(x) for x in ids[start:end]], "vector": vecs}
        if payloads is not None:
            cols["payload"] = [json.dumps(payloads[i]) for i in range(start, end)]
        return pa.table(cols)

    if recreate:
        try:
            db.drop_table(table_name)
        except Exception:
            pass
    first = min(batch_size, n)
    table = db.create_table(table_name, _chunk_table(0, first))
    for start in range(first, n, batch_size):
        table.add(_chunk_table(start, min(start + batch_size, n)))
    return n


def _export_typesense(
    factors: np.ndarray,
    client: Any,
    collection_name: str,
    ids: list[Any],
    payloads: list[dict[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    **_kw: Any,
) -> int:
    """Export to Typesense (expects a typesense.Client)."""
    n, d = factors.shape
    if recreate:
        try:
            client.collections[collection_name].delete()
        except Exception:
            pass
        client.collections.create(
            {
                "name": collection_name,
                "fields": [
                    {"name": "id", "type": "string"},
                    {"name": "vec", "type": "float[]", "num_dim": d},
                    {"name": "payload", "type": "object", "optional": True},
                ],
            }
        )
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        docs = []
        for i in range(start, end):
            doc: dict[str, Any] = {"id": str(ids[i]), "vec": factors[i].tolist()}
            if payloads and i < len(payloads):
                doc["payload"] = payloads[i]
            docs.append(doc)
        client.collections[collection_name].documents.import_(docs, {"action": "upsert"})
    return n


_SINGLE_HANDLERS: dict[str, Any] = {
    "qdrant": _export_qdrant,
    "meilisearch": _export_meilisearch,
    "pgvector": _export_pgvector,
    "chromadb": _export_chromadb,
    "pinecone": _export_pinecone,
    "weaviate": _export_weaviate,
    "milvus": _export_milvus,
    "elasticsearch": _export_elasticsearch,
    "mongodb": _export_mongodb,
    "lancedb": _export_lancedb,
    "typesense": _export_typesense,
}

_MULTI_HANDLERS: dict[str, Any] = {
    "qdrant": _export_qdrant_multi,
    "meilisearch": _export_meilisearch_multi,
    "weaviate": _export_weaviate_multi,
}


def export_vectors(
    factors: np.ndarray,
    client: Any,
    collection_name: str = "item_factors",
    *,
    ids: list[Any] | np.ndarray | None = None,
    payloads: list[dict[str, Any]] | None = None,
    batch_size: int = 1000,
    recreate: bool | None = None,
    **kwargs: Any,
) -> int:
    """Upload factor vectors to a vector database.

    The backend is **auto-detected** from the ``client`` object type.

    Parameters
    ----------
    factors : ndarray of shape (n, d)
        The latent factor matrix (e.g. ``model.item_factors``).
    client
        An initialized vector DB client or database connection:

        - ``qdrant_client.QdrantClient``
        - ``meilisearch.Client``
        - ``psycopg2.connection`` or ``psycopg.Connection`` (pgvector)
        - ``chromadb.Client`` / ``chromadb.PersistentClient``
        - ``pinecone.Index``
        - ``weaviate.Client`` / ``weaviate.WeaviateClient``
        - ``pymilvus.Collection``
        - ``elasticsearch.Elasticsearch`` / ``opensearchpy.OpenSearch``
        - ``pymongo.database.Database`` (MongoDB Atlas)
        - ``lancedb.DBConnection``
        - ``typesense.Client``
    collection_name : str
        Target collection/index/table name.
    ids : list or ndarray, optional
        Point/document IDs. Defaults to ``range(n)``.
    payloads : list[dict], optional
        Optional metadata per vector (e.g. item names, categories).
    batch_size : int
        Upload batch size.
    recreate : bool | None, default=None
        If True, drop and recreate the collection/table. Defaults to ``False``
        for Meilisearch (to avoid wiping live indexes) and ``True`` for all
        other backends.
    **kwargs
        Backend-specific options (e.g. ``distance="Cosine"`` for Qdrant).

    Returns
    -------
    int
        Number of vectors uploaded.

    Examples
    --------
    pgvector (PostgreSQL)::

        import psycopg2
        conn = psycopg2.connect("dbname=mydb")
        rusket.export_vectors(model.item_factors, conn, "item_embeddings")

    Qdrant::

        from qdrant_client import QdrantClient
        rusket.export_vectors(model.item_factors, QdrantClient("localhost"))

    ChromaDB::

        import chromadb
        client = chromadb.PersistentClient("./chroma_db")
        rusket.export_vectors(model.item_factors, client, "items")
    """
    mat = np.ascontiguousarray(factors, dtype=np.float32)
    id_list = _prepare_ids(mat.shape[0], ids, payloads)
    backend = _detect_backend(client)
    eff_recreate = (backend != "meilisearch") if recreate is None else bool(recreate)
    return _SINGLE_HANDLERS[backend](
        mat, client, collection_name, id_list, payloads, batch_size, eff_recreate, **kwargs
    )


def export_multi_vectors(
    named_vectors: dict[str, np.ndarray],
    client: Any,
    collection_name: str = "item_factors",
    *,
    ids: list[Any] | np.ndarray | None = None,
    payloads: list[dict[str, Any]] | None = None,
    batch_size: int = 1000,
    recreate: bool | None = None,
    **kwargs: Any,
) -> int:
    """Upload multiple named vector spaces to a vector database.

    Instead of fusing embeddings client-side, this exports each embedding
    space as a separate named vector, allowing the database to handle
    fusion / re-ranking at query time.

    Parameters
    ----------
    named_vectors : dict[str, ndarray]
        Mapping of vector space name → (n, d) embedding matrix.
        Example: ``{"cf": cf_factors, "semantic": text_vectors}``.
        All matrices must have the same number of rows.
    client
        An initialized vector DB client.  Only backends that natively
        support multiple vectors per point are accepted:

        - ``qdrant_client.QdrantClient`` (named vectors)
        - ``meilisearch.Client`` (multiple embedders)
        - ``weaviate.WeaviateClient`` (named vectors, v4)
    collection_name : str
        Target collection / index name.
    ids : list or ndarray, optional
        Point / document IDs.  Defaults to ``range(n)``.
    payloads : list[dict], optional
        Optional metadata per vector.
    batch_size : int
        Upload batch size.
    recreate : bool | None, default=None
        If True, drop and recreate the collection. Defaults to ``False`` for
        Meilisearch (to avoid wiping live indexes) and ``True`` for all other
        backends.
    **kwargs
        Backend-specific options (e.g. ``distance="Cosine"`` for Qdrant).

    Returns
    -------
    int
        Number of points uploaded.

    Raises
    ------
    ValueError
        If *named_vectors* is empty or matrices have mismatched row counts.
    NotImplementedError
        If the detected backend does not support multi-vector storage.

    Examples
    --------
    Qdrant named vectors::

        from qdrant_client import QdrantClient
        rusket.export_multi_vectors(
            {"cf": model.item_factors, "semantic": text_vectors},
            QdrantClient("localhost"),
            "hybrid_items",
        )

    Meilisearch multi-embedder::

        import meilisearch
        rusket.export_multi_vectors(
            {"cf": model.item_factors, "semantic": text_vectors},
            meilisearch.Client("http://localhost:7700"),
            "items",
        )
    """
    if not named_vectors:
        raise ValueError("named_vectors must be a non-empty dict.")
    mats: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    for name, raw in named_vectors.items():
        arr = np.ascontiguousarray(raw, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Vector matrix '{name}' must be 2-D, got ndim={arr.ndim}.")
        if n_rows is None:
            n_rows = arr.shape[0]
        elif arr.shape[0] != n_rows:
            raise ValueError(f"Row count mismatch: first matrix has {n_rows} rows, '{name}' has {arr.shape[0]} rows.")
        mats[name] = arr
    assert n_rows is not None
    id_list = _prepare_ids(n_rows, ids, payloads)
    backend = _detect_backend(client)
    if backend not in _MULTI_BACKENDS:
        raise NotImplementedError(
            f"Backend '{backend}' does not support multi-vector storage. "
            f"Supported backends for multi-vector export: {sorted(_MULTI_BACKENDS)}."
        )
    eff_recreate = (backend != "meilisearch") if recreate is None else bool(recreate)
    return _MULTI_HANDLERS[backend](
        mats, client, collection_name, id_list, payloads, batch_size, eff_recreate, **kwargs
    )
