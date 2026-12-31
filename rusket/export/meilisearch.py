"""Safe Meilisearch vector export and hybrid retrieval utilities.

Provides non-destructive document merge exports (``update_documents`` by
default), ``userProvided`` embedder registration that preserves sibling
embedders, catalog-wide MIPS-to-Cosine dual CF export (``cf_mips`` for
retrieval and L2-normalized ``cf_cos`` for ``/similar``), and
:class:`MeilisearchRetriever` for filter-safe reranking and multi-search RRF
fusion. Optional dependencies (``meilisearch``, ``numpy``) are imported lazily.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

_DEFAULT_TIMEOUT_MS = 30_000
_DEFAULT_SEMANTIC_ID_FIELD = "semantic_ids"


def _get_field(obj: Any, *names: str) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _is_index_not_found(exc: Exception) -> bool:
    return (
        getattr(exc, "code", None) == "index_not_found"
        or getattr(exc, "status_code", None) == 404
        or "index_not_found" in str(exc).lower()
    )


def _is_real_array(value: Any, *, ndim: int | None = None) -> bool:
    if value is None:
        return False
    arr_ndim = getattr(value, "ndim", None)
    if isinstance(arr_ndim, int) and not isinstance(arr_ndim, bool):
        return ndim is None or arr_ndim == ndim
    return isinstance(value, (list, tuple)) and ndim == 1


def _extract_task_uid(task: Any) -> int | str | None:
    if task is None:
        return None
    uid: Any = None
    if isinstance(task, Mapping):
        uid = task.get("taskUid", task.get("task_uid", task.get("uid")))
    else:
        for attr in ("task_uid", "taskUid", "uid"):
            candidate = getattr(task, attr, None)
            if isinstance(candidate, (int, str)) and not isinstance(candidate, bool):
                uid = candidate
                break
    return uid if isinstance(uid, (int, str)) and not isinstance(uid, bool) else None


def _format_task_error(error: Any) -> str:
    if error is None:
        return ""
    if isinstance(error, Mapping):
        return str(error.get("message") or error.get("code") or error)
    return str(getattr(error, "message", None) or getattr(error, "code", None) or error)


def _wait_for_task(client: Any, task: Any, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> Any:
    """Wait for a Meilisearch task and raise ``RuntimeError`` on failure."""
    uid = _extract_task_uid(task)
    if uid is None:
        return task
    wait_fn = getattr(client, "wait_for_task", None)
    result = wait_fn(uid, timeout_in_ms=timeout_ms) if callable(wait_fn) else task
    status = _get_field(result, "status")
    if isinstance(status, str):
        norm = status.lower()
        if norm in ("failed", "canceled", "cancelled"):
            err = _format_task_error(_get_field(result, "error"))
            raise RuntimeError(f"Meilisearch task {uid} {norm}{f': {err}' if err else ''}")
        if norm != "succeeded" and callable(wait_fn):
            raise RuntimeError(f"Meilisearch task {uid} did not succeed (status={status!r}).")
    return result


def _read_setting(index: Any, getter_name: str, settings_key: str, types: type[Any] | tuple[type[Any], ...]) -> Any:
    """Read a setting from a dedicated index getter or ``get_settings()``."""
    for method_name, from_settings in ((getter_name, False), ("get_settings", True)):
        fn = getattr(index, method_name, None)
        if not callable(fn):
            continue
        try:
            raw = fn()
        except Exception as exc:
            if _is_index_not_found(exc):
                return None
            raise
        if from_settings:
            if isinstance(raw, Mapping) and isinstance(raw.get(settings_key), types):
                return raw[settings_key]
        elif isinstance(raw, types):
            return raw
    return None


def _apply_setting(
    index: Any, client: Any, updater_name: str, settings_key: str, value: Any, *, wait: bool, timeout_ms: int
) -> None:
    updater = getattr(index, updater_name, None)
    settings_updater = getattr(index, "update_settings", None)
    task: Any = None
    if callable(updater):
        task = updater(value)
    elif callable(settings_updater):
        task = settings_updater({settings_key: value})
    if wait and task is not None:
        _wait_for_task(client, task, timeout_ms=timeout_ms)


def _validate_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")


def _coerce_finite_matrix(matrix: Any, name: str) -> np.ndarray:
    import numpy as np

    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Vector matrix '{name}' must be 2-D, got ndim={arr.ndim}.")
    if arr.shape[1] <= 0:
        raise ValueError(f"Vector matrix '{name}' must have at least 1 column, got shape={arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector matrix '{name}' contains non-finite values (NaN or Inf).")
    return arr


def _coerce_finite_vector_1d(vector: Any, name: str, expected_len: int | None = None) -> np.ndarray:
    import numpy as np

    arr = np.ascontiguousarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Vector '{name}' must be 1-D, got ndim={arr.ndim}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"Length mismatch for '{name}': expected {expected_len}, got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector '{name}' contains non-finite values (NaN or Inf).")
    return arr


def _coerce_ids(n: int, ids: Sequence[Any] | np.ndarray | None) -> list[Any]:
    if ids is None:
        return list(range(n))
    if isinstance(ids, (str, bytes)):
        raise TypeError("ids must be a sequence of document IDs, not a string or bytes.")
    tolist = getattr(ids, "tolist", None)
    ids_list = list(tolist()) if callable(tolist) and not isinstance(ids, (list, tuple)) else list(ids)
    if len(ids_list) != n:
        raise ValueError(f"Length mismatch: expected {n} ids, got {len(ids_list)}.")
    return ids_list


def _validate_payloads(n: int, payloads: Sequence[Mapping[str, Any]] | None) -> None:
    if payloads is not None and len(payloads) != n:
        raise ValueError(f"Length mismatch: expected {n} payloads, got {len(payloads)}.")


def _validate_semantic_id_tokens(n: int, semantic_id_tokens: Sequence[Sequence[str]] | None) -> None:
    if semantic_id_tokens is None:
        return
    if isinstance(semantic_id_tokens, (str, bytes)):
        raise TypeError("semantic_id_tokens must be a sequence of token sequences, not a string or bytes.")
    if len(semantic_id_tokens) != n:
        raise ValueError(f"Length mismatch: expected {n} semantic_id_tokens rows, got {len(semantic_id_tokens)}.")
    for idx, row in enumerate(semantic_id_tokens):
        if isinstance(row, (str, bytes)):
            raise TypeError(f"semantic_id_tokens[{idx}] must be a sequence of tokens, not a string or bytes.")


def _serialize_embedder_config(cfg: Any) -> Any:
    if isinstance(cfg, Mapping):
        return dict(cfg)
    model_dump = getattr(cfg, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return cfg


def _ensure_user_provided_embedders(
    index: Any,
    client: Any,
    dims_by_name: Mapping[str, int],
    distributions: Mapping[str, Mapping[str, float]] | None = None,
    wait: bool = True,
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Register missing ``userProvided`` embedders while preserving siblings."""
    raw = _read_setting(index, "get_embedders", "embedders", Mapping)
    existing = {str(k): _serialize_embedder_config(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}
    merged = dict(existing)
    added = False

    for name, dim in dims_by_name.items():
        expected_dim = int(dim)
        if expected_dim <= 0:
            raise ValueError(f"Embedder '{name}' dimension must be positive, got {dim!r}.")
        if name in existing:
            cfg = existing[name]
            src, cur_dim = _get_field(cfg, "source"), _get_field(cfg, "dimensions")
            if src != "userProvided":
                raise ValueError(
                    f"Existing embedder '{name}' has source={src!r}; expected 'userProvided'. "
                    "Refusing to overwrite incompatible embedder."
                )
            if isinstance(cur_dim, bool) or cur_dim != expected_dim:
                raise ValueError(
                    f"Existing embedder '{name}' has dimensions={cur_dim!r}; expected {expected_dim}. "
                    "Refusing to overwrite incompatible embedder."
                )
            continue
        entry: dict[str, Any] = {"source": "userProvided", "dimensions": expected_dim}
        if distributions is not None and name in distributions:
            entry["distribution"] = dict(distributions[name])
        merged[name] = entry
        added = True

    if added:
        _apply_setting(index, client, "update_embedders", "embedders", merged, wait=wait, timeout_ms=timeout_ms)
    return merged


def _ensure_filterable_attributes(
    index: Any, client: Any, attrs: Sequence[str], *, wait: bool, timeout_ms: int
) -> None:
    requested = list(dict.fromkeys(str(a) for a in attrs))
    if not requested:
        return
    raw = _read_setting(index, "get_filterable_attributes", "filterableAttributes", (list, tuple, set))
    if raw is not None:
        existing = [str(a) for a in raw]
        merged = list(dict.fromkeys([*existing, *requested]))
        if len(merged) == len(existing):
            return
    else:
        merged = requested
    _apply_setting(
        index, client, "update_filterable_attributes", "filterableAttributes", merged, wait=wait, timeout_ms=timeout_ms
    )


def _strip_from_explicit_searchable_attributes(
    index: Any, client: Any, field: str, *, wait: bool, timeout_ms: int
) -> None:
    """Remove *field* from explicit ``searchableAttributes`` (never alters ``['*']``)."""
    raw = _read_setting(index, "get_searchable_attributes", "searchableAttributes", (list, tuple))
    if raw is None:
        return
    attrs = [str(a) for a in raw]
    if attrs == ["*"] or field not in attrs:
        return
    updated = [a for a in attrs if a != field]
    _apply_setting(
        index, client, "update_searchable_attributes", "searchableAttributes", updated, wait=wait, timeout_ms=timeout_ms
    )


def _prepare_dual_cf_vectors(
    item_factors: Any, *, item_biases: Any | None = None, max_norm: float | None = None, headroom: float = 1.05
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    import numpy as np

    from .alignment import l2_normalize_rows, mips_to_cosine_items

    factors = _coerce_finite_matrix(item_factors, "item_factors")
    n, d = factors.shape
    biases = _coerce_finite_vector_1d(item_biases, "item_biases", expected_len=n) if item_biases is not None else None
    has_bias = biases is not None
    if n == 0:
        out_dim = d + (2 if has_bias else 1)
        m_norm = float(max_norm) if max_norm is not None else 0.0
        return np.empty((0, out_dim), dtype=np.float32), np.empty((0, d), dtype=np.float32), m_norm, has_bias
    cf_mips, m_norm = mips_to_cosine_items(factors, item_biases=biases, max_norm=max_norm, headroom=headroom)
    return cf_mips, l2_normalize_rows(factors), float(m_norm), has_bias


def _recreate_index(client: Any, collection_name: str, primary_key: str, *, wait: bool, timeout_ms: int) -> None:
    try:
        del_task = client.delete_index(collection_name)
    except Exception as exc:
        if not _is_index_not_found(exc):
            raise
        del_task = None
    if wait and del_task is not None:
        _wait_for_task(client, del_task, timeout_ms=timeout_ms)
    create_task = client.create_index(collection_name, {"primaryKey": primary_key})
    if wait and create_task is not None:
        _wait_for_task(client, create_task, timeout_ms=timeout_ms)


def _sync_docs_and_settings(
    client: Any,
    collection_name: str,
    n: int,
    ids_list: list[Any],
    *,
    named_vectors: Mapping[str, np.ndarray] | None,
    payloads: Sequence[Mapping[str, Any]] | None,
    batch_size: int,
    recreate: bool,
    replace_documents: bool,
    primary_key: str,
    wait: bool,
    timeout_ms: int,
    distributions: Mapping[str, Mapping[str, float]] | None,
    filterable_attributes: Sequence[str] | None,
    semantic_id_tokens: Sequence[Sequence[str]] | None,
    semantic_id_field: str,
) -> int:
    _validate_batch_size(batch_size)
    _validate_payloads(n, payloads)
    _validate_semantic_id_tokens(n, semantic_id_tokens)
    if recreate:
        _recreate_index(client, collection_name, primary_key, wait=wait, timeout_ms=timeout_ms)
    index = client.index(collection_name)
    if named_vectors:
        dims = {name: int(mat.shape[1]) for name, mat in named_vectors.items()}
        _ensure_user_provided_embedders(
            index, client, dims, distributions=distributions, wait=wait, timeout_ms=timeout_ms
        )
    eff_filterable = list(filterable_attributes or ())
    if semantic_id_tokens is not None and semantic_id_field not in eff_filterable:
        eff_filterable.append(semantic_id_field)
    if eff_filterable:
        _ensure_filterable_attributes(index, client, eff_filterable, wait=wait, timeout_ms=timeout_ms)
    if semantic_id_tokens is not None:
        _strip_from_explicit_searchable_attributes(index, client, semantic_id_field, wait=wait, timeout_ms=timeout_ms)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch: list[dict[str, Any]] = []
        for i in range(start, end):
            doc: dict[str, Any] = dict(payloads[i]) if payloads is not None else {}
            doc[primary_key] = ids_list[i]
            if named_vectors is not None:
                doc["_vectors"] = {name: mat[i].tolist() for name, mat in named_vectors.items()}
            if semantic_id_tokens is not None:
                doc[semantic_id_field] = [str(tok) for tok in semantic_id_tokens[i]]
            batch.append(doc)
        if replace_documents:
            task = index.add_documents(batch) if primary_key == "id" else index.add_documents(batch, primary_key)
        else:
            task = index.update_documents(batch, primary_key)
        if wait and task is not None:
            _wait_for_task(client, task, timeout_ms=timeout_ms)
    return n


def export_meilisearch_multi(
    named_vectors: Mapping[str, Any],
    client: Any,
    collection_name: str,
    *,
    ids: Sequence[Any] | np.ndarray | None = None,
    payloads: Sequence[Mapping[str, Any]] | None = None,
    batch_size: int = 1000,
    recreate: bool = False,
    replace_documents: bool = False,
    primary_key: str = "id",
    wait: bool = True,
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    distributions: Mapping[str, Mapping[str, float]] | None = None,
    filterable_attributes: Sequence[str] | None = None,
    semantic_id_tokens: Sequence[Sequence[str]] | None = None,
    semantic_id_field: str = _DEFAULT_SEMANTIC_ID_FIELD,
) -> int:
    """Export multiple named ``userProvided`` embedders via merge by default.

    Parameters
    ----------
    named_vectors : Mapping[str, Any]
        Mapping of embedder name to 2-D finite float matrix ``(n, d)``.
    client : Any
        Initialized Meilisearch client.
    collection_name : str
        Target Meilisearch index UID.
    ids, payloads, batch_size, recreate, replace_documents, primary_key, wait,
    timeout_ms, distributions, filterable_attributes, semantic_id_tokens,
    semantic_id_field
        Optional export controls. Defaults to ``recreate=False`` and
        ``replace_documents=False`` (calls ``index.update_documents``).

    Returns
    -------
    int
        Number of documents exported.

    Raises
    ------
    ValueError
        On empty, mismatched, non-finite inputs or incompatible embedders.
    RuntimeError
        If an awaited Meilisearch task fails or is canceled.
    """
    if not named_vectors:
        raise ValueError("named_vectors must be a non-empty mapping.")
    coerced: dict[str, np.ndarray] = {}
    n: int | None = None
    for name, mat in named_vectors.items():
        arr = _coerce_finite_matrix(mat, name)
        if n is None:
            n = int(arr.shape[0])
        elif int(arr.shape[0]) != n:
            raise ValueError(f"Row count mismatch: first matrix has {n} rows, '{name}' has {arr.shape[0]} rows.")
        coerced[name] = arr
    assert n is not None
    return _sync_docs_and_settings(
        client,
        collection_name,
        n,
        _coerce_ids(n, ids),
        named_vectors=coerced,
        payloads=payloads,
        batch_size=batch_size,
        recreate=recreate,
        replace_documents=replace_documents,
        primary_key=primary_key,
        wait=wait,
        timeout_ms=timeout_ms,
        distributions=distributions,
        filterable_attributes=filterable_attributes,
        semantic_id_tokens=semantic_id_tokens,
        semantic_id_field=semantic_id_field,
    )


def export_meilisearch(
    factors: Any,
    client: Any,
    collection_name: str = "item_factors",
    *,
    ids: Sequence[Any] | np.ndarray | None = None,
    payloads: Sequence[Mapping[str, Any]] | None = None,
    batch_size: int = 1000,
    recreate: bool = False,
    replace_documents: bool = False,
    embedder_name: str = "default",
    primary_key: str = "id",
    wait: bool = True,
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    distributions: Mapping[str, Mapping[str, float]] | None = None,
    filterable_attributes: Sequence[str] | None = None,
    semantic_id_tokens: Sequence[Sequence[str]] | None = None,
    semantic_id_field: str = _DEFAULT_SEMANTIC_ID_FIELD,
    mips_to_cosine: bool = False,
    item_biases: Any | None = None,
    max_norm: float | None = None,
    headroom: float = 1.05,
) -> int:
    """Export one vector matrix to a Meilisearch ``userProvided`` embedder.

    Parameters
    ----------
    factors : Any
        2-D finite float matrix ``(n, d)``.
    client : Any
        Initialized Meilisearch client.
    collection_name : str, default="item_factors"
        Target Meilisearch index UID.
    embedder_name : str, default="default"
        Target embedder name.
    mips_to_cosine : bool, default=False
        Apply one catalog-wide MIPS-to-Cosine transform before batching.
    item_biases : Any | None, default=None
        Optional 1-D item biases (requires ``mips_to_cosine=True``).
    max_norm : float | None, default=None
        Optional precomputed norm bound ``M``.
    headroom : float, default=1.05
        Safety multiplier applied when computing ``M`` automatically.

    Returns
    -------
    int
        Number of documents exported.
    """
    import numpy as np

    arr = _coerce_finite_matrix(factors, embedder_name)
    if item_biases is not None and not mips_to_cosine:
        raise ValueError("item_biases requires mips_to_cosine=True.")
    if mips_to_cosine:
        from .alignment import mips_to_cosine_items

        biases = (
            _coerce_finite_vector_1d(item_biases, "item_biases", expected_len=int(arr.shape[0]))
            if item_biases is not None
            else None
        )
        if arr.shape[0] == 0:
            arr = np.empty((0, int(arr.shape[1]) + (2 if biases is not None else 1)), dtype=np.float32)
        else:
            arr, _m_norm = mips_to_cosine_items(arr, item_biases=biases, max_norm=max_norm, headroom=headroom)
    return export_meilisearch_multi(
        {embedder_name: arr},
        client,
        collection_name,
        ids=ids,
        payloads=payloads,
        batch_size=batch_size,
        recreate=recreate,
        replace_documents=replace_documents,
        primary_key=primary_key,
        wait=wait,
        timeout_ms=timeout_ms,
        distributions=distributions,
        filterable_attributes=filterable_attributes,
        semantic_id_tokens=semantic_id_tokens,
        semantic_id_field=semantic_id_field,
    )


def export_meilisearch_dual_cf(
    client: Any,
    collection_name: str,
    item_factors: Any,
    *,
    ids: Sequence[Any] | np.ndarray | None = None,
    payloads: Sequence[Mapping[str, Any]] | None = None,
    item_biases: Any | None = None,
    max_norm: float | None = None,
    headroom: float = 1.05,
    mips_embedder: str = "cf_mips",
    cos_embedder: str = "cf_cos",
    primary_key: str = "id",
    batch_size: int = 1000,
    recreate: bool = False,
    wait: bool = True,
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    filterable_attributes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export paired ``cf_mips`` and ``cf_cos`` embedders non-destructively.

    Parameters
    ----------
    client : Any
        Initialized Meilisearch client.
    collection_name : str
        Target Meilisearch index UID.
    item_factors : Any
        2-D finite float matrix ``(n_items, dim)``.
    mips_embedder, cos_embedder : str
        Embedder names for MIPS-to-Cosine retrieval and L2-normalized ``/similar``.

    Returns
    -------
    dict[str, Any]
        ``{"count", "max_norm", "cf_mips_dim", "cf_cos_dim", "has_bias"}``.
    """
    if mips_embedder == cos_embedder:
        raise ValueError("mips_embedder and cos_embedder must be distinct.")
    cf_mips, cf_cos, m_norm, has_bias = _prepare_dual_cf_vectors(
        item_factors, item_biases=item_biases, max_norm=max_norm, headroom=headroom
    )
    count = export_meilisearch_multi(
        {mips_embedder: cf_mips, cos_embedder: cf_cos},
        client,
        collection_name,
        ids=ids,
        payloads=payloads,
        batch_size=batch_size,
        recreate=recreate,
        replace_documents=False,
        primary_key=primary_key,
        wait=wait,
        timeout_ms=timeout_ms,
        filterable_attributes=filterable_attributes,
    )
    return {
        "count": count,
        "max_norm": m_norm,
        "cf_mips_dim": int(cf_mips.shape[1]),
        "cf_cos_dim": int(cf_cos.shape[1]),
        "has_bias": has_bias,
    }


from .meilisearch_retriever import MeilisearchRetriever  # noqa: E402, F401
