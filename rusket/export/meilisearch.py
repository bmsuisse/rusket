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

__all__ = [
    "MeilisearchRetriever",
    "export_meilisearch",
    "export_meilisearch_dual_cf",
    "export_meilisearch_multi",
]

_DEFAULT_TIMEOUT_MS = 30_000
_DEFAULT_SEMANTIC_ID_FIELD = "semantic_ids"


def _read_attr(obj: Any, *keys: str) -> Any:
    if isinstance(obj, Mapping):
        for k in keys:
            if k in obj:
                return obj[k]
        return None
    for k in keys:
        val = getattr(obj, k, None)
        if val is not None:
            return val
    return None


def _is_missing_index_error(exc: Exception) -> bool:
    return (
        getattr(exc, "code", None) == "index_not_found"
        or getattr(exc, "status_code", None) == 404
        or "index_not_found" in str(exc).lower()
    )


def _is_array_like(val: Any, *, ndim: int | None = None) -> bool:
    if val is None:
        return False
    arr_ndim = getattr(val, "ndim", None)
    if isinstance(arr_ndim, int) and not isinstance(arr_ndim, bool):
        return ndim is None or arr_ndim == ndim
    return ndim == 1 and isinstance(val, (list, tuple))


def _task_uid(task: Any) -> int | str | None:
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


def _await_task(client: Any, task: Any, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> Any:
    uid = _task_uid(task)
    if uid is None:
        return task
    waiter = getattr(client, "wait_for_task", None)
    outcome = waiter(uid, timeout_in_ms=timeout_ms) if callable(waiter) else task
    status = _read_attr(outcome, "status")
    if isinstance(status, str):
        low = status.lower()
        if low in ("failed", "canceled", "cancelled"):
            err_obj = _read_attr(outcome, "error")
            detail = str(_read_attr(err_obj, "message", "code") or err_obj) if err_obj is not None else ""
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"Meilisearch task {uid} {low}{suffix}")
        if low != "succeeded" and callable(waiter):
            raise RuntimeError(f"Meilisearch task {uid} did not succeed (status={status!r}).")
    return outcome


def _fetch_setting(
    index: Any, getter: str, settings_key: str, expected_types: type[Any] | tuple[type[Any], ...]
) -> Any:
    for method, nested in ((getter, False), ("get_settings", True)):
        fn = getattr(index, method, None)
        if not callable(fn):
            continue
        try:
            res = fn()
        except Exception as exc:
            if _is_missing_index_error(exc):
                return None
            raise
        if nested:
            if isinstance(res, Mapping) and isinstance(res.get(settings_key), expected_types):
                return res[settings_key]
        elif isinstance(res, expected_types):
            return res
    return None


def _update_setting(
    index: Any,
    client: Any,
    updater: str,
    settings_key: str,
    value: Any,
    *,
    wait: bool,
    timeout_ms: int,
) -> None:
    fn = getattr(index, updater, None)
    fallback = getattr(index, "update_settings", None)
    task: Any = None
    if callable(fn):
        task = fn(value)
    elif callable(fallback):
        task = fallback({settings_key: value})
    if wait and task is not None:
        _await_task(client, task, timeout_ms=timeout_ms)


def _as_finite_2d(matrix: Any, name: str) -> np.ndarray:
    import numpy as np

    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Vector matrix '{name}' must be 2-D, got ndim={arr.ndim}.")
    if arr.shape[1] <= 0:
        raise ValueError(f"Vector matrix '{name}' must have at least 1 column, got shape={arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector matrix '{name}' contains non-finite values (NaN or Inf).")
    return arr


def _as_finite_1d(vector: Any, name: str, expected_len: int | None = None) -> np.ndarray:
    import numpy as np

    arr = np.ascontiguousarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Vector '{name}' must be 1-D, got ndim={arr.ndim}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"Length mismatch for '{name}': expected {expected_len}, got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector '{name}' contains non-finite values (NaN or Inf).")
    return arr


def _normalize_ids(n: int, ids: Sequence[Any] | np.ndarray | None) -> list[Any]:
    if ids is None:
        return list(range(n))
    if isinstance(ids, (str, bytes)):
        raise TypeError("ids must be a sequence of document IDs, not a string or bytes.")
    to_list = getattr(ids, "tolist", None)
    out = list(to_list()) if callable(to_list) and not isinstance(ids, (list, tuple)) else list(ids)
    if len(out) != n:
        raise ValueError(f"Length mismatch: expected {n} ids, got {len(out)}.")
    return out


def _dump_embedder_cfg(cfg: Any) -> Any:
    if isinstance(cfg, Mapping):
        return dict(cfg)
    dumper = getattr(cfg, "model_dump", None)
    if callable(dumper):
        res = dumper()
        if isinstance(res, Mapping):
            return dict(res)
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
    raw = _fetch_setting(index, "get_embedders", "embedders", Mapping)
    current = {str(k): _dump_embedder_cfg(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}
    merged = dict(current)
    dirty = False

    for name, raw_dim in dims_by_name.items():
        dim = int(raw_dim)
        if dim <= 0:
            raise ValueError(f"Embedder '{name}' dimension must be positive, got {raw_dim!r}.")
        if name in current:
            cfg = current[name]
            src, cur_dim = _read_attr(cfg, "source"), _read_attr(cfg, "dimensions")
            if src != "userProvided":
                raise ValueError(
                    f"Existing embedder '{name}' has source={src!r}; expected 'userProvided'. "
                    "Refusing to overwrite incompatible embedder."
                )
            if isinstance(cur_dim, bool) or cur_dim != dim:
                raise ValueError(
                    f"Existing embedder '{name}' has dimensions={cur_dim!r}; expected {dim}. "
                    "Refusing to overwrite incompatible embedder."
                )
            continue
        spec: dict[str, Any] = {"source": "userProvided", "dimensions": dim}
        if distributions is not None and name in distributions:
            spec["distribution"] = dict(distributions[name])
        merged[name] = spec
        dirty = True

    if dirty:
        _update_setting(index, client, "update_embedders", "embedders", merged, wait=wait, timeout_ms=timeout_ms)
    return merged


def _merge_filterable(index: Any, client: Any, attrs: Sequence[str], *, wait: bool, timeout_ms: int) -> None:
    wanted = list(dict.fromkeys(str(a) for a in attrs))
    if not wanted:
        return
    raw = _fetch_setting(index, "get_filterable_attributes", "filterableAttributes", (list, tuple, set))
    if raw is not None:
        existing = [str(a) for a in raw]
        combined = list(dict.fromkeys([*existing, *wanted]))
        if len(combined) == len(existing):
            return
    else:
        combined = wanted
    _update_setting(
        index,
        client,
        "update_filterable_attributes",
        "filterableAttributes",
        combined,
        wait=wait,
        timeout_ms=timeout_ms,
    )


def _remove_from_explicit_searchable(index: Any, client: Any, field: str, *, wait: bool, timeout_ms: int) -> None:
    raw = _fetch_setting(index, "get_searchable_attributes", "searchableAttributes", (list, tuple))
    if raw is None:
        return
    attrs = [str(a) for a in raw]
    if attrs == ["*"] or field not in attrs:
        return
    cleaned = [a for a in attrs if a != field]
    _update_setting(
        index,
        client,
        "update_searchable_attributes",
        "searchableAttributes",
        cleaned,
        wait=wait,
        timeout_ms=timeout_ms,
    )


def _build_dual_cf_spaces(
    item_factors: Any,
    *,
    item_biases: Any | None = None,
    max_norm: float | None = None,
    headroom: float = 1.05,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    import numpy as np

    from .alignment import l2_normalize_rows, mips_to_cosine_items

    mat = _as_finite_2d(item_factors, "item_factors")
    n, d = mat.shape
    biases = _as_finite_1d(item_biases, "item_biases", expected_len=n) if item_biases is not None else None
    has_bias = biases is not None
    if n == 0:
        out_dim = d + (2 if has_bias else 1)
        bound = float(max_norm) if max_norm is not None else 0.0
        return np.empty((0, out_dim), dtype=np.float32), np.empty((0, d), dtype=np.float32), bound, has_bias
    cf_mips, bound = mips_to_cosine_items(mat, item_biases=biases, max_norm=max_norm, headroom=headroom)
    return cf_mips, l2_normalize_rows(mat), float(bound), has_bias


def _write_meilisearch_sync(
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
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if payloads is not None and len(payloads) != n:
        raise ValueError(f"Length mismatch: expected {n} payloads, got {len(payloads)}.")
    if semantic_id_tokens is not None:
        if isinstance(semantic_id_tokens, (str, bytes)):
            raise TypeError("semantic_id_tokens must be a sequence of token sequences, not a string or bytes.")
        if len(semantic_id_tokens) != n:
            raise ValueError(f"Length mismatch: expected {n} semantic_id_tokens rows, got {len(semantic_id_tokens)}.")
        for idx, row in enumerate(semantic_id_tokens):
            if isinstance(row, (str, bytes)):
                raise TypeError(f"semantic_id_tokens[{idx}] must be a sequence of tokens, not a string or bytes.")

    if recreate:
        try:
            del_task = client.delete_index(collection_name)
        except Exception as exc:
            if not _is_missing_index_error(exc):
                raise
            del_task = None
        if wait and del_task is not None:
            _await_task(client, del_task, timeout_ms=timeout_ms)
        mk_task = client.create_index(collection_name, {"primaryKey": primary_key})
        if wait and mk_task is not None:
            _await_task(client, mk_task, timeout_ms=timeout_ms)

    index = client.index(collection_name)
    if named_vectors:
        dims = {name: int(mat.shape[1]) for name, mat in named_vectors.items()}
        _ensure_user_provided_embedders(
            index, client, dims, distributions=distributions, wait=wait, timeout_ms=timeout_ms
        )

    filt = list(filterable_attributes or ())
    if semantic_id_tokens is not None and semantic_id_field not in filt:
        filt.append(semantic_id_field)
    if filt:
        _merge_filterable(index, client, filt, wait=wait, timeout_ms=timeout_ms)
    if semantic_id_tokens is not None:
        _remove_from_explicit_searchable(index, client, semantic_id_field, wait=wait, timeout_ms=timeout_ms)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        docs: list[dict[str, Any]] = []
        for i in range(start, end):
            doc: dict[str, Any] = dict(payloads[i]) if payloads is not None else {}
            doc[primary_key] = ids_list[i]
            if named_vectors is not None:
                doc["_vectors"] = {name: mat[i].tolist() for name, mat in named_vectors.items()}
            if semantic_id_tokens is not None:
                doc[semantic_id_field] = [str(tok) for tok in semantic_id_tokens[i]]
            docs.append(doc)
        if replace_documents:
            task = index.add_documents(docs) if primary_key == "id" else index.add_documents(docs, primary_key)
        else:
            task = index.update_documents(docs, primary_key)
        if wait and task is not None:
            _await_task(client, task, timeout_ms=timeout_ms)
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
    mats: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    for name, raw in named_vectors.items():
        arr = _as_finite_2d(raw, name)
        if n_rows is None:
            n_rows = int(arr.shape[0])
        elif int(arr.shape[0]) != n_rows:
            raise ValueError(f"Row count mismatch: first matrix has {n_rows} rows, '{name}' has {arr.shape[0]} rows.")
        mats[name] = arr
    assert n_rows is not None
    return _write_meilisearch_sync(
        client,
        collection_name,
        n_rows,
        _normalize_ids(n_rows, ids),
        named_vectors=mats,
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

    mat = _as_finite_2d(factors, embedder_name)
    if item_biases is not None and not mips_to_cosine:
        raise ValueError("item_biases requires mips_to_cosine=True.")
    if mips_to_cosine:
        from .alignment import mips_to_cosine_items

        biases = (
            _as_finite_1d(item_biases, "item_biases", expected_len=int(mat.shape[0]))
            if item_biases is not None
            else None
        )
        if mat.shape[0] == 0:
            mat = np.empty((0, int(mat.shape[1]) + (2 if biases is not None else 1)), dtype=np.float32)
        else:
            mat, _ = mips_to_cosine_items(mat, item_biases=biases, max_norm=max_norm, headroom=headroom)
    return export_meilisearch_multi(
        {embedder_name: mat},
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
    cf_mips, cf_cos, bound, has_bias = _build_dual_cf_spaces(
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
        "max_norm": bound,
        "cf_mips_dim": int(cf_mips.shape[1]),
        "cf_cos_dim": int(cf_cos.shape[1]),
        "has_bias": has_bias,
    }


from .meilisearch_retriever import MeilisearchRetriever  # noqa: E402, F401
