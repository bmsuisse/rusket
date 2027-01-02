from __future__ import annotations

import typing
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def ensure_scalar_id(
    value: Any,
    limit: int,
    label: str,
    *,
    bad_type: type[Exception] = TypeError,
    entity: str | None = None,
) -> int:
    import numpy as np

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise bad_type(f"{label} must be an integer, got {type(value).__name__}.")
    idx = int(value)
    if idx < 0 or idx >= limit:
        ent = entity
        if ent is None and bad_type is ValueError:
            ent = {"user_id": "users", "item_id": "items"}.get(label)
        if ent is not None:
            raise ValueError(f"{label} {idx} is out of bounds for model with {limit} {ent}.")
        raise ValueError(f"{label} {idx} is out of bounds for size {limit}.")
    return idx


def ensure_nonneg_int(value: Any, label: str = "n", *, negative_msg: str | None = None) -> int:
    import numpy as np

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}.")
    iv = int(value)
    if iv < 0:
        raise ValueError(negative_msg if negative_msg is not None else f"{label} must be non-negative, got {value}.")
    return iv


def ensure_id_vec(ids: Any, limit: int, label: str, dtype: Any) -> np.ndarray:
    import numpy as np

    arr = np.asarray(ids)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1-D, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty(0, dtype=dtype)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{label} must contain integer indices, got dtype {arr.dtype}.")
    if int(arr.min()) < 0 or int(arr.max()) >= limit:
        raise ValueError(f"{label} contains indices outside [0, {limit}).")
    return np.ascontiguousarray(arr, dtype=dtype)


def aggregate_basket(items: Any, weights: Any | None, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    arr = np.asarray(items)
    if arr.ndim != 1:
        raise ValueError("items must be a 1-D sequence.")
    if arr.size == 0:
        if weights is not None:
            w = np.asarray(weights)
            if w.ndim != 1 or w.size != 0:
                raise ValueError("weights must be a 1-D sequence matching items length.")
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError("items must contain integer item indices.")
    if int(arr.min()) < 0 or int(arr.max()) >= n_items:
        raise ValueError(f"items contain indices outside [0, {n_items}).")

    if weights is None:
        uniq = np.ascontiguousarray(np.unique(arr), dtype=np.int32)
        return uniq, np.ones(uniq.size, dtype=np.float32)

    w_raw = np.asarray(weights)
    if w_raw.ndim != 1 or w_raw.size != arr.size:
        raise ValueError("weights must be a 1-D sequence matching items length.")
    if w_raw.dtype == np.bool_ or not np.issubdtype(w_raw.dtype, np.number):
        raise TypeError("weights must contain finite numeric values.")
    w_f64 = np.asarray(w_raw, dtype=np.float64)
    if not np.all(np.isfinite(w_f64)):
        raise ValueError("weights must contain only finite values.")

    uniq, inv = np.unique(arr, return_inverse=True)
    summed = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(summed, inv, w_f64)
    out_w = np.ascontiguousarray(summed, dtype=np.float32)
    if not np.all(np.isfinite(out_w)):
        raise ValueError("aggregated weights overflow float32.")
    return np.ascontiguousarray(uniq, dtype=np.int32), out_w


def resolve_csr_matrix(
    model: Any,
    interactions: Any,
    *,
    dtype: Any = None,
    canonicalize: bool = True,
    allow_refit: bool = False,
) -> tuple[Any, int, int, np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np
    from scipy import sparse as sp

    target_dtype = np.float32 if dtype is None else dtype
    if interactions is None:
        interactions = getattr(model, "_prepared_interactions", None)
        if interactions is None:
            raise ValueError("No interactions provided. Pass a matrix or use from_transactions() first.")
    if not allow_refit and model.fitted:
        raise RuntimeError("Model is already fitted. Create a new instance to refit.")

    if sp.issparse(interactions):
        if canonicalize:
            from .._internal._validation import canonicalize_csr

            csr = canonicalize_csr(interactions, dtype=target_dtype)
        else:
            csr = sp.csr_matrix(interactions, dtype=target_dtype)
    elif isinstance(interactions, np.ndarray):
        csr = sp.csr_matrix(interactions.astype(target_dtype))
        if canonicalize:
            csr.eliminate_zeros()
    else:
        raise TypeError(f"Expected scipy sparse matrix or numpy array, got {type(interactions)}")

    n_users, n_items = typing.cast(tuple[int, int], csr.shape)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    data = np.asarray(csr.data, dtype=target_dtype)
    return csr, n_users, n_items, indptr, indices, data


def read_fit_csr(model: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    ip = getattr(model, "_fit_indptr", None)
    ix = getattr(model, "_fit_indices", None)
    dt = getattr(model, "_fit_data", None)
    if ip is None:
        ip = np.zeros(int(model._n_users) + 1, dtype=np.int64)
    if ix is None:
        ix = np.empty(0, dtype=np.int32)
    if dt is None:
        dt = np.ones_like(ix, dtype=np.float32)
    return ip, ix, dt


def graph_recommend(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    user_id: int,
    n: int,
    exclude_seen: bool,
    active_items: Any | None,
    *,
    pass_n_items: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    model._require_fitted()
    uid = ensure_scalar_id(user_id, model._n_users, "user_id")
    k = ensure_nonneg_int(n, "n", negative_msg="n must be >= 0.")
    mask = model._resolve_active_mask(active_items)
    exc_ip = model._fit_indptr if exclude_seen else None
    exc_ix = model._fit_indices if exclude_seen else None
    tail: tuple[Any, ...] = (model._n_items, mask) if pass_n_items else (mask,)
    ids, scores = fn(
        *state_args,
        model._fit_indptr,
        model._fit_indices,
        model._fit_data,
        uid,
        k,
        exc_ip,
        exc_ix,
        *tail,
    )
    return np.asarray(ids), np.asarray(scores)


def graph_recommend_from_items(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    items: Any,
    n: int,
    exclude_seen: bool,
    weights: Any | None,
    active_items: Any | None,
    *,
    pass_n_items: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    model._require_fitted()
    k = ensure_nonneg_int(n, "n", negative_msg="n must be >= 0.")
    mask = model._resolve_active_mask(active_items)
    uniq, ws = aggregate_basket(items, weights, model._n_items)
    if k == 0 or uniq.size == 0 or model._n_items == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    row_ip = np.array([0, uniq.size], dtype=np.int64)
    exc_ip = row_ip if exclude_seen else None
    exc_ix = uniq if exclude_seen else None
    tail: tuple[Any, ...] = (model._n_items, mask) if pass_n_items else (mask,)
    ids, scores = fn(*state_args, row_ip, uniq, ws, 0, k, exc_ip, exc_ix, *tail)
    return np.asarray(ids), np.asarray(scores)


def graph_recommend_batch(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    user_ids: Any,
    n: int,
    exclude_seen: bool,
    active_items: Any | None,
    *,
    pass_n_items: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    model._require_fitted()
    k = ensure_nonneg_int(n, "n", negative_msg="n must be >= 0.")
    mask = model._resolve_active_mask(active_items)
    u_arr = np.ascontiguousarray(user_ids, dtype=np.int64)
    tail: tuple[Any, ...] = (model._n_items, mask) if pass_n_items else (mask,)
    ids, scores = fn(
        *state_args,
        model._fit_indptr,
        model._fit_indices,
        model._fit_data,
        u_arr,
        k,
        bool(exclude_seen),
        *tail,
    )
    return np.asarray(ids), np.asarray(scores)


def graph_similar(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    item_id: int,
    n: int,
    active_items: Any | None,
    *,
    pass_n_items: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    model._require_fitted()
    iid = ensure_scalar_id(item_id, model._n_items, "item_id")
    k = ensure_nonneg_int(n, "n", negative_msg="n must be >= 0.")
    mask = model._resolve_active_mask(active_items)
    tail: tuple[Any, ...] = (model._n_items, mask) if pass_n_items else (mask,)
    ids, scores = fn(*state_args, iid, k, *tail)
    return np.asarray(ids), np.asarray(scores)


def graph_similar_batch(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    item_ids: Any,
    n: int,
    active_items: Any | None,
    *,
    pass_n_items: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    model._require_fitted()
    k = ensure_nonneg_int(n, "n", negative_msg="n must be >= 0.")
    mask = model._resolve_active_mask(active_items)
    i_arr = ensure_id_vec(item_ids, model._n_items, "item_ids", np.int64)
    tail: tuple[Any, ...] = (model._n_items, mask) if pass_n_items else (mask,)
    ids, scores = fn(*state_args, i_arr, k, *tail)
    return np.asarray(ids), np.asarray(scores)


def graph_score_candidates(
    model: Any,
    fn: Any,
    state_args: tuple[Any, ...],
    user_id: int,
    candidate_ids: Any,
    *,
    pass_n_items: bool = False,
) -> np.ndarray:
    import numpy as np

    model._require_fitted()
    uid = ensure_scalar_id(user_id, model._n_users, "user_id")
    cands = ensure_id_vec(candidate_ids, model._n_items, "candidate_ids", np.int32)
    if cands.size == 0:
        return np.empty(0, dtype=np.float32)
    tail: tuple[Any, ...] = (model._n_items,) if pass_n_items else ()
    scores = fn(
        *state_args,
        model._fit_indptr,
        model._fit_indices,
        model._fit_data,
        uid,
        cands,
        *tail,
    )
    return np.asarray(scores, dtype=np.float32)
