"""CUDA-accelerated operations via CuPy or PyTorch.

This module provides CUDA implementations for all rusket models:
- Gramian computation (Y^T Y)
- Factor solve via Cholesky
- Batch recommendation (matmul + top-K)
- Dense matrix multiplication
- Sparse-dense matrix multiplication (for EASE, KNN)
- Attention forward pass (for SASRec, BERT4Rec)
- Layer normalization

Falls back gracefully when no CUDA library is available.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def _get_cuda_backend() -> tuple[str, Any]:
    """Detect available CUDA backend.

    Returns
    -------
    (name, module) : tuple[str, module]
        ``("cupy", cupy)`` or ``("torch", torch)`` or raises ImportError.
    """
    try:
        cupy = importlib.import_module("cupy")
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return ("cupy", cupy)
    except Exception:
        pass

    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            return ("torch", torch)
    except Exception:
        pass

    raise ImportError(
        "No CUDA backend available. Install one of:\n"
        "  pip install cupy-cuda12x    # CuPy (recommended)\n"
        "  pip install torch           # PyTorch\n"
        "Or set use_cuda=False to use the CPU backend."
    )


def check_cuda_available() -> bool:
    """Check if a CUDA backend is available without raising."""
    try:
        _get_cuda_backend()
        return True
    except ImportError:
        return False


def get_cuda_backend_safe() -> tuple[str, Any] | None:
    """Try to get a CUDA backend, returning None on failure."""
    try:
        return _get_cuda_backend()
    except ImportError:
        return None


def _to_device(arr: np.ndarray, backend: str, lib: Any, dtype_name: str = "float32") -> Any:
    if backend == "cupy":
        return lib.asarray(arr)
    if backend == "torch":
        return lib.tensor(arr, device="cuda", dtype=getattr(lib, dtype_name))
    raise ValueError(f"Unknown backend: {backend}")


def _to_host(tensor: Any, backend: str, lib: Any) -> np.ndarray:
    return lib.asnumpy(tensor) if backend == "cupy" else tensor.cpu().numpy()


def _check_backend(backend: str) -> None:
    if backend not in ("cupy", "torch"):
        raise ValueError(f"Unknown backend: {backend}")


def gpu_gramian(factors: np.ndarray, backend: str, lib: Any) -> np.ndarray:
    """Compute Y^T Y on CUDA.

    Parameters
    ----------
    factors : ndarray of shape (n, k)
        Factor matrix (row-major).
    backend : str
        ``"cupy"`` or ``"torch"``.
    lib : module
        The CUDA library module.

    Returns
    -------
    ndarray of shape (k, k)
        The Gramian matrix, back on CPU.
    """
    _check_backend(backend)
    mat = _to_device(factors, backend, lib)
    return _to_host(mat.T @ mat, backend, lib)


def gpu_solve_cholesky(
    gramian: np.ndarray,
    interactions_yt: np.ndarray,
    regularization: float,
    backend: str,
    lib: Any,
) -> np.ndarray:
    """Solve ``(Y^T Y + λI) X^T = Y^T R^T`` on CUDA via ``linalg.solve`` (LU).

    Note: despite the legacy function name ``gpu_solve_cholesky`` (kept for
    backwards compatibility), this dispatches to ``linalg.solve`` (general LU
    factorization with partial pivoting) rather than explicit Cholesky. For a
    true Cholesky inverse see :func:`gpu_cholesky_inverse`.

    Parameters
    ----------
    gramian : ndarray (k, k)
        Pre-computed Y^T Y.
    interactions_yt : ndarray (k, n_rhs)
        Right-hand side: Y^T * (weighted interactions).
    regularization : float
        Regularization lambda.
    backend : str
        ``"cupy"`` or ``"torch"``.
    lib : module
        The CUDA library module.

    Returns
    -------
    ndarray (k, n_rhs)
        Solved factors.
    """
    _check_backend(backend)
    k = gramian.shape[0]
    eye = lib.eye(k, dtype=lib.float32) if backend == "cupy" else lib.eye(k, device="cuda", dtype=lib.float32)
    lhs = _to_device(gramian, backend, lib) + regularization * eye
    rhs = _to_device(interactions_yt, backend, lib)
    return _to_host(lib.linalg.solve(lhs, rhs), backend, lib)


def gpu_matmul(a: np.ndarray, b: np.ndarray, backend: str, lib: Any) -> np.ndarray:
    """Dense matrix multiply A @ B on CUDA.

    Parameters
    ----------
    a : ndarray (m, k)
    b : ndarray (k, n)
    backend : str
    lib : module

    Returns
    -------
    ndarray (m, n)
    """
    _check_backend(backend)
    return _to_host(_to_device(a, backend, lib) @ _to_device(b, backend, lib), backend, lib)


def gpu_score_user(user_vec: np.ndarray, item_factors: np.ndarray, backend: str, lib: Any) -> np.ndarray:
    """Compute scores for a single user against all items on CUDA.

    Parameters
    ----------
    user_vec : ndarray (d,)
        Single user factor vector.
    item_factors : ndarray (n_items, d)
        Item factor matrix.
    backend : str
    lib : module

    Returns
    -------
    ndarray (n_items,)
        Scores for each item.
    """
    _check_backend(backend)
    u = _to_device(user_vec, backend, lib)
    items = _to_device(item_factors, backend, lib)
    return _to_host(items @ u, backend, lib)


def _device_topk(scores_dev: Any, k_eff: int, backend: str, lib: Any) -> tuple[np.ndarray, np.ndarray]:
    if backend == "cupy":
        idx = lib.argsort(-scores_dev, axis=1)[:, :k_eff]
        vals = lib.take_along_axis(scores_dev, idx, axis=1)
        return lib.asnumpy(idx).astype(np.int32), lib.asnumpy(vals).astype(np.float32)
    vals, idx = lib.topk(scores_dev, k=k_eff, dim=1)
    return idx.cpu().numpy().astype(np.int32), vals.cpu().numpy().astype(np.float32)


def gpu_batch_recommend(
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    k: int,
    backend: str,
    lib: Any,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-K items for all users via chunked CUDA matmul + topk.

    Processes users in chunks of ``chunk_size`` rows to avoid OOM allocations
    when ``n_users * n_items`` is large.

    Parameters
    ----------
    user_factors : ndarray (n_users, d)
    item_factors : ndarray (n_items, d)
    k : int
        Number of items per user.
    backend : str
    lib : module
    chunk_size : int, default=1024
        Maximum number of user rows scored per GPU batch.

    Returns
    -------
    (ids, scores) : tuple of ndarrays
        ids: (n_users, k_eff), scores: (n_users, k_eff)
    """
    _check_backend(backend)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    n_users, n_items = user_factors.shape[0], item_factors.shape[0]
    k_eff = min(k, n_items)
    items_dev = _to_device(item_factors, backend, lib)
    out_ids = np.empty((n_users, k_eff), dtype=np.int32)
    out_scores = np.empty((n_users, k_eff), dtype=np.float32)
    for lo in range(0, n_users, chunk_size):
        hi = min(lo + chunk_size, n_users)
        u_dev = _to_device(user_factors[lo:hi], backend, lib)
        ids_blk, sc_blk = _device_topk(u_dev @ items_dev.T, k_eff, backend, lib)
        out_ids[lo:hi] = ids_blk
        out_scores[lo:hi] = sc_blk
    return out_ids, out_scores


def gpu_topk(
    scores: np.ndarray,
    k: int,
    backend: str,
    lib: Any,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-K selection per row on CUDA, chunked by rows to prevent OOM.

    Parameters
    ----------
    scores : ndarray (n, m)
        Score matrix.
    k : int
        Number of top entries per row.
    backend : str
    lib : module
    chunk_size : int, default=1024
        Maximum number of rows transferred per GPU batch.

    Returns
    -------
    (ids, top_scores) : tuple of ndarrays
        ids: (n, k_eff), top_scores: (n, k_eff)
    """
    _check_backend(backend)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    n_rows, n_cols = scores.shape
    k_eff = min(k, n_cols)
    out_ids = np.empty((n_rows, k_eff), dtype=np.int32)
    out_scores = np.empty((n_rows, k_eff), dtype=np.float32)
    for lo in range(0, n_rows, chunk_size):
        hi = min(lo + chunk_size, n_rows)
        s_dev = _to_device(scores[lo:hi], backend, lib)
        ids_blk, sc_blk = _device_topk(s_dev, k_eff, backend, lib)
        out_ids[lo:hi] = ids_blk
        out_scores[lo:hi] = sc_blk
    return out_ids, out_scores


def gpu_cholesky_inverse(
    gram: np.ndarray,
    regularization: float,
    backend: str,
    lib: Any,
) -> np.ndarray:
    """Invert (G + λI) via Cholesky decomposition on CUDA.

    Parameters
    ----------
    gram : ndarray (n, n)
        Gram matrix.
    regularization : float
        Regularization lambda.
    backend : str
    lib : module

    Returns
    -------
    ndarray (n, n)
        Inverted matrix.
    """
    n = gram.shape[0]
    gram64 = gram.astype(np.float64)
    if backend == "cupy":
        eye = lib.eye(n, dtype=lib.float64)
        inv = lib.linalg.solve(lib.asarray(gram64) + regularization * eye, eye)
        return lib.asnumpy(inv).astype(np.float32)
    if backend == "torch":
        reg_mat = lib.tensor(gram64, device="cuda", dtype=lib.float64) + regularization * lib.eye(
            n, device="cuda", dtype=lib.float64
        )
        chol = lib.linalg.cholesky(reg_mat)
        return lib.cholesky_inverse(chol).cpu().numpy().astype(np.float32)
    raise ValueError(f"Unknown backend: {backend}")


def gpu_sparse_dense_matmul(
    sparse_data: np.ndarray,
    sparse_indices: np.ndarray,
    sparse_indptr: np.ndarray,
    shape: tuple[int, int],
    dense: np.ndarray,
    backend: str,
    lib: Any,
) -> np.ndarray:
    """Sparse CSR × dense matrix multiply on CUDA.

    Parameters
    ----------
    sparse_data, sparse_indices, sparse_indptr : ndarrays
        CSR components of the sparse matrix.
    shape : tuple[int, int]
        Shape of the sparse matrix (rows, cols).
    dense : ndarray
        Dense matrix to multiply with.
    backend : str
    lib : module

    Returns
    -------
    ndarray
        Result of sparse @ dense.
    """
    if backend == "cupy":
        cusp = importlib.import_module("cupyx.scipy.sparse")
        sp_gpu = cusp.csr_matrix(
            (
                lib.asarray(sparse_data.astype(np.float32)),
                lib.asarray(sparse_indices.astype(np.int32)),
                lib.asarray(sparse_indptr.astype(np.int32)),
            ),
            shape=shape,
        )
        return lib.asnumpy(sp_gpu @ lib.asarray(dense.astype(np.float32)))
    if backend == "torch":
        import scipy.sparse as sp

        coo = sp.csr_matrix(
            (sparse_data.astype(np.float32), sparse_indices.astype(np.int32), sparse_indptr),
            shape=shape,
        ).tocoo()
        idx_t = lib.tensor(np.vstack([coo.row, coo.col]).astype(np.int64), device="cuda")
        val_t = lib.tensor(coo.data.astype(np.float32), device="cuda")
        sp_gpu = lib.sparse_coo_tensor(idx_t, val_t, size=shape).to_sparse_csr()
        dense_t = lib.tensor(dense.astype(np.float32), device="cuda")
        return (sp_gpu @ dense_t).cpu().numpy()
    raise ValueError(f"Unknown backend: {backend}")


_get_gpu_backend = _get_cuda_backend
check_gpu_available = check_cuda_available
get_gpu_backend_safe = get_cuda_backend_safe
