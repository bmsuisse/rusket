from __future__ import annotations

import math
import time
import typing
from typing import TYPE_CHECKING, Any, Literal

from .. import _rusket as _rust
from ._compat import to_dataframe
from ._type_utils import detect_dataframe_type

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl

    from ._compat import DataFrame

Method = Literal["fpgrowth", "eclat", "fin", "lcm", "negfin"]

_RUST_DENSE = {
    "fpgrowth": _rust.fpgrowth_from_dense,
    "eclat": _rust.eclat_from_dense,
    "fin": _rust.fin_from_dense,  # type: ignore[attr-defined]
    "negfin": _rust.negfin_from_dense,  # type: ignore[attr-defined]
    "lcm": _rust.lcm_from_dense,  # type: ignore[attr-defined]
}
_RUST_CSR = {
    "fpgrowth": _rust.fpgrowth_from_csr,
    "eclat": _rust.eclat_from_csr,
    "fin": _rust.fin_from_csr,  # type: ignore[attr-defined]
    "negfin": _rust.negfin_from_csr,  # type: ignore[attr-defined]
    "lcm": _rust.lcm_from_csr,  # type: ignore[attr-defined]
}


def from_arrow_stream(
    stream_obj: Any, row_col: str, col_col: str, val_col: str | None = None
) -> tuple[Any, list[str], list[str]]:
    """Convert an Arrow PyCapsule stream (``__arrow_c_stream__``) into a SciPy CSR matrix.

    Returns
    -------
    tuple[scipy.sparse.csr_matrix, list[str], list[str]]
        ``(csr_matrix, row_labels, col_labels)``.
    """
    from scipy import sparse as sp

    indptr, indices, data, row_labels, col_labels = _rust.arrow_to_csr(stream_obj, row_col, col_col, val_col)
    csr = sp.csr_matrix(
        (data, indices, indptr),
        shape=(len(row_labels), len(col_labels)),
    )
    return csr, list(row_labels), list(col_labels)


def _run_dense(
    df: pd.DataFrame,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Converting dense DataFrame to C-contiguous uint8 array...")
        t0 = time.perf_counter()
    # `to_numpy(..., copy=False)` avoids a forced copy when the frame is already a
    # single uint8/bool block; `ascontiguousarray` then only copies (once) if the
    # resulting array isn't already C-contiguous (pandas blocks are often
    # column-major), instead of always copying via `.values` + a second copy here.
    data = np.ascontiguousarray(df.to_numpy(dtype=np.uint8, copy=False))
    if verbose:
        t1 = time.perf_counter()
        print(f"[{time.strftime('%X')}] Done in {t1 - t0:.2f}s. Calling Rust backend ({method})...")
        t0 = t1
    raw = _RUST_DENSE[method](data, min_count, max_len)
    if verbose:
        print(f"[{time.strftime('%X')}] Rust mining completed in {time.perf_counter() - t0:.2f}s.")
    return raw


def _run_sparse(
    df: pd.DataFrame,
    n_cols: int,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Converting Pandas Sparse DataFrame to CSR array...")
        t0 = time.perf_counter()
    csr = df.sparse.to_coo().tocsr()
    csr.eliminate_zeros()
    indptr = np.asarray(csr.indptr, dtype=np.int32)
    indices = np.asarray(csr.indices, dtype=np.int32)
    if verbose:
        t1 = time.perf_counter()
        print(f"[{time.strftime('%X')}] Done in {t1 - t0:.2f}s. Calling Rust backend ({method})...")
        t0 = t1
    raw = _RUST_CSR[method](indptr, indices, n_cols, min_count, max_len)
    if verbose:
        print(f"[{time.strftime('%X')}] Rust mining completed in {time.perf_counter() - t0:.2f}s.")
    return raw


def _build_result(
    raw: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_rows: int,
    min_support: float,
    col_names: list | Any,
    use_colnames: bool,
) -> pd.DataFrame:
    from ._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")
    pa = import_optional_dependency("pyarrow")

    supports_arr, offsets_arr, items_arr = raw

    if len(supports_arr) == 0:
        return pd.DataFrame(columns=["support", "itemsets"])  # type: ignore[arg-type]

    supports = supports_arr / n_rows

    if use_colnames:
        col_array = pa.array(col_names)
        items_pa = pa.DictionaryArray.from_arrays(pa.array(items_arr, type=pa.int32()), col_array)
        item_type = col_array.type
    else:
        items_pa = pa.array(items_arr, type=pa.int32())
        item_type = pa.int32()

    offsets_pa = pa.array(offsets_arr, type=pa.int32())
    list_arr = pa.ListArray.from_arrays(offsets_pa, items_pa)

    result = pd.DataFrame(
        {
            "support": supports,
            "itemsets": pd.Series(list_arr, dtype=pd.ArrowDtype(pa.list_(item_type))),
        }
    )

    filtered_df = result[result["support"] >= min_support].reset_index(drop=True)
    filtered_df.attrs["num_itemsets"] = n_rows
    return filtered_df


def _validate_dense_array(arr: np.ndarray, null_values: bool, label: str = "input") -> np.ndarray:
    """Validate a 2-D numeric/bool numpy array contains only 0/1/bool (and NaN if null_values)."""
    import numpy as np

    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array for {label}, got {arr.ndim}-D array with shape {arr.shape}.")
    if arr.dtype == np.bool_:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        has_nan = bool(np.isnan(arr).any())
        if has_nan and not null_values:
            raise ValueError(f"NaN values are not permitted in {label} when null_values=False.")
        invalid = (arr != 0) & (arr != 1) & (~np.isnan(arr))
        if bool(invalid.any()):
            bad = arr[invalid][0]
            raise ValueError(
                f"The allowed values for {label} are True, False, 0, 1"
                + (", NaN" if null_values else "")
                + f". Found value {bad}"
            )
        if has_nan:
            arr = np.nan_to_num(arr, nan=0.0)
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        invalid = (arr != 0) & (arr != 1)
        if bool(invalid.any()):
            bad = arr[invalid][0]
            raise ValueError(f"The allowed values for {label} are True, False, 0, 1. Found value {bad}")
        return np.ascontiguousarray(arr, dtype=np.uint8)
    raise TypeError(f"Unsupported dtype {arr.dtype} for {label}; expected bool, integer 0/1, or float 0.0/1.0.")


def _min_support_to_count(min_support: float, n_rows: int) -> int:
    if n_rows == 0 or min_support <= 0.0:
        return 0
    cand = math.ceil(min_support * n_rows)
    while cand > 1 and (cand - 1) / n_rows >= min_support:
        cand -= 1
    return cand


def _run_polars(
    df: pl.DataFrame,
    min_support: float,
    null_values: bool,
    use_colnames: bool,
    max_len: int | None,
    method: Method,
    column_names: list[str] | None = None,
    verbose: int = 0,
) -> pd.DataFrame:
    n_rows, n_cols = df.shape
    min_count = _min_support_to_count(min_support, n_rows)

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Converting Polars DataFrame to C-contiguous uint8 array...")
        t0 = time.perf_counter()

    # Handle null values in Polars before converting to numpy so nulls never become True
    if n_rows > 0 and n_cols > 0:
        has_nulls = any(df[c].null_count() > 0 for c in df.columns)
        if has_nulls:
            if not null_values:
                raise ValueError("Null/NaN values are not permitted in the Polars DataFrame when null_values=False.")
            df = df.fill_null(False)

    raw_arr = df.to_numpy()
    arr = _validate_dense_array(raw_arr, null_values=null_values, label="Polars DataFrame")
    if verbose:
        t1 = time.perf_counter()
        print(f"[{time.strftime('%X')}] Done in {t1 - t0:.2f}s. Calling Rust backend ({method})...")
        t0 = t1

    raw = _RUST_DENSE[method](arr, min_count, max_len)
    if verbose:
        print(
            f"[{time.strftime('%X')}] Rust mining completed in {time.perf_counter() - t0:.2f}s. Assembling DataFrame..."
        )
    raw_names = getattr(df, "column_names", None)
    if raw_names is None:
        raw_names = df.columns
    col_names = column_names if column_names is not None else list(raw_names)
    return _build_result(raw, n_rows, min_support, col_names, use_colnames)


def dispatch(
    df: DataFrame | Any,
    min_support: float,
    null_values: bool,
    use_colnames: bool,
    max_len: int | None,
    method: Method,
    column_names: list[str] | None = None,
    verbose: int = 0,
) -> pd.DataFrame:
    import numpy as np

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Analyzing input data type...")

    df = to_dataframe(df)

    t = type(df).__name__

    if t == "DataFrame" and detect_dataframe_type(df) == "polars":
        return _run_polars(
            typing.cast("pl.DataFrame", df),
            min_support,
            null_values,
            use_colnames,
            max_len,
            method,
            column_names=column_names,
            verbose=verbose,
        )

    if t in ("csr_matrix", "csr_array"):
        csr: Any = df
        n_rows, n_cols = csr.shape  # type: ignore[misc]
        min_count = _min_support_to_count(min_support, n_rows)
        if verbose:
            print(f"[{time.strftime('%X')}] Extracting CSR arrays from SciPy matrix...")
            t0 = time.perf_counter()
        # Avoid mutating the caller's CSR matrix in place
        if csr.has_sorted_indices is False or (hasattr(csr, "data") and np.any(csr.data == 0)):
            csr = csr.copy()
            csr.eliminate_zeros()
        indptr = np.asarray(csr.indptr, dtype=np.int32)  # type: ignore[misc]
        indices = np.asarray(csr.indices, dtype=np.int32)  # type: ignore[misc]
        if verbose:
            t1 = time.perf_counter()
            print(f"[{time.strftime('%X')}] Done in {t1 - t0:.2f}s. Calling Rust backend ({method})...")
            t0 = t1
        col_names = column_names if column_names is not None else [str(i) for i in range(n_cols)]
        raw = _RUST_CSR[method](indptr, indices, n_cols, min_count, max_len)
        if verbose:
            print(
                f"[{time.strftime('%X')}] Rust mining completed in {time.perf_counter() - t0:.2f}s. Assembling DataFrame..."
            )
        return _build_result(raw, n_rows, min_support, col_names, use_colnames)

    if t == "ndarray":
        df_nd = typing.cast("np.ndarray", df)
        if df_nd.ndim != 2:
            raise ValueError(f"Expected 2-D numpy array, got {df_nd.ndim}-D array with shape {df_nd.shape}.")
        n_rows, n_cols = df_nd.shape
        min_count = _min_support_to_count(min_support, n_rows)
        col_names = column_names if column_names is not None else [str(i) for i in range(n_cols)]

        if verbose:
            print(f"[{time.strftime('%X')}] Validating and ensuring Numpy array is C-contiguous uint8...")
            t0 = time.perf_counter()
        data = _validate_dense_array(df_nd, null_values=null_values, label="NumPy array")
        if verbose:
            t1 = time.perf_counter()
            print(f"[{time.strftime('%X')}] Done in {t1 - t0:.2f}s. Calling Rust backend ({method})...")
            t0 = t1

        raw = _RUST_DENSE[method](data, min_count, max_len)
        if verbose:
            print(
                f"[{time.strftime('%X')}] Rust mining completed in {time.perf_counter() - t0:.2f}s. Assembling DataFrame..."
            )
        return _build_result(raw, n_rows, min_support, col_names, use_colnames)

    df_pd = df
    n_rows, n_cols = df_pd.shape
    min_count = _min_support_to_count(min_support, n_rows)
    col_names = list(df_pd.columns)

    from ._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    from ._validation import valid_input_check

    # Validate first so invalid values (e.g. 2) are caught before we coerce
    valid_input_check(df_pd, null_values)

    # Coerce integer 0/1 DataFrames to bool to avoid DeprecationWarning on next use.
    # Skip the cast when the frame is already bool/uint8/int8 — valid_input_check()
    # just confirmed the values are 0/1 (or True/False), so re-casting here would
    # only be a wasted full-frame copy on top of the one _run_dense already does.
    _already_01_dtype = bool(
        df_pd.dtypes.apply(lambda d: pd.api.types.is_bool_dtype(d) or d in (np.dtype("uint8"), np.dtype("int8"))).all()
    )
    if not hasattr(df_pd, "sparse"):
        if null_values:
            # P0 fix: NaN must become False (absent), never True (bool(float('nan')) is True).
            df_pd = df_pd.fillna(False).astype(bool)
        elif not _already_01_dtype:
            df_pd = df_pd.astype(bool)

    if hasattr(df_pd, "sparse"):
        raw = _run_sparse(df_pd, n_cols, min_count, max_len, method, verbose)
    else:
        raw = _run_dense(df_pd, min_count, max_len, method, verbose)

    if verbose:
        print(f"[{time.strftime('%X')}] Assembling result DataFrame...")
    return _build_result(raw, n_rows, min_support, col_names, use_colnames)
