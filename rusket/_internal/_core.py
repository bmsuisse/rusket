from __future__ import annotations

import math
import time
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
    stream_obj: Any,
    row_col: str,
    col_col: str,
    val_col: str | None = None,
) -> tuple[Any, list[str], list[str]]:
    """Convert an Arrow PyCapsule stream (``__arrow_c_stream__``) into a SciPy CSR matrix.

    Returns
    -------
    tuple[scipy.sparse.csr_matrix, list[str], list[str]]
        ``(csr_matrix, row_labels, col_labels)``.
    """
    from scipy import sparse as sp

    indptr, indices, data, row_labels, col_labels = _rust.arrow_to_csr(stream_obj, row_col, col_col, val_col)
    mat = sp.csr_matrix((data, indices, indptr), shape=(len(row_labels), len(col_labels)))
    return mat, list(row_labels), list(col_labels)


def _log(verbose: int, msg: str) -> float:
    if verbose:
        print(f"[{time.strftime('%X')}] {msg}")
        return time.perf_counter()
    return 0.0


def _min_support_to_count(min_support: float, n_rows: int) -> int:
    if n_rows == 0 or min_support <= 0.0:
        return 0
    threshold = math.ceil(min_support * n_rows)
    while threshold > 1 and (threshold - 1) / n_rows >= min_support:
        threshold -= 1
    return threshold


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
        bad_mask = (arr != 0) & (arr != 1) & ~np.isnan(arr)
        if bool(bad_mask.any()):
            allowed = "True, False, 0, 1, NaN" if null_values else "True, False, 0, 1"
            raise ValueError(f"The allowed values for {label} are {allowed}. Found value {arr[bad_mask][0]}")
        cleaned = np.nan_to_num(arr, nan=0.0) if has_nan else arr
        return np.ascontiguousarray(cleaned, dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        bad_mask = (arr != 0) & (arr != 1)
        if bool(bad_mask.any()):
            raise ValueError(f"The allowed values for {label} are True, False, 0, 1. Found value {arr[bad_mask][0]}")
        return np.ascontiguousarray(arr, dtype=np.uint8)
    raise TypeError(f"Unsupported dtype {arr.dtype} for {label}; expected bool, integer 0/1, or float 0.0/1.0.")


def _mine_dense_u8(
    buf: np.ndarray,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = _log(verbose, f"Calling Rust backend ({method})...")
    raw = _RUST_DENSE[method](buf, min_count, max_len)
    if verbose:
        _log(verbose, f"Rust mining completed in {time.perf_counter() - t0:.2f}s.")
    return raw


def _mine_csr_i32(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_cols: int,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = _log(verbose, f"Calling Rust backend ({method})...")
    raw = _RUST_CSR[method](indptr, indices, n_cols, min_count, max_len)
    if verbose:
        _log(verbose, f"Rust mining completed in {time.perf_counter() - t0:.2f}s.")
    return raw


def _run_dense(
    df: pd.DataFrame,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    _log(verbose, "Converting dense DataFrame to C-contiguous uint8 array...")
    buf = np.ascontiguousarray(df.to_numpy(dtype=np.uint8, copy=False))
    return _mine_dense_u8(buf, min_count, max_len, method, verbose)


def _run_sparse(
    df: pd.DataFrame,
    n_cols: int,
    min_count: int,
    max_len: int | None,
    method: Method,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    _log(verbose, "Converting Pandas Sparse DataFrame to CSR array...")
    csr = df.sparse.to_coo().tocsr()
    csr.eliminate_zeros()
    indptr = np.asarray(csr.indptr, dtype=np.int32)
    indices = np.asarray(csr.indices, dtype=np.int32)
    return _mine_csr_i32(indptr, indices, n_cols, min_count, max_len, method, verbose)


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

    if use_colnames:
        dict_values = pa.array(col_names)
        items_pa = pa.DictionaryArray.from_arrays(pa.array(items_arr, type=pa.int32()), dict_values)
        elem_type = dict_values.type
    else:
        items_pa = pa.array(items_arr, type=pa.int32())
        elem_type = pa.int32()

    list_arr = pa.ListArray.from_arrays(pa.array(offsets_arr, type=pa.int32()), items_pa)
    frame = pd.DataFrame(
        {
            "support": supports_arr / n_rows,
            "itemsets": pd.Series(list_arr, dtype=pd.ArrowDtype(pa.list_(elem_type))),
        }
    )
    out = frame[frame["support"] >= min_support].reset_index(drop=True)
    out.attrs["num_itemsets"] = n_rows
    return out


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
    _log(verbose, "Converting Polars DataFrame to C-contiguous uint8 array...")

    if n_rows > 0 and n_cols > 0 and any(df[col].null_count() > 0 for col in df.columns):
        if not null_values:
            raise ValueError("Null/NaN values are not permitted in the Polars DataFrame when null_values=False.")
        df = df.fill_null(False)

    buf = _validate_dense_array(df.to_numpy(), null_values=null_values, label="Polars DataFrame")
    raw = _mine_dense_u8(buf, min_count, max_len, method, verbose)
    inferred_names = getattr(df, "column_names", None)
    names = column_names if column_names is not None else list(df.columns if inferred_names is None else inferred_names)
    return _build_result(raw, n_rows, min_support, names, use_colnames)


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

    _log(verbose, "Analyzing input data type...")
    df = to_dataframe(df)
    kind = type(df).__name__

    if kind == "DataFrame" and detect_dataframe_type(df) == "polars":
        return _run_polars(
            df,
            min_support,
            null_values,
            use_colnames,
            max_len,
            method,
            column_names=column_names,
            verbose=verbose,
        )

    if kind in ("csr_matrix", "csr_array"):
        n_rows, n_cols = df.shape
        min_count = _min_support_to_count(min_support, n_rows)
        _log(verbose, "Extracting CSR arrays from SciPy matrix...")
        csr = df
        if csr.has_sorted_indices is False or (hasattr(csr, "data") and np.any(csr.data == 0)):
            csr = csr.copy()
            csr.eliminate_zeros()
        indptr = np.asarray(csr.indptr, dtype=np.int32)
        indices = np.asarray(csr.indices, dtype=np.int32)
        raw = _mine_csr_i32(indptr, indices, n_cols, min_count, max_len, method, verbose)
        names = column_names if column_names is not None else [str(i) for i in range(n_cols)]
        return _build_result(raw, n_rows, min_support, names, use_colnames)

    if kind == "ndarray":
        if df.ndim != 2:
            raise ValueError(f"Expected 2-D numpy array, got {df.ndim}-D array with shape {df.shape}.")
        n_rows, n_cols = df.shape
        min_count = _min_support_to_count(min_support, n_rows)
        _log(verbose, "Validating and ensuring NumPy array is C-contiguous uint8...")
        buf = _validate_dense_array(df, null_values=null_values, label="NumPy array")
        raw = _mine_dense_u8(buf, min_count, max_len, method, verbose)
        names = column_names if column_names is not None else [str(i) for i in range(n_cols)]
        return _build_result(raw, n_rows, min_support, names, use_colnames)

    from ._dependencies import import_optional_dependency
    from ._validation import valid_input_check

    pd = import_optional_dependency("pandas")
    n_rows, n_cols = df.shape
    min_count = _min_support_to_count(min_support, n_rows)
    names = list(df.columns)

    valid_input_check(df, null_values)

    if hasattr(df, "sparse"):
        raw = _run_sparse(df, n_cols, min_count, max_len, method, verbose)
    else:
        is_binary_dtype = bool(
            df.dtypes.apply(lambda d: pd.api.types.is_bool_dtype(d) or d in (np.dtype("uint8"), np.dtype("int8"))).all()
        )
        if null_values:
            # Map NaN to False explicitly because bool(float('nan')) is True.
            df = df.fillna(False).astype(bool)
        elif not is_binary_dtype:
            df = df.astype(bool)
        raw = _run_dense(df, min_count, max_len, method, verbose)

    _log(verbose, "Assembling result DataFrame...")
    return _build_result(raw, n_rows, min_support, names, use_colnames)
