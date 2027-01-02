from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


def canonicalize_csr(
    interactions: Any,
    *,
    dtype: Any = None,
    nnz_limit: int = 1_000_000_000,
) -> Any:
    """Return a canonical CSR matrix without mutating the caller's matrix.

    Accepts SciPy sparse matrices or dense NumPy arrays. For matrices with
    ``nnz < nnz_limit``, sums duplicate ``(row, col)`` entries (which also
    sorts column indices) and eliminates explicit zeros. Copies before mutating
    if ``interactions`` is already a CSR matrix.
    """
    import numpy as np
    import scipy.sparse as sp

    if isinstance(interactions, np.ndarray):
        csr = sp.csr_matrix(interactions, dtype=dtype or np.float32)
        owned = True
    elif getattr(interactions, "format", None) == "csr":
        csr = interactions
        owned = False
    elif hasattr(interactions, "tocsr"):
        csr = interactions.tocsr()
        owned = csr is not interactions
    else:
        csr = sp.csr_matrix(interactions, dtype=dtype or np.float32)
        owned = True

    if dtype is not None and csr.dtype != dtype:
        csr = csr.astype(dtype, copy=True)
        owned = True

    if csr.nnz < nnz_limit:
        needs_sum = not csr.has_canonical_format
        has_zero = bool(csr.data.size > 0 and np.any(csr.data == 0))
        if needs_sum or has_zero:
            if not owned:
                csr = csr.copy()
            if needs_sum:
                csr.sum_duplicates()
            if has_zero or (needs_sum and csr.data.size > 0 and np.any(csr.data == 0)):
                csr.eliminate_zeros()

    return csr


def top_n_finite(scores: Any, n: int, *, index_dtype: Any) -> tuple[Any, Any]:
    """Return top-``n`` finite entries from 1-D ``scores`` sorted descending.

    Breaks ties by ascending index and returns empty arrays when ``n <= 0`` or
    no finite entries remain (for example when all items were masked to ``-inf``).
    """
    import numpy as np

    if n <= 0 or scores.size == 0:
        return np.empty(0, dtype=index_dtype), np.empty(0, dtype=np.float32)

    finite_idx = np.flatnonzero(np.isfinite(scores))
    if finite_idx.size == 0:
        return np.empty(0, dtype=index_dtype), np.empty(0, dtype=np.float32)

    # Stable sort on negated scores breaks ties by ascending index since finite_idx is sorted.
    order = np.argsort(-scores[finite_idx], kind="stable")[:n]
    chosen = finite_idx[order]
    return chosen.astype(index_dtype), scores[chosen].astype(np.float32)


def valid_input_check(df: pd.DataFrame, null_values: bool = False) -> None:
    """Validate a one-hot / boolean DataFrame before running FP-Growth.

    Parameters
    ----------
    df:
        Input DataFrame.  Allowed values: 0/1 or True/False (and NaN if
        ``null_values=True``).
    null_values:
        Whether NaN values are allowed in *df*.
    """
    import numpy as np

    from ._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    if df is None:
        return
    if f"{type(df)}" == "<class 'pandas.core.frame.SparseDataFrame'>":
        raise TypeError(
            "SparseDataFrame support has been deprecated in pandas 1.0 "
            "and is no longer supported. "
            "Please see the pandas migration guide at "
            "https://pandas.pydata.org/pandas-docs/"
            "stable/user_guide/sparse.html#sparse-data-structures "
            "for supporting sparse data in DataFrames."
        )
    if df.size == 0:
        return

    if hasattr(df, "sparse") and not isinstance(df.columns[0], str) and df.columns[0] != 0:
        raise ValueError(
            "Due to current limitations in Pandas, "
            "if the sparse format has integer column names,"
            "names, please make sure they either start "
            "with `0` or cast them as string column names: "
            "`df.columns = [str(i) for i in df.columns`]."
        )

    if null_values:
        mask = df.apply(lambda col: col.apply(lambda x: pd.isna(x) or isinstance(x, bool)))
        all_bool = bool(mask.all() if isinstance(mask, pd.Series) else mask.all().all())
    else:
        all_bool = bool(df.dtypes.apply(pd.api.types.is_bool_dtype).all())

    if all_bool:
        return

    warnings.warn(
        "DataFrames with non-bool types result in worse computational performance "
        "and their support might be discontinued in the future. Please use a DataFrame with bool type",
        DeprecationWarning,
        stacklevel=3,
    )

    has_nans = bool(pd.isna(df).any().any())  # type: ignore[union-attr]
    if null_values and not has_nans:
        warnings.warn(
            "null_values=True is inefficient when there are no NaN values in the DataFrame. "
            "Set null_values=False for faster output.",
            stacklevel=3,
        )
    if not null_values and has_nans:
        raise ValueError("NaN values are not permitted in the DataFrame when null_values=False.")

    values = df.sparse.to_coo().tocoo().data if hasattr(df, "sparse") else df.values
    if null_values:
        na_mask = pd.isna(values)
        arr = np.asarray(values, dtype=object) if getattr(values, "dtype", None) == np.dtype(object) else values
        filled = np.where(na_mask, 0, arr)
        bad_pos = np.where(~(na_mask | (filled == 0) | (filled == 1)))
    else:
        bad_pos = np.where((values != 0) & (values != 1))

    if len(bad_pos[0]) > 0:
        bad_val = values[tuple(axis[0] for axis in bad_pos)]
        allowed = "True, False, 0, 1, NaN" if null_values else "True, False, 0, 1"
        raise ValueError(f"The allowed values for a DataFrame are {allowed}. Found value {bad_val}")
