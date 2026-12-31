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
        csr = sp.csr_matrix(interactions, dtype=dtype if dtype is not None else np.float32)
        copied = True
    elif getattr(interactions, "format", None) == "csr":
        csr = interactions
        copied = False
    elif hasattr(interactions, "tocsr"):
        csr = interactions.tocsr()
        copied = csr is not interactions
    else:
        csr = sp.csr_matrix(interactions, dtype=dtype if dtype is not None else np.float32)
        copied = True

    if dtype is not None and csr.dtype != dtype:
        csr = csr.astype(dtype, copy=True)
        copied = True

    if csr.nnz < nnz_limit:
        needs_sum = not csr.has_canonical_format
        needs_zero = bool(csr.data.size > 0 and np.any(csr.data == 0))
        if needs_sum or needs_zero:
            if not copied:
                csr = csr.copy()
            if needs_sum:
                csr.sum_duplicates()
            if needs_zero or (needs_sum and csr.data.size > 0 and np.any(csr.data == 0)):
                csr.eliminate_zeros()

    return csr


def top_n_finite(scores: Any, n: int, *, index_dtype: Any) -> tuple[Any, Any]:
    """Return top-``n`` finite entries from 1-D ``scores`` sorted descending.

    Breaks ties by ascending index and returns empty arrays when ``n <= 0`` or
    no finite entries remain (for example when all items were masked to ``-inf``).
    """
    import numpy as np

    if n <= 0 or scores.size == 0:
        return np.array([], dtype=index_dtype), np.array([], dtype=np.float32)

    valid = np.flatnonzero(np.isfinite(scores))
    if valid.size == 0:
        return np.array([], dtype=index_dtype), np.array([], dtype=np.float32)

    order = np.argsort(-scores[valid], kind="stable")[:n]
    top_n = valid[order]
    return top_n.astype(index_dtype), scores[top_n].astype(np.float32)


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

    if hasattr(df, "sparse"):
        if not isinstance(df.columns[0], str) and df.columns[0] != 0:
            raise ValueError(
                "Due to current limitations in Pandas, "
                "if the sparse format has integer column names,"
                "names, please make sure they either start "
                "with `0` or cast them as string column names: "
                "`df.columns = [str(i) for i in df.columns`]."
            )

    # Fast path: all bool columns
    if null_values:
        mask = df.apply(lambda col: col.apply(lambda x: pd.isna(x) or isinstance(x, bool)))
        if isinstance(mask, pd.Series):
            all_bools = bool(mask.all())
        else:
            all_bools = bool(mask.all().all())  # type: ignore[reportAttributeAccessIssue]
    else:
        all_bools = bool(df.dtypes.apply(pd.api.types.is_bool_dtype).all())

    if not all_bools:
        warnings.warn(
            "DataFrames with non-bool types result in worse computational "
            "performance and their support might be discontinued in the future. "
            "Please use a DataFrame with bool type",
            DeprecationWarning,
            stacklevel=3,
        )

        has_nans = pd.isna(df).any().any()  # type: ignore[union-attr]
        if null_values and not has_nans:
            warnings.warn(
                "null_values=True is inefficient when there are no NaN values "
                "in the DataFrame. Set null_values=False for faster output.",
                stacklevel=3,
            )
        if not null_values and has_nans:
            raise ValueError("NaN values are not permitted in the DataFrame when null_values=False.")

        if hasattr(df, "sparse"):
            if df.size == 0:
                values = df.values
            else:
                values = df.sparse.to_coo().tocoo().data
        else:
            values = df.values

        if null_values:
            is_na = pd.isna(values)
            arr = np.asarray(values, dtype=object) if hasattr(values, "dtype") and values.dtype == object else values
            valid = is_na | (np.where(is_na, 0, arr) == 0) | (np.where(is_na, 0, arr) == 1)
            idxs = np.where(~valid)
        else:
            idxs = np.where((values != 1) & (values != 0))

        if len(idxs[0]) > 0:
            val = values[tuple(loc[0] for loc in idxs)]
            if null_values:
                s = f"The allowed values for a DataFrame are True, False, 0, 1, NaN. Found value {val}"
            else:
                s = f"The allowed values for a DataFrame are True, False, 0, 1. Found value {val}"
            raise ValueError(s)
