from __future__ import annotations

import time
import typing
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

from .._internal._compat import to_dataframe
from .._internal._type_utils import detect_dataframe_type, try_import_polars

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    from pyspark.sql import DataFrame as SparkDataFrame

    from .._internal._compat import DataFrame

# ---------------------------------------------------------------------------
# Overloaded signatures — tell pyright/mypy the exact return type per input
# ---------------------------------------------------------------------------


@overload
def from_transactions(
    data: pd.DataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame: ...


@overload
def from_transactions(
    data: pl.DataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pl.DataFrame: ...


@overload
def from_transactions(
    data: SparkDataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> SparkDataFrame: ...


@overload
def from_transactions(
    data: pa.Table,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pa.Table: ...


@overload
def from_transactions(
    data: Sequence[Sequence[str | int]],
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame: ...


def from_transactions(
    data: DataFrame | Sequence[Sequence[str | int]] | Any,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> Any:
    """Convert long-format transactional data to a one-hot boolean matrix.

    The return type mirrors the input type:

    - **Polars** ``DataFrame`` → **Polars** ``DataFrame``
    - **Pandas** ``DataFrame`` → **Pandas** ``DataFrame``
    - **Spark** ``DataFrame``  → **Spark**  ``DataFrame``
    - ``list[list[...]]``      → **Pandas** ``DataFrame``

    Parameters
    ----------
    data
        One of:

        - **Pandas / Polars / Spark DataFrame** with (at least) two columns:
          one for the transaction identifier and one for the item.
        - **List of lists** where each inner list contains the items of a
          single transaction, e.g. ``[["bread", "milk"], ["bread", "eggs"]]``.

    transaction_col
        Name of the column that identifies transactions.  If ``None`` the
        first column is used.  Ignored for list-of-lists input.

    item_col
        Name of the column that contains item values.  If ``None`` the
        second column is used.  Ignored for list-of-lists input.

    min_item_count
        Minimum number of times an item must appear to be included in the
        resulting one-hot-encoded matrix. Default is 1.

    Returns
    -------
    DataFrame
        A boolean DataFrame (same type as input) ready for
        :func:`rusket.fpgrowth` or :func:`rusket.eclat`.
        Column names correspond to the unique items.

    Examples
    --------
    >>> import rusket
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "order_id": [1, 1, 1, 2, 2, 3],
    ...     "item": [3, 4, 5, 3, 5, 8],
    ... })
    >>> ohe = rusket.from_transactions(df)
    >>> freq = rusket.fpgrowth(ohe, min_support=0.5, use_colnames=True)
    """
    # --- PyArrow Table — zero-copy round-trip ---
    _is_arrow = detect_dataframe_type(data) == "pyarrow"

    if _is_arrow:
        from rusket._internal._dependencies import import_optional_dependency

        _pa = import_optional_dependency("pyarrow")
        try:
            _pl = import_optional_dependency("polars")
            pl_df = _pl.from_arrow(typing.cast("Any", data))
            pandas_df = pl_df.to_pandas()
        except ImportError:
            pandas_df = typing.cast("Any", data).to_pandas()
        result_pd = _from_dataframe(
            pandas_df, transaction_col, item_col, min_item_count=min_item_count, verbose=verbose
        )
        return _pa.Table.from_pandas(result_pd.astype(bool))

    # --- Spark Detection MUST happen before coercion to Polars in to_dataframe() ---
    _is_spark = detect_dataframe_type(data) == "spark"

    if _is_spark:
        if min_item_count > 1:
            if verbose:
                print(f"[{time.strftime('%X')}] Spark: Filtering items with < {min_item_count} occurrences...")
            from rusket._internal._dependencies import import_optional_dependency

            F = import_optional_dependency("pyspark.sql.functions", "pyspark")

            spark_df = typing.cast("SparkDataFrame", data)
            _itm_c = item_col or spark_df.columns[1]
            item_counts = spark_df.groupBy(_itm_c).count()
            valid_items = item_counts.filter(F.col("count") >= min_item_count).select(_itm_c)
            data = spark_df.join(valid_items, on=_itm_c, how="inner").select(*spark_df.columns)

        spark_data: Any = data
        if hasattr(spark_data, "toArrow"):
            from rusket._internal._dependencies import import_optional_dependency

            pd = import_optional_dependency("pandas")

            pandas_df = spark_data.toArrow().to_pandas(types_mapper=pd.ArrowDtype)
        else:
            pandas_df = spark_data.toPandas()

        result_pd = _from_dataframe(pandas_df, transaction_col, item_col, min_item_count=1, verbose=verbose)
        # Convert back via Arrow for efficiency
        from rusket._internal._dependencies import import_optional_dependency

        _pa = import_optional_dependency("pyarrow")

        spark = spark_data.sparkSession
        arrow_table = _pa.Table.from_pandas(result_pd.astype(bool))
        return spark.createDataFrame(arrow_table)

    # Standard coercion (coerces Spark to Polars, but we bypassed it above)
    data = to_dataframe(data)

    if isinstance(data, (list, tuple)):
        return _from_list(data, min_item_count=min_item_count, verbose=verbose)

    from rusket._internal._dependencies import import_optional_dependency

    _pl, _has_polars = try_import_polars()

    # --- Polars ---
    if _has_polars and isinstance(data, _pl.DataFrame):
        pandas_df = data.to_pandas()  # type: ignore[union-attr]
        result_pd = _from_dataframe(
            pandas_df, transaction_col, item_col, min_item_count=min_item_count, verbose=verbose
        )
        return _pl.from_pandas(result_pd.astype(bool))

    _pd = import_optional_dependency("pandas")

    # --- Pandas ---
    if isinstance(data, _pd.DataFrame):
        return _from_dataframe(
            typing.cast("Any", data), transaction_col, item_col, min_item_count=min_item_count, verbose=verbose
        )

    raise TypeError(f"Expected a Pandas/Polars/Spark/PyArrow DataFrame or list of lists, got {type(data)}")


@overload
def from_ratings(
    data: pd.DataFrame,
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame: ...


@overload
def from_ratings(
    data: pl.DataFrame,
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pl.DataFrame: ...


@overload
def from_ratings(
    data: SparkDataFrame,
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> SparkDataFrame: ...


@overload
def from_ratings(
    data: pa.Table,
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pa.Table: ...


@overload
def from_ratings(
    data: Sequence[Sequence[str | int]],
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame: ...


def from_ratings(
    data: DataFrame | Sequence[Sequence[str | int]] | Any,
    user_col: str | None = None,
    item_col: str | None = None,
    rating_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> Any:
    """Convert long-format user/item/rating data to a matrix.

    When ``rating_col`` is ``None``, behaves like :func:`from_transactions`
    and returns a boolean one-hot matrix. When ``rating_col`` is specified,
    returns a float32 user-by-item matrix populated with the rating values
    (summing duplicate user-item entries).
    """
    if rating_col is None:
        return from_transactions(
            data=data,
            transaction_col=user_col,
            item_col=item_col,
            min_item_count=min_item_count,
            verbose=verbose,
        )

    import numpy as np
    from scipy import sparse as sp

    from rusket._internal._dependencies import import_optional_dependency

    _pd = import_optional_dependency("pandas")
    df_type = detect_dataframe_type(data)

    pandas_df: Any
    if df_type == "pyarrow":
        _pa = import_optional_dependency("pyarrow")
        pandas_df = typing.cast("Any", data).to_pandas()
    elif df_type == "spark":
        if hasattr(data, "toArrow"):
            pandas_df = typing.cast("Any", data).toArrow().to_pandas(types_mapper=_pd.ArrowDtype)
        else:
            pandas_df = typing.cast("Any", data).toPandas()
    elif df_type == "polars":
        pandas_df = typing.cast("Any", data).to_pandas()
    elif isinstance(data, _pd.DataFrame):
        pandas_df = typing.cast("Any", data)
    else:
        raise TypeError(f"Expected a Pandas/Polars/Spark/PyArrow DataFrame, got {type(data)}")

    cols = list(pandas_df.columns)
    if len(cols) < 3:
        raise ValueError(f"DataFrame must have at least 3 columns when rating_col is set, got {len(cols)}: {cols}")
    u_col = user_col or str(cols[0])
    i_col = item_col or str(cols[1])
    if u_col not in pandas_df.columns:
        raise ValueError(f"User column '{u_col}' not found. Available columns: {cols}")
    if i_col not in pandas_df.columns:
        raise ValueError(f"Item column '{i_col}' not found. Available columns: {cols}")
    if rating_col not in pandas_df.columns:
        raise ValueError(f"Rating column '{rating_col}' not found. Available columns: {cols}")

    if min_item_count > 1:
        raw_counts = pandas_df[i_col].value_counts()
        valid_items_idx = raw_counts[raw_counts >= min_item_count].index
        pandas_df = pandas_df.loc[pandas_df[i_col].isin(valid_items_idx)]

    if pandas_df.empty:
        result_pd = _pd.DataFrame()
    else:
        valid_mask = pandas_df[u_col].notna() & pandas_df[i_col].notna() & pandas_df[rating_col].notna()
        if not bool(valid_mask.all()):
            pandas_df = pandas_df.loc[valid_mask]
        if pandas_df.empty:
            result_pd = _pd.DataFrame()
        else:
            u_codes, u_uniques = _pd.factorize(pandas_df[u_col], sort=False)
            i_codes, i_uniques = _pd.factorize(pandas_df[i_col], sort=True)
            vals = pandas_df[rating_col].to_numpy(dtype=np.float32, copy=False)
            csr = sp.csr_matrix(
                (vals, (u_codes.astype(np.int64), i_codes.astype(np.int64))),
                shape=(len(u_uniques), len(i_uniques)),
            )
            csr.sum_duplicates()
            result_pd = _pd.DataFrame.sparse.from_spmatrix(
                csr,
                columns=[str(c) for c in i_uniques],
            )

    if df_type == "pyarrow":
        _pa = import_optional_dependency("pyarrow")
        return _pa.Table.from_pandas(result_pd)
    if df_type == "polars":
        _pl = import_optional_dependency("polars")
        return _pl.from_pandas(result_pd)
    if df_type == "spark":
        _pa = import_optional_dependency("pyarrow")
        spark_data: Any = data
        return spark_data.sparkSession.createDataFrame(_pa.Table.from_pandas(result_pd))
    return result_pd


def from_pandas(
    df: pd.DataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    """Shorthand for ``from_transactions(df, transaction_col, item_col)``."""
    return from_transactions(
        df, transaction_col=transaction_col, item_col=item_col, min_item_count=min_item_count, verbose=verbose
    )


def from_polars(
    df: pl.DataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pl.DataFrame:
    """Shorthand for ``from_transactions(df, transaction_col, item_col)``."""
    return from_transactions(
        df, transaction_col=transaction_col, item_col=item_col, min_item_count=min_item_count, verbose=verbose
    )


def from_spark(
    df: SparkDataFrame,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> SparkDataFrame:
    """Shorthand for ``from_transactions(df, transaction_col, item_col)``."""
    return from_transactions(
        df,
        transaction_col=transaction_col,
        item_col=item_col,
        min_item_count=min_item_count,
        verbose=verbose,
    )


def from_arrow(
    table: pa.Table,
    transaction_col: str | None = None,
    item_col: str | None = None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pa.Table:
    """Convert a PyArrow Table in long format to a one-hot boolean PyArrow Table.

    This is a zero-copy-friendly shorthand for ``from_transactions(table, ...)``.  The
    input table must have at least two columns: one for the transaction identifier and
    one for the item.  The returned table has boolean columns (one per unique item).

    Parameters
    ----------
    table
        A ``pyarrow.Table`` with at least two columns (transaction id + item).
    transaction_col
        Name of the transaction-id column. Defaults to the first column.
    item_col
        Name of the item column. Defaults to the second column.
    min_item_count
        Minimum occurrences for an item to be included. Default is 1.
    verbose
        Verbosity level.

    Returns
    -------
    pyarrow.Table
        A boolean Table ready for :func:`rusket.fpgrowth` / :func:`rusket.eclat`.
    """
    return from_transactions(
        table,
        transaction_col=transaction_col,
        item_col=item_col,
        min_item_count=min_item_count,
        verbose=verbose,
    )


def _from_list(
    transactions: Sequence[Sequence[str | int]],
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    import numpy as np

    from rusket._internal._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")
    from scipy import sparse as sp

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Extracting unique items from list of lists...")
        t0 = time.perf_counter()

    if min_item_count > 1:
        from collections import Counter

        counts = Counter()  # type: ignore[var-annotated]
        for txn in transactions:
            counts.update(txn)
        all_items_set = {item for item, count in counts.items() if count >= min_item_count}
    else:
        all_items_set_any: set[Any] = set()
        for txn in transactions:
            all_items_set_any.update(txn)
        all_items_set = all_items_set_any

    all_items = sorted(all_items_set, key=lambda x: (isinstance(x, str), x))
    item_to_idx = {item: i for i, item in enumerate(all_items)}

    n_txn = len(transactions)
    n_items = len(all_items)

    if verbose:
        print(f"[{time.strftime('%X')}] Found {n_items:,} unique items. Building COO coordinates...")

    row_idx: list[int] = []
    col_idx: list[int] = []
    iterator = enumerate(transactions)
    if verbose:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, total=n_txn, desc="Transactions")
        except ImportError:
            pass

    for i, txn in iterator:
        for item in txn:
            if item in item_to_idx:
                row_idx.append(i)
                col_idx.append(item_to_idx[item])

    data = np.ones(len(row_idx), dtype=bool)
    csr = sp.csr_matrix(
        (data, (np.array(row_idx, dtype=np.int64), np.array(col_idx, dtype=np.int64))),
        shape=(n_txn, n_items),
    )

    sparse_df = pd.DataFrame.sparse.from_spmatrix(
        csr,
        columns=[str(item) for item in all_items],
    ).astype(pd.SparseDtype("bool", fill_value=False))

    if verbose:
        print(f"[{time.strftime('%X')}] CSR generation completed in {time.perf_counter() - t0:.2f}s.")

    return sparse_df


def _from_dataframe(
    df: pd.DataFrame,
    transaction_col: str | None,
    item_col: str | None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    import numpy as np

    from rusket._internal._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")
    from scipy import sparse as sp

    t0 = 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Parameterizing from DataFrame (shape={df.shape})...")
        t0 = time.perf_counter()

    cols = list(df.columns)

    if len(cols) < 2:
        raise ValueError(f"DataFrame must have at least 2 columns (transaction id + item), got {len(cols)}: {cols}")

    txn_col = transaction_col or str(cols[0])
    itm_col = item_col or str(cols[1])

    if txn_col not in df.columns:
        raise ValueError(f"Transaction column '{txn_col}' not found. Available columns: {cols}")
    if itm_col not in df.columns:
        raise ValueError(f"Item column '{itm_col}' not found. Available columns: {cols}")

    valid_mask = df[txn_col].notna() & df[itm_col].notna()
    if not bool(valid_mask.all()):
        df = df.loc[valid_mask]

    if df.empty:
        return pd.DataFrame()

    # Factorize transactions before item filtering so transactions whose items
    # are all filtered remain in the support denominator (matching list input).
    txn_codes, _txn_uniques = pd.factorize(df[txn_col], sort=False)
    n_txn = int(txn_codes.max()) + 1 if len(txn_codes) > 0 else 0

    if min_item_count > 1:
        if verbose:
            print(f"[{time.strftime('%X')}] Pandas: Filtering items with < {min_item_count} occurrences...")
        raw_counts = df[itm_col].value_counts()
        counts: Any = raw_counts
        valid_items_idx = counts[counts >= min_item_count].index
        keep_mask = df[itm_col].isin(list(valid_items_idx)).to_numpy()
        df = df.loc[keep_mask]
        txn_codes = txn_codes[keep_mask]

    if df.empty:
        return pd.DataFrame(index=range(n_txn))

    item_codes, item_uniques = pd.factorize(df[itm_col], sort=True)
    n_items = len(item_uniques)

    data = np.ones(len(txn_codes), dtype=np.int32)
    csr = sp.csr_matrix(
        (data, (txn_codes.astype(np.int64), item_codes.astype(np.int64))),
        shape=(n_txn, n_items),
    )
    csr.sum_duplicates()
    csr.data = np.minimum(csr.data, 1).astype(np.int8)

    item_names = [str(c) for c in item_uniques]
    res = pd.DataFrame.sparse.from_spmatrix(
        csr,
        columns=item_names,
    ).astype(pd.SparseDtype("bool", fill_value=False))

    if verbose:
        print(f"[{time.strftime('%X')}] DataFrame parameterization completed in {time.perf_counter() - t0:.2f}s.")

    return res


def from_transactions_csr(
    data: DataFrame | str | Any,
    transaction_col: str | None = None,
    item_col: str | None = None,
    chunk_size: int = 10_000_000,
) -> tuple[Any, list[str]]:
    """Convert long-format transactional data to a CSR matrix + column names.

    Unlike :func:`from_transactions`, this returns a raw
    ``scipy.sparse.csr_matrix`` that can be passed directly to
    :func:`rusket.fpgrowth` or :func:`rusket.eclat` — **no pandas overhead**.

    For billion-row datasets, this processes data in chunks of ``chunk_size``
    rows, keeping peak memory to one chunk + the running CSR.

    Parameters
    ----------
    data
        One of:

        - **Pandas DataFrame** with (at least) two columns.
        - **Polars DataFrame** or **Spark DataFrame** (converted internally).
        - **File path** (str / Path) to a Parquet file — read in chunks.

    transaction_col
        Name of the transaction-id column. Defaults to the first column.

    item_col
        Name of the item column. Defaults to the second column.

    chunk_size
        Number of rows per chunk. Lower values use less memory.
        Default: 10 million rows.

    Returns
    -------
    tuple[scipy.sparse.csr_matrix, list[str]]
        A CSR matrix and the list of column (item) names.  Pass directly::

            csr, names = from_transactions_csr(df)
            freq = fpgrowth(csr, min_support=0.001,
                            use_colnames=True, column_names=names)

    Examples
    --------
    >>> import rusket
    >>> csr, names = rusket.from_transactions_csr("orders.parquet")
    >>> freq = rusket.fpgrowth(csr, min_support=0.001,
    ...                        use_colnames=True, column_names=names)
    """
    from pathlib import Path

    import numpy as np
    from scipy import sparse as sp

    from .. import _rusket as _rust

    if isinstance(data, (str, Path)):
        return _from_parquet_csr(str(data), transaction_col, item_col, chunk_size)

    # Fast Rust path for any Arrow PyCapsule stream (DuckDB, PyArrow, Polars, Pandas 3+, etc.)
    if hasattr(data, "__arrow_c_stream__"):
        d_any: Any = data
        if hasattr(d_any, "column_names"):
            cols = list(d_any.column_names)
        elif hasattr(d_any, "columns"):
            cols = list(d_any.columns)
        elif hasattr(d_any, "schema") and hasattr(d_any.schema, "names"):
            cols = list(d_any.schema.names)
        else:
            raise ValueError("Cannot infer column names from Arrow stream; pass a Table/DataFrame/Relation.")
        txn_col = transaction_col or str(cols[0])
        itm_col = item_col or str(cols[1])
        indptr, indices, _vals, _row_labels, col_labels = _rust.arrow_to_csr(data, txn_col, itm_col, None)
        n_rows = max(0, len(indptr) - 1)
        n_cols = len(col_labels)
        csr = sp.csr_matrix(
            (
                np.ones(len(indices), dtype=np.int8),
                np.asarray(indices, dtype=np.int64),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(n_rows, n_cols),
        )
        csr.data = np.minimum(csr.data, 1)
        return csr, list(col_labels)

    data = to_dataframe(data)

    from rusket._internal._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    if detect_dataframe_type(data) == "polars":
        data = data.to_pandas()  # type: ignore[union-attr]

    df = data
    cols = list(df.columns)
    txn_col = transaction_col or str(cols[0])
    itm_col = item_col or str(cols[1])

    valid_mask = df[txn_col].notna() & df[itm_col].notna()
    if not bool(valid_mask.all()):
        df = df.loc[valid_mask]

    if df.empty:
        return sp.csr_matrix((0, 0), dtype=np.int8), []

    # Global ID maps across chunks so transactions spanning chunk boundaries are merged
    txn_map: dict[Any, int] = {}
    item_codes_global, item_uniques = pd.factorize(df[itm_col], sort=True)
    n_items = len(item_uniques)
    item_names = [str(c) for c in item_uniques]

    n = len(df)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk_txn = df[txn_col].iloc[start:end].to_numpy()
        chunk_item_codes = item_codes_global[start:end]

        row_ids = np.empty(len(chunk_txn), dtype=np.int64)
        for idx, t in enumerate(chunk_txn):
            mapped = txn_map.get(t)
            if mapped is None:
                mapped = len(txn_map)
                txn_map[t] = mapped
            row_ids[idx] = mapped

        row_parts.append(row_ids)
        col_parts.append(chunk_item_codes.astype(np.int64, copy=False))

    all_rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int64)
    all_cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int64)
    n_txn = len(txn_map)

    final_csr = sp.csr_matrix(
        (np.ones(len(all_rows), dtype=np.int32), (all_rows, all_cols)),
        shape=(n_txn, n_items),
    )
    final_csr.sum_duplicates()
    final_csr.data = np.minimum(final_csr.data, 1).astype(np.int8)
    return final_csr, item_names


def _from_parquet_csr(
    path: str,
    transaction_col: str | None,
    item_col: str | None,
    chunk_size: int,
) -> tuple[Any, list[str]]:
    import numpy as np
    from scipy import sparse as sp

    from rusket._internal._dependencies import import_optional_dependency

    pa = import_optional_dependency("pyarrow")
    pq = import_optional_dependency("pyarrow.parquet", "pyarrow")
    from .. import _rusket as _rust

    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    txn_col_name = transaction_col or cols[0]
    itm_col_name = item_col or cols[1]

    # Stream record batches without loading the entire Parquet file into memory
    batch_iter = pf.iter_batches(batch_size=chunk_size, columns=[txn_col_name, itm_col_name])
    schema = pa.schema([pf.schema_arrow.field(txn_col_name), pf.schema_arrow.field(itm_col_name)])
    reader = pa.RecordBatchReader.from_batches(schema, batch_iter)

    indptr, indices, _vals, _row_labels, col_labels = _rust.arrow_to_csr(reader, txn_col_name, itm_col_name, None)
    n_rows = max(0, len(indptr) - 1)
    n_cols = len(col_labels)
    final_csr = sp.csr_matrix(
        (np.ones(len(indices), dtype=np.int8), np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
        shape=(n_rows, n_cols),
    )
    final_csr.data = np.minimum(final_csr.data, 1)
    return final_csr, list(col_labels)
