from __future__ import annotations

import time
import typing
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from .._internal._compat import to_dataframe
from .._internal._dependencies import import_optional_dependency
from .._internal._type_utils import detect_dataframe_type, try_import_polars

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    from pyspark.sql import DataFrame as SparkDataFrame

    from .._internal._compat import DataFrame


def _spark_to_pandas(spark_df: Any, pd: Any) -> Any:
    if hasattr(spark_df, "toArrow"):
        return spark_df.toArrow().to_pandas(types_mapper=pd.ArrowDtype)
    return spark_df.toPandas()


def _convert_back(result_pd: Any, df_type: str, orig_data: Any, *, cast_bool: bool) -> Any:
    if df_type == "pandas":
        return result_pd
    if cast_bool:
        frame = result_pd.astype(bool)
    elif hasattr(result_pd, "sparse"):
        frame = result_pd.sparse.to_dense()
    else:
        frame = result_pd
    if df_type == "pyarrow":
        pa = import_optional_dependency("pyarrow")
        return pa.Table.from_pandas(frame)
    if df_type == "polars":
        pl = import_optional_dependency("polars")
        return pl.from_pandas(frame)
    if df_type == "spark":
        pa = import_optional_dependency("pyarrow")
        return orig_data.sparkSession.createDataFrame(pa.Table.from_pandas(frame))
    return result_pd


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
    df_type = detect_dataframe_type(data)

    if df_type == "pyarrow":
        try:
            pl = import_optional_dependency("polars")
            pdf = pl.from_arrow(typing.cast("Any", data)).to_pandas()
        except ImportError:
            pdf = typing.cast("Any", data).to_pandas()
        out = _from_dataframe(pdf, transaction_col, item_col, min_item_count=min_item_count, verbose=verbose)
        return _convert_back(out, "pyarrow", data, cast_bool=True)

    if df_type == "spark":
        spark_df: Any = data
        if min_item_count > 1:
            if verbose:
                print(f"[{time.strftime('%X')}] Spark: Filtering items with < {min_item_count} occurrences...")
            F = import_optional_dependency("pyspark.sql.functions", "pyspark")
            ic = item_col or spark_df.columns[1]
            valid = spark_df.groupBy(ic).count().filter(F.col("count") >= min_item_count).select(ic)
            spark_df = spark_df.join(valid, on=ic, how="inner").select(*spark_df.columns)
        pd = import_optional_dependency("pandas")
        pdf = _spark_to_pandas(spark_df, pd)
        out = _from_dataframe(pdf, transaction_col, item_col, min_item_count=1, verbose=verbose)
        return _convert_back(out, "spark", spark_df, cast_bool=True)

    coerced = to_dataframe(data)
    if isinstance(coerced, (list, tuple)):
        return _from_list(coerced, min_item_count=min_item_count, verbose=verbose)

    pl, has_polars = try_import_polars()
    if has_polars and pl is not None and isinstance(coerced, pl.DataFrame):
        out = _from_dataframe(
            coerced.to_pandas(), transaction_col, item_col, min_item_count=min_item_count, verbose=verbose
        )
        return _convert_back(out, "polars", coerced, cast_bool=True)

    pd = import_optional_dependency("pandas")
    if isinstance(coerced, pd.DataFrame):
        return _from_dataframe(coerced, transaction_col, item_col, min_item_count=min_item_count, verbose=verbose)

    raise TypeError(f"Expected a Pandas/Polars/Spark/PyArrow DataFrame or list of lists, got {type(coerced)}")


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

    pd = import_optional_dependency("pandas")
    df_type = detect_dataframe_type(data)

    if df_type in ("pyarrow", "polars"):
        pdf = typing.cast("Any", data).to_pandas()
    elif df_type == "spark":
        pdf = _spark_to_pandas(data, pd)
    elif isinstance(data, pd.DataFrame):
        pdf = data
    else:
        raise TypeError(f"Expected a Pandas/Polars/Spark/PyArrow DataFrame, got {type(data)}")

    cols = list(pdf.columns)
    if len(cols) < 3:
        raise ValueError(f"DataFrame must have at least 3 columns when rating_col is set, got {len(cols)}: {cols}")
    u_col = user_col or str(cols[0])
    i_col = item_col or str(cols[1])
    for label, col in (("User", u_col), ("Item", i_col), ("Rating", rating_col)):
        if col not in pdf.columns:
            raise ValueError(f"{label} column '{col}' not found. Available columns: {cols}")

    if min_item_count > 1:
        counts = pdf[i_col].value_counts()
        pdf = pdf.loc[pdf[i_col].isin(counts[counts >= min_item_count].index)]

    if not pdf.empty:
        mask = pdf[u_col].notna() & pdf[i_col].notna() & pdf[rating_col].notna()
        if not bool(mask.all()):
            pdf = pdf.loc[mask]

    if pdf.empty:
        result_pd = pd.DataFrame()
    else:
        u_codes, u_uniques = pd.factorize(pdf[u_col], sort=False)
        i_codes, i_uniques = pd.factorize(pdf[i_col], sort=True)
        vals = pdf[rating_col].to_numpy(dtype=np.float32, copy=False)
        csr = sp.csr_matrix(
            (vals, (u_codes.astype(np.int64), i_codes.astype(np.int64))),
            shape=(len(u_uniques), len(i_uniques)),
        )
        csr.sum_duplicates()
        result_pd = pd.DataFrame.sparse.from_spmatrix(csr, columns=[str(c) for c in i_uniques])

    return _convert_back(result_pd, df_type, data, cast_bool=False)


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
        df, transaction_col=transaction_col, item_col=item_col, min_item_count=min_item_count, verbose=verbose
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
        table, transaction_col=transaction_col, item_col=item_col, min_item_count=min_item_count, verbose=verbose
    )


def _from_list(
    transactions: Sequence[Sequence[str | int]],
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    import numpy as np
    from scipy import sparse as sp

    pd = import_optional_dependency("pandas")
    t0 = time.perf_counter() if verbose else 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Extracting unique items from list of lists...")

    if min_item_count > 1:
        counts: Counter[Any] = Counter()
        for txn in transactions:
            counts.update(txn)
        kept = {it for it, c in counts.items() if c >= min_item_count}
    else:
        kept = {it for txn in transactions for it in txn}

    sorted_items = sorted(kept, key=lambda x: (isinstance(x, str), x))
    to_col = {it: i for i, it in enumerate(sorted_items)}

    n_txn, n_items = len(transactions), len(sorted_items)
    if verbose:
        print(f"[{time.strftime('%X')}] Found {n_items:,} unique items. Building COO coordinates...")

    rows: list[int] = []
    cols: list[int] = []
    it_seq: Any = enumerate(transactions)
    if verbose:
        try:
            from tqdm.auto import tqdm

            it_seq = tqdm(it_seq, total=n_txn, desc="Transactions")
        except ImportError:
            pass

    for r, txn in it_seq:
        for item in txn:
            c = to_col.get(item)
            if c is not None:
                rows.append(r)
                cols.append(c)

    csr = sp.csr_matrix(
        (np.ones(len(rows), dtype=bool), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))),
        shape=(n_txn, n_items),
    )
    out = pd.DataFrame.sparse.from_spmatrix(csr, columns=[str(x) for x in sorted_items]).astype(
        pd.SparseDtype("bool", fill_value=False)
    )
    if verbose:
        print(f"[{time.strftime('%X')}] CSR generation completed in {time.perf_counter() - t0:.2f}s.")
    return out


def _from_dataframe(
    df: pd.DataFrame,
    transaction_col: str | None,
    item_col: str | None,
    min_item_count: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    import numpy as np
    from scipy import sparse as sp

    pd = import_optional_dependency("pandas")
    t0 = time.perf_counter() if verbose else 0.0
    if verbose:
        print(f"[{time.strftime('%X')}] Parameterizing from DataFrame (shape={df.shape})...")

    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError(f"DataFrame must have at least 2 columns (transaction id + item), got {len(cols)}: {cols}")
    t_col = transaction_col or str(cols[0])
    i_col = item_col or str(cols[1])
    if t_col not in df.columns:
        raise ValueError(f"Transaction column '{t_col}' not found. Available columns: {cols}")
    if i_col not in df.columns:
        raise ValueError(f"Item column '{i_col}' not found. Available columns: {cols}")

    valid = df[t_col].notna() & df[i_col].notna()
    if not bool(valid.all()):
        df = df.loc[valid]
    if df.empty:
        return pd.DataFrame()

    # Factorize transactions before item pruning so emptied transactions stay in support denominator.
    t_codes, _ = pd.factorize(df[t_col], sort=False)
    n_txn = int(t_codes.max()) + 1 if len(t_codes) > 0 else 0

    if min_item_count > 1:
        if verbose:
            print(f"[{time.strftime('%X')}] Pandas: Filtering items with < {min_item_count} occurrences...")
        vc = df[i_col].value_counts()
        keep = df[i_col].isin(list(vc[vc >= min_item_count].index)).to_numpy()
        df = df.loc[keep]
        t_codes = t_codes[keep]

    if df.empty:
        return pd.DataFrame(index=range(n_txn))

    i_codes, i_uniques = pd.factorize(df[i_col], sort=True)
    csr = sp.csr_matrix(
        (np.ones(len(t_codes), dtype=np.int32), (t_codes.astype(np.int64), i_codes.astype(np.int64))),
        shape=(n_txn, len(i_uniques)),
    )
    csr.sum_duplicates()
    csr.data = np.minimum(csr.data, 1).astype(np.int8)

    out = pd.DataFrame.sparse.from_spmatrix(csr, columns=[str(c) for c in i_uniques]).astype(
        pd.SparseDtype("bool", fill_value=False)
    )
    if verbose:
        print(f"[{time.strftime('%X')}] DataFrame parameterization completed in {time.perf_counter() - t0:.2f}s.")
    return out


def _arrow_stream_to_binary_csr(stream: Any, t_col: str, i_col: str) -> tuple[Any, list[str]]:
    import numpy as np
    from scipy import sparse as sp

    from .. import _rusket as _rust

    indptr, indices, _vals, _row_labels, col_labels = _rust.arrow_to_csr(stream, t_col, i_col, None)
    n_rows = max(0, len(indptr) - 1)
    csr = sp.csr_matrix(
        (np.ones(len(indices), dtype=np.int8), np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
        shape=(n_rows, len(col_labels)),
    )
    csr.data = np.minimum(csr.data, 1)
    return csr, list(col_labels)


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
    import numpy as np
    from scipy import sparse as sp

    if isinstance(data, (str, Path)):
        pa = import_optional_dependency("pyarrow")
        pq = import_optional_dependency("pyarrow.parquet", "pyarrow")
        pf = pq.ParquetFile(str(data))
        cols = pf.schema_arrow.names
        t_col = transaction_col or cols[0]
        i_col = item_col or cols[1]
        schema = pa.schema([pf.schema_arrow.field(t_col), pf.schema_arrow.field(i_col)])
        reader = pa.RecordBatchReader.from_batches(
            schema, pf.iter_batches(batch_size=chunk_size, columns=[t_col, i_col])
        )
        return _arrow_stream_to_binary_csr(reader, t_col, i_col)

    if hasattr(data, "__arrow_c_stream__"):
        col_names = getattr(data, "column_names", None)
        if col_names is None:
            col_names = getattr(data, "columns", None)
        if col_names is None:
            schema = getattr(data, "schema", None)
            col_names = getattr(schema, "names", None)
        if col_names is None:
            raise ValueError("Cannot infer column names from Arrow stream; pass a Table/DataFrame/Relation.")
        cols = list(col_names)
        return _arrow_stream_to_binary_csr(data, transaction_col or str(cols[0]), item_col or str(cols[1]))

    coerced = to_dataframe(data)
    pd = import_optional_dependency("pandas")
    df = coerced.to_pandas() if detect_dataframe_type(coerced) == "polars" else coerced

    cols = list(df.columns)
    t_col = transaction_col or str(cols[0])
    i_col = item_col or str(cols[1])

    valid = df[t_col].notna() & df[i_col].notna()
    if not bool(valid.all()):
        df = df.loc[valid]
    if df.empty:
        return sp.csr_matrix((0, 0), dtype=np.int8), []

    i_codes_all, i_uniques = pd.factorize(df[i_col], sort=True)
    item_names = [str(c) for c in i_uniques]
    txn_map: dict[Any, int] = {}
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []

    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        chunk_t = df[t_col].iloc[start:end].to_numpy()
        r_ids = np.empty(len(chunk_t), dtype=np.int64)
        for k, t in enumerate(chunk_t):
            idx = txn_map.get(t)
            if idx is None:
                idx = len(txn_map)
                txn_map[t] = idx
            r_ids[k] = idx
        row_parts.append(r_ids)
        col_parts.append(i_codes_all[start:end].astype(np.int64, copy=False))

    all_r = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int64)
    all_c = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int64)
    csr = sp.csr_matrix(
        (np.ones(len(all_r), dtype=np.int32), (all_r, all_c)),
        shape=(len(txn_map), len(i_uniques)),
    )
    csr.sum_duplicates()
    csr.data = np.minimum(csr.data, 1).astype(np.int8)
    return csr, item_names
