"""Data splitting utilities for train/test evaluation."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from .. import _rusket


def _check_test_size(test_size: float) -> None:
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be strictly between 0.0 and 1.0, got {test_size}.")


def _require_pandas_df(df: Any) -> Any:
    from .._internal._dependencies import import_optional_dependency

    pd_mod = import_optional_dependency("pandas")
    if not isinstance(df, pd_mod.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    return pd_mod


def _to_int32_column(series: Any, col_name: str) -> Any:
    import numpy as np

    arr = np.asarray(series.values)
    i32_lo, i32_hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    if arr.size == 0:
        return arr.astype(np.int32)
    if np.issubdtype(arr.dtype, np.integer):
        if int(arr.min()) < i32_lo or int(arr.max()) > i32_hi:
            raise ValueError(f"Column {col_name} values exceed int32 range.")
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column {col_name} contains NaN or Inf values.")
        if not np.all(arr == np.floor(arr)):
            raise ValueError(f"Column {col_name} must contain integer values.")
        if float(arr.min()) < i32_lo or float(arr.max()) > i32_hi:
            raise ValueError(f"Column {col_name} values exceed int32 range.")
    elif arr.dtype == object:
        for val in arr.tolist():
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"Column {col_name} must contain integer values.")
            iv = int(val)
            if iv < i32_lo or iv > i32_hi:
                raise ValueError(f"Column {col_name} values exceed int32 range.")
    elif not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Column {col_name} must be numeric/integer.")
    return arr.astype(np.int32)


def train_test_split(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    test_size: float = 0.2,
    seed: int = 42,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions into random train and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        The interaction dataframe.
    user_col : str
        Name of the user column.
    item_col : str
        Name of the item column.
    test_size : float, default=0.2
        Percentage of data to put in the test set (must satisfy ``0 < test_size < 1``).
    seed : int, default=42
        Random seed passed to the Rust backend.
    random_state : int, optional
        Deprecated alias for ``seed``. If provided, overrides ``seed``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        train_df, test_df
    """
    import numpy as np

    _require_pandas_df(df)
    _check_test_size(test_size)

    if random_state is not None:
        warnings.warn(
            "random_state is deprecated and will be removed in a future release; use seed instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        eff_seed = int(random_state)
    else:
        eff_seed = int(seed)

    row_placeholders = np.zeros(len(df), dtype=np.int32).tolist()
    train_idx, test_idx = _rusket.train_test_split(row_placeholders, test_size, eff_seed)
    return df.iloc[train_idx].copy().reset_index(drop=True), df.iloc[test_idx].copy().reset_index(drop=True)


def leave_one_out_split(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    timestamp_col: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave exactly one interaction per user for the test set.

    If a timestamp column is provided, the latest interaction is left out.
    If no timestamp is provided, a random interaction is chosen.

    Parameters
    ----------
    df : pd.DataFrame
        The interaction dataframe.
    user_col : str
        Name of the user column (must be numeric encoded to i32 ideally, or pandas int).
    item_col : str
        Name of the item column.
    timestamp_col : str, optional
        Name of the timestamp or ordering column.
    seed : int, default=42
        Random seed passed to the Rust backend when ``timestamp_col`` is None.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        train_df, test_df
    """
    import numpy as np

    _require_pandas_df(df)
    try:
        user_ids = _to_int32_column(df[user_col], user_col)
        item_ids = _to_int32_column(df[item_col], item_col)
    except ValueError as err:
        raise ValueError(
            f"Columns {user_col} and {item_col} must be numeric/integer to use leave_one_out_split."
        ) from err

    ts_list: list[int] | list[float] | None = None
    if timestamp_col is not None:
        try:
            raw_ts = np.asarray(df[timestamp_col].values)
            if np.issubdtype(raw_ts.dtype, np.integer) or np.issubdtype(raw_ts.dtype, np.datetime64):
                if raw_ts.dtype == np.uint64 and raw_ts.size > 0 and int(raw_ts.max()) > np.iinfo(np.int64).max:
                    raise ValueError(f"Column {timestamp_col} uint64 timestamps exceed int64 range.")
                ts_list = raw_ts.astype(np.int64).tolist()
            else:
                ts_list = np.asarray(raw_ts, dtype=np.float64).tolist()
        except ValueError as err:
            raise ValueError(f"Column {timestamp_col} must be numeric float to use leave_one_out_split.") from err

    train_idx, test_idx = _rusket.leave_one_out(user_ids.tolist(), item_ids.tolist(), ts_list, int(seed))
    return df.iloc[train_idx].copy().reset_index(drop=True), df.iloc[test_idx].copy().reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    timestamp_col: str,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions chronologically.

    Sorts the dataframe by timestamp and assigns the first ``1 - test_size``
    fraction to the training set and the remainder to the test set.

    Parameters
    ----------
    df : pd.DataFrame
        The interaction dataframe.
    timestamp_col : str
        Name of the timestamp column.
    test_size : float, default=0.2
        The proportion of the dataset to include in the test split.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        train_df, test_df
    """
    _check_test_size(test_size)
    ordered = df.sort_values(by=timestamp_col)
    cut = int(len(ordered) * (1.0 - test_size))
    return ordered.iloc[:cut].copy().reset_index(drop=True), ordered.iloc[cut:].copy().reset_index(drop=True)


def user_stratified_split(
    df: pd.DataFrame,
    user_col: str,
    test_size: float = 0.2,
    min_train_items: int = 1,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions stratifying by user.

    Assigns a fraction of each user's interactions to the test set, ensuring
    that at least ``min_train_items`` remain in the train set. Users with fewer
    than ``min_train_items`` interactions will have all their interactions
    in the training set.

    Parameters
    ----------
    df : pd.DataFrame
        The interaction dataframe.
    user_col : str
        Name of the user column.
    test_size : float, default=0.2
        The proportion of each user's interactions to include in the test split.
    min_train_items : int, default=1
        Minimum number of interactions a user must have in the training set.
    random_state : int or None, default=None
        Controls the shuffling applied before the split.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        train_df, test_df
    """
    import numpy as np

    _check_test_size(test_size)
    rng = np.random.default_rng(random_state)
    perm = np.arange(len(df))
    rng.shuffle(perm)
    shuffled = df.iloc[perm].reset_index(drop=True)

    train_rows: list[int] = []
    test_rows: list[int] = []
    for rows in shuffled.groupby(user_col).indices.values():
        n_total = len(rows)
        n_test = min(int(n_total * test_size), n_total - min_train_items)
        if n_test > 0:
            test_rows.extend(rows[:n_test])
            train_rows.extend(rows[n_test:])
        else:
            train_rows.extend(rows)

    return shuffled.iloc[train_rows].copy().reset_index(drop=True), shuffled.iloc[test_rows].copy().reset_index(
        drop=True
    )


def group_temporal_split(
    df: Any,
    group_col: str,
    timestamp_col: str,
    val_from: Any,
    test_from: Any,
) -> tuple[Any, Any, Any, int]:
    """Temporal whole-group train / validation / test split with zero leakage.

    Groups whose timestamps span ``val_from`` or ``test_from`` are excluded so
    that no linked documents/sessions leak across split boundaries.

    Parameters
    ----------
    df : pd.DataFrame | pl.DataFrame | DuckDBPyRelation
        Input event/document table.
    group_col : str
        Column identifying linked groups (e.g. order/revision family).
    timestamp_col : str
        Timestamp column comparable to ``val_from`` and ``test_from``.
    val_from : comparable
        Strict lower bound of the validation window.
    test_from : comparable
        Strict lower bound of the test window (must satisfy ``val_from < test_from``).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]
        ``(train_df, val_df, test_df, excluded_groups)``.
    """
    from .._internal._compat import to_dataframe

    if val_from >= test_from:
        raise ValueError("val_from must precede test_from.")

    pdf = to_dataframe(df)
    if hasattr(pdf, "to_pandas") and not hasattr(pdf, "iloc"):
        pdf = pdf.to_pandas()

    if pdf[group_col].isna().any():
        raise ValueError(f"group_col '{group_col}' must not contain null values.")

    # Quarantine any group containing missing timestamps or crossing split boundaries.
    bad_ts_groups = set(pdf.loc[pdf[timestamp_col].isna(), group_col].unique())
    clean = pdf[~pdf[group_col].isin(bad_ts_groups)] if bad_ts_groups else pdf

    bounds = clean.groupby(group_col, sort=False)[timestamp_col].agg(["min", "max"])
    train_g = set(bounds.index[bounds["max"] < val_from])
    test_g = set(bounds.index[bounds["min"] >= test_from])
    val_g = set(bounds.index[(bounds["min"] >= val_from) & (bounds["max"] < test_from)])
    excluded = int(len(bad_ts_groups) + len(bounds) - len(train_g) - len(val_g) - len(test_g))

    train_df = clean[clean[group_col].isin(train_g)].copy().reset_index(drop=True)
    val_df = clean[clean[group_col].isin(val_g)].copy().reset_index(drop=True)
    test_df = clean[clean[group_col].isin(test_g)].copy().reset_index(drop=True)
    return train_df, val_df, test_df, excluded
