"""Shared type-checking and coercion utilities for rusket.

Centralises patterns that were previously duplicated across model.py,
_core.py and transactions.py.
"""

from __future__ import annotations

from typing import Any


def is_dataframe_empty(df: Any) -> bool:
    """Check whether *df* is empty, supporting Pandas, Polars, PyArrow and plain sequences.

    Handles the quirks of each framework: ``None``, ``.empty``, ``.is_empty()``,
    ``.isEmpty()`` and ``len()``.

    Parameters
    ----------
    df : Any
        A DataFrame-like object (or ``None``).

    Returns
    -------
    bool
        ``True`` when the object is ``None``, empty, or has zero length.
    """
    if df is None:
        return True
    if hasattr(df, "empty"):
        return bool(df.empty)
    if hasattr(df, "is_empty"):
        return bool(df.is_empty())
    if hasattr(df, "isEmpty"):
        return bool(df.isEmpty())
    try:
        return len(df) == 0
    except TypeError:
        return False


def to_list_if_collection(x: Any) -> Any:
    """Convert *x* to a ``list`` if it is a ``tuple``, ``set``, or ``frozenset``, else return as-is.

    Used when building DataFrames for Arrow or Polars which do not
    natively support ``frozenset`` / ``tuple`` values.
    """
    if isinstance(x, (tuple, set, frozenset)):
        return list(x)
    return x


def detect_dataframe_type(data: Any) -> str:
    """Detect the DataFrame flavour of *data*.

    Parameters
    ----------
    data : Any
        A DataFrame-like object.

    Returns
    -------
    str
        One of ``"pyarrow"``, ``"spark"``, ``"polars"``, or ``"pandas"`` (the default).
    """
    _type = type(data)
    _name = _type.__name__
    _module = getattr(_type, "__module__", "")
    if _name == "Table" and _module.startswith("pyarrow"):
        return "pyarrow"
    if _name == "DataFrame":
        if _module.startswith("pyspark"):
            return "spark"
        if _module.startswith("polars"):
            return "polars"
    return "pandas"


def try_import_polars() -> tuple[Any, bool]:
    """Attempt to import Polars, returning ``(module | None, is_available)``.

    Returns
    -------
    tuple[Any, bool]
        ``(polars_module, True)`` if available, else ``(None, False)``.
    """
    try:
        from ._dependencies import import_optional_dependency

        pl = import_optional_dependency("polars")
        return pl, True
    except ImportError:
        return None, False


def to_python_scalar(val: Any) -> Any:
    """Convert a NumPy scalar (e.g. ``np.int64``) to its native Python scalar.

    Leaves all non-NumPy values untouched without importing NumPy at module load.
    """
    if type(val).__module__ == "numpy" and hasattr(val, "item"):
        return val.item()
    return val


def series_to_epoch_seconds(series: Any) -> Any:
    """Convert a numeric or datetime pandas Series to int64 Unix epoch seconds.

    Handles nullable pandas numeric dtypes (``Int64``/``Float64``), arbitrary
    datetime64 resolutions (``s``/``ms``/``us``/``ns``), and timezone-aware
    datetime columns without hardcoding nanosecond units.
    """
    from ._dependencies import import_optional_dependency

    np = import_optional_dependency("numpy")
    pd = import_optional_dependency("pandas")

    dtype = getattr(series, "dtype", None)
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
        return np.asarray(series.to_numpy(dtype=np.float64, na_value=0.0), dtype=np.int64)

    dt_utc = pd.to_datetime(series, utc=True)
    # Normalize any pandas 2/3 resolution (s, ms, us, ns) to nanoseconds before dividing.
    ns_utc = dt_utc.astype("datetime64[ns, UTC]")
    epoch_ns = ns_utc.astype("int64")
    return np.asarray(epoch_ns // 10**9, dtype=np.int64)
