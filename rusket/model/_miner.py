"""Base class for pattern mining algorithms."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    from typing_extensions import Self

from .._internal._type_utils import detect_dataframe_type, to_list_if_collection, try_import_polars
from ._base import BaseModel, _reject_unknown_kwargs

_GROUPED_MINER_METHODS: dict[str, str] = {
    "FPGrowth": "fpgrowth",
    "Eclat": "eclat",
    "FIN": "fin",
    "NegFIN": "negfin",
    "LCM": "lcm",
}


def _validate_min_support(min_support: Any) -> float:
    """Validate that ``min_support`` is a finite number in ``(0, 1]``."""
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, (int, float))
        or not math.isfinite(min_support)
        or min_support <= 0.0
        or min_support > 1.0
    ):
        raise ValueError(f"`min_support` must be a positive number within the interval `(0, 1]`. Got {min_support}.")
    return float(min_support)


def _validate_max_len(max_len: Any) -> int | None:
    """Validate that ``max_len`` is ``None`` or a positive integer."""
    if max_len is None:
        return None
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"`max_len` must be a positive integer or None. Got {max_len!r}.")
    return max_len


def _normalize_list_cols(df: Any) -> None:
    for col in ("antecedents", "consequents", "itemsets"):
        if col in df.columns:
            df[col] = df[col].apply(to_list_if_collection)


class Miner(BaseModel):
    """Base class for all pattern mining algorithms.

    Inherited by FPGrowth, Eclat, PrefixSpan, and HUPM.
    """

    def __init__(self, data: pd.DataFrame | Any, item_names: list[str] | None = None, **kwargs: Any):
        """Initialize the miner with pre-formatted data.

        Parameters
        ----------
        data : pd.DataFrame | Any
            A one-hot encoded dataset (e.g. Pandas DataFrame, SciPy sparse matrix).
        item_names : list[str], optional
            Column names if data is a raw numpy/scipy array.
            If not provided, and data is a DataFrame, columns are inferred.
        **kwargs
            Algorithm-specific mining parameters (min_support, max_len, etc.).
        """
        _reject_unknown_kwargs(f"{type(self).__name__}.__init__", kwargs)
        self.data = data
        if item_names is not None:
            self.item_names: list[str] | None = item_names
        elif hasattr(data, "column_names"):
            self.item_names = list(data.column_names)
        elif hasattr(data, "columns"):
            self.item_names = list(data.columns)
        else:
            self.item_names = None
        self.kwargs: dict[str, Any] = {}

        if hasattr(self.data, "shape") and len(self.data.shape) > 0:
            self._num_itemsets = self.data.shape[0]
        else:
            try:
                self._num_itemsets = len(self.data)
            except TypeError:
                self._num_itemsets = 0

        self._orig_df_type: str = detect_dataframe_type(self.data)
        self._result: Any = None
        self._grouped_result: Any = None
        self.fitted: bool = False

    def _convert_to_orig_type(self, df: pd.DataFrame) -> Any:
        """Helper to convert the resulting pandas DataFrame back to the input DataFrame type."""
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
        if df is None or not isinstance(df, pd.DataFrame):
            return df

        if self._orig_df_type == "pyarrow":
            pa = import_optional_dependency("pyarrow")
            _normalize_list_cols(df)
            return pa.Table.from_pandas(df)
        if self._orig_df_type == "polars":
            pl = import_optional_dependency("polars")
            _normalize_list_cols(df)
            return pl.from_pandas(df)
        if self._orig_df_type == "spark":
            try:
                spark_mod = import_optional_dependency("pyspark.sql", "pyspark")
                _normalize_list_cols(df)
                spark = spark_mod.SparkSession.getActiveSession()
                if spark is not None:
                    return spark.createDataFrame(df)
            except ImportError:
                pass
        return df

    @classmethod
    def from_transactions(
        cls,
        data: pd.DataFrame | pl.DataFrame | Sequence[Sequence[str | int]] | Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> Self:
        """Load long-format transactional data into the algorithm.

        Parameters
        ----------
        data
            One of:

            - **Pandas / Polars / Spark DataFrame** with (at least) two columns:
              one for the transaction identifier and one for the item.
            - **List of lists** where each inner list contains the items of a
              single transaction, e.g. ``[["bread", "milk"], ["bread", "eggs"]]``.
        transaction_col
            Name of the column that identifies transactions. If ``None`` the
            first column is used. Ignored for list-of-lists input.
        item_col
            Name of the column that contains item values. If ``None`` the
            second column is used. Ignored for list-of-lists input.
        verbose : int, default=0
            Whether to print progress details.
        **kwargs
            Algorithm-specific parameters saved into the Miner (e.g., ``min_support``).

        Returns
        -------
        Miner
            Configured miner instance, ready to call ``.mine()``.
        """
        from .._internal._compat import to_dataframe
        from .._internal._dependencies import import_optional_dependency
        from ..miners.transactions import _from_dataframe, _from_list

        orig_type = detect_dataframe_type(data)
        min_item_count = kwargs.pop("min_item_count", 1)
        data = to_dataframe(data)

        if isinstance(data, (list, tuple)):
            encoded = _from_list(data, min_item_count=min_item_count, verbose=verbose)
            miner = cls(encoded, verbose=verbose, **kwargs)
            miner._orig_df_type = "pandas"
            return miner

        pd = import_optional_dependency("pandas")
        pl, has_polars = try_import_polars()
        is_pl = has_polars and pl is not None and isinstance(data, pl.DataFrame)
        if not (isinstance(data, pd.DataFrame) or is_pl):
            raise TypeError(f"Expected a Pandas/Polars/Spark DataFrame or list of lists, got {type(data)}")

        pdf = data.to_pandas() if is_pl else data
        encoded = _from_dataframe(pdf, transaction_col, item_col, min_item_count=min_item_count, verbose=verbose)
        miner = cls(encoded, verbose=verbose, **kwargs)
        miner._orig_df_type = orig_type
        return miner

    @abstractmethod
    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Execute the mining algorithm and return frequent patterns.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    def fit(self, **kwargs: Any) -> Self:
        """Sklearn-compatible alias for ``mine()``. Runs the mining algorithm.

        Returns
        -------
        self
        """
        self._result = self.mine(**kwargs)
        self.fitted = True
        invalidate = getattr(self, "_invalidate_rules_cache", None)
        if callable(invalidate):
            invalidate()
        return self

    def predict(self, **kwargs: Any) -> pd.DataFrame:
        """Return the last mined result, or run ``fit()`` first.

        Returns
        -------
        pd.DataFrame
            The frequent itemsets / patterns.
        """
        if self._result is None or kwargs:
            self.fit(**kwargs)
        return self._result  # type: ignore[return-value]

    def mine_grouped(self, group_col: str, **kwargs: Any) -> Any:
        """Mine frequent itemsets independently for every group in a DataFrame.

        Works with **Pandas**, **Polars**, and **PySpark** DataFrames.
        The output type always matches the input type.

        Parameters
        ----------
        group_col : str
            The column to group by (e.g. ``store_id``).
        **kwargs
            Additional arguments such as ``min_support``, ``max_len``, ``use_colnames``.

        Returns
        -------
        pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            A DataFrame containing ``group_col``, ``support``, and ``itemsets``.
            The type mirrors the input ``data`` type.
        """
        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
        min_support = _validate_min_support(kwargs.pop("min_support", getattr(self, "min_support", 0.5)))
        max_len = _validate_max_len(kwargs.pop("max_len", getattr(self, "max_len", None)))
        use_colnames = kwargs.pop("use_colnames", getattr(self, "use_colnames", True))
        null_values = kwargs.pop("null_values", getattr(self, "null_values", False))
        verbose = kwargs.pop("verbose", getattr(self, "verbose", 0))
        _reject_unknown_kwargs(f"{type(self).__name__}.mine_grouped", kwargs)

        method = _GROUPED_MINER_METHODS.get(type(self).__name__, "fpgrowth")
        df = self.data

        if getattr(type(df), "__module__", "").startswith("pyspark"):
            from ..integrations.spark import mine_grouped as _spark_mine_grouped

            return _spark_mine_grouped(
                df=df,
                group_col=group_col,
                min_support=min_support,
                max_len=max_len,
                method=method,
                use_colnames=use_colnames,
            )

        from ..miners.mine import mine as _mine

        pl, has_polars = try_import_polars()
        if has_polars and pl is not None and isinstance(df, pl.DataFrame):
            parts: list[Any] = []
            for g in list(df[group_col].unique()):
                pred = pl.col(group_col).is_null() if g is None else (pl.col(group_col) == g)
                res = _mine(
                    df.filter(pred).drop(group_col).to_pandas(),
                    min_support=min_support,
                    null_values=null_values,
                    max_len=max_len,
                    method=method,
                    use_colnames=use_colnames,
                    verbose=verbose,
                )
                if len(res) > 0:
                    res["itemsets"] = res["itemsets"].apply(to_list_if_collection)
                    res.insert(0, group_col, g)
                    parts.append(res)
            if not parts:
                return pl.DataFrame(
                    {
                        group_col: pl.Series([], dtype=pl.Utf8),
                        "support": pl.Series([], dtype=pl.Float64),
                        "itemsets": pl.Series([], dtype=pl.List(pl.Utf8)),
                    }
                )
            return pl.from_pandas(pd.concat(parts, ignore_index=True)[[group_col, "support", "itemsets"]])

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"mine_grouped requires a Pandas, Polars, or PySpark DataFrame; got {type(df)}")

        parts_pd: list[Any] = []
        for g, sub in df.groupby(group_col, sort=False):
            res = _mine(
                sub.drop(columns=[group_col]),
                min_support=min_support,
                null_values=null_values,
                max_len=max_len,
                method=method,
                use_colnames=use_colnames,
                verbose=verbose,
            )
            if len(res) > 0:
                res.insert(0, group_col, g)
                parts_pd.append(res)
        if not parts_pd:
            return pd.DataFrame(columns=[group_col, "support", "itemsets"])
        return pd.concat(parts_pd, ignore_index=True)

    def fit_grouped(self, group_col: str, **kwargs: Any) -> Any:
        """Sklearn-style alias for :meth:`mine_grouped`. Caches the result.

        Parameters
        ----------
        group_col : str
            The column to group by.
        **kwargs
            Forwarded to :meth:`mine_grouped`.

        Returns
        -------
        self
        """
        self._grouped_result = self.mine_grouped(group_col, **kwargs)
        return self
