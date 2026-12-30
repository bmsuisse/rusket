"""High-Utility Pattern Mining (HUPM)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from .. import _rusket as _rust  # type: ignore
from .._internal._compat import to_dataframe
from ..model import Miner
from ..model._base import _reject_unknown_kwargs
from ..model._miner import _validate_max_len


class HUPM(Miner):
    """High-Utility Pattern Mining (HUPM) model.

    This class discovers combinations of items that generate a high total utility
    (e.g., profit) across all transactions, even if they aren't the most frequent.
    """

    def __init__(
        self,
        transactions: list[list[int]],
        utilities: list[list[float]],
        min_utility: float,
        max_len: int | None = None,
    ):
        """Initialize HUPM with pre-formatted transactions and utilities.

        Parameters
        ----------
        transactions : list of list of int
            A list of transactions, where each transaction is a list of item IDs.
        utilities : list of list of float
            A list of identical structure to `transactions`, but containing the
            numeric utility (e.g., profit) of that item in that specific transaction.
        min_utility : float
            The minimum total utility required to consider a pattern "high-utility".
        max_len : int, optional
            The maximum length of the itemsets to mine.
        """
        super().__init__(data=transactions, item_names=None)
        self.utilities = utilities
        self.min_utility = min_utility
        self.max_len = max_len
        self._item_decoder: list[Any] | None = None

    @classmethod
    def from_transactions(
        cls,
        data: Any,
        transaction_col: str | None = None,
        item_col: str | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ) -> HUPM:
        """Initialize the HUPM model from a long-format DataFrame.

        Parameters
        ----------
        data : pd.DataFrame | pl.DataFrame | pyspark.sql.DataFrame
            Event log containing transactions and items.
        transaction_col : str, optional
            Column name identifying the transaction ID.
        item_col : str, optional
            Column name identifying the item ID (must be numeric integers).
        verbose : int, optional
            Verbosity level.
        **kwargs
            Must contain `utility_col` (str) and `min_utility` (float).
            Can optionally contain `max_len` (int).
        """
        if "utility_col" not in kwargs or "min_utility" not in kwargs:
            raise ValueError("utility_col and min_utility must be provided for HUPM.from_transactions().")
        utility_col = kwargs.pop("utility_col")
        min_utility = kwargs.pop("min_utility")
        max_len = _validate_max_len(kwargs.pop("max_len", None))
        _reject_unknown_kwargs("HUPM.from_transactions", kwargs)

        if transaction_col is None or item_col is None:
            raise ValueError("transaction_col and item_col must be provided for HUPM.")
        data = to_dataframe(data)

        try:
            from rusket._internal._dependencies import import_optional_dependency

            pl = import_optional_dependency("polars")

            is_polars = isinstance(data, pl.DataFrame)
        except ImportError:
            is_polars = False

        item_decoder: list[Any] | None = None
        if is_polars:
            from rusket._internal._dependencies import import_optional_dependency

            pl = import_optional_dependency("polars")

            is_int = data.schema[item_col].is_integer()
            if not is_int:
                uniques = data[item_col].drop_nulls().unique(maintain_order=True).to_list()
                item_decoder = uniques
                item_map = {val: idx for idx, val in enumerate(uniques)}
                data = data.with_columns(pl.col(item_col).replace_strict(item_map, return_dtype=pl.Int64))
            grouped = data.group_by(transaction_col).agg(
                [pl.col(item_col).alias("items"), pl.col(utility_col).alias("utils")]
            )
            transactions = grouped["items"].to_list()
            utilities = grouped["utils"].to_list()
        else:
            from rusket._internal._dependencies import import_optional_dependency

            pd = import_optional_dependency("pandas")

            if not isinstance(data, pd.DataFrame):
                raise TypeError(f"Expected Pandas or Polars DataFrame, got {type(data)}")
            if not pd.api.types.is_integer_dtype(data[item_col].dtype):
                valid_mask = data[transaction_col].notna() & data[item_col].notna() & data[utility_col].notna()
                data = data.loc[valid_mask].copy()
                codes, uniques = pd.factorize(data[item_col], sort=False)
                item_decoder = list(uniques)
                data[item_col] = codes.astype(int)
            grouped = data.groupby(transaction_col).agg(items=(item_col, list), utils=(utility_col, list))
            transactions = grouped["items"].tolist()
            utilities = grouped["utils"].tolist()

        model = cls(transactions=transactions, utilities=utilities, min_utility=min_utility, max_len=max_len)
        model._item_decoder = item_decoder
        return model

    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Mine high-utility itemsets.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing 'utility' and 'itemset' columns.
        """
        min_utility = kwargs.pop("min_utility", self.min_utility)
        max_len = _validate_max_len(kwargs.pop("max_len", self.max_len))
        _reject_unknown_kwargs("HUPM.mine", kwargs)

        from typing import cast

        from rusket._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")

        data_list = cast(list[list[int]], self.data)
        total_utils, patterns = _rust.hupm_mine_py(data_list, self.utilities, min_utility, max_len)
        if self._item_decoder is not None:
            decoder = self._item_decoder
            decoded_patterns: list[list[Any]] = [[decoder[int(i)] for i in p] for p in patterns]
        else:
            decoded_patterns = patterns

        res = (
            pd.DataFrame(
                {
                    "utility": total_utils,
                    "itemset": decoded_patterns,
                }
            )
            .sort_values(by="utility", ascending=False)
            .reset_index(drop=True)
        )
        self._result = res
        self.fitted = True
        return res

    @classmethod
    def mine_grouped(  # ty: ignore[incompatible-method-override]
        cls,
        df: Any,
        group_col: str,
        transaction_col: str,
        item_col: str,
        utility_col: str,
        min_utility: float,
        max_len: int | None = None,
    ) -> Any:
        """Distribute High-Utility Pattern Mining (HUPM) across PySpark partitions.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            The input PySpark DataFrame.
        group_col : str
            The column to group by (e.g. `store_id`).
        transaction_col : str
            The column identifying the transaction within each group.
        item_col : str
            The column containing the numeric item IDs.
        utility_col : str
            The column containing the numeric utility of the item in the transaction.
        min_utility : float
            The minimum total utility required.
        max_len : int | None, default=None
            Maximum length of the itemsets to mine.

        Returns
        -------
        pyspark.sql.DataFrame
            A PySpark DataFrame containing group_col, utility, and itemset.
        """
        from ..integrations.grouped import hupm_grouped

        return hupm_grouped(
            df=df,
            group_col=group_col,
            transaction_col=transaction_col,
            item_col=item_col,
            utility_col=utility_col,
            min_utility=min_utility,
            max_len=max_len,
        )


def hupm(
    transactions: list[list[int]],
    utilities: list[list[float]],
    min_utility: float,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Mine high-utility itemsets.

    This function discovers combinations of items that generate a high total utility
    (e.g., profit) across all transactions, even if they aren't the most frequent.

    Parameters
    ----------
    transactions : list of list of int
        A list of transactions, where each transaction is a list of item IDs.
    utilities : list of list of float
        A list of identical structure to `transactions`, but containing the
        numeric utility (e.g., profit) of that item in that specific transaction.
    min_utility : float
        The minimum total utility required to consider a pattern "high-utility".
    max_len : int, optional
        The maximum length of the itemsets to mine.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing 'utility' and 'itemset' columns.
    """
    import warnings

    warnings.warn(
        "rusket.hupm() is deprecated. Use HUPM.from_transactions() instead.", DeprecationWarning, stacklevel=2
    )

    from rusket._internal._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    total_utils, patterns = _rust.hupm_mine_py(transactions, utilities, min_utility, max_len)

    return (
        pd.DataFrame(
            {
                "utility": total_utils,
                "itemset": patterns,
            }
        )
        .sort_values(by="utility", ascending=False)
        .reset_index(drop=True)
    )


def mine_hupm(
    data: Any,
    transaction_col: str,
    item_col: str,
    utility_col: str,
    min_utility: float,
    max_len: int | None = None,
) -> pd.DataFrame:
    """Mine high-utility itemsets from a long-format DataFrame.

    Converts a Pandas or Polars DataFrame into the required list-of-lists format
    and runs the High-Utility Pattern Mining (HUPM) algorithm.

    Parameters
    ----------
    data : pd.DataFrame or pl.DataFrame
        A long-format DataFrame where each row represents an item in a transaction.
    transaction_col : str
        Column name identifying the transaction ID.
    item_col : str
        Column name identifying the item ID (must be numeric integers).
    utility_col : str
        Column name identifying the numeric utility (e.g. price, profit) of the item.
    min_utility : float
        The minimum total utility required to consider a pattern "high-utility".
    max_len : int, optional
        Maximum length of the itemsets to mine.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing 'utility' and 'itemset' columns.
    """
    import warnings

    warnings.warn(
        "rusket.mine_hupm() is deprecated. Use HUPM.from_transactions() instead.", DeprecationWarning, stacklevel=2
    )
    from rusket._internal._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    from .._internal._compat import to_dataframe

    data = to_dataframe(data)

    try:
        from rusket._internal._dependencies import import_optional_dependency

        pl = import_optional_dependency("polars")

        is_polars = isinstance(data, pl.DataFrame)
    except ImportError:
        is_polars = False

    if is_polars:
        from rusket._internal._dependencies import import_optional_dependency

        pl = import_optional_dependency("polars")

        # Polars native grouping
        grouped = data.group_by(transaction_col).agg(
            [pl.col(item_col).alias("items"), pl.col(utility_col).alias("utils")]
        )
        transactions = grouped["items"].to_list()
        utilities = grouped["utils"].to_list()
    elif isinstance(data, pd.DataFrame):
        # Pandas native grouping
        grouped = data.groupby(transaction_col).agg(items=(item_col, list), utils=(utility_col, list))
        transactions = grouped["items"].tolist()
        utilities = grouped["utils"].tolist()
    else:
        raise TypeError(f"Expected Pandas or Polars DataFrame, got {type(data)}")

    return hupm(
        transactions=transactions,
        utilities=utilities,
        min_utility=min_utility,
        max_len=max_len,
    )
