from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..model import Miner, RuleMinerMixin
from ..model._base import _reject_unknown_kwargs
from ..model._miner import _validate_max_len, _validate_min_support

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl


class FPGrowth(Miner, RuleMinerMixin):
    """FP-Growth frequent itemset miner.

    This class wraps the fast, core Rust FP-Growth implementation.
    """

    def __init__(
        self,
        data: pd.DataFrame | pl.DataFrame | np.ndarray | Any,
        item_names: list[str] | None = None,
        min_support: float = 0.5,
        null_values: bool = False,
        use_colnames: bool = True,
        max_len: int | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ):
        """Initialize the FPGrowth miner.

        Parameters
        ----------
        data : pandas.DataFrame, polars.DataFrame, or numpy.ndarray
            The input dataset containing transactions. Can be a dense matrix of 0s and 1s,
            a scipy sparse matrix, or a boolean/integer DataFrame.
        item_names : list[str] | None, default=None
            Custom column names to use if input is a numpy array or scipy sparse matrix
            and `use_colnames=True`.
        min_support : float, default=0.5
            The minimum support threshold `[0.0, 1.0]`. Calculates as a percentage of total transactions.
        null_values : bool, default=False
            If True, ignore missing/null values in pandas DataFrames.
        use_colnames : bool, default=False
            If True, returns itemsets containing actual item names (column names)
            rather than their column indices.
        max_len : int | None, default=None
            Maximum length of the itemsets generated. If None, no limit is applied.
        verbose : int, default=0
            If > 0, print progress and backend selection details to standard output.
        """
        super().__init__(data=data, item_names=item_names, **kwargs)
        self.min_support = min_support
        self.null_values = null_values
        self.use_colnames = use_colnames
        self.max_len = max_len
        self.verbose = verbose

    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Execute the FP-growth algorithm on the stored data.

        Returns
        -------
        pandas.DataFrame
            DataFrame with two columns:
            - `support`: the support score.
            - `itemsets`: list of items (indices or column names).
        """
        # Merge kwargs over instance attributes and reject unknown options
        min_support = _validate_min_support(kwargs.pop("min_support", self.min_support))
        null_values = kwargs.pop("null_values", self.null_values)
        use_colnames = kwargs.pop("use_colnames", self.use_colnames)
        max_len = _validate_max_len(kwargs.pop("max_len", self.max_len))
        verbose = kwargs.pop("verbose", self.verbose)
        _reject_unknown_kwargs(f"{type(self).__name__}.mine", kwargs)

        from .._internal._core import dispatch

        result_df = dispatch(
            self.data,
            min_support,
            null_values,
            use_colnames,
            max_len,
            "fpgrowth",
            self.item_names,
            verbose,
        )  # type: ignore[arg-type]
        result = self._convert_to_orig_type(result_df)
        self._result = result
        self.fitted = True
        self._invalidate_rules_cache()
        return result


def fpgrowth(
    df: pd.DataFrame | pl.DataFrame | np.ndarray | Any,
    min_support: float = 0.5,
    null_values: bool = False,
    use_colnames: bool = True,
    max_len: int | None = None,
    method: str = "fpgrowth",
    verbose: int = 0,
    column_names: list[str] | None = None,
) -> pd.DataFrame:
    """Find frequent itemsets using the optimal algorithm (Eclat or FP-growth).

    This module-level function relies on the Object-Oriented APIs.
    """
    if method not in ("fpgrowth", "eclat", "fin", "lcm", "negfin"):
        raise ValueError(f"`method` must be 'fpgrowth', 'eclat', 'fin', 'lcm', or 'negfin'. Got: {method}")

    if method == "eclat":
        from .eclat import Eclat

        return Eclat(
            data=df,
            item_names=column_names,
            min_support=min_support,
            null_values=null_values,
            use_colnames=use_colnames,
            max_len=max_len,
            verbose=verbose,
        ).mine()
    elif method == "fin":
        from .fin import FIN

        return FIN(
            data=df,
            item_names=column_names,
            min_support=min_support,
            null_values=null_values,
            use_colnames=use_colnames,
            max_len=max_len,
            verbose=verbose,
        ).mine()
    elif method == "negfin":
        from .negfin import NegFIN

        return NegFIN(
            data=df,
            item_names=column_names,
            min_support=min_support,
            null_values=null_values,
            use_colnames=use_colnames,
            max_len=max_len,
            verbose=verbose,
        ).mine()
    elif method == "lcm":
        from .lcm import LCM

        return LCM(
            data=df,
            item_names=column_names,
            min_support=min_support,
            null_values=null_values,
            use_colnames=use_colnames,
            max_len=max_len,
            verbose=verbose,
        ).mine()

    return FPGrowth(
        data=df,
        item_names=column_names,
        min_support=min_support,
        null_values=null_values,
        use_colnames=use_colnames,
        max_len=max_len,
        verbose=verbose,
    ).mine()
