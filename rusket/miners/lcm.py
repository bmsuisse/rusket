from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..model import Miner, RuleMinerMixin
from ._common import _configure_miner, _execute_miner

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl


class LCM(Miner, RuleMinerMixin):
    """LCM (Linear Closed Itemset Miner) frequent itemset miner.

    This class wraps the fast core Rust LCM implementation using Prefix-Preserving Closure Extension.
    It produces only *closed* frequent itemsets, offering massive memory savings
    and faster execution out-of-the-box compared to classic algorithms on dense datasets.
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
        """Initialize the LCM miner.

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
            If > 0, print progress to standard output.
        """
        super().__init__(data=data, item_names=item_names, **kwargs)
        _configure_miner(self, min_support, null_values, use_colnames, max_len, verbose)

    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Execute the LCM algorithm on the stored data to find closed itemsets.

        Returns
        -------
        pandas.DataFrame
            DataFrame with two columns:
            - `support`: the support score.
            - `itemsets`: list of items (indices or column names).
        """
        return _execute_miner(self, "lcm", kwargs)
