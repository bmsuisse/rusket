"""NegFIN (Fastest exact mining algorithm with Parent Equivalence Pruning) for frequent itemset mining."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..model import Miner, RuleMinerMixin
from ._common import _configure_miner, _execute_miner

if TYPE_CHECKING:
    import pandas as pd


class NegFIN(Miner, RuleMinerMixin):
    """NegFIN algorithm for frequent itemset mining.

    NegFIN is highly optimized for very dense datasets. It operates natively
    on bit-vectors (Bitsets) allowing for linear time exact intersection through
    hardware-native bitwise operations, and introduces Parent Equivalence Pruning (PEP)
    to mathematically prune redundant search spaces.
    """

    def __init__(
        self,
        data: pd.DataFrame | Any,
        item_names: list[str] | None = None,
        min_support: float = 0.5,
        null_values: bool = False,
        use_colnames: bool = True,
        max_len: int | None = None,
        verbose: int = 0,
        **kwargs: Any,
    ):
        super().__init__(data=data, item_names=item_names, **kwargs)
        _configure_miner(self, min_support, null_values, use_colnames, max_len, verbose)

    def mine(self, **kwargs: Any) -> pd.DataFrame:
        """Mine frequent itemsets using the NegFIN algorithm.

        Parameters
        ----------
        **kwargs : Any
            min_support: The minimum support threshold (default: self.kwargs.get("min_support", 0.5))
            use_colnames: Use item names instead of IDs in the output (default: self.kwargs.get("use_colnames", True))
            max_len: The maximum length of the itemsets (default: self.kwargs.get("max_len", None))

        Returns
        -------
        pd.DataFrame
            DataFrame with columns 'support' and 'itemsets'.
        """
        return _execute_miner(self, "negfin", kwargs)
