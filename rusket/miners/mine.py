from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._common import _mine_by_method

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl


def mine(
    df: pd.DataFrame | pl.DataFrame | np.ndarray | Any,
    min_support: float = 0.5,
    null_values: bool = False,
    use_colnames: bool = True,
    max_len: int | None = None,
    method: str = "fpgrowth",
    verbose: int = 0,
    column_names: list[str] | None = None,
) -> pd.DataFrame:
    """Mine frequent itemsets using the specified algorithm.

    This module-level function relies on the Object-Oriented APIs.
    """
    return _mine_by_method(df, min_support, null_values, use_colnames, max_len, method, verbose, column_names)
