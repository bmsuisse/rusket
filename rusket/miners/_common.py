from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..model._base import _reject_unknown_kwargs
from ..model._miner import _validate_max_len, _validate_min_support

if TYPE_CHECKING:
    import pandas as pd

    from .._internal._core import Method

_VALID_METHODS: tuple[str, ...] = ("fpgrowth", "eclat", "fin", "lcm", "negfin")


def _configure_miner(
    miner: Any,
    min_support: float,
    null_values: bool,
    use_colnames: bool,
    max_len: int | None,
    verbose: int,
) -> None:
    miner.min_support = min_support
    miner.null_values = null_values
    miner.use_colnames = use_colnames
    miner.max_len = max_len
    miner.verbose = verbose


def _execute_miner(miner: Any, method: Method, kwargs: dict[str, Any]) -> pd.DataFrame:
    from .._internal._core import dispatch

    min_support = _validate_min_support(kwargs.pop("min_support", getattr(miner, "min_support", 0.5)))
    null_values = kwargs.pop("null_values", getattr(miner, "null_values", False))
    use_colnames = kwargs.pop("use_colnames", getattr(miner, "use_colnames", True))
    max_len = _validate_max_len(kwargs.pop("max_len", getattr(miner, "max_len", None)))
    verbose = kwargs.pop("verbose", getattr(miner, "verbose", 0))
    _reject_unknown_kwargs(f"{type(miner).__name__}.mine", kwargs)

    raw_df = dispatch(
        miner.data,
        min_support,
        null_values,
        use_colnames,
        max_len,
        method,
        miner.item_names,
        verbose,
    )
    out = miner._convert_to_orig_type(raw_df)
    miner._result = out
    miner.fitted = True
    miner._invalidate_rules_cache()
    return out


def _mine_by_method(
    df: Any,
    min_support: float,
    null_values: bool,
    use_colnames: bool,
    max_len: int | None,
    method: str,
    verbose: int,
    column_names: list[str] | None,
) -> pd.DataFrame:
    if method not in _VALID_METHODS:
        raise ValueError(f"`method` must be 'fpgrowth', 'eclat', 'fin', 'lcm', or 'negfin'. Got: {method}")

    if method == "fpgrowth":
        from .fpgrowth import FPGrowth as cls
    elif method == "eclat":
        from .eclat import Eclat as cls
    elif method == "fin":
        from .fin import FIN as cls
    elif method == "lcm":
        from .lcm import LCM as cls
    else:
        from .negfin import NegFIN as cls

    return cls(
        data=df,
        item_names=column_names,
        min_support=min_support,
        null_values=null_values,
        use_colnames=use_colnames,
        max_len=max_len,
        verbose=verbose,
    ).mine()
