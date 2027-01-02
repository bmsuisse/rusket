"""Enterprise Analytics & Reporting."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def find_substitutes(rules_df: pd.DataFrame, max_lift: float = 0.8) -> pd.DataFrame:
    """Substitute/cannibalizing products via negative association rules.

    Items with high individual support but low co-occurrence (lift < 1.0)
    likely cannibalize each other.

    Parameters
    ----------
    rules_df
        DataFrame output from ``rusket.association_rules``.
    max_lift
        Upper bound for lift; lift < 1.0 implies negative correlation.

    Returns
    -------
    pd.DataFrame sorted ascending by lift (most severe cannibalization first).
    """
    mask = (
        (rules_df["antecedents"].map(len) == 1)
        & (rules_df["consequents"].map(len) == 1)
        & (rules_df["lift"] < max_lift)
    )
    return rules_df.loc[mask].sort_values(by=["lift", "confidence"]).reset_index(drop=True)


def customer_saturation(
    df: pd.DataFrame,
    user_col: str,
    category_col: str | None = None,
    item_col: str | None = None,
) -> pd.DataFrame:
    """Customer saturation by unique items/categories bought, split into deciles.

    Parameters
    ----------
    df
        Interaction DataFrame.
    user_col
        Column identifying the user.
    category_col
        Category column (optional; at least one of category/item required).
    item_col
        Item column (optional).

    Returns
    -------
    pd.DataFrame with ``unique_count``, ``saturation_pct``, and ``decile`` columns.
    """
    target_col = category_col or item_col
    if target_col is None:
        raise ValueError("Must provide either category_col or item_col.")

    from ._dependencies import import_optional_dependency

    pd = import_optional_dependency("pandas")

    stats = df.groupby(user_col)[target_col].nunique().reset_index()
    stats = stats.rename(columns={target_col: "unique_count"})
    total_unique = df[target_col].nunique()
    stats["saturation_pct"] = stats["unique_count"] / total_unique
    ranks = stats["unique_count"].rank(method="first", ascending=False)
    stats["decile"] = pd.qcut(ranks, q=10, labels=list(range(1, 11)))
    return stats.sort_values(by="saturation_pct", ascending=False).reset_index(drop=True)
