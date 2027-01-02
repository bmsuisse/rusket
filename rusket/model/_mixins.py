"""Mixin classes for pattern mining models."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from .._internal._type_utils import is_dataframe_empty


class RuleMinerMixin:
    """Mixin for association rules and recommendations on frequent itemset models."""

    _rules_cache: dict[tuple[str, float], Any] | None = None

    def _invalidate_rules_cache(self) -> None:
        """Clear the cached association rules (call after re-mining)."""
        self._rules_cache = None

    def association_rules(
        self,
        metric: str = "confidence",
        min_threshold: float = 0.8,
        return_metrics: list[str] | None = None,
    ) -> pd.DataFrame:
        """Generate association rules from the mined frequent itemsets.

        Parameters
        ----------
        metric : str, default='confidence'
            The metric to evaluate if a rule is of interest.
        min_threshold : float, default=0.8
            The minimum threshold for the evaluation metric.
        return_metrics : list[str] | None, default=None
            List of metrics to include in the resulting DataFrame. Defaults to all available metrics.

        Returns
        -------
        pd.DataFrame
            DataFrame of strong association rules.
        """
        from ..miners.association_rules import _ALL_METRICS
        from ..miners.association_rules import association_rules as _assoc_rules

        metrics = _ALL_METRICS if return_metrics is None else return_metrics
        freq_df = getattr(self, "_result", None)
        if freq_df is None:
            freq_df = self.fit().predict()  # type: ignore

        convert = getattr(self, "_convert_to_orig_type", None)

        if is_dataframe_empty(freq_df):
            from .._internal._dependencies import import_optional_dependency

            pd = import_optional_dependency("pandas")
            empty = pd.DataFrame(columns=["antecedents", "consequents", *metrics])
            return convert(empty) if callable(convert) else empty

        num_itemsets = getattr(self, "_num_itemsets", None)
        if num_itemsets is None:
            try:
                num_itemsets = len(freq_df)
            except TypeError:
                num_itemsets = getattr(freq_df, "height", None)
                if num_itemsets is None:
                    num_itemsets = freq_df.count() if hasattr(freq_df, "count") else 0

        rules = _assoc_rules(
            freq_df,
            num_itemsets=num_itemsets,
            metric=metric,
            min_threshold=min_threshold,
            return_metrics=metrics,
        )
        return convert(rules) if callable(convert) else rules

    def rules_grouped(
        self,
        df_freq: Any,
        group_col: str,
        num_itemsets: dict[Any, int] | int | None = None,
        metric: str = "confidence",
        min_threshold: float = 0.8,
    ) -> Any:
        """Distribute Association Rule Mining across PySpark partitions.

        Parameters
        ----------
        df_freq : Any
            The PySpark ``DataFrame`` containing frequent itemsets (output of ``mine_grouped``).
        group_col : str
            The column to group by.
        num_itemsets : dict[Any, int] | int | None, optional
            A dictionary mapping group IDs to their total transaction count,
            or a single integer if all groups have the same number of transactions.
            If None, attempts to use the total transaction count of the original DataFrame (if known).
        metric : str, default='confidence'
            The metric to filter by (e.g. "confidence", "lift").
        min_threshold : float, default=0.8
            The minimal threshold for the evaluation metric.

        Returns
        -------
        pyspark.sql.DataFrame
            A PySpark DataFrame containing association rules for each group.
        """
        from ..integrations.grouped import rules_grouped as _rules_grouped

        count = getattr(self, "_num_itemsets", 0) if num_itemsets is None else num_itemsets
        return _rules_grouped(
            df=df_freq,
            group_col=group_col,
            num_itemsets=count,  # type: ignore[arg-type]
            metric=metric,
            min_threshold=min_threshold,
        )

    def recommend_for_cart(self, items: list[Any], n: int = 5) -> list[Any]:
        """Suggest items to add to an active cart using association rules.

        Parameters
        ----------
        items : list[Any]
            The items currently in the cart or basket.
        n : int, default=5
            The maximum number of items to recommend.

        Returns
        -------
        list[Any]
            List of recommended items, ordered by lift and then confidence.

        Notes
        -----
        Rules are computed once and cached with the key ``(metric="lift",
        min_threshold=1.0)``.  Call :meth:`_invalidate_rules_cache` to force
        a re-computation after re-mining.
        """
        key = ("lift", 1.0)
        if self._rules_cache is None or key not in self._rules_cache:
            rules = self.association_rules(metric="lift", min_threshold=1.0)
            if self._rules_cache is None:
                self._rules_cache = {}
            self._rules_cache[key] = rules

        rules_df = self._rules_cache[key]
        if is_dataframe_empty(rules_df):
            return []

        from .._internal._dependencies import import_optional_dependency

        pd = import_optional_dependency("pandas")
        if not isinstance(rules_df, pd.DataFrame):
            rules_df = rules_df.to_pandas() if hasattr(rules_df, "to_pandas") else rules_df.toPandas()

        cart = set(items)
        matched = rules_df[rules_df["antecedents"].map(lambda ant: set(ant).issubset(cart))].sort_values(
            by=["lift", "confidence"], ascending=False
        )
        if matched.empty:
            return []

        recs: list[Any] = []
        seen = set(cart)
        for consequents in matched["consequents"]:
            for item in consequents:
                if item not in seen:
                    seen.add(item)
                    recs.append(item)
                    if len(recs) >= n:
                        return recs
        return recs

    def recommend_items(self, items: list[Any], n: int = 5) -> list[Any]:
        """Deprecated: use :meth:`recommend_for_cart` instead."""
        warnings.warn(
            "RuleMinerMixin.recommend_items() is deprecated. Use recommend_for_cart() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.recommend_for_cart(items, n)
