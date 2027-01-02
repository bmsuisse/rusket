from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from rusket._internal._dependencies import import_optional_dependency


def _is_spark(df: Any) -> bool:
    return getattr(type(df), "__module__", "").startswith("pyspark")


def _is_polars(df: Any) -> bool:
    return getattr(type(df), "__module__", "").startswith("polars")


def _unwrap_key(key: Any) -> Any:
    return key[0] if isinstance(key, tuple) else key


def _run_grouped_pandas_worker(
    df: Any,
    group_col: str,
    worker: Callable[[Any, Any], Any],
    empty_pandas_cols: list[str],
    empty_polars_schema_fn: Callable[[Any], dict[str, Any]],
) -> Any:
    if _is_polars(df):
        pl = import_optional_dependency("polars")
        parts = []
        for raw_key, gdf in df.group_by(group_col):
            name = _unwrap_key(raw_key)
            res = worker(name, gdf.to_pandas())
            if res is not None and not res.empty:
                res.insert(0, group_col, name)
                parts.append(pl.from_pandas(res))
        return pl.concat(parts) if parts else pl.DataFrame(schema=empty_polars_schema_fn(pl))

    pd = import_optional_dependency("pandas")
    parts = []
    for raw_key, gdf in df.groupby(group_col):
        name = _unwrap_key(raw_key)
        res = worker(name, gdf)
        if res is not None and not res.empty:
            res.insert(0, group_col, name)
            parts.append(res)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=empty_pandas_cols)


def mine_grouped(
    df: Any,
    group_col: str,
    min_support: float = 0.5,
    max_len: int | None = None,
    method: str = "fpgrowth",
    use_colnames: bool = True,
) -> Any:
    """Distribute Market Basket Analysis across groups. Supports Polars, Pandas, and Spark."""
    if _is_spark(df):
        from .spark import mine_grouped as spark_mine_grouped

        return spark_mine_grouped(df, group_col, min_support, max_len, method, use_colnames)

    from ..miners.mine import mine

    if _is_polars(df):
        pl = import_optional_dependency("polars")
        parts = []
        for raw_key, gdf in df.group_by(group_col):
            name = _unwrap_key(raw_key)
            freq = mine(
                gdf.drop(group_col),
                min_support=min_support,
                max_len=max_len,
                method=method,
                use_colnames=use_colnames,
            )
            if not freq.is_empty():
                cols = list(freq.columns)
                parts.append(
                    freq.with_columns(pl.lit(name, dtype=df.schema[group_col]).alias(group_col)).select(
                        [group_col, *cols]
                    )
                )
        if parts:
            return pl.concat(parts)
        return pl.DataFrame(schema={group_col: pl.Utf8, "support": pl.Float64, "itemsets": pl.List(pl.Utf8)})

    pd = import_optional_dependency("pandas")
    parts = []
    for raw_key, gdf in df.groupby(group_col):
        name = _unwrap_key(raw_key)
        freq = mine(
            gdf.drop(columns=[group_col]),
            min_support=min_support,
            max_len=max_len,
            method=method,
            use_colnames=use_colnames,
        )
        if not freq.empty:
            freq.insert(0, group_col, name)
            parts.append(freq)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[group_col, "support", "itemsets"])


def rules_grouped(
    df: Any,
    group_col: str,
    num_itemsets: dict[Any, int] | int,
    metric: str = "confidence",
    min_threshold: float = 0.8,
) -> Any:
    """Distribute Association Rule Mining across groups. Supports Polars, Pandas, and Spark."""
    if _is_spark(df):
        from .spark import rules_grouped as spark_rules_grouped

        return spark_rules_grouped(df, group_col, num_itemsets, metric, min_threshold)

    from ..miners.association_rules import association_rules

    def _work(name: Any, gdf: Any) -> Any:
        n_tx = num_itemsets.get(name, 0) if isinstance(num_itemsets, dict) else num_itemsets
        return association_rules(gdf, num_itemsets=n_tx, metric=metric, min_threshold=min_threshold)

    return _run_grouped_pandas_worker(
        df,
        group_col,
        _work,
        [group_col, "antecedents", "consequents", metric],
        lambda pl: {
            group_col: pl.Utf8,
            "antecedents": pl.List(pl.Utf8),
            "consequents": pl.List(pl.Utf8),
            metric: pl.Float64,
        },
    )


def prefixspan_grouped(
    df: Any,
    group_col: str,
    user_col: str,
    time_col: str,
    item_col: str,
    min_support: int = 1,
    max_len: int | None = None,
) -> Any:
    """Distribute Sequential Pattern Mining across groups. Supports Polars, Pandas, and Spark."""
    if _is_spark(df):
        from .spark import prefixspan_grouped as spark_prefixspan_grouped

        return spark_prefixspan_grouped(df, group_col, user_col, time_col, item_col, min_support, max_len)

    from ..miners.prefixspan import PrefixSpan

    def _work(_name: Any, gdf: Any) -> Any:
        return PrefixSpan.from_transactions(
            gdf,
            user_col=user_col,
            time_col=time_col,
            item_col=item_col,
            min_support=min_support,
            max_len=max_len,
        ).mine()

    return _run_grouped_pandas_worker(
        df,
        group_col,
        _work,
        [group_col, "support", "sequence"],
        lambda pl: {group_col: pl.Utf8, "support": pl.Int64, "sequence": pl.List(pl.Utf8)},
    )


def hupm_grouped(
    df: Any,
    group_col: str,
    transaction_col: str,
    item_col: str,
    utility_col: str,
    min_utility: float,
    max_len: int | None = None,
) -> Any:
    """Distribute High-Utility Pattern Mining across groups. Supports Polars, Pandas, and Spark."""
    if _is_spark(df):
        from .spark import hupm_grouped as spark_hupm_grouped

        return spark_hupm_grouped(df, group_col, transaction_col, item_col, utility_col, min_utility, max_len)

    from ..miners.hupm import HUPM

    def _work(_name: Any, gdf: Any) -> Any:
        return HUPM.from_transactions(
            gdf,
            transaction_col=transaction_col,
            item_col=item_col,
            utility_col=utility_col,
            min_utility=min_utility,
            max_len=max_len,
        ).mine()

    return _run_grouped_pandas_worker(
        df,
        group_col,
        _work,
        [group_col, "utility", "itemset"],
        lambda pl: {group_col: pl.Utf8, "utility": pl.Float64, "itemset": pl.List(pl.Int64)},
    )


def recommend_batches(
    df: Any,
    model: Any,
    user_col: str = "user_id",
    k: int = 5,
) -> Any:
    """Distribute Batch Recommendations across groups. Supports Polars, Pandas, and Spark."""
    if _is_spark(df):
        from .spark import recommend_batches as spark_recommend_batches

        return spark_recommend_batches(df, model, user_col, k)

    try:
        from ..recommenders.recommend import Recommender

        rec = model if isinstance(model, Recommender) else Recommender(model=model)
    except Exception:
        rec = model

    if _is_polars(df):
        pl = import_optional_dependency("polars")
        return pl.from_pandas(rec.predict_next_chunk(df.to_pandas(), user_col=user_col, k=k))
    return rec.predict_next_chunk(df, user_col=user_col, k=k)


def _fit_als_group_df(
    group_df: Any,
    user_col: str,
    item_col: str,
    rating_col: str | None,
    factors: int,
    regularization: float,
    alpha: float,
    iterations: int,
    k: int,
    kwargs: dict[str, Any],
) -> Any:
    pd = import_optional_dependency("pandas")
    from ..recommenders.als import ALS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        model = ALS(
            factors=factors,
            regularization=regularization,
            alpha=alpha,
            iterations=iterations,
            **kwargs,
        )
        model.fit_transactions(data=group_df, user_col=user_col, item_col=item_col, rating_col=rating_col)

    u_labels = model._user_labels or list(range(model._n_users))
    all_uids = [str(u) for u in u_labels]

    bdf = model.batch_recommend(n=k, format="pandas")
    if bdf.empty:
        by_user: dict[str, list[str]] = {}
    else:
        by_user = {
            str(uid): [str(x) for x in items]
            for uid, items in bdf.groupby("user_id", sort=False)["item_id"].apply(list).items()
        }

    return pd.DataFrame(
        {
            user_col: all_uids,
            "recommended_items": [by_user.get(uid, []) for uid in all_uids],
        }
    )


def als_grouped(
    df: Any,
    group_col: str,
    user_col: str,
    item_col: str,
    rating_col: str | None = None,
    factors: int = 64,
    regularization: float = 0.01,
    alpha: float = 40.0,
    iterations: int = 15,
    k: int = 10,
    **kwargs: Any,
) -> Any:
    """Distribute ALS collaborative filtering across groups. Supports Polars, Pandas, and Spark.

    ``recommended_items`` holds external item labels (stringified), not internal
    indices — ``batch_recommend`` resolves the model's internal item ids through
    ``_item_labels`` before this returns.
    """
    if _is_spark(df):
        from .spark import als_grouped as spark_als_grouped

        return spark_als_grouped(
            df, group_col, user_col, item_col, rating_col, factors, regularization, alpha, iterations, k, **kwargs
        )

    def _work(_name: Any, gdf: Any) -> Any:
        return _fit_als_group_df(
            gdf, user_col, item_col, rating_col, factors, regularization, alpha, iterations, k, kwargs
        )

    return _run_grouped_pandas_worker(
        df,
        group_col,
        _work,
        [group_col, user_col, "recommended_items"],
        lambda pl: {group_col: pl.Utf8, user_col: pl.Utf8, "recommended_items": pl.List(pl.Utf8)},
    )
