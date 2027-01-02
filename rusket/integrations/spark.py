from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from rusket._internal._dependencies import import_optional_dependency

if TYPE_CHECKING:
    import pandas as pd

from ..miners.mine import mine

_ALL_RULE_METRICS = [
    "antecedent support",
    "consequent support",
    "support",
    "confidence",
    "lift",
    "representativity",
    "leverage",
    "conviction",
    "zhangs_metric",
    "jaccard",
    "certainty",
    "kulczynski",
]


def to_spark(spark_session: Any, df: Any) -> Any:
    """Convert a Pandas or Polars DataFrame into a PySpark DataFrame.

    Parameters
    ----------
    spark_session
        The active PySpark `SparkSession`.
    df
        The `pd.DataFrame` or `pl.DataFrame` to convert.

    Returns
    -------
    pyspark.sql.DataFrame
        The resulting PySpark DataFrame.
    """
    mod = getattr(df, "__module__", "") or ""
    if mod.startswith("polars"):
        df = df.to_pandas()
    return spark_session.createDataFrame(df)


def _apply_grouped_udf(
    df: Any,
    group_col: str,
    spark_schema: Any,
    arrow_fields: list[tuple[str, Any]],
    pandas_worker: Callable[[str, pd.DataFrame], pd.DataFrame],
    drop_group_col_in_arrow: bool = False,
) -> Any:
    pa = import_optional_dependency("pyarrow")
    grouped = df.groupby(group_col)

    if hasattr(grouped, "applyInArrow"):

        def _arrow_udf(table: Any) -> Any:
            expected_schema = pa.schema(arrow_fields)
            if table.num_rows == 0:
                return pa.Table.from_batches([], schema=expected_schema)
            group_id = str(table.column(group_col)[0].as_py())
            if drop_group_col_in_arrow:
                col_idx = table.schema.get_field_index(group_col)
                pdf = table.remove_column(col_idx).to_pandas()
            else:
                pdf = table.to_pandas()
            out_pd = pandas_worker(group_id, pdf)
            if len(out_pd) == 0:
                return pa.Table.from_batches([], schema=expected_schema)
            return pa.Table.from_pandas(out_pd).cast(expected_schema)

        return grouped.applyInArrow(_arrow_udf, schema=spark_schema)

    def _pandas_udf(pdf: pd.DataFrame) -> pd.DataFrame:
        group_id = str(pdf[group_col].iloc[0])
        inp = pdf.drop(columns=[group_col]) if drop_group_col_in_arrow else pdf
        return pandas_worker(group_id, inp)

    return grouped.applyInPandas(_pandas_udf, schema=spark_schema)


def mine_grouped(
    df: Any,
    group_col: str,
    min_support: float = 0.5,
    max_len: int | None = None,
    method: str = "fpgrowth",
    use_colnames: bool = True,
) -> Any:
    """Distribute Market Basket Analysis across PySpark partitions.

    This function groups a PySpark DataFrame by `group_col` and applies
    `rusket.mine` to each group concurrently across the cluster.

    It assumes the input PySpark DataFrame is formatted like a dense
    boolean matrix (One-Hot Encoded) per group, where rows are transactions.

    Parameters
    ----------
    df
        The input `pyspark.sql.DataFrame`.
    group_col
        The column to group by (e.g. `store_id`).
    min_support
        Minimum support threshold.
    max_len
        Maximum itemset length.
    method
        Algorithm to use: 'fpgrowth', or 'eclat'.
    use_colnames
        If True, returns item names instead of column indices.
        Must be True for PySpark `applyInArrow` schema consistency.

    Returns
    -------
    pyspark.sql.DataFrame
        A PySpark DataFrame containing:
        - `group_col`
        - `support` (float)
        - `itemsets` (array of strings)
    """
    if not use_colnames:
        raise ValueError("mine_grouped requires use_colnames=True to safely manage PySpark schemas across partitions.")

    pa = import_optional_dependency("pyarrow")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    schema = T.StructType(
        [
            T.StructField(group_col, T.StringType(), True),
            T.StructField("support", T.DoubleType(), True),
            T.StructField("itemsets", T.ArrayType(T.StringType()), True),
        ]
    )
    arrow_fields = [(group_col, pa.string()), ("support", pa.float64()), ("itemsets", pa.list_(pa.string()))]

    def _worker(group_id: str, matrix_pd: pd.DataFrame) -> pd.DataFrame:
        res = mine(matrix_pd, min_support=min_support, max_len=max_len, method=method, use_colnames=True)
        res.insert(0, group_col, group_id)
        return res

    return _apply_grouped_udf(df, group_col, schema, arrow_fields, _worker, drop_group_col_in_arrow=True)


def prefixspan_grouped(
    df: Any,
    group_col: str,
    user_col: str,
    time_col: str,
    item_col: str,
    min_support: int = 1,
    max_len: int | None = None,
) -> Any:
    """Distribute Sequential Pattern Mining (PrefixSpan) across PySpark partitions.

    This function groups a PySpark DataFrame by `group_col` and applies
    `PrefixSpan.from_transactions` to each group concurrently across the cluster.

    Parameters
    ----------
    df
        The input `pyspark.sql.DataFrame`.
    group_col
        The column to group by (e.g. `store_id`).
    user_col
        The column identifying the sequence within each group (e.g., `user_id` or `session_id`).
    time_col
        The column used for ordering events within a sequence.
    item_col
        The column containing the items.
    min_support
        The minimum absolute support (number of sequences a pattern must appear in).
    max_len
        Maximum length of the sequential patterns to mine.

    Returns
    -------
    pyspark.sql.DataFrame
        A PySpark DataFrame containing:
        - `group_col`
        - `support` (long/int64)
        - `sequence` (array of strings)
    """
    pa = import_optional_dependency("pyarrow")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    schema = T.StructType(
        [
            T.StructField(group_col, T.StringType(), True),
            T.StructField("support", T.LongType(), True),
            T.StructField("sequence", T.ArrayType(T.StringType()), True),
        ]
    )
    arrow_fields = [(group_col, pa.string()), ("support", pa.int64()), ("sequence", pa.list_(pa.string()))]

    def _worker(group_id: str, pdf: pd.DataFrame) -> pd.DataFrame:
        from rusket.miners.prefixspan import PrefixSpan

        res = PrefixSpan.from_transactions(
            data=pdf,
            user_col=user_col,
            time_col=time_col,
            item_col=item_col,
            min_support=min_support,
            max_len=max_len,
        ).mine()
        if not res.empty:
            res["sequence"] = res["sequence"].apply(lambda seq: [str(x) for x in seq])
        res.insert(0, group_col, group_id)
        return res

    return _apply_grouped_udf(df, group_col, schema, arrow_fields, _worker)


def hupm_grouped(
    df: Any,
    group_col: str,
    transaction_col: str,
    item_col: str,
    utility_col: str,
    min_utility: float,
    max_len: int | None = None,
) -> Any:
    """Distribute High-Utility Pattern Mining (HUPM) across PySpark partitions.

    This function groups a PySpark DataFrame by `group_col` and applies
    `HUPM.from_transactions` to each group concurrently across the cluster.

    Parameters
    ----------
    df
        The input `pyspark.sql.DataFrame`.
    group_col
        The column to group by (e.g. `store_id`).
    transaction_col
        The column identifying the transaction within each group.
    item_col
        The column containing the numeric item IDs.
    utility_col
        The column containing the numeric utility (e.g., profit) of the item in the transaction.
    min_utility
        The minimum total utility required to consider a pattern "high-utility".
    max_len
        Maximum length of the itemsets to mine.

    Returns
    -------
    pyspark.sql.DataFrame
        A PySpark DataFrame containing:
        - `group_col`
        - `utility` (double/float64)
        - `itemset` (array of longs/int64)
    """
    pa = import_optional_dependency("pyarrow")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    schema = T.StructType(
        [
            T.StructField(group_col, T.StringType(), True),
            T.StructField("utility", T.DoubleType(), True),
            T.StructField("itemset", T.ArrayType(T.LongType()), True),
        ]
    )
    arrow_fields = [(group_col, pa.string()), ("utility", pa.float64()), ("itemset", pa.list_(pa.int64()))]

    def _worker(group_id: str, pdf: pd.DataFrame) -> pd.DataFrame:
        from rusket.miners.hupm import HUPM

        res = HUPM.from_transactions(
            data=pdf,
            transaction_col=transaction_col,
            item_col=item_col,
            utility_col=utility_col,
            min_utility=min_utility,
            max_len=max_len,
        ).mine()
        if not res.empty:
            res["itemset"] = res["itemset"].apply(lambda seq: [int(x) for x in seq])
        res.insert(0, group_col, group_id)
        return res

    return _apply_grouped_udf(df, group_col, schema, arrow_fields, _worker)


def rules_grouped(
    df: Any,
    group_col: str,
    num_itemsets: dict[Any, int] | int,
    metric: str = "confidence",
    min_threshold: float = 0.8,
) -> Any:
    """Distribute Association Rule Mining across PySpark partitions.

    This takes the frequent itemsets DataFrame (output of `mine_grouped`)
    and applies `association_rules` uniformly across the groups.

    Parameters
    ----------
    df
        The PySpark `DataFrame` containing frequent itemsets.
    group_col
        The column to group by.
    num_itemsets
        A dictionary mapping group IDs to their total transaction count,
        or a single integer if all groups have the same number of transactions.
    metric
        The metric to filter by (e.g. "confidence", "lift").
    min_threshold
        The minimal threshold for the evaluation metric.

    Returns
    -------
    pyspark.sql.DataFrame
        A DataFrame containing antecedents, consequents, and all rule metrics,
        prepended with the `group_col`.
    """
    pd_mod = import_optional_dependency("pandas")
    pa = import_optional_dependency("pyarrow")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    schema = T.StructType(
        [
            T.StructField(group_col, T.StringType(), True),
            T.StructField("antecedents", T.ArrayType(T.StringType()), True),
            T.StructField("consequents", T.ArrayType(T.StringType()), True),
            *(T.StructField(m, T.DoubleType(), True) for m in _ALL_RULE_METRICS),
        ]
    )
    arrow_fields = [
        (group_col, pa.string()),
        ("antecedents", pa.list_(pa.string())),
        ("consequents", pa.list_(pa.string())),
        *((m, pa.float64()) for m in _ALL_RULE_METRICS),
    ]

    def _worker(group_id: str, pdf: pd.DataFrame) -> pd.DataFrame:
        from rusket.miners.association_rules import association_rules

        if isinstance(num_itemsets, dict):
            key_int = int(group_id) if group_id.isdigit() else group_id
            num_tx = int(num_itemsets.get(group_id, num_itemsets.get(key_int, 0)))
        else:
            num_tx = int(num_itemsets) if num_itemsets is not None else 0

        res = association_rules(
            df=pdf,
            num_itemsets=num_tx,
            metric=metric,
            min_threshold=min_threshold,
            return_metrics=_ALL_RULE_METRICS,
        )
        if not res.empty:
            res["antecedents"] = res["antecedents"].apply(list)
            res["consequents"] = res["consequents"].apply(list)
        else:
            res = pd_mod.DataFrame(columns=["antecedents", "consequents", *_ALL_RULE_METRICS])
        res.insert(0, group_col, group_id)
        return res

    return _apply_grouped_udf(df, group_col, schema, arrow_fields, _worker)


def recommend_batches(
    df: Any,
    model: Any,
    user_col: str = "user_id",
    k: int = 5,
) -> Any:
    """Distribute Batch Recommendations across PySpark partitions.

    This function uses `mapInArrow` to process partitions of users concurrently,
    applying a pre-fitted `Recommender` (or `ALS`) to each chunk.

    Parameters
    ----------
    df
        The PySpark `DataFrame` containing user histories (must contain `user_col`).
    model
        The pre-trained `Recommender` or `ALS` model instance to use for scoring.
    user_col
        The column identifying the user.
    k
        The number of top recommendations to return per user.

    Returns
    -------
    pyspark.sql.DataFrame
        A DataFrame with two columns:
        - `user_col`
        - `recommended_items` (array of longs/int64)
    """
    pd_mod = import_optional_dependency("pandas")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    try:
        from rusket.recommenders.recommend import Recommender

        rec = model if isinstance(model, Recommender) else Recommender(model=model)
    except Exception:
        rec = model

    schema = T.StructType(
        [
            T.StructField(user_col, T.StringType(), True),
            T.StructField("recommended_items", T.ArrayType(T.IntegerType()), True),
        ]
    )

    b_rec = df.sparkSession.sparkContext.broadcast(rec)

    def _score_row(row: Any) -> tuple[str, list[int]]:
        import numpy as np

        out = b_rec.value.predict_next_chunk(pd_mod.DataFrame([row.asDict()]), user_col=user_col, k=k)
        uid = str(out.iloc[0][user_col])
        seq = out.iloc[0]["recommended_items"]
        items = [int(x) for x in (seq if isinstance(seq, np.ndarray) else list(seq))]
        return (uid, items)

    try:
        result_df = df.sparkSession.createDataFrame(df.rdd.map(_score_row), schema=schema)
        return result_df.localCheckpoint(eager=True)
    finally:
        b_rec.unpersist()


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
    """Distribute ALS collaborative filtering across PySpark partitions.

    This function groups a PySpark DataFrame by `group_col` and applies
    `ALS` to each group concurrently across the cluster. After fitting the model,
    it returns the top `k` recommendations for each user in the group.

    Parameters
    ----------
    df
        The input `pyspark.sql.DataFrame`.
    group_col
        The column to group by (e.g. `store_id`).
    user_col
        The column identifying the user.
    item_col
        The column identifying the item.
    rating_col
        The column containing the rating or interaction weight. If None, assumes implicit feedback.
    factors
        Number of latent factors for ALS.
    regularization
        L2 regularization weight for ALS.
    alpha
        Confidence scaling for implicit ALS: ``confidence = 1 + alpha * r``.
    iterations
        Number of ALS outer iterations.
    k
        The number of top recommendations to return per user.
    **kwargs
        Additional arguments passed to `ALS` initialization (e.g., `cg_iters`, `use_cholesky`, `anderson_m`).

    Returns
    -------
    pyspark.sql.DataFrame
        A PySpark DataFrame containing:
        - `group_col`
        - `user_col`
        - `recommended_items` (array of strings — external item labels, stringified;
          `batch_recommend` resolves internal indices through ``_item_labels``, and
          those labels may be non-numeric or wider than int32, so they are carried
          as strings rather than truncated/cast to an integer type)
    """
    pd_mod = import_optional_dependency("pandas")
    pa = import_optional_dependency("pyarrow")
    T = import_optional_dependency("pyspark.sql.types", "pyspark")

    schema = T.StructType(
        [
            T.StructField(group_col, T.StringType(), True),
            T.StructField(user_col, T.StringType(), True),
            T.StructField("recommended_items", T.ArrayType(T.StringType()), True),
        ]
    )
    arrow_fields = [
        (group_col, pa.string()),
        (user_col, pa.string()),
        ("recommended_items", pa.list_(pa.string())),
    ]

    def _worker(group_id: str, pdf: pd.DataFrame) -> pd.DataFrame:
        from rusket.recommenders.als import ALS

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                model = ALS(
                    factors=factors,
                    regularization=regularization,
                    alpha=alpha,
                    iterations=iterations,
                    **kwargs,
                )
                model.fit_transactions(data=pdf, user_col=user_col, item_col=item_col, rating_col=rating_col)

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
            res = pd_mod.DataFrame(
                {
                    user_col: all_uids,
                    "recommended_items": [by_user.get(uid, []) for uid in all_uids],
                }
            )
        except Exception as err:
            raise RuntimeError(f"als_grouped worker failed for group {group_id!r}: {err}") from err

        res.insert(0, group_col, group_id)
        return res

    return _apply_grouped_udf(df, group_col, schema, arrow_fields, _worker)
