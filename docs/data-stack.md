# Modern Data Stack & Zero-Copy Arrow

`rusket` uses the **Apache Arrow PyCapsule interface** to move tabular data between Python data engines and Rust with zero unnecessary copies. You can feed DuckDB relations, Polars DataFrames, Arrow-backed Pandas DataFrames, PyArrow Tables, and PySpark DataFrames directly into `rusket` miners and recommenders.

## Zero-Copy Integration Flow

```mermaid
flowchart LR
    DuckDB["DuckDB\n(mine_duckdb / FPMiner)"] --> Arrow["Apache Arrow\nPyCapsule / RecordBatch"]
    Polars["Polars\n(from_polars / LazyFrame)"] --> Arrow
    Pandas["Pandas (Arrow / NumPy)\n(from_pandas)"] --> Arrow
    Spark["PySpark / Databricks\n(mine_spark / grouped UDFs)"] --> Arrow
    Arrow --> Core["Rust Core Engine\n(Mining, ALS, EASE, GRU4Rec)"]
    Core --> Out["Arrow / Polars / Pandas /\nDuckDB Table / Spark DF"]
```

---

## DuckDB (`mine_duckdb`, `FPMiner`, `recommend_table`)

Mine transactions directly from a DuckDB connection or SQL query without materializing an intermediate Pandas DataFrame:

```python
import duckdb
import rusket

con = duckdb.connect()
con.execute("""
    CREATE TABLE orders AS
    SELECT * FROM (VALUES
        (1, 0), (1, 1),
        (2, 0), (2, 1), (2, 2),
        (3, 1), (3, 2),
        (4, 0), (4, 1), (4, 3)
    ) AS t(order_id, item_idx)
""")

# One-shot SQL mining
itemsets = rusket.mine_duckdb(
    con,
    "SELECT order_id, item_idx FROM orders",
    n_items=4,
    txn_col="order_id",
    item_col="item_idx",
    min_support=0.5,
    method="fpgrowth",
    column_names=["milk", "bread", "butter", "eggs"],
)
```

For datasets larger than memory, stream Arrow batches incrementally through `FPMiner`:

```python
import rusket

miner = rusket.FPMiner(n_items=4)
miner.add_arrow_stream(con.sql("SELECT order_id, item_idx FROM orders"), "order_id", "item_idx")
streamed_itemsets = miner.mine(min_support=0.5)
```

You can also score users in bulk and return an Arrow/DataFrame table directly via `model.recommend_table()` for seamless DuckDB registration:

```python
# Given a fitted recommender `model`:
# rec_table = model.recommend_table(n=10, exclude_seen=True)
# con.register("recs", rec_table)
```

---

## Polars

Pass Polars DataFrames directly into `from_polars`, `from_transactions`, or any miner/recommender:

```python
import polars as pl
import rusket

pl_df = pl.DataFrame({
    "order_id": [1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
    "item": ["milk", "bread", "milk", "bread", "butter", "bread", "butter", "milk", "bread", "eggs"],
})

itemsets = rusket.FPGrowth.from_transactions(
    pl_df, transaction_col="order_id", item_col="item", min_support=0.5
).mine()

# One-hot encode to Polars DataFrame, or build a CSR matrix directly for recommenders
ohe_pl = rusket.from_polars(pl_df, transaction_col="order_id", item_col="item")
csr, item_names = rusket.from_transactions_csr(pl_df, transaction_col="order_id", item_col="item")
```

For more Polars patterns, see [Polars Support](polars.md).

---

## Pandas (Arrow & NumPy Backends)

`from_pandas` and `from_transactions` accept both classic NumPy-backed Pandas DataFrames and PyArrow-backed Pandas DataFrames (`dtype_backend="pyarrow"`):

```python
import pandas as pd
import rusket

pdf = pd.DataFrame({
    "user_id": [1, 1, 2, 2, 3],
    "item_id": ["a", "b", "b", "c", "a"],
    "rating": [1.0, 1.0, 1.0, 1.0, 1.0],
}).convert_dtypes(dtype_backend="pyarrow")

model = rusket.ALS.from_transactions(
    pdf, user_col="user_id", item_col="item_id", rating_col="rating", factors=16
).fit()
```

---

## PySpark & Databricks

`rusket.spark` distributes mining and batch recommendation across Spark executors using Arrow-serialized Pandas UDFs:

| Function | Purpose |
| :--- | :--- |
| `rusket.mine_spark()` | Distributed frequent-itemset mining on a Spark DataFrame |
| `rusket.spark.mine_grouped()` | Per-group (e.g., per-store or per-region) mining |
| `rusket.spark.rules_grouped()` | Per-group association rules |
| `rusket.spark.prefixspan_grouped()` | Per-group sequential pattern mining |
| `rusket.spark.hupm_grouped()` | Per-group high-utility pattern mining |
| `rusket.spark.recommend_batches()` | Distributed batch inference across Spark partitions |
| `rusket.spark.to_spark()` | Convert a `rusket` output table back to a Spark DataFrame |

See [PySpark Integration](spark.md) and the [Databricks Cookbook](databricks_cookbook.md) for cluster deployment recipes.
