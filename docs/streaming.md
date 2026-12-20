# Streaming & Big Data

Handle billions of rows of transaction data without running out of memory using rusket's `FPMiner` streaming accumulator.

When dealing with extremely large transactional datasets — such as billions of rows of e-commerce clickstreams or year-long retail logs — loading the entire one-hot encoded matrix into RAM (even as a sparse matrix) may exhaust your system's memory.

To solve this, `rusket` includes `FPMiner`, a highly optimized streaming accumulator written completely in Rust.

## The Streaming Concept

Instead of converting a "long-format" event log `(user_id, item_id)` into a massive `N × M` sparse matrix, the `FPMiner` accepts small, memory-safe chunks of raw integers.

Rust accumulates these `(transaction_id, item_id)` pairs internally using a highly efficient `HashMap<i64, Vec<i32>>`. Because this happens incrementally:

1. **Python memory** overhead is strictly limited to the size of a single chunk (e.g., 10 million rows).
2. **Matrix pivoting** (Group-By operations) is avoided entirely.

```mermaid
graph LR
    A["Parquet File<br/>(1 Billion Rows)"] --> B["Python Chunk<br/>(10M Rows)"]
    B -->|Stream| C["Rust FPMiner<br/>(Accumulates inside Heap)"]
    C -->|Next Chunk| A
    C -->|mine()| D["Frequent Itemsets<br/>pd.DataFrame"]
```

## Reading from Disk (Parquet / CSV)

```python
import pyarrow.parquet as pq
from rusket import FPMiner

miner = FPMiner(n_items=100_000)

parquet_file = pq.ParquetFile("massive_event_log.parquet")
for batch in parquet_file.iter_batches(batch_size=10_000_000, columns=["user_session", "product_id"]):
    txn_ids = batch.column("user_session").to_numpy(zero_copy_only=False).astype("int64", copy=False)
    item_ids = batch.column("product_id").to_numpy(zero_copy_only=False).astype("int32", copy=False)
    miner.add_chunk(txn_ids, item_ids)

freq_itemsets = miner.mine(
    min_support=0.005,
    max_len=4,
    method="auto"
)
```

## Arrow and DuckDB Integrations

`rusket` speaks the Arrow PyCapsule interface (`__arrow_c_stream__` / `__arrow_c_schema__`) in both directions, so DuckDB relations stream directly into Rust and recommendations come back as a zero-copy `rusket.Table` that DuckDB can query and join directly.

### 1. Streaming Pattern Mining (`mine_duckdb`)

```python
import duckdb
import rusket

con = duckdb.connect("my_analytics_db.duckdb")

freq = rusket.mine_duckdb(
    con=con,
    query="SELECT session_id, product_idx FROM sales WHERE region = 'EMEA'",
    n_items=50_000,
    txn_col="session_id",
    item_col="product_idx",
    min_support=0.01,
    method="eclat",
    chunk_size=5_000_000,
)
```

### 2. Zero-Copy Recommender Round-Trip (`DuckDB → rusket → DuckDB SQL`)

```python
import duckdb
import rusket

con = duckdb.connect("my_analytics_db.duckdb")

model = rusket.RP3Beta.from_transactions(
    con.sql("SELECT user_id, item_id, weight FROM orders"),
    user_col="user_id",
    item_col="item_id",
    rating_col="weight",
).fit()

# Returns a zero-copy rusket.Table (user_id, item_id, score)
recs = model.recommend_table(n=5, exclude_seen=True)

con.sql("""
    SELECT r.user_id, r.item_id, p.category, r.score
    FROM recs r
    JOIN products p USING (item_id)
    ORDER BY r.user_id, r.score DESC
""").show()
```

See [`examples/16_duckdb_integration.py`](https://github.com/bmsuisse/rusket/blob/main/examples/16_duckdb_integration.py) for a complete runnable script covering `mine_duckdb`, `FPMiner.add_arrow_stream`, `from_transactions_csr`, `ALS`/`RP3Beta` → `recommend_table()`, and `FPGrowth.from_transactions`.
