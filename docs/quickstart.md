# Quick Start

Install rusket and run your first Market Basket Analysis in minutes.

## Installation

=== "pip"
    ```bash
    pip install rusket
    ```

=== "uv"
    ```bash
    uv add rusket
    ```

=== "conda"
    ```bash
    pip install rusket  # rusket is not on conda-forge yet
    ```

To also enable **Polars** support:

=== "pip"
    ```bash
    pip install "rusket[polars]"
    ```

=== "uv"
    ```bash
    uv add "rusket[polars]"
    ```



---

## Business Scenario — Supermarket Cross-Selling

## Step 1 — Prepare your data

`FPGrowth` expects a **one-hot encoded** DataFrame where rows are transactions and columns are products.

```python
import pandas as pd
from rusket import FPGrowth

orders = pd.DataFrame({
    "receipt_id": [1001, 1001, 1001, 1002, 1002, 1003, 1003, 1004, 1004, 1004, 1004],
    "product":    ["milk", "bread", "butter",
                   "milk", "eggs",
                   "bread", "butter",
                   "milk", "bread", "eggs", "coffee"],
})

model = FPGrowth.from_transactions(orders, transaction_col="receipt_id", item_col="product", min_support=0.4)
```

---

## Step 2 — Mine frequent product combinations

```python
freq = model.mine(use_colnames=True)
print(freq.sort_values("support", ascending=False))
```

!!! tip
    `FPGrowth` picks `Eclat` for sparse data (density < 0.15) and `FPGrowth` for dense data.

---

## Step 3 — Generate "Frequently Bought Together" rules

```python
rules = model.association_rules(metric="confidence", min_threshold=0.6)
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
```

---

## Recommendations

```python
basket_contents = ["milk", "bread"]
suggestions = model.recommend_for_cart(basket_contents, n=3)
```

---

## Billion-Scale Streaming

```python
import pyarrow.parquet as pq
from rusket import FPMiner

miner = FPMiner(n_items=500_000)

parquet_file = pq.ParquetFile("sales_fact.parquet")
for batch in parquet_file.iter_batches(batch_size=10_000_000, columns=["receipt_id", "product_idx"]):
    txn = batch.column("receipt_id").to_numpy(zero_copy_only=False).astype("int64", copy=False)
    item = batch.column("product_idx").to_numpy(zero_copy_only=False).astype("int32", copy=False)
    miner.add_chunk(txn, item)

freq  = miner.mine(min_support=0.001, max_len=3)
rules = miner.association_rules()
```

!!! tip
    Peak Python memory = one chunk. Rust holds the per-transaction item lists. The final mining step passes CSR arrays directly — zero copies.

### Direct CSR path

```python
import numpy as np
from scipy import sparse as sp
from rusket import FPGrowth

receipt_ids = [0, 0, 1, 1, 2, 2]
sku_indices = [0, 1, 0, 2, 0, 1]
sku_names = ["milk", "bread", "butter"]
n_receipts, n_skus = 3, len(sku_names)

csr = sp.csr_matrix(
    (np.ones(len(receipt_ids), dtype=np.int8), (receipt_ids, sku_indices)),
    shape=(n_receipts, n_skus),
)
freq = FPGrowth(csr, item_names=sku_names, min_support=0.5).mine()
```

---

## What's Next?

- [Algorithms](algorithms.md) — Explore `CoVisitation`, `LightFM`, `SemanticIDTokenizer`, `EASE`/`FEASE`/`RDLAE`, and mining algorithms
- [Sequential Models](sequential.md) — Session-based modeling with `GRU4Rec`, `NextItemTransition`, `FPMC`, `SASRec`, and `BERT4Rec`
- [ONNX Export & Serving](onnx.md) — Zero-dependency `export_onnx()` and `OnnxSession` inference
- [Modern Data Stack](data-stack.md) — DuckDB zero-copy round-trips, Polars, Arrow, and PySpark
- [Evaluation](evaluation.md) — Ranking metrics, splits, cross-validation, and multi-stage pipelines
- [Persistence](persistence.md) — Portable `.rusket` safetensors format
- [Pure-Rust Crate](rust.md) — Use `rusket` directly in Rust services
- [Recommender Workflows](recommender.md) — End-to-end cart, personalized, and hybrid examples
- [API Reference](api-reference.md) — Full parameter documentation

## Saving and Serving Models

`rusket` models use a unified `BaseModel` that provides `.save()` and `.load()` functionality. You can also export trained models to a Vector Database (like LanceDB, FAISS, or Qdrant) for fast, real-time serving in production.

```python
import numpy as np
from scipy import sparse as sp
import rusket

interactions = sp.csr_matrix(
    np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=np.float32)
)

# 1. Train the model
model = rusket.ALS(factors=8, iterations=5, seed=42).fit(interactions)

# 2. Save your trained model to disk (portable .rusket format)
model.save("my_als_model.rusket")

# 3. Load it back using the generic loader
loaded_model = rusket.load_model("my_als_model.rusket")

# 4. Export the embeddings for a Vector Database
items_df = rusket.export_item_factors(
    loaded_model,
    normalize=True,     # Best for Cosine Similarity search
    format="pandas",
)
```

Then index `items_df` in your vector database of choice (e.g., LanceDB, Qdrant, pgvector):

```python
import lancedb

# Create a local vector database
db = lancedb.connect("./lancedb_store")
table = db.create_table("items", data=items_df)

# Query the table with a specific user's latent factors
user_emb = loaded_model.user_factors[0]

# Normalize user vector identically to items
user_emb = user_emb / max(np.linalg.norm(user_emb), 1e-9)

# Retrieve top 5 item recommendations for this user!
results = table.search(user_emb).limit(5).to_pandas()
print(results)
```
