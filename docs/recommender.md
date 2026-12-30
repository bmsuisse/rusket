# Recommender Workflows

Three complementary recommendation strategies: cart add-ons, personalised "For You", and hybrid models.

`rusket` provides three complementary recommendation strategies that cover the most common revenue-generating use cases in e-commerce, retail, and content platforms.

| Strategy | Best for | API |
|---|---|---|
| **"Frequently Bought Together"** | Cart add-ons, shelf placement | `FPGrowth` / `Eclat` |
| **"For You" (Personalised)** | Homepage, email, loyalty | `ALS` / `BPR` / `LightFM` |
| **Nearest Neighbors & Co-Visitation** | Simple, strong baselines & real-time session signals | `ItemKNN` / `UserKNN` / `CoVisitation` |
| **High-Recall Linear Autoencoders** | Closed-form & sparse SOTA recommenders | `EASE` / `FEASE` / `RDLAE` / `SANSA` |
| **Hybrid** | Blend both signals | `Recommender` |
| **Hybrid Embedding Fusion** | CF + semantic text in one vector space | `HybridEmbeddingIndex` |

For the full algorithm catalog and model-selection guide, see [Algorithms](algorithms.md). To deploy trained recommenders with zero-dependency ONNX export, see [ONNX Export & Serving](onnx.md).

---

## "Frequently Bought Together" — Cart Recommendations

```python
import pandas as pd
from rusket import FPGrowth

checkouts = pd.DataFrame({
    "receipt_id": [1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
    "product":    ["espresso_beans", "grinder",
                   "espresso_beans", "milk_frother", "travel_mug",
                   "grinder", "milk_frother",
                   "espresso_beans", "grinder", "descaler"],
})

model = FPGrowth.from_transactions(
    checkouts,
    transaction_col="receipt_id",
    item_col="product",
    min_support=0.3,
)

basket   = ["grinder"]
add_ons  = model.recommend_for_cart(basket, n=3)
rules = model.association_rules(metric="lift", min_threshold=1.0)
```

---

## "For You" — Personalised Recommendations with ALS / BPR

- **ALS** — best for score prediction and serendipitous discovery
- **BPR** — best when you care only about top-N ranking

```python
import numpy as np
from scipy import sparse as sp
from rusket import ALS, BPR

purchases = pd.DataFrame({
    "customer_id": [1001, 1001, 1001, 1002, 1002, 1003],
    "sku":         ["A10", "B22", "C15",  "A10", "D33",  "B22"],
    "revenue":     [29.99, 49.00, 9.99,  29.99, 15.00, 49.00],
})

als = ALS.from_transactions(
    purchases,
    user_col="customer_id",
    item_col="sku",
    rating_col="revenue",
    factors=16,
    iterations=15,
    alpha=40.0,
    seed=42,
).fit()

user_item_csr = sp.csr_matrix(
    np.array([[1, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]], dtype=np.float32)
)
bpr = BPR(factors=16, learning_rate=0.05, iterations=50, seed=42).fit(user_item_csr)
```

### Getting recommendations

```python
# recommend_items / recommend_users accept 0-based internal indices
items, scores = als.recommend_items(user_id=0, n=3, exclude_seen=True)
top_customers, scores = als.recommend_users(item_id=0, n=3)
```

---

## The Hybrid Recommender

```python
from rusket import ALS, FPGrowth, Recommender

als  = ALS(factors=16, iterations=15, seed=42).fit(user_item_csr)
basket_ohe = pd.DataFrame(user_item_csr.toarray().astype(bool), columns=["espresso_beans", "grinder", "milk_frother", "descaler"])
model = FPGrowth(basket_ohe, min_support=0.3)
freq  = model.mine()
rules = model.association_rules(metric="lift", min_threshold=0.5)
rec = Recommender(model=als, rules_df=rules)
```

### 1. Personalised homepage ("For You")

```python
items, scores = rec.recommend_for_user(user_id=0, n=3)
```

### 2. Hybrid — CF + product embeddings

```python
product_vectors = np.random.default_rng(42).standard_normal((user_item_csr.shape[1], 8)).astype(np.float32)
rec = Recommender(model=als, rules_df=rules, item_embeddings=product_vectors)

items, scores = rec.recommend_for_user(
    user_id=0, n=3, alpha=0.7,
    target_item_for_semantic=1,
)
```

### 3. Cart-based "Frequently Bought Together"

```python
cart = ["espresso_beans", "grinder"]
add_ons = rec.recommend_for_cart(cart, n=3)
```

### 4. Databricks / Batch scoring — high speed cross-sell generation

Avoid slow Python `for` loops by using the Rust-accelerated `batch_recommend` to score all users across all CPU cores simultaneously.

```python
# Returns a native Polars DataFrame instantly: [user_id, item_id, score]
recommendations_pl = als.batch_recommend(n=10, format="polars")

# Need it in Delta Lake? Export factors and scores directly to Spark DataFrames!
user_factors_df = als.export_user_factors(normalize=True, format="spark")
item_factors_df = als.export_factors(normalize=True, format="spark")

# Save to Delta
user_factors_df.write.format("delta").mode("overwrite").saveAsTable("silver_layer.user_embeddings")
item_factors_df.write.format("delta").mode("overwrite").saveAsTable("silver_layer.item_embeddings")
```

---

## Hybrid Embedding Fusion — CF + Semantic in One Vector Space

The `Recommender` above blends signals at **scoring time**. For deeper fusion — building a single ANN index, exporting to a vector DB, or clustering items — use `HybridEmbeddingIndex` to fuse CF and semantic embedding spaces at the **vector level**.

### Why fuse embeddings?

- **CF embeddings** (from ALS, BPR, etc.) capture behavioral patterns — *who bought what*
- **Semantic embeddings** (from sentence-transformers, OpenAI, TF-IDF) capture content meaning — *what the product is about*
- **Cold-start items** with few interactions but rich descriptions benefit from semantic signal
- **Single ANN index** for sub-ms retrieval instead of querying two separate spaces

### Quick start

```python
import rusket

# 1. Train ALS
als = rusket.ALS(factors=64, iterations=15).fit(interactions)

# 2. Get semantic embeddings (e.g. from sentence-transformers)
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("all-MiniLM-L6-v2")
text_vectors = encoder.encode(product_descriptions)  # (n_items, 384)

# 3. Fuse into a single hybrid vector space
hybrid = rusket.HybridEmbeddingIndex(
    cf_embeddings=als.item_factors,       # (n_items, 64)
    semantic_embeddings=text_vectors,      # (n_items, 384)
    strategy="weighted_concat",            # default
    alpha=0.6,                             # 60% CF, 40% semantic
)

# 4. Query: similar items via cosine on fused space
ids, scores = hybrid.query(item_id=42, n=10)
```

### Fusion strategies

| Strategy | Description | Output dim | Use case |
|---|---|---|---|
| `"concat"` | L2-normalise each, concatenate | `d_cf + d_sem` | Equal importance, no tuning |
| `"weighted_concat"` | Scale by `α` / `1−α`, concat | `d_cf + d_sem` | **Default** — tune `alpha` |
| `"projection"` | Concat + PCA down | `projection_dim` | Compact vectors for production |

!!! tip "Choosing alpha"
    Start with `alpha=0.5` (equal blend). Increase toward `1.0` if you have dense interaction data; decrease toward `0.0` for catalogs with rich text but sparse interactions (cold-start heavy).

### Build an ANN index

```python
# Native Rust HNSW ANN (zero dependencies)
ann = hybrid.build_ann_index(backend="native")
neighbors, dists = ann.kneighbors(hybrid.fused_embeddings[[42]], n_neighbors=10)

# Or FAISS HNSW (requires faiss-cpu / faiss-gpu)
ann = hybrid.build_ann_index(backend="faiss", index_type="hnsw")
```

### Export to a vector DB

```python
# Exports the fused vectors to any supported backend
hybrid.export_vectors(qdrant_client, collection_name="hybrid_items")
hybrid.export_vectors(pg_conn, table_name="hybrid_items")  # pgvector
```

### Standalone function

If you only need the fused matrix (no index or query methods):

```python
import rusket

text_vectors = np.random.default_rng(42).standard_normal((als.item_factors.shape[0], 32)).astype(np.float32)
fused = rusket.fuse_embeddings(
    cf_embeddings=als.item_factors,
    semantic_embeddings=text_vectors,
    strategy="weighted_concat",
    alpha=0.6,
)
# fused.shape → (n_items, d_cf + 32)
```

---

## Nearest-Neighbor Collaborative Filtering — ItemKNN & UserKNN

Two complementary memory-based methods that consistently rank among the **top performers** in academic benchmarks ([Anelli et al. 2022](https://arxiv.org/abs/2203.01155)).

- **ItemKNN** — Finds items similar to what the user already liked. Computes item-item similarity via `X^T · X`.
- **UserKNN** — Finds users similar to the target and recommends what they liked. Computes user-user similarity via `X · X^T`.

Both support **BM25**, **TF-IDF**, **Cosine**, and raw **Count** weighting. The top-K neighbor pruning runs in parallel Rust.

### ItemKNN — "Customers who bought X also bought Y"

```python
from rusket import ItemKNN

item_knn = ItemKNN.from_transactions(
    purchases, user_col="customer_id", item_col="sku",
    method="bm25", k=10,
).fit()

items, scores = item_knn.recommend_items(user_id=0, n=3, exclude_seen=True)
```

### UserKNN — "Users similar to you enjoyed these"

```python
from rusket import UserKNN

user_knn = UserKNN.from_transactions(
    purchases, user_col="customer_id", item_col="sku",
    method="cosine", k=10,
).fit()

items, scores = user_knn.recommend_items(user_id=0, n=3, exclude_seen=True)
```

### Weighting methods

| Method | Description | Best for |
|---|---|---|
| `"bm25"` | BM25 term-frequency saturation + IDF | Long-tail catalogs (e-commerce) |
| `"tfidf"` | Standard TF-IDF weighting | General purpose |
| `"cosine"` | Row-normalized for cosine similarity | Dense datasets |
| `"count"` | Raw interaction counts (no weighting) | Quick baseline |

!!! tip "Which to choose?"
    Start with `ItemKNN(method="bm25")` — it's fast and robust. Switch to `UserKNN` for denser datasets or more diverse results. Evaluate both with `rusket.evaluate()`.

---

## Item-to-Item Similarity — "You May Also Like"

```python
from rusket import ALS

als = ALS(factors=16, iterations=10, seed=42).fit(user_item_csr)
similar_skus, similarity_scores = als.similar_items(item_id=1, n=3)
```

!!! note "Latent-space similarity"
    Discovers implicit relationships — a premium coffee grinder may cluster tightly with an espresso machine even if they're rarely purchased in the same basket, because the *same type of customer* buys both.

---

## Cross-Selling Potential Scoring

```python
from rusket import score_potential

purchase_histories = [[0, 1], [1, 2]]
accessory_skus = [2, 3]
potential = score_potential(
    user_history=purchase_histories,
    model=als,
    target_categories=accessory_skus,
)
```

---

## Analytics Helpers

### Substitute / Cannibalising Products

```python
from rusket import find_substitutes

subs = find_substitutes(rules, max_lift=0.8)
```

### Customer Saturation

```python
from rusket import customer_saturation

purchases_df = pd.DataFrame({
    "customer_id": [1001, 1001, 1002, 1003, 1003, 1003],
    "category_id": ["coffee", "dairy", "coffee", "coffee", "dairy", "bakery"],
})
saturation = customer_saturation(
    purchases_df, user_col="customer_id", category_col="category_id",
)
```

---

## Vector DB Export

```python
df_vectors = als.export_factors(include_labels=True)

import lancedb
db    = lancedb.connect("./product_vectors")
table = db.create_table("skus", data=df_vectors, mode="overwrite")
```

---

## Graph Analytics — Product Community Detection

```python
from rusket.viz import to_networkx
import networkx as nx

G = to_networkx(rules_df, edge_attr="lift")
centrality = nx.pagerank(G, weight="lift")
top_gateway = sorted(centrality, key=centrality.get, reverse=True)[:5]
```
