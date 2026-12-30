# Algorithm Catalog & Selection Guide

`rusket` includes 25+ Rust-accelerated algorithms spanning **frequent-pattern & sequential mining**, **matrix factorization**, **linear & graph collaborative filtering**, **hybrid/context models**, **sequential neural & Markov models**, and **generative semantic IDs**.

## Which Algorithm Should I Choose?

```mermaid
flowchart TD
    Start["What is your recommendation or mining task?"] --> Q1{"Need interpretable rules\nor itemsets?"}
    Q1 -->|Yes| Q2{"Order or utility matters?"}
    Q2 -->|"Basket co-occurrence"| Mining["FPGrowth / ECLAT / LCM / NegFIN"]
    Q2 -->|"Sequential order"| SeqMine["PrefixSpan"]
    Q2 -->|"Revenue / profit"| HUPM["HUPM (EFIM)"]

    Q1 -->|No| Q3{"Have an ordered sequence\nof events per user/session?"}
    Q3 -->|Yes| Q4{"Cold-start position-0\nor fast CPU training?"}
    Q4 -->|"Ultra-fast, explainable"| Trans["NextItemTransition"]
    Q4 -->|"Neural, BOS + user/context"| GRU["GRU4Rec"]
    Q4 -->|"Self-attention / bidirectional"| TransRec["SASRec / BERT4Rec / FPMC"]

    Q3 -->|No| Q5{"Have rich side features\n(user/item metadata)?"}
    Q5 -->|Yes| Hybrid["LightFM / FM"]
    Q5 -->|No| Q6{"Catalog size?"}
    Q6 -->|"Up to ~20k items\n(best Top-K accuracy)"| Linear["EASE / RDLAE / FEASE"]
    Q6 -->|"20k–500k+ items\n(scalable sparse/low-rank)"| Scale["ALS / eALS / SANSA / ELSA / RP3Beta / ItemKNN"]
    Q6 -->|"Need generative LLM IDs"| Gen["SemanticIDTokenizer / RQKMeans"]
```

---

## Decision Matrix

| Task / Scenario | Recommended Models | Complexity / Scale | Key Strengths |
| :--- | :--- | :--- | :--- |
| Market basket / association rules | `FPGrowth`, `Eclat`, `LCM`, `NegFIN` | Fast on millions of baskets | Exact support, confidence, lift, conviction |
| Profit / revenue-weighted baskets | `HUPM` (EFIM) | Fast on weighted transactions | Finds high-utility itemsets, not just frequent ones |
| Ordered event-sequence patterns | `PrefixSpan` | Linear in projected DBs | Captures multi-step funnels and repeat purchases |
| Top-K implicit CF (small–mid catalog) | `EASE`, `ELSA`, `SANSA`, `RP3Beta` | `EASE`: $O(I^2)$ RAM; `SANSA`/`ELSA`: low RAM | Closed-form or ultra-fast; hard to beat on NDCG@10 |
| Top-K implicit CF (large catalog) | `ALS`, `eALS`, `BPR`, `ItemKNN` | $O((U + I) \cdot f)$ | Scales to millions of users/items; Cholesky, eALS, Anderson acceleration |
| Explicit ratings (1–5 stars) | `SVD`, `NMF` | $O(\text{nnz} \cdot f)$ | Biased MF (SVD / SVD++) and non-negative factors (NMF) |
| Graph-based CF | `LightGCN`, `GFCF`, `RP3Beta` | Sparse message passing / 2-hop filter | Captures high-order bipartite neighborhoods |
| Real-time session co-occurrence | `CoVisitation` | Sparse top-K CSR | Time-decayed asymmetric/symmetric co-visitation |
| Cold-start & side features | `LightFM`, `FM` | $O(\text{nnz} \cdot f)$ | Incorporates user/item metadata and CTR features |
| Next-item session prediction | `GRU4Rec`, `NextItemTransition` | CPU-fast pure Rust | Position-0 BOS cold start, user/context conditioning |
| Long-range sequential attention | `SASRec`, `BERT4Rec`, `FPMC` | Transformer / Markov-MF | Causal or masked attention; gBCE loss |
| Generative recommendation IDs | `SemanticIDTokenizer`, `RQKMeans` | Residual k-means | Maps dense embeddings to discrete hierarchical token tuples |

---

## 1. Frequent Pattern & Sequence Mining

| Algorithm | Class / Function | Best For | Key Parameters |
| :--- | :--- | :--- | :--- |
| **FP-Growth** | `FPGrowth` / `fpgrowth()` | General sparse baskets | `min_support`, `max_len`, `use_colnames` |
| **Eclat** | `Eclat` / `eclat()` | Dense baskets, vertical bitsets | `min_support`, `max_len` |
| **LCM** | `LCM` | Closed frequent itemsets (compact output) | `min_support`, `max_len` |
| **NegFIN** | `NegFIN` / `FIN` | Very dense datasets with N-list / NegNodeset | `min_support`, `max_len` |
| **HUPM (EFIM)** | `HUPM` / `hupm()` | Revenue, margin, or quantity-weighted mining | `min_utility`, `max_len` |
| **PrefixSpan** | `PrefixSpan` / `prefixspan()` | Ordered sequential pattern mining | `min_support`, `max_len` |

```python
import pandas as pd
import rusket

df = pd.DataFrame({
    "tx": [1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
    "item": ["milk", "bread", "milk", "bread", "butter", "bread", "butter", "milk", "bread", "eggs"],
})

# FP-Growth via OOP API
miner = rusket.FPGrowth.from_transactions(df, transaction_col="tx", item_col="item", min_support=0.5)
itemsets = miner.mine()
rules = miner.association_rules(metric="lift", min_threshold=1.0)

# ECLAT / LCM / NegFIN share the exact same interface
closed = rusket.LCM.from_transactions(df, transaction_col="tx", item_col="item", min_support=0.5).mine()
negfin = rusket.NegFIN.from_transactions(df, transaction_col="tx", item_col="item", min_support=0.5).mine()

# Sequential pattern mining
seq_df = pd.DataFrame({
    "user": [1, 1, 1, 2, 2],
    "ts": [1, 2, 3, 1, 2],
    "item": ["view", "cart", "buy", "view", "buy"],
})
patterns = rusket.PrefixSpan.from_transactions(
    seq_df, transaction_col="user", item_col="item", timestamp_col="ts", min_support=2
).mine()
```

---

## 2. Collaborative Filtering (Matrix Factorization & Neighborhood)

| Algorithm | Class | Solver / Notes |
| :--- | :--- | :--- |
| **ALS / eALS** | `ALS`, `eALS` | Implicit weighted MF; supports CG, `use_cholesky=True`, `use_eals=True`, and `anderson_m` acceleration |
| **BPR** | `BPR` | Bayesian Personalized Ranking (pairwise SGD) |
| **SVD / SVD++** | `SVD` | Biased matrix factorization for explicit ratings |
| **NMF** | `NMF` | Non-negative matrix factorization for interpretable latent factors |
| **LightGCN** | `LightGCN` | Linear graph convolution with optional SSL contrastive loss (`ssl_ratio`, `ssl_weight`) |
| **ItemKNN / UserKNN** | `ItemKNN`, `UserKNN` | Sparse k-nearest neighbors with `bm25`, `tfidf`, `cosine`, or `count` weighting |

```python
import rusket

# Implicit ALS with eALS coordinate descent and Anderson acceleration
model = rusket.ALS(
    factors=64,
    regularization=0.05,
    alpha=40.0,
    iterations=15,
    use_eals=True,       # or use rusket.eALS(...)
    anderson_m=3,        # accelerate convergence
)
# model.fit(user_item_csr)

# Explicit SVD or NMF
svd = rusket.SVD(factors=64, learning_rate=0.005, regularization=0.02, iterations=20)
nmf = rusket.NMF(factors=32, iterations=100, regularization=0.01)

# LightGCN with self-supervised learning
gcn = rusket.LightGCN(factors=64, k_layers=3, ssl_ratio=0.1, ssl_weight=0.1, iterations=20)

# Sparse ItemKNN with BM25 weighting
knn = rusket.ItemKNN(method="bm25", k=50, bm25_k1=1.2, bm25_b=0.75)
```

---

## 3. Linear & Graph Autoencoders

Linear and graph models avoid noisy SGD and often deliver top-tier ranking quality in seconds:

- **`EASE`**: Closed-form ridge regression with zero-diagonal constraint. Built-in peak-memory guard (`max_memory_gb=8.0` default).
  - **RDLAE** (Relaxed Diagonal Linear Autoencoder): pass `diag_max=<float>` to `EASE(regularization=..., diag_max=0.2)`.
  - **FEASE** (Feature-Enhanced EASE): pass `content_prior=<matrix>` and `delta=<float>` to `EASE.fit()`.
- **`ELSA`**: Scalable low-rank linear autoencoder `(x @ A) @ A^T - x` that avoids the $O(I^2)$ dense matrix.
- **`SANSA`**: Sparse approximate Cholesky inverse for large catalogs (`l2`, `density`, `target_nnz_per_row`).
- **`RP3Beta`**: Random-walk 3-hop bipartite graph diffusion with popularity debiasing (`alpha`, `beta`).
- **`GFCF`**: Graph Filter-based Collaborative Filtering combining normalized 2-hop propagation with a low-pass SVD filter.
- **`CoVisitation`**: Time-decayed asymmetric or symmetric co-visitation graph with optional `event_weights`.

```python
import rusket

# Standard EASE
ease = rusket.EASE(regularization=500.0)

# Relaxed-diagonal EASE (RDLAE)
rdlae = rusket.EASE(regularization=500.0, diag_max=0.2)

# Scalable low-rank linear autoencoder
elsa = rusket.ELSA(factors=64, iterations=5, learning_rate=0.01)

# Sparse approximate EASE (SANSA)
sansa = rusket.SANSA(l2=100.0, density=0.01, target_nnz_per_row=64, refinement_steps=2)

# Graph diffusion & filtering
rp3 = rusket.RP3Beta(alpha=0.85, beta=0.4, top_k=100)
gfcf = rusket.GFCF(factors=64, alpha=0.5, n_iter=2)

# Time-decayed session co-visitation
covisit = rusket.CoVisitation(max_time_gap=86400.0, time_decay="inverse", top_k_neighbors=50)
```

---

## 4. Hybrid & Context-Aware Models

| Algorithm | Class | Loss / Task |
| :--- | :--- | :--- |
| **LightFM** | `LightFM` | Hybrid MF with user/item side features; `loss="warp" \| "bpr" \| "logistic"` |
| **Factorization Machine** | `FM` | Second-order feature interactions for CTR / conversion prediction |

```python
import rusket

lfm = rusket.LightFM(
    factors=32,
    loss="warp",
    learning_rate=0.05,
    user_alpha=1e-4,
    item_alpha=1e-4,
    epochs=20,
)

fm = rusket.FM(factors=8, learning_rate=0.05, regularization=0.01, iterations=100)
```

---

## 5. Generative Semantic IDs

`SemanticIDTokenizer` (aliased as `RQKMeans`) uses Residual Quantization K-Means in Rust to compress continuous item embeddings (e.g., from ALS, BERT, or multimodal encoders) into discrete hierarchical token tuples suitable for generative recommenders and LLM prompts.

```python
import numpy as np
import rusket

rng = np.random.default_rng(42)
embeddings = rng.standard_normal((500, 32)).astype(np.float32)

tok = rusket.SemanticIDTokenizer(
    n_levels=3,
    codebook_size=64,
    max_iter=25,
    projected=True,
    deduplicate=False,
    seed=42,
)
codes = tok.fit(embeddings).encode(embeddings)  # shape: (500, 3), int32 hierarchical IDs
```

---

## 6. Sequential Models

See the dedicated [Sequential & Next-Item Prediction](sequential.md) guide for full workflows covering:

- **`GRU4Rec`**: Pure-Rust weight-tied GRU with learned `BOS` cold start, user+context conditioning, and warm-start vocabulary transfer.
- **`NextItemTransition`**: Multi-order distance-decayed Markov transitions, hierarchical cold-start backoff, active-catalog filtering, and `predict_end_probability()`.
- **`SASRec`**: Causal self-attention Transformer with optional time-aware attention and gBCE loss.
- **`BERT4Rec`**: Bidirectional masked self-attention Transformer.
- **`FPMC`**: Factorized Personalized Markov Chains (MF + 1-step transition).
