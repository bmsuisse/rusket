<p align="center">
  <img src="docs/assets/logo_wide.svg" alt="rusket logo" width="520" height="200" />
</p>

<p align="center">
  <strong>Ultra-fast Recommender Engines, Next-Item Prediction & Market Basket Analysis for Python and Rust.</strong><br>
  <em>Pure-Rust core · Zero Python runtime dependencies · Zero-copy Arrow/DuckDB/Polars/Spark · Pure-Rust ONNX export</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/rusket/"><img src="https://img.shields.io/pypi/v/rusket?color=%2334D058&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.88%2B-orange?logo=rust" alt="Rust"></a>
  <a href="https://crates.io/crates/rusket"><img src="https://img.shields.io/crates/v/rusket.svg?color=%23DEA584&logo=rust" alt="crates.io"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  <a href="https://bmsuisse.github.io/rusket/"><img src="https://img.shields.io/badge/docs-Zensical-blue" alt="Docs"></a>
</p>

---

**rusket** (v0.7.0) is a high-performance Recommender Engine and Market Basket Analysis library with a **pure-Rust core** and **zero Python runtime dependencies** (`dependencies = []`). No PyTorch, no TensorFlow, no JVM, no OpenBLAS required — just `pip install rusket` and go.

- **Zero-copy modern data stack:** Native **Arrow PyCapsule** (`__arrow_c_stream__`) interop for **DuckDB**, **Polars**, **Pandas (Arrow)**, **PySpark**, and **Databricks** in both directions.
- **Pure-Rust crate:** Use the standalone [`rusket`](https://crates.io/crates/rusket) crate on crates.io with zero Python/PyO3 dependencies — see the [Rust guide](docs/rust.md).
- **Zero-dependency ONNX export:** Built-in pure-Rust opset-17 protobuf encoder exports trained models directly to `.onnx` with zero external libraries; optional lazy serving via `OnnxSession` (`pip install "rusket[onnx]"`).

| | `rusket` | `LibRecommender` | `implicit` | `pyspark.ml` |
|---|---|---|---|---|
| **Core language** | Rust (PyO3) | TF + PyTorch + Cython | Cython / C++ | Scala / Java (JVM) |
| **Runtime deps** | **0** (`dependencies = []`) | TF + PyTorch + gensim (~2 GB) | OpenBLAS / MKL | JVM + Spark |
| **Install size** | ~3 MB | ~2 GB | ~50 MB | ~300 MB |
| **Data stack** | Arrow / DuckDB / Polars / Pandas / Spark | Pandas | SciPy CSR | Spark Cluster |
| **ONNX export** | ✅ Pure-Rust zero-dep encoder | ❌ | ❌ | ❌ |
| **Standalone Rust crate** | ✅ `crates.io/crates/rusket` | ❌ | ❌ | ❌ |

---

## ✨ What's New in v0.7.0 & Feature Highlights

### LLM + RecSys Primitives (v0.7.0)
- **`EmbeddingAligner` / `align_embeddings` / `blend_embeddings`** — closed-form weighted ridge projection in Rust (`faer`, RLMRec / KAR style) mapping LLM or content embeddings into collaborative factor space in milliseconds for day-0 cold-start SKUs with empirical-Bayes shrinkage blending.
- **`SparsePrior`** — Amazon COSMO-style sparse typed item-item prior graph `(src, dst, weight, relation)` blended via `apply_prior()` into sparse recommenders (`ItemKNN`, `RP3Beta`, `SANSA`, `CoVisitation`, etc.) at large catalog scale.
- **Exact Score Attribution (`.explain()`)** — Amazon Explainable Complements–style deterministic attribution returning `ScoreExplanation` / `FactorExplanation` (`.to_dict()`) over contributing history items and prior relations.
- **Stable `SemanticIDTokenizer` / `RQKMeans`** — residual and projected k-means quantization (PRQ-KMeans) with persistent zero-collision suffix deduplication across catalog updates.

### Production Serving & Hybrid Search (v0.7.0)
- **Unified online serving contract** — `recommend_for_basket`, `recommend_for_user`, `active_mask`, `score_candidates`, `rrf_fuse`, and multi-stage `Pipeline`.
- **Non-destructive Meilisearch hybrid export & retrieval** — `export_meilisearch`, `export_meilisearch_multi`, `export_meilisearch_dual_cf`, and `MeilisearchRetriever`, plus `mips_to_cosine_items` / `mips_to_cosine_queries`.

### SOTA Recommenders
- **`CoVisitation`** — multi-event, time-decayed, popularity-debiased co-visitation (Kaggle OTTO style).
- **`LightFM`** — hybrid collaborative + side-feature factorization with **WARP**, **BPR**, and **Logistic** losses and cold-start user/item recommendation.
- **`FEASE` & `RDLAE`** — feature-regularized EASE (`content_prior` + `delta`) and relaxed-diagonal EASE (`diag_max`).
- **`EASE`** — CSR→CSC construction with `faer` `llt::inverse` and Woodbury identity acceleration.
- **Linear & Graph CF** — **`ELSA`**, **`SANSA`**, **`RP3Beta`**, **`GFCF`**, **`LightGCN`**, and **`ItemKNN`** / **`UserKNN`** (BM25 / TF-IDF / Cosine / Count).
- **Matrix Factorization & CTR** — **`ALS`** (SIMD `f32` CG, Cholesky, eALS, Anderson acceleration), **`BPR`**, **`SVD` / `SVD++`**, **`NMF`**, and **`FM`** (Factorization Machines).

### Sequential & Next-Item Prediction (v0.6+)
- **`GRU4Rec`** — weight-tied GRU next-item predictor with `BOS`/`UNK` cold start, typed multi-event sequences, learned EOS stop head, multi-context embeddings, warm start, real Rust BPTT, and **INT8 quantized pure-Rust ONNX export**.
- **`NextItemTransition`** — distance-decayed multi-order Markov model with cold-start backoff and end probability.
- **Transformer & Markov** — **`SASRec`** (gSASRec), **`BERT4Rec`**, and **`FPMC`**.
- **Leakage-free evaluation** — `group_temporal_split` and `evaluate_next_item`.

### Zero-Dependency ONNX Export & Serving
- Pure-Rust opset-17 protobuf encoder (`export_onnx()` / `model.export_onnx(path)`) requiring zero external dependencies (`onnx`, `torch`, or `onnxruntime` not needed to export).
- Covers **MF** (`ALS`, `BPR`, `SVD`, `NMF`), **linear/graph** (`EASE`, `ELSA`, `SANSA`, `RP3Beta`, `GFCF`, `LightGCN`, `ItemKNN`), **`FM`**, **`FPMC`**, **`PCA` / `IncrementalPCA`**, **`GRU4Rec`** (incl. INT8), **`SASRec`**, and **`BERT4Rec`**.
- Lazy **`OnnxSession`** wrapper for inference via `pip install "rusket[onnx]"`.

### Market Basket & Pattern Mining
- **`FPGrowth`**, **`ECLAT`**, **`LCM`**, **`NegFIN`**, **`HUPM` / `EFIM`** (high-utility profit mining), **`PrefixSpan`** (sequential patterns), and **`association_rules`**.
- Streaming out-of-core **`FPMiner`** built on **`AHashMap<i64, Vec<u32>>`** for fast chunked ingestion via NumPy arrays or Arrow streams (`add_chunk`, `add_arrow_stream`).

### Zero-Copy Data Stack, Persistence & Safety
- **DuckDB** (`mine_duckdb`, `recommend_table()`), **Polars**, **Pandas (Arrow)**, **PySpark**, and **Databricks** via `__arrow_c_stream__`.
- Expanded portable **`.rusket` safetensors** persistence (including `CoVisitationModel`, `SparsePrior`, and `Gru4RecModel` alongside MF, linear, graph, and sequential models).
- Native **HNSW ANN** retrieval (`HybridEmbeddingIndex`) and vector DB export (LanceDB, Qdrant, FAISS, ChromaDB, pgvector, Meilisearch).
- Full **Python 3.10–3.15** support (`PyO3 0.30`), strict kwargs validation across constructors and `.mine()`, canonical non-mutating CSR handling, and `ty` type-checking.

---

## 📦 Installation

```bash
pip install rusket
# or with uv:
uv add rusket
```

**Optional extras:**

```bash
pip install "rusket[duckdb]"   # DuckDB zero-copy Arrow PyCapsule interop
pip install "rusket[polars]"   # Polars support
pip install "rusket[pandas]"   # Pandas / NumPy support
pip install "rusket[onnx]"     # OnnxSession runtime serving (export itself needs zero deps)
pip install "rusket[tuning]"   # Optuna hyperparameter optimization
pip install "rusket[mlflow]"   # MLflow logging & pyfunc serving wrapper
```

**Standalone Rust crate:**

```toml
[dependencies]
rusket = "0.7"
```

See the [Rust guide](docs/rust.md) for pure-Rust usage without Python or PyO3.

---

## 🧭 Which Algorithm Should I Choose?

| Use Case | Recommended Model | Why |
|---|---|---|
| Fast, accurate baseline (sparse implicit) | **`EASE`** / **`RP3Beta`** / **`ItemKNN`** | Closed-form or graph walk; tiny fit time, strong NDCG |
| Large sparse catalog (linear autoencoder) | **`ELSA`** / **`SANSA`** | Memory-efficient low-rank / sparse Cholesky alternatives to `EASE` |
| Content-regularized or relaxed-diagonal EASE | **`FEASE`** / **`RDLAE`** | Incorporates content priors or softens the zero-diagonal constraint |
| Cold-start users/items with metadata | **`LightFM`** | WARP/BPR/Logistic loss over user & item side features |
| Multi-event session co-occurrence (clicks/cart/buy) | **`CoVisitation`** | Time-decayed, popularity-debiased, zero-training-loop heuristic |
| Classic latent-factor CF at scale | **`ALS`** (CG / Cholesky / eALS) | SIMD `f32` CG with Anderson acceleration; supports `from_factors` |
| Direct top-N ranking optimization | **`BPR`** / **`LightGCN`** | Pairwise ranking loss or graph convolutional CF with InfoNCE SSL |
| Explicit ratings or non-negative factors | **`SVD` / `SVD++`** / **`NMF`** | Biased SGD with implicit history (`SVD++`) or interpretable parts (`NMF`) |
| Context-aware / tabular CTR prediction | **`FM`** | Second-order feature interactions over arbitrary sparse features |
| Short/noisy sessions & instant next-item prediction | **`NextItemTransition`** | Distance-decayed multi-order Markov with cold-start backoff & end probability |
| Rich sequential history / cold-start sessions | **`GRU4Rec`** | Weight-tied GRU with `BOS`/`UNK` cold start, user+context embeddings, warm start |
| Long-range attention over sequences | **`SASRec`** / **`BERT4Rec`** / **`FPMC`** | Causal/bidirectional Transformer or personalized Markov chains |
| Generative RecSys / discrete item tokens | **`SemanticIDTokenizer`** (`RQKMeans`) | Stable zero-collision deduplicated Semantic IDs across catalog updates |
| Day-0 cold-start SKUs from LLM embeddings | **`EmbeddingAligner`** (`align_embeddings` / `blend_embeddings`) | Closed-form Rust weighted ridge projection + empirical-Bayes shrinkage into CF space |
| Typed LLM/domain priors & explainable recs | **`SparsePrior`** + **`.explain()`** | Sparse COSMO-style edges blended into CSR graphs with exact relation-attributed `.to_dict()` explanations |
| Hybrid keyword + CF vector search | **`export_meilisearch*`** / **`MeilisearchRetriever`** / **`rrf_fuse`** | Non-destructive Meilisearch vector updates, MIPS-to-cosine conversion, and rank fusion |
| Frequent baskets & cross-sell rules | **`FPGrowth`** / **`ECLAT`** / **`FPMiner`** | Parallel Rust mining; `FPMiner` streams chunks via `AHashMap<i64, Vec<u32>>` |
| Closed / compact itemsets | **`LCM`** / **`NegFIN`** | Eliminates redundant frequent itemsets |
| Profit / margin-weighted bundles | **`HUPM`** (`EFIM`) | Maximizes total utility instead of raw frequency |
| Ordered event sequences | **`PrefixSpan`** | Discovers frequent temporal paths across users/sessions |

---

## 🚀 Quick Start

### Market Basket & Association Rules

```python
import pandas as pd
from rusket import FPGrowth

orders = pd.DataFrame({
    "order_id": [1001, 1001, 1001, 1002, 1002, 1003, 1003],
    "sku": ["HDPHONES", "USB_DAC", "AUX_CABLE", "HDPHONES", "CARRY_CASE", "USB_DAC", "AUX_CABLE"],
})

model = FPGrowth.from_transactions(orders, transaction_col="order_id", item_col="sku", min_support=0.3)
freq = model.mine(use_colnames=True)
rules = model.association_rules(metric="confidence", min_threshold=0.6)
suggestions = model.recommend_for_cart(["HDPHONES"], n=3)
```

### Collaborative Filtering (ALS / EASE / LightFM)

```python
import numpy as np
import pandas as pd
from scipy import sparse as sp
from rusket import ALS, EASE, LightFM

plays = pd.DataFrame({
    "user_id": [101, 101, 102, 102, 103, 103],
    "track_id": ["t1", "t2", "t2", "t3", "t1", "t3"],
    "plays": [5.0, 2.0, 4.0, 1.0, 3.0, 6.0],
})
als = ALS.from_transactions(
    plays, user_col="user_id", item_col="track_id", rating_col="plays",
    factors=16, iterations=15, alpha=40.0, seed=42,
).fit()
tracks, scores = als.recommend_items(user_id=0, n=2, exclude_seen=True)

user_item_csr = sp.csr_matrix(
    np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=np.float32)
)
user_feats = sp.eye(3, format="csr", dtype=np.float32)
item_feats = sp.eye(4, format="csr", dtype=np.float32)

# EASE with relaxed diagonal (RDLAE) or content prior (FEASE)
ease = EASE(regularization=500.0).fit(user_item_csr)

# Hybrid side-feature LightFM with WARP loss (supports unseen users)
lfm = LightFM(factors=16, loss="warp", epochs=20, seed=42).fit(
    user_item_csr, user_features=user_feats, item_features=item_feats
)
```

### LLM + RecSys: Cold-Start Alignment, Typed Priors & Explanations

```python
import numpy as np
from scipy import sparse as sp
from rusket import EmbeddingAligner, ItemKNN, SparsePrior

# 1. Closed-form ridge alignment of LLM embeddings into CF factor space (RLMRec / KAR)
rng = np.random.default_rng(42)
llm_embs = rng.normal(size=(4, 8)).astype(np.float32)
cf_factors = rng.normal(size=(4, 3)).astype(np.float32)
aligner = EmbeddingAligner(regularization=1.0).fit(llm_embs[:3], cf_factors[:3])
counts = np.array([25.0, 12.0, 8.0, 0.0], dtype=np.float32)  # item 3 is day-0 cold start
blended = aligner.blend(cf_factors, llm_embs, counts, prior_strength=10.0)

# 2. Sparse typed item-item prior (COSMO style) blended into ItemKNN + exact explain()
ui = sp.csr_matrix(
    np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=np.float32)
)
prior = SparsePrior.from_edges(
    src=[0, 1],
    dst=[3, 3],
    weights=[0.9, 0.6],
    n_items=4,
    relations=["compatible_with", "accessory_for"],
)
knn = ItemKNN(k=4, method="cosine").fit(ui).apply_prior(prior, weight=0.3)
evidence = knn.explain([0, 1], item_id=3, top_k=3).to_dict()
```

### DuckDB Zero-Copy SQL ↔ Rust

```python
import duckdb
import rusket

con = duckdb.connect()
con.execute("""
    CREATE TABLE orders (user_id VARCHAR, item_id VARCHAR, weight DOUBLE);
    INSERT INTO orders VALUES
        ('u1', 'milk', 1.0), ('u1', 'bread', 1.0),
        ('u2', 'bread', 1.0), ('u2', 'butter', 1.0),
        ('u3', 'milk', 1.0), ('u3', 'eggs', 1.0);
    CREATE TABLE products (item_id VARCHAR, category VARCHAR);
    INSERT INTO products VALUES
        ('milk', 'dairy'), ('bread', 'bakery'),
        ('butter', 'dairy'), ('eggs', 'dairy');
""")

# 1. Stream SQL results straight into Rust (zero-copy Arrow PyCapsule)
model = rusket.RP3Beta.from_transactions(
    con.sql("SELECT user_id, item_id, weight FROM orders"),
    user_col="user_id",
    item_col="item_id",
    rating_col="weight",
).fit()

# 2. Expose recommendations back as a zero-copy Arrow-compatible rusket.Table
recs = model.recommend_table(n=2, exclude_seen=True)

# 3. Query & JOIN directly in DuckDB SQL
con.sql("""
    SELECT r.user_id, r.item_id, p.category, ROUND(r.score, 4) AS score
    FROM recs r JOIN products p USING (item_id)
    ORDER BY r.user_id, r.score DESC
""").show()
```

### Streaming Out-of-Core Mining (`FPMiner`)

`FPMiner` accumulates chunks of `(txn_id, item_id)` into an `AHashMap<i64, Vec<u32>>` (or streams directly from DuckDB via `add_arrow_stream` / `mine_duckdb`):

```python
import numpy as np
import pandas as pd
from rusket import FPMiner

dataset = [
    pd.DataFrame({"txn_id": [0, 0, 1, 1], "item_id": [0, 1, 0, 2]}),
    pd.DataFrame({"txn_id": [2, 2, 3, 3], "item_id": [0, 1, 1, 2]}),
]

miner = FPMiner(n_items=5_000)
for chunk in dataset:
    miner.add_chunk(chunk["txn_id"].to_numpy(np.int64), chunk["item_id"].to_numpy(np.int32))
freq = miner.mine(min_support=0.5, max_len=3)
```

### Zero-Dependency ONNX Export & Serving

```python
import numpy as np
from scipy import sparse as sp
import rusket

csr = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=np.float32))
als = rusket.ALS(factors=8, iterations=15, use_biases=True, seed=42).fit(csr)
als.export_onnx("als.onnx")  # Pure-Rust opset-17 protobuf encoder; zero external deps

# Optional lazy runtime serving (`pip install "rusket[onnx]"`)
# sess = rusket.OnnxSession("als.onnx")
```

### Distributed Spark / Databricks

`rusket.spark` runs mining and batch recommendation as Native Arrow UDFs via `applyInArrow`:

```python
from rusket.spark import mine_grouped, rules_grouped, prefixspan_grouped, hupm_grouped, recommend_batches

freq_df = mine_grouped(spark_df, group_col="store_id", min_support=0.05)
recs_df = recommend_batches(user_df, model=als, user_col="user_id", k=10)
```

---

## ⚡ Benchmarks

### v0.3.2 Ecosystem Benchmarks

> Measured on **macOS-27.2 arm64**, **Python 3.13.18** (100% pure safe Rust, zero platform BLAS).

| Benchmark | Opponent | `rusket` | Opponent | Speedup |
|---|---|---|---|---|
| ALS fit (4k×2k, 64f, 15it, cg=5) | `implicit` | **61.8 ms** | 428.3 ms | **6.9×** |
| ALS fit (4k×2k, 64f, 15it, cg=3) | `implicit` | **42.2 ms** | 428.3 ms | **10.1×** |
| BPR fit (4k×2k, 64f, 20it) | `implicit` | **59.8 ms** | 115.7 ms | **1.9×** |
| ItemKNN (4k×2k, k=50, cosine) | `implicit` | **2.9 ms** | 27.8 ms | **9.5×** |
| EASE fit (1.5k×1k) | `numpy/LAPACK` | **4.3 ms** | 12.6 ms | **3.0×** |
| FP-Growth (20k×100) | `mlxtend` | **5.6 ms** | 70.9 ms | **12.6×** |
| PCA (10k×64→16) | `scikit-learn` | **0.27 ms** | 0.45 ms | **1.6×** |
| PCA (10k×128→16) | `scikit-learn` | **1.05 ms** | 1.07 ms | **1.02×** |
| PCA (50k×128→16) | `scikit-learn` | **2.35 ms** | 2.77 ms | **1.18×** |
| PCA (10k×512→16) | `scikit-learn` | **14.53 ms** | 15.85 ms | **1.09×** |
| ELSA fit (4k×2k, 64f, 5it) | prior `v0.3.1` | **14.2 ms** | 149.1 ms | **10.5×** |
| Batch inference (64 users, ALS) | native Rust / ONNX Runtime | 1.64 ms / 0.03 ms | — | — |

Reproduce locally:

```bash
uv run --with implicit python benchmarks/bench_vs_ecosystem.py
```

### Scale & Production Highlights

- **1M → 200M rows (FP-Growth):** Mining scales from **0.1s** (1M rows) to **10.1s** (100M rows) and **17.6s** (200M rows) when given CSR input directly.
- **Production ALS vs `implicit`** (38,467 × 46,560, 3.83M interactions, 36-core AMD EPYC 74F3): `rusket` ALS (256f, 15it) finished in **5.4 s** vs `implicit`'s **556.3 s** (**~105×**) at equal/higher NDCG@10 (**0.0721** vs 0.0720).
- **Fast startup:** `import rusket` takes **~0.06 s** with lazy optional imports.

---

## 📚 Examples

Run any example from the repository root with `uv run python examples/<script>.py`. See [`examples/README.md`](examples/README.md) for details.

| # | Script | Topic |
|---|---|---|
| 01 | [`01_getting_started.py`](examples/01_getting_started.py) | Minimal FP-Growth & association rules on a pandas DataFrame |
| 02 | [`02_market_basket_faker.py`](examples/02_market_basket_faker.py) | Synthetic retail market-basket analysis with Faker |
| 03 | [`03_polars_input.py`](examples/03_polars_input.py) | Zero-copy Polars DataFrame input |
| 04 | [`04_sparse_input.py`](examples/04_sparse_input.py) | Memory-efficient sparse pandas input |
| 05 | [`05_large_scale.py`](examples/05_large_scale.py) | 100k-row × 1,000-item mining benchmark with timing & memory |
| 06 | [`06_recommender_hybrid.py`](examples/06_recommender_hybrid.py) | Hybrid ALS + association rules + batch scoring + save/load |
| 07 | [`07_als_pca_visualization.py`](examples/07_als_pca_visualization.py) | ALS embeddings projected with PCA |
| 08 | [`08_spark_guide_translation.py`](examples/08_spark_guide_translation.py) | Translating PySpark ML ALS workflows to `rusket` |
| 09 | [`09_online_retail_basket_analysis.py`](examples/09_online_retail_basket_analysis.py) | UCI Online Retail basket analysis |
| 10 | [`10_online_retail_hupm_profit.py`](examples/10_online_retail_hupm_profit.py) | High-Utility Pattern Mining (EFIM) for profit-weighted bundles |
| 11 | [`11_instacart_recommender.py`](examples/11_instacart_recommender.py) | Instacart (or `--synthetic`) ALS, BPR & PrefixSpan |
| 12 | [`12_faker_recommender.py`](examples/12_faker_recommender.py) | End-to-end Faker collaborative filtering & evaluation |
| 13 | [`13_als_performance_eals.py`](examples/13_als_performance_eals.py) | Exact Cholesky vs element-wise ALS (eALS) speedup comparison |
| 14 | [`14_lancedb_serving.py`](examples/14_lancedb_serving.py) | Exporting ALS item factors and serving via LanceDB |
| 15 | [`15_time_aware_sequences.py`](examples/15_time_aware_sequences.py) | Time-aware sequential recommendations with `SASRec` & `FPMC` |
| 16 | [`16_duckdb_integration.py`](examples/16_duckdb_integration.py) | Zero-copy DuckDB ↔ `rusket` Arrow PyCapsule workflows (`mine_duckdb`, `FPMiner`, `recommend_table()`) |
| 17 | [`17_next_item_prediction.py`](examples/17_next_item_prediction.py) | `GRU4Rec` (BOS cold start), `NextItemTransition` (distance decay + backoff + end prob), `group_temporal_split`, `evaluate_next_item` |
| 18 | [`18_sota_covisit_lightfm_sid.py`](examples/18_sota_covisit_lightfm_sid.py) | `CoVisitation`, `LightFM` (WARP + cold start), `SemanticIDTokenizer` (PRQ-KMeans), `FEASE` & `RDLAE` |
| 19 | [`19_onnx_export_and_serving.py`](examples/19_onnx_export_and_serving.py) | Zero-dependency pure-Rust ONNX export and `OnnxSession` serving |

---

## 🧑‍💻 Development

```bash
git clone https://github.com/bmsuisse/rusket.git
cd rusket

# Build Rust extension in dev mode
uv run maturin develop --release

# Test, type-check & lint Python layer
uv run pytest tests/ -x -q
uv run ty check
uv run ruff check rusket/ tests/ examples/

# Pure-Rust core check & tests
cargo check
cargo test
```

---

## 🤖 AI Disclosure

A large part of this library — including the Rust core algorithms, the Python wrappers, the OOP class hierarchy, and the Spark integration layer — was written with substantial assistance from **AI pair-programming tools**. Human review, benchmarking, and architectural decisions were applied throughout.

We believe in transparency about AI-assisted development. The algorithms are correct, the tests pass, and the performance numbers are real — but if you find a bug, please open an issue!

---

## 📜 License

[MIT License](LICENSE)
