# Architecture

`rusket` is built as a **2-crate Cargo workspace** separating the pure-Rust algorithmic core from the thin Python/PyO3 bindings:

- **`crates/rusket`** — pure-Rust library (`no` Python, `no` PyO3, `no` global allocator). Published independently to [crates.io](https://crates.io/crates/rusket). Feature flags let downstream Rust consumers compile only the algorithm families they need.
- **`crates/rusket-py`** — thin PyO3 + maturin extension module (`rusket._rusket`). Handles Python GIL release, Arrow PyCapsule zero-copy ingestion, `mimalloc` allocator setup (`fast-allocator` feature), and Python exception mapping.
- **`rusket/`** — lightweight Python package with PEP 562 lazy imports (`import rusket` stays fast and has zero required runtime dependencies).

---

## Workspace layout

```text
rusket/
├── Cargo.toml                  # 2-crate Cargo workspace (edition 2024, MSRV 1.88)
├── pyproject.toml              # maturin build config pointing at crates/rusket-py
├── crates/
│   ├── rusket/                 # Pure-Rust core crate (published to crates.io)
│   │   ├── Cargo.toml          # Feature flags: mining, recommend, sequential, evaluation, embed, onnx, parallel, serde, safetensors, arrow, full
│   │   ├── README.md           # crates.io README
│   │   └── src/
│   │       ├── lib.rs          # Crate root (#![warn(missing_docs)], #![deny(rustdoc::broken_intra_doc_links)])
│   │       ├── data/           # CsrMatrix, CsrView, DenseView, Transactions, Sequences
│   │       ├── math/           # SIMD dot/norm/dist, RNG, activations, scoring helpers
│   │       ├── mining/         # FP-Growth, Eclat, FIN, NegFIN, LCM, HUPM/EFIM, PrefixSpan, Rules, StreamingMiner
│   │       ├── recommend/      # ALS (CG/Cholesky/eALS/Anderson), BPR, FunkSVD, SVD++, EASE, RP3Beta, ELSA, SANSA, GFCF, ItemKNN, UserKNN, CoVisitation (covisit.rs), LightFM (lightfm.rs), LightGCN, FM, NMF, ContentBased
│   │       ├── sequential/     # FPMC, SASRec/gSASRec, BERT4Rec (full Rust backprop transformer), GRU4Rec (gru4rec.rs), NextItemTransition (transition.rs)
│   │       ├── evaluation/     # Ranking metrics, splits, cross-validation, multi-stage Pipeline
│   │       ├── embed/          # PCA, IncrementalPCA, PaCMAP, NN-Descent, RQ-KMeans (rq_kmeans.rs), ANN index (HNSW)
│   │       ├── onnx/           # Zero-dependency pure-Rust ONNX protobuf writer & runtime (feature = "onnx")
│   │       ├── io/             # Portable .rusket safetensors + manifest.json serialization
│   │       └── arrow/          # Zero-copy Arrow array ingestion (feature = "arrow")
│   └── rusket-py/              # PyO3 cdylib extension module (rusket._rusket)
│       ├── Cargo.toml
│       └── src/                # Thin Python bindings & PyCapsule bridge
├── rusket/                     # Python public API (PEP 562 lazy imports)
│   ├── __init__.py             # Public exports & lazy loader
│   ├── _rusket.pyi             # Type stubs for the Rust extension
│   ├── _internal/              # Validation, config, similarity, analytics helpers
│   ├── miners/                 # FPGrowth, Eclat, FIN, NegFIN, LCM, HUPM, PrefixSpan, FPMiner
│   ├── recommenders/           # ALS, eALS, BPR, EASE, RP3Beta, ELSA, SANSA, GFCF, ItemKNN, UserKNN, SVD, LightGCN, FM, NMF, ContentBased, Hybrid, Rules
│   ├── sequential/             # FPMC, SASRec, BERT4Rec
│   ├── evaluation/             # evaluate, splits, cross_validate, optuna_optimize, Pipeline
│   ├── export/                 # .rusket/pickle export, ANN/FAISS, hybrid embeddings, vector DBs, MLflow
│   ├── integrations/           # PySpark (applyInArrow), CUDA/GPU scoring backends
│   ├── model/                  # BaseModel, Miner, ImplicitRecommender, SequentialRecommender, persistence
│   └── viz/                    # PCA, IncrementalPCA, PaCMAP, NetworkX graph export
├── docs/                       # Zensical Markdown documentation
├── examples/                   # Numbered runnable Python examples (01–19)
├── benchmarks/                 # Benchmark suite (vs mlxtend, implicit, LibRecommender, PySpark)
└── tests/                      # pytest + hypothesis suite
```

---

## Data Flow & Arrow PyCapsule Zero-Copy Bridge

```mermaid
flowchart TD
    A["Python Caller<br/>(Pandas 3.0+, Polars, PyArrow, DuckDB, PySpark, NumPy, SciPy CSR)"] --> B{"Input Bridge"}
    B -->|Arrow PyCapsule| C["rusket._rusket Table<br/>(Zero-copy arrow-rs views)"]
    B -->|Dense NumPy / Polars| D["DenseView&lt;u8&gt;<br/>(C-contiguous buffer)"]
    B -->|Sparse SciPy / Pandas| E["CsrView&lt;i32/f32&gt;<br/>(indptr, indices, data)"]
    C --> F["crates/rusket<br/>(Pure-Rust engine, GIL released)"]
    D --> F
    E --> F
    F --> G["Rayon parallel kernels + SIMD"]
    G --> H["Results / Embeddings / Top-K<br/>(Arrow / NumPy / Pandas / Polars)"]
```

- **Arrow PyCapsule interop:** Any dataframe or record batch implementing `__arrow_c_stream__` or `__arrow_c_array__` (Pandas 3.0+, Polars, PyArrow, DuckDB, PySpark Arrow batches) can cross the Python–Rust boundary with zero copying via `rusket.Table` / `arrow-rs`.
- **Direct CSR fast path:** Passing a `scipy.sparse.csr_matrix` (or building `CsrMatrix` directly in Rust) skips dense allocation and DataFrame conversion entirely.
- **GIL release:** All compute-intensive mining, training, and batch scoring loops execute in Rust with the Python GIL released, scaling across CPU cores with Rayon.

---

## Portable `.rusket` Model Format (Safetensors)

Models saved via the portable `.rusket` directory format (`feature = "safetensors"` in Rust) store:

- `manifest.json` — format version, producer version, canonical model type, dimensions, bias flags, and metadata.
- `tensors.safetensors` — raw little-endian `f32` factor and bias tensors (zero-copy `bytemuck` casting).

This format is **byte-identical between Rust and Python**, enabling:
- **Zero-pickle security** for production deployments.
- **Cross-language interchange** (train in Python, serve in pure Rust, or vice versa).
- **Memory-mapped serving** directly from `safetensors`.

---

## Algorithm Suite

### Pattern Mining (`mining`)
| Algorithm | Description |
|---|---|
| **FP-Growth** | Arena-allocated FP-Tree with Rayon parallel conditional mining |
| **Eclat** | Vertical `Vec<u64>` bitsets with hardware `popcnt` & early-exit scratch buffers |
| **FIN / NegFIN** | Node-list / N-list intersection mining for dense transaction datasets |
| **LCM** | Linear-time Closed itemset Mining |
| **HUPM (EFIM)** | High-Utility Pattern Mining for profit-weighted baskets |
| **PrefixSpan** | Sequential pattern mining over ordered event logs |
| **StreamingMiner / FPMiner** | Out-of-core chunked accumulator (`AHashMap<i64, Vec<u32>>`) for billion-row event logs |
| **Association Rules** | 12 metrics (support, confidence, lift, conviction, Zhang's, Jaccard, Kulczynski, etc.) |

### Recommenders (`recommend` & `sequential`)
| Category | Algorithms |
|---|---|
| **Matrix Factorization** | **ALS** (CG, Cholesky, eALS, Anderson acceleration), **BPR**, **FunkSVD**, **SVD++**, **NMF** |
| **SOTA Linear / Graph** | **EASE**, **RP3Beta** (3-step bipartite random walk), **ELSA** (scalable linear autoencoder), **SANSA** (sparse incomplete Cholesky autoencoder), **GFCF** (graph filter collaborative filtering) |
| **Neighborhood & Graph** | **ItemKNN**, **UserKNN** (BM25, TF-IDF, Cosine, Count), **LightGCN** (with InfoNCE SSL) |
| **Context & Hybrid** | **FM** (Factorization Machines), **ContentBased** (TF-IDF cosine), **HybridRecommender**, **RuleBasedRecommender**, **PopularityRecommender** |
| **Sequential (real Rust backprop)** | **FPMC**, **SASRec / gSASRec**, **BERT4Rec** (causal/bidirectional self-attention transformer with full backprop in Rust) |

### Embeddings & Retrieval (`embed`)
- **PCA** (exact, covariance, randomized) and **IncrementalPCA**
- **PaCMAP** (Pairwise Controlled Manifold Approximation and Projection)
- **NN-Descent** approximate k-NN graph construction
- **ANN Index** (native Rust HNSW / random-projection forest, zero dependencies) plus optional **FAISS** wrapper

---

## Class Hierarchy & API Conventions (Python)

```text
BaseModel (ABC)
├── Miner ─── FPGrowth, Eclat, FIN, NegFIN, LCM (+ RuleMinerMixin)
│             PrefixSpan, HUPM (specialized miners)
├── ImplicitRecommender ─── ALS, eALS, BPR, EASE, RP3Beta, ELSA, SANSA, GFCF,
│                           ItemKNN, UserKNN, SVD, LightGCN, NMF
├── SequentialRecommender ─── FPMC, SASRec, BERT4Rec
└── FM (standalone, uses explicit feature matrices)
```

| Convention | Rule |
|---|---|
| `from_transactions(data, ...)` | Class method on miners and recommenders. **Does NOT auto-fit recommenders** — always chain `.fit()`. |
| `from_pandas()` / `from_polars()` / `from_spark()` / `from_arrow()` | Typed convenience wrappers delegating to `from_transactions()` |
| `verbose: int` | `0` = silent, `1+` = progress logs |
| `seed: int` | Deterministic RNG seed (never `random_state`) |
| `fitted: bool` | Set to `True` after `.fit()` or `.mine()` |
| `export_item_factors()` / `export_user_factors()` | Standardized factor export (Pandas, Polars, Spark) |
| `timestamp_col` | Ordered timestamp column for `SequentialRecommender` (`FPMC`, `SASRec`, `BERT4Rec`) |

---

## Building from Source

```bash
# Prerequisites: Rust 1.88+, Python 3.10+, uv
rustup update
uv sync

# Fast pure-Rust check (default crate in workspace)
cargo check
cargo test

# Build PyO3 extension into .venv (release mode)
uv run maturin develop --release

# Python tests, lint, and type checking
uv run pytest tests/ -x -q
uv run ruff check rusket/ tests/ examples/
uv run basedpyright
```
