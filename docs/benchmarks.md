# Benchmarks

All numbers below were measured directly on this repository (`rusket 0.2.0`).

## Environment

| Property | Value |
| --- | --- |
| Hardware | Apple M6 (`arm64`, 12 logical CPUs) |
| OS | macOS 27.2 (Build `26B123`) |
| Rust | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| Python | `3.13.18` (`.venv`, NumPy `2.4.2`) |
| Commands | `cargo bench -p rusket --all-features --bench {mining,recommenders,embed_and_eval} -- --quick`<br>`uv run python benchmarks/bench_suite.py` |

See [`benchmarks/README.md`](https://github.com/bmsuisse/rusket/tree/main/benchmarks) for reproduction instructions.

---

## Ecosystem Benchmarks (`v0.3.2`, macOS-27.2 `arm64`, Python `3.13.18`)

| Benchmark | `rusket` | Baseline | Speedup |
| --- | ---: | ---: | ---: |
| ALS fit (`4k × 2k`, `64f`, `15it`, `cg=5`) | **61.8 ms** | `implicit` 428.3 ms | **6.9×** |
| ALS fit (`4k × 2k`, `64f`, `15it`, `cg=3`) | **42.2 ms** | `implicit` 428.3 ms | **10.1×** |
| BPR fit (`4k × 2k`, `64f`, `20it`) | **59.8 ms** | `implicit` 115.7 ms | **1.9×** |
| ItemKNN (`4k × 2k`, `k=50`, `cosine`) | **2.9 ms** | `implicit` 27.8 ms | **9.5×** |
| EASE fit (`1.5k × 1k`) | **4.3 ms** | NumPy/LAPACK 12.6 ms | **3.0×** |
| FP-Growth (`20k × 100`) | **5.6 ms** | `mlxtend` 70.9 ms | **12.6×** |
| PCA (`10k × 64 → 16`) | **0.27 ms** | `scikit-learn` 0.45 ms | **1.6×** |
| PCA (`10k × 128 → 16`) | **1.05 ms** | `scikit-learn` 1.07 ms | **1.02×** |
| PCA (`50k × 128 → 16`) | **2.35 ms** | `scikit-learn` 2.77 ms | **1.18×** |
| PCA (`10k × 512 → 16`) | **14.53 ms** | `scikit-learn` 15.85 ms | **1.09×** |
| ELSA fit (`4k × 2k`, `64f`, `5it`) | **14.2 ms** | prior `v0.3.1` 149.1 ms | **10.5×** |
| Inference (64 users batch) | Native Rust 1.64 ms | ONNX Runtime **0.03 ms** | — |

---

## Python Cold Import Latency

| Metric | Value |
| --- | --- |
| Median cold `import rusket` (5 subprocesses) | **5.49 ms** (runs: `5.32, 5.49, 4.13, 5.79, 5.60 ms`) |
| Heavy eager imports (`numpy`, `pandas`, `polars`, `scipy`, `pyarrow`, `mlflow`) | **none** (PEP 562 lazy `__getattr__`) |

---

## Arrow PyCapsule CSR Ingest (`from_transactions_csr`, 100,000 rows → `10,000 × 500`)

| Input Library | Time |
| --- | --- |
| Polars | **5.86 ms** |
| Pandas | **5.95 ms** |
| PyArrow | **44.05 ms** |

---

## PCA: `rusket` vs `scikit-learn` (`n_components=16`)

Optimized in Phase 5 using zero-copy `f32` lower-triangular `faer` `tri_matmul` (`X^T X`) with `f64` centering shift, conditioning guard fallback to parallel blocked `f64` Gramian, and `trace(gram)`-derived total variance (eliminating the second memory pass).

| Shape | Before Optimization | After Optimization (`rusket`) | `scikit-learn` | Speedup vs `sklearn` |
| --- | ---: | ---: | ---: | ---: |
| `10,000 × 50` | 3.23 ms | **1.04 ms** | 4.23 ms | **4.07× faster** |
| `100,000 × 100` | 44.41 ms | **13.24 ms** | 49.03 ms | **3.70× faster** |
| `500,000 × 200` | 544 ms | **131.20 ms** | 530.99 ms | **4.05× faster** |

---

## HNSW Graph ANN (`2,000 × 64` Gaussian vectors)

| Metric | Build Time | Query QPS | Recall@10 |
| --- | ---: | ---: | ---: |
| `euclidean` (L2) | 210.53 ms | **167,903** | **1.0000** |
| `cosine` | 199.15 ms | **182,864** | **1.0000** |
| `inner_product` (MIPS) | 89.43 ms | **230,326** | **1.0000** |

---

## Python Recommenders (`800 users × 500 items`)

| Model | Fit Time | Batch Recommend (200 users) |
| --- | ---: | ---: |
| `RP3Beta` | **0.62 ms** | 7.74 ms |
| `ItemKNN` | **1.07 ms** | 5.66 ms |
| `SVD` | **3.08 ms** | 1.47 ms |
| `EASE` | **3.56 ms** | 4.28 ms |
| `eALS` | **4.46 ms** | 1.22 ms |
| `ELSA` | **8.44 ms** | 2.37 ms |
| `GFCF` | **8.82 ms** | 8.65 ms |
| `SANSA` | **9.35 ms** | 10.77 ms |
| `BPR` | **11.80 ms** | 1.34 ms |
| `ALS` | **14.94 ms** | 1.52 ms |
| `NMF` | **16.39 ms** | 3.42 ms |

---

## Python Mining (`10,000 txns × 150 items`, `min_support=0.05`, `max_len=4`)

| Algorithm | Time |
| --- | ---: |
| `association_rules` | **0.57 ms** |
| `lcm` | **0.86 ms** |
| `eclat` | **0.91 ms** |
| `negfin` | **1.01 ms** |
| `fin` | **3.02 ms** |
| `fpgrowth` | **4.16 ms** |

---

## Pure-Rust Criterion Benchmarks (`crates/rusket/benches/`)

### Mining (`mining.rs`, 5,000 transactions)

| Benchmark | Time (low / median / high) |
| --- | --- |
| `mining/association_rules` | `58.53 µs / 58.88 µs / 60.27 µs` |
| `mining/itemsets_5k/lcm` | `141.03 µs / 141.38 µs / 141.47 µs` |
| `mining/itemsets_5k/eclat` | `138.95 µs / 142.19 µs / 143.00 µs` |
| `mining/itemsets_5k/negfin` | `146.74 µs / 148.52 µs / 148.96 µs` |
| `mining/specialized/prefixspan` | `207.53 µs / 209.70 µs / 218.37 µs` |
| `mining/specialized/hupm_efim` | `214.45 µs / 218.50 µs / 219.51 µs` |
| `mining/itemsets_5k/fpgrowth` | `909.94 µs / 917.14 µs / 945.93 µs` |
| `mining/itemsets_5k/fin` | `1.425 ms / 1.462 ms / 1.472 ms` |

### Recommenders (`recommenders.rs`, `400 × 300`)

| Benchmark | Time (low / median / high) |
| --- | --- |
| `recommenders/400x300/item_knn` | `169.11 µs / 169.52 µs / 169.62 µs` |
| `recommenders/400x300/rp3beta` | `197.41 µs / 198.91 µs / 204.92 µs` |
| `recommenders/400x300/fm` | `353.36 µs / 356.21 µs / 367.63 µs` |
| `recommenders/400x300/funksvd` | `557.61 µs / 564.27 µs / 565.94 µs` |
| `recommenders/400x300/als_eals` | `789.93 µs / 793.99 µs / 810.24 µs` |
| `recommenders/400x300/als_cholesky` | `990.06 µs / 1.001 ms / 1.044 ms` |
| `recommenders/400x300/ease` | `1.184 ms / 1.218 ms / 1.226 ms` |
| `recommenders/400x300/nmf` | `1.357 ms / 1.365 ms / 1.397 ms` |
| `recommenders/400x300/bpr` | `1.508 ms / 1.524 ms / 1.585 ms` |
| `recommenders/400x300/elsa` | `1.761 ms / 1.826 ms / 1.843 ms` |
| `recommenders/400x300/lightgcn` | `1.785 ms / 1.846 ms / 1.862 ms` |
| `recommenders/400x300/als_cg` | `1.986 ms / 1.988 ms / 1.996 ms` |
| `recommenders/400x300/sansa` | `2.220 ms / 2.292 ms / 2.310 ms` |
| `recommenders/400x300/gfcf` | `2.738 ms / 2.824 ms / 2.845 ms` |

### Embeddings & Evaluation (`embed_and_eval.rs`)

| Benchmark | Time (low / median / high) |
| --- | --- |
| `embed/pca/1k_20` | `30.14 µs / 30.17 µs / 30.30 µs` |
| `embed/pca/10k_50` | `510.34 µs / 529.48 µs / 534.27 µs` |
| `embed/pca/50k_100` | `5.834 ms / 5.875 ms / 6.038 ms` |
| `embed/pacmap/250x16_30iters` | `4.488 ms / 4.515 ms / 4.522 ms` |
| `eval/pipeline/rrf_2000x1000_k10` | `6.016 ms / 6.020 ms / 6.038 ms` |
| `embed/incremental_pca_10k_50` | `9.065 ms / 9.070 ms / 9.091 ms` |
| `embed/ann_1k_32/build_query_inner_product` | `32.81 ms / 34.02 ms / 34.32 ms` |
| `embed/ann_1k_32/build_query_cosine` | `64.71 ms / 65.11 ms / 66.70 ms` |
| `embed/ann_1k_32/build_query_euclidean` | `67.76 ms / 68.69 ms / 68.93 ms` |
