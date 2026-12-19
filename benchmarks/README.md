# rusket Benchmarks

This directory contains the unified Python benchmark suite for `rusket`. Pure-Rust Criterion benchmarks live under `crates/rusket/benches/`.

## Rust Criterion Benchmarks

Run all Criterion benchmark harnesses:

```bash
cargo bench -p rusket --all-features
```

Run an individual harness:

```bash
cargo bench -p rusket --all-features --bench mining
cargo bench -p rusket --all-features --bench recommenders
cargo bench -p rusket --all-features --bench embed_and_eval
```

Verify compilation without executing:

```bash
cargo check -p rusket --all-features --benches
```

### Harnesses

| Bench | Covers |
| --- | --- |
| `mining` | `FpGrowth`, `Eclat`, `Fin`, `NegFin`, `Lcm`, `PrefixSpan`, `Hupm` (`Efim`), `AssociationRules` |
| `recommenders` | `Als` (`Cg`/`Cholesky`/`Eals`), `Bpr`, `Ease`, `Rp3Beta`, `Elsa`, `Sansa`, `Gfcf`, `FunkSvd`, `Knn`, `Nmf`, `LightGcn`, `Fm` |
| `embed_and_eval` | `Pca` (`1k x 20`, `10k x 50`, `50k x 100`), `IncrementalPca`, `AnnIndex` (`Euclidean`/`Cosine`/`InnerProduct`), `Pacmap`, `pipeline_batch_recommend` (`Rrf`) |

## Python Unified Benchmark Suite

Run with your virtual environment (requires `rusket`, `numpy`, `scipy`; `pyarrow`, `polars`, `pandas`, and `scikit-learn` are automatically benchmarked when installed):

```bash
.venv/bin/python benchmarks/bench_suite.py
```

Save structured results as JSON:

```bash
.venv/bin/python benchmarks/bench_suite.py --json benchmarks/results.json
```

### Sections

1. **Cold import latency**: 5 fresh subprocesses measuring median `import rusket` time and asserting zero heavy eager imports.
2. **Arrow PyCapsule CSR ingest**: `from_transactions_csr` on PyArrow, Polars, and Pandas.
3. **Mining throughput**: `fpgrowth`, `eclat`, `fin`, `negfin`, `lcm`, and `association_rules`.
4. **Recommenders**: `ALS`, `eALS`, `BPR`, `EASE`, `RP3Beta`, `ELSA`, `SANSA`, `GFCF`, `ItemKNN`, `SVD`, and `NMF` fit + top-10 recommendation timing.
5. **PCA vs scikit-learn**: `(10k, 50)`, `(100k, 100)`, and `(500k, 200)`.
6. **ANN index**: build time, query QPS, and recall@10 on `2000 x 64` for `euclidean`, `cosine`, and `inner_product`.
