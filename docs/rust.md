# Pure-Rust Crate (`rusket`)

`rusket` is published on [crates.io](https://crates.io/crates/rusket) as a **pure-Rust** library with zero Python/PyO3 dependencies and no global allocator installed. It powers the Python package (`crates/rusket-py`) and can be embedded directly into Rust services, CLI tools, or WebAssembly/edge binaries.

## Installation

```toml
[dependencies]
rusket = "0.2"
```

### Feature Flags

Default features: `["mining", "recommend", "evaluation", "parallel"]`.

| Feature | Enables | Key Dependencies |
|---|---|---|
| `mining` | FP-Growth, Eclat, FIN, NegFIN, LCM, HUPM/EFIM, PrefixSpan, association rules, streaming miner | — |
| `recommend` | ALS (CG/Cholesky/eALS), BPR, FunkSVD, SVD++, EASE, RP3Beta, ELSA, SANSA, GFCF, ItemKNN, UserKNN, CoVisitation (`covisit`), LightFM (`lightfm`), LightGCN, FM, NMF, ContentBased | `faer` |
| `sequential` | FPMC, SASRec/gSASRec, BERT4Rec (pure-Rust backprop transformer), GRU4Rec (`gru4rec`), NextItemTransition (`transition`) | `recommend` |
| `evaluation` | Ranking metrics (NDCG, HR, Precision, Recall), train/test & LOO splits, CV, multi-stage `Pipeline` | `recommend` |
| `embed` | PCA, IncrementalPCA, PaCMAP, NN-Descent, RQ-KMeans (`rq_kmeans`), native HNSW ANN index | `faer` |
| `onnx` | Pure-Rust ONNX protobuf writer and inference session (`export_onnx()` / `OnnxSession`) | — (zero extra deps) |
| `parallel` | Rayon multi-threading across mining, training, and scoring | `rayon` |
| `serde` | `Serialize`/`Deserialize` derives for model/config structs | `serde` |
| `safetensors` | Portable `.rusket` (`manifest.json` + `tensors.safetensors`) model I/O | `safetensors`, `serde`, `serde_json`, `bytemuck`, `recommend` |
| `arrow` | Zero-copy Arrow array ingestion helpers | `arrow-array`, `arrow-buffer`, `arrow-schema`, `mining` |
| `full` | All of the above | All optional deps |

To compile only pattern mining without linear algebra or Rayon:

```toml
[dependencies]
rusket = { version = "0.2", default-features = false, features = ["mining"] }
```

---

## Quickstart Examples

### 1. Frequent Pattern Mining (`FpGrowth` & `AssociationRules`)

```rust
use rusket::data::Transactions;
use rusket::mining::{AssociationRules, FpGrowth};

fn main() -> rusket::Result<()> {
    let rows = vec![
        vec![0, 1, 2],
        vec![0, 1],
        vec![0, 2],
        vec![1, 2],
        vec![0, 1, 2],
    ];
    let txns = Transactions::from_rows(rows)?;

    let itemsets = FpGrowth::new()
        .min_count(2)
        .max_len(Some(3))
        .mine(&txns)?;

    let rules = AssociationRules::new()
        .metric("confidence")
        .min_threshold(0.6)
        .generate(&itemsets)?;

    println!("Found {} itemsets and {} rules", itemsets.len(), rules.len());
    Ok(())
}
```

### 2. Collaborative Filtering (`Als`)

```rust
use rusket::data::CsrMatrix;
use rusket::recommend::{Als, AlsSolver};

fn main() -> rusket::Result<()> {
    let rows = [0, 0, 1, 1, 2, 2, 3, 3];
    let cols = [0, 1, 0, 2, 3, 4, 3, 5];
    let vals = [1.0f32; 8];
    let csr = CsrMatrix::from_coo(&rows, &cols, &vals, 4, 6)?;
    let view = csr.as_view();

    let model = Als::new()
        .factors(32)
        .alpha(40.0)
        .regularization(0.1)
        .iterations(15)
        .solver(AlsSolver::Cholesky) // or AlsSolver::Cg / AlsSolver::Eals
        .seed(42)
        .fit(&view)?;

    let (seen, _) = view.row(0)?;
    let (item_ids, scores) = model.recommend_items(0, 3, Some(seen))?;
    println!("Top-3 for user 0: {item_ids:?} ({scores:?})");
    Ok(())
}
```

### 3. SOTA Graph & Sparse Linear Recommenders (`Rp3Beta` & `Sansa`)

```rust
use rusket::data::CsrMatrix;
use rusket::recommend::{Rp3Beta, Sansa};

fn main() -> rusket::Result<()> {
    let csr = CsrMatrix::from_coo(
        &[0, 0, 1, 1, 2, 2, 3, 3],
        &[0, 1, 0, 2, 3, 4, 3, 5],
        &[1.0f32; 8],
        4,
        6,
    )?;
    let view = csr.as_view();

    // 3-step bipartite random walk (Paudel et al., 2016)
    let rp3 = Rp3Beta::new()
        .alpha(0.85)
        .beta(0.4)
        .top_k(50)
        .fit(&view)?;

    // Sparse incomplete-Cholesky autoencoder (Spišák et al., RecSys 2023)
    let sansa = Sansa::new()
        .l2(100.0)
        .density(0.05)
        .refinement_steps(2)
        .fit(&view)?;

    let (rp3_items, _) = rp3.recommend_items(&view, 0, 3, Some(&[0, 1]))?;
    let (sansa_items, _) = sansa.recommend_items(&view, 0, 3, Some(&[0, 1]))?;
    println!("RP3Beta: {rp3_items:?} | SANSA: {sansa_items:?}");
    Ok(())
}
```

### 4. Multi-Stage Retrieve → Rerank (`Pipeline`)

Requires the `evaluation` feature (enabled by default).

```rust
use rusket::evaluation::{MergeStrategy, RetrieverFactors, pipeline_batch_recommend};
use rusket::math::scoring::ScoreBiases;

fn score_pipeline(
    user_factors: &[f32],
    item_factors: &[f32],
    n_users: usize,
    n_items: usize,
    factors: usize,
) -> rusket::Result<()> {
    let retriever = RetrieverFactors {
        user_factors,
        item_factors,
        n_items,
        k_factors: factors,
        biases: ScoreBiases::default(),
    };

    let batch = pipeline_batch_recommend(
        &[retriever],
        n_users,
        None, // score all users
        10,   // top-K
        50,   // candidate pool size
        MergeStrategy::Rrf { k: 60.0 },
        None, // optional RerankerFactors
        None, // optional exclusion CSR
        None, // optional item filter
        1024, // tile size
    )?;

    println!("Scored {} total (user, item) pairs", batch.user_ids.len());
    Ok(())
}
```

### 5. Portable `.rusket` Safetensors I/O

Enable `features = ["safetensors"]` to save/load models identically between Rust and Python:

```rust
use rusket::io::{load_als_model, save_als_model};

save_als_model(&model, "models/als.rusket")?;
let loaded = load_als_model("models/als.rusket")?;
```

---

## Benchmarks

See [Benchmarks](benchmarks.md) for performance comparisons against `mlxtend`, `implicit`, `LibRecommender`, and `pyspark.ml`.
