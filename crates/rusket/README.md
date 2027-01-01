# rusket

Ultra-fast association rule mining, recommender systems, and embedding algorithms in **pure Rust**.

Zero Python/PyO3 dependencies, no global allocator installed, and modular feature flags so you pull in only what you need.

- **Docs & Guides:** <https://bmsuisse.github.io/rusket/>
- **API Docs:** <https://docs.rs/rusket>
- **Benchmarks:** [`docs/benchmarks.md`](https://github.com/bmsuisse/rusket/blob/main/docs/benchmarks.md)
- **Repository:** <https://github.com/bmsuisse/rusket>

---

## Features

Default features: `["mining", "recommend", "evaluation", "parallel"]`.

| Feature | Description |
|---|---|
| `mining` | FP-Growth, Eclat, FIN, NegFIN, LCM, HUPM/EFIM, PrefixSpan, association rules, streaming miner |
| `recommend` | ALS (CG/Cholesky/eALS), BPR, FunkSVD, SVD++, CoVisitation, LightFM, EASE/FEASE/RDLAE, RP3Beta, ELSA, SANSA, GFCF, ItemKNN, UserKNN, LightGCN, FM, NMF, ContentBased, `SparsePrior`, exact `explain()` attribution |
| `sequential` | FPMC, SASRec/gSASRec, BERT4Rec, GRU4Rec (typed events, EOS stop head, multi-context, INT8), NextItemTransition |
| `evaluation` | NDCG, HitRate, Precision, Recall, splitting, cross-validation, multi-stage `Pipeline` |
| `embed` | PCA, IncrementalPCA, PaCMAP, NN-Descent, native ANN index, `EmbeddingAligner`, `RQKMeans` / `SemanticIDTokenizer`, MIPS-to-cosine, `rrf_fuse` |
| `parallel` | Rayon multi-threading |
| `serde` | `serde::Serialize` / `Deserialize` derives |
| `safetensors` | Portable `.rusket` (`manifest.json` + `tensors.safetensors`) model I/O interoperable with Python (incl. `CoVisitationModel`, `SparsePrior`, `Gru4RecModel`) |
| `arrow` | Zero-copy Arrow array ingestion |
| `onnx` | Pure-Rust zero-dependency opset-17 ONNX protobuf export (including INT8 `GRU4Rec`) |
| `full` | Enables all features |

```toml
[dependencies]
rusket = "0.7"

# Or minimal pattern-mining build:
# rusket = { version = "0.7", default-features = false, features = ["mining"] }
```

---

## Quickstart

### Pattern Mining (`FpGrowth`)

```rust
use rusket::data::Transactions;
use rusket::mining::{AssociationRules, FpGrowth};

fn main() -> rusket::Result<()> {
    let txns = Transactions::from_rows(vec![
        vec![0, 1, 2],
        vec![0, 1],
        vec![0, 2],
        vec![1, 2],
        vec![0, 1, 2],
    ])?;

    let itemsets = FpGrowth::new().min_count(2).max_len(Some(3)).mine(&txns)?;
    let rules = AssociationRules::new()
        .metric("confidence")
        .min_threshold(0.6)
        .generate(&itemsets)?;

    println!("{} itemsets, {} rules", itemsets.len(), rules.len());
    Ok(())
}
```

### Collaborative Filtering (`Als`)

```rust
use rusket::data::CsrMatrix;
use rusket::recommend::{Als, AlsSolver};

fn main() -> rusket::Result<()> {
    let csr = CsrMatrix::from_coo(
        &[0, 0, 1, 1, 2, 2, 3, 3],
        &[0, 1, 0, 2, 3, 4, 3, 5],
        &[1.0f32; 8],
        4,
        6,
    )?;
    let view = csr.as_view();

    let model = Als::new()
        .factors(32)
        .alpha(40.0)
        .regularization(0.1)
        .iterations(15)
        .solver(AlsSolver::Cholesky)
        .seed(42)
        .fit(&view)?;

    let (seen, _) = view.row(0)?;
    let (items, scores) = model.recommend_items(0, 3, Some(seen))?;
    println!("Top-3: {items:?} ({scores:?})");
    Ok(())
}
```

### SOTA Graph & Sparse Linear Models (`Rp3Beta` & `Sansa`)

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

    let rp3 = Rp3Beta::new().alpha(0.85).beta(0.4).top_k(50).fit(&view)?;
    let sansa = Sansa::new().l2(100.0).density(0.05).refinement_steps(2).fit(&view)?;

    let (rp3_items, _) = rp3.recommend_items(&view, 0, 3, Some(&[0, 1]))?;
    let (sansa_items, _) = sansa.recommend_items(&view, 0, 3, Some(&[0, 1]))?;
    println!("RP3Beta: {rp3_items:?} | SANSA: {sansa_items:?}");
    Ok(())
}
```

### Multi-Stage Retrieve → Rerank (`Pipeline`)

```rust
use rusket::evaluation::{MergeStrategy, RetrieverFactors, pipeline_batch_recommend};
use rusket::math::scoring::ScoreBiases;

let retriever = RetrieverFactors {
    user_factors: &model.user_factors,
    item_factors: &model.item_factors,
    n_items: model.n_items,
    k_factors: model.factors,
    biases: ScoreBiases::default(),
};

let batch = pipeline_batch_recommend(
    &[retriever],
    model.n_users,
    None,
    10,
    50,
    MergeStrategy::Rrf { k: 60.0 },
    None,
    None,
    None,
    1024,
)?;
```

---

## Benchmarks

See [`docs/benchmarks.md`](https://github.com/bmsuisse/rusket/blob/main/docs/benchmarks.md) for measured performance comparisons against `mlxtend`, `implicit`, `LibRecommender`, and `pyspark.ml`.

## License

[MIT](LICENSE)
