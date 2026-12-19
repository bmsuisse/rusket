//! Multi-stage recommendation pipeline using Reciprocal Rank Fusion (RRF).
//!
//! Run with:
//! `cargo run -p rusket --all-features --example pipeline`

use rusket::data::CsrMatrix;
use rusket::evaluation::pipeline::{MergeStrategy, RetrieverFactors, pipeline_batch_recommend};
use rusket::math::scoring::ScoreBiases;
use rusket::recommend::{Als, AlsSolver, Bpr};

fn main() -> rusket::Result<()> {
    let rows: Vec<i32> = vec![
        0, 0, 0, // user 0
        1, 1, 1, // user 1
        2, 2, 2, // user 2
        3, 3, 3, // user 3
        4, 4, 4, // user 4
        5, 5, 5, // user 5
    ];
    let cols: Vec<i32> = vec![
        0, 1, 2, //
        0, 1, 3, //
        1, 2, 4, //
        5, 6, 7, //
        5, 6, 8, //
        6, 7, 9, //
    ];
    let vals = vec![1.0f32; rows.len()];
    let n_users = 6;
    let n_items = 10;

    let csr = CsrMatrix::from_coo(&rows, &cols, &vals, n_users, n_items)?;
    let view = csr.as_view();

    let als = Als::new()
        .factors(8)
        .iterations(15)
        .solver(AlsSolver::Cholesky)
        .seed(42)
        .fit(&view)?;

    let bpr = Bpr::new()
        .factors(8)
        .learning_rate(0.05)
        .iterations(30)
        .seed(7)
        .fit(&view)?;

    let r_als = RetrieverFactors {
        user_factors: &als.user_factors,
        item_factors: &als.item_factors,
        n_items,
        k_factors: als.factors,
        biases: ScoreBiases::default(),
    };
    let r_bpr = RetrieverFactors {
        user_factors: &bpr.user_factors,
        item_factors: &bpr.item_factors,
        n_items,
        k_factors: bpr.factors,
        biases: ScoreBiases::default(),
    };

    let target_users = [0usize, 3];
    let k = 5;
    let result = pipeline_batch_recommend(
        &[r_als, r_bpr],
        n_users,
        Some(&target_users),
        k,
        n_items,
        MergeStrategy::Rrf { k: 60.0 },
        None,
        None,
        None,
        1024,
    )?;

    println!("Fused top-{k} recommendations (ALS + BPR via RRF k=60):");
    for u in target_users {
        print!("  user {u}: ");
        let recs: Vec<String> = result
            .user_ids
            .iter()
            .zip(result.item_ids.iter())
            .zip(result.scores.iter())
            .filter(|&((&uid, _), _)| uid as usize == u)
            .map(|((_, &iid), &sc)| format!("item {iid} ({sc:.4})"))
            .collect();
        println!("{}", recs.join(", "));
    }

    Ok(())
}
