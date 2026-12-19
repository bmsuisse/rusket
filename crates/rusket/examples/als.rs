//! Implicit-feedback Alternating Least Squares (ALS) recommendation example.
//!
//! Run with:
//! `cargo run -p rusket --all-features --example als`

use rusket::data::CsrMatrix;
use rusket::recommend::{Als, AlsSolver};

fn main() -> rusket::Result<()> {
    // 6 users x 10 items with two distinct taste clusters plus a cross-over user.
    let rows: Vec<i32> = vec![
        0, 0, 0, // user 0: cluster A
        1, 1, 1, // user 1: cluster A
        2, 2, 2, // user 2: cluster A
        3, 3, 3, // user 3: cluster B
        4, 4, 4, // user 4: cluster B
        5, 5, 5, // user 5: cluster B + bridge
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

    let csr = CsrMatrix::from_coo(&rows, &cols, &vals, 6, 10)?;
    let view = csr.as_view();

    let model = Als::new()
        .factors(8)
        .alpha(15.0)
        .regularization(0.1)
        .iterations(15)
        .solver(AlsSolver::Cholesky)
        .use_biases(true)
        .seed(42)
        .fit(&view)?;

    println!(
        "Fitted ALS model (users={}, items={}, factors={}).",
        model.n_users, model.n_items, model.factors
    );

    let target_user = 0usize;
    let (seen, _) = view.row(target_user)?;
    let (item_ids, scores) = model.recommend_items(target_user, 5, Some(seen))?;

    println!("Top-5 unseen recommendations for user {target_user} (seen={seen:?}):");
    for (rank, (item, score)) in item_ids.iter().zip(scores.iter()).enumerate() {
        println!("  #{}: item {item} (score = {score:.4})", rank + 1);
    }

    Ok(())
}
