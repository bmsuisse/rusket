//! RP3beta and SANSA sparse graph/autoencoder recommendation example.
//!
//! Run with:
//! `cargo run -p rusket --all-features --example rp3beta_sansa`

use rusket::data::CsrMatrix;
use rusket::recommend::{Rp3Beta, Sansa};

fn main() -> rusket::Result<()> {
    // Three clear clusters of items (0..4, 4..8, 8..12) across 9 users.
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    let interactions: &[&[i32]] = &[
        &[0, 1, 2],
        &[0, 1, 3],
        &[1, 2, 3],
        &[4, 5, 6],
        &[4, 5, 7],
        &[5, 6, 7],
        &[8, 9, 10],
        &[8, 9, 11],
        &[9, 10, 11],
    ];

    for (u, items) in interactions.iter().enumerate() {
        for &it in *items {
            rows.push(u as i32);
            cols.push(it);
            vals.push(1.0f32);
        }
    }

    let csr = CsrMatrix::from_coo(&rows, &cols, &vals, interactions.len(), 12)?;
    let view = csr.as_view();

    let rp3 = Rp3Beta::new().alpha(0.85).beta(0.4).top_k(10).fit(&view)?;

    let sansa = Sansa::new()
        .l2(10.0)
        .density(0.5)
        .target_nnz_per_row(12)
        .refinement_steps(3)
        .fit(&view)?;

    let (u_items, u_vals) = view.row(0)?;

    println!("User 0 seen items: {u_items:?}");

    let (rp3_recs, rp3_scores) = rp3.recommend_items(u_items, u_vals, 4, Some(u_items))?;
    println!("\nRP3beta top-4 recommendations for user 0:");
    for (id, score) in rp3_recs.iter().zip(rp3_scores.iter()) {
        println!("  item {id} (score = {score:.4})");
    }

    let (rp3_sim, rp3_sim_scores) = rp3.similar_items(0, 3)?;
    println!("RP3beta items similar to item 0:");
    for (id, score) in rp3_sim.iter().zip(rp3_sim_scores.iter()) {
        println!("  item {id} (score = {score:.4})");
    }

    let (sansa_recs, sansa_scores) = sansa.recommend_items(u_items, u_vals, 4, Some(u_items))?;
    println!("\nSANSA top-4 recommendations for user 0:");
    for (id, score) in sansa_recs.iter().zip(sansa_scores.iter()) {
        println!("  item {id} (score = {score:.4})");
    }

    let (sansa_sim, sansa_sim_scores) = sansa.similar_items(0, 3)?;
    println!("SANSA items similar to item 0:");
    for (id, score) in sansa_sim.iter().zip(sansa_sim_scores.iter()) {
        println!("  item {id} (score = {score:.4})");
    }

    Ok(())
}
