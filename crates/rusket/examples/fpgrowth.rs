//! Frequent itemset mining and association rule generation with FP-Growth.
//!
//! Run with:
//! `cargo run -p rusket --all-features --example fpgrowth`

use rusket::data::Transactions;
use rusket::mining::{AssociationRules, FpGrowth};

fn main() -> rusket::Result<()> {
    let item_names = ["bread", "butter", "milk", "eggs", "cheese", "coffee", "tea", "sugar"];

    // Synthetic retail baskets encoded as sorted item IDs.
    let baskets: Vec<Vec<u32>> = vec![
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![0, 1, 4],
        vec![0, 2, 3],
        vec![0, 1, 2, 4],
        vec![1, 2, 3],
        vec![5, 7],
        vec![5, 7, 2],
        vec![5, 6, 7],
        vec![6, 7],
        vec![0, 1, 5, 7],
        vec![0, 1, 2, 5],
        vec![2, 3, 4],
        vec![0, 1, 3],
        vec![5, 6, 7, 2],
    ];

    let txns = Transactions::from_rows(baskets)?;
    println!(
        "Loaded {} transactions across {} items.",
        txns.n_transactions(),
        txns.n_items()
    );

    let itemsets = FpGrowth::new().min_support(0.2).max_len(Some(4)).mine(&txns)?;

    println!("Found {} frequent itemsets:", itemsets.len());
    for (count, items) in itemsets.iter().take(10) {
        let labels: Vec<&str> = items.iter().map(|&id| item_names[id as usize]).collect();
        println!(
            "  {:?} -> support = {:.3} (count = {})",
            labels,
            count as f64 / txns.n_transactions() as f64,
            count
        );
    }

    let rules = AssociationRules::new()
        .metric("confidence")
        .min_threshold(0.6)
        .generate(&itemsets)?;

    let sup_idx = rules.metric_index("support").unwrap();
    let conf_idx = rules.metric_index("confidence").unwrap();
    let lift_idx = rules.metric_index("lift").unwrap();

    println!("\nGenerated {} association rules (top 10):", rules.len());
    for rule in rules.iter().take(10) {
        let ant: Vec<&str> = rule.antecedent.iter().map(|&id| item_names[id as usize]).collect();
        let con: Vec<&str> = rule.consequent.iter().map(|&id| item_names[id as usize]).collect();
        println!(
            "  {:?} => {:?}  (support={:.3}, confidence={:.3}, lift={:.3})",
            ant, con, rule.metrics[sup_idx], rule.metrics[conf_idx], rule.metrics[lift_idx]
        );
    }

    Ok(())
}
