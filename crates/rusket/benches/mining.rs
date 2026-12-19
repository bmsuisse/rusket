//! Criterion benchmarks for frequent itemset, sequential, high-utility mining, and rules.

use criterion::{Criterion, criterion_group, criterion_main};
use rusket::data::Transactions;
use rusket::math::rng::XorShift64;
use rusket::mining::{AssociationRules, Eclat, Efim, Fin, FpGrowth, Lcm, NegFin, PrefixSpan};
use std::hint::black_box;

fn synthetic_transactions(n_txns: usize, n_items: u32, avg_len: usize, seed: u64) -> Transactions {
    let mut rng = XorShift64::new(seed);
    let mut rows = Vec::with_capacity(n_txns);
    for _ in 0..n_txns {
        let len = (avg_len / 2) + (rng.next_u64() as usize % avg_len.max(1));
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            // Zipf-ish skew: 60% chance of picking from popular head items.
            let item = if rng.next_f32() < 0.6 {
                (rng.next_u64() as u32) % (n_items / 5).max(1)
            } else {
                (rng.next_u64() as u32) % n_items
            };
            row.push(item);
        }
        row.sort_unstable();
        row.dedup();
        if !row.is_empty() {
            rows.push(row);
        }
    }
    Transactions::from_rows(rows).unwrap()
}

fn synthetic_sequences(n_seqs: usize, n_items: u32, max_len: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = XorShift64::new(seed);
    (0..n_seqs)
        .map(|_| {
            let len = 2 + (rng.next_u64() as usize % max_len.max(1));
            (0..len)
                .map(|_| {
                    if rng.next_f32() < 0.6 {
                        (rng.next_u64() as u32) % (n_items / 4).max(1)
                    } else {
                        (rng.next_u64() as u32) % n_items
                    }
                })
                .collect()
        })
        .collect()
}

fn synthetic_utility(n_txns: usize, n_items: u32, avg_len: usize, seed: u64) -> Vec<(Vec<u32>, Vec<f64>)> {
    let mut rng = XorShift64::new(seed);
    (0..n_txns)
        .map(|_| {
            let len = (avg_len / 2).max(1) + (rng.next_u64() as usize % avg_len.max(1));
            let mut items = Vec::with_capacity(len);
            let mut utils = Vec::with_capacity(len);
            for _ in 0..len {
                let it = if rng.next_f32() < 0.6 {
                    (rng.next_u64() as u32) % (n_items / 3).max(1)
                } else {
                    (rng.next_u64() as u32) % n_items
                };
                let u = 1.0 + (rng.next_f32() * 9.0) as f64;
                items.push(it);
                utils.push(u);
            }
            (items, utils)
        })
        .collect()
}

fn bench_itemset_miners(c: &mut Criterion) {
    let txns = synthetic_transactions(5_000, 120, 10, 42);
    let min_support = 0.05;
    let max_len = Some(4);

    let mut group = c.benchmark_group("mining/itemsets_5k");
    group.sample_size(15);

    group.bench_function("fpgrowth", |b| {
        b.iter(|| {
            black_box(
                FpGrowth::new()
                    .min_support(min_support)
                    .max_len(max_len)
                    .mine(black_box(&txns))
                    .unwrap(),
            )
        });
    });

    group.bench_function("eclat", |b| {
        b.iter(|| {
            black_box(
                Eclat::new()
                    .min_support(min_support)
                    .max_len(max_len)
                    .mine(black_box(&txns))
                    .unwrap(),
            )
        });
    });

    group.bench_function("fin", |b| {
        b.iter(|| {
            black_box(
                Fin::new()
                    .min_support(min_support)
                    .max_len(max_len)
                    .mine(black_box(&txns))
                    .unwrap(),
            )
        });
    });

    group.bench_function("negfin", |b| {
        b.iter(|| {
            black_box(
                NegFin::new()
                    .min_support(min_support)
                    .max_len(max_len)
                    .mine(black_box(&txns))
                    .unwrap(),
            )
        });
    });

    group.bench_function("lcm", |b| {
        b.iter(|| {
            black_box(
                Lcm::new()
                    .min_support(min_support)
                    .max_len(max_len)
                    .mine(black_box(&txns))
                    .unwrap(),
            )
        });
    });

    group.finish();

    let itemsets = FpGrowth::new()
        .min_support(min_support)
        .max_len(max_len)
        .mine(&txns)
        .unwrap();

    c.bench_function("mining/association_rules", |b| {
        b.iter(|| {
            black_box(
                AssociationRules::new()
                    .metric("confidence")
                    .min_threshold(0.5)
                    .generate(black_box(&itemsets))
                    .unwrap(),
            )
        });
    });
}

fn bench_sequential_and_utility(c: &mut Criterion) {
    let seqs = synthetic_sequences(2_000, 60, 8, 7);
    let seq_slices: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();

    let mut group = c.benchmark_group("mining/specialized");
    group.sample_size(15);

    group.bench_function("prefixspan", |b| {
        b.iter(|| {
            black_box(
                PrefixSpan::new(60)
                    .max_len(Some(4))
                    .mine_slices(black_box(&seq_slices))
                    .unwrap(),
            )
        });
    });

    let utxns = synthetic_utility(1_000, 40, 6, 13);
    let utxn_slices: Vec<(&[u32], &[f64])> = utxns.iter().map(|(it, u)| (it.as_slice(), u.as_slice())).collect();

    group.bench_function("hupm_efim", |b| {
        b.iter(|| black_box(Efim::new(500.0).mine(black_box(&utxn_slices)).unwrap()));
    });

    group.finish();
}

criterion_group!(benches, bench_itemset_miners, bench_sequential_and_utility);
criterion_main!(benches);
