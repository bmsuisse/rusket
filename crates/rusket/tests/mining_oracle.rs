#![cfg(feature = "mining")]

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;
use rusket::data::Transactions;
use rusket::mining::{AssociationRules, Eclat, Fin, FpGrowth, FrequentItemsets, Lcm, NegFin};

fn canonical_map(fi: &FrequentItemsets) -> BTreeMap<Vec<u32>, u64> {
    let mut map = BTreeMap::new();
    for (count, slice) in fi.iter() {
        let mut key = slice.to_vec();
        key.sort_unstable();
        let prev = map.insert(key.clone(), count);
        assert!(prev.is_none(), "duplicate itemset emitted: {key:?}");
    }
    map
}

fn brute_force_frequent(
    rows: &[Vec<u32>],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> BTreeMap<Vec<u32>, u64> {
    let mut out = BTreeMap::new();
    let limit = 1usize << n_items;
    for mask in 1..limit {
        let mut iset = Vec::new();
        for bit in 0..n_items {
            if (mask & (1usize << bit)) != 0 {
                iset.push(bit as u32);
            }
        }
        if max_len.is_some_and(|ml| iset.len() > ml) {
            continue;
        }
        let count = rows
            .iter()
            .filter(|row| iset.iter().all(|x| row.binary_search(x).is_ok()))
            .count() as u64;
        if count >= min_count {
            out.insert(iset, count);
        }
    }
    out
}

fn brute_force_closed(freq: &BTreeMap<Vec<u32>, u64>) -> BTreeMap<Vec<u32>, u64> {
    let mut closed = BTreeMap::new();
    for (iset, &cnt) in freq {
        let has_same_count_superset = freq.iter().any(|(other, &ocnt)| {
            other.len() > iset.len()
                && ocnt == cnt
                && iset.iter().all(|x| other.binary_search(x).is_ok())
        });
        if !has_same_count_superset {
            closed.insert(iset.clone(), cnt);
        }
    }
    closed
}

fn dataset_strategy() -> impl Strategy<Value = (Vec<Vec<u32>>, usize, u64, Option<usize>)> {
    (1usize..=25, 1usize..=8).prop_flat_map(|(n_rows, n_items)| {
        let matrix = proptest::collection::vec(
            proptest::collection::vec(any::<bool>(), n_items),
            n_rows,
        );
        let min_count = 1u64..=(n_rows as u64);
        let max_len = prop_oneof![Just(None), (1usize..=n_items).prop_map(Some)];
        (matrix, Just(n_items), min_count, max_len).prop_map(
            |(bool_rows, ni, mc, ml)| {
                let rows: Vec<Vec<u32>> = bool_rows
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .enumerate()
                            .filter_map(|(i, present)| present.then_some(i as u32))
                            .collect()
                    })
                    .collect();
                (rows, ni, mc, ml)
            },
        )
    })
}

fn assert_close_or_both_inf_nan(actual: f64, expected: f64, label: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{label}: expected NaN, got {actual}");
    } else if expected.is_infinite() {
        assert!(
            actual.is_infinite() && actual.is_sign_positive() == expected.is_sign_positive(),
            "{label}: expected {expected}, got {actual}"
        );
    } else {
        assert!(
            (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
            "{label}: expected {expected}, got {actual}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn frequent_miners_match_brute_force_oracle(
        (rows, n_items, min_count, max_len) in dataset_strategy()
    ) {
        let txns = Transactions::from_rows(rows.clone()).unwrap();
        let expected = brute_force_frequent(&rows, n_items, min_count, max_len);

        let fp = canonical_map(
            &FpGrowth::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
                .unwrap(),
        );
        let ec = canonical_map(
            &Eclat::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
                .unwrap(),
        );
        let fn_ = canonical_map(
            &Fin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
                .unwrap(),
        );
        let nf = canonical_map(
            &NegFin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
                .unwrap(),
        );

        prop_assert_eq!(&fp, &expected);
        prop_assert_eq!(&ec, &expected);
        prop_assert_eq!(&fn_, &expected);
        prop_assert_eq!(nf, expected);
    }

    #[test]
    fn lcm_matches_brute_force_closed_subset(
        (rows, n_items, min_count, _max_len) in dataset_strategy()
    ) {
        let txns = Transactions::from_rows(rows.clone()).unwrap();
        let freq = brute_force_frequent(&rows, n_items, min_count, None);
        let expected_closed = brute_force_closed(&freq);

        let lcm = Lcm::new().min_count(min_count).mine(&txns).unwrap();
        for (_, items) in lcm.iter() {
            let unique: BTreeSet<u32> = items.iter().copied().collect();
            prop_assert_eq!(unique.len(), items.len());
        }
        prop_assert_eq!(canonical_map(&lcm), expected_closed);
    }

    #[test]
    fn association_rules_match_brute_force_metrics(
        (rows, n_items, min_count, _max_len) in dataset_strategy()
    ) {
        let txns = Transactions::from_rows(rows.clone()).unwrap();
        let n_txns = rows.len() as f64;
        let fi = FpGrowth::new().min_count(min_count).mine(&txns).unwrap();
        let freq = brute_force_frequent(&rows, n_items, min_count, None);

        let rules = AssociationRules::new()
            .metric("lift")
            .min_threshold(0.0)
            .generate(&fi)
            .unwrap();

        let sup_idx = rules.metric_index("support").unwrap();
        let conf_idx = rules.metric_index("confidence").unwrap();
        let lift_idx = rules.metric_index("lift").unwrap();
        let lev_idx = rules.metric_index("leverage").unwrap();
        let conv_idx = rules.metric_index("conviction").unwrap();
        let zhang_idx = rules.metric_index("zhangs_metric").unwrap();

        // Build exact expected set of rules from brute-force frequent itemsets.
        let mut expected_pairs: BTreeSet<(Vec<u32>, Vec<u32>)> = BTreeSet::new();
        for iset in freq.keys() {
            if iset.len() < 2 {
                continue;
            }
            let k = iset.len();
            for mask in 1..((1usize << k) - 1) {
                let mut ant = Vec::new();
                let mut con = Vec::new();
                for (bit, &item) in iset.iter().enumerate() {
                    if (mask & (1usize << bit)) != 0 {
                        ant.push(item);
                    } else {
                        con.push(item);
                    }
                }
                expected_pairs.insert((ant, con));
            }
        }

        let mut actual_pairs: BTreeSet<(Vec<u32>, Vec<u32>)> = BTreeSet::new();
        for r in rules.iter() {
            let mut ant = r.antecedent.clone();
            let mut con = r.consequent.clone();
            ant.sort_unstable();
            con.sort_unstable();
            let mut union = ant.clone();
            union.extend_from_slice(&con);
            union.sort_unstable();

            let s_ac = freq[&union] as f64 / n_txns;
            let s_a = freq[&ant] as f64 / n_txns;
            let s_c = freq[&con] as f64 / n_txns;
            let conf = s_ac / s_a;
            let lift = conf / s_c;
            let leverage = s_ac - s_a * s_c;
            let conviction = if (1.0 - conf).abs() == 0.0 {
                f64::INFINITY
            } else {
                (1.0 - s_c) / (1.0 - conf)
            };
            let denom = (s_ac * (1.0 - s_a)).max(s_a * (s_c - s_ac));
            let zhang = if denom == 0.0 {
                0.0
            } else {
                (s_ac - s_a * s_c) / denom
            };

            assert_close_or_both_inf_nan(r.metrics[sup_idx], s_ac, "support");
            assert_close_or_both_inf_nan(r.metrics[conf_idx], conf, "confidence");
            assert_close_or_both_inf_nan(r.metrics[lift_idx], lift, "lift");
            assert_close_or_both_inf_nan(r.metrics[lev_idx], leverage, "leverage");
            assert_close_or_both_inf_nan(r.metrics[conv_idx], conviction, "conviction");
            assert_close_or_both_inf_nan(r.metrics[zhang_idx], zhang, "zhangs_metric");

            actual_pairs.insert((ant, con));
        }

        prop_assert_eq!(actual_pairs, expected_pairs);
    }
}
