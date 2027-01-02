pub mod hupm;
mod itemsets;
pub mod prefixspan;
pub mod result;
pub mod rules;
pub mod streaming;

pub mod eclat {
    pub use super::itemsets::{Eclat, mine_eclat_csr};
}
pub mod fin {
    pub use super::itemsets::{Fin, mine_fin_csr};
}
pub mod fpgrowth {
    pub use super::itemsets::{FpGrowth, mine_fpgrowth_csr};
}
pub mod lcm {
    pub use super::itemsets::{Lcm, mine_lcm_csr};
}
pub mod negfin {
    pub use super::itemsets::{NegFin, mine_negfin_csr};
}

pub use hupm::{Efim, Hupm};
pub use itemsets::{
    Eclat, Fin, FpGrowth, Lcm, NegFin, mine_eclat_csr, mine_fin_csr, mine_fpgrowth_csr, mine_lcm_csr, mine_negfin_csr,
};
pub use prefixspan::PrefixSpan;
pub use result::{AssociationRuleSet, FrequentItemsets, Rule, UtilityItemsets};
pub use rules::{AssociationRules, METRIC_NAMES};
pub use streaming::StreamingMiner;

use crate::error::{Error, Result};

pub(crate) fn check_max_len(max_len: Option<usize>) -> Result<()> {
    if max_len == Some(0) {
        return Err(Error::InvalidParameter("max_len must be >= 1 when specified".into()));
    }
    Ok(())
}

pub(crate) fn threshold_to_count(n_txns: usize, min_support: f64, explicit_count: Option<u64>) -> Result<u64> {
    if let Some(mc) = explicit_count {
        if mc == 0 {
            return Err(Error::InvalidParameter("min_count must be at least 1".into()));
        }
        return Ok(mc);
    }
    if !min_support.is_finite() || min_support <= 0.0 || min_support > 1.0 {
        return Err(Error::InvalidParameter(format!(
            "min_support must be in (0.0, 1.0], got {min_support}"
        )));
    }
    let n_f = n_txns as f64;
    let mut c = (min_support * n_f).ceil() as u64;
    while c > 1 && (c - 1) as f64 / n_f >= min_support {
        c -= 1;
    }
    Ok(c.max(1))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::data::Transactions;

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

    fn brute_force_frequent(txns: &Transactions, min_count: u64, max_len: Option<usize>) -> BTreeMap<Vec<u32>, u64> {
        let n_items = txns.n_items();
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
            let count = txns
                .iter()
                .filter(|row| iset.iter().all(|x| row.binary_search(x).is_ok()))
                .count() as u64;
            if count >= min_count {
                out.insert(iset, count);
            }
        }
        out
    }

    fn brute_force_closed(freq: &BTreeMap<Vec<u32>, u64>, max_len: Option<usize>) -> BTreeMap<Vec<u32>, u64> {
        let mut closed = BTreeMap::new();
        for (iset, &cnt) in freq {
            let is_closed = !freq.iter().any(|(other, &ocnt)| {
                other.len() > iset.len() && ocnt == cnt && iset.iter().all(|x| other.binary_search(x).is_ok())
            });
            if is_closed && max_len.is_none_or(|ml| iset.len() <= ml) {
                closed.insert(iset.clone(), cnt);
            }
        }
        closed
    }

    #[test]
    fn oracle_agreement_all_miners() {
        let rows: Vec<Vec<u32>> = vec![
            vec![0, 1, 2, 3],
            vec![0, 1, 2],
            vec![0, 1, 4],
            vec![1, 2, 3, 4],
            vec![0, 2, 3],
            vec![0, 1, 2, 3, 4],
            vec![5],
            vec![0, 1, 3, 5],
        ];
        let txns = Transactions::from_rows(rows).unwrap();

        for min_count in [1u64, 2, 3, 4] {
            for max_len in [None, Some(1), Some(2), Some(3)] {
                let expected = brute_force_frequent(&txns, min_count, max_len);
                let fp = canonical_map(
                    &FpGrowth::new()
                        .min_count(min_count)
                        .max_len(max_len)
                        .mine(&txns)
                        .unwrap(),
                );
                let ec = canonical_map(&Eclat::new().min_count(min_count).max_len(max_len).mine(&txns).unwrap());
                let fn_ = canonical_map(&Fin::new().min_count(min_count).max_len(max_len).mine(&txns).unwrap());
                let nf = canonical_map(&NegFin::new().min_count(min_count).max_len(max_len).mine(&txns).unwrap());
                assert_eq!(fp, expected, "FpGrowth mismatch min={min_count} max={max_len:?}");
                assert_eq!(ec, expected, "Eclat mismatch min={min_count} max={max_len:?}");
                assert_eq!(fn_, expected, "Fin mismatch min={min_count} max={max_len:?}");
                assert_eq!(nf, expected, "NegFin mismatch min={min_count} max={max_len:?}");
            }
        }
    }

    #[test]
    fn dense_nonzero_and_csr_dedup() {
        // Dense values > 1 should count as 1 per transaction, not value.
        let dense = vec![
            5u8, 2, 0, //
            3, 0, 1, //
            0, 7, 1, //
        ];
        let fp = canonical_map(&FpGrowth::new().min_count(2).mine_dense(&dense, 3, 3).unwrap());
        assert_eq!(fp.get(&vec![0]), Some(&2));
        assert_eq!(fp.get(&vec![1]), Some(&2));
        assert_eq!(fp.get(&vec![2]), Some(&2));
        assert!(!fp.contains_key(&vec![0, 1]));

        // Duplicate entries in a CSR row must be deduplicated before counting.
        let indptr = [0i32, 3, 5];
        let indices = [0i32, 0, 0, 1, 1];
        let fp_csr = canonical_map(&mine_fpgrowth_csr(&indptr, &indices, 2, 2, None).unwrap());
        assert!(fp_csr.is_empty());
        let ec_csr = canonical_map(&mine_eclat_csr(&indptr, &indices, 2, 2, None).unwrap());
        assert!(ec_csr.is_empty());
        let fn_csr = canonical_map(&mine_fin_csr(&indptr, &indices, 2, 2, None).unwrap());
        assert!(fn_csr.is_empty());
        let nf_csr = canonical_map(&mine_negfin_csr(&indptr, &indices, 2, 2, None).unwrap());
        assert!(nf_csr.is_empty());
        let lcm_csr = canonical_map(&mine_lcm_csr(&indptr, &indices, 2, 2, None).unwrap());
        assert!(lcm_csr.is_empty());
    }

    #[test]
    fn lcm_closure_and_no_duplicates() {
        // Dataset with heavy co-occurrence that triggered duplicate items in the legacy LCM.
        let rows: Vec<Vec<u32>> = vec![
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            vec![0, 1, 2],
            vec![0, 2, 3],
            vec![1, 2, 3],
            vec![0, 1, 3],
        ];
        let txns = Transactions::from_rows(rows).unwrap();
        for min_count in [1u64, 2, 3, 4] {
            let freq = brute_force_frequent(&txns, min_count, None);
            let expected = brute_force_closed(&freq, None);
            let res = Lcm::new().min_count(min_count).mine(&txns).unwrap();
            for (_, items) in res.iter() {
                let unique: BTreeSet<u32> = items.iter().copied().collect();
                assert_eq!(unique.len(), items.len(), "duplicate items in LCM closure: {items:?}");
            }
            assert_eq!(canonical_map(&res), expected, "LCM mismatch at min_count={min_count}");
        }
    }

    #[test]
    fn negfin_high_correlation_with_max_len_no_hang() {
        // 70 perfectly correlated items: unbounded 2^70 would hang/OOM,
        // but with max_len=2 there are only 70 + C(70, 2) = 2485 itemsets.
        let n_items = 70u32;
        let row: Vec<u32> = (0..n_items).collect();
        let txns = Transactions::from_rows(vec![row.clone(), row]).unwrap();

        let res = NegFin::new().min_count(2).max_len(Some(2)).mine(&txns).unwrap();
        let expected_len = n_items as usize + (n_items as usize * (n_items as usize - 1)) / 2;
        assert_eq!(res.len(), expected_len);

        // Unbounded expansion with >= 64 equivalent items fails cleanly instead of hanging.
        let err = NegFin::new().min_count(2).max_len(None).mine(&txns);
        assert!(err.is_err());
    }

    #[test]
    fn association_rules_metrics_and_pruning() {
        let rows: Vec<Vec<u32>> = vec![
            vec![0, 1, 2],
            vec![0, 1, 2],
            vec![0, 1],
            vec![0, 2],
            vec![1, 2],
            vec![0],
        ];
        let txns = Transactions::from_rows(rows).unwrap();
        let fi = FpGrowth::new().min_count(1).mine(&txns).unwrap();

        // Check reference values for 12 metrics.
        let m = rules::compute_metrics(0.3, 0.5, 0.4);
        assert!((m[0] - 0.5).abs() < 1e-12); // antecedent support
        assert!((m[1] - 0.4).abs() < 1e-12); // consequent support
        assert!((m[2] - 0.3).abs() < 1e-12); // support
        assert!((m[3] - 0.6).abs() < 1e-12); // confidence
        assert!((m[4] - 1.5).abs() < 1e-12); // lift
        assert!((m[5] - 1.0).abs() < 1e-12); // representativity
        assert!((m[6] - 0.1).abs() < 1e-12); // leverage
        assert!((m[7] - 1.5).abs() < 1e-12); // conviction
        assert!((m[8] - (0.1 / 0.15)).abs() < 1e-12); // zhangs_metric
        assert!((m[9] - (0.3 / 0.6)).abs() < 1e-12); // jaccard
        assert!((m[10] - (0.2 / 0.6)).abs() < 1e-12); // certainty
        assert!((m[11] - ((0.6 + 0.75) / 2.0)).abs() < 1e-12); // kulczynski

        // Confidence-pruned ap-genrules must produce the exact same set as lift=0 filtered by confidence.
        let pruned = AssociationRules::new()
            .metric("confidence")
            .min_threshold(0.5)
            .generate(&fi)
            .unwrap();
        let conf_idx = pruned.metric_index("confidence").unwrap();
        assert!(!pruned.is_empty());
        for r in pruned.iter() {
            assert!(r.metrics[conf_idx] >= 0.5 - 1e-12);
        }

        let exhaustive = AssociationRules::new()
            .metric("lift")
            .min_threshold(0.0)
            .generate(&fi)
            .unwrap();
        let pruned_set: BTreeSet<(Vec<u32>, Vec<u32>)> = pruned
            .iter()
            .map(|r| (r.antecedent.clone(), r.consequent.clone()))
            .collect();
        let expected_set: BTreeSet<(Vec<u32>, Vec<u32>)> = exhaustive
            .iter()
            .filter(|r| r.metrics[conf_idx] >= 0.5 - 1e-12)
            .map(|r| (r.antecedent.clone(), r.consequent.clone()))
            .collect();
        assert_eq!(pruned_set, expected_set);

        // Unsorted keys should still resolve correctly.
        let unsorted: Vec<(&[u32], f64)> = vec![(&[2, 1], 0.5), (&[1], 0.6), (&[2], 0.7)];
        let u_rules = AssociationRules::new()
            .metric("confidence")
            .min_threshold(0.5)
            .generate_from_slices(&unsorted)
            .unwrap();
        assert_eq!(u_rules.len(), 2);

        // support_only sets non-support metrics to NaN.
        let so = AssociationRules::new()
            .support_only(true)
            .min_threshold(0.4)
            .generate(&fi)
            .unwrap();
        let sup_idx = so.metric_index("support").unwrap();
        assert!(!so.is_empty());
        for r in so.iter() {
            assert!(r.metrics[sup_idx] >= 0.4);
            assert!(r.metrics[conf_idx].is_nan());
        }
    }

    #[test]
    fn streaming_miner_dedups_before_counting() {
        let mut miner = StreamingMiner::new(5, Some(16), Some(4));
        // Txn 10 repeats item 0 three times; it should only count once!
        miner.add_chunk(&[10, 10, 10, 20, 30], &[0, 0, 0, 1, 1]).unwrap();
        miner.add_chunk(&[20, 30, 40], &[2, 2, 2]).unwrap();

        // Support >= 0.5 (min_count = 2 out of 4 txns): item 0 has count 1 (dropped!).
        let fp = canonical_map(&miner.mine_fpgrowth(0.5, None).unwrap());
        assert!(!fp.contains_key(&vec![0]));
        assert_eq!(fp.get(&vec![1]), Some(&2));
        assert_eq!(fp.get(&vec![2]), Some(&3));
        assert_eq!(fp.get(&vec![1, 2]), Some(&2));

        assert_eq!(canonical_map(&miner.mine_eclat(0.5, None).unwrap()), fp);
        assert_eq!(canonical_map(&miner.mine_fin(0.5, None).unwrap()), fp);
        assert_eq!(canonical_map(&miner.mine_negfin(0.5, None).unwrap()), fp);
        let lcm = canonical_map(&miner.mine_lcm(0.5, None).unwrap());
        assert_eq!(lcm.get(&vec![2]), Some(&3));
        assert_eq!(lcm.get(&vec![1, 2]), Some(&2));
        assert!(!lcm.contains_key(&vec![1]));
    }

    #[test]
    fn prefixspan_sparse_ids() {
        let a = 1_000_000_000u32;
        let b = 2_000_000_000u32;
        let c = u32::MAX - 1;
        let s1 = [a, b, c];
        let s2 = [a, c, b];
        let s3 = [b, a, c];
        let seqs: [&[u32]; 3] = [&s1, &s2, &s3];

        let res = PrefixSpan::new(2).mine_slices(&seqs).unwrap();
        let map = canonical_map(&res);
        // Sequential order matters: [a, c] appears in all 3; [a, b] in s1, s2.
        assert_eq!(map.get(&vec![a]), Some(&3));
        assert_eq!(map.get(&vec![b]), Some(&3));
        assert_eq!(map.get(&vec![c]), Some(&3));

        let ordered: BTreeMap<Vec<u32>, u64> = res.iter().map(|(cnt, s)| (s.to_vec(), cnt)).collect();
        assert_eq!(ordered.get(&vec![a, c]), Some(&3));
        assert_eq!(ordered.get(&vec![a, b]), Some(&2));
        assert_eq!(ordered.get(&vec![b, c]), Some(&2));
    }

    #[test]
    fn efim_duplicate_items_and_exact_utilities() {
        // Transaction 0 has duplicate item 1 (util 2 + 3 = 5).
        let t0 = (&[0u32, 1, 1][..], &[4.0f64, 2.0, 3.0][..]);
        let t1 = (&[0u32, 2][..], &[6.0f64, 5.0][..]);
        let t2 = (&[1u32, 2][..], &[7.0f64, 8.0][..]);
        let txns = [t0, t1, t2];

        let res = Efim::new(10.0).mine(&txns).unwrap();
        let map: BTreeMap<Vec<u32>, f64> = res.iter().map(|(u, s)| (s.to_vec(), u)).collect();

        // Exact utilities:
        // {0} = 4 + 6 = 10
        // {1} = 5 + 7 = 12
        // {2} = 5 + 8 = 13
        // {0, 2} = 6 + 5 = 11
        // {1, 2} = 7 + 8 = 15
        // {0, 1} = 4 + 5 = 9 (< 10, excluded)
        assert!((map[&vec![0]] - 10.0).abs() < 1e-12);
        assert!((map[&vec![1]] - 12.0).abs() < 1e-12);
        assert!((map[&vec![2]] - 13.0).abs() < 1e-12);
        assert!((map[&vec![0, 2]] - 11.0).abs() < 1e-12);
        assert!((map[&vec![1, 2]] - 15.0).abs() < 1e-12);
        assert!(!map.contains_key(&vec![0, 1]));

        // Negative utility is rejected cleanly.
        let bad = [(&[0u32][..], &[-1.0f64][..])];
        assert!(Efim::new(1.0).mine(&bad).is_err());

        // Hupm alias works identically.
        let alias_res = Hupm::new(10.0).mine(&txns).unwrap();
        assert_eq!(alias_res.len(), res.len());
    }
}
