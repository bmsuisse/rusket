mod bitvec;
mod fpgrowth;
mod nodeset;

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::result::FrequentItemsets;
use crate::mining::{check_max_len, threshold_to_count};

pub(crate) use bitvec::{run_eclat, run_lcm, run_negfin};
pub(crate) use fpgrowth::run_fpgrowth;
pub(crate) use nodeset::run_fin;

pub(super) const SENTINEL: u32 = u32::MAX;

pub(super) fn tally_items(txns: &Transactions) -> Vec<u64> {
    let mut freq = vec![0u64; txns.n_items()];
    for row in txns.iter() {
        for &it in row {
            freq[it as usize] += 1;
        }
    }
    freq
}

pub(super) fn rank_frequent(counts: &[u64], min_count: u64, ascending: bool) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut kept: Vec<(u32, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(id, &c)| (c >= min_count).then_some((id as u32, c)))
        .collect();
    if kept.is_empty() {
        return None;
    }
    kept.sort_unstable_by(|a, b| {
        let ord = if ascending { a.1.cmp(&b.1) } else { b.1.cmp(&a.1) };
        ord.then_with(|| a.0.cmp(&b.0))
    });
    let mut to_local = vec![SENTINEL; counts.len()];
    let mut to_orig = Vec::with_capacity(kept.len());
    for (local, &(orig, _)) in kept.iter().enumerate() {
        to_local[orig as usize] = local as u32;
        to_orig.push(orig);
    }
    Some((to_local, to_orig))
}

macro_rules! impl_itemset_miner {
    ($name:ident, $csr_fn:ident, $core_fn:ident) => {
        #[derive(Debug, Clone)]
        pub struct $name {
            min_support: f64,
            min_count: Option<u64>,
            max_len: Option<usize>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            pub fn new() -> Self {
                Self {
                    min_support: 0.5,
                    min_count: None,
                    max_len: None,
                }
            }

            pub fn min_support(mut self, min_support: f64) -> Self {
                self.min_support = min_support;
                self.min_count = None;
                self
            }

            pub fn min_count(mut self, min_count: u64) -> Self {
                self.min_count = Some(min_count);
                self
            }

            pub fn max_len(mut self, max_len: Option<usize>) -> Self {
                self.max_len = max_len;
                self
            }

            pub fn mine(&self, txns: &Transactions) -> Result<FrequentItemsets> {
                check_max_len(self.max_len)?;
                let n_txns = txns.n_transactions();
                if n_txns == 0 || txns.n_items() == 0 {
                    return Ok(FrequentItemsets::empty(n_txns as u64));
                }
                let mc = threshold_to_count(n_txns, self.min_support, self.min_count)?;
                $core_fn(txns, mc, self.max_len)
            }

            pub fn mine_csr(&self, indptr: &[i32], indices: &[i32], n_items: usize) -> Result<FrequentItemsets> {
                let txns = Transactions::from_csr(indptr, indices, n_items)?;
                self.mine(&txns)
            }

            pub fn mine_dense(&self, data: &[u8], n_rows: usize, n_cols: usize) -> Result<FrequentItemsets> {
                let txns = Transactions::from_dense(data, n_rows, n_cols)?;
                self.mine(&txns)
            }
        }

        pub fn $csr_fn(
            indptr: &[i32],
            indices: &[i32],
            n_items: usize,
            min_count: u64,
            max_len: Option<usize>,
        ) -> Result<FrequentItemsets> {
            $name::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine_csr(indptr, indices, n_items)
        }
    };
}

impl_itemset_miner!(FpGrowth, mine_fpgrowth_csr, run_fpgrowth);
impl_itemset_miner!(Eclat, mine_eclat_csr, run_eclat);
impl_itemset_miner!(Fin, mine_fin_csr, run_fin);
impl_itemset_miner!(NegFin, mine_negfin_csr, run_negfin);
impl_itemset_miner!(Lcm, mine_lcm_csr, run_lcm);
