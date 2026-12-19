//! Pure-Rust LCM (Linear time Closed itemset Miner) using Prefix-Preserving Closure.

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::common::{
    BitSet, build_bitsets, count_items, filter_and_sort_items, resolve_min_count,
    transactions_from_csr, validate_max_len,
};
use crate::mining::result::FrequentItemsets;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[allow(clippy::too_many_arguments)]
fn lcm_dfs(
    prefix: &[u32],
    prefix_bs: &BitSet,
    tail_idx: usize,
    active_items: &[(u32, BitSet)],
    min_count: u64,
    max_len: Option<usize>,
    global_to_local: &[u32],
    results: &mut Vec<(u64, Vec<u32>)>,
) {
    let n_blocks = prefix_bs.blocks.len();
    let mut scratch = BitSet {
        blocks: vec![0u128; n_blocks],
    };

    let mut in_prefix = vec![false; active_items.len()];
    for &item in prefix {
        let local = global_to_local[item as usize];
        if local != u32::MAX {
            in_prefix[local as usize] = true;
        }
    }

    for i in (tail_idx + 1)..active_items.len() {
        // Never re-add an item that is already in the closed prefix.
        if in_prefix[i] {
            continue;
        }
        let (item_i, bs_i) = &active_items[i];
        let c = prefix_bs.intersect_count_into(bs_i, &mut scratch, min_count);
        if c < min_count {
            continue;
        }

        let mut t_new = BitSet {
            blocks: vec![0u128; n_blocks],
        };
        std::mem::swap(&mut scratch, &mut t_new);

        // Prefix-Preserving Closure (PPC) check: prune if any j < i outside
        // the prefix covers all transactions in t_new.
        let mut is_ppc = true;
        for (j, (_, bs_j)) in active_items.iter().enumerate().take(i) {
            if !in_prefix[j] && t_new.is_subset_of(bs_j) {
                is_ppc = false;
                break;
            }
        }
        if !is_ppc {
            continue;
        }

        let mut closure = Vec::with_capacity(prefix.len() + 1);
        closure.extend_from_slice(prefix);
        closure.push(*item_i);

        for (k, (item_k, bs_k)) in active_items.iter().enumerate().skip(i + 1) {
            if !in_prefix[k] && t_new.is_subset_of(bs_k) {
                closure.push(*item_k);
            }
        }
        closure.sort_unstable();

        if max_len.is_none_or(|ml| closure.len() <= ml) {
            results.push((c, closure.clone()));
            if max_len.is_none_or(|ml| closure.len() < ml) {
                lcm_dfs(
                    &closure,
                    &t_new,
                    i,
                    active_items,
                    min_count,
                    max_len,
                    global_to_local,
                    results,
                );
            }
        }
    }
}

/// LCM closed frequent itemset miner.
#[derive(Debug, Clone)]
pub struct Lcm {
    min_support: f64,
    min_count: Option<u64>,
    max_len: Option<usize>,
}

impl Default for Lcm {
    fn default() -> Self {
        Self::new()
    }
}

impl Lcm {
    /// Create a new [`Lcm`] miner with default settings (`min_support = 0.5`).
    pub fn new() -> Self {
        Self {
            min_support: 0.5,
            min_count: None,
            max_len: None,
        }
    }

    /// Set the minimum relative support threshold in `(0.0, 1.0]`.
    pub fn min_support(mut self, min_support: f64) -> Self {
        self.min_support = min_support;
        self.min_count = None;
        self
    }

    /// Set the minimum absolute support count (`>= 1`).
    pub fn min_count(mut self, min_count: u64) -> Self {
        self.min_count = Some(min_count);
        self
    }

    /// Limit the maximum length of mined closed itemsets.
    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Mine closed frequent itemsets from a validated [`Transactions`] database.
    pub fn mine(&self, txns: &Transactions) -> Result<FrequentItemsets> {
        validate_max_len(self.max_len)?;
        let n_rows = txns.n_transactions();
        if n_rows == 0 || txns.n_items() == 0 {
            return Ok(FrequentItemsets::empty(n_rows as u64));
        }
        let min_count = resolve_min_count(n_rows, self.min_support, self.min_count)?;
        mine_lcm_txns(txns, min_count, self.max_len)
    }

    /// Mine closed frequent itemsets from a binary CSR matrix (`indptr`, `indices`, `n_items`).
    pub fn mine_csr(
        &self,
        indptr: &[i32],
        indices: &[i32],
        n_items: usize,
    ) -> Result<FrequentItemsets> {
        let txns = transactions_from_csr(indptr, indices, n_items)?;
        self.mine(&txns)
    }

    /// Mine closed frequent itemsets from a row-major dense `u8` matrix.
    pub fn mine_dense(&self, data: &[u8], n_rows: usize, n_cols: usize) -> Result<FrequentItemsets> {
        let txns = Transactions::from_dense(data, n_rows, n_cols)?;
        self.mine(&txns)
    }
}

pub(crate) fn mine_lcm_txns(
    txns: &Transactions,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    let n_rows = txns.n_transactions() as u64;
    let item_counts = count_items(txns);
    let Some((global_to_local, original_items)) =
        filter_and_sort_items(&item_counts, min_count, true)
    else {
        return Ok(FrequentItemsets::empty(n_rows));
    };

    let bitsets = build_bitsets(txns, &global_to_local, original_items.len());
    let active_items: Vec<(u32, BitSet)> = original_items.into_iter().zip(bitsets).collect();

    let mine_root = |i: usize| {
        let mut sub = Vec::new();
        let (item_i, bs_i) = &active_items[i];
        let c = bs_i.count_ones();
        if c < min_count {
            return sub;
        }
        let mut is_ppc = true;
        for (_, bs_j) in active_items.iter().take(i) {
            if bs_i.is_subset_of(bs_j) {
                is_ppc = false;
                break;
            }
        }
        if !is_ppc {
            return sub;
        }
        let mut closure = vec![*item_i];
        for (item_k, bs_k) in active_items.iter().skip(i + 1) {
            if bs_i.is_subset_of(bs_k) {
                closure.push(*item_k);
            }
        }
        closure.sort_unstable();
        if max_len.is_none_or(|ml| closure.len() <= ml) {
            sub.push((c, closure.clone()));
            if max_len.is_none_or(|ml| closure.len() < ml) {
                lcm_dfs(
                    &closure,
                    bs_i,
                    i,
                    &active_items,
                    min_count,
                    max_len,
                    &global_to_local,
                    &mut sub,
                );
            }
        }
        sub
    };

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..active_items.len())
        .into_par_iter()
        .flat_map_iter(mine_root)
        .collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..active_items.len()).flat_map(mine_root).collect();

    Ok(FrequentItemsets::from_pairs(n_rows, pairs))
}

/// Mine closed frequent itemsets from validated CSR slices using LCM.
pub fn mine_lcm_csr(
    indptr: &[i32],
    indices: &[i32],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    Lcm::new()
        .min_count(min_count)
        .max_len(max_len)
        .mine_csr(indptr, indices, n_items)
}
