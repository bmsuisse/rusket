//! Pure-Rust Eclat frequent itemset mining using vertical bitsets.

use crate::data::Transactions;
use crate::error::Result;
use crate::mining::common::{
    BitSet, build_bitsets, count_items, filter_and_sort_items, resolve_min_count,
    transactions_from_csr, validate_max_len,
};
use crate::mining::result::FrequentItemsets;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

fn eclat_dfs(
    prefix: &[u32],
    active_items: &[(u32, u64, BitSet)],
    min_count: u64,
    max_len: Option<usize>,
    results: &mut Vec<(u64, Vec<u32>)>,
) {
    let new_len = prefix.len() + 1;
    let n_blocks = active_items.first().map_or(0, |(_, _, bs)| bs.blocks.len());
    let mut scratch = BitSet {
        blocks: vec![0u128; n_blocks],
    };

    for (i, (item_a, count, bs_a)) in active_items.iter().enumerate() {
        let count = *count;
        if count < min_count {
            continue;
        }
        if max_len.is_some_and(|ml| new_len > ml) {
            continue;
        }

        let mut iset = Vec::with_capacity(new_len);
        iset.extend_from_slice(prefix);
        iset.push(*item_a);
        results.push((count, iset.clone()));

        if max_len.is_none_or(|ml| new_len < ml) {
            let mut next_active = Vec::with_capacity(active_items.len() - i - 1);
            for (item_b, _, bs_b) in &active_items[i + 1..] {
                let c = bs_a.intersect_count_into(bs_b, &mut scratch, min_count);
                if c >= min_count {
                    let mut fresh = BitSet {
                        blocks: vec![0u128; n_blocks],
                    };
                    std::mem::swap(&mut scratch, &mut fresh);
                    next_active.push((*item_b, c, fresh));
                }
            }
            if !next_active.is_empty() {
                eclat_dfs(&iset, &next_active, min_count, max_len, results);
            }
        }
    }
}

fn expand_root_item(
    i: usize,
    active_items: &[(u32, u64, BitSet)],
    min_count: u64,
    max_len: Option<usize>,
) -> Vec<(u64, Vec<u32>)> {
    let (item_a, count, bs_a) = &active_items[i];
    let mut sub = Vec::new();
    if *count < min_count {
        return sub;
    }
    let iset = vec![*item_a];
    sub.push((*count, iset.clone()));

    if max_len.is_none_or(|ml| ml > 1) {
        let n_blocks = bs_a.blocks.len();
        let mut scratch = BitSet {
            blocks: vec![0u128; n_blocks],
        };
        let mut next_active = Vec::with_capacity(active_items.len() - i - 1);
        for (item_b, _, bs_b) in &active_items[i + 1..] {
            let c = bs_a.intersect_count_into(bs_b, &mut scratch, min_count);
            if c >= min_count {
                let mut fresh = BitSet {
                    blocks: vec![0u128; n_blocks],
                };
                std::mem::swap(&mut scratch, &mut fresh);
                next_active.push((*item_b, c, fresh));
            }
        }
        if !next_active.is_empty() {
            eclat_dfs(&iset, &next_active, min_count, max_len, &mut sub);
        }
    }
    sub
}

/// Eclat vertical-bitset frequent itemset miner.
#[derive(Debug, Clone)]
pub struct Eclat {
    min_support: f64,
    min_count: Option<u64>,
    max_len: Option<usize>,
}

impl Default for Eclat {
    fn default() -> Self {
        Self::new()
    }
}

impl Eclat {
    /// Create a new [`Eclat`] miner with default settings (`min_support = 0.5`).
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

    /// Limit the maximum length of mined itemsets.
    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Mine frequent itemsets from a validated [`Transactions`] database.
    pub fn mine(&self, txns: &Transactions) -> Result<FrequentItemsets> {
        validate_max_len(self.max_len)?;
        let n_rows = txns.n_transactions();
        if n_rows == 0 || txns.n_items() == 0 {
            return Ok(FrequentItemsets::empty(n_rows as u64));
        }
        let min_count = resolve_min_count(n_rows, self.min_support, self.min_count)?;
        mine_eclat_txns(txns, min_count, self.max_len)
    }

    /// Mine frequent itemsets from a binary CSR matrix (`indptr`, `indices`, `n_items`).
    pub fn mine_csr(
        &self,
        indptr: &[i32],
        indices: &[i32],
        n_items: usize,
    ) -> Result<FrequentItemsets> {
        let txns = transactions_from_csr(indptr, indices, n_items)?;
        self.mine(&txns)
    }

    /// Mine frequent itemsets from a row-major dense `u8` matrix.
    pub fn mine_dense(&self, data: &[u8], n_rows: usize, n_cols: usize) -> Result<FrequentItemsets> {
        let txns = Transactions::from_dense(data, n_rows, n_cols)?;
        self.mine(&txns)
    }
}

pub(crate) fn mine_eclat_txns(
    txns: &Transactions,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    let n_rows = txns.n_transactions() as u64;
    let item_counts = count_items(txns);
    // Ascending support order yields smaller vertical intersections earlier.
    let Some((global_to_local, original_items)) =
        filter_and_sort_items(&item_counts, min_count, true)
    else {
        return Ok(FrequentItemsets::empty(n_rows));
    };

    let bitsets = build_bitsets(txns, &global_to_local, original_items.len());
    let active_items: Vec<(u32, u64, BitSet)> = original_items
        .into_iter()
        .zip(bitsets)
        .map(|(item, bs)| {
            let c = bs.count_ones();
            (item, c, bs)
        })
        .collect();

    #[cfg(feature = "parallel")]
    let pairs: Vec<(u64, Vec<u32>)> = (0..active_items.len())
        .into_par_iter()
        .flat_map_iter(|i| expand_root_item(i, &active_items, min_count, max_len))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let pairs: Vec<(u64, Vec<u32>)> = (0..active_items.len())
        .flat_map(|i| expand_root_item(i, &active_items, min_count, max_len))
        .collect();

    Ok(FrequentItemsets::from_pairs(n_rows, pairs))
}

/// Mine frequent itemsets from validated CSR slices using Eclat.
pub fn mine_eclat_csr(
    indptr: &[i32],
    indices: &[i32],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    Eclat::new()
        .min_count(min_count)
        .max_len(max_len)
        .mine_csr(indptr, indices, n_items)
}
