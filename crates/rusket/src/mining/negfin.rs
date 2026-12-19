//! Pure-Rust NegFIN frequent itemset mining with Parent Equivalence Pruning (PEP).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::data::Transactions;
use crate::error::{Error, Result};
use crate::mining::common::{
    BitSet, build_bitsets, count_items, filter_and_sort_items, resolve_min_count,
    transactions_from_csr, validate_max_len,
};
use crate::mining::result::FrequentItemsets;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Safety ceiling for unbounded PEP power-set expansion (`2^64` is unmaterializable).
const MAX_UNBOUNDED_PROMOTED: usize = 64;

/// Cancellable combination emitter for PEP expansion.
fn for_each_combo_checked(
    items: &[u32],
    k: usize,
    buf: &mut Vec<u32>,
    aborted: &AtomicBool,
    emit: &mut impl FnMut(&[u32]),
) -> bool {
    if aborted.load(Ordering::Relaxed) {
        return false;
    }
    if k == 0 {
        emit(buf);
        return true;
    }
    if items.len() < k {
        return true;
    }
    for i in 0..=(items.len() - k) {
        buf.push(items[i]);
        let ok = for_each_combo_checked(&items[i + 1..], k - 1, buf, aborted, emit);
        buf.pop();
        if !ok {
            return false;
        }
    }
    true
}

/// Emit `base` combined with every subset of `promoted` whose total length is `<= max_len`.
fn emit_pep_combinations(
    base: &[u32],
    promoted: &[u32],
    count: u64,
    max_len: Option<usize>,
    aborted: &AtomicBool,
    out: &mut Vec<(u64, Vec<u32>)>,
) -> Result<()> {
    if aborted.load(Ordering::Relaxed) {
        return Ok(());
    }
    let base_len = base.len();
    if max_len.is_some_and(|ml| base_len > ml) {
        return Ok(());
    }
    let max_r = match max_len {
        Some(ml) => (ml - base_len).min(promoted.len()),
        None => {
            if promoted.len() >= MAX_UNBOUNDED_PROMOTED {
                aborted.store(true, Ordering::Relaxed);
                return Err(Error::CapacityExceeded(format!(
                    "NegFIN encountered {} equivalent (PEP) items with no max_len bound; \
                     set max_len to enumerate bounded combinations",
                    promoted.len()
                )));
            }
            promoted.len()
        }
    };

    out.push((count, base.to_vec()));
    if max_r == 0 {
        return Ok(());
    }

    let mut chosen = Vec::with_capacity(max_r);
    for r in 1..=max_r {
        chosen.clear();
        let ok = for_each_combo_checked(promoted, r, &mut chosen, aborted, &mut |subset| {
            let mut combo = Vec::with_capacity(base_len + subset.len());
            combo.extend_from_slice(base);
            combo.extend_from_slice(subset);
            out.push((count, combo));
        });
        if !ok {
            return Ok(());
        }
    }
    Ok(())
}

/// Evaluate PEP promoted items and non-equivalent extensions for `(item_a, count_a, bs_a)`.
#[allow(clippy::too_many_arguments)]
fn expand_pep_item(
    base_iset: &[u32],
    count_a: u64,
    bs_a: &BitSet,
    candidates: &[(u32, u64, BitSet)],
    min_count: u64,
    max_len: Option<usize>,
    aborted: &AtomicBool,
    results: &mut Vec<(u64, Vec<u32>)>,
) -> Result<()> {
    if aborted.load(Ordering::Relaxed) || count_a < min_count {
        return Ok(());
    }
    let n_blocks = bs_a.blocks.len();
    let mut scratch = BitSet {
        blocks: vec![0u128; n_blocks],
    };
    let mut promoted = Vec::new();
    let mut next_active = Vec::with_capacity(candidates.len());

    for (item_b, _, bs_b) in candidates {
        let count_ab = bs_a.intersect_count_into(bs_b, &mut scratch, min_count);
        if count_ab >= min_count {
            if count_ab == count_a {
                promoted.push(*item_b);
            } else {
                let mut fresh = BitSet {
                    blocks: vec![0u128; n_blocks],
                };
                std::mem::swap(&mut scratch, &mut fresh);
                next_active.push((*item_b, count_ab, fresh));
            }
        }
    }

    emit_pep_combinations(base_iset, &promoted, count_a, max_len, aborted, results)?;

    if max_len.is_none_or(|ml| base_iset.len() < ml) && !next_active.is_empty() {
        let mut sub_results = Vec::new();
        negfin_dfs(
            base_iset,
            &next_active,
            min_count,
            max_len,
            aborted,
            &mut sub_results,
        )?;
        if promoted.is_empty() {
            results.extend(sub_results);
        } else {
            for (c, s_iset) in sub_results {
                emit_pep_combinations(&s_iset, &promoted, c, max_len, aborted, results)?;
            }
        }
    }
    Ok(())
}

fn negfin_dfs(
    prefix: &[u32],
    active_items: &[(u32, u64, BitSet)],
    min_count: u64,
    max_len: Option<usize>,
    aborted: &AtomicBool,
    results: &mut Vec<(u64, Vec<u32>)>,
) -> Result<()> {
    let mut base_iset = Vec::with_capacity(prefix.len() + 1);
    for (i, (item_a, count_a, bs_a)) in active_items.iter().enumerate() {
        if aborted.load(Ordering::Relaxed) {
            return Ok(());
        }
        base_iset.clear();
        base_iset.extend_from_slice(prefix);
        base_iset.push(*item_a);
        expand_pep_item(
            &base_iset,
            *count_a,
            bs_a,
            &active_items[i + 1..],
            min_count,
            max_len,
            aborted,
            results,
        )?;
    }
    Ok(())
}

/// NegFIN frequent itemset miner using vertical bitsets and Parent Equivalence Pruning.
#[derive(Debug, Clone)]
pub struct NegFin {
    min_support: f64,
    min_count: Option<u64>,
    max_len: Option<usize>,
}

impl Default for NegFin {
    fn default() -> Self {
        Self::new()
    }
}

impl NegFin {
    /// Create a new [`NegFin`] miner with default settings (`min_support = 0.5`).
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
        mine_negfin_txns(txns, min_count, self.max_len)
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

pub(crate) fn mine_negfin_txns(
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
    let active_items: Vec<(u32, u64, BitSet)> = original_items
        .into_iter()
        .zip(bitsets)
        .map(|(item, bs)| {
            let c = bs.count_ones();
            (item, c, bs)
        })
        .collect();

    let aborted = AtomicBool::new(false);
    let mine_root = |i: usize| -> Result<Vec<(u64, Vec<u32>)>> {
        if aborted.load(Ordering::Relaxed) {
            return Ok(Vec::new());
        }
        let (item_a, count_a, bs_a) = &active_items[i];
        let mut sub = Vec::new();
        expand_pep_item(
            &[*item_a],
            *count_a,
            bs_a,
            &active_items[i + 1..],
            min_count,
            max_len,
            &aborted,
            &mut sub,
        )?;
        Ok(sub)
    };

    type ItemsetBatch = Vec<(u64, Vec<u32>)>;

    #[cfg(feature = "parallel")]
    let nested: Result<Vec<ItemsetBatch>> = (0..active_items.len())
        .into_par_iter()
        .map(mine_root)
        .collect();

    #[cfg(not(feature = "parallel"))]
    let nested: Result<Vec<ItemsetBatch>> = (0..active_items.len()).map(mine_root).collect();

    let mut pairs = Vec::new();
    for chunk in nested? {
        pairs.extend(chunk);
    }
    Ok(FrequentItemsets::from_pairs(n_rows, pairs))
}

/// Mine frequent itemsets from validated CSR slices using NegFIN.
pub fn mine_negfin_csr(
    indptr: &[i32],
    indices: &[i32],
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> Result<FrequentItemsets> {
    NegFin::new()
        .min_count(min_count)
        .max_len(max_len)
        .mine_csr(indptr, indices, n_items)
}
