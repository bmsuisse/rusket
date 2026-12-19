//! Pure-Rust EFIM-style High-Utility Itemset Mining (HUPM).
//!
//! Improvements over the legacy naive HUPM implementation:
//! - Merges duplicate items inside each transaction (summing utilities).
//! - Validates non-negative, finite utilities.
//! - Orders items by ascending Transaction-Weighted Utility (TWU).
//! - Uses tight reverse-suffix **sub-tree utility** upper bounds for pruning.
//! - Uses `f64` accumulation throughout and optional Rayon root parallelism.

use ahash::AHashMap;

use crate::error::{Error, Result};
use crate::mining::common::validate_max_len;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// High-utility itemsets stored in flat CSR layout.
#[derive(Debug, Clone, PartialEq)]
pub struct UtilityItemsets {
    /// Total utility of each discovered high-utility itemset.
    pub utilities: Vec<f64>,
    /// Flat CSR offsets into `items` (length `utilities.len() + 1`, starting at `0`).
    pub offsets: Vec<u64>,
    /// Concatenated item IDs for all discovered itemsets.
    pub items: Vec<u32>,
}

impl UtilityItemsets {
    /// Construct an empty [`UtilityItemsets`] container.
    pub fn empty() -> Self {
        Self {
            utilities: Vec::new(),
            offsets: vec![0],
            items: Vec::new(),
        }
    }

    pub(crate) fn from_pairs(pairs: Vec<(f64, Vec<u32>)>) -> Self {
        let mut utilities = Vec::with_capacity(pairs.len());
        let mut offsets = Vec::with_capacity(pairs.len() + 1);
        let total_items: usize = pairs.iter().map(|(_, v)| v.len()).sum();
        let mut items = Vec::with_capacity(total_items);
        offsets.push(0);
        for (util, iset) in pairs {
            utilities.push(util);
            items.extend_from_slice(&iset);
            offsets.push(items.len() as u64);
        }
        Self {
            utilities,
            offsets,
            items,
        }
    }

    /// Number of discovered high-utility itemsets.
    #[inline]
    pub fn len(&self) -> usize {
        self.utilities.len()
    }

    /// Returns `true` if no high-utility itemsets were discovered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.utilities.is_empty()
    }

    /// Iterate over `(utility, &[u32])` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (f64, &[u32])> + '_ {
        self.utilities.iter().enumerate().map(|(i, &u)| {
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            (u, &self.items[start..end])
        })
    }

    /// Materialize results as owned `(utility, Vec<u32>)` pairs.
    pub fn to_itemsets(&self) -> Vec<(f64, Vec<u32>)> {
        self.iter().map(|(u, s)| (u, s.to_vec())).collect()
    }
}

/// EFIM-style high-utility itemset miner.
#[derive(Debug, Clone)]
pub struct Efim {
    min_utility: f64,
    max_len: Option<usize>,
}

/// Alias preserving the traditional `Hupm` name.
pub type Hupm = Efim;

impl Default for Efim {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl Efim {
    /// Create a new [`Efim`] miner with the given minimum utility threshold.
    pub fn new(min_utility: f64) -> Self {
        Self {
            min_utility,
            max_len: None,
        }
    }

    /// Set the minimum utility threshold (`>= 0.0`, finite).
    pub fn min_utility(mut self, min_utility: f64) -> Self {
        self.min_utility = min_utility;
        self
    }

    /// Limit the maximum length of mined high-utility itemsets.
    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Mine high-utility itemsets from parallel slices of `(item_ids, item_utilities)` per transaction.
    pub fn mine(&self, transactions: &[(&[u32], &[f64])]) -> Result<UtilityItemsets> {
        if !self.min_utility.is_finite() || self.min_utility < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "min_utility must be finite and non-negative, got {}",
                self.min_utility
            )));
        }
        validate_max_len(self.max_len)?;
        if transactions.is_empty() {
            return Ok(UtilityItemsets::empty());
        }

        // Step 1: Validate, merge duplicate items within each transaction, and compute TWU.
        let mut merged_txns: Vec<Vec<(u32, f64)>> = Vec::with_capacity(transactions.len());
        let mut global_twu: AHashMap<u32, f64> = AHashMap::new();
        let mut scratch: Vec<(u32, f64)> = Vec::new();

        for (tx_idx, &(items, utils)) in transactions.iter().enumerate() {
            if items.len() != utils.len() {
                return Err(Error::InvalidShape(format!(
                    "transaction {tx_idx}: items length ({}) != utilities length ({})",
                    items.len(),
                    utils.len()
                )));
            }
            if items.is_empty() {
                continue;
            }
            scratch.clear();
            for (&item, &u) in items.iter().zip(utils.iter()) {
                if !u.is_finite() {
                    return Err(Error::NumericalFailure(format!(
                        "transaction {tx_idx}: non-finite utility {u}"
                    )));
                }
                if u < 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "transaction {tx_idx}: negative utility {u} is not supported"
                    )));
                }
                scratch.push((item, u));
            }
            scratch.sort_unstable_by_key(|&(item, _)| item);

            // Merge duplicate items by summing utilities.
            let mut merged = Vec::with_capacity(scratch.len());
            let (mut cur_item, mut cur_u) = scratch[0];
            let mut tu = cur_u;
            for &(item, u) in &scratch[1..] {
                tu += u;
                if item == cur_item {
                    cur_u += u;
                } else {
                    if cur_u > 0.0 {
                        merged.push((cur_item, cur_u));
                    }
                    cur_item = item;
                    cur_u = u;
                }
            }
            if cur_u > 0.0 {
                merged.push((cur_item, cur_u));
            }
            if merged.is_empty() {
                continue;
            }
            for &(item, _) in &merged {
                *global_twu.entry(item).or_insert(0.0) += tu;
            }
            merged_txns.push(merged);
        }

        // Step 2: Retain promising items (TWU >= min_utility) ordered by ascending TWU.
        let mut promising: Vec<(u32, f64)> = global_twu
            .into_iter()
            .filter(|&(_, twu)| twu >= self.min_utility)
            .collect();
        if promising.is_empty() {
            return Ok(UtilityItemsets::empty());
        }
        promising.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut remap: AHashMap<u32, u32> = AHashMap::with_capacity(promising.len());
        let mut inv_remap: Vec<u32> = Vec::with_capacity(promising.len());
        for (dense, &(orig, _)) in promising.iter().enumerate() {
            remap.insert(orig, dense as u32);
            inv_remap.push(orig);
        }
        let n_dense = inv_remap.len();

        // Step 3: Rebuild transactions in ascending-TWU dense order.
        let mut revised: Vec<Vec<(u32, f64)>> = Vec::with_capacity(merged_txns.len());
        for tx in merged_txns {
            let mut rtx: Vec<(u32, f64)> = tx
                .into_iter()
                .filter_map(|(orig, u)| remap.get(&orig).map(|&d| (d, u)))
                .collect();
            if rtx.is_empty() {
                continue;
            }
            rtx.sort_unstable_by_key(|&(d, _)| d);
            revised.push(rtx);
        }

        // Compute root-level sub-tree utilities and initial projected entries.
        let mut root_exact = vec![0.0f64; n_dense];
        let mut root_subtree = vec![0.0f64; n_dense];
        let mut root_pdbs: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_dense];

        for (tx_idx, tx) in revised.iter().enumerate() {
            // Reverse suffix sum gives the exact remaining utility from position `j` onward.
            let mut suffix = 0.0f64;
            for (j, &(item, u)) in tx.iter().enumerate().rev() {
                suffix += u;
                let idx = item as usize;
                root_exact[idx] += u;
                root_subtree[idx] += suffix;
                root_pdbs[idx].push((tx_idx, j + 1, u));
            }
        }

        let secondary: Vec<u32> = (0..n_dense as u32)
            .filter(|&d| root_subtree[d as usize] >= self.min_utility)
            .collect();

        let mine_root = |&d: &u32| {
            let mut sub = Vec::new();
            let exact_u = root_exact[d as usize];
            let mut pat = vec![d];
            if exact_u >= self.min_utility {
                sub.push((exact_u, pat.clone()));
            }
            if self.max_len.is_none_or(|ml| ml > 1) && !root_pdbs[d as usize].is_empty() {
                efim_dfs(
                    &revised,
                    &root_pdbs[d as usize],
                    self.min_utility,
                    self.max_len,
                    n_dense,
                    &mut pat,
                    &mut sub,
                );
            }
            sub
        };

        #[cfg(feature = "parallel")]
        let mut pairs: Vec<(f64, Vec<u32>)> = secondary.par_iter().flat_map_iter(mine_root).collect();

        #[cfg(not(feature = "parallel"))]
        let mut pairs: Vec<(f64, Vec<u32>)> = secondary.iter().flat_map(mine_root).collect();

        // Map dense IDs back to caller item IDs and sort canonically.
        for (_, pat) in &mut pairs {
            for item in pat.iter_mut() {
                *item = inv_remap[*item as usize];
            }
            pat.sort_unstable();
        }

        Ok(UtilityItemsets::from_pairs(pairs))
    }
}

fn efim_dfs(
    transactions: &[Vec<(u32, f64)>],
    pdb: &[(usize, usize, f64)],
    min_utility: f64,
    max_len: Option<usize>,
    n_dense: usize,
    current_pattern: &mut Vec<u32>,
    results: &mut Vec<(f64, Vec<u32>)>,
) {
    if max_len.is_some_and(|ml| current_pattern.len() >= ml) {
        return;
    }

    let mut subtree = vec![0.0f64; n_dense];
    let mut exact = vec![0.0f64; n_dense];
    let mut seen = vec![false; n_dense];
    let mut touched: Vec<u32> = Vec::new();
    let mut next_pdbs: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_dense];

    for &(tx_idx, start_pos, prefix_util) in pdb {
        let tx = &transactions[tx_idx];
        if start_pos >= tx.len() {
            continue;
        }
        // Tight reverse-suffix sub-tree utility upper bound:
        // su(alpha, z) = sum_{T containing alpha U {z}} (u(alpha, T) + sum_{y >= z in T} u(y, T))
        let mut suffix = 0.0f64;
        for (j, &(item, u)) in tx.iter().enumerate().skip(start_pos).rev() {
            suffix += u;
            let idx = item as usize;
            if !seen[idx] {
                seen[idx] = true;
                touched.push(item);
            }
            subtree[idx] += prefix_util + suffix;
            exact[idx] += prefix_util + u;
            if j + 1 < tx.len() {
                next_pdbs[idx].push((tx_idx, j + 1, prefix_util + u));
            }
        }
    }

    let mut promising: Vec<(u32, f64)> = touched
        .iter()
        .copied()
        .filter_map(|item| {
            let idx = item as usize;
            (subtree[idx] >= min_utility).then_some((item, exact[idx]))
        })
        .collect();
    promising.sort_unstable_by_key(|&(item, _)| item);

    for (item, exact_u) in promising {
        current_pattern.push(item);
        if exact_u >= min_utility {
            results.push((exact_u, current_pattern.clone()));
        }
        let child_pdb = &next_pdbs[item as usize];
        if !child_pdb.is_empty() && max_len.is_none_or(|ml| current_pattern.len() < ml) {
            efim_dfs(
                transactions,
                child_pdb,
                min_utility,
                max_len,
                n_dense,
                current_pattern,
                results,
            );
        }
        current_pattern.pop();
    }
}
