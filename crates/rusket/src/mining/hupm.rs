use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::mining::check_max_len;
pub use crate::mining::result::UtilityItemsets;

type UtilityPosting = (usize, usize, f64);
type UtilityChild = (u32, f64, Vec<UtilityPosting>);

/// Reusable scratch buffers for EFIM projected database scanning.
struct EfimScratch {
    subtree: Vec<f64>,
    exact: Vec<f64>,
    slot_of: Vec<usize>,
    touched: Vec<u32>,
}

impl EfimScratch {
    fn new(n_dense: usize) -> Self {
        Self {
            subtree: vec![0.0; n_dense],
            exact: vec![0.0; n_dense],
            slot_of: vec![usize::MAX; n_dense],
            touched: Vec::new(),
        }
    }

    fn scan_pdb(&mut self, txns: &[Vec<(u32, f64)>], pdb: &[UtilityPosting], min_utility: f64) -> Vec<UtilityChild> {
        self.touched.clear();
        let mut child_pdbs: Vec<Vec<UtilityPosting>> = Vec::new();

        for &(tx_id, start, prefix_u) in pdb {
            let tx = &txns[tx_id];
            if start >= tx.len() {
                continue;
            }
            let mut suffix = 0.0f64;
            for (pos, &(item, u)) in tx.iter().enumerate().skip(start).rev() {
                suffix += u;
                let idx = item as usize;
                let slot = if self.slot_of[idx] == usize::MAX {
                    let s = child_pdbs.len();
                    self.slot_of[idx] = s;
                    self.touched.push(item);
                    child_pdbs.push(Vec::new());
                    s
                } else {
                    self.slot_of[idx]
                };
                self.subtree[idx] += prefix_u + suffix;
                self.exact[idx] += prefix_u + u;
                if pos + 1 < tx.len() {
                    child_pdbs[slot].push((tx_id, pos + 1, prefix_u + u));
                }
            }
        }

        let mut kept = Vec::new();
        for &item in &self.touched {
            let idx = item as usize;
            let su = self.subtree[idx];
            let eu = self.exact[idx];
            let slot = self.slot_of[idx];
            self.subtree[idx] = 0.0;
            self.exact[idx] = 0.0;
            self.slot_of[idx] = usize::MAX;
            if su >= min_utility {
                kept.push((item, eu, std::mem::take(&mut child_pdbs[slot])));
            }
        }
        kept.sort_unstable_by_key(|&(item, _, _)| item);
        kept
    }
}

fn efim_search(
    txns: &[Vec<(u32, f64)>],
    pdb: &[(usize, usize, f64)],
    min_utility: f64,
    max_len: Option<usize>,
    scratch: &mut EfimScratch,
    pat: &mut Vec<u32>,
    out: &mut Vec<(f64, Vec<u32>)>,
) {
    if max_len.is_some_and(|ml| pat.len() >= ml) {
        return;
    }
    let promising = scratch.scan_pdb(txns, pdb, min_utility);
    for (item, exact_u, child_pdb) in promising {
        pat.push(item);
        if exact_u >= min_utility {
            out.push((exact_u, pat.clone()));
        }
        if !child_pdb.is_empty() && max_len.is_none_or(|ml| pat.len() < ml) {
            efim_search(txns, &child_pdb, min_utility, max_len, scratch, pat, out);
        }
        pat.pop();
    }
}

#[derive(Debug, Clone)]
pub struct Efim {
    min_utility: f64,
    max_len: Option<usize>,
}

pub type Hupm = Efim;

impl Default for Efim {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl Efim {
    pub fn new(min_utility: f64) -> Self {
        Self {
            min_utility,
            max_len: None,
        }
    }

    pub fn min_utility(mut self, min_utility: f64) -> Self {
        self.min_utility = min_utility;
        self
    }

    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    pub fn mine(&self, transactions: &[(&[u32], &[f64])]) -> Result<UtilityItemsets> {
        if !self.min_utility.is_finite() || self.min_utility < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "min_utility must be finite and non-negative, got {}",
                self.min_utility
            )));
        }
        check_max_len(self.max_len)?;
        if transactions.is_empty() {
            return Ok(UtilityItemsets::empty());
        }

        let mut merged_txns: Vec<Vec<(u32, f64)>> = Vec::with_capacity(transactions.len());
        let mut twu: AHashMap<u32, f64> = AHashMap::new();
        let mut row_buf: Vec<(u32, f64)> = Vec::new();

        for (tid, &(items, utils)) in transactions.iter().enumerate() {
            if items.len() != utils.len() {
                return Err(Error::InvalidShape(format!(
                    "transaction {tid}: items len ({}) != utilities len ({})",
                    items.len(),
                    utils.len()
                )));
            }
            if items.is_empty() {
                continue;
            }
            row_buf.clear();
            for (&it, &u) in items.iter().zip(utils) {
                if !u.is_finite() {
                    return Err(Error::NumericalFailure(format!(
                        "transaction {tid}: non-finite utility {u}"
                    )));
                }
                if u < 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "transaction {tid}: negative utility {u} is not supported"
                    )));
                }
                row_buf.push((it, u));
            }
            row_buf.sort_unstable_by_key(|&(it, _)| it);

            // Collapse duplicate items in the same transaction by summing utility.
            let mut merged: Vec<(u32, f64)> = Vec::with_capacity(row_buf.len());
            let mut tx_total = 0.0f64;
            for &(it, u) in &row_buf {
                tx_total += u;
                if let Some(last) = merged.last_mut()
                    && last.0 == it
                {
                    last.1 += u;
                } else {
                    merged.push((it, u));
                }
            }
            for &(it, _) in &merged {
                *twu.entry(it).or_insert(0.0) += tx_total;
            }
            merged_txns.push(merged);
        }

        let mut kept: Vec<(u32, f64)> = twu.into_iter().filter(|&(_, v)| v >= self.min_utility).collect();
        if kept.is_empty() {
            return Ok(UtilityItemsets::empty());
        }
        kept.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut to_dense = AHashMap::with_capacity(kept.len());
        let mut to_orig = Vec::with_capacity(kept.len());
        for (dense, &(orig, _)) in kept.iter().enumerate() {
            to_dense.insert(orig, dense as u32);
            to_orig.push(orig);
        }
        let n_dense = to_orig.len();

        let mut revised: Vec<Vec<(u32, f64)>> = Vec::with_capacity(merged_txns.len());
        for tx in merged_txns {
            let mut filtered: Vec<(u32, f64)> = tx
                .into_iter()
                .filter_map(|(orig, u)| to_dense.get(&orig).map(|&d| (d, u)))
                .collect();
            if !filtered.is_empty() {
                filtered.sort_unstable_by_key(|&(d, _)| d);
                revised.push(filtered);
            }
        }

        let root_pdb: Vec<(usize, usize, f64)> = (0..revised.len()).map(|i| (i, 0, 0.0)).collect();
        let mut root_scratch = EfimScratch::new(n_dense);
        let secondary = root_scratch.scan_pdb(&revised, &root_pdb, self.min_utility);

        let mine_root = |(item, exact_u, child_pdb): &(u32, f64, Vec<(usize, usize, f64)>)| {
            let mut sub = Vec::new();
            let mut pat = vec![*item];
            if *exact_u >= self.min_utility {
                sub.push((*exact_u, pat.clone()));
            }
            if !child_pdb.is_empty() && self.max_len.is_none_or(|ml| ml > 1) {
                let mut scratch = EfimScratch::new(n_dense);
                efim_search(
                    &revised,
                    child_pdb,
                    self.min_utility,
                    self.max_len,
                    &mut scratch,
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

        for (_, pat) in &mut pairs {
            for x in pat.iter_mut() {
                *x = to_orig[*x as usize];
            }
            pat.sort_unstable();
        }
        Ok(UtilityItemsets::from_pairs(pairs))
    }
}
