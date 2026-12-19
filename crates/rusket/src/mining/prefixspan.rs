//! Pure-Rust PrefixSpan sequential pattern mining with dense remapping and single-pass projection.

use ahash::AHashMap;

use crate::error::{Error, Result};
use crate::mining::common::validate_max_len;
use crate::mining::result::FrequentItemsets;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Single-pass projected database count and next-offset collector.
fn count_and_project(
    sequences: &[&[u32]],
    pdb: &[(usize, usize)],
    item_counts: &mut [usize],
    last_seen: &mut [usize],
    next_pdbs: &mut [Vec<(usize, usize)>],
    active: &mut Vec<u32>,
) {
    active.clear();
    for &(seq_id, start_idx) in pdb {
        let seq = sequences[seq_id];
        for (offset, &item) in seq[start_idx..].iter().enumerate() {
            let idx = item as usize;
            if last_seen[idx] != seq_id {
                last_seen[idx] = seq_id;
                if item_counts[idx] == 0 {
                    active.push(item);
                }
                item_counts[idx] += 1;
                let next_pos = start_idx + offset + 1;
                if next_pos < seq.len() {
                    next_pdbs[idx].push((seq_id, next_pos));
                }
            }
        }
    }
}

fn prefixspan_dfs(
    sequences: &[&[u32]],
    pdb: &[(usize, usize)],
    min_count: usize,
    max_len: Option<usize>,
    n_dense: usize,
    current_pattern: &mut Vec<u32>,
    results: &mut Vec<(u64, Vec<u32>)>,
) {
    if max_len.is_some_and(|ml| current_pattern.len() >= ml) {
        return;
    }

    let mut item_counts = vec![0usize; n_dense];
    let mut last_seen = vec![usize::MAX; n_dense];
    let mut next_pdbs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_dense];
    let mut active = Vec::new();

    count_and_project(
        sequences,
        pdb,
        &mut item_counts,
        &mut last_seen,
        &mut next_pdbs,
        &mut active,
    );

    let mut frequent: Vec<(u32, usize)> = active
        .iter()
        .copied()
        .filter_map(|item| {
            let c = item_counts[item as usize];
            (c >= min_count).then_some((item, c))
        })
        .collect();
    frequent.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (item, support) in frequent {
        current_pattern.push(item);
        results.push((support as u64, current_pattern.clone()));
        let child_pdb = &next_pdbs[item as usize];
        if !child_pdb.is_empty() && max_len.is_none_or(|ml| current_pattern.len() < ml) {
            prefixspan_dfs(
                sequences,
                child_pdb,
                min_count,
                max_len,
                n_dense,
                current_pattern,
                results,
            );
        }
        current_pattern.pop();
    }
}

/// PrefixSpan sequential pattern miner.
#[derive(Debug, Clone)]
pub struct PrefixSpan {
    min_count: usize,
    max_len: Option<usize>,
}

impl Default for PrefixSpan {
    fn default() -> Self {
        Self::new(1)
    }
}

impl PrefixSpan {
    /// Create a new [`PrefixSpan`] miner requiring patterns to appear in at least `min_count` sequences.
    pub fn new(min_count: usize) -> Self {
        Self {
            min_count,
            max_len: None,
        }
    }

    /// Set the minimum absolute sequence count (`>= 1`).
    pub fn min_count(mut self, min_count: usize) -> Self {
        self.min_count = min_count;
        self
    }

    /// Limit the maximum pattern length.
    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    /// Mine frequent sequential patterns from borrowed sequence slices.
    pub fn mine_slices(&self, sequences: &[&[u32]]) -> Result<FrequentItemsets> {
        if self.min_count == 0 {
            return Err(Error::InvalidParameter(
                "min_count must be at least 1".into(),
            ));
        }
        validate_max_len(self.max_len)?;

        let n_seqs = sequences.len();
        if n_seqs == 0 {
            return Ok(FrequentItemsets::empty(0));
        }

        // Dense item-ID remapping prevents OOM on sparse external item IDs.
        let mut dense_of_id: AHashMap<u32, u32> = AHashMap::new();
        let mut id_of_dense: Vec<u32> = Vec::new();
        let mut flat_items: Vec<u32> = Vec::new();
        let mut offsets: Vec<usize> = Vec::with_capacity(n_seqs + 1);
        offsets.push(0);

        for seq in sequences {
            for &raw in *seq {
                let next_id = id_of_dense.len() as u32;
                let dense = *dense_of_id.entry(raw).or_insert_with(|| {
                    id_of_dense.push(raw);
                    next_id
                });
                flat_items.push(dense);
            }
            offsets.push(flat_items.len());
        }

        let n_dense = id_of_dense.len();
        if n_dense == 0 {
            return Ok(FrequentItemsets::empty(n_seqs as u64));
        }

        let remapped: Vec<&[u32]> = offsets
            .windows(2)
            .map(|w| &flat_items[w[0]..w[1]])
            .collect();

        // Single-pass root projection.
        let mut root_counts = vec![0usize; n_dense];
        let mut last_seen = vec![usize::MAX; n_dense];
        let mut root_pdbs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_dense];
        let mut active = Vec::new();
        let root_pdb: Vec<(usize, usize)> = (0..n_seqs)
            .filter(|&i| !remapped[i].is_empty())
            .map(|i| (i, 0))
            .collect();

        count_and_project(
            &remapped,
            &root_pdb,
            &mut root_counts,
            &mut last_seen,
            &mut root_pdbs,
            &mut active,
        );

        let mut frequent_roots: Vec<(u32, usize)> = active
            .iter()
            .copied()
            .filter_map(|item| {
                let c = root_counts[item as usize];
                (c >= self.min_count).then_some((item, c))
            })
            .collect();
        frequent_roots.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mine_root = |&(item, support): &(u32, usize)| {
            let mut sub = Vec::new();
            let mut pat = vec![item];
            sub.push((support as u64, pat.clone()));
            let child_pdb = &root_pdbs[item as usize];
            if !child_pdb.is_empty() && self.max_len.is_none_or(|ml| ml > 1) {
                prefixspan_dfs(
                    &remapped,
                    child_pdb,
                    self.min_count,
                    self.max_len,
                    n_dense,
                    &mut pat,
                    &mut sub,
                );
            }
            sub
        };

        #[cfg(feature = "parallel")]
        let pairs: Vec<(u64, Vec<u32>)> = frequent_roots
            .par_iter()
            .flat_map_iter(mine_root)
            .collect();

        #[cfg(not(feature = "parallel"))]
        let pairs: Vec<(u64, Vec<u32>)> = frequent_roots.iter().flat_map(mine_root).collect();

        let mut result = FrequentItemsets::from_pairs(n_seqs as u64, pairs);
        result.remap_items(&id_of_dense);
        Ok(result)
    }

    /// Mine frequent sequential patterns from flat CSR slices (`indptr`, `indices`).
    pub fn mine_csr(&self, indptr: &[usize], indices: &[u32]) -> Result<FrequentItemsets> {
        if indptr.is_empty() {
            return Err(Error::InvalidSparseMatrix("indptr must not be empty".into()));
        }
        if indptr[0] != 0 {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr[0] must be 0, got {}",
                indptr[0]
            )));
        }
        let nnz = indices.len();
        for w in indptr.windows(2) {
            if w[1] < w[0] || w[1] > nnz {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indptr is not monotonic in [0, {nnz}]: got ({}, {})",
                    w[0], w[1]
                )));
            }
        }
        let sequences: Vec<&[u32]> = indptr.windows(2).map(|w| &indices[w[0]..w[1]]).collect();
        self.mine_slices(&sequences)
    }
}
