use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::mining::check_max_len;
use crate::mining::result::FrequentItemsets;

type SeqPosting = (usize, usize);
type SeqChild = (u32, usize, Vec<SeqPosting>);

/// Reusable per-worker scratch buffers avoiding O(n_dense) allocations at each recursion level.
struct WorkerScratch {
    counts: Vec<usize>,
    seen_seq: Vec<usize>,
    slot_of: Vec<usize>,
    touched: Vec<u32>,
}

impl WorkerScratch {
    fn new(n_dense: usize) -> Self {
        Self {
            counts: vec![0; n_dense],
            seen_seq: vec![usize::MAX; n_dense],
            slot_of: vec![usize::MAX; n_dense],
            touched: Vec::new(),
        }
    }

    fn project(&mut self, seqs: &[&[u32]], pdb: &[SeqPosting], min_count: usize) -> Vec<SeqChild> {
        self.touched.clear();
        let mut child_pdbs: Vec<Vec<SeqPosting>> = Vec::new();

        for &(sid, start) in pdb {
            let seq = seqs[sid];
            for (rel, &item) in seq[start..].iter().enumerate() {
                let idx = item as usize;
                if self.seen_seq[idx] == sid {
                    continue;
                }
                self.seen_seq[idx] = sid;
                let slot = if self.slot_of[idx] == usize::MAX {
                    let s = child_pdbs.len();
                    self.slot_of[idx] = s;
                    self.touched.push(item);
                    child_pdbs.push(Vec::new());
                    s
                } else {
                    self.slot_of[idx]
                };
                self.counts[idx] += 1;
                let next_pos = start + rel + 1;
                if next_pos < seq.len() {
                    child_pdbs[slot].push((sid, next_pos));
                }
            }
        }

        let mut freq = Vec::new();
        for &item in &self.touched {
            let idx = item as usize;
            let cnt = self.counts[idx];
            let slot = self.slot_of[idx];
            self.counts[idx] = 0;
            self.seen_seq[idx] = usize::MAX;
            self.slot_of[idx] = usize::MAX;
            if cnt >= min_count {
                let c_pdb = std::mem::take(&mut child_pdbs[slot]);
                freq.push((item, cnt, c_pdb));
            }
        }
        freq.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        freq
    }
}

fn expand_prefix(
    seqs: &[&[u32]],
    pdb: &[(usize, usize)],
    min_count: usize,
    max_len: Option<usize>,
    scratch: &mut WorkerScratch,
    pattern: &mut Vec<u32>,
    out: &mut Vec<(u64, Vec<u32>)>,
) {
    if max_len.is_some_and(|ml| pattern.len() >= ml) {
        return;
    }
    let extensions = scratch.project(seqs, pdb, min_count);
    for (item, sup, child_pdb) in extensions {
        pattern.push(item);
        out.push((sup as u64, pattern.clone()));
        if !child_pdb.is_empty() && max_len.is_none_or(|ml| pattern.len() < ml) {
            expand_prefix(seqs, &child_pdb, min_count, max_len, scratch, pattern, out);
        }
        pattern.pop();
    }
}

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
    pub fn new(min_count: usize) -> Self {
        Self {
            min_count,
            max_len: None,
        }
    }

    pub fn min_count(mut self, min_count: usize) -> Self {
        self.min_count = min_count;
        self
    }

    pub fn max_len(mut self, max_len: Option<usize>) -> Self {
        self.max_len = max_len;
        self
    }

    pub fn mine_slices(&self, sequences: &[&[u32]]) -> Result<FrequentItemsets> {
        if self.min_count == 0 {
            return Err(Error::InvalidParameter("min_count must be at least 1".into()));
        }
        check_max_len(self.max_len)?;

        let n_seqs = sequences.len();
        if n_seqs == 0 {
            return Ok(FrequentItemsets::empty(0));
        }

        // Remap arbitrary item IDs to compact 0..n_dense indices.
        let mut to_dense = AHashMap::new();
        let mut to_orig = Vec::new();
        let mut flat = Vec::new();
        let mut offsets = Vec::with_capacity(n_seqs + 1);
        offsets.push(0usize);

        for &seq in sequences {
            for &raw in seq {
                let id = *to_dense.entry(raw).or_insert_with(|| {
                    let next = to_orig.len() as u32;
                    to_orig.push(raw);
                    next
                });
                flat.push(id);
            }
            offsets.push(flat.len());
        }

        let n_dense = to_orig.len();
        if n_dense == 0 {
            return Ok(FrequentItemsets::empty(n_seqs as u64));
        }

        let remapped: Vec<&[u32]> = offsets.windows(2).map(|w| &flat[w[0]..w[1]]).collect();
        let root_pdb: Vec<(usize, usize)> = (0..n_seqs)
            .filter(|&i| !remapped[i].is_empty())
            .map(|i| (i, 0))
            .collect();

        let mut root_scratch = WorkerScratch::new(n_dense);
        let root_exts = root_scratch.project(&remapped, &root_pdb, self.min_count);

        let mine_root = |(item, sup, child_pdb): &(u32, usize, Vec<(usize, usize)>)| {
            let mut sub = Vec::new();
            let mut pat = vec![*item];
            sub.push((*sup as u64, pat.clone()));
            if !child_pdb.is_empty() && self.max_len.is_none_or(|ml| ml > 1) {
                let mut scratch = WorkerScratch::new(n_dense);
                expand_prefix(
                    &remapped,
                    child_pdb,
                    self.min_count,
                    self.max_len,
                    &mut scratch,
                    &mut pat,
                    &mut sub,
                );
            }
            sub
        };

        #[cfg(feature = "parallel")]
        let pairs: Vec<(u64, Vec<u32>)> = root_exts.par_iter().flat_map_iter(mine_root).collect();

        #[cfg(not(feature = "parallel"))]
        let pairs: Vec<(u64, Vec<u32>)> = root_exts.iter().flat_map(mine_root).collect();

        let mut result = FrequentItemsets::from_pairs(n_seqs as u64, pairs);
        result.remap_items(&to_orig);
        Ok(result)
    }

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
        let slices: Vec<&[u32]> = indptr.windows(2).map(|w| &indices[w[0]..w[1]]).collect();
        self.mine_slices(&slices)
    }
}
