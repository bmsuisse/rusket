//! Shared internal utilities for frequent itemset mining algorithms.

use crate::data::Transactions;
use crate::error::{Error, Result};

/// Compact vertical bitset using `u128` blocks (128 transactions per word).
#[derive(Clone, Debug)]
pub(crate) struct BitSet {
    pub(crate) blocks: Vec<u128>,
}

impl BitSet {
    /// Allocate a zeroed bitset covering at least `num_bits` transactions.
    pub(crate) fn new(num_bits: usize) -> Self {
        Self {
            blocks: vec![0u128; num_bits.div_ceil(128)],
        }
    }

    /// Set bit `bit`.
    #[inline]
    pub(crate) fn set(&mut self, bit: usize) {
        self.blocks[bit / 128] |= 1u128 << (bit % 128);
    }

    /// Count the number of set bits.
    #[inline]
    pub(crate) fn count_ones(&self) -> u64 {
        self.blocks.iter().map(|b| b.count_ones() as u64).sum()
    }

    /// Return `true` if every set bit in `self` is also set in `other`.
    #[inline]
    pub(crate) fn is_subset_of(&self, other: &Self) -> bool {
        assert_eq!(self.blocks.len(), other.blocks.len());
        self.blocks
            .iter()
            .zip(other.blocks.iter())
            .all(|(&a, &b)| (a & !b) == 0)
    }

    /// Intersect `self` and `other` into `out`, returning `0` early if the
    /// remaining blocks cannot possibly reach `min_count`.
    #[inline]
    pub(crate) fn intersect_count_into(&self, other: &Self, out: &mut Self, min_count: u64) -> u64 {
        let n = self.blocks.len();
        assert_eq!(other.blocks.len(), n);
        assert_eq!(out.blocks.len(), n);

        const CHUNK: usize = 8;
        let mut count = 0u64;
        let mut i = 0usize;
        while i < n {
            let end = (i + CHUNK).min(n);
            let mut chunk_count = 0u64;
            for ((dst, &a), &b) in out.blocks[i..end]
                .iter_mut()
                .zip(&self.blocks[i..end])
                .zip(&other.blocks[i..end])
            {
                let v = a & b;
                *dst = v;
                chunk_count += v.count_ones() as u64;
            }
            count += chunk_count;
            let remaining_max = ((n - end) * 128) as u64;
            if count + remaining_max < min_count {
                return 0;
            }
            i = end;
        }
        count
    }
}

/// Convert a relative `min_support` in `(0.0, 1.0]` into an integer minimum count.
pub(crate) fn resolve_min_count(n_transactions: usize, min_support: f64, min_count: Option<u64>) -> Result<u64> {
    if let Some(mc) = min_count {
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
    let mut cand = (min_support * n_transactions as f64).ceil() as u64;
    while cand > 1 && ((cand - 1) as f64 / n_transactions as f64) >= min_support {
        cand -= 1;
    }
    Ok(cand.max(1))
}

/// Validate `max_len` parameter when supplied.
pub(crate) fn validate_max_len(max_len: Option<usize>) -> Result<()> {
    if let Some(0) = max_len {
        return Err(Error::InvalidParameter("max_len must be >= 1 when specified".into()));
    }
    Ok(())
}

/// Count per-item frequencies across deduplicated [`Transactions`].
pub(crate) fn count_items(txns: &Transactions) -> Vec<u64> {
    let mut counts = vec![0u64; txns.n_items()];
    for row in txns.iter() {
        for &item in row {
            counts[item as usize] += 1;
        }
    }
    counts
}

/// Filter and sort frequent items.
///
/// When `ascending` is `true`, items are sorted by ascending support (preferred for Eclat/NegFIN/LCM).
/// When `ascending` is `false`, items are sorted by descending support (preferred for FP-Growth/FIN).
///
/// Returns `(global_to_local, original_items)`.
pub(crate) fn filter_and_sort_items(
    item_counts: &[u64],
    min_count: u64,
    ascending: bool,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut frequent: Vec<(u32, u64)> = item_counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c >= min_count)
        .map(|(col, &c)| (col as u32, c))
        .collect();
    if frequent.is_empty() {
        return None;
    }
    if ascending {
        frequent.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    } else {
        frequent.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    let mut global_to_local = vec![u32::MAX; item_counts.len()];
    let mut original_items = Vec::with_capacity(frequent.len());
    for (local_id, &(col, _)) in frequent.iter().enumerate() {
        global_to_local[col as usize] = local_id as u32;
        original_items.push(col);
    }
    Some((global_to_local, original_items))
}

/// Build vertical [`BitSet`]s for all frequent items from deduplicated [`Transactions`].
pub(crate) fn build_bitsets(txns: &Transactions, global_to_local: &[u32], frequent_len: usize) -> Vec<BitSet> {
    let n_rows = txns.n_transactions();
    let mut bitsets = vec![BitSet::new(n_rows); frequent_len];
    for (r, row) in txns.iter().enumerate() {
        for &col in row {
            let local_id = global_to_local[col as usize];
            if local_id != u32::MAX {
                bitsets[local_id as usize].set(r);
            }
        }
    }
    bitsets
}

/// Construct validated [`Transactions`] from an `i32` CSR slice triple.
pub(crate) fn transactions_from_csr(indptr: &[i32], indices: &[i32], n_items: usize) -> Result<Transactions> {
    Transactions::from_csr(indptr, indices, n_items)
}
