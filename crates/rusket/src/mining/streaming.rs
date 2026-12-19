//! Streaming transaction accumulator for out-of-batch frequent itemset mining.

use ahash::AHashMap;

use crate::data::Transactions;
use crate::error::{Error, Result};
use crate::mining::common::{resolve_min_count, validate_max_len};
use crate::mining::eclat::mine_eclat_txns;
use crate::mining::fin::mine_fin_txns;
use crate::mining::fpgrowth::mine_fpgrowth_txns;
use crate::mining::lcm::mine_lcm_txns;
use crate::mining::negfin::mine_negfin_txns;
use crate::mining::result::FrequentItemsets;

/// Mining algorithm backend used by [`StreamingMiner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Algorithm {
    FpGrowth,
    Eclat,
    Fin,
    NegFin,
    Lcm,
}

/// Pure-Rust streaming transaction collector supporting chunked ingestion.
///
/// Transactions are grouped by arbitrary `i64` transaction IDs, deduplicated
/// internally before frequency counting, and dispatched to any of the core
/// frequent/closed itemset mining algorithms.
#[derive(Debug, Clone)]
pub struct StreamingMiner {
    txns: AHashMap<i64, Vec<u32>>,
    n_rows: usize,
    n_items: usize,
    max_ram_bytes: Option<usize>,
}

impl StreamingMiner {
    /// Create a new [`StreamingMiner`] for item IDs in `0..n_items`.
    pub fn new(
        n_items: usize,
        max_ram_mb: Option<usize>,
        hint_n_transactions: Option<usize>,
    ) -> Self {
        let max_ram_bytes = max_ram_mb.map(|mb| mb.saturating_mul(1024 * 1024));
        let txns = match hint_n_transactions {
            Some(n) => AHashMap::with_capacity(n),
            None => AHashMap::new(),
        };
        Self {
            txns,
            n_rows: 0,
            n_items,
            max_ram_bytes,
        }
    }

    /// Ingest a chunk of `(txn_id, item_id)` interaction pairs.
    ///
    /// Out-of-range item IDs (`< 0` or `>= n_items`) are ignored.
    pub fn add_chunk(&mut self, txn_ids: &[i64], item_ids: &[i32]) -> Result<()> {
        if txn_ids.len() != item_ids.len() {
            return Err(Error::InvalidShape(format!(
                "txn_ids length ({}) must match item_ids length ({})",
                txn_ids.len(),
                item_ids.len()
            )));
        }
        self.n_rows += txn_ids.len();
        let n = self.n_items;
        for (&t, &i) in txn_ids.iter().zip(item_ids.iter()) {
            if i >= 0 && (i as usize) < n {
                self.txns.entry(t).or_default().push(i as u32);
            }
        }
        Ok(())
    }

    /// Total number of ingested `(txn_id, item_id)` events (including duplicates).
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Configured item catalog size.
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Number of distinct transaction IDs currently stored.
    #[inline]
    pub fn n_transactions(&self) -> usize {
        self.txns.len()
    }

    /// Optional configured soft RAM limit in megabytes.
    #[inline]
    pub fn max_ram_mb(&self) -> Option<usize> {
        self.max_ram_bytes.map(|b| b / (1024 * 1024))
    }

    /// Clear all buffered transactions and release spare hash-map capacity.
    pub fn reset(&mut self) {
        self.txns.clear();
        self.txns.shrink_to_fit();
        self.n_rows = 0;
    }

    /// Mine frequent itemsets using FP-Growth.
    pub fn mine_fpgrowth(
        &self,
        min_support: f64,
        max_len: Option<usize>,
    ) -> Result<FrequentItemsets> {
        self.mine_with(Algorithm::FpGrowth, min_support, max_len)
    }

    /// Mine frequent itemsets using Eclat.
    pub fn mine_eclat(
        &self,
        min_support: f64,
        max_len: Option<usize>,
    ) -> Result<FrequentItemsets> {
        self.mine_with(Algorithm::Eclat, min_support, max_len)
    }

    /// Mine frequent itemsets using FIN.
    pub fn mine_fin(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.mine_with(Algorithm::Fin, min_support, max_len)
    }

    /// Mine frequent itemsets using NegFIN.
    pub fn mine_negfin(
        &self,
        min_support: f64,
        max_len: Option<usize>,
    ) -> Result<FrequentItemsets> {
        self.mine_with(Algorithm::NegFin, min_support, max_len)
    }

    /// Mine closed frequent itemsets using LCM.
    pub fn mine_lcm(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.mine_with(Algorithm::Lcm, min_support, max_len)
    }

    /// Build a filtered, deduplicated CSR layout using `i64` row pointers (no `i32` overflow).
    pub fn build_csr_filtered(&self, min_count: u64) -> (Vec<i64>, Vec<u32>, usize, Vec<u32>) {
        if self.txns.is_empty() {
            return (vec![0i64], Vec::new(), 0, Vec::new());
        }

        // Deduplicate each transaction BEFORE counting item frequencies.
        let mut item_freq = vec![0u64; self.n_items];
        let mut dedup_buf = Vec::new();
        let mut entries: Vec<(i64, Vec<u32>)> = Vec::with_capacity(self.txns.len());
        for (&tid, items) in &self.txns {
            dedup_buf.clear();
            dedup_buf.extend_from_slice(items);
            dedup_buf.sort_unstable();
            dedup_buf.dedup();
            for &item in &dedup_buf {
                item_freq[item as usize] += 1;
            }
            entries.push((tid, dedup_buf.clone()));
        }

        let mut freq_items: Vec<(u64, u32)> = item_freq
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f >= min_count)
            .map(|(id, &f)| (f, id as u32))
            .collect();
        if freq_items.is_empty() {
            return (vec![0i64], Vec::new(), 0, Vec::new());
        }
        freq_items.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut remap = vec![u32::MAX; self.n_items];
        let mut inv_remap = Vec::with_capacity(freq_items.len());
        for (new_id, &(_, orig_id)) in freq_items.iter().enumerate() {
            remap[orig_id as usize] = new_id as u32;
            inv_remap.push(orig_id);
        }

        entries.sort_unstable_by_key(|(tid, _)| *tid);

        let n_txn = entries.len();
        let mut indptr = Vec::with_capacity(n_txn + 1);
        let mut indices = Vec::new();
        indptr.push(0i64);

        for (_, items) in &entries {
            for &item in items {
                let r = remap[item as usize];
                if r != u32::MAX {
                    indices.push(r);
                }
            }
            indptr.push(indices.len() as i64);
        }

        (indptr, indices, n_txn, inv_remap)
    }

    fn mine_with(
        &self,
        algo: Algorithm,
        min_support: f64,
        max_len: Option<usize>,
    ) -> Result<FrequentItemsets> {
        validate_max_len(max_len)?;
        let n_txn_est = self.txns.len();
        if n_txn_est == 0 {
            return Ok(FrequentItemsets::empty(0));
        }
        let min_count = resolve_min_count(n_txn_est, min_support, None)?;
        let (indptr, indices, n_txn, inv_remap) = self.build_csr_filtered(min_count);
        if n_txn == 0 || inv_remap.is_empty() {
            return Ok(FrequentItemsets::empty(n_txn as u64));
        }

        let rows = (0..n_txn).map(|r| {
            let start = indptr[r] as usize;
            let end = indptr[r + 1] as usize;
            indices[start..end].iter().copied()
        });
        let txns = Transactions::from_rows(rows)?;

        let mut res = match algo {
            Algorithm::FpGrowth => mine_fpgrowth_txns(&txns, min_count, max_len)?,
            Algorithm::Eclat => mine_eclat_txns(&txns, min_count, max_len)?,
            Algorithm::Fin => mine_fin_txns(&txns, min_count, max_len)?,
            Algorithm::NegFin => mine_negfin_txns(&txns, min_count, max_len)?,
            Algorithm::Lcm => mine_lcm_txns(&txns, min_count, max_len)?,
        };
        res.n_transactions = n_txn as u64;
        res.remap_items(&inv_remap);
        Ok(res)
    }
}
