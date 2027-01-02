use ahash::AHashMap;

use crate::data::Transactions;
use crate::error::{Error, Result};
use crate::mining::itemsets::{run_eclat, run_fin, run_fpgrowth, run_lcm, run_negfin};
use crate::mining::result::FrequentItemsets;
use crate::mining::{check_max_len, threshold_to_count};

#[derive(Clone, Copy)]
enum Backend {
    FpGrowth,
    Eclat,
    Fin,
    NegFin,
    Lcm,
}

#[derive(Debug, Clone)]
pub struct StreamingMiner {
    txns: AHashMap<i64, Vec<u32>>,
    n_rows: usize,
    n_items: usize,
    max_ram_bytes: Option<usize>,
}

impl StreamingMiner {
    pub fn new(n_items: usize, max_ram_mb: Option<usize>, hint_n_transactions: Option<usize>) -> Self {
        Self {
            txns: hint_n_transactions.map_or_else(AHashMap::new, AHashMap::with_capacity),
            n_rows: 0,
            n_items,
            max_ram_bytes: max_ram_mb.map(|mb| mb.saturating_mul(1024 * 1024)),
        }
    }

    pub fn add_chunk(&mut self, txn_ids: &[i64], item_ids: &[i32]) -> Result<()> {
        if txn_ids.len() != item_ids.len() {
            return Err(Error::InvalidShape(format!(
                "txn_ids length ({}) must match item_ids length ({})",
                txn_ids.len(),
                item_ids.len()
            )));
        }
        self.n_rows += txn_ids.len();
        let limit = self.n_items;
        for (&tid, &item) in txn_ids.iter().zip(item_ids) {
            if item >= 0 && (item as usize) < limit {
                self.txns.entry(tid).or_default().push(item as u32);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    #[inline]
    pub fn n_transactions(&self) -> usize {
        self.txns.len()
    }

    #[inline]
    pub fn max_ram_mb(&self) -> Option<usize> {
        self.max_ram_bytes.map(|b| b / (1024 * 1024))
    }

    pub fn reset(&mut self) {
        self.txns.clear();
        self.txns.shrink_to_fit();
        self.n_rows = 0;
    }

    pub fn mine_fpgrowth(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.dispatch(Backend::FpGrowth, min_support, max_len)
    }

    pub fn mine_eclat(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.dispatch(Backend::Eclat, min_support, max_len)
    }

    pub fn mine_fin(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.dispatch(Backend::Fin, min_support, max_len)
    }

    pub fn mine_negfin(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.dispatch(Backend::NegFin, min_support, max_len)
    }

    pub fn mine_lcm(&self, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        self.dispatch(Backend::Lcm, min_support, max_len)
    }

    /// Deduplicate each transaction before counting item frequencies and emit CSR with `i64` offsets.
    pub fn build_csr_filtered(&self, min_count: u64) -> (Vec<i64>, Vec<u32>, usize, Vec<u32>) {
        if self.txns.is_empty() {
            return (vec![0i64], Vec::new(), 0, Vec::new());
        }

        let mut freq = vec![0u64; self.n_items];
        let mut deduped: Vec<(i64, Vec<u32>)> = Vec::with_capacity(self.txns.len());
        for (&tid, raw) in &self.txns {
            let mut row = raw.clone();
            row.sort_unstable();
            row.dedup();
            for &it in &row {
                freq[it as usize] += 1;
            }
            deduped.push((tid, row));
        }

        let mut kept: Vec<(u64, u32)> = freq
            .iter()
            .enumerate()
            .filter_map(|(id, &f)| (f >= min_count).then_some((f, id as u32)))
            .collect();
        if kept.is_empty() {
            return (vec![0i64], Vec::new(), 0, Vec::new());
        }
        kept.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut remap = vec![u32::MAX; self.n_items];
        let mut inv_remap = Vec::with_capacity(kept.len());
        for (new_id, &(_, orig)) in kept.iter().enumerate() {
            remap[orig as usize] = new_id as u32;
            inv_remap.push(orig);
        }

        deduped.sort_unstable_by_key(|(tid, _)| *tid);
        let n_txn = deduped.len();
        let mut indptr = Vec::with_capacity(n_txn + 1);
        let mut indices = Vec::new();
        indptr.push(0i64);
        for (_, row) in &deduped {
            for &it in row {
                let mapped = remap[it as usize];
                if mapped != u32::MAX {
                    indices.push(mapped);
                }
            }
            indptr.push(indices.len() as i64);
        }
        (indptr, indices, n_txn, inv_remap)
    }

    fn dispatch(&self, backend: Backend, min_support: f64, max_len: Option<usize>) -> Result<FrequentItemsets> {
        check_max_len(max_len)?;
        let n_all = self.txns.len();
        if n_all == 0 {
            return Ok(FrequentItemsets::empty(0));
        }
        let min_count = threshold_to_count(n_all, min_support, None)?;
        let (indptr, indices, n_txn, inv_remap) = self.build_csr_filtered(min_count);
        if n_txn == 0 || inv_remap.is_empty() {
            return Ok(FrequentItemsets::empty(n_txn as u64));
        }

        let rows = indptr
            .windows(2)
            .map(|w| indices[w[0] as usize..w[1] as usize].iter().copied());
        let txns = Transactions::from_rows(rows)?;
        let mut res = match backend {
            Backend::FpGrowth => run_fpgrowth(&txns, min_count, max_len)?,
            Backend::Eclat => run_eclat(&txns, min_count, max_len)?,
            Backend::Fin => run_fin(&txns, min_count, max_len)?,
            Backend::NegFin => run_negfin(&txns, min_count, max_len)?,
            Backend::Lcm => run_lcm(&txns, min_count, max_len)?,
        };
        res.n_transactions = n_txn as u64;
        res.remap_items(&inv_remap);
        Ok(res)
    }
}
