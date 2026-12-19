//! Validated transaction database for frequent itemset mining.

use crate::error::{Error, Result};

/// Owned, validated transaction database stored in flat CSR layout.
///
/// Each transaction's item IDs are sorted in ascending order and deduplicated.
#[derive(Debug, Clone)]
pub struct Transactions {
    offsets: Vec<usize>,
    items: Vec<u32>,
    n_items: usize,
}

impl Transactions {
    /// Construct from an iterator of transaction item vectors.
    ///
    /// Sorts and deduplicates items inside each transaction.
    pub fn from_rows<I, R>(rows: I) -> Result<Self>
    where
        I: IntoIterator<Item = R>,
        R: IntoIterator<Item = u32>,
    {
        let mut offsets = vec![0usize];
        let mut items = Vec::new();
        let mut max_item: Option<u32> = None;
        let mut buf = Vec::new();

        for row in rows {
            buf.clear();
            buf.extend(row);
            buf.sort_unstable();
            buf.dedup();
            if let Some(&last) = buf.last() {
                max_item = Some(max_item.map_or(last, |m| m.max(last)));
            }
            items.extend_from_slice(&buf);
            offsets.push(items.len());
        }
        let n_items = match max_item {
            Some(m) => (m as usize)
                .checked_add(1)
                .ok_or_else(|| Error::CapacityExceeded("n_items overflows usize".into()))?,
            None => 0,
        };
        Ok(Self {
            offsets,
            items,
            n_items,
        })
    }

    /// Construct from a binary CSR matrix (`indptr`, `indices`, `n_items`).
    ///
    /// Validates CSR invariants and sorts/deduplicates each transaction.
    pub fn from_csr(indptr: &[i32], indices: &[i32], n_items: usize) -> Result<Self> {
        if indptr.is_empty() {
            return Err(Error::InvalidSparseMatrix("indptr must not be empty".into()));
        }
        if indptr[0] != 0 {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr[0] must be 0, got {}",
                indptr[0]
            )));
        }
        let n_rows = indptr.len() - 1;
        let nnz = indices.len() as i32;
        for w in indptr.windows(2) {
            if w[0] < 0 || w[1] < w[0] || w[1] > nnz {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indptr is not monotonic in [0, {nnz}]: got ({}, {})",
                    w[0], w[1]
                )));
            }
        }
        let mut offsets = Vec::with_capacity(n_rows + 1);
        offsets.push(0);
        let mut items = Vec::with_capacity(indices.len());
        let mut buf = Vec::new();
        for r in 0..n_rows {
            let start = indptr[r] as usize;
            let end = indptr[r + 1] as usize;
            buf.clear();
            for &c in &indices[start..end] {
                if c < 0 || (c as usize) >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item index {c} out of bounds for n_items={n_items}"
                    )));
                }
                buf.push(c as u32);
            }
            buf.sort_unstable();
            buf.dedup();
            items.extend_from_slice(&buf);
            offsets.push(items.len());
        }
        Ok(Self {
            offsets,
            items,
            n_items,
        })
    }

    /// Construct from a row-major boolean/u8 matrix where any non-zero entry means presence.
    pub fn from_dense(data: &[u8], n_rows: usize, n_cols: usize) -> Result<Self> {
        let expected = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| Error::CapacityExceeded("dense shape overflows usize".into()))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} does not match shape ({n_rows}, {n_cols})",
                data.len()
            )));
        }
        let mut offsets = Vec::with_capacity(n_rows + 1);
        offsets.push(0);
        let mut items = Vec::new();
        for r in 0..n_rows {
            let row = &data[r * n_cols..(r + 1) * n_cols];
            for (c, &v) in row.iter().enumerate() {
                if v != 0 {
                    items.push(c as u32);
                }
            }
            offsets.push(items.len());
        }
        Ok(Self {
            offsets,
            items,
            n_items: n_cols,
        })
    }

    /// Number of transactions.
    #[inline]
    pub fn n_transactions(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of distinct item ID slots (`max_item + 1`).
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Row offset slice (`n_transactions + 1`).
    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Flat sorted, deduplicated item slice.
    #[inline]
    pub fn items(&self) -> &[u32] {
        &self.items
    }

    /// Borrow transaction `idx`.
    #[inline]
    pub fn get(&self, idx: usize) -> &[u32] {
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        &self.items[start..end]
    }

    /// Iterate over transactions as slices.
    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.offsets.windows(2).map(|w| &self.items[w[0]..w[1]])
    }
}
