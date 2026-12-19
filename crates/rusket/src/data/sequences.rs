//! Validated ordered user interaction sequences for sequential recommenders.

use crate::error::{Error, Result};

/// Validated flat CSR representation of user item sequences (and optional timestamps).
#[derive(Debug, Clone)]
pub struct Sequences {
    indptr: Vec<i64>,
    items: Vec<i32>,
    timestamps: Option<Vec<i64>>,
    n_users: usize,
    n_items: usize,
}

impl Sequences {
    /// Construct and validate a [`Sequences`] container.
    pub fn new(
        indptr: Vec<i64>,
        items: Vec<i32>,
        timestamps: Option<Vec<i64>>,
        n_users: usize,
        n_items: usize,
    ) -> Result<Self> {
        if indptr.len()
            != n_users
                .checked_add(1)
                .ok_or_else(|| Error::CapacityExceeded("n_users + 1 overflows usize".into()))?
        {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr length {} does not match n_users + 1 ({})",
                indptr.len(),
                n_users + 1
            )));
        }
        if indptr[0] != 0 {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr[0] must be 0, got {}",
                indptr[0]
            )));
        }
        let nnz = items.len() as i64;
        for w in indptr.windows(2) {
            if w[0] < 0 || w[1] < w[0] || w[1] > nnz {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indptr is not monotonic in [0, {nnz}]"
                )));
            }
        }
        if indptr[n_users] != nnz {
            return Err(Error::InvalidSparseMatrix(
                "indptr[n_users] must equal items.len()".into(),
            ));
        }
        for &item in &items {
            if item < 0 || (item as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "sequence item ID {item} out of bounds for n_items={n_items}"
                )));
            }
        }
        if let Some(ref ts) = timestamps
            && ts.len() != items.len()
        {
            return Err(Error::InvalidShape(format!(
                "timestamps length {} does not match items length {}",
                ts.len(),
                items.len()
            )));
        }
        Ok(Self {
            indptr,
            items,
            timestamps,
            n_users,
            n_items,
        })
    }

    /// Number of users.
    #[inline]
    pub fn n_users(&self) -> usize {
        self.n_users
    }

    /// Number of items in the catalog.
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Borrow user `u`'s item sequence.
    #[inline]
    pub fn user_items(&self, u: usize) -> &[i32] {
        let s = self.indptr[u] as usize;
        let e = self.indptr[u + 1] as usize;
        &self.items[s..e]
    }

    /// Borrow user `u`'s timestamp sequence if present.
    #[inline]
    pub fn user_timestamps(&self, u: usize) -> Option<&[i64]> {
        let ts = self.timestamps.as_ref()?;
        let s = self.indptr[u] as usize;
        let e = self.indptr[u + 1] as usize;
        Some(&ts[s..e])
    }

    /// Raw `indptr` slice.
    #[inline]
    pub fn indptr(&self) -> &[i64] {
        &self.indptr
    }

    /// Raw `items` slice.
    #[inline]
    pub fn items(&self) -> &[i32] {
        &self.items
    }

    /// Raw `timestamps` slice if present.
    #[inline]
    pub fn timestamps(&self) -> Option<&[i64]> {
        self.timestamps.as_deref()
    }
}
