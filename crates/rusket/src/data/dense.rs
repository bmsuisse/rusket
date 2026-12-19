//! Validated borrowed row-major dense 2D matrix view.

use crate::error::{Error, Result};

/// Borrowed, validated row-major 2D slice view.
#[derive(Debug, Clone, Copy)]
pub struct DenseView<'a, T> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
}

impl<'a, T> DenseView<'a, T> {
    /// Construct a validated [`DenseView`] checking `data.len() == n_rows * n_cols`.
    pub fn new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
        let expected = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| Error::CapacityExceeded(format!("shape ({n_rows}, {n_cols}) overflows usize")))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "data length {} does not match shape ({n_rows}, {n_cols}) (expected {expected})",
                data.len()
            )));
        }
        Ok(Self { data, n_rows, n_cols })
    }

    /// Number of rows.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of columns.
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Underlying contiguous row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &'a [T] {
        self.data
    }

    /// Borrow row `row` as a slice of length `n_cols`.
    #[inline]
    pub fn row(&self, row: usize) -> Result<&'a [T]> {
        if row >= self.n_rows {
            return Err(Error::InvalidIndex(format!(
                "row index {row} out of bounds for n_rows={}",
                self.n_rows
            )));
        }
        let start = row * self.n_cols;
        Ok(&self.data[start..start + self.n_cols])
    }
}
