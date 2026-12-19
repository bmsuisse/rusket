//! Validated Compressed Sparse Row (CSR) matrix and view types.

use crate::error::{Error, Result};

/// Borrowed, validated CSR matrix with `i64` row pointers and `i32` column indices.
#[derive(Debug, Clone, Copy)]
pub struct CsrView<'a> {
    indptr: &'a [i64],
    indices: &'a [i32],
    data: &'a [f32],
    n_rows: usize,
    n_cols: usize,
}

impl<'a> CsrView<'a> {
    /// Construct a validated [`CsrView`].
    ///
    /// Checks:
    /// - `indptr.len() == n_rows + 1`
    /// - `indptr[0] == 0`
    /// - `indptr` is non-decreasing and ends at `indices.len()`
    /// - `data.len() == indices.len()`
    /// - Every column index satisfies `0 <= col < n_cols`
    /// - Every value in `data` is finite
    pub fn new(indptr: &'a [i64], indices: &'a [i32], data: &'a [f32], n_rows: usize, n_cols: usize) -> Result<Self> {
        if indptr.len()
            != n_rows
                .checked_add(1)
                .ok_or_else(|| Error::CapacityExceeded("n_rows + 1 overflows usize".into()))?
        {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr length {} does not match n_rows + 1 ({})",
                indptr.len(),
                n_rows + 1
            )));
        }
        if indices.len() != data.len() {
            return Err(Error::InvalidSparseMatrix(format!(
                "indices length {} does not match data length {}",
                indices.len(),
                data.len()
            )));
        }
        if indptr[0] != 0 {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr[0] must be 0, got {}",
                indptr[0]
            )));
        }
        let nnz = indices.len() as i64;
        for w in indptr.windows(2) {
            if w[0] < 0 || w[1] < w[0] || w[1] > nnz {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indptr is not monotonic in [0, {nnz}]: got ({}, {})",
                    w[0], w[1]
                )));
            }
        }
        if indptr[n_rows] != nnz {
            return Err(Error::InvalidSparseMatrix(format!(
                "indptr[n_rows] ({}) does not equal nnz ({nnz})",
                indptr[n_rows]
            )));
        }
        for &col in indices {
            if col < 0 || (col as usize) >= n_cols {
                return Err(Error::InvalidIndex(format!(
                    "column index {col} out of bounds for n_cols={n_cols}"
                )));
            }
        }
        for (pos, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "non-finite value {v} in CSR data at offset {pos}"
                )));
            }
        }
        Ok(Self {
            indptr,
            indices,
            data,
            n_rows,
            n_cols,
        })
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

    /// Number of stored entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row pointer slice (`n_rows + 1`).
    #[inline]
    pub fn indptr(&self) -> &'a [i64] {
        self.indptr
    }

    /// Column index slice (`nnz`).
    #[inline]
    pub fn indices(&self) -> &'a [i32] {
        self.indices
    }

    /// Value slice (`nnz`).
    #[inline]
    pub fn data(&self) -> &'a [f32] {
        self.data
    }

    /// Return the `(indices, data)` slice pair for row `row`.
    #[inline]
    pub fn row(&self, row: usize) -> Result<(&'a [i32], &'a [f32])> {
        if row >= self.n_rows {
            return Err(Error::InvalidIndex(format!(
                "row index {row} out of bounds for n_rows={}",
                self.n_rows
            )));
        }
        let start = self.indptr[row] as usize;
        let end = self.indptr[row + 1] as usize;
        Ok((&self.indices[start..end], &self.data[start..end]))
    }

    /// Convert to an owned [`CsrMatrix`].
    pub fn to_owned(&self) -> CsrMatrix {
        CsrMatrix {
            indptr: self.indptr.to_vec(),
            indices: self.indices.to_vec(),
            data: self.data.to_vec(),
            n_rows: self.n_rows,
            n_cols: self.n_cols,
        }
    }

    /// Transpose into a new owned [`CsrMatrix`] of shape `(n_cols, n_rows)`.
    pub fn transpose(&self) -> CsrMatrix {
        transpose_raw(self.indptr, self.indices, self.data, self.n_rows, self.n_cols)
    }

    /// Return `true` if every row's column indices are strictly sorted (ascending, no duplicates).
    pub fn is_canonical(&self) -> bool {
        for r in 0..self.n_rows {
            let start = self.indptr[r] as usize;
            let end = self.indptr[r + 1] as usize;
            if self.indices[start..end].windows(2).any(|w| w[0] >= w[1]) {
                return false;
            }
        }
        true
    }
}

/// Owned, validated CSR matrix.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    n_rows: usize,
    n_cols: usize,
}

impl CsrMatrix {
    /// Construct a validated owned [`CsrMatrix`].
    pub fn new(indptr: Vec<i64>, indices: Vec<i32>, data: Vec<f32>, n_rows: usize, n_cols: usize) -> Result<Self> {
        let _ = CsrView::new(&indptr, &indices, &data, n_rows, n_cols)?;
        Ok(Self {
            indptr,
            indices,
            data,
            n_rows,
            n_cols,
        })
    }

    /// Build a canonical (sorted, duplicate-summed) [`CsrMatrix`] from COO triplets.
    pub fn from_coo(rows: &[i32], cols: &[i32], vals: &[f32], n_rows: usize, n_cols: usize) -> Result<Self> {
        if rows.len() != cols.len() || rows.len() != vals.len() {
            return Err(Error::InvalidShape(format!(
                "COO lengths must match: rows={}, cols={}, vals={}",
                rows.len(),
                cols.len(),
                vals.len()
            )));
        }
        let mut counts = vec![0usize; n_rows + 1];
        for (idx, (&r, &c)) in rows.iter().zip(cols.iter()).enumerate() {
            if r < 0 || (r as usize) >= n_rows {
                return Err(Error::InvalidIndex(format!(
                    "row index {r} out of bounds for n_rows={n_rows} at offset {idx}"
                )));
            }
            if c < 0 || (c as usize) >= n_cols {
                return Err(Error::InvalidIndex(format!(
                    "col index {c} out of bounds for n_cols={n_cols} at offset {idx}"
                )));
            }
            if !vals[idx].is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "non-finite value {} at offset {idx}",
                    vals[idx]
                )));
            }
            counts[r as usize + 1] += 1;
        }
        for r in 0..n_rows {
            counts[r + 1] += counts[r];
        }
        let nnz = rows.len();
        let mut raw_indices = vec![0i32; nnz];
        let mut raw_data = vec![0.0f32; nnz];
        let mut cursor = counts[..n_rows].to_vec();
        for ((&r, &c), &v) in rows.iter().zip(cols.iter()).zip(vals.iter()) {
            let pos = cursor[r as usize];
            raw_indices[pos] = c;
            raw_data[pos] = v;
            cursor[r as usize] += 1;
        }
        let raw_indptr: Vec<i64> = counts.into_iter().map(|c| c as i64).collect();
        let mut mat = Self {
            indptr: raw_indptr,
            indices: raw_indices,
            data: raw_data,
            n_rows,
            n_cols,
        };
        mat.sort_and_sum_duplicates();
        Ok(mat)
    }

    /// Borrow as a [`CsrView`].
    #[inline]
    pub fn as_view(&self) -> CsrView<'_> {
        CsrView {
            indptr: &self.indptr,
            indices: &self.indices,
            data: &self.data,
            n_rows: self.n_rows,
            n_cols: self.n_cols,
        }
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

    /// Number of stored entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row pointer slice.
    #[inline]
    pub fn indptr(&self) -> &[i64] {
        &self.indptr
    }

    /// Column index slice.
    #[inline]
    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// Value slice.
    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Consume into raw `(indptr, indices, data)` buffers.
    pub fn into_parts(self) -> (Vec<i64>, Vec<i32>, Vec<f32>) {
        (self.indptr, self.indices, self.data)
    }

    /// Transpose into a new [`CsrMatrix`] of shape `(n_cols, n_rows)`.
    pub fn transpose(&self) -> Self {
        transpose_raw(&self.indptr, &self.indices, &self.data, self.n_rows, self.n_cols)
    }

    /// Sort each row by column index and sum duplicate `(row, col)` entries in `O(L log L)`.
    pub fn sort_and_sum_duplicates(&mut self) {
        let mut new_indptr = Vec::with_capacity(self.n_rows + 1);
        let mut new_indices = Vec::with_capacity(self.indices.len());
        let mut new_data = Vec::with_capacity(self.data.len());
        let mut scratch: Vec<(i32, f32)> = Vec::new();

        new_indptr.push(0i64);
        for r in 0..self.n_rows {
            let start = self.indptr[r] as usize;
            let end = self.indptr[r + 1] as usize;
            if start < end {
                scratch.clear();
                for idx in start..end {
                    scratch.push((self.indices[idx], self.data[idx]));
                }
                scratch.sort_unstable_by_key(|&(c, _)| c);
                let (mut cur_c, mut cur_v) = scratch[0];
                for &(c, v) in &scratch[1..] {
                    if c == cur_c {
                        cur_v += v;
                    } else {
                        new_indices.push(cur_c);
                        new_data.push(cur_v);
                        cur_c = c;
                        cur_v = v;
                    }
                }
                new_indices.push(cur_c);
                new_data.push(cur_v);
            }
            new_indptr.push(new_indices.len() as i64);
        }
        self.indptr = new_indptr;
        self.indices = new_indices;
        self.data = new_data;
    }
}

/// Transpose a validated CSR matrix represented by raw slices.
pub(crate) fn transpose_raw(indptr: &[i64], indices: &[i32], data: &[f32], n_rows: usize, n_cols: usize) -> CsrMatrix {
    let mut t_indptr = vec![0i64; n_cols + 1];
    for &col in indices {
        t_indptr[col as usize + 1] += 1;
    }
    for c in 0..n_cols {
        t_indptr[c + 1] += t_indptr[c];
    }
    let nnz = indices.len();
    let mut t_indices = vec![0i32; nnz];
    let mut t_data = vec![0.0f32; nnz];
    let mut cursor = t_indptr[..n_cols].to_vec();
    for r in 0..n_rows {
        let start = indptr[r] as usize;
        let end = indptr[r + 1] as usize;
        for idx in start..end {
            let col = indices[idx] as usize;
            let pos = cursor[col] as usize;
            t_indices[pos] = r as i32;
            t_data[pos] = data[idx];
            cursor[col] += 1;
        }
    }
    CsrMatrix {
        indptr: t_indptr,
        indices: t_indices,
        data: t_data,
        n_rows: n_cols,
        n_cols: n_rows,
    }
}
