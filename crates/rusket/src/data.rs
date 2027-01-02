use crate::error::{Error, Result};

fn check_indptr_i64(indptr: &[i64], n_rows: usize, nnz: usize) -> Result<()> {
    let expected = n_rows
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("row pointer length overflow".into()))?;
    if indptr.len() != expected {
        return Err(Error::InvalidSparseMatrix(format!(
            "indptr len {} != {expected}",
            indptr.len()
        )));
    }
    if indptr[0] != 0 {
        return Err(Error::InvalidSparseMatrix(format!(
            "indptr[0] must be 0, got {}",
            indptr[0]
        )));
    }
    let nnz_i64 = nnz as i64;
    for pair in indptr.windows(2) {
        if pair[0] < 0 || pair[1] < pair[0] || pair[1] > nnz_i64 {
            return Err(Error::InvalidSparseMatrix(format!(
                "non-monotonic indptr ({}, {}) for nnz={nnz}",
                pair[0], pair[1]
            )));
        }
    }
    if indptr[n_rows] != nnz_i64 {
        return Err(Error::InvalidSparseMatrix(format!(
            "indptr end {} != nnz {nnz}",
            indptr[n_rows]
        )));
    }
    Ok(())
}

pub mod csr {
    use super::check_indptr_i64;
    use crate::error::{Error, Result};

    #[derive(Debug, Clone, Copy)]
    pub struct CsrView<'a> {
        indptr: &'a [i64],
        indices: &'a [i32],
        data: &'a [f32],
        n_rows: usize,
        n_cols: usize,
    }

    impl<'a> CsrView<'a> {
        pub fn new(
            indptr: &'a [i64],
            indices: &'a [i32],
            data: &'a [f32],
            n_rows: usize,
            n_cols: usize,
        ) -> Result<Self> {
            if indices.len() != data.len() {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indices len {} != data len {}",
                    indices.len(),
                    data.len()
                )));
            }
            check_indptr_i64(indptr, n_rows, indices.len())?;
            if let Some(&bad) = indices.iter().find(|&&c| c < 0 || (c as usize) >= n_cols) {
                return Err(Error::InvalidIndex(format!(
                    "col {bad} out of bounds for n_cols={n_cols}"
                )));
            }
            if let Some((i, &v)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(Error::NumericalFailure(format!(
                    "non-finite value {v} in CSR data at offset {i}"
                )));
            }
            Ok(Self {
                indptr,
                indices,
                data,
                n_rows,
                n_cols,
            })
        }

        #[inline]
        pub fn n_rows(&self) -> usize {
            self.n_rows
        }

        #[inline]
        pub fn n_cols(&self) -> usize {
            self.n_cols
        }

        #[inline]
        pub fn nnz(&self) -> usize {
            self.indices.len()
        }

        #[inline]
        pub fn indptr(&self) -> &'a [i64] {
            self.indptr
        }

        #[inline]
        pub fn indices(&self) -> &'a [i32] {
            self.indices
        }

        #[inline]
        pub fn data(&self) -> &'a [f32] {
            self.data
        }

        #[inline]
        pub fn row(&self, row: usize) -> Result<(&'a [i32], &'a [f32])> {
            if row >= self.n_rows {
                return Err(Error::InvalidIndex(format!(
                    "row {row} out of bounds for n_rows={}",
                    self.n_rows
                )));
            }
            let lo = self.indptr[row] as usize;
            let hi = self.indptr[row + 1] as usize;
            Ok((&self.indices[lo..hi], &self.data[lo..hi]))
        }

        pub fn to_owned(&self) -> CsrMatrix {
            CsrMatrix {
                indptr: self.indptr.to_vec(),
                indices: self.indices.to_vec(),
                data: self.data.to_vec(),
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            }
        }

        pub fn transpose(&self) -> CsrMatrix {
            transpose_raw(self.indptr, self.indices, self.data, self.n_rows, self.n_cols)
        }

        pub fn is_canonical(&self) -> bool {
            self.indptr.windows(2).all(|w| {
                self.indices[w[0] as usize..w[1] as usize]
                    .windows(2)
                    .all(|p| p[0] < p[1])
            })
        }
    }

    #[derive(Debug, Clone)]
    pub struct CsrMatrix {
        indptr: Vec<i64>,
        indices: Vec<i32>,
        data: Vec<f32>,
        n_rows: usize,
        n_cols: usize,
    }

    impl CsrMatrix {
        pub fn new(indptr: Vec<i64>, indices: Vec<i32>, data: Vec<f32>, n_rows: usize, n_cols: usize) -> Result<Self> {
            CsrView::new(&indptr, &indices, &data, n_rows, n_cols)?;
            Ok(Self {
                indptr,
                indices,
                data,
                n_rows,
                n_cols,
            })
        }

        pub fn from_coo(rows: &[i32], cols: &[i32], vals: &[f32], n_rows: usize, n_cols: usize) -> Result<Self> {
            let nnz = rows.len();
            if cols.len() != nnz || vals.len() != nnz {
                return Err(Error::InvalidShape(format!(
                    "COO length mismatch: rows={nnz}, cols={}, vals={}",
                    cols.len(),
                    vals.len()
                )));
            }
            let ptr_len = n_rows
                .checked_add(1)
                .ok_or_else(|| Error::CapacityExceeded("n_rows + 1 overflow".into()))?;
            let mut ptr = vec![0i64; ptr_len];
            for i in 0..nnz {
                let (r, c, v) = (rows[i], cols[i], vals[i]);
                if r < 0 || (r as usize) >= n_rows {
                    return Err(Error::InvalidIndex(format!(
                        "row {r} out of bounds for n_rows={n_rows} at {i}"
                    )));
                }
                if c < 0 || (c as usize) >= n_cols {
                    return Err(Error::InvalidIndex(format!(
                        "col {c} out of bounds for n_cols={n_cols} at {i}"
                    )));
                }
                if !v.is_finite() {
                    return Err(Error::NumericalFailure(format!("non-finite value {v} at offset {i}")));
                }
                ptr[r as usize + 1] += 1;
            }
            for r in 0..n_rows {
                ptr[r + 1] += ptr[r];
            }
            let mut indices = vec![0i32; nnz];
            let mut data = vec![0.0f32; nnz];
            let mut write_pos = ptr[..n_rows].to_vec();
            for i in 0..nnz {
                let r = rows[i] as usize;
                let dst = write_pos[r] as usize;
                indices[dst] = cols[i];
                data[dst] = vals[i];
                write_pos[r] += 1;
            }
            let mut mat = Self {
                indptr: ptr,
                indices,
                data,
                n_rows,
                n_cols,
            };
            mat.sort_and_sum_duplicates();
            Ok(mat)
        }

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

        #[inline]
        pub fn n_rows(&self) -> usize {
            self.n_rows
        }

        #[inline]
        pub fn n_cols(&self) -> usize {
            self.n_cols
        }

        #[inline]
        pub fn nnz(&self) -> usize {
            self.indices.len()
        }

        #[inline]
        pub fn indptr(&self) -> &[i64] {
            &self.indptr
        }

        #[inline]
        pub fn indices(&self) -> &[i32] {
            &self.indices
        }

        #[inline]
        pub fn data(&self) -> &[f32] {
            &self.data
        }

        pub fn into_parts(self) -> (Vec<i64>, Vec<i32>, Vec<f32>) {
            (self.indptr, self.indices, self.data)
        }

        pub fn transpose(&self) -> Self {
            transpose_raw(&self.indptr, &self.indices, &self.data, self.n_rows, self.n_cols)
        }

        pub fn sort_and_sum_duplicates(&mut self) {
            let mut out_ptr = Vec::with_capacity(self.n_rows + 1);
            let mut out_idx = Vec::with_capacity(self.indices.len());
            let mut out_val = Vec::with_capacity(self.data.len());
            let mut row_buf: Vec<(i32, f32)> = Vec::new();
            out_ptr.push(0i64);

            for r in 0..self.n_rows {
                let lo = self.indptr[r] as usize;
                let hi = self.indptr[r + 1] as usize;
                if lo < hi {
                    row_buf.clear();
                    row_buf.extend(
                        self.indices[lo..hi]
                            .iter()
                            .copied()
                            .zip(self.data[lo..hi].iter().copied()),
                    );
                    row_buf.sort_unstable_by_key(|&(c, _)| c);
                    let row_start = out_idx.len();
                    for &(c, v) in &row_buf {
                        if out_idx.len() > row_start && *out_idx.last().unwrap() == c {
                            *out_val.last_mut().unwrap() += v;
                        } else {
                            out_idx.push(c);
                            out_val.push(v);
                        }
                    }
                }
                out_ptr.push(out_idx.len() as i64);
            }
            self.indptr = out_ptr;
            self.indices = out_idx;
            self.data = out_val;
        }
    }

    pub(crate) fn transpose_raw(
        indptr: &[i64],
        indices: &[i32],
        data: &[f32],
        n_rows: usize,
        n_cols: usize,
    ) -> CsrMatrix {
        let mut ptr = vec![0i64; n_cols + 1];
        for &c in indices {
            ptr[c as usize + 1] += 1;
        }
        for c in 0..n_cols {
            ptr[c + 1] += ptr[c];
        }
        let nnz = indices.len();
        let mut out_idx = vec![0i32; nnz];
        let mut out_val = vec![0.0f32; nnz];
        let mut write_pos = ptr[..n_cols].to_vec();
        for r in 0..n_rows {
            let lo = indptr[r] as usize;
            let hi = indptr[r + 1] as usize;
            for k in lo..hi {
                let c = indices[k] as usize;
                let dst = write_pos[c] as usize;
                out_idx[dst] = r as i32;
                out_val[dst] = data[k];
                write_pos[c] += 1;
            }
        }
        CsrMatrix {
            indptr: ptr,
            indices: out_idx,
            data: out_val,
            n_rows: n_cols,
            n_cols: n_rows,
        }
    }
}

pub mod dense {
    use crate::error::{Error, Result};

    #[derive(Debug, Clone, Copy)]
    pub struct DenseView<'a, T> {
        data: &'a [T],
        n_rows: usize,
        n_cols: usize,
    }

    impl<'a, T> DenseView<'a, T> {
        pub fn new(data: &'a [T], n_rows: usize, n_cols: usize) -> Result<Self> {
            let expected = n_rows
                .checked_mul(n_cols)
                .ok_or_else(|| Error::CapacityExceeded(format!("shape ({n_rows}, {n_cols}) overflow")))?;
            if data.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "data len {} != ({n_rows} * {n_cols})",
                    data.len()
                )));
            }
            Ok(Self { data, n_rows, n_cols })
        }

        #[inline]
        pub fn n_rows(&self) -> usize {
            self.n_rows
        }

        #[inline]
        pub fn n_cols(&self) -> usize {
            self.n_cols
        }

        #[inline]
        pub fn as_slice(&self) -> &'a [T] {
            self.data
        }

        #[inline]
        pub fn row(&self, row: usize) -> Result<&'a [T]> {
            if row >= self.n_rows {
                return Err(Error::InvalidIndex(format!(
                    "row {row} out of bounds for n_rows={}",
                    self.n_rows
                )));
            }
            let lo = row * self.n_cols;
            Ok(&self.data[lo..lo + self.n_cols])
        }
    }
}

pub mod sequences {
    use super::check_indptr_i64;
    use crate::error::{Error, Result};

    #[derive(Debug, Clone)]
    pub struct Sequences {
        indptr: Vec<i64>,
        items: Vec<i32>,
        timestamps: Option<Vec<i64>>,
        n_users: usize,
        n_items: usize,
    }

    impl Sequences {
        pub fn new(
            indptr: Vec<i64>,
            items: Vec<i32>,
            timestamps: Option<Vec<i64>>,
            n_users: usize,
            n_items: usize,
        ) -> Result<Self> {
            check_indptr_i64(&indptr, n_users, items.len())?;
            if let Some(&bad) = items.iter().find(|&&it| it < 0 || (it as usize) >= n_items) {
                return Err(Error::InvalidIndex(format!(
                    "item {bad} out of bounds for n_items={n_items}"
                )));
            }
            if let Some(ref ts) = timestamps
                && ts.len() != items.len()
            {
                return Err(Error::InvalidShape(format!(
                    "timestamps len {} != items len {}",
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

        #[inline]
        pub fn n_users(&self) -> usize {
            self.n_users
        }

        #[inline]
        pub fn n_items(&self) -> usize {
            self.n_items
        }

        #[inline]
        pub fn user_items(&self, u: usize) -> &[i32] {
            &self.items[self.indptr[u] as usize..self.indptr[u + 1] as usize]
        }

        #[inline]
        pub fn user_timestamps(&self, u: usize) -> Option<&[i64]> {
            let ts = self.timestamps.as_deref()?;
            Some(&ts[self.indptr[u] as usize..self.indptr[u + 1] as usize])
        }

        #[inline]
        pub fn indptr(&self) -> &[i64] {
            &self.indptr
        }

        #[inline]
        pub fn items(&self) -> &[i32] {
            &self.items
        }

        #[inline]
        pub fn timestamps(&self) -> Option<&[i64]> {
            self.timestamps.as_deref()
        }
    }
}

pub mod transactions {
    use crate::error::{Error, Result};

    // Each row in `items` is strictly ascending and deduplicated.
    #[derive(Debug, Clone)]
    pub struct Transactions {
        offsets: Vec<usize>,
        items: Vec<u32>,
        n_items: usize,
    }

    impl Transactions {
        pub fn from_rows<I, R>(rows: I) -> Result<Self>
        where
            I: IntoIterator<Item = R>,
            R: IntoIterator<Item = u32>,
        {
            let mut offsets = vec![0usize];
            let mut items = Vec::new();
            let mut max_id: Option<u32> = None;
            let mut scratch = Vec::new();

            for row in rows {
                scratch.clear();
                scratch.extend(row);
                scratch.sort_unstable();
                scratch.dedup();
                if let Some(&last) = scratch.last() {
                    max_id = Some(max_id.map_or(last, |m| m.max(last)));
                }
                items.extend_from_slice(&scratch);
                offsets.push(items.len());
            }
            let n_items = match max_id {
                Some(m) => (m as usize)
                    .checked_add(1)
                    .ok_or_else(|| Error::CapacityExceeded("n_items overflow".into()))?,
                None => 0,
            };
            Ok(Self {
                offsets,
                items,
                n_items,
            })
        }

        pub fn from_csr(indptr: &[i32], indices: &[i32], n_items: usize) -> Result<Self> {
            if indptr.is_empty() {
                return Err(Error::InvalidSparseMatrix("indptr is empty".into()));
            }
            if indptr[0] != 0 {
                return Err(Error::InvalidSparseMatrix(format!(
                    "indptr[0] must be 0, got {}",
                    indptr[0]
                )));
            }
            let nnz =
                i32::try_from(indices.len()).map_err(|_| Error::CapacityExceeded("CSR nnz exceeds i32::MAX".into()))?;
            for pair in indptr.windows(2) {
                if pair[0] < 0 || pair[1] < pair[0] || pair[1] > nnz {
                    return Err(Error::InvalidSparseMatrix(format!(
                        "non-monotonic indptr ({}, {}) for nnz={nnz}",
                        pair[0], pair[1]
                    )));
                }
            }
            let n_rows = indptr.len() - 1;
            let mut offsets = Vec::with_capacity(n_rows + 1);
            offsets.push(0);
            let mut items = Vec::with_capacity(indices.len());
            let mut scratch = Vec::new();

            for pair in indptr.windows(2) {
                scratch.clear();
                for &col in &indices[pair[0] as usize..pair[1] as usize] {
                    if col < 0 || (col as usize) >= n_items {
                        return Err(Error::InvalidIndex(format!(
                            "item {col} out of bounds for n_items={n_items}"
                        )));
                    }
                    scratch.push(col as u32);
                }
                scratch.sort_unstable();
                scratch.dedup();
                items.extend_from_slice(&scratch);
                offsets.push(items.len());
            }
            Ok(Self {
                offsets,
                items,
                n_items,
            })
        }

        pub fn from_dense(data: &[u8], n_rows: usize, n_cols: usize) -> Result<Self> {
            let expected = n_rows
                .checked_mul(n_cols)
                .ok_or_else(|| Error::CapacityExceeded("dense shape overflow".into()))?;
            if data.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "data len {} != ({n_rows} * {n_cols})",
                    data.len()
                )));
            }
            let mut offsets = Vec::with_capacity(n_rows + 1);
            offsets.push(0);
            let mut items = Vec::new();
            if n_cols == 0 {
                offsets.resize(n_rows + 1, 0);
            } else {
                for row in data.chunks_exact(n_cols) {
                    for (c, &v) in row.iter().enumerate() {
                        if v != 0 {
                            items.push(c as u32);
                        }
                    }
                    offsets.push(items.len());
                }
            }
            Ok(Self {
                offsets,
                items,
                n_items: n_cols,
            })
        }

        #[inline]
        pub fn n_transactions(&self) -> usize {
            self.offsets.len() - 1
        }

        #[inline]
        pub fn n_items(&self) -> usize {
            self.n_items
        }

        #[inline]
        pub fn offsets(&self) -> &[usize] {
            &self.offsets
        }

        #[inline]
        pub fn items(&self) -> &[u32] {
            &self.items
        }

        #[inline]
        pub fn get(&self, idx: usize) -> &[u32] {
            &self.items[self.offsets[idx]..self.offsets[idx + 1]]
        }

        pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
            self.offsets.windows(2).map(|w| &self.items[w[0]..w[1]])
        }
    }
}

pub use csr::{CsrMatrix, CsrView};
pub use dense::DenseView;
pub use sequences::Sequences;
pub use transactions::Transactions;
