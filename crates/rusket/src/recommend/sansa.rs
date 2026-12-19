//! SANSA (Scalable Approximations of Negative-weight Shallow Autoencoders).
//!
//! Implements Spišák et al. (RecSys 2023), computing a sparse approximation to the
//! EASE^R precision matrix `P = (X^T X + l2 * I)^{-1} ≈ M^T M` via:
//!
//! 1. Sparse Gramian assembly `G = X^T X + l2 * I`.
//! 2. Sparse Incomplete Cholesky factorization `G ≈ L L^T` with per-row nnz cap.
//! 3. Iterative sparse triangular refinement `M ≈ L^{-1}` (Neumann updates
//!    `M <- M + D^{-1} (I - L M)` with sparsity truncation).
//!
//! Stores sparse factors `w1 = M^T`, `w2 = M`, and diagonal inverse `diag_inv[j] = 1 / ||M_{:,j}||^2`
//! so scoring runs in `O(nnz)` memory without materializing a dense `n_items x n_items` matrix.

use std::cmp::Ordering;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::scoring::top_k_from_scores;

/// Builder for fitting a [`SansaModel`].
#[derive(Debug, Clone)]
pub struct Sansa {
    /// L2 regularization strength `l2 > 0`.
    pub l2: f32,
    /// Target matrix density fraction in `(0, 1]`, capping per-row non-zeros.
    pub density: f32,
    /// Hard upper bound on non-zeros retained per factor row.
    pub target_nnz_per_row: usize,
    /// Number of sparse triangular refinement steps for `M ≈ L^{-1}`.
    pub refinement_steps: usize,
}

impl Default for Sansa {
    fn default() -> Self {
        Self {
            l2: 100.0,
            density: 0.01,
            target_nnz_per_row: 64,
            refinement_steps: 2,
        }
    }
}

impl Sansa {
    /// Create a new [`Sansa`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the L2 regularization strength `l2`.
    pub fn l2(mut self, l2: f32) -> Self {
        self.l2 = l2;
        self
    }

    /// Set the target density fraction in `(0, 1]`.
    pub fn density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Set the maximum non-zeros kept per factor row.
    pub fn target_nnz_per_row(mut self, target_nnz_per_row: usize) -> Self {
        self.target_nnz_per_row = target_nnz_per_row;
        self
    }

    /// Set the number of iterative triangular refinement steps.
    pub fn refinement_steps(mut self, refinement_steps: usize) -> Self {
        self.refinement_steps = refinement_steps;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.l2.is_finite() || self.l2 <= 0.0 {
            return Err(Error::InvalidParameter(
                "l2 must be finite and > 0".into(),
            ));
        }
        if !self.density.is_finite() || self.density <= 0.0 || self.density > 1.0 {
            return Err(Error::InvalidParameter(
                "density must be finite and in (0, 1]".into(),
            ));
        }
        if self.target_nnz_per_row == 0 {
            return Err(Error::InvalidParameter(
                "target_nnz_per_row must be > 0".into(),
            ));
        }
        Ok(())
    }

    /// Fit a [`SansaModel`] on `interactions`.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<SansaModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();

        if n_items == 0 {
            let empty = CsrMatrix::new(vec![0i64], Vec::new(), Vec::new(), 0, 0)?;
            return Ok(SansaModel {
                w1: empty.clone(),
                w2: empty,
                diag_inv: Vec::new(),
                n_items: 0,
            });
        }

        // Effective row nnz cap from density and explicit cap.
        let density_cap = ((self.density as f64) * (n_items as f64)).ceil() as usize;
        let nnz_cap = self.target_nnz_per_row.min(density_cap.max(1)).max(1);
        let lam = self.l2 as f64;

        // 1. Build sparse symmetric Gramian G = X^T X + l2 * I (lower triangle rows j <= i).
        let g_lower = build_sparse_gram_lower(interactions, n_users, n_items, lam);

        // 2. Sparse Incomplete Cholesky factorization G ≈ L L^T.
        let (l_rows, l_diag) = incomplete_cholesky_lower(&g_lower, n_items, nnz_cap, lam);

        // 3. Iterative sparse triangular refinement for M ≈ L^{-1}.
        let m_csr = refine_inverse_lower(&l_rows, &l_diag, n_items, nnz_cap, self.refinement_steps)?;

        // 4. Compute exact diagonal of P ≈ M^T M: d_j = sum_k M[k, j]^2.
        let mut p_diag = vec![0.0f64; n_items];
        let m_view = m_csr.as_view();
        for (&col, &val) in m_view.indices().iter().zip(m_view.data().iter()) {
            p_diag[col as usize] += (val as f64) * (val as f64);
        }
        let diag_inv: Vec<f32> = p_diag
            .into_iter()
            .map(|d| {
                if d > 1e-24 && d.is_finite() {
                    (1.0 / d) as f32
                } else {
                    0.0
                }
            })
            .collect();

        // w1 = M^T, w2 = M.
        let w1 = m_csr.as_view().transpose();
        Ok(SansaModel {
            w1,
            w2: m_csr,
            diag_inv,
            n_items,
        })
    }
}

/// Assemble lower-triangular rows of `G = X^T X + l2 * I` with column indices `<= row`.
fn build_sparse_gram_lower(
    interactions: &CsrView<'_>,
    n_users: usize,
    n_items: usize,
    lam: f64,
) -> Vec<Vec<(usize, f64)>> {
    let xt = interactions.transpose();
    let xv = interactions;
    let xtv = xt.as_view();

    let build_row = |i: usize| -> Vec<(usize, f64)> {
        let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
        acc.insert(i, lam);

        let rs = xtv.indptr()[i] as usize;
        let re = xtv.indptr()[i + 1] as usize;
        for pos in rs..re {
            let u = xtv.indices()[pos] as usize;
            let val_i = xtv.data()[pos] as f64;
            let us = xv.indptr()[u] as usize;
            let ue = xv.indptr()[u + 1] as usize;
            for upos in us..ue {
                let j = xv.indices()[upos] as usize;
                if j <= i {
                    let val_j = xv.data()[upos] as f64;
                    *acc.entry(j).or_insert(0.0) += val_i * val_j;
                }
            }
        }

        let mut row: Vec<(usize, f64)> = acc.into_iter().collect();
        row.sort_unstable_by_key(|&(col, _)| col);
        row
    };

    if n_users == 0 {
        return (0..n_items).map(|i| vec![(i, lam)]).collect();
    }

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<(usize, f64)>> = (0..n_items).into_par_iter().map(build_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<(usize, f64)>> = (0..n_items).map(build_row).collect();
    rows
}

/// Compare `(col, val)` descending by `|val|`, breaking ties by ascending `col`.
#[inline]
fn cmp_abs_desc(a: &(usize, f64), b: &(usize, f64)) -> Ordering {
    b.1.abs()
        .total_cmp(&a.1.abs())
        .then_with(|| a.0.cmp(&b.0))
}

/// Left-looking sparse Incomplete Cholesky factorization `G ≈ L L^T`.
///
/// Returns `(l_rows, l_diag)` where each row `l_rows[i]` contains sorted `(col, val)`
/// entries with `col < i` (strictly lower triangular off-diagonal) and `l_diag[i]`
/// is the positive diagonal entry `L[i, i]`.
fn incomplete_cholesky_lower(
    g_lower: &[Vec<(usize, f64)>],
    n_items: usize,
    nnz_cap: usize,
    lam: f64,
) -> (Vec<Vec<(usize, f64)>>, Vec<f64>) {
    let mut l_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_items];
    let mut l_diag = vec![1.0f64; n_items];
    let mut acc = vec![0.0f64; n_items];
    let mut seen = vec![false; n_items];
    let mut touched: Vec<usize> = Vec::new();

    for i in 0..n_items {
        touched.clear();
        let mut g_ii = lam;
        for &(j, v) in &g_lower[i] {
            if j == i {
                g_ii = v;
            } else if j < i {
                if !seen[j] {
                    seen[j] = true;
                    touched.push(j);
                }
                acc[j] = v;
            }
        }

        // Solve L[0..i, 0..i] * l_i = g_i[0..i] sparsely over touched columns.
        touched.sort_unstable();
        let mut row_entries: Vec<(usize, f64)> = Vec::new();
        let mut diag_sub = 0.0f64;

        // Track current candidates in sorted order.
        let mut idx = 0usize;
        while idx < touched.len() {
            let j = touched[idx];
            let mut sum = acc[j];
            for &(k, l_jk) in &l_rows[j] {
                if seen[k] {
                    sum -= l_jk * acc[k];
                }
            }
            let l_ij = sum / l_diag[j];
            acc[j] = l_ij;
            if l_ij != 0.0 && l_ij.is_finite() {
                row_entries.push((j, l_ij));
            }
            idx += 1;
        }

        // Keep top-(nnz_cap - 1) off-diagonal entries by magnitude to reserve room for diagonal.
        let off_cap = nnz_cap.saturating_sub(1);
        if row_entries.len() > off_cap {
            if off_cap == 0 {
                row_entries.clear();
            } else {
                row_entries.select_nth_unstable_by(off_cap - 1, cmp_abs_desc);
                row_entries.truncate(off_cap);
            }
        }
        row_entries.sort_unstable_by_key(|&(col, _)| col);

        for &(_, v) in &row_entries {
            diag_sub += v * v;
        }

        let rem = g_ii - diag_sub;
        l_diag[i] = if rem > 1e-12 && rem.is_finite() {
            rem.sqrt()
        } else {
            lam.max(1e-6).sqrt()
        };

        for &j in &touched {
            acc[j] = 0.0;
            seen[j] = false;
        }

        l_rows[i] = row_entries;
    }

    (l_rows, l_diag)
}

/// Approximate `M ≈ L^{-1}` using Neumann residual refinement:
/// `M_0 = D^{-1}`, `M_{t+1} = M_t + D^{-1} (I - L M_t)` with row-wise sparsity capping.
fn refine_inverse_lower(
    l_rows: &[Vec<(usize, f64)>],
    l_diag: &[f64],
    n_items: usize,
    nnz_cap: usize,
    steps: usize,
) -> Result<CsrMatrix> {
    let d_inv: Vec<f64> = l_diag.iter().map(|&d| 1.0 / d).collect();

    // Start from M_0 = diag(1 / L[i, i]).
    let mut m_rows: Vec<Vec<(usize, f64)>> = (0..n_items).map(|i| vec![(i, d_inv[i])]).collect();

    for _ in 0..steps {
        let compute_row = |i: usize| -> Vec<(usize, f64)> {
            let mut acc: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
            // Compute row i of (I - L * M).
            acc.insert(i, 1.0);

            // Diagonal term of L: -L[i, i] * M[i, :]
            let l_ii = l_diag[i];
            for &(j, m_ij) in &m_rows[i] {
                *acc.entry(j).or_insert(0.0) -= l_ii * m_ij;
            }
            // Off-diagonal terms of L: -L[i, k] * M[k, :]
            for &(k, l_ik) in &l_rows[i] {
                for &(j, m_kj) in &m_rows[k] {
                    *acc.entry(j).or_insert(0.0) -= l_ik * m_kj;
                }
            }

            // Multiply residual by D^{-1}[i] and add M[i, :].
            let scale = d_inv[i];
            let mut next_map: std::collections::HashMap<usize, f64> =
                std::collections::HashMap::with_capacity(acc.len() + m_rows[i].len());
            for &(j, m_ij) in &m_rows[i] {
                next_map.insert(j, m_ij);
            }
            for (j, r_ij) in acc {
                if j <= i {
                    *next_map.entry(j).or_insert(0.0) += scale * r_ij;
                }
            }

            // Always preserve diagonal entry and cap off-diagonals.
            let diag_val = *next_map.get(&i).unwrap_or(&scale);
            let mut off: Vec<(usize, f64)> = next_map
                .into_iter()
                .filter(|&(j, v)| j < i && v != 0.0 && v.is_finite())
                .collect();

            let off_cap = nnz_cap.saturating_sub(1);
            if off.len() > off_cap {
                if off_cap == 0 {
                    off.clear();
                } else {
                    off.select_nth_unstable_by(off_cap - 1, cmp_abs_desc);
                    off.truncate(off_cap);
                }
            }
            off.push((i, diag_val));
            off.sort_unstable_by_key(|&(col, _)| col);
            off
        };

        #[cfg(feature = "parallel")]
        let next_rows: Vec<Vec<(usize, f64)>> =
            (0..n_items).into_par_iter().map(compute_row).collect();
        #[cfg(not(feature = "parallel"))]
        let next_rows: Vec<Vec<(usize, f64)>> = (0..n_items).map(compute_row).collect();
        m_rows = next_rows;
    }

    let mut indptr = Vec::with_capacity(n_items + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for r in &m_rows {
        total_nnz += r.len();
        indptr.push(total_nnz as i64);
    }
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    for r in m_rows {
        for (col, val) in r {
            indices.push(col as i32);
            data.push(val as f32);
        }
    }
    CsrMatrix::new(indptr, indices, data, n_items, n_items)
}

/// Fitted SANSA sparse factored linear autoencoder model.
///
/// Represents `B = I - (w1 * w2) * diag(diag_inv)` with zero diagonal.
#[derive(Debug, Clone)]
pub struct SansaModel {
    /// Sparse upper-triangular factor `M^T` of shape `(n_items, n_items)`.
    pub w1: CsrMatrix,
    /// Sparse lower-triangular factor `M` of shape `(n_items, n_items)`.
    pub w2: CsrMatrix,
    /// Inverse diagonal entries `1 / diag(M^T M)` of length `n_items`.
    pub diag_inv: Vec<f32>,
    /// Number of items.
    pub n_items: usize,
}

impl SansaModel {
    /// Score all items for a user interaction vector using the sparse two-stage
    /// factored product `s = x - ((x * w1) * w2) * diag_inv`.
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_indices.len() != user_data.len() {
            return Err(Error::InvalidShape(format!(
                "user_indices length {} != user_data length {}",
                user_indices.len(),
                user_data.len()
            )));
        }
        if n == 0 || self.n_items == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let w1v = self.w1.as_view();
        let w2v = self.w2.as_view();

        // Stage 1: h = x * w1
        let mut h = vec![0.0f32; self.n_items];
        for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
            if i_raw < 0 || (i_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {i_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let (cols, vals) = w1v.row(i_raw as usize)?;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                h[c as usize] += u_i * v;
            }
        }

        // Stage 2: z = h * w2
        let mut scores = vec![0.0f32; self.n_items];
        for (k, &h_k) in h.iter().enumerate() {
            if h_k == 0.0 {
                continue;
            }
            let (cols, vals) = w2v.row(k)?;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                scores[c as usize] += h_k * v;
            }
        }

        // Apply -diag_inv and add x (so diagonal entries cancel toward 0).
        for j in 0..self.n_items {
            scores[j] = -scores[j] * self.diag_inv[j];
        }
        for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
            scores[i_raw as usize] += u_i;
        }

        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    /// Recommend top-`n` items for a batch of users from a CSR interaction matrix.
    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        let work = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
            let (idx, val) = interactions.row(uid)?;
            let excl = if exclude_seen { Some(idx) } else { None };
            self.recommend_items(idx, val, n, excl)
        };

        #[cfg(feature = "parallel")]
        let out: Result<Vec<_>> = user_ids.par_iter().map(work).collect();
        #[cfg(not(feature = "parallel"))]
        let out: Result<Vec<_>> = user_ids.iter().map(work).collect();
        out
    }

    /// Return the top-`n` most similar items to `item_id` (excluding `item_id`).
    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let excl = [item_id as i32];
        self.recommend_items(&excl, &[1.0], n, Some(&excl))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clustered_csr() -> CsrMatrix {
        let rows = [
            0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, // cluster A
            4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, // cluster B
        ];
        let cols = [
            0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3, // cluster A
            4, 5, 6, 4, 5, 7, 4, 6, 7, 5, 6, 7, // cluster B
        ];
        let vals = [1.0f32; 24];
        CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
    }

    #[test]
    fn sansa_recovers_clusters_and_excludes_seen() {
        let csr = clustered_csr();
        let model = Sansa::new()
            .l2(1.0)
            .density(1.0)
            .target_nnz_per_row(8)
            .refinement_steps(4)
            .fit(&csr.as_view())
            .unwrap();

        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores[0] > 0.0);
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        let (sim_ids, _) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        assert!(sim_ids.iter().all(|&id| (1..=3).contains(&id)));
    }

    #[test]
    fn sansa_is_deterministic_and_validates_inputs() {
        let csr = clustered_csr();
        let b = Sansa::new()
            .l2(5.0)
            .density(0.8)
            .target_nnz_per_row(6)
            .refinement_steps(2);
        let m1 = b.fit(&csr.as_view()).unwrap();
        let m2 = b.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.diag_inv, m2.diag_inv);
        assert_eq!(m1.w2.indices(), m2.w2.indices());
        assert_eq!(m1.w2.data(), m2.w2.data());

        assert!(Sansa::new().l2(0.0).fit(&csr.as_view()).is_err());
        assert!(Sansa::new().density(0.0).fit(&csr.as_view()).is_err());
        assert!(Sansa::new().density(1.5).fit(&csr.as_view()).is_err());
        assert!(
            Sansa::new()
                .target_nnz_per_row(0)
                .fit(&csr.as_view())
                .is_err()
        );
        assert!(m1.similar_items(99, 2).is_err());
    }
}
