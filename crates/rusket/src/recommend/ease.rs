//! Embarrassingly Shallow Autoencoders (EASE^R) collaborative filtering.
//!
//! Builds column-major `faer::Mat<f64>` directly, uses fallible in-place
//! Cholesky (zero `.expect()`), and applies the Woodbury identity shortcut
//! when `n_users < n_items` for lower asymptotic complexity.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::cholesky::llt::inverse::{inverse, inverse_scratch};
use faer::linalg::cholesky::llt::solve::{solve_in_place_scratch, solve_in_place_with_conj};
use faer::linalg::matmul::matmul;
use faer::{Accum, Conj, Mat, MatMut, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd;

/// Builder for fitting an [`EaseModel`] (supports EASE^R, RDLAE, and FEASE).
#[derive(Debug, Clone)]
pub struct Ease {
    /// L2 regularization strength `lambda > 0`.
    pub regularization: f32,
    /// Optional RDLAE diagonal relaxation upper bound `xi` (`None` enforces `diag(B) = 0`).
    pub diag_max: Option<f32>,
}

impl Default for Ease {
    fn default() -> Self {
        Self {
            regularization: 500.0,
            diag_max: None,
        }
    }
}

impl Ease {
    /// Create a new [`Ease`] builder with default regularization (`500.0`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the L2 regularization strength `lambda`.
    pub fn regularization(mut self, regularization: f32) -> Self {
        self.regularization = regularization;
        self
    }

    /// Set an optional RDLAE diagonal upper bound `xi` (`0 <= xi < 1`).
    ///
    /// When set, relaxes the zero-diagonal constraint to `diag(B) <= xi`
    /// using the closed-form Lagrangian solution (Moon et al., SIGIR 2023).
    pub fn diag_max(mut self, diag_max: Option<f32>) -> Self {
        self.diag_max = diag_max;
        self
    }

    /// Fit the closed-form EASE^R (or RDLAE when `diag_max` is set) item-item weight matrix `B`.
    ///
    /// Automatically uses the Woodbury identity when `n_users < n_items` to
    /// factor an `n_users x n_users` matrix instead of `n_items x n_items`.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<EaseModel> {
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and > 0".into()));
        }
        if let Some(xi) = self.diag_max
            && (!xi.is_finite() || !(0.0..1.0).contains(&xi))
        {
            return Err(Error::InvalidParameter("diag_max must be finite and in [0, 1)".into()));
        }
        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        if n_items == 0 {
            return Ok(EaseModel {
                weights: Vec::new(),
                n_items: 0,
            });
        }

        let lam = self.regularization as f64;
        let p_mat = if n_users > 0 && n_users < n_items {
            PrecisionMat::F64(compute_precision_woodbury(interactions, lam)?)
        } else if lam >= 1.0 && n_items >= 64 {
            match compute_precision_direct_f32(interactions, lam) {
                Ok(m) => PrecisionMat::F32(m),
                Err(_) => PrecisionMat::F64(compute_precision_direct(interactions, lam)?),
            }
        } else {
            PrecisionMat::F64(compute_precision_direct(interactions, lam)?)
        };

        // For EASE^R: B[i, j] = -P[i, j] / P[j, j] (i != j), B[i, i] = 0.
        // For RDLAE:  gamma[j] = max(lambda, (1 - xi) / P[j, j]) -> B = I - P * diag(gamma_eff).
        let diag: Vec<f64> = (0..n_items).map(|i| p_mat.get_lower(i, i)).collect();
        for (i, &d_i) in diag.iter().enumerate() {
            if d_i == 0.0 || !d_i.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "EASE precision matrix has invalid diagonal {d_i} at item {i}"
                )));
            }
        }
        let scale_j: Vec<f64> = match self.diag_max {
            None => diag.iter().map(|&d_j| -1.0 / d_j).collect(),
            Some(xi) => diag
                .iter()
                .map(|&d_j| {
                    let g = ((1.0 - xi as f64) / d_j).max(lam);
                    -g
                })
                .collect(),
        };
        let is_rdlae = self.diag_max.is_some();

        // Write row-major directly with zero intermediate Vec<Vec<f32>> allocations.
        // Because P is symmetric, P[i, j] == P[j, i].
        let mut weights = vec![0.0f32; n_items * n_items];
        let fill_row = |(i, row): (usize, &mut [f32])| {
            for (j, cell) in row.iter_mut().enumerate() {
                if i == j {
                    *cell = if is_rdlae {
                        (1.0 + p_mat.get_lower(i, i) * scale_j[i]).max(0.0) as f32
                    } else {
                        0.0
                    };
                } else {
                    let p_ij = if i >= j {
                        p_mat.get_lower(i, j)
                    } else {
                        p_mat.get_lower(j, i)
                    };
                    *cell = (p_ij * scale_j[j]) as f32;
                }
            }
        };

        #[cfg(feature = "parallel")]
        weights.par_chunks_mut(n_items).enumerate().for_each(fill_row);
        #[cfg(not(feature = "parallel"))]
        weights.chunks_mut(n_items).enumerate().for_each(fill_row);

        Ok(EaseModel { weights, n_items })
    }

    /// Fit **FEASE** (feature-regularized EASE, arXiv:2504.02288) with an item-item content prior `R`.
    ///
    /// Minimizes `||X - X B||_F^2 + lambda ||B||_F^2 + delta ||B - R||_F^2` subject to `diag(B) = 0`.
    /// `content_prior` is a row-major `(n_items, n_items)` matrix (e.g. TF-IDF cosine similarity).
    pub fn fit_with_prior(&self, interactions: &CsrView<'_>, content_prior: &[f32], delta: f32) -> Result<EaseModel> {
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and > 0".into()));
        }
        if !delta.is_finite() || delta < 0.0 {
            return Err(Error::InvalidParameter("delta must be finite and >= 0".into()));
        }
        let n_items = interactions.n_cols();
        if content_prior.len() != n_items * n_items {
            return Err(Error::InvalidShape(format!(
                "content_prior length {} != n_items*n_items ({})",
                content_prior.len(),
                n_items * n_items
            )));
        }
        if content_prior.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter(
                "content_prior must contain only finite values".into(),
            ));
        }
        if delta == 0.0 || n_items == 0 {
            return self.fit(interactions);
        }

        let lam_eff = (self.regularization + delta) as f64;
        let delta_f64 = delta as f64;
        let mut p_mat = compute_precision_direct(interactions, lam_eff)?;
        // `llt::inverse` populates only the lower triangle; mirror to upper before matmul.
        for j in 0..n_items {
            for i in (j + 1)..n_items {
                p_mat[(j, i)] = p_mat[(i, j)];
            }
        }

        // Unconstrained solution: B0 = I - lam_eff * P + delta * P * R
        // Enforce diag(B) = 0 via Lagrangian: B = B0 - P * diag(diag(B0) / diag(P)).
        let mut r_mat = Mat::<f64>::zeros(n_items, n_items);
        for i in 0..n_items {
            let off = i * n_items;
            for j in 0..n_items {
                r_mat[(i, j)] = content_prior[off + j] as f64;
            }
        }

        #[cfg(feature = "parallel")]
        let par = Par::rayon(0);
        #[cfg(not(feature = "parallel"))]
        let par = Par::Seq;

        let mut b0 = Mat::<f64>::zeros(n_items, n_items);
        matmul(
            b0.as_mut(),
            Accum::Replace,
            p_mat.as_ref(),
            r_mat.as_ref(),
            delta_f64,
            par,
        );
        for j in 0..n_items {
            for i in 0..n_items {
                let id_ij = if i == j { 1.0 } else { 0.0 };
                b0[(i, j)] += id_ij - lam_eff * p_mat[(i, j)];
            }
        }

        let gamma: Vec<f64> = (0..n_items).map(|j| b0[(j, j)] / p_mat[(j, j)]).collect();
        let mut weights = vec![0.0f32; n_items * n_items];
        let fill_row = |(i, row): (usize, &mut [f32])| {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = if i == j {
                    0.0
                } else {
                    (b0[(i, j)] - p_mat[(i, j)] * gamma[j]) as f32
                };
            }
        };

        #[cfg(feature = "parallel")]
        weights.par_chunks_mut(n_items).enumerate().for_each(fill_row);
        #[cfg(not(feature = "parallel"))]
        weights.chunks_mut(n_items).enumerate().for_each(fill_row);

        Ok(EaseModel { weights, n_items })
    }
}

/// Factor `mat = L L^T` in place and solve `mat * rhs = rhs` in place.
fn chol_solve_inplace(mat: &mut Mat<f64>, rhs: &mut Mat<f64>) -> Result<()> {
    let n = mat.nrows();
    let m = rhs.ncols();
    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;

    let req = cholesky_in_place_scratch::<f64>(n, par, Default::default()).or(solve_in_place_scratch::<f64>(n, m, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(mat.as_mut(), Default::default(), par, stack, Default::default()).map_err(|_| {
        Error::NumericalFailure("EASE Cholesky factorization failed: matrix is not positive definite".into())
    })?;
    solve_in_place_with_conj(mat.as_ref(), Conj::No, rhs.as_mut(), par, stack);
    Ok(())
}

enum PrecisionMat {
    F32(Mat<f32>),
    F64(Mat<f64>),
}

impl PrecisionMat {
    #[inline]
    fn get_lower(&self, row: usize, col: usize) -> f64 {
        match self {
            Self::F32(m) => m[(row, col)] as f64,
            Self::F64(m) => m[(row, col)],
        }
    }
}

/// Build CSR -> CSC transpose `(col_ptr, col_rows, col_vals)` in `O(nnz + n_items)`.
fn csr_to_csc(interactions: &CsrView<'_>) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let n_users = interactions.n_rows();
    let n_items = interactions.n_cols();
    let ip = interactions.indptr();
    let ix = interactions.indices();
    let dt = interactions.data();

    let nnz = ix.len();
    let mut col_ptr = vec![0usize; n_items + 1];
    for &col in ix {
        col_ptr[col as usize + 1] += 1;
    }
    for j in 0..n_items {
        col_ptr[j + 1] += col_ptr[j];
    }
    let mut cursor = col_ptr[..n_items].to_vec();
    let mut col_rows = vec![0u32; nnz];
    let mut col_vals = vec![0.0f32; nnz];
    for u in 0..n_users {
        let s = ip[u] as usize;
        let e = ip[u + 1] as usize;
        for idx in s..e {
            let j = ix[idx] as usize;
            let dst = cursor[j];
            cursor[j] += 1;
            col_rows[dst] = u as u32;
            col_vals[dst] = dt[idx];
        }
    }
    (col_ptr, col_rows, col_vals)
}

/// Fast `f32` Cholesky + `llt::inverse` direct precision matrix (`f64` Gram accumulation).
fn compute_precision_direct_f32(interactions: &CsrView<'_>, lam: f64) -> Result<Mat<f32>> {
    let n_items = interactions.n_cols();
    let ip = interactions.indptr();
    let ix = interactions.indices();
    let dt = interactions.data();
    let (col_ptr, col_rows, col_vals) = csr_to_csc(interactions);

    let mut gram_buf = vec![0.0f32; n_items * n_items];
    let fill_col = |(j, col): (usize, &mut [f32])| {
        let cs = col_ptr[j];
        let ce = col_ptr[j + 1];
        for p in cs..ce {
            let u = col_rows[p] as usize;
            let v_uj = col_vals[p];
            let rs = ip[u] as usize;
            let re = ip[u + 1] as usize;
            for idx in rs..re {
                let i = ix[idx] as usize;
                if i >= j {
                    col[i] += v_uj * dt[idx];
                }
            }
        }
        col[j] += lam as f32;
    };

    #[cfg(feature = "parallel")]
    gram_buf.par_chunks_exact_mut(n_items).enumerate().for_each(fill_col);
    #[cfg(not(feature = "parallel"))]
    gram_buf.chunks_exact_mut(n_items).enumerate().for_each(fill_col);

    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;

    let mut gram = MatMut::from_column_major_slice_mut(&mut gram_buf, n_items, n_items);
    let req =
        cholesky_in_place_scratch::<f32>(n_items, par, Default::default()).or(inverse_scratch::<f32>(n_items, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(gram.as_mut(), Default::default(), par, stack, Default::default())
        .map_err(|_| Error::NumericalFailure("EASE f32 Cholesky factorization failed".into()))?;
    let mut p_mat = Mat::<f32>::zeros(n_items, n_items);
    inverse(p_mat.as_mut(), gram.as_ref(), par, stack);
    Ok(p_mat)
}

/// Direct precision matrix `P = (X^T X + lambda I)^{-1}` when `n_users >= n_items`.
///
/// Uses a CSR→CSC transpose and writes the lower triangle of a single flat column-major
/// Gram buffer in parallel, then computes the inverse via `faer`'s `llt::inverse`.
/// Only the lower triangle (`i >= j`) of the returned matrix is populated.
fn compute_precision_direct(interactions: &CsrView<'_>, lam: f64) -> Result<Mat<f64>> {
    let n_items = interactions.n_cols();
    let ip = interactions.indptr();
    let ix = interactions.indices();
    let dt = interactions.data();
    let (col_ptr, col_rows, col_vals) = csr_to_csc(interactions);

    // Single flat column-major Gram buffer; fill lower triangle (i >= j) column by column.
    let mut gram_buf = vec![0.0f64; n_items * n_items];
    let fill_col = |(j, col): (usize, &mut [f64])| {
        let cs = col_ptr[j];
        let ce = col_ptr[j + 1];
        for p in cs..ce {
            let u = col_rows[p] as usize;
            let v_uj = col_vals[p] as f64;
            let rs = ip[u] as usize;
            let re = ip[u + 1] as usize;
            for idx in rs..re {
                let i = ix[idx] as usize;
                if i >= j {
                    col[i] += v_uj * dt[idx] as f64;
                }
            }
        }
        col[j] += lam;
    };

    #[cfg(feature = "parallel")]
    gram_buf.par_chunks_exact_mut(n_items).enumerate().for_each(fill_col);
    #[cfg(not(feature = "parallel"))]
    gram_buf.chunks_exact_mut(n_items).enumerate().for_each(fill_col);

    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;

    let mut gram = MatMut::from_column_major_slice_mut(&mut gram_buf, n_items, n_items);
    let req =
        cholesky_in_place_scratch::<f64>(n_items, par, Default::default()).or(inverse_scratch::<f64>(n_items, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(gram.as_mut(), Default::default(), par, stack, Default::default()).map_err(|_| {
        Error::NumericalFailure("EASE Cholesky factorization failed: matrix is not positive definite".into())
    })?;
    let mut p_mat = Mat::<f64>::zeros(n_items, n_items);
    inverse(p_mat.as_mut(), gram.as_ref(), par, stack);
    Ok(p_mat)
}

/// Woodbury identity precision matrix when `n_users < n_items`:
/// `(X^T X + lam I)^{-1} = (1/lam) * (I - X^T (lam I + X X^T)^{-1} X)`.
fn compute_precision_woodbury(interactions: &CsrView<'_>, lam: f64) -> Result<Mat<f64>> {
    let n_users = interactions.n_rows();
    let n_items = interactions.n_cols();
    let ip = interactions.indptr();
    let ix = interactions.indices();
    let dt = interactions.data();

    // Build dense X (n_users x n_items) in column-major faer::Mat<f64>.
    let mut x = Mat::<f64>::zeros(n_users, n_items);
    for u in 0..n_users {
        let s = ip[u] as usize;
        let e = ip[u + 1] as usize;
        for idx in s..e {
            x[(u, ix[idx] as usize)] += dt[idx] as f64;
        }
    }

    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;

    // K = X X^T + lam I  (n_users x n_users)
    let mut k_mat = Mat::<f64>::zeros(n_users, n_users);
    matmul(k_mat.as_mut(), Accum::Replace, x.as_ref(), x.transpose(), 1.0, par);
    for u in 0..n_users {
        k_mat[(u, u)] += lam;
    }

    // Solve K * Z = X  ->  Z = K^{-1} X  (n_users x n_items)
    let mut z = x.clone();
    chol_solve_inplace(&mut k_mat, &mut z)?;

    // P = (1/lam) * I - (1/lam) * X^T Z
    let inv_lam = 1.0 / lam;
    let mut p_mat = Mat::<f64>::zeros(n_items, n_items);
    for i in 0..n_items {
        p_mat[(i, i)] = inv_lam;
    }
    matmul(p_mat.as_mut(), Accum::Add, x.transpose(), z.as_ref(), -inv_lam, par);
    Ok(p_mat)
}

/// Fitted EASE^R item-item linear model.
#[derive(Debug, Clone)]
pub struct EaseModel {
    /// Row-major item-item weight matrix `B` of shape `(n_items, n_items)` with zero diagonal.
    pub weights: Vec<f32>,
    /// Number of items.
    pub n_items: usize,
}

impl EaseModel {
    /// Score all items using a borrowed row-major `(n_items, n_items)` weight slice without cloning.
    pub fn recommend_items_slice(
        weights: &[f32],
        n_items: usize,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let expected = n_items
            .checked_mul(n_items)
            .ok_or_else(|| Error::InvalidShape("n_items*n_items overflow".into()))?;
        if weights.len() != expected {
            return Err(Error::InvalidShape(format!(
                "weights length {} != n_items*n_items ({expected})",
                weights.len()
            )));
        }
        if user_indices.len() != user_data.len() {
            return Err(Error::InvalidShape(format!(
                "user_indices length {} != user_data length {}",
                user_indices.len(),
                user_data.len()
            )));
        }
        let mut scores = vec![0.0f32; n_items];
        for (&j_raw, &u_j) in user_indices.iter().zip(user_data.iter()) {
            if j_raw < 0 || j_raw as usize >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {j_raw} out of bounds for n_items={n_items}"
                )));
            }
            let j = j_raw as usize;
            let row = &weights[j * n_items..(j + 1) * n_items];
            simd::axpy(u_j, row, &mut scores);
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    /// Score all items for a user interaction vector `s = u * B` and return the top-`n`.
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        Self::recommend_items_slice(&self.weights, self.n_items, user_indices, user_data, n, exclude_sorted)
    }

    /// Recommend top-`n` items for `user_id` from a CSR interaction matrix.
    pub fn recommend_for_user(
        &self,
        interactions: &CsrView<'_>,
        user_id: usize,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let (idx, data) = interactions.row(user_id)?;
        self.recommend_items(idx, data, n, exclude_sorted)
    }
}
