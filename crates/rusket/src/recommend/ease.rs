//! Embarrassingly Shallow Autoencoders (EASE^R) collaborative filtering.
//!
//! Builds column-major `faer::Mat<f64>` directly, uses fallible in-place
//! Cholesky (zero `.expect()`), and applies the Woodbury identity shortcut
//! when `n_users < n_items` for lower asymptotic complexity.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::cholesky::llt::solve::{solve_in_place_scratch, solve_in_place_with_conj};
use faer::linalg::matmul::matmul;
use faer::{Accum, Conj, Mat, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd;

/// Builder for fitting an [`EaseModel`].
#[derive(Debug, Clone)]
pub struct Ease {
    /// L2 regularization strength `lambda > 0`.
    pub regularization: f32,
}

impl Default for Ease {
    fn default() -> Self {
        Self {
            regularization: 500.0,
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

    /// Fit the closed-form EASE^R item-item weight matrix `B`.
    ///
    /// Automatically uses the Woodbury identity when `n_users < n_items` to
    /// factor an `n_users x n_users` matrix instead of `n_items x n_items`.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<EaseModel> {
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter(
                "regularization must be finite and > 0".into(),
            ));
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
            compute_precision_woodbury(interactions, lam)?
        } else {
            compute_precision_direct(interactions, lam)?
        };

        // B[i, j] = -P[i, j] / P[j, j] for i != j, and B[i, i] = 0.
        // Column-major read of p_mat avoids strided cache misses.
        let neg_diag: Vec<f64> = (0..n_items).map(|i| -p_mat[(i, i)]).collect();
        for (i, &nd) in neg_diag.iter().enumerate() {
            if nd == 0.0 || !nd.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "EASE precision matrix has invalid diagonal {nd} at item {i}"
                )));
            }
        }

        let mut weights = vec![0.0f32; n_items * n_items];
        let build_col = |(j, nd_j): (usize, f64)| -> Vec<f32> {
            let mut col = vec![0.0f32; n_items];
            for i in 0..n_items {
                if i != j {
                    col[i] = (p_mat[(i, j)] / nd_j) as f32;
                }
            }
            col
        };

        #[cfg(feature = "parallel")]
        let cols: Vec<Vec<f32>> = neg_diag
            .par_iter()
            .enumerate()
            .map(|(j, &nd_j)| build_col((j, nd_j)))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let cols: Vec<Vec<f32>> = neg_diag
            .iter()
            .enumerate()
            .map(|(j, &nd_j)| build_col((j, nd_j)))
            .collect();

        for (j, col) in cols.into_iter().enumerate() {
            for i in 0..n_items {
                weights[i * n_items + j] = col[i];
            }
        }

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

    let req = cholesky_in_place_scratch::<f64>(n, par, Default::default())
        .or(solve_in_place_scratch::<f64>(n, m, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(mat.as_mut(), Default::default(), par, stack, Default::default()).map_err(
        |_| {
            Error::NumericalFailure(
                "EASE Cholesky factorization failed: matrix is not positive definite".into(),
            )
        },
    )?;
    solve_in_place_with_conj(mat.as_ref(), Conj::No, rhs.as_mut(), par, stack);
    Ok(())
}

/// Direct precision matrix `P = (X^T X + lambda I)^{-1}` when `n_users >= n_items`.
fn compute_precision_direct(interactions: &CsrView<'_>, lam: f64) -> Result<Mat<f64>> {
    let n_users = interactions.n_rows();
    let n_items = interactions.n_cols();
    let ip = interactions.indptr();
    let ix = interactions.indices();
    let dt = interactions.data();

    let mut gram = Mat::<f64>::zeros(n_items, n_items);
    for u in 0..n_users {
        let s = ip[u] as usize;
        let e = ip[u + 1] as usize;
        for a in s..e {
            let i = ix[a] as usize;
            let vi = dt[a] as f64;
            for b in a..e {
                let j = ix[b] as usize;
                let prod = vi * dt[b] as f64;
                if i <= j {
                    gram[(j, i)] += prod;
                } else {
                    gram[(i, j)] += prod;
                }
            }
        }
    }
    for i in 0..n_items {
        gram[(i, i)] += lam;
    }

    let mut p_mat = Mat::<f64>::identity(n_items, n_items);
    chol_solve_inplace(&mut gram, &mut p_mat)?;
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
    matmul(
        p_mat.as_mut(),
        Accum::Add,
        x.transpose(),
        z.as_ref(),
        -inv_lam,
        par,
    );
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
    /// Score all items for a user interaction vector `s = u * B` and return the top-`n`.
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
        let n_items = self.n_items;
        let mut scores = vec![0.0f32; n_items];
        for (&j_raw, &u_j) in user_indices.iter().zip(user_data.iter()) {
            if j_raw < 0 || j_raw as usize >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {j_raw} out of bounds for n_items={n_items}"
                )));
            }
            let j = j_raw as usize;
            let row = &self.weights[j * n_items..(j + 1) * n_items];
            simd::axpy(u_j, row, &mut scores);
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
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
