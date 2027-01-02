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

#[derive(Debug, Clone)]
pub struct Ease {
    pub regularization: f32,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn regularization(mut self, regularization: f32) -> Self {
        self.regularization = regularization;
        self
    }

    pub fn diag_max(mut self, diag_max: Option<f32>) -> Self {
        self.diag_max = diag_max;
        self
    }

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
        let precision = if n_users > 0 && n_users < n_items {
            Precision::F64(precision_woodbury(interactions, lam)?)
        } else if lam >= 1.0 && n_items >= 64 {
            match precision_direct_f32(interactions, lam) {
                Ok(m) => Precision::F32(m),
                Err(_) => Precision::F64(precision_direct_f64(interactions, lam)?),
            }
        } else {
            Precision::F64(precision_direct_f64(interactions, lam)?)
        };

        let mut col_scale = Vec::with_capacity(n_items);
        for j in 0..n_items {
            let d_j = precision.sym(j, j);
            if d_j == 0.0 || !d_j.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "EASE precision matrix has invalid diagonal {d_j} at item {j}"
                )));
            }
            let s = match self.diag_max {
                None => -1.0 / d_j,
                Some(xi) => -((1.0 - xi as f64) / d_j).max(lam),
            };
            col_scale.push(s);
        }

        let relax_diag = self.diag_max.is_some();
        let mut weights = vec![0.0f32; n_items * n_items];
        let build_row = |(i, row): (usize, &mut [f32])| {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = if i == j {
                    if relax_diag {
                        (1.0 + precision.sym(i, i) * col_scale[i]).max(0.0) as f32
                    } else {
                        0.0
                    }
                } else {
                    (precision.sym(i, j) * col_scale[j]) as f32
                };
            }
        };

        #[cfg(feature = "parallel")]
        weights.par_chunks_mut(n_items).enumerate().for_each(build_row);
        #[cfg(not(feature = "parallel"))]
        weights.chunks_mut(n_items).enumerate().for_each(build_row);

        Ok(EaseModel { weights, n_items })
    }

    pub fn fit_with_prior(&self, interactions: &CsrView<'_>, content_prior: &[f32], delta: f32) -> Result<EaseModel> {
        if !self.regularization.is_finite() || self.regularization <= 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and > 0".into()));
        }
        if !delta.is_finite() || delta < 0.0 {
            return Err(Error::InvalidParameter("delta must be finite and >= 0".into()));
        }
        let n_items = interactions.n_cols();
        let expected = n_items
            .checked_mul(n_items)
            .ok_or_else(|| Error::InvalidShape("n_items*n_items overflow".into()))?;
        if content_prior.len() != expected {
            return Err(Error::InvalidShape(format!(
                "content_prior length {} != n_items*n_items ({expected})",
                content_prior.len()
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
        let mut p_mat = precision_direct_f64(interactions, lam_eff)?;
        // Mirror lower triangle populated by llt::inverse into upper triangle before matmul.
        for c in 0..n_items {
            for r in (c + 1)..n_items {
                p_mat[(c, r)] = p_mat[(r, c)];
            }
        }

        let mut prior_mat = Mat::<f64>::zeros(n_items, n_items);
        for i in 0..n_items {
            let row_slice = &content_prior[i * n_items..(i + 1) * n_items];
            for (j, &val) in row_slice.iter().enumerate() {
                prior_mat[(i, j)] = val as f64;
            }
        }

        let mut b0 = Mat::<f64>::zeros(n_items, n_items);
        matmul(
            b0.as_mut(),
            Accum::Replace,
            p_mat.as_ref(),
            prior_mat.as_ref(),
            delta as f64,
            faer_par(),
        );
        for j in 0..n_items {
            for i in 0..n_items {
                let eye = if i == j { 1.0 } else { 0.0 };
                b0[(i, j)] += eye - lam_eff * p_mat[(i, j)];
            }
        }

        let gamma: Vec<f64> = (0..n_items).map(|j| b0[(j, j)] / p_mat[(j, j)]).collect();
        let mut weights = vec![0.0f32; n_items * n_items];
        let build_row = |(i, row): (usize, &mut [f32])| {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = if i == j {
                    0.0
                } else {
                    (b0[(i, j)] - p_mat[(i, j)] * gamma[j]) as f32
                };
            }
        };

        #[cfg(feature = "parallel")]
        weights.par_chunks_mut(n_items).enumerate().for_each(build_row);
        #[cfg(not(feature = "parallel"))]
        weights.chunks_mut(n_items).enumerate().for_each(build_row);

        Ok(EaseModel { weights, n_items })
    }
}

#[inline]
fn faer_par() -> Par {
    #[cfg(feature = "parallel")]
    {
        Par::rayon(0)
    }
    #[cfg(not(feature = "parallel"))]
    {
        Par::Seq
    }
}

enum Precision {
    F32(Mat<f32>),
    F64(Mat<f64>),
}

impl Precision {
    #[inline]
    fn sym(&self, i: usize, j: usize) -> f64 {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        match self {
            Self::F32(m) => m[(r, c)] as f64,
            Self::F64(m) => m[(r, c)],
        }
    }
}

fn csc_columns(view: &CsrView<'_>) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let (n_users, n_items) = (view.n_rows(), view.n_cols());
    let (ip, ix, dt) = (view.indptr(), view.indices(), view.data());
    let mut ptr = vec![0usize; n_items + 1];
    for &c in ix {
        ptr[c as usize + 1] += 1;
    }
    for j in 0..n_items {
        ptr[j + 1] += ptr[j];
    }
    let mut pos = ptr[..n_items].to_vec();
    let mut rows = vec![0u32; ix.len()];
    let mut vals = vec![0.0f32; ix.len()];
    for u in 0..n_users {
        for idx in ip[u] as usize..ip[u + 1] as usize {
            let j = ix[idx] as usize;
            let dst = pos[j];
            pos[j] += 1;
            rows[dst] = u as u32;
            vals[dst] = dt[idx];
        }
    }
    (ptr, rows, vals)
}

fn precision_direct_f32(view: &CsrView<'_>, lam: f64) -> Result<Mat<f32>> {
    let n_items = view.n_cols();
    let (ip, ix, dt) = (view.indptr(), view.indices(), view.data());
    let (col_ptr, col_rows, col_vals) = csc_columns(view);
    let mut gram = vec![0.0f32; n_items * n_items];

    let fill = |(j, col): (usize, &mut [f32])| {
        for p in col_ptr[j]..col_ptr[j + 1] {
            let u = col_rows[p] as usize;
            let v_uj = col_vals[p];
            for idx in ip[u] as usize..ip[u + 1] as usize {
                let i = ix[idx] as usize;
                if i >= j {
                    col[i] += v_uj * dt[idx];
                }
            }
        }
        col[j] += lam as f32;
    };
    #[cfg(feature = "parallel")]
    gram.par_chunks_exact_mut(n_items).enumerate().for_each(fill);
    #[cfg(not(feature = "parallel"))]
    gram.chunks_exact_mut(n_items).enumerate().for_each(fill);

    let par = faer_par();
    let mut g_mat = MatMut::from_column_major_slice_mut(&mut gram, n_items, n_items);
    let req =
        cholesky_in_place_scratch::<f32>(n_items, par, Default::default()).or(inverse_scratch::<f32>(n_items, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(g_mat.as_mut(), Default::default(), par, stack, Default::default())
        .map_err(|_| Error::NumericalFailure("EASE f32 Cholesky factorization failed".into()))?;
    let mut p_mat = Mat::<f32>::zeros(n_items, n_items);
    inverse(p_mat.as_mut(), g_mat.as_ref(), par, stack);
    Ok(p_mat)
}

fn precision_direct_f64(view: &CsrView<'_>, lam: f64) -> Result<Mat<f64>> {
    let n_items = view.n_cols();
    let (ip, ix, dt) = (view.indptr(), view.indices(), view.data());
    let (col_ptr, col_rows, col_vals) = csc_columns(view);
    let mut gram = vec![0.0f64; n_items * n_items];

    let fill = |(j, col): (usize, &mut [f64])| {
        for p in col_ptr[j]..col_ptr[j + 1] {
            let u = col_rows[p] as usize;
            let v_uj = col_vals[p] as f64;
            for idx in ip[u] as usize..ip[u + 1] as usize {
                let i = ix[idx] as usize;
                if i >= j {
                    col[i] += v_uj * dt[idx] as f64;
                }
            }
        }
        col[j] += lam;
    };
    #[cfg(feature = "parallel")]
    gram.par_chunks_exact_mut(n_items).enumerate().for_each(fill);
    #[cfg(not(feature = "parallel"))]
    gram.chunks_exact_mut(n_items).enumerate().for_each(fill);

    let par = faer_par();
    let mut g_mat = MatMut::from_column_major_slice_mut(&mut gram, n_items, n_items);
    let req =
        cholesky_in_place_scratch::<f64>(n_items, par, Default::default()).or(inverse_scratch::<f64>(n_items, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);

    cholesky_in_place(g_mat.as_mut(), Default::default(), par, stack, Default::default()).map_err(|_| {
        Error::NumericalFailure("EASE Cholesky factorization failed: matrix is not positive definite".into())
    })?;
    let mut p_mat = Mat::<f64>::zeros(n_items, n_items);
    inverse(p_mat.as_mut(), g_mat.as_ref(), par, stack);
    Ok(p_mat)
}

fn precision_woodbury(view: &CsrView<'_>, lam: f64) -> Result<Mat<f64>> {
    let (n_users, n_items) = (view.n_rows(), view.n_cols());
    let (ip, ix, dt) = (view.indptr(), view.indices(), view.data());
    let mut x = Mat::<f64>::zeros(n_users, n_items);
    for u in 0..n_users {
        for idx in ip[u] as usize..ip[u + 1] as usize {
            x[(u, ix[idx] as usize)] += dt[idx] as f64;
        }
    }

    let par = faer_par();
    let mut k_mat = Mat::<f64>::zeros(n_users, n_users);
    matmul(k_mat.as_mut(), Accum::Replace, x.as_ref(), x.transpose(), 1.0, par);
    for u in 0..n_users {
        k_mat[(u, u)] += lam;
    }

    let mut z = x.clone();
    let req = cholesky_in_place_scratch::<f64>(n_users, par, Default::default())
        .or(solve_in_place_scratch::<f64>(n_users, n_items, par));
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    cholesky_in_place(k_mat.as_mut(), Default::default(), par, stack, Default::default()).map_err(|_| {
        Error::NumericalFailure("EASE Cholesky factorization failed: matrix is not positive definite".into())
    })?;
    solve_in_place_with_conj(k_mat.as_ref(), Conj::No, z.as_mut(), par, stack);

    let inv_lam = 1.0 / lam;
    let mut p_mat = Mat::<f64>::zeros(n_items, n_items);
    for i in 0..n_items {
        p_mat[(i, i)] = inv_lam;
    }
    matmul(p_mat.as_mut(), Accum::Add, x.transpose(), z.as_ref(), -inv_lam, par);
    Ok(p_mat)
}

#[derive(Debug, Clone)]
pub struct EaseModel {
    pub weights: Vec<f32>,
    pub n_items: usize,
}

impl EaseModel {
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
        for (&j_raw, &val) in user_indices.iter().zip(user_data) {
            if j_raw < 0 || (j_raw as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {j_raw} out of bounds for n_items={n_items}"
                )));
            }
            let j = j_raw as usize;
            simd::axpy(val, &weights[j * n_items..(j + 1) * n_items], &mut scores);
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        Self::recommend_items_slice(&self.weights, self.n_items, user_indices, user_data, n, exclude_sorted)
    }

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
