//! GF-CF (Graph Signal Processing / Linear Graph Convolution Collaborative Filtering).
//!
//! Implements Shen et al. (CIKM 2021), *How Powerful is Graph Convolution for
//! Recommendation?*, combining an exact sparse 2-hop linear graph filter with an
//! ideal low-pass spectral filter computed via QR-stabilized randomized SVD on the
//! degree-normalized bipartite adjacency `A_norm = D_U^{-1/2} R D_I^{-1/2}`:
//!
//! ```text
//! F = alpha * (A_norm^T A_norm) + (1 - alpha) * (V_k V_k^T)
//! ```
//!
//! Never allocates a dense `n_users x n_items` or `n_items x n_items` matrix.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc, top_k_from_scores, top_k_from_scores_masked};
use crate::math::simd;

#[path = "gfcf_svd.rs"]
mod gfcf_svd;
use gfcf_svd::randomized_right_singular_vectors;

/// Builder for fitting a [`GfcfModel`].
#[derive(Debug, Clone)]
pub struct Gfcf {
    /// Number of right singular vectors `k` for the ideal low-pass filter `V_k V_k^T`.
    pub factors: usize,
    /// Mixing weight `alpha` in `[0, 1]` between 2-hop linear filter and low-pass filter.
    pub alpha: f32,
    /// Number of QR-stabilized power iterations for randomized SVD.
    pub n_iter: usize,
    /// Deterministic PRNG seed for the initial Gaussian sketch.
    pub seed: u64,
}

impl Default for Gfcf {
    fn default() -> Self {
        Self {
            factors: 64,
            alpha: 0.5,
            n_iter: 2,
            seed: 42,
        }
    }
}

impl Gfcf {
    /// Create a new [`Gfcf`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the spectral rank `factors`.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the linear vs. low-pass mixing weight `alpha` in `[0, 1]`.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the number of power iterations `n_iter` for randomized SVD.
    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha > 1.0 {
            return Err(Error::InvalidParameter("alpha must be finite and in [0, 1]".into()));
        }
        Ok(())
    }

    /// Fit a [`GfcfModel`] on `interactions` using sparse degree normalization
    /// and `faer` QR-stabilized randomized SVD.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<GfcfModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();

        if n_users == 0 || n_items == 0 {
            let empty_a = CsrMatrix::new(vec![0i64; n_users + 1], Vec::new(), Vec::new(), n_users, n_items)?;
            let empty_at = CsrMatrix::new(vec![0i64; n_items + 1], Vec::new(), Vec::new(), n_items, n_users)?;
            return Ok(GfcfModel {
                user_norm: vec![0.0f32; n_users],
                item_norm: vec![0.0f32; n_items],
                v_k: Vec::new(),
                a_norm: empty_a,
                a_norm_t: empty_at,
                n_users,
                n_items,
                n_factors: 0,
                alpha: self.alpha,
            });
        }

        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        // Compute degree normalizers D_U^{-1/2} and D_I^{-1/2}.
        let mut user_deg = vec![0.0f64; n_users];
        let mut item_deg = vec![0.0f64; n_items];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            for pos in s..e {
                let v = dt[pos] as f64;
                if v > 0.0 {
                    user_deg[u] += v;
                    item_deg[ix[pos] as usize] += v;
                }
            }
        }
        let user_norm: Vec<f32> = user_deg
            .iter()
            .map(|&d| if d > 0.0 { (1.0 / d.sqrt()) as f32 } else { 0.0 })
            .collect();
        let item_norm: Vec<f32> = item_deg
            .iter()
            .map(|&d| if d > 0.0 { (1.0 / d.sqrt()) as f32 } else { 0.0 })
            .collect();

        // Build sparse A_norm = D_U^{-1/2} R D_I^{-1/2}.
        let mut a_data = vec![0.0f32; dt.len()];
        for u in 0..n_users {
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            let du = user_norm[u];
            for pos in s..e {
                let j = ix[pos] as usize;
                a_data[pos] = dt[pos] * du * item_norm[j];
            }
        }
        let a_norm = CsrMatrix::new(ip.to_vec(), ix.to_vec(), a_data, n_users, n_items)?;
        let a_norm_t = a_norm.as_view().transpose();

        // Randomized SVD on A_norm to extract top-k right singular vectors V_k.
        let k = self.factors.min(n_users).min(n_items);
        let oversample = 10usize;
        let l = (k + oversample).min(n_users).min(n_items);

        let v_k = if self.alpha < 1.0 && k > 0 {
            randomized_right_singular_vectors(&a_norm.as_view(), &a_norm_t.as_view(), k, l, self.n_iter, self.seed)?
        } else {
            vec![0.0f32; n_items * k]
        };

        Ok(GfcfModel {
            user_norm,
            item_norm,
            v_k,
            a_norm,
            a_norm_t,
            n_users,
            n_items,
            n_factors: if self.alpha < 1.0 { k } else { 0 },
            alpha: self.alpha,
        })
    }
}

/// Fitted GF-CF graph filter model.
#[derive(Debug, Clone)]
pub struct GfcfModel {
    /// User degree normalization weights `D_U^{-1/2}` (length `n_users`).
    pub user_norm: Vec<f32>,
    /// Item degree normalization weights `D_I^{-1/2}` (length `n_items`).
    pub item_norm: Vec<f32>,
    /// Row-major right singular vectors `V_k` of shape `(n_items, n_factors)`.
    pub v_k: Vec<f32>,
    /// Degree-normalized adjacency `A_norm = D_U^{-1/2} R D_I^{-1/2}` (users x items).
    pub a_norm: CsrMatrix,
    /// Transposed normalized adjacency `A_norm^T` (items x users).
    pub a_norm_t: CsrMatrix,
    /// Number of users in the training matrix.
    pub n_users: usize,
    /// Number of items in the training matrix.
    pub n_items: usize,
    /// Number of retained singular vectors `k` (`0` when `alpha == 1.0`).
    pub n_factors: usize,
    /// Mixing weight `alpha` between sparse 2-hop filter and low-pass filter.
    pub alpha: f32,
}

impl GfcfModel {
    /// Score all items for a user interaction vector using the GFCF filter:
    /// `D_I^{-1/2} (alpha * A_norm^T A_norm + (1 - alpha) * V_k V_k^T) D_I^{1/2}`.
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

        // Validate indices and prepare degree-normalized user vector x_tilde = x * D_I^{-1/2}.
        let mut x_tilde: Vec<(usize, f32)> = Vec::with_capacity(user_indices.len());
        for (&i_raw, &v) in user_indices.iter().zip(user_data.iter()) {
            if i_raw < 0 || (i_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {i_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let i = i_raw as usize;
            x_tilde.push((i, v * self.item_norm[i]));
        }

        let mut scores = vec![0.0f32; self.n_items];

        // 1. Exact 2-hop sparse linear graph filter: alpha * (x_tilde * A_norm^T * A_norm).
        if self.alpha > 0.0 {
            let a_v = self.a_norm.as_view();
            let at_v = self.a_norm_t.as_view();
            thread_local! {
                static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<bool>, Vec<usize>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            let alpha = self.alpha;
            SCRATCH.with(|cell| -> Result<()> {
                struct ScratchGuard<'a>(&'a mut (Vec<f32>, Vec<bool>, Vec<usize>));
                impl Drop for ScratchGuard<'_> {
                    fn drop(&mut self) {
                        let (h, seen_u, touched_u) = &mut *self.0;
                        for u in touched_u.drain(..) {
                            h[u] = 0.0;
                            seen_u[u] = false;
                        }
                    }
                }

                let mut buf = cell.borrow_mut();
                let guard = ScratchGuard(&mut buf);
                let (h, seen_u, touched_u) = &mut *guard.0;
                if h.len() < self.n_users {
                    h.resize(self.n_users, 0.0);
                    seen_u.resize(self.n_users, false);
                }
                touched_u.clear();

                for &(i, val) in &x_tilde {
                    let (users, weights) = at_v.row(i)?;
                    for (&u_raw, &w) in users.iter().zip(weights.iter()) {
                        let u = u_raw as usize;
                        if u >= self.n_users {
                            return Err(Error::InvalidIndex(format!(
                                "user index {u} out of bounds for n_users={}",
                                self.n_users
                            )));
                        }
                        if !seen_u[u] {
                            seen_u[u] = true;
                            touched_u.push(u);
                        }
                        h[u] += val * w;
                    }
                }

                for u in touched_u.drain(..) {
                    let hu = h[u] * alpha;
                    h[u] = 0.0;
                    seen_u[u] = false;
                    let (items, weights) = a_v.row(u)?;
                    for (&j_raw, &w) in items.iter().zip(weights.iter()) {
                        let j = j_raw as usize;
                        if j >= self.n_items {
                            return Err(Error::InvalidIndex(format!(
                                "item index {j} out of bounds for n_items={}",
                                self.n_items
                            )));
                        }
                        scores[j] += hu * w;
                    }
                }
                Ok(())
            })?;
        }

        // 2. Ideal low-pass filter: (1 - alpha) * (x_tilde * V_k * V_k^T).
        let beta = 1.0 - self.alpha;
        if beta > 0.0 && self.n_factors > 0 {
            let k = self.n_factors;
            let mut z = vec![0.0f32; k];
            for &(i, val) in &x_tilde {
                let row = &self.v_k[i * k..(i + 1) * k];
                simd::axpy(val, row, &mut z);
            }
            for (j, s) in scores.iter_mut().enumerate() {
                let row = &self.v_k[j * k..(j + 1) * k];
                *s += beta * simd::dot(row, &z);
            }
        }

        // Multiply by D_I^{1/2} = 1 / item_norm[j] for active items.
        for (j, s) in scores.iter_mut().enumerate() {
            let inv = self.item_norm[j];
            if inv > 0.0 {
                *s /= inv;
            } else {
                *s = 0.0;
            }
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

    /// Return the top-`n` most similar items to `item_id` under the GFCF filter
    /// (excluding `item_id`).
    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let excl = [item_id as i32];
        let (ids, vals) = self.recommend_items(&excl, &[1.0], n, Some(&excl))?;
        let mut pairs: Vec<(i32, f32)> = ids.into_iter().zip(vals).collect();
        pairs.sort_unstable_by(cmp_score_desc);
        let out_ids = pairs.iter().map(|&(id, _)| id).collect();
        let out_vals = pairs.iter().map(|&(_, v)| v).collect();
        Ok((out_ids, out_vals))
    }
}

struct GfcfScratchGuard<'a>(&'a mut (Vec<f32>, Vec<bool>, Vec<usize>));

impl Drop for GfcfScratchGuard<'_> {
    fn drop(&mut self) {
        let (h, seen_u, touched_u) = &mut *self.0;
        for u in touched_u.drain(..) {
            h[u] = 0.0;
            seen_u[u] = false;
        }
    }
}

thread_local! {
    static GFCF_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<bool>, Vec<usize>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[allow(clippy::too_many_arguments)]
fn accumulate_two_hop(
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    x_tilde: &[(usize, f32)],
    mut on_score: impl FnMut(i32, f32),
) -> Result<()> {
    GFCF_SCRATCH.with(|cell| -> Result<()> {
        let mut buf = cell.borrow_mut();
        let guard = GfcfScratchGuard(&mut buf);
        let (h, seen_u, touched_u) = &mut *guard.0;
        if h.len() < n_users {
            h.resize(n_users, 0.0);
            seen_u.resize(n_users, false);
        }
        touched_u.clear();
        for &(i, val) in x_tilde {
            let (users, weights) = checked_csr_row(a_norm_t_indptr, a_norm_t_indices, a_norm_t_data, i, n_users)?;
            for (&u_raw, &w) in users.iter().zip(weights.iter()) {
                let u = u_raw as usize;
                if !seen_u[u] {
                    seen_u[u] = true;
                    touched_u.push(u);
                }
                h[u] += val * w;
            }
        }
        for u in touched_u.drain(..) {
            let hu = h[u] * alpha;
            h[u] = 0.0;
            seen_u[u] = false;
            let (items, weights) = checked_csr_row(a_norm_indptr, a_norm_indices, a_norm_data, u, n_items)?;
            for (&j_raw, &w) in items.iter().zip(weights.iter()) {
                on_score(j_raw, hu * w);
            }
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_gfcf_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    active_mask: Option<&[bool]>,
) -> Result<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidParameter("alpha must be finite and in [0, 1]".into()));
    }
    if user_norm.len() != n_users {
        return Err(Error::InvalidShape(format!(
            "user_norm length {} != n_users ({n_users})",
            user_norm.len()
        )));
    }
    if item_norm.len() != n_items {
        return Err(Error::InvalidShape(format!(
            "item_norm length {} != n_items ({n_items})",
            item_norm.len()
        )));
    }
    if 1.0 - alpha > 0.0 && n_factors > 0 {
        let expected_vk = n_items
            .checked_mul(n_factors)
            .ok_or_else(|| Error::CapacityExceeded("v_k size overflow".into()))?;
        if v_k.len() != expected_vk {
            return Err(Error::InvalidShape(format!(
                "v_k length {} != {n_items} * {n_factors}",
                v_k.len()
            )));
        }
    }
    let expected_users = n_users
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_users + 1 overflow".into()))?;
    if a_norm_indptr.len() != expected_users {
        return Err(Error::InvalidShape(format!(
            "a_norm_indptr length {} != n_users + 1 ({expected_users})",
            a_norm_indptr.len(),
        )));
    }
    if a_norm_indices.len() != a_norm_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "a_norm_indices length ({}) != a_norm_data length ({})",
            a_norm_indices.len(),
            a_norm_data.len()
        )));
    }
    let expected_items = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if a_norm_t_indptr.len() != expected_items {
        return Err(Error::InvalidShape(format!(
            "a_norm_t_indptr length {} != n_items + 1 ({expected_items})",
            a_norm_t_indptr.len(),
        )));
    }
    if a_norm_t_indices.len() != a_norm_t_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "a_norm_t_indices length ({}) != a_norm_t_data length ({})",
            a_norm_t_indices.len(),
            a_norm_t_data.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask length {} != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

/// Score all items for a user interaction vector from borrowed GF-CF slices.
#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut x_tilde: Vec<(usize, f32)> = Vec::with_capacity(user_indices.len());
    for (&i_raw, &v) in user_indices.iter().zip(user_data.iter()) {
        if i_raw < 0 || (i_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {i_raw} out of bounds for n_items={n_items}"
            )));
        }
        let i = i_raw as usize;
        x_tilde.push((i, v * item_norm[i]));
    }

    let mut scores = vec![0.0f32; n_items];
    if alpha > 0.0 {
        accumulate_two_hop(
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            &x_tilde,
            |j, delta| scores[j as usize] += delta,
        )?;
    }

    let beta = 1.0 - alpha;
    if beta > 0.0 && n_factors > 0 {
        let mut z = vec![0.0f32; n_factors];
        for &(i, val) in &x_tilde {
            simd::axpy(val, &v_k[i * n_factors..(i + 1) * n_factors], &mut z);
        }
        for (j, s) in scores.iter_mut().enumerate() {
            *s += beta * simd::dot(&v_k[j * n_factors..(j + 1) * n_factors], &z);
        }
    }

    for (j, s) in scores.iter_mut().enumerate() {
        let inv = item_norm[j];
        if inv > 0.0 {
            *s /= inv;
        } else {
            *s = 0.0;
        }
    }
    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

/// Recommend top-`n` items for a batch of users from borrowed GF-CF and interaction CSR slices.
#[allow(clippy::too_many_arguments)]
pub fn gfcf_recommend_batch_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    fit_indptr: &[i64],
    fit_indices: &[i32],
    fit_data: &[f32],
    user_ids: &[usize],
    n: usize,
    exclude_seen: bool,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    validate_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if fit_indices.len() != fit_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "fit_indices length ({}) != fit_data length ({})",
            fit_indices.len(),
            fit_data.len()
        )));
    }
    let work = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        let (idx, val) = checked_csr_row(fit_indptr, fit_indices, fit_data, uid, n_items)?;
        let excl = if exclude_seen { Some(idx) } else { None };
        gfcf_recommend_from_slices(
            user_norm,
            item_norm,
            v_k,
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            n_factors,
            idx,
            val,
            n,
            excl,
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    let out: Result<Vec<_>> = user_ids.par_iter().map(work).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Result<Vec<_>> = user_ids.iter().map(work).collect();
    out
}

/// Return the top-`n` most similar items to `item_id` from borrowed GF-CF slices.
#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let excl = [item_id as i32];
    gfcf_recommend_from_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        &excl,
        &[1.0],
        n,
        Some(&excl),
        active_mask,
    )
}

/// Return top-`n` similar items for a batch of `item_ids` from borrowed GF-CF slices.
#[allow(clippy::too_many_arguments)]
pub fn gfcf_similar_items_batch_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    validate_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        active_mask,
    )?;
    let work = |&item_id: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        gfcf_similar_items_from_slices(
            user_norm,
            item_norm,
            v_k,
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            n_factors,
            item_id,
            n,
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    let out: Result<Vec<_>> = item_ids.par_iter().map(work).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Result<Vec<_>> = item_ids.iter().map(work).collect();
    out
}

/// Compute exact GF-CF scores only for `candidate_ids`, preserving order and duplicates.
#[allow(clippy::too_many_arguments)]
pub fn gfcf_score_candidates_from_slices(
    user_norm: &[f32],
    item_norm: &[f32],
    v_k: &[f32],
    a_norm_indptr: &[i64],
    a_norm_indices: &[i32],
    a_norm_data: &[f32],
    a_norm_t_indptr: &[i64],
    a_norm_t_indices: &[i32],
    a_norm_t_data: &[f32],
    alpha: f32,
    n_users: usize,
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    validate_gfcf_slices(
        user_norm,
        item_norm,
        v_k,
        a_norm_indptr,
        a_norm_indices,
        a_norm_data,
        a_norm_t_indptr,
        a_norm_t_indices,
        a_norm_t_data,
        alpha,
        n_users,
        n_items,
        n_factors,
        None,
    )?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    let mut x_tilde: Vec<(usize, f32)> = Vec::with_capacity(user_indices.len());
    for (&i_raw, &v) in user_indices.iter().zip(user_data.iter()) {
        if i_raw < 0 || (i_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {i_raw} out of bounds for n_items={n_items}"
            )));
        }
        let i = i_raw as usize;
        x_tilde.push((i, v * item_norm[i]));
    }
    let mut cand_scores: ahash::AHashMap<i32, f32> = ahash::AHashMap::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        cand_scores.entry(cid).or_insert(0.0);
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }

    if alpha > 0.0 {
        accumulate_two_hop(
            a_norm_indptr,
            a_norm_indices,
            a_norm_data,
            a_norm_t_indptr,
            a_norm_t_indices,
            a_norm_t_data,
            alpha,
            n_users,
            n_items,
            &x_tilde,
            |j, delta| {
                if let Some(acc) = cand_scores.get_mut(&j) {
                    *acc += delta;
                }
            },
        )?;
    }

    let beta = 1.0 - alpha;
    let z = if beta > 0.0 && n_factors > 0 {
        let mut z_vec = vec![0.0f32; n_factors];
        for &(i, val) in &x_tilde {
            simd::axpy(val, &v_k[i * n_factors..(i + 1) * n_factors], &mut z_vec);
        }
        Some(z_vec)
    } else {
        None
    };

    let mut out = Vec::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        let j = cid as usize;
        let inv = item_norm[j];
        let val = if inv > 0.0 {
            let mut s = cand_scores[&cid];
            if let Some(ref z_vec) = z {
                s += beta * simd::dot(&v_k[j * n_factors..(j + 1) * n_factors], z_vec);
            }
            s / inv
        } else {
            0.0
        };
        out.push(val);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "gfcf_tests.rs"]
mod tests;
