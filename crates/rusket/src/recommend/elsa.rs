//! ELSA (Scalable Linear Shallow Autoencoders for Collaborative Filtering).
//!
//! Implements Vančura et al. (RecSys 2022), parameterizing a low-rank
//! zero-diagonal linear autoencoder as:
//!
//! ```text
//! W = A A^T - diag(A A^T) = A A^T - I   (with unit-row-normalized A)
//! ```
//!
//! Requires only `O(n_items * rank)` memory and scores users in `O(n_items * rank)`
//! time via `score(u) = A (A^T x_u) - x_u`.

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{checked_csr_row, cmp_score_desc, top_k_from_scores, top_k_from_scores_masked};
use crate::math::simd;

/// Builder for fitting an [`ElsaModel`].
#[derive(Debug, Clone)]
pub struct Elsa {
    /// Latent rank `k` of the low-rank item factor matrix `A`.
    pub factors: usize,
    /// Number of training epochs over all users.
    pub iterations: usize,
    /// Adam learning rate.
    pub learning_rate: f32,
    /// Mini-batch size (number of users per gradient step).
    pub batch_size: usize,
    /// Deterministic PRNG seed for initialization and batch shuffling.
    pub seed: u64,
}

impl Default for Elsa {
    fn default() -> Self {
        Self {
            factors: 64,
            iterations: 5,
            learning_rate: 0.01,
            batch_size: 1024,
            seed: 42,
        }
    }
}

impl Elsa {
    /// Create a new [`Elsa`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the latent rank `factors`.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the number of training epochs `iterations`.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the Adam learning rate.
    pub fn learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the mini-batch size.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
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
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if self.batch_size == 0 {
            return Err(Error::InvalidParameter("batch_size must be > 0".into()));
        }
        Ok(())
    }

    /// Fit an [`ElsaModel`] on `interactions` using mini-batch Adam over
    /// normalized cosine MSE loss with unit-row projection.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<ElsaModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let rank = self.factors.min(n_items.max(1));

        if n_items == 0 || n_users == 0 {
            return Ok(ElsaModel {
                factors: vec![0.0f32; n_items * rank],
                n_items,
                n_factors: rank,
            });
        }

        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        // Initialize item embedding matrix A (n_items x rank, row-major) deterministically.
        let mut rng = XorShift64::new(self.seed);
        let total = n_items * rank;
        let mut a = vec![0.0f32; total];
        for v in &mut a {
            *v = rng.next_f32() * 2.0 - 1.0;
        }
        normalize_rows_slice(&mut a, rank);

        // Adam first and second moment buffers (n_items x rank, row-major).
        let mut m1 = vec![0.0f32; total];
        let mut m2 = vec![0.0f32; total];
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let mut step = 0u32;

        // Precompute L2 row norms for each user (for cosine-normalized inputs).
        let user_inv_norm: Vec<f32> = (0..n_users)
            .map(|u| {
                let s = ip[u] as usize;
                let e = ip[u + 1] as usize;
                let sq: f64 = dt[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
                if sq > 0.0 { (1.0 / sq.sqrt()) as f32 } else { 0.0 }
            })
            .collect();

        // Active (non-empty) users only.
        let mut order: Vec<usize> = (0..n_users).filter(|&u| user_inv_norm[u] > 0.0).collect();
        if order.is_empty() {
            return Ok(ElsaModel {
                factors: a,
                n_items,
                n_factors: rank,
            });
        }

        #[cfg(feature = "parallel")]
        let par = Par::rayon(0);
        #[cfg(not(feature = "parallel"))]
        let par = Par::Seq;

        let bs_max = self.batch_size.min(order.len());
        let mut grad = vec![0.0f32; total];
        let mut z = vec![0.0f32; bs_max * rank];
        let mut t_buf = vec![0.0f32; bs_max * rank];
        let mut g_a = vec![0.0f32; rank * rank];
        let mut g_z = vec![0.0f32; rank * rank];

        for _epoch in 0..self.iterations {
            rng.shuffle(&mut order);

            for chunk in order.chunks(self.batch_size) {
                let bs = chunk.len();
                let inv_bs = 1.0 / bs as f32;
                let z_slice = &mut z[..bs * rank];
                let t_slice = &mut t_buf[..bs * rank];

                // 1. Z = X_B * A  (bs x rank) via parallel sparse row accumulation.
                let build_z = |(b, z_row): (usize, &mut [f32])| {
                    z_row.fill(0.0);
                    let u = chunk[b];
                    let norm = user_inv_norm[u];
                    let s = ip[u] as usize;
                    let e = ip[u + 1] as usize;
                    for pos in s..e {
                        let item = ix[pos] as usize;
                        let val = dt[pos] * norm;
                        simd::axpy(val, &a[item * rank..(item + 1) * rank], z_row);
                    }
                };
                #[cfg(feature = "parallel")]
                z_slice.par_chunks_exact_mut(rank).enumerate().for_each(build_z);
                #[cfg(not(feature = "parallel"))]
                z_slice.chunks_exact_mut(rank).enumerate().for_each(build_z);

                // Algebraic identity eliminating the dense (bs x n_items) residual matrix:
                //   R^T Z + X_B^T (R A) = A (Z^T Z) + X_B^T (Z (A^T A - 4 I))
                // Complexity drops from O(bs * n_items * rank) to O(nnz_batch * rank + (bs + n_items) * rank^2).
                let a_ref = MatRef::from_row_major_slice(&a, n_items, rank);
                let z_ref = MatRef::from_row_major_slice(z_slice, bs, rank);

                // 2. G_A = A^T A - 4 I  and  G_Z = Z^T Z  (rank x rank)
                let mut g_a_mat = MatMut::from_row_major_slice_mut(&mut g_a, rank, rank);
                matmul(g_a_mat.as_mut(), Accum::Replace, a_ref.transpose(), a_ref, 1.0f32, par);
                for k in 0..rank {
                    g_a[k * rank + k] -= 4.0;
                }
                let mut g_z_mat = MatMut::from_row_major_slice_mut(&mut g_z, rank, rank);
                matmul(g_z_mat.as_mut(), Accum::Replace, z_ref.transpose(), z_ref, 1.0f32, par);

                // 3. T = Z * G_A  (bs x rank)  and  grad = inv_bs * (A * G_Z)  (n_items x rank)
                let g_a_ref = MatRef::from_row_major_slice(&g_a, rank, rank);
                let mut t_mat = MatMut::from_row_major_slice_mut(t_slice, bs, rank);
                matmul(t_mat.as_mut(), Accum::Replace, z_ref, g_a_ref, 1.0f32, par);

                let g_z_ref = MatRef::from_row_major_slice(&g_z, rank, rank);
                let mut grad_mat = MatMut::from_row_major_slice_mut(&mut grad, n_items, rank);
                matmul(grad_mat.as_mut(), Accum::Replace, a_ref, g_z_ref, inv_bs, par);

                // 4. Sparse accumulation: grad += inv_bs * X_B^T * T
                for (b, &u) in chunk.iter().enumerate() {
                    let norm = user_inv_norm[u];
                    let s = ip[u] as usize;
                    let e = ip[u + 1] as usize;
                    let t_row = &t_slice[b * rank..(b + 1) * rank];
                    for pos in s..e {
                        let item = ix[pos] as usize;
                        let val = dt[pos] * norm * inv_bs;
                        simd::axpy(val, t_row, &mut grad[item * rank..(item + 1) * rank]);
                    }
                }

                // 5. Parallel Adam update + unit-row projection.
                step = step.saturating_add(1);
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                let lr_t = self.learning_rate * (bc2.sqrt() / bc1);
                let one_minus_b1 = 1.0 - beta1;
                let one_minus_b2 = 1.0 - beta2;

                type AdamRow<'a> = (&'a mut [f32], (&'a mut [f32], (&'a mut [f32], &'a [f32])));
                let update_item = |(a_row, (m1_row, (m2_row, g_row))): AdamRow<'_>| {
                    for k in 0..rank {
                        let g = g_row[k];
                        let m1_v = beta1 * m1_row[k] + one_minus_b1 * g;
                        let m2_v = beta2 * m2_row[k] + one_minus_b2 * (g * g);
                        m1_row[k] = m1_v;
                        m2_row[k] = m2_v;
                        a_row[k] -= lr_t * m1_v / (m2_v.sqrt() + eps);
                    }
                    let sq = simd::dot(a_row, a_row) as f64;
                    if sq > 1e-24 && sq.is_finite() {
                        let inv = (1.0 / sq.sqrt()) as f32;
                        for v in a_row.iter_mut() {
                            *v *= inv;
                        }
                    }
                };
                #[cfg(feature = "parallel")]
                a.par_chunks_exact_mut(rank)
                    .zip(
                        m1.par_chunks_exact_mut(rank)
                            .zip(m2.par_chunks_exact_mut(rank).zip(grad.par_chunks_exact(rank))),
                    )
                    .for_each(update_item);
                #[cfg(not(feature = "parallel"))]
                a.chunks_exact_mut(rank)
                    .zip(
                        m1.chunks_exact_mut(rank)
                            .zip(m2.chunks_exact_mut(rank).zip(grad.chunks_exact(rank))),
                    )
                    .for_each(update_item);
            }
        }

        normalize_rows_slice(&mut a, rank);

        Ok(ElsaModel {
            factors: a,
            n_items,
            n_factors: rank,
        })
    }
}

/// Unit-L2-normalize each row of a flat row-major slice in place.
fn normalize_rows_slice(data: &mut [f32], n_cols: usize) {
    let norm_row = |row: &mut [f32]| {
        let sq = simd::dot(row, row) as f64;
        if sq > 1e-24 && sq.is_finite() {
            let inv = (1.0 / sq.sqrt()) as f32;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    };
    #[cfg(feature = "parallel")]
    data.par_chunks_exact_mut(n_cols).for_each(norm_row);
    #[cfg(not(feature = "parallel"))]
    data.chunks_exact_mut(n_cols).for_each(norm_row);
}

/// Fitted ELSA low-rank linear autoencoder model.
#[derive(Debug, Clone)]
pub struct ElsaModel {
    /// Row-major unit-normalized item factor matrix `A` of shape `(n_items, n_factors)`.
    pub factors: Vec<f32>,
    /// Number of items.
    pub n_items: usize,
    /// Embedding rank `n_factors`.
    pub n_factors: usize,
}

impl ElsaModel {
    /// Score all items for a user interaction vector in `O(n_items * rank)`:
    /// `score(u) = A (A^T x_u) - x_u`.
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
        if n == 0 || self.n_items == 0 || self.n_factors == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let k = self.n_factors;
        let mut z = vec![0.0f32; k];
        for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
            if i_raw < 0 || (i_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {i_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let i = i_raw as usize;
            let row = &self.factors[i * k..(i + 1) * k];
            simd::axpy(u_i, row, &mut z);
        }

        let mut scores = vec![0.0f32; self.n_items];
        for (i, s) in scores.iter_mut().enumerate() {
            let row = &self.factors[i * k..(i + 1) * k];
            *s = simd::dot(row, &z);
        }
        // Subtract diagonal term (diag(A A^T) = 1).
        for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
            scores[i_raw as usize] -= u_i;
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

    /// Return the top-`n` most similar items to `item_id` using cosine similarity
    /// between unit-normalized rows of `A` (excluding `item_id`).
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

        let k = self.n_factors;
        let query = &self.factors[item_id * k..(item_id + 1) * k];
        let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(self.n_items - 1);
        for i in 0..self.n_items {
            if i == item_id {
                continue;
            }
            let row = &self.factors[i * k..(i + 1) * k];
            let s = simd::dot(query, row);
            if s.is_finite() {
                candidates.push((i as i32, s));
            }
        }
        if candidates.len() > n {
            candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
            candidates.truncate(n);
        }
        candidates.sort_unstable_by(cmp_score_desc);
        let ids = candidates.iter().map(|&(id, _)| id).collect();
        let vals = candidates.iter().map(|&(_, s)| s).collect();
        Ok((ids, vals))
    }
}

fn validate_elsa_slices(factors: &[f32], n_items: usize, n_factors: usize, active_mask: Option<&[bool]>) -> Result<()> {
    let expected = n_items
        .checked_mul(n_factors)
        .ok_or_else(|| Error::CapacityExceeded("factors size overflow".into()))?;
    if factors.len() != expected {
        return Err(Error::InvalidShape(format!(
            "factors length {} != {n_items} * {n_factors}",
            factors.len()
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

/// Score all items from a borrowed ELSA factor slice (`score(u) = A (A^T x_u) - x_u`).
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_elsa_slices(factors, n_items, n_factors, active_mask)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 || n_factors == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut z = vec![0.0f32; n_factors];
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
        if i_raw < 0 || (i_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {i_raw} out of bounds for n_items={n_items}"
            )));
        }
        let i = i_raw as usize;
        let row = &factors[i * n_factors..(i + 1) * n_factors];
        simd::axpy(u_i, row, &mut z);
    }

    let mut scores = vec![0.0f32; n_items];
    for (i, s) in scores.iter_mut().enumerate() {
        let row = &factors[i * n_factors..(i + 1) * n_factors];
        *s = simd::dot(row, &z);
    }
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
        scores[i_raw as usize] -= u_i;
    }

    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

/// Recommend top-`n` items for a batch of users from a borrowed ELSA factor slice and CSR data.
#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_batch_from_slice(
    factors: &[f32],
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
    validate_elsa_slices(factors, n_items, n_factors, active_mask)?;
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
        elsa_recommend_from_slice(factors, n_items, n_factors, idx, val, n, excl, active_mask)
    };

    #[cfg(feature = "parallel")]
    let out: Result<Vec<_>> = user_ids.par_iter().map(work).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Result<Vec<_>> = user_ids.iter().map(work).collect();
    out
}

/// Return the top-`n` most similar items to `item_id` from a borrowed ELSA factor slice.
pub fn elsa_similar_items_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_elsa_slices(factors, n_items, n_factors, active_mask)?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let query = &factors[item_id * n_factors..(item_id + 1) * n_factors];
    let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(n_items - 1);
    for i in 0..n_items {
        if i == item_id || active_mask.is_some_and(|m| !m[i]) {
            continue;
        }
        let row = &factors[i * n_factors..(i + 1) * n_factors];
        let s = simd::dot(query, row);
        if s.is_finite() {
            candidates.push((i as i32, s));
        }
    }
    if candidates.len() > n {
        candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
        candidates.truncate(n);
    }
    candidates.sort_unstable_by(cmp_score_desc);
    let ids = candidates.iter().map(|&(id, _)| id).collect();
    let vals = candidates.iter().map(|&(_, s)| s).collect();
    Ok((ids, vals))
}

/// Return top-`n` similar items for a batch of `item_ids` from a borrowed ELSA factor slice.
pub fn elsa_similar_items_batch_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    validate_elsa_slices(factors, n_items, n_factors, active_mask)?;
    let work = |&item_id: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        elsa_similar_items_from_slice(factors, n_items, n_factors, item_id, n, active_mask)
    };

    #[cfg(feature = "parallel")]
    let out: Result<Vec<_>> = item_ids.par_iter().map(work).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Result<Vec<_>> = item_ids.iter().map(work).collect();
    out
}

/// Compute exact ELSA scores `(x A) A^T - x` only for `candidate_ids`, preserving order and duplicates.
pub fn elsa_score_candidates_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    validate_elsa_slices(factors, n_items, n_factors, None)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    for &i_raw in user_indices {
        if i_raw < 0 || (i_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {i_raw} out of bounds for n_items={n_items}"
            )));
        }
    }
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut z = vec![0.0f32; n_factors];
    let mut user_sub: ahash::AHashMap<i32, f32> = ahash::AHashMap::with_capacity(user_indices.len());
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data.iter()) {
        let i = i_raw as usize;
        if n_factors > 0 {
            let row = &factors[i * n_factors..(i + 1) * n_factors];
            simd::axpy(u_i, row, &mut z);
        }
        *user_sub.entry(i_raw).or_insert(0.0) += u_i;
    }

    let mut out = Vec::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        let i = cid as usize;
        let mut s = if n_factors > 0 {
            let row = &factors[i * n_factors..(i + 1) * n_factors];
            simd::dot(row, &z)
        } else {
            0.0
        };
        if let Some(&u_sum) = user_sub.get(&cid) {
            s -= u_sum;
        }
        out.push(s);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;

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
    fn elsa_learns_clusters_and_unit_normalizes_rows() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(200)
            .learning_rate(0.02)
            .batch_size(8)
            .seed(42)
            .fit(&csr.as_view())
            .unwrap();

        // Verify unit-row normalization.
        for i in 0..model.n_items {
            let row = &model.factors[i * model.n_factors..(i + 1) * model.n_factors];
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "row {i} norm={norm}");
        }

        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores.iter().all(|s| s.is_finite()));
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        let (sim_ids, sim_scores) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        assert!(!sim_ids.contains(&0), "similar_items must exclude query item 0");
        assert!(sim_scores.iter().all(|s| s.is_finite()));
        let in_cluster = sim_ids.iter().filter(|&&id| (1..=3).contains(&id)).count();
        assert!(
            in_cluster >= 2,
            "expected at least 2 cluster A peers in top-3, got {sim_ids:?} (scores={sim_scores:?})"
        );
    }

    #[test]
    fn elsa_is_deterministic_and_validates_inputs() {
        let csr = clustered_csr();
        let b = Elsa::new().factors(4).iterations(5).batch_size(4).seed(7);
        let m1 = b.fit(&csr.as_view()).unwrap();
        let m2 = b.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.factors, m2.factors);

        assert!(Elsa::new().factors(0).fit(&csr.as_view()).is_err());
        assert!(Elsa::new().learning_rate(0.0).fit(&csr.as_view()).is_err());
        assert!(Elsa::new().batch_size(0).fit(&csr.as_view()).is_err());
        assert!(m1.similar_items(99, 2).is_err());
        assert!(m1.recommend_items(&[0], &[1.0, 2.0], 2, None).is_err());
    }

    #[test]
    fn elsa_borrowed_slice_kernels_match_owned_model() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(10)
            .batch_size(4)
            .seed(7)
            .fit(&csr.as_view())
            .unwrap();
        let fit_v = csr.as_view();
        let (u_ix, u_dt) = fit_v.row(0).unwrap();

        let expected = model.recommend_items(u_ix, u_dt, 5, Some(u_ix)).unwrap();
        let actual = elsa_recommend_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            None,
        )
        .unwrap();
        assert_eq!(actual, expected);

        let mut mask = vec![true; model.n_items];
        mask[3] = false;
        let masked = elsa_recommend_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            Some(&mask),
        )
        .unwrap();
        assert!(!masked.0.contains(&3));

        let batch_exp = model.recommend_batch(&fit_v, &[0, 4], 4, true).unwrap();
        let batch_act = elsa_recommend_batch_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            fit_v.indptr(),
            fit_v.indices(),
            fit_v.data(),
            &[0, 4],
            4,
            true,
            None,
        )
        .unwrap();
        assert_eq!(batch_act, batch_exp);

        let sim_exp = model.similar_items(0, 4).unwrap();
        let sim_act =
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 0, 4, None).unwrap();
        assert_eq!(sim_act, sim_exp);
        let sim_batch = elsa_similar_items_batch_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            &[0, 4],
            3,
            Some(&mask),
        )
        .unwrap();
        assert!(!sim_batch[0].0.contains(&3));
        assert_eq!(
            sim_batch[1],
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 4, 3, Some(&mask)).unwrap()
        );

        let (full_ids, full_scores) = model.recommend_items(u_ix, u_dt, model.n_items, None).unwrap();
        let cands = [3, 0, 7, 3, 2];
        let cand_scores =
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, u_ix, u_dt, &cands)
                .unwrap();
        assert_eq!(cand_scores.len(), cands.len());
        assert_eq!(cand_scores[0], cand_scores[3]);
        for (&cid, &sc) in cands.iter().zip(cand_scores.iter()) {
            let pos = full_ids.iter().position(|&id| id == cid).unwrap();
            assert_eq!(sc, full_scores[pos]);
        }
    }

    #[test]
    fn elsa_borrowed_slice_validation_and_zero_len() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(2)
            .batch_size(4)
            .seed(7)
            .fit(&csr.as_view())
            .unwrap();
        let bad_mask = [true; 2];

        assert!(
            elsa_recommend_from_slice(
                &model.factors[..4],
                model.n_items,
                model.n_factors,
                &[],
                &[],
                3,
                None,
                None
            )
            .is_err()
        );
        assert!(
            elsa_recommend_from_slice(
                &model.factors,
                model.n_items,
                model.n_factors,
                &[],
                &[],
                3,
                None,
                Some(&bad_mask),
            )
            .is_err()
        );
        assert!(
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 0, 3, Some(&bad_mask))
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0, 2.0], &[1],)
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[99], &[1.0], &[1])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[-1])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[99])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[])
                .unwrap()
                .is_empty()
        );
        assert!(
            elsa_recommend_from_slice(&[], 0, 0, &[], &[], 5, None, Some(&[]))
                .unwrap()
                .0
                .is_empty()
        );
    }
}
