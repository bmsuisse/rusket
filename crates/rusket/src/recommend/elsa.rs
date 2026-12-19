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
use faer::{Accum, Mat, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{cmp_score_desc, top_k_from_scores};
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
            return Err(Error::InvalidParameter(
                "learning_rate must be finite and > 0".into(),
            ));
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

        // Initialize item embedding matrix A (n_items x rank) deterministically.
        let mut rng = XorShift64::new(self.seed);
        let mut a = Mat::<f32>::zeros(n_items, rank);
        for i in 0..n_items {
            for r in 0..rank {
                a[(i, r)] = rng.next_f32() * 2.0 - 1.0;
            }
        }
        normalize_rows_f32(&mut a);

        // Adam first and second moment buffers (n_items x rank, row-major).
        let total = n_items * rank;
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
                if sq > 0.0 {
                    (1.0 / sq.sqrt()) as f32
                } else {
                    0.0
                }
            })
            .collect();

        // Active (non-empty) users only.
        let mut order: Vec<usize> = (0..n_users).filter(|&u| user_inv_norm[u] > 0.0).collect();
        if order.is_empty() {
            return Ok(ElsaModel {
                factors: mat_to_row_major(&a),
                n_items,
                n_factors: rank,
            });
        }

        #[cfg(feature = "parallel")]
        let par = Par::rayon(0);
        #[cfg(not(feature = "parallel"))]
        let par = Par::Seq;

        let bs_max = self.batch_size.min(order.len());
        let mut grad = Mat::<f32>::zeros(n_items, rank);
        let mut z = Mat::<f32>::zeros(bs_max, rank);
        let mut r_mat = Mat::<f32>::zeros(bs_max, n_items);
        let mut ra = Mat::<f32>::zeros(bs_max, rank);

        for _epoch in 0..self.iterations {
            rng.shuffle(&mut order);

            for chunk in order.chunks(self.batch_size) {
                let bs = chunk.len();
                let inv_bs = 1.0 / bs as f32;

                // 1. Z = X_B * A  (bs x rank) via sparse row accumulation.
                for b in 0..bs {
                    for k in 0..rank {
                        z[(b, k)] = 0.0;
                    }
                    let u = chunk[b];
                    let norm = user_inv_norm[u];
                    let s = ip[u] as usize;
                    let e = ip[u + 1] as usize;
                    for pos in s..e {
                        let item = ix[pos] as usize;
                        let val = dt[pos] * norm;
                        for k in 0..rank {
                            z[(b, k)] += val * a[(item, k)];
                        }
                    }
                }

                // 2. R = Z * A^T - 2 * X_B  (bs x n_items)
                //    Because diag(A A^T) = 1, X_hat - X_B = X_B(A A^T - I) - X_B = Z A^T - 2 X_B.
                let z_view = z.as_ref().subrows(0, bs);
                let mut r_view = r_mat.as_mut().subrows_mut(0, bs);
                matmul(r_view.as_mut(), Accum::Replace, z_view, a.transpose(), 1.0, par);
                for b in 0..bs {
                    let u = chunk[b];
                    let norm = user_inv_norm[u];
                    let s = ip[u] as usize;
                    let e = ip[u + 1] as usize;
                    for pos in s..e {
                        let item = ix[pos] as usize;
                        r_view[(b, item)] -= 2.0 * dt[pos] * norm;
                    }
                }

                // 3. grad = (R^T * Z + X_B^T * (R * A)) / bs
                matmul(
                    grad.as_mut(),
                    Accum::Replace,
                    r_view.as_ref().transpose(),
                    z_view,
                    inv_bs,
                    par,
                );
                let mut ra_view = ra.as_mut().subrows_mut(0, bs);
                matmul(ra_view.as_mut(), Accum::Replace, r_view.as_ref(), a.as_ref(), 1.0, par);
                for b in 0..bs {
                    let u = chunk[b];
                    let norm = user_inv_norm[u];
                    let s = ip[u] as usize;
                    let e = ip[u + 1] as usize;
                    for pos in s..e {
                        let item = ix[pos] as usize;
                        let val = dt[pos] * norm * inv_bs;
                        for k in 0..rank {
                            grad[(item, k)] += val * ra_view[(b, k)];
                        }
                    }
                }

                // 4. Adam update + unit-row projection.
                step = step.saturating_add(1);
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                let lr_t = self.learning_rate * (bc2.sqrt() / bc1);

                for i in 0..n_items {
                    let base = i * rank;
                    let mut sq_sum = 0.0f64;
                    for k in 0..rank {
                        let g = grad[(i, k)];
                        let idx = base + k;
                        m1[idx] = beta1 * m1[idx] + (1.0 - beta1) * g;
                        m2[idx] = beta2 * m2[idx] + (1.0 - beta2) * (g * g);
                        let updated = a[(i, k)] - lr_t * m1[idx] / (m2[idx].sqrt() + eps);
                        a[(i, k)] = updated;
                        sq_sum += (updated as f64) * (updated as f64);
                    }
                    if sq_sum > 1e-24 && sq_sum.is_finite() {
                        let inv = (1.0 / sq_sum.sqrt()) as f32;
                        for k in 0..rank {
                            a[(i, k)] *= inv;
                        }
                    }
                }
            }
        }

        normalize_rows_f32(&mut a);

        Ok(ElsaModel {
            factors: mat_to_row_major(&a),
            n_items,
            n_factors: rank,
        })
    }
}

/// Unit-L2-normalize each row of `mat` in place.
fn normalize_rows_f32(mat: &mut Mat<f32>) {
    let n_rows = mat.nrows();
    let n_cols = mat.ncols();
    for i in 0..n_rows {
        let mut sq = 0.0f64;
        for j in 0..n_cols {
            let v = mat[(i, j)] as f64;
            sq += v * v;
        }
        if sq > 1e-24 && sq.is_finite() {
            let inv = (1.0 / sq.sqrt()) as f32;
            for j in 0..n_cols {
                mat[(i, j)] *= inv;
            }
        }
    }
}

/// Copy a column-major `faer::Mat<f32>` into a flat row-major `Vec<f32>`.
fn mat_to_row_major(mat: &Mat<f32>) -> Vec<f32> {
    let n_rows = mat.nrows();
    let n_cols = mat.ncols();
    let mut out = vec![0.0f32; n_rows * n_cols];
    for i in 0..n_rows {
        let row = &mut out[i * n_cols..(i + 1) * n_cols];
        for j in 0..n_cols {
            row[j] = mat[(i, j)];
        }
    }
    out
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
}
