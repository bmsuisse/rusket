//! Non-negative Matrix Factorization (NMF) via Hierarchical Alternating Least Squares (HALS).
//!
//! Uses Cyclic Coordinate Descent (HALS) for fast convergence and mean-scaled
//! initialization `sqrt(mean(V) / k)`.

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::progress::ProgressObserver;

/// Builder for fitting a non-negative [`NmfModel`] via HALS coordinate descent.
#[derive(Debug, Clone)]
pub struct Nmf {
    /// Number of latent factors `k`.
    pub factors: usize,
    /// Number of outer HALS iterations.
    pub iterations: usize,
    /// L2 regularization strength.
    pub regularization: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for Nmf {
    fn default() -> Self {
        Self {
            factors: 32,
            iterations: 50,
            regularization: 0.0,
            seed: 42,
        }
    }
}

impl Nmf {
    /// Create a new [`Nmf`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of latent factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the number of HALS iterations.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the L2 regularization strength.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit `V ≈ W * H^T` with non-negative `W (n_users x k)` and `H (n_items x k)`.
    ///
    /// Returns [`Error::InvalidParameter`] if any input entry is negative.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<NmfModel> {
        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let k = self.factors;

        if k == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter(
                "regularization must be finite and >= 0".into(),
            ));
        }

        let data = interactions.data();
        let mut sum_v = 0.0f64;
        for (pos, &v) in data.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "NMF requires non-negative finite inputs; found {v} at offset {pos}"
                )));
            }
            sum_v += v as f64;
        }

        // Mean-scaled initialization: scale = sqrt(mean(V) / k)
        let total_entries = (n_users * n_items).max(1) as f64;
        let mean_v = if data.is_empty() { 0.0 } else { sum_v / total_entries };
        let scale = ((mean_v / k as f64).sqrt().max(1e-4)) as f32;

        let mut rng = XorShift64::new(self.seed);
        let mut w = vec![0.0f32; n_users * k];
        for v in &mut w {
            *v = (0.1 + rng.next_f32() * 0.9) * scale;
        }
        let mut h = vec![0.0f32; n_items * k];
        for v in &mut h {
            *v = (0.1 + rng.next_f32() * 0.9) * scale;
        }

        if data.is_empty() || self.iterations == 0 {
            return Ok(NmfModel {
                user_factors: w,
                item_factors: h,
                n_users,
                n_items,
                factors: k,
            });
        }

        let transposed = interactions.transpose();
        let reg = self.regularization;
        let eps = 1e-12f32;

        let mut a = vec![0.0f32; n_users * k]; // V * H
        let mut b = vec![0.0f32; k * k]; // H^T * H
        let mut c = vec![0.0f32; n_items * k]; // V^T * W
        let mut d = vec![0.0f32; k * k]; // W^T * W

        for _iter in 0..self.iterations {
            // --- Update W via HALS ---
            // A = V * H  (n_users x k),  B = H^T * H  (k x k)
            spmm_csr_dense(
                interactions.indptr(),
                interactions.indices(),
                interactions.data(),
                n_users,
                &h,
                k,
                &mut a,
            );
            gram(&h, n_items, k, &mut b);

            for f in 0..k {
                let diag = b[f * k + f] + reg;
                if diag <= eps {
                    continue;
                }
                let inv_diag = 1.0 / diag;
                for u in 0..n_users {
                    let row_off = u * k;
                    let mut w_b = 0.0f32;
                    for g in 0..k {
                        if g != f {
                            w_b += w[row_off + g] * b[g * k + f];
                        }
                    }
                    let val = (a[row_off + f] - w_b) * inv_diag;
                    w[row_off + f] = val.max(0.0);
                }
            }

            // --- Update H via HALS ---
            // C = V^T * W  (n_items x k),  D = W^T * W  (k x k)
            spmm_csr_dense(
                transposed.indptr(),
                transposed.indices(),
                transposed.data(),
                n_items,
                &w,
                k,
                &mut c,
            );
            gram(&w, n_users, k, &mut d);

            for f in 0..k {
                let diag = d[f * k + f] + reg;
                if diag <= eps {
                    continue;
                }
                let inv_diag = 1.0 / diag;
                for i in 0..n_items {
                    let row_off = i * k;
                    let mut h_d = 0.0f32;
                    for g in 0..k {
                        if g != f {
                            h_d += h[row_off + g] * d[g * k + f];
                        }
                    }
                    let val = (c[row_off + f] - h_d) * inv_diag;
                    h[row_off + f] = val.max(0.0);
                }
            }
        }

        Ok(NmfModel {
            user_factors: w,
            item_factors: h,
            n_users,
            n_items,
            factors: k,
        })
    }

    /// Fit the NMF model with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        interactions: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<NmfModel> {
        let model = self.fit(interactions)?;
        if let Some(obs) = progress {
            obs.on_step(self.iterations, self.iterations, "nmf");
        }
        Ok(model)
    }
}

fn spmm_csr_dense(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    n_rows: usize,
    b: &[f32],
    k: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    for r in 0..n_rows {
        let s = indptr[r] as usize;
        let e = indptr[r + 1] as usize;
        let out_row = &mut out[r * k..(r + 1) * k];
        for idx in s..e {
            let col = indices[idx] as usize;
            let val = data[idx];
            let b_row = &b[col * k..(col + 1) * k];
            for f in 0..k {
                out_row[f] += val * b_row[f];
            }
        }
    }
}

fn gram(a: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
    out.fill(0.0);
    for r in 0..n_rows {
        let row = &a[r * k..(r + 1) * k];
        for i in 0..k {
            let ri = row[i];
            for j in i..k {
                out[i * k + j] += ri * row[j];
            }
        }
    }
    for i in 0..k {
        for j in (i + 1)..k {
            out[j * k + i] = out[i * k + j];
        }
    }
}

/// Fitted non-negative matrix factorization model (`R ≈ W * H^T`).
#[derive(Debug, Clone)]
pub struct NmfModel {
    /// Non-negative row-major user factors `W` of shape `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Non-negative row-major item factors `H` of shape `(n_items, factors)`.
    pub item_factors: Vec<f32>,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Latent factor dimension.
    pub factors: usize,
}

impl NmfModel {
    /// Recommend top-`n` items for `user_id`.
    pub fn recommend_items(
        &self,
        user_id: usize,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_id >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_users={}",
                self.n_users
            )));
        }
        let k = self.factors;
        let query = &self.user_factors[user_id * k..(user_id + 1) * k];
        top_k_for_vector(
            query,
            &self.item_factors,
            self.n_items,
            k,
            0.0,
            0.0,
            None,
            exclude_sorted,
            n,
        )
    }

    /// Batch-recommend top-`n` items for all users.
    pub fn recommend_all(
        &self,
        n: usize,
        exclude: Option<&CsrView<'_>>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = match exclude {
            Some(csr) => (Some(csr.indptr()), Some(csr.indices())),
            None => (None, None),
        };
        const BUDGET_BYTES: usize = 64 * 1024 * 1024;
        score_users_tiled(
            &self.user_factors,
            self.n_users,
            &self.item_factors,
            self.n_items,
            self.factors,
            ScoreBiases::default(),
            exc_ip,
            exc_ix,
            None,
            n,
            BUDGET_BYTES,
        )
    }

    /// Compute Frobenius reconstruction error `||V - W H^T||_F`.
    pub fn reconstruction_error(&self, interactions: &CsrView<'_>) -> f64 {
        let n_users = self.n_users;
        let n_items = self.n_items;
        let k = self.factors;
        let mut sq_err = 0.0f64;

        let mut row_map = vec![0.0f32; n_items];
        for u in 0..n_users {
            row_map.fill(0.0);
            let s = interactions.indptr()[u] as usize;
            let e = interactions.indptr()[u + 1] as usize;
            for idx in s..e {
                row_map[interactions.indices()[idx] as usize] += interactions.data()[idx];
            }
            let wu = &self.user_factors[u * k..(u + 1) * k];
            for (i, &target) in row_map.iter().enumerate() {
                let hi = &self.item_factors[i * k..(i + 1) * k];
                let mut pred = 0.0f64;
                for f in 0..k {
                    pred += wu[f] as f64 * hi[f] as f64;
                }
                let diff = target as f64 - pred;
                sq_err += diff * diff;
            }
        }
        sq_err.sqrt()
    }
}
