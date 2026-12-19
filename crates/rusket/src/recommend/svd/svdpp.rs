//! Safe, fast SVD++ with batched per-user implicit feedback gradient updates.
//!
//! Accumulates the `y_j` gradient once per user in `O(|N(u)| * k)` per epoch
//! instead of the legacy `O(|N(u)|^2 * k)` nested loop, uses pre-update `q_i`
//! snapshots, and eliminates all Hogwild data-race `unsafe`.

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::{XorShift64, random_factors};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

/// Builder for fitting an [`SvdPpModel`] (SVD++ with implicit feedback).
#[derive(Debug, Clone)]
pub struct SvdPp {
    /// Number of latent factors.
    pub factors: usize,
    /// SGD learning rate.
    pub learning_rate: f32,
    /// L2 regularization strength.
    pub regularization: f32,
    /// Number of training epochs.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SvdPp {
    fn default() -> Self {
        Self {
            factors: 64,
            learning_rate: 0.005,
            regularization: 0.02,
            iterations: 20,
            seed: 42,
        }
    }
}

impl SvdPp {
    /// Create a new [`SvdPp`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of latent factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the SGD learning rate.
    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Set the L2 regularization parameter.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    /// Set the number of training epochs.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit the SVD++ model on explicit ratings (treating rated items as implicit history).
    pub fn fit(&self, ratings: &CsrView<'_>) -> Result<SvdPpModel> {
        self.fit_with_progress(ratings, None)
    }

    /// Fit the SVD++ model with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        ratings: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<SvdPpModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter(
                "learning_rate must be finite and > 0".into(),
            ));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter(
                "regularization must be finite and >= 0".into(),
            ));
        }

        let n_users = ratings.n_rows();
        let n_items = ratings.n_cols();
        let k = self.factors;
        let data = ratings.data();
        let n_ratings = data.len();

        let global_mean = if n_ratings > 0 {
            let sum: f64 = data.iter().map(|&v| v as f64).sum();
            (sum / n_ratings as f64) as f32
        } else {
            0.0
        };

        let mut user_factors = random_factors(n_users, k, self.seed);
        let mut item_factors = random_factors(n_items, k, self.seed.wrapping_add(1));
        let mut y_factors = vec![0.0f32; n_items * k];
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        if n_ratings == 0 || self.iterations == 0 {
            return Ok(SvdPpModel {
                user_factors,
                item_factors,
                y_factors,
                user_biases,
                item_biases,
                global_mean,
                n_users,
                n_items,
                factors: k,
            });
        }

        let lr = self.learning_rate;
        let reg = self.regularization;
        let lr_reg = lr * reg;

        let mut user_order: Vec<usize> = (0..n_users).collect();
        let mut sum_y = vec![0.0f32; k];
        let mut sum_y_grad = vec![0.0f32; k];
        let mut pu_eff = vec![0.0f32; k];
        let mut qi_old = vec![0.0f32; k];

        for iter in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(1337));
            rng.shuffle(&mut user_order);

            let mut sse = 0.0f64;

            for &u in &user_order {
                let start = ratings.indptr()[u] as usize;
                let end = ratings.indptr()[u + 1] as usize;
                let n_u = end - start;
                if n_u == 0 {
                    continue;
                }
                let norm = 1.0 / (n_u as f32).sqrt();
                let u_items = &ratings.indices()[start..end];
                let u_ratings = &data[start..end];

                // Build sum_y = norm * sum_{j in N(u)} y_j once per user.
                sum_y.fill(0.0);
                for &j_raw in u_items {
                    let j = j_raw as usize;
                    simd::axpy(1.0, &y_factors[j * k..(j + 1) * k], &mut sum_y);
                }
                for v in &mut sum_y {
                    *v *= norm;
                }

                sum_y_grad.fill(0.0);
                let u_off = u * k;

                for local in 0..n_u {
                    let i = u_items[local] as usize;
                    let r = u_ratings[local];
                    let i_off = i * k;

                    // Effective user vector p_u + sum_y and snapshot of pre-update q_i.
                    for f in 0..k {
                        pu_eff[f] = user_factors[u_off + f] + sum_y[f];
                        qi_old[f] = item_factors[i_off + f];
                    }

                    let pred = global_mean
                        + user_biases[u]
                        + item_biases[i]
                        + simd::dot(&pu_eff, &qi_old);
                    let err = r - pred;
                    sse += (err as f64) * (err as f64);

                    user_biases[u] += lr * (err - reg * user_biases[u]);
                    item_biases[i] += lr * (err - reg * item_biases[i]);

                    // Batch gradient contribution for y_j using pre-update q_i.
                    simd::axpy(err, &qi_old, &mut sum_y_grad);

                    let lr_err = lr * err;
                    for f in 0..k {
                        let pf = user_factors[u_off + f];
                        let qf = qi_old[f];
                        user_factors[u_off + f] = pf + lr_err * qf - lr_reg * pf;
                        item_factors[i_off + f] = qf + lr_err * pu_eff[f] - lr_reg * qf;
                    }
                }

                // Single batched update for all y_j in N(u): O(|N(u)| * k).
                let grad_scale = lr * norm;
                for &j_raw in u_items {
                    let j = j_raw as usize;
                    let yj = &mut y_factors[j * k..(j + 1) * k];
                    for f in 0..k {
                        yj[f] += grad_scale * sum_y_grad[f] - lr_reg * yj[f];
                    }
                }
            }

            if !sse.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "SvdPp diverged (non-finite SSE) at epoch {}",
                    iter + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(iter + 1, self.iterations, "svdpp");
            }
        }

        Ok(SvdPpModel {
            user_factors,
            item_factors,
            y_factors,
            user_biases,
            item_biases,
            global_mean,
            n_users,
            n_items,
            factors: k,
        })
    }
}

/// Fitted SVD++ recommender model.
#[derive(Debug, Clone)]
pub struct SvdPpModel {
    /// Row-major user latent factor matrix `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Row-major item latent factor matrix `(n_items, factors)`.
    pub item_factors: Vec<f32>,
    /// Row-major implicit feedback item factor matrix `(n_items, factors)`.
    pub y_factors: Vec<f32>,
    /// Per-user bias terms `(n_users,)`.
    pub user_biases: Vec<f32>,
    /// Per-item bias terms `(n_items,)`.
    pub item_biases: Vec<f32>,
    /// Global mean rating.
    pub global_mean: f32,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Latent factor dimension.
    pub factors: usize,
}

impl SvdPpModel {
    /// Compute effective user vector `p_u + |N(u)|^{-0.5} sum_{j in N(u)} y_j`.
    fn effective_user_vec(&self, user_id: usize, history: &[i32]) -> Result<Vec<f32>> {
        let k = self.factors;
        let mut vec = self.user_factors[user_id * k..(user_id + 1) * k].to_vec();
        if !history.is_empty() {
            let norm = 1.0 / (history.len() as f32).sqrt();
            for &j_raw in history {
                if j_raw < 0 || j_raw as usize >= self.n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item index {j_raw} out of bounds for n_items={}",
                        self.n_items
                    )));
                }
                let j = j_raw as usize;
                simd::axpy(norm, &self.y_factors[j * k..(j + 1) * k], &mut vec);
            }
        }
        Ok(vec)
    }

    /// Predict the rating for `(user_id, item_id)` given the user's implicit item history.
    pub fn predict(&self, user_id: usize, item_id: usize, history: &[i32]) -> Result<f32> {
        if user_id >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_users={}",
                self.n_users
            )));
        }
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let u_vec = self.effective_user_vec(user_id, history)?;
        let qi = &self.item_factors[item_id * k..(item_id + 1) * k];
        Ok(self.global_mean + self.user_biases[user_id] + self.item_biases[item_id] + simd::dot(&u_vec, qi))
    }

    /// Recommend top-`n` items for `user_id` given implicit `history`.
    pub fn recommend_items(
        &self,
        user_id: usize,
        n: usize,
        history: &[i32],
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_id >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_users={}",
                self.n_users
            )));
        }
        let u_vec = self.effective_user_vec(user_id, history)?;
        top_k_for_vector(
            &u_vec,
            &self.item_factors,
            self.n_items,
            self.factors,
            self.global_mean,
            self.user_biases[user_id],
            Some(&self.item_biases),
            exclude_sorted,
            n,
        )
    }

    /// Batch-recommend top-`n` items for all users using `interactions` for implicit histories.
    pub fn recommend_all(
        &self,
        n: usize,
        interactions: &CsrView<'_>,
        exclude: Option<&CsrView<'_>>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let k = self.factors;
        let mut eff_users = vec![0.0f32; self.n_users * k];
        for u in 0..self.n_users {
            let (hist, _) = interactions.row(u)?;
            let u_vec = self.effective_user_vec(u, hist)?;
            eff_users[u * k..(u + 1) * k].copy_from_slice(&u_vec);
        }
        let biases = ScoreBiases {
            global: self.global_mean,
            user: Some(&self.user_biases),
            item: Some(&self.item_biases),
        };
        let (exc_ip, exc_ix) = match exclude {
            Some(csr) => (Some(csr.indptr()), Some(csr.indices())),
            None => (None, None),
        };
        const BUDGET_BYTES: usize = 64 * 1024 * 1024;
        score_users_tiled(
            &eff_users,
            self.n_users,
            &self.item_factors,
            self.n_items,
            k,
            biases,
            exc_ip,
            exc_ix,
            None,
            n,
            BUDGET_BYTES,
        )
    }

    /// Compute training RMSE on `ratings`.
    pub fn rmse(&self, ratings: &CsrView<'_>) -> Result<f64> {
        let n_ratings = ratings.nnz();
        if n_ratings == 0 {
            return Ok(0.0);
        }
        let mut sse = 0.0f64;
        for u in 0..ratings.n_rows() {
            let (hist, vals) = ratings.row(u)?;
            let u_vec = self.effective_user_vec(u, hist)?;
            let k = self.factors;
            for (&i_raw, &r) in hist.iter().zip(vals.iter()) {
                let i = i_raw as usize;
                let qi = &self.item_factors[i * k..(i + 1) * k];
                let pred = self.global_mean
                    + self.user_biases[u]
                    + self.item_biases[i]
                    + simd::dot(&u_vec, qi);
                let err = r as f64 - pred as f64;
                sse += err * err;
            }
        }
        Ok((sse / n_ratings as f64).sqrt())
    }
}
