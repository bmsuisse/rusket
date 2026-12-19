//! Safe deterministic Funk SVD (biased SGD matrix factorization).

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::{XorShift64, random_factors};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

/// Builder for fitting a biased [`SvdModel`] via deterministic shuffled SGD.
#[derive(Debug, Clone)]
pub struct FunkSvd {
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

impl Default for FunkSvd {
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

impl FunkSvd {
    /// Create a new [`FunkSvd`] builder with default hyperparameters.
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

    /// Fit the Funk SVD model on explicit ratings.
    pub fn fit(&self, ratings: &CsrView<'_>) -> Result<SvdModel> {
        self.fit_with_progress(ratings, None)
    }

    /// Fit the Funk SVD model with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        ratings: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<SvdModel> {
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
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        if n_ratings == 0 || self.iterations == 0 {
            return Ok(SvdModel {
                user_factors,
                item_factors,
                user_biases,
                item_biases,
                global_mean,
                n_users,
                n_items,
                factors: k,
            });
        }

        let mut t_user = Vec::with_capacity(n_ratings);
        let mut t_item = Vec::with_capacity(n_ratings);
        let mut t_rating = Vec::with_capacity(n_ratings);
        for u in 0..n_users {
            let s = ratings.indptr()[u] as usize;
            let e = ratings.indptr()[u + 1] as usize;
            for (&item, &rating) in ratings.indices()[s..e].iter().zip(&data[s..e]) {
                t_user.push(u as u32);
                t_item.push(item as u32);
                t_rating.push(rating);
            }
        }

        let mut order: Vec<u32> = (0..n_ratings as u32).collect();
        let lr = self.learning_rate;
        let reg = self.regularization;
        let lr_reg = lr * reg;

        for iter in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(999));
            rng.shuffle(&mut order);

            let mut sse = 0.0f64;
            for &raw_idx in &order {
                let idx = raw_idx as usize;
                let u = t_user[idx] as usize;
                let i = t_item[idx] as usize;
                let r = t_rating[idx];

                let u_off = u * k;
                let i_off = i * k;
                let pred = global_mean
                    + user_biases[u]
                    + item_biases[i]
                    + simd::dot(
                        &user_factors[u_off..u_off + k],
                        &item_factors[i_off..i_off + k],
                    );
                let err = r - pred;
                sse += (err as f64) * (err as f64);

                user_biases[u] += lr * (err - reg * user_biases[u]);
                item_biases[i] += lr * (err - reg * item_biases[i]);

                let lr_err = lr * err;
                for f in 0..k {
                    let pf = user_factors[u_off + f];
                    let qf = item_factors[i_off + f];
                    user_factors[u_off + f] = pf + lr_err * qf - lr_reg * pf;
                    item_factors[i_off + f] = qf + lr_err * pf - lr_reg * qf;
                }
            }

            if !sse.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "FunkSvd diverged (non-finite SSE) at epoch {}",
                    iter + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(iter + 1, self.iterations, "funk_svd");
            }
        }

        Ok(SvdModel {
            user_factors,
            item_factors,
            user_biases,
            item_biases,
            global_mean,
            n_users,
            n_items,
            factors: k,
        })
    }
}

/// Fitted biased Funk SVD model.
#[derive(Debug, Clone)]
pub struct SvdModel {
    /// Row-major user latent factor matrix `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Row-major item latent factor matrix `(n_items, factors)`.
    pub item_factors: Vec<f32>,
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

impl SvdModel {
    /// Predict the rating for `(user_id, item_id)`.
    pub fn predict(&self, user_id: usize, item_id: usize) -> Result<f32> {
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
        let pu = &self.user_factors[user_id * k..(user_id + 1) * k];
        let qi = &self.item_factors[item_id * k..(item_id + 1) * k];
        Ok(self.global_mean + self.user_biases[user_id] + self.item_biases[item_id] + simd::dot(pu, qi))
    }

    /// Recommend top-`n` items for `user_id`, optionally excluding sorted `exclude_sorted`.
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
            self.global_mean,
            self.user_biases[user_id],
            Some(&self.item_biases),
            exclude_sorted,
            n,
        )
    }

    /// Recommend top-`n` users for `item_id`.
    pub fn recommend_users(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let query = &self.item_factors[item_id * k..(item_id + 1) * k];
        top_k_for_vector(
            query,
            &self.user_factors,
            self.n_users,
            k,
            self.global_mean,
            self.item_biases[item_id],
            Some(&self.user_biases),
            None,
            n,
        )
    }

    /// Batch-recommend top-`n` items for all users.
    pub fn recommend_all(
        &self,
        n: usize,
        exclude: Option<&CsrView<'_>>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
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
            &self.user_factors,
            self.n_users,
            &self.item_factors,
            self.n_items,
            self.factors,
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
            let s = ratings.indptr()[u] as usize;
            let e = ratings.indptr()[u + 1] as usize;
            for idx in s..e {
                let i = ratings.indices()[idx] as usize;
                let r = ratings.data()[idx] as f64;
                let pred = self.predict(u, i)? as f64;
                let err = r - pred;
                sse += err * err;
            }
        }
        Ok((sse / n_ratings as f64).sqrt())
    }
}
