//! Fitted implicit [`AlsModel`] inference, fold-in, and loss evaluation.

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;

use super::cg::solve_one_side_cg;
use super::cholesky::solve_one_side_cholesky;
use super::eals::solve_one_side_eals;
use super::{AlsConfig, AlsSolver, gramian_f64, weighted_gramian_f64};

/// Fitted implicit ALS recommender model.
#[derive(Debug, Clone)]
pub struct AlsModel {
    /// Row-major user latent factor matrix of shape `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Row-major item latent factor matrix of shape `(n_items, factors)`.
    pub item_factors: Vec<f32>,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Latent factor dimension.
    pub factors: usize,
    /// Global scalar bias (0 when `use_biases == false`).
    pub global_bias: f32,
    /// Per-user bias vector of length `n_users`.
    pub user_biases: Vec<f32>,
    /// Per-item bias vector of length `n_items`.
    pub item_biases: Vec<f32>,
    /// Whether biases were fitted and should be included in scoring.
    pub use_biases: bool,
}

impl AlsModel {
    /// Recommend the top-`n` items for `user_id`, optionally excluding sorted `exclude_sorted`.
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
        let (gb, ub, ib) = if self.use_biases {
            (
                self.global_bias,
                self.user_biases[user_id],
                Some(self.item_biases.as_slice()),
            )
        } else {
            (0.0, 0.0, None)
        };
        top_k_for_vector(
            query,
            &self.item_factors,
            self.n_items,
            k,
            gb,
            ub,
            ib,
            exclude_sorted,
            n,
        )
    }

    /// Recommend the top-`n` users for `item_id`.
    pub fn recommend_users(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let query = &self.item_factors[item_id * k..(item_id + 1) * k];
        let (gb, bi, ub) = if self.use_biases {
            (
                self.global_bias,
                self.item_biases[item_id],
                Some(self.user_biases.as_slice()),
            )
        } else {
            (0.0, 0.0, None)
        };
        top_k_for_vector(
            query,
            &self.user_factors,
            self.n_users,
            k,
            gb,
            bi,
            ub,
            None,
            n,
        )
    }

    /// Batch-recommend top-`n` items for all users using memory-bounded tiled scoring.
    pub fn recommend_all(
        &self,
        n: usize,
        exclude: Option<&CsrView<'_>>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let biases = if self.use_biases {
            ScoreBiases {
                global: self.global_bias,
                user: Some(&self.user_biases),
                item: Some(&self.item_biases),
            }
        } else {
            ScoreBiases::default()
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

    /// Fold in (recalculate) a latent vector for an unseen or updated user from `(indices, data)`.
    pub fn recalculate_user(
        &self,
        indices: &[i32],
        data: &[f32],
        config: &AlsConfig,
    ) -> Result<Vec<f32>> {
        if indices.len() != data.len() {
            return Err(Error::InvalidShape(format!(
                "indices length {} != data length {}",
                indices.len(),
                data.len()
            )));
        }
        for &idx in indices {
            if idx < 0 || idx as usize >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {idx} out of bounds for n_items={}",
                    self.n_items
                )));
            }
        }
        let k = self.factors;
        let mut out = vec![0.0f32; k];
        let ip = [0i64, indices.len() as i64];
        let ipw = config.item_pop_weights.as_deref();
        if let Some(w) = ipw
            && w.len() != self.n_items
        {
            return Err(Error::InvalidShape(format!(
                "item_pop_weights length {} != n_items ({})",
                w.len(),
                self.n_items
            )));
        }

        let g_item = if config.solver == AlsSolver::Eals && ipw.is_some() {
            weighted_gramian_f64(&self.item_factors, ipw.unwrap_or(&[]), self.n_items, k)
        } else {
            gramian_f64(&self.item_factors, self.n_items, k)
        };

        match config.solver {
            AlsSolver::Cg => solve_one_side_cg(
                &ip,
                indices,
                data,
                &self.item_factors,
                &g_item,
                k,
                config.regularization,
                config.alpha,
                config.cg_iters,
                &mut out,
            )?,
            AlsSolver::Cholesky => solve_one_side_cholesky(
                &ip,
                indices,
                data,
                &self.item_factors,
                &g_item,
                k,
                config.regularization,
                config.alpha,
                &mut out,
            )?,
            AlsSolver::Eals => solve_one_side_eals(
                &ip,
                indices,
                data,
                &self.item_factors,
                &g_item,
                &mut out,
                k,
                config.regularization,
                config.alpha,
                config.eals_iters,
                ipw,
                false,
            )?,
        }
        Ok(out)
    }

    /// Compute the weighted implicit ALS objective loss on `interactions`.
    pub fn loss(&self, interactions: &CsrView<'_>, alpha: f32, regularization: f32) -> f64 {
        let k = self.factors;
        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let mut total = 0.0f64;

        let gx = gramian_f64(&self.user_factors, n_users, k);
        let gy = gramian_f64(&self.item_factors, n_items, k);
        for a in 0..k {
            for b in 0..k {
                total += gx[a * k + b] * gy[b * k + a];
            }
        }

        for u in 0..n_users {
            let s = interactions.indptr()[u] as usize;
            let e = interactions.indptr()[u + 1] as usize;
            let xu = &self.user_factors[u * k..(u + 1) * k];
            for idx in s..e {
                let i = interactions.indices()[idx] as usize;
                let r = interactions.data()[idx] as f64;
                let c = 1.0 + alpha as f64 * r;
                let pred = simd::dot(xu, &self.item_factors[i * k..(i + 1) * k]) as f64;
                total += c * (1.0 - pred) * (1.0 - pred) - pred * pred;
            }
        }

        let mut norm_sq = 0.0f64;
        for &v in &self.user_factors {
            norm_sq += (v as f64) * (v as f64);
        }
        for &v in &self.item_factors {
            norm_sq += (v as f64) * (v as f64);
        }
        total + regularization as f64 * norm_sq
    }
}
