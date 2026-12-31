//! Pure-Rust hybrid user+item side-feature LightFM recommender with WARP, BPR,
//! and Logistic losses optimized via AdaGrad.
//!
//! Each user and item is represented as a weighted linear combination of its
//! sparse side-feature embeddings (falling back to implicit identity features
//! when side features are omitted). After training, feature embeddings are
//! folded into dense user/item factor and bias tables for fast serving and
//! batch scoring.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_from_scores};
use crate::math::simd;

/// Default memory budget in bytes for tiled batch scoring (64 MiB).
const DEFAULT_SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;
/// Euler-Mascheroni constant for large harmonic number approximation.
const EULER_MASCHERONI: f32 = 0.577_215_7;

/// Ranking or classification loss used to train a [`LightFm`] model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightFmLoss {
    /// Weighted Approximate-Rank Pairwise (WARP) loss.
    #[default]
    Warp,
    /// Bayesian Personalized Ranking (BPR) pairwise logistic loss.
    Bpr,
    /// Pointwise logistic binary cross-entropy loss.
    Logistic,
}

/// Builder for fitting a hybrid [`LightFmModel`] with AdaGrad.
#[derive(Debug, Clone)]
pub struct LightFm {
    /// Number of latent embedding dimensions.
    pub factors: usize,
    /// Training loss function.
    pub loss: LightFmLoss,
    /// AdaGrad initial learning rate.
    pub learning_rate: f32,
    /// L2 regularization strength on user feature embeddings and biases.
    pub user_alpha: f32,
    /// L2 regularization strength on item feature embeddings and biases.
    pub item_alpha: f32,
    /// Maximum negative items sampled per positive interaction for WARP.
    pub max_sampled: usize,
    /// Number of training epochs over all positive interactions.
    pub epochs: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for LightFm {
    fn default() -> Self {
        Self {
            factors: 32,
            loss: LightFmLoss::Warp,
            learning_rate: 0.05,
            user_alpha: 0.0,
            item_alpha: 0.0,
            max_sampled: 10,
            epochs: 20,
            seed: 42,
        }
    }
}

impl LightFm {
    /// Create a new [`LightFm`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of latent factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the training loss function.
    pub fn loss(mut self, loss: LightFmLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the AdaGrad learning rate.
    pub fn learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the L2 regularization strength on user features.
    pub fn user_alpha(mut self, user_alpha: f32) -> Self {
        self.user_alpha = user_alpha;
        self
    }

    /// Set the L2 regularization strength on item features.
    pub fn item_alpha(mut self, item_alpha: f32) -> Self {
        self.item_alpha = item_alpha;
        self
    }

    /// Set the maximum negative items sampled per positive interaction for WARP.
    pub fn max_sampled(mut self, max_sampled: usize) -> Self {
        self.max_sampled = max_sampled;
        self
    }

    /// Set the number of training epochs.
    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit a [`LightFmModel`] on an implicit interaction matrix and optional
    /// user and item side-feature matrices.
    ///
    /// When `user_features` is `None`, users are represented by implicit identity
    /// features (`n_user_features == n_users`). Similarly, when `item_features`
    /// is `None`, items are represented by implicit identity features
    /// (`n_item_features == n_items`).
    pub fn fit(
        &self,
        interactions: &CsrView<'_>,
        user_features: Option<&CsrView<'_>>,
        item_features: Option<&CsrView<'_>>,
    ) -> Result<LightFmModel> {
        self.validate()?;

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        if n_users == 0 || n_items == 0 {
            return Err(Error::InvalidShape(
                "interactions must have non-zero n_users and n_items".into(),
            ));
        }
        if let Some(uf) = user_features
            && uf.n_rows() != n_users
        {
            return Err(Error::InvalidShape(format!(
                "user_features has {} rows, expected n_users ({n_users})",
                uf.n_rows()
            )));
        }
        if let Some(itf) = item_features
            && itf.n_rows() != n_items
        {
            return Err(Error::InvalidShape(format!(
                "item_features has {} rows, expected n_items ({n_items})",
                itf.n_rows()
            )));
        }

        let owned_uf = if user_features.is_none() {
            Some(identity_csr(n_users)?)
        } else {
            None
        };
        let owned_if = if item_features.is_none() {
            Some(identity_csr(n_items)?)
        } else {
            None
        };
        let uf_view = user_features
            .copied()
            .unwrap_or_else(|| owned_uf.as_ref().unwrap().as_view());
        let if_view = item_features
            .copied()
            .unwrap_or_else(|| owned_if.as_ref().unwrap().as_view());

        let n_uf = uf_view.n_cols();
        let n_if = if_view.n_cols();
        let k = self.factors;

        let owned_canon = if interactions.is_canonical() {
            None
        } else {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            Some(m)
        };
        let inter_view = owned_canon.as_ref().map(|m| m.as_view()).unwrap_or(*interactions);

        let mut positives: Vec<(usize, usize)> = Vec::with_capacity(inter_view.nnz());
        let mut pos_by_user: Vec<Vec<i32>> = vec![Vec::new(); n_users];
        for (u, u_pos) in pos_by_user.iter_mut().enumerate() {
            let (cols, vals) = inter_view.row(u)?;
            for (&i, &v) in cols.iter().zip(vals.iter()) {
                if v > 0.0 {
                    positives.push((u, i as usize));
                    u_pos.push(i);
                }
            }
        }

        let init_scale = 0.5 / (k as f32).sqrt();
        let mut user_emb = randn_vec(n_uf * k, init_scale, self.seed);
        let mut item_emb = randn_vec(n_if * k, init_scale, self.seed.wrapping_add(1));
        let mut user_bias = vec![0.0f32; n_uf];
        let mut item_bias = vec![0.0f32; n_if];

        let mut grad_sq_u = vec![1.0f32; n_uf * k];
        let mut grad_sq_i = vec![1.0f32; n_if * k];
        let mut grad_sq_ub = vec![1.0f32; n_uf];
        let mut grad_sq_ib = vec![1.0f32; n_if];

        if !positives.is_empty() && self.epochs > 0 {
            let mut rng = XorShift64::new(self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
            let (mut u_rep, mut i_rep, mut j_rep) = (vec![0.0f32; k], vec![0.0f32; k], vec![0.0f32; k]);
            let (mut grad_u, mut grad_i, mut grad_j) = (vec![0.0f32; k], vec![0.0f32; k], vec![0.0f32; k]);
            let (lr, u_alpha, i_alpha) = (self.learning_rate, self.user_alpha, self.item_alpha);

            for _epoch in 0..self.epochs {
                rng.shuffle(&mut positives);

                for &(u, pos_item) in &positives {
                    let pos_cols = pos_by_user[u].as_slice();
                    if pos_cols.len() >= n_items {
                        continue;
                    }

                    let (uf_idx, uf_val) = uf_view.row(u)?;
                    let (if_pos_idx, if_pos_val) = if_view.row(pos_item)?;
                    let u_b = compute_representation(uf_idx, uf_val, &user_emb, &user_bias, k, &mut u_rep);
                    let pos_b = compute_representation(if_pos_idx, if_pos_val, &item_emb, &item_bias, k, &mut i_rep);
                    let pos_score = u_b + pos_b + simd::dot(&u_rep, &i_rep);

                    match self.loss {
                        LightFmLoss::Warp => {
                            let mut trials = 0usize;
                            let mut neg_item = None;
                            for _ in 0..self.max_sampled {
                                let cand = sample_negative(&mut rng, n_items, pos_cols);
                                trials += 1;
                                let (ni, nv) = if_view.row(cand)?;
                                let neg_b = compute_representation(ni, nv, &item_emb, &item_bias, k, &mut j_rep);
                                if u_b + neg_b + simd::dot(&u_rep, &j_rep) + 1.0 > pos_score {
                                    neg_item = Some(cand);
                                    break;
                                }
                            }
                            if let Some(j) = neg_item {
                                let weight = harmonic_number(((n_items - 1) / trials.max(1)).max(1));
                                let (ni, nv) = if_view.row(j)?;
                                apply_pairwise_step(
                                    weight,
                                    &u_rep,
                                    &i_rep,
                                    &j_rep,
                                    &mut grad_u,
                                    &mut grad_i,
                                    &mut grad_j,
                                    uf_idx,
                                    uf_val,
                                    if_pos_idx,
                                    if_pos_val,
                                    ni,
                                    nv,
                                    &mut user_emb,
                                    &mut user_bias,
                                    &mut grad_sq_u,
                                    &mut grad_sq_ub,
                                    &mut item_emb,
                                    &mut item_bias,
                                    &mut grad_sq_i,
                                    &mut grad_sq_ib,
                                    k,
                                    lr,
                                    u_alpha,
                                    i_alpha,
                                );
                            }
                        }
                        LightFmLoss::Bpr => {
                            let j = sample_negative(&mut rng, n_items, pos_cols);
                            let (ni, nv) = if_view.row(j)?;
                            let neg_b = compute_representation(ni, nv, &item_emb, &item_bias, k, &mut j_rep);
                            let coeff = 1.0 - sigmoid(pos_score - (u_b + neg_b + simd::dot(&u_rep, &j_rep)));
                            apply_pairwise_step(
                                coeff,
                                &u_rep,
                                &i_rep,
                                &j_rep,
                                &mut grad_u,
                                &mut grad_i,
                                &mut grad_j,
                                uf_idx,
                                uf_val,
                                if_pos_idx,
                                if_pos_val,
                                ni,
                                nv,
                                &mut user_emb,
                                &mut user_bias,
                                &mut grad_sq_u,
                                &mut grad_sq_ub,
                                &mut item_emb,
                                &mut item_bias,
                                &mut grad_sq_i,
                                &mut grad_sq_ib,
                                k,
                                lr,
                                u_alpha,
                                i_alpha,
                            );
                        }
                        LightFmLoss::Logistic => {
                            // Positive: maximize sigmoid(pos_score) => grad = -(1 - sigmoid(pos_score)).
                            let g_pos = -(1.0 - sigmoid(pos_score));
                            for d in 0..k {
                                grad_u[d] = g_pos * i_rep[d];
                                grad_i[d] = g_pos * u_rep[d];
                            }
                            adagrad_update(
                                uf_idx,
                                uf_val,
                                &grad_u,
                                g_pos,
                                &mut user_emb,
                                &mut user_bias,
                                &mut grad_sq_u,
                                &mut grad_sq_ub,
                                k,
                                lr,
                                u_alpha,
                            );
                            adagrad_update(
                                if_pos_idx,
                                if_pos_val,
                                &grad_i,
                                g_pos,
                                &mut item_emb,
                                &mut item_bias,
                                &mut grad_sq_i,
                                &mut grad_sq_ib,
                                k,
                                lr,
                                i_alpha,
                            );

                            // Negative: minimize sigmoid(neg_score) => grad = sigmoid(neg_score).
                            let j = sample_negative(&mut rng, n_items, pos_cols);
                            let (ni, nv) = if_view.row(j)?;
                            let u_b2 = compute_representation(uf_idx, uf_val, &user_emb, &user_bias, k, &mut u_rep);
                            let neg_b = compute_representation(ni, nv, &item_emb, &item_bias, k, &mut j_rep);
                            let g_neg = sigmoid(u_b2 + neg_b + simd::dot(&u_rep, &j_rep));
                            for d in 0..k {
                                grad_u[d] = g_neg * j_rep[d];
                                grad_j[d] = g_neg * u_rep[d];
                            }
                            adagrad_update(
                                uf_idx,
                                uf_val,
                                &grad_u,
                                g_neg,
                                &mut user_emb,
                                &mut user_bias,
                                &mut grad_sq_u,
                                &mut grad_sq_ub,
                                k,
                                lr,
                                u_alpha,
                            );
                            adagrad_update(
                                ni,
                                nv,
                                &grad_j,
                                g_neg,
                                &mut item_emb,
                                &mut item_bias,
                                &mut grad_sq_i,
                                &mut grad_sq_ib,
                                k,
                                lr,
                                i_alpha,
                            );
                        }
                    }
                }
            }
        }

        let (user_factors, user_biases) = fold_features(&uf_view, &user_emb, &user_bias, k)?;
        let (item_factors, item_biases) = fold_features(&if_view, &item_emb, &item_bias, k)?;

        Ok(LightFmModel {
            user_feature_embeddings: user_emb,
            item_feature_embeddings: item_emb,
            user_feature_biases: user_bias,
            item_feature_biases: item_bias,
            user_factors,
            item_factors,
            user_biases,
            item_biases,
            n_users,
            n_items,
            n_user_features: n_uf,
            n_item_features: n_if,
            factors: k,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if !self.user_alpha.is_finite() || self.user_alpha < 0.0 {
            return Err(Error::InvalidParameter("user_alpha must be finite and >= 0".into()));
        }
        if !self.item_alpha.is_finite() || self.item_alpha < 0.0 {
            return Err(Error::InvalidParameter("item_alpha must be finite and >= 0".into()));
        }
        if self.loss == LightFmLoss::Warp && self.max_sampled == 0 {
            return Err(Error::InvalidParameter("max_sampled must be > 0 for WARP loss".into()));
        }
        Ok(())
    }
}

/// Fitted hybrid LightFM model storing both raw side-feature embeddings (for
/// cold-start scoring) and folded dense user/item tables (for fast serving).
#[derive(Debug, Clone)]
pub struct LightFmModel {
    /// Raw user feature embeddings of shape `(n_user_features, factors)`.
    pub user_feature_embeddings: Vec<f32>,
    /// Raw item feature embeddings of shape `(n_item_features, factors)`.
    pub item_feature_embeddings: Vec<f32>,
    /// Raw user feature biases of length `n_user_features`.
    pub user_feature_biases: Vec<f32>,
    /// Raw item feature biases of length `n_item_features`.
    pub item_feature_biases: Vec<f32>,
    /// Folded dense user factor matrix of shape `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Folded dense item factor matrix of shape `(n_items, factors)`.
    pub item_factors: Vec<f32>,
    /// Folded per-user bias vector of length `n_users`.
    pub user_biases: Vec<f32>,
    /// Folded per-item bias vector of length `n_items`.
    pub item_biases: Vec<f32>,
    /// Number of training users.
    pub n_users: usize,
    /// Number of training items.
    pub n_items: usize,
    /// Number of user side features.
    pub n_user_features: usize,
    /// Number of item side features.
    pub n_item_features: usize,
    /// Latent embedding dimension.
    pub factors: usize,
}

impl LightFmModel {
    /// Recommend top-`n` items for an existing user, optionally excluding sorted item IDs.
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
        Ok(self.score_user_vector(
            &self.user_factors[user_id * k..(user_id + 1) * k],
            self.user_biases[user_id],
            n,
            exclude_sorted,
        ))
    }

    /// Recommend top-`n` items for an unseen (cold-start) user described by
    /// sparse side features `(feat_indices, feat_values)`.
    pub fn recommend_cold_user(
        &self,
        feat_indices: &[i32],
        feat_values: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if feat_indices.len() != feat_values.len() {
            return Err(Error::InvalidShape(format!(
                "feat_indices len {} != feat_values len {}",
                feat_indices.len(),
                feat_values.len()
            )));
        }
        for &f in feat_indices {
            if f < 0 || (f as usize) >= self.n_user_features {
                return Err(Error::InvalidIndex(format!(
                    "user feature index {f} out of bounds for n_user_features={}",
                    self.n_user_features
                )));
            }
        }
        for (pos, &v) in feat_values.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "non-finite feature value {v} at offset {pos}"
                )));
            }
        }
        let mut u_vec = vec![0.0f32; self.factors];
        let u_bias = compute_representation(
            feat_indices,
            feat_values,
            &self.user_feature_embeddings,
            &self.user_feature_biases,
            self.factors,
            &mut u_vec,
        );
        Ok(self.score_user_vector(&u_vec, u_bias, n, exclude_sorted))
    }

    /// Recommend top-`n` items for a batch of users using memory-bounded tiled scoring.
    #[allow(clippy::type_complexity)]
    pub fn recommend_batch(
        &self,
        user_ids: &[usize],
        n: usize,
        exclude_indptr: Option<&[i64]>,
        exclude_indices: Option<&[i32]>,
    ) -> Result<Vec<(i32, Vec<(i32, f32)>)>> {
        let biases = ScoreBiases {
            global: 0.0,
            user: Some(&self.user_biases),
            item: Some(&self.item_biases),
        };
        let (out_users, out_items, out_scores) = score_users_tiled(
            &self.user_factors,
            self.n_users,
            &self.item_factors,
            self.n_items,
            self.factors,
            biases,
            exclude_indptr,
            exclude_indices,
            Some(user_ids),
            n,
            DEFAULT_SCORE_BUDGET_BYTES,
        )?;
        let mut grouped = Vec::with_capacity(user_ids.len());
        let mut cursor = 0usize;
        for &u in user_ids {
            let uid = u as i32;
            let mut recs = Vec::new();
            while cursor < out_users.len() && out_users[cursor] == uid {
                recs.push((out_items[cursor], out_scores[cursor]));
                cursor += 1;
            }
            grouped.push((uid, recs));
        }
        Ok(grouped)
    }

    fn score_user_vector(
        &self,
        u_vec: &[f32],
        u_bias: f32,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> (Vec<i32>, Vec<f32>) {
        if n == 0 || self.n_items == 0 {
            return (Vec::new(), Vec::new());
        }
        let k = self.factors;
        let mut scores = Vec::with_capacity(self.n_items);
        for i in 0..self.n_items {
            scores.push(u_bias + self.item_biases[i] + simd::dot(u_vec, &self.item_factors[i * k..(i + 1) * k]));
        }
        top_k_from_scores(&scores, n, exclude_sorted)
    }
}

/// Build an identity CSR matrix of shape `(n, n)`.
fn identity_csr(n: usize) -> Result<CsrMatrix> {
    CsrMatrix::new((0..=n as i64).collect(), (0..n as i32).collect(), vec![1.0f32; n], n, n)
}

/// Compute the dense representation vector and scalar bias for a sparse feature row.
#[inline]
fn compute_representation(
    feat_indices: &[i32],
    feat_values: &[f32],
    embeddings: &[f32],
    biases: &[f32],
    k: usize,
    out: &mut [f32],
) -> f32 {
    out.fill(0.0);
    let mut b = 0.0f32;
    for (&f, &v) in feat_indices.iter().zip(feat_values.iter()) {
        let fi = f as usize;
        simd::axpy(v, &embeddings[fi * k..(fi + 1) * k], out);
        b += v * biases[fi];
    }
    b
}

/// Apply one shared pairwise ranking AdaGrad step (used by both WARP and BPR).
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_pairwise_step(
    coeff: f32,
    u_rep: &[f32],
    i_rep: &[f32],
    j_rep: &[f32],
    grad_u: &mut [f32],
    grad_i: &mut [f32],
    grad_j: &mut [f32],
    uf_idx: &[i32],
    uf_val: &[f32],
    pi_idx: &[i32],
    pi_val: &[f32],
    ni_idx: &[i32],
    ni_val: &[f32],
    user_emb: &mut [f32],
    user_bias: &mut [f32],
    grad_sq_u: &mut [f32],
    grad_sq_ub: &mut [f32],
    item_emb: &mut [f32],
    item_bias: &mut [f32],
    grad_sq_i: &mut [f32],
    grad_sq_ib: &mut [f32],
    k: usize,
    lr: f32,
    u_alpha: f32,
    i_alpha: f32,
) {
    for d in 0..k {
        grad_u[d] = coeff * (j_rep[d] - i_rep[d]);
        grad_i[d] = -coeff * u_rep[d];
        grad_j[d] = coeff * u_rep[d];
    }
    adagrad_update(
        uf_idx, uf_val, grad_u, 0.0, user_emb, user_bias, grad_sq_u, grad_sq_ub, k, lr, u_alpha,
    );
    // Aggregate positive (-coeff * u_rep) and negative (+coeff * u_rep) item-feature weights
    // per feature ID using thread-local scratch so shared features receive a single exact AdaGrad update.
    thread_local! {
        static AGG_FEATS: std::cell::RefCell<ahash::AHashMap<i32, f32>> =
            std::cell::RefCell::new(ahash::AHashMap::new());
    }
    AGG_FEATS.with(|cell| {
        let mut agg_item_feats = cell.borrow_mut();
        agg_item_feats.clear();
        for (&f, &v) in pi_idx.iter().zip(pi_val.iter()) {
            *agg_item_feats.entry(f).or_insert(0.0) -= v;
        }
        for (&f, &v) in ni_idx.iter().zip(ni_val.iter()) {
            *agg_item_feats.entry(f).or_insert(0.0) += v;
        }
        for (&f, &net_v) in agg_item_feats.iter() {
            if net_v == 0.0 && i_alpha == 0.0 {
                continue;
            }
            let fi = f as usize;
            let base = fi * k;
            for (d, &gr) in grad_j.iter().enumerate().take(k) {
                let idx = base + d;
                let g = gr * net_v + i_alpha * item_emb[idx];
                grad_sq_i[idx] += g * g;
                item_emb[idx] -= (lr / grad_sq_i[idx].sqrt()) * g;
            }
            if coeff != 0.0 || i_alpha != 0.0 {
                let gb = coeff * net_v + i_alpha * item_bias[fi];
                grad_sq_ib[fi] += gb * gb;
                item_bias[fi] -= (lr / grad_sq_ib[fi].sqrt()) * gb;
            }
        }
    });
}

/// Apply an L2-regularized AdaGrad update to all features active in a sparse row.
#[allow(clippy::too_many_arguments)]
#[inline]
fn adagrad_update(
    feat_indices: &[i32],
    feat_values: &[f32],
    grad_rep: &[f32],
    grad_bias: f32,
    embeddings: &mut [f32],
    biases: &mut [f32],
    grad_sq_emb: &mut [f32],
    grad_sq_bias: &mut [f32],
    k: usize,
    lr: f32,
    alpha: f32,
) {
    for (&f, &v) in feat_indices.iter().zip(feat_values.iter()) {
        let fi = f as usize;
        let base = fi * k;
        for (d, &gr) in grad_rep.iter().enumerate().take(k) {
            let idx = base + d;
            let g = gr * v + alpha * embeddings[idx];
            grad_sq_emb[idx] += g * g;
            embeddings[idx] -= (lr / grad_sq_emb[idx].sqrt()) * g;
        }
        if grad_bias != 0.0 || alpha != 0.0 {
            let gb = grad_bias * v + alpha * biases[fi];
            grad_sq_bias[fi] += gb * gb;
            biases[fi] -= (lr / grad_sq_bias[fi].sqrt()) * gb;
        }
    }
}

/// Sample a uniformly random negative item index not present in sorted `pos_cols`.
#[inline]
fn sample_negative(rng: &mut XorShift64, n_items: usize, pos_cols: &[i32]) -> usize {
    loop {
        let cand = rng.next_usize(n_items);
        if pos_cols.binary_search(&(cand as i32)).is_err() {
            return cand;
        }
    }
}

/// Compute the `r`-th harmonic number `H(r)` (exact for small `r`, asymptotic otherwise).
#[inline]
fn harmonic_number(r: usize) -> f32 {
    if r == 0 {
        return 0.0;
    }
    if r <= 1000 {
        (1..=r).map(|m| 1.0 / (m as f32)).sum()
    } else {
        (r as f32).ln() + EULER_MASCHERONI
    }
}

/// Fold sparse feature embeddings and biases into dense entity factor and bias tables.
fn fold_features(features: &CsrView<'_>, embeddings: &[f32], biases: &[f32], k: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let n_rows = features.n_rows();
    let fold_row = |r: usize| {
        let (idx, val) = features.row(r).expect("row index in bounds");
        let mut vec = vec![0.0f32; k];
        let b = compute_representation(idx, val, embeddings, biases, k, &mut vec);
        (vec, b)
    };
    #[cfg(feature = "parallel")]
    let rows: Vec<(Vec<f32>, f32)> = (0..n_rows).into_par_iter().map(fold_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<(Vec<f32>, f32)> = (0..n_rows).map(fold_row).collect();

    let mut factors = Vec::with_capacity(n_rows * k);
    let mut dense_biases = Vec::with_capacity(n_rows);
    for (vec, b) in rows {
        factors.extend_from_slice(&vec);
        dense_biases.push(b);
    }
    Ok((factors, dense_biases))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_cluster_interactions() -> CsrMatrix {
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for u in 0..4i32 {
            for i in 0..4i32 {
                rows.push(u);
                cols.push(i);
                vals.push(1.0);
            }
        }
        for u in 4..8i32 {
            for i in 4..8i32 {
                rows.push(u);
                cols.push(i);
                vals.push(1.0);
            }
        }
        CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
    }

    #[test]
    fn warp_recovers_two_cluster_structure() {
        let inter = two_cluster_interactions();
        let model = LightFm::new()
            .factors(16)
            .loss(LightFmLoss::Warp)
            .learning_rate(0.1)
            .epochs(40)
            .max_sampled(8)
            .seed(42)
            .fit(&inter.as_view(), None, None)
            .unwrap();

        for u in 0..4usize {
            let (recs, _) = model.recommend_items(u, 4, None).unwrap();
            assert_eq!(recs.len(), 4);
            assert!(
                recs.iter().all(|&i| (0..4).contains(&i)),
                "cluster 0 user {u} got {recs:?}"
            );
        }
        for u in 4..8usize {
            let (recs, _) = model.recommend_items(u, 4, None).unwrap();
            assert_eq!(recs.len(), 4);
            assert!(
                recs.iter().all(|&i| (4..8).contains(&i)),
                "cluster 1 user {u} got {recs:?}"
            );
        }
        let batch = model.recommend_batch(&[0, 5], 2, None, None).unwrap();
        assert_eq!(batch.len(), 2);
        assert!(batch[0].1.iter().all(|&(i, _)| (0..4).contains(&i)));
        assert!(batch[1].1.iter().all(|&(i, _)| (4..8).contains(&i)));
    }

    #[test]
    fn bpr_and_logistic_are_deterministic() {
        let inter = two_cluster_interactions();
        for loss in [LightFmLoss::Bpr, LightFmLoss::Logistic] {
            let builder = LightFm::new()
                .factors(8)
                .loss(loss)
                .learning_rate(0.08)
                .epochs(15)
                .seed(123);
            let m1 = builder.fit(&inter.as_view(), None, None).unwrap();
            let m2 = builder.fit(&inter.as_view(), None, None).unwrap();
            assert_eq!(m1.user_factors, m2.user_factors);
            assert_eq!(m1.item_factors, m2.item_factors);
            assert_eq!(m1.user_biases, m2.user_biases);
            assert_eq!(m1.item_biases, m2.item_biases);
        }
    }

    #[test]
    fn cold_start_user_feature_scoring_matches_cluster() {
        let inter = two_cluster_interactions();
        let uf = CsrMatrix::from_coo(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 0, 0, 0, 1, 1, 1, 1], &[1.0; 8], 8, 2).unwrap();
        let itf = CsrMatrix::from_coo(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 0, 0, 0, 1, 1, 1, 1], &[1.0; 8], 8, 2).unwrap();
        let model = LightFm::new()
            .factors(8)
            .loss(LightFmLoss::Warp)
            .learning_rate(0.1)
            .epochs(30)
            .seed(7)
            .fit(&inter.as_view(), Some(&uf.as_view()), Some(&itf.as_view()))
            .unwrap();

        let (c0, _) = model.recommend_cold_user(&[0], &[1.0], 4, None).unwrap();
        assert!(c0.iter().all(|&i| (0..4).contains(&i)), "cold user 0 got {c0:?}");
        let (c1, _) = model.recommend_cold_user(&[1], &[1.0], 4, None).unwrap();
        assert!(c1.iter().all(|&i| (4..8).contains(&i)), "cold user 1 got {c1:?}");
    }

    #[test]
    fn invalid_shapes_and_parameters_return_err() {
        let inter = two_cluster_interactions();
        let bad = CsrMatrix::from_coo(&[0], &[0], &[1.0], 3, 2).unwrap();
        assert!(LightFm::new().factors(0).fit(&inter.as_view(), None, None).is_err());
        assert!(
            LightFm::new()
                .learning_rate(-0.1)
                .fit(&inter.as_view(), None, None)
                .is_err()
        );
        assert!(
            LightFm::new()
                .user_alpha(-1.0)
                .fit(&inter.as_view(), None, None)
                .is_err()
        );
        assert!(LightFm::new().max_sampled(0).fit(&inter.as_view(), None, None).is_err());
        assert!(
            LightFm::new()
                .fit(&inter.as_view(), Some(&bad.as_view()), None)
                .is_err()
        );
        assert!(
            LightFm::new()
                .fit(&inter.as_view(), None, Some(&bad.as_view()))
                .is_err()
        );

        let model = LightFm::new()
            .factors(4)
            .epochs(1)
            .fit(&inter.as_view(), None, None)
            .unwrap();
        assert!(model.recommend_items(99, 2, None).is_err());
        assert!(model.recommend_cold_user(&[0], &[1.0, 2.0], 2, None).is_err());
        assert!(model.recommend_cold_user(&[99], &[1.0], 2, None).is_err());
    }
}
