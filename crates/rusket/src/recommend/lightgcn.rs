//! Safe LightGCN (Light Graph Convolution Network) with optional SGL InfoNCE loss.
//!
//! Fixes:
//! - Eliminates all raw-pointer `usize` smuggling and `unsafe` aliasing.
//! - Fixes tail-user drop via `div_ceil`.
//! - Trains BPR across ALL interactions per epoch (not 1/user/epoch).
//! - L2-normalizes embeddings and uses max-subtraction log-sum-exp for InfoNCE (zero NaN).
//! - Runs final `propagate()` and returns propagated `(user_embeddings, item_embeddings)`.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::{log_sigmoid, sigmoid};
use crate::math::rng::XorShift64;
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

fn init_embeddings(n: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let scale = (1.0f32 / k as f32).sqrt() * 0.1;
    let mut out = vec![0.0f32; n * k];
    for v in &mut out {
        *v = (rng.next_f32() * 2.0 - 1.0) * scale;
    }
    out
}

/// Edge-dropout graph augmentation for SGL contrastive learning.
fn edge_dropout(u_csr: &CsrView<'_>, p: f32, seed: u64) -> (CsrMatrix, CsrMatrix, Vec<f32>, Vec<f32>) {
    let n_users = u_csr.n_rows();
    let n_items = u_csr.n_cols();
    let mut rng = XorShift64::new(seed);

    let mut indptr = Vec::with_capacity(n_users + 1);
    indptr.push(0i64);
    let mut indices = Vec::with_capacity((u_csr.nnz() as f32 * (1.0 - p).max(0.1)) as usize);
    for u in 0..n_users {
        let s = u_csr.indptr()[u] as usize;
        let e = u_csr.indptr()[u + 1] as usize;
        for &it in &u_csr.indices()[s..e] {
            if rng.next_f32() >= p {
                indices.push(it);
            }
        }
        indptr.push(indices.len() as i64);
    }
    let data = vec![1.0f32; indices.len()];
    let dropped_u = CsrMatrix::new(indptr, indices, data, n_users, n_items).unwrap_or_else(|_| u_csr.to_owned());
    let dropped_i = dropped_u.transpose();

    let d_u = (0..n_users)
        .map(|u| (dropped_u.indptr()[u + 1] - dropped_u.indptr()[u]) as f32)
        .collect();
    let d_i = (0..n_items)
        .map(|i| (dropped_i.indptr()[i + 1] - dropped_i.indptr()[i]) as f32)
        .collect();
    (dropped_u, dropped_i, d_u, d_i)
}

/// Numerically stable InfoNCE loss & gradients with L2 normalization and max-subtraction.
fn compute_infonce_loss(
    v1: &[f32],
    v2: &[f32],
    k: usize,
    n_entities: usize,
    temp: f32,
    batch_size: usize,
) -> (f32, Vec<f32>, Vec<f32>) {
    if n_entities == 0 || k == 0 {
        return (0.0, vec![0.0; n_entities * k], vec![0.0; n_entities * k]);
    }
    let eps = 1e-8f32;
    let inv_temp = 1.0 / temp.max(1e-4);

    // Precompute L2-normalized views and their norms for exact chain-rule gradients.
    let mut n1 = vec![0.0f32; n_entities * k];
    let mut n2 = vec![0.0f32; n_entities * k];
    let mut norms1 = vec![0.0f32; n_entities];
    let mut norms2 = vec![0.0f32; n_entities];

    for i in 0..n_entities {
        let off = i * k;
        let s1 = simd::norm(&v1[off..off + k]);
        let s2 = simd::norm(&v2[off..off + k]);
        norms1[i] = s1;
        norms2[i] = s2;
        if s1 > eps {
            let inv = 1.0 / s1;
            for f in 0..k {
                n1[off + f] = v1[off + f] * inv;
            }
        }
        if s2 > eps {
            let inv = 1.0 / s2;
            for f in 0..k {
                n2[off + f] = v2[off + f] * inv;
            }
        }
    }

    let mut g1 = vec![0.0f32; n_entities * k];
    let mut g2 = vec![0.0f32; n_entities * k];
    let mut total_loss = 0.0f32;
    let chunk = batch_size.max(1);

    let mut logits = Vec::with_capacity(chunk);
    let mut probs = Vec::with_capacity(chunk);
    let mut gn1 = vec![0.0f32; k];

    let mut start = 0usize;
    while start < n_entities {
        let end = (start + chunk).min(n_entities);
        let len = end - start;

        for i in start..end {
            if norms1[i] <= eps || norms2[i] <= eps {
                continue;
            }
            let ni = &n1[i * k..(i + 1) * k];

            logits.clear();
            let mut max_logit = f32::NEG_INFINITY;
            for j in start..end {
                let s = simd::dot(ni, &n2[j * k..(j + 1) * k]) * inv_temp;
                if s > max_logit {
                    max_logit = s;
                }
                logits.push(s);
            }
            if !max_logit.is_finite() {
                continue;
            }

            let mut sum_exp = 0.0f32;
            probs.clear();
            for &l in &logits {
                let e = (l - max_logit).exp();
                probs.push(e);
                sum_exp += e;
            }
            if sum_exp <= 0.0 || !sum_exp.is_finite() {
                continue;
            }
            let inv_sum = 1.0 / sum_exp;
            for p in &mut probs {
                *p *= inv_sum;
            }

            let pos_logit = logits[i - start];
            total_loss += (max_logit + sum_exp.ln()) - pos_logit;

            // Gradient w.r.t. normalized embeddings n1[i] and n2[j].
            gn1.fill(0.0);
            for (local_j, &prob_j) in probs.iter().enumerate().take(len) {
                let j = start + local_j;
                let grad_s = if j == i { prob_j - 1.0 } else { prob_j };
                let g_factor = grad_s * inv_temp;
                simd::axpy(g_factor, &n2[j * k..(j + 1) * k], &mut gn1);

                // Chain rule through L2 normalization for v2[j].
                let nj_norm = norms2[j];
                if nj_norm > eps {
                    let nj = &n2[j * k..(j + 1) * k];
                    let dot_gn = simd::dot(ni, nj) * g_factor;
                    let inv_norm = 1.0 / nj_norm;
                    let g2_j = &mut g2[j * k..(j + 1) * k];
                    for f in 0..k {
                        g2_j[f] += (g_factor * ni[f] - dot_gn * nj[f]) * inv_norm;
                    }
                }
            }

            // Chain rule through L2 normalization for v1[i].
            let ni_norm = norms1[i];
            if ni_norm > eps {
                let dot_gn = simd::dot(&gn1, ni);
                let inv_norm = 1.0 / ni_norm;
                let g1_i = &mut g1[i * k..(i + 1) * k];
                for f in 0..k {
                    g1_i[f] += (gn1[f] - dot_gn * ni[f]) * inv_norm;
                }
            }
        }

        start = end;
    }

    (total_loss, g1, g2)
}

/// Safe LightGCN neighborhood propagation returning mean of layers `0..=k_layers`.
#[allow(clippy::too_many_arguments)]
fn propagate(
    e_u: &[f32],
    e_i: &[f32],
    k: usize,
    u_indptr: &[i64],
    u_indices: &[i32],
    i_indptr: &[i64],
    i_indices: &[i32],
    d_u: &[f32],
    d_i: &[f32],
    k_layers: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n_users = d_u.len();
    let n_items = d_i.len();

    let inv_sqrt_u: Vec<f32> = d_u
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
        .collect();
    let inv_sqrt_i: Vec<f32> = d_i
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
        .collect();

    let mut final_u = e_u.to_vec();
    let mut final_i = e_i.to_vec();
    let mut curr_u = e_u.to_vec();
    let mut curr_i = e_i.to_vec();

    for _ in 0..k_layers {
        let mut next_u = vec![0.0f32; n_users * k];
        let agg_u = |(u, out): (usize, &mut [f32])| {
            let s = u_indptr[u] as usize;
            let e = u_indptr[u + 1] as usize;
            if s == e {
                return;
            }
            let nu = inv_sqrt_u[u];
            for &i_raw in &u_indices[s..e] {
                let i = i_raw as usize;
                let alpha = nu * inv_sqrt_i[i];
                simd::axpy(alpha, &curr_i[i * k..(i + 1) * k], out);
            }
        };
        #[cfg(feature = "parallel")]
        next_u.par_chunks_mut(k).enumerate().for_each(agg_u);
        #[cfg(not(feature = "parallel"))]
        next_u.chunks_mut(k).enumerate().for_each(agg_u);

        let mut next_i = vec![0.0f32; n_items * k];
        let agg_i = |(i, out): (usize, &mut [f32])| {
            let s = i_indptr[i] as usize;
            let e = i_indptr[i + 1] as usize;
            if s == e {
                return;
            }
            let ni = inv_sqrt_i[i];
            for &u_raw in &i_indices[s..e] {
                let u = u_raw as usize;
                let alpha = ni * inv_sqrt_u[u];
                simd::axpy(alpha, &curr_u[u * k..(u + 1) * k], out);
            }
        };
        #[cfg(feature = "parallel")]
        next_i.par_chunks_mut(k).enumerate().for_each(agg_i);
        #[cfg(not(feature = "parallel"))]
        next_i.chunks_mut(k).enumerate().for_each(agg_i);

        for (a, &b) in final_u.iter_mut().zip(&next_u) {
            *a += b;
        }
        for (a, &b) in final_i.iter_mut().zip(&next_i) {
            *a += b;
        }

        curr_u = next_u;
        curr_i = next_i;
    }

    let scale = 1.0f32 / (k_layers as f32 + 1.0);
    for v in &mut final_u {
        *v *= scale;
    }
    for v in &mut final_i {
        *v *= scale;
    }

    (final_u, final_i)
}

/// Builder for fitting a [`LightGcnModel`].
#[derive(Debug, Clone)]
pub struct LightGcn {
    /// Embedding dimension `k`.
    pub factors: usize,
    /// Number of graph convolution propagation layers.
    pub n_layers: usize,
    /// Adam learning rate.
    pub learning_rate: f32,
    /// L2 regularization strength on base embeddings.
    pub regularization: f32,
    /// Edge-dropout ratio for optional SGL contrastive loss (`0.0` disables SSL).
    pub ssl_ratio: f32,
    /// InfoNCE softmax temperature.
    pub ssl_temp: f32,
    /// Weight multiplier on the SSL contrastive loss.
    pub ssl_weight: f32,
    /// Number of training epochs.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for LightGcn {
    fn default() -> Self {
        Self {
            factors: 64,
            n_layers: 3,
            learning_rate: 0.005,
            regularization: 1e-4,
            ssl_ratio: 0.0,
            ssl_temp: 0.2,
            ssl_weight: 0.1,
            iterations: 50,
            seed: 42,
        }
    }
}

impl LightGcn {
    /// Create a new [`LightGcn`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the embedding dimension `factors`.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the number of propagation layers.
    pub fn n_layers(mut self, n_layers: usize) -> Self {
        self.n_layers = n_layers;
        self
    }

    /// Set the Adam learning rate.
    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Set the L2 regularization parameter.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    /// Set SGL edge-dropout ratio (`0.0` disables contrastive SSL).
    pub fn ssl_ratio(mut self, ssl_ratio: f32) -> Self {
        self.ssl_ratio = ssl_ratio;
        self
    }

    /// Set InfoNCE softmax temperature.
    pub fn ssl_temp(mut self, ssl_temp: f32) -> Self {
        self.ssl_temp = ssl_temp;
        self
    }

    /// Set InfoNCE loss weight.
    pub fn ssl_weight(mut self, ssl_weight: f32) -> Self {
        self.ssl_weight = ssl_weight;
        self
    }

    /// Set number of training epochs.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit LightGCN on an implicit interaction CSR matrix.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<LightGcnModel> {
        self.fit_with_progress(interactions, None)
    }

    /// Fit LightGCN with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        interactions: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<LightGcnModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
        }
        if !(0.0..1.0).contains(&self.ssl_ratio) {
            return Err(Error::InvalidParameter("ssl_ratio must be in [0.0, 1.0)".into()));
        }
        if !self.ssl_weight.is_finite() || self.ssl_weight < 0.0 {
            return Err(Error::InvalidParameter("ssl_weight must be finite and >= 0".into()));
        }
        if !self.ssl_temp.is_finite() || self.ssl_temp <= 0.0 {
            return Err(Error::InvalidParameter("ssl_temp must be finite and > 0".into()));
        }

        // Ensure canonical sorted rows for exact binary_search negative checks.
        let canon_owned: Option<CsrMatrix> = if interactions.is_canonical() {
            None
        } else {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            Some(m)
        };
        let u_csr = match &canon_owned {
            Some(m) => m.as_view(),
            None => *interactions,
        };
        let i_csr = u_csr.transpose();

        let n_users = u_csr.n_rows();
        let n_items = u_csr.n_cols();
        let k = self.factors;

        let d_u: Vec<f32> = (0..n_users)
            .map(|u| (u_csr.indptr()[u + 1] - u_csr.indptr()[u]) as f32)
            .collect();
        let d_i: Vec<f32> = (0..n_items)
            .map(|i| (i_csr.indptr()[i + 1] - i_csr.indptr()[i]) as f32)
            .collect();

        let mut e_u = init_embeddings(n_users, k, self.seed);
        let mut e_i = init_embeddings(n_items, k, self.seed.wrapping_add(1));

        let mut m_u = vec![0.0f32; n_users * k];
        let mut v_u = vec![0.0f32; n_users * k];
        let mut m_i = vec![0.0f32; n_items * k];
        let mut v_i = vec![0.0f32; n_items * k];

        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;

        let u_ip = u_csr.indptr();
        let u_ix = u_csr.indices();
        let i_ip = i_csr.indptr();
        let i_ix = i_csr.indices();

        #[cfg(feature = "parallel")]
        let num_threads = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let num_threads = 1usize;

        let chunk = n_users.div_ceil(num_threads).max(1);
        let use_ssl = self.ssl_ratio > 0.0 && self.ssl_weight > 0.0;

        for iter in 0..self.iterations {
            let (final_u, final_i) = propagate(&e_u, &e_i, k, u_ip, u_ix, i_ip, i_ix, &d_u, &d_i, self.n_layers);

            // Safe partitioned BPR gradient accumulation across ALL interactions per user.
            let compute_partition = |tid: usize| -> (f32, Vec<f32>, Vec<f32>) {
                let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(tid as u64 * 997));
                let mut local_loss = 0.0f32;
                let u_start = tid * chunk;
                let u_end = (u_start + chunk).min(n_users);
                let mut local_gu = vec![0.0f32; (u_end.saturating_sub(u_start)) * k];
                let mut local_gi = vec![0.0f32; n_items * k];

                for u in u_start..u_end {
                    let s = u_ip[u] as usize;
                    let e = u_ip[u + 1] as usize;
                    if s == e || e - s >= n_items {
                        continue;
                    }
                    let u_slice = &final_u[u * k..(u + 1) * k];
                    let gu_row = &mut local_gu[(u - u_start) * k..(u - u_start + 1) * k];

                    for &i_raw in &u_ix[s..e] {
                        let i = i_raw as usize;
                        let mut j = rng.next_usize(n_items);
                        let mut found = false;
                        for _ in 0..32 {
                            if j != i && u_ix[s..e].binary_search(&(j as i32)).is_err() {
                                found = true;
                                break;
                            }
                            j = rng.next_usize(n_items);
                        }
                        if !found {
                            continue;
                        }

                        let yi = &final_i[i * k..(i + 1) * k];
                        let yj = &final_i[j * k..(j + 1) * k];
                        let diff = simd::dot(u_slice, yi) - simd::dot(u_slice, yj);
                        local_loss -= log_sigmoid(diff);
                        let g = sigmoid(diff) - 1.0;

                        for f in 0..k {
                            gu_row[f] += g * (yi[f] - yj[f]);
                        }
                        simd::axpy(g, u_slice, &mut local_gi[i * k..(i + 1) * k]);
                        simd::axpy(-g, u_slice, &mut local_gi[j * k..(j + 1) * k]);
                    }
                }
                (local_loss, local_gu, local_gi)
            };

            #[cfg(feature = "parallel")]
            let parts: Vec<(f32, Vec<f32>, Vec<f32>)> =
                (0..num_threads).into_par_iter().map(compute_partition).collect();
            #[cfg(not(feature = "parallel"))]
            let parts: Vec<(f32, Vec<f32>, Vec<f32>)> = (0..num_threads).map(compute_partition).collect();

            let mut total_loss = 0.0f32;
            let mut g_fu = vec![0.0f32; n_users * k];
            let mut g_fi = vec![0.0f32; n_items * k];
            for (tid, (l, gu_part, gi_part)) in parts.into_iter().enumerate() {
                total_loss += l;
                let u_start = tid * chunk;
                let u_end = (u_start + chunk).min(n_users);
                if u_start < u_end {
                    g_fu[u_start * k..u_end * k].copy_from_slice(&gu_part);
                }
                for (a, &b) in g_fi.iter_mut().zip(&gi_part) {
                    *a += b;
                }
            }

            let mut g_eu_ssl = vec![0.0f32; n_users * k];
            let mut g_ei_ssl = vec![0.0f32; n_items * k];
            if use_ssl {
                let (v1_u_csr, v1_i_csr, v1_du, v1_di) =
                    edge_dropout(&u_csr, self.ssl_ratio, self.seed.wrapping_add(iter as u64 * 3 + 11));
                let (v2_u_csr, v2_i_csr, v2_du, v2_di) =
                    edge_dropout(&u_csr, self.ssl_ratio, self.seed.wrapping_add(iter as u64 * 7 + 23));

                let (v1_u, v1_i) = propagate(
                    &e_u,
                    &e_i,
                    k,
                    v1_u_csr.indptr(),
                    v1_u_csr.indices(),
                    v1_i_csr.indptr(),
                    v1_i_csr.indices(),
                    &v1_du,
                    &v1_di,
                    self.n_layers,
                );
                let (v2_u, v2_i) = propagate(
                    &e_u,
                    &e_i,
                    k,
                    v2_u_csr.indptr(),
                    v2_u_csr.indices(),
                    v2_i_csr.indptr(),
                    v2_i_csr.indices(),
                    &v2_du,
                    &v2_di,
                    self.n_layers,
                );

                let (_, g1_u, g2_u) = compute_infonce_loss(&v1_u, &v2_u, k, n_users, self.ssl_temp, 256);
                let (_, g1_i, g2_i) = compute_infonce_loss(&v1_i, &v2_i, k, n_items, self.ssl_temp, 256);

                let (g_eu_v1, g_ei_v1) = propagate(
                    &g1_u,
                    &g1_i,
                    k,
                    v1_u_csr.indptr(),
                    v1_u_csr.indices(),
                    v1_i_csr.indptr(),
                    v1_i_csr.indices(),
                    &v1_du,
                    &v1_di,
                    self.n_layers,
                );
                let (g_eu_v2, g_ei_v2) = propagate(
                    &g2_u,
                    &g2_i,
                    k,
                    v2_u_csr.indptr(),
                    v2_u_csr.indices(),
                    v2_i_csr.indptr(),
                    v2_i_csr.indices(),
                    &v2_du,
                    &v2_di,
                    self.n_layers,
                );

                for idx in 0..g_eu_ssl.len() {
                    g_eu_ssl[idx] = (g_eu_v1[idx] + g_eu_v2[idx]) * self.ssl_weight;
                }
                for idx in 0..g_ei_ssl.len() {
                    g_ei_ssl[idx] = (g_ei_v1[idx] + g_ei_v2[idx]) * self.ssl_weight;
                }
            }

            let (g_eu, g_ei) = propagate(&g_fu, &g_fi, k, u_ip, u_ix, i_ip, i_ix, &d_u, &d_i, self.n_layers);

            let t = (iter + 1) as f32;
            let step = self.learning_rate * (1.0 - beta2.powf(t)).sqrt() / (1.0 - beta1.powf(t));
            let reg = self.regularization;

            for idx in 0..e_u.len() {
                let g = g_eu[idx] + g_eu_ssl[idx] + reg * e_u[idx];
                m_u[idx] = beta1 * m_u[idx] + (1.0 - beta1) * g;
                v_u[idx] = beta2 * v_u[idx] + (1.0 - beta2) * g * g;
                e_u[idx] -= step * m_u[idx] / (v_u[idx].sqrt() + eps);
            }
            for idx in 0..e_i.len() {
                let g = g_ei[idx] + g_ei_ssl[idx] + reg * e_i[idx];
                m_i[idx] = beta1 * m_i[idx] + (1.0 - beta1) * g;
                v_i[idx] = beta2 * v_i[idx] + (1.0 - beta2) * g * g;
                e_i[idx] -= step * m_i[idx] / (v_i[idx].sqrt() + eps);
            }

            if !total_loss.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "LightGcn diverged (non-finite loss) at epoch {}",
                    iter + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(iter + 1, self.iterations, "lightgcn");
            }
        }

        // Run final propagation and return propagated embeddings!
        let (final_u, final_i) = propagate(&e_u, &e_i, k, u_ip, u_ix, i_ip, i_ix, &d_u, &d_i, self.n_layers);
        if final_u.iter().any(|v| !v.is_finite()) || final_i.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalFailure(
                "LightGcn produced non-finite final embeddings".into(),
            ));
        }

        Ok(LightGcnModel {
            user_embeddings: final_u,
            item_embeddings: final_i,
            n_users,
            n_items,
            factors: k,
        })
    }
}

/// Fitted LightGCN model holding final graph-propagated embeddings.
#[derive(Debug, Clone)]
pub struct LightGcnModel {
    /// Final propagated user embeddings `(n_users, factors)`.
    pub user_embeddings: Vec<f32>,
    /// Final propagated item embeddings `(n_items, factors)`.
    pub item_embeddings: Vec<f32>,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Embedding dimension.
    pub factors: usize,
}

impl LightGcnModel {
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
        let query = &self.user_embeddings[user_id * k..(user_id + 1) * k];
        top_k_for_vector(
            query,
            &self.item_embeddings,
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
    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = match exclude {
            Some(csr) => (Some(csr.indptr()), Some(csr.indices())),
            None => (None, None),
        };
        const BUDGET_BYTES: usize = 64 * 1024 * 1024;
        score_users_tiled(
            &self.user_embeddings,
            self.n_users,
            &self.item_embeddings,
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
}
