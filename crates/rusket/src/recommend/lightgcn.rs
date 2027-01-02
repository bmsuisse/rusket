#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::{log_sigmoid, sigmoid};
use crate::math::rng::XorShift64;
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

struct BipartiteGraph {
    u_indptr: Vec<i64>,
    u_indices: Vec<i32>,
    i_indptr: Vec<i64>,
    i_indices: Vec<i32>,
    inv_sqrt_u: Vec<f32>,
    inv_sqrt_i: Vec<f32>,
}

impl BipartiteGraph {
    fn from_view(u_csr: &CsrView<'_>) -> Self {
        let i_csr = u_csr.transpose();
        Self::from_pair(
            u_csr.indptr().to_vec(),
            u_csr.indices().to_vec(),
            i_csr.indptr().to_vec(),
            i_csr.indices().to_vec(),
        )
    }

    fn from_pair(u_indptr: Vec<i64>, u_indices: Vec<i32>, i_indptr: Vec<i64>, i_indices: Vec<i32>) -> Self {
        let inv_sqrt = |ptr: &[i64]| -> Vec<f32> {
            ptr.windows(2)
                .map(|w| {
                    let deg = (w[1] - w[0]) as f32;
                    if deg > 0.0 { 1.0 / deg.sqrt() } else { 0.0 }
                })
                .collect()
        };
        let inv_sqrt_u = inv_sqrt(&u_indptr);
        let inv_sqrt_i = inv_sqrt(&i_indptr);
        Self {
            u_indptr,
            u_indices,
            i_indptr,
            i_indices,
            inv_sqrt_u,
            inv_sqrt_i,
        }
    }

    fn dropout(&self, n_items: usize, ratio: f32, seed: u64) -> Self {
        let n_users = self.inv_sqrt_u.len();
        let mut rng = XorShift64::new(seed);
        let mut u_indptr = Vec::with_capacity(n_users + 1);
        u_indptr.push(0i64);
        let est = (self.u_indices.len() as f32 * (1.0 - ratio).max(0.1)) as usize;
        let mut u_indices = Vec::with_capacity(est);
        for u in 0..n_users {
            let (lo, hi) = (self.u_indptr[u] as usize, self.u_indptr[u + 1] as usize);
            for &it in &self.u_indices[lo..hi] {
                if rng.next_f32() >= ratio {
                    u_indices.push(it);
                }
            }
            u_indptr.push(u_indices.len() as i64);
        }
        let ones = vec![1.0f32; u_indices.len()];
        let dropped = CsrMatrix::new(u_indptr, u_indices, ones, n_users, n_items).unwrap_or_else(|_| {
            let fallback_ones = vec![1.0f32; self.u_indices.len()];
            CsrMatrix::new(
                self.u_indptr.clone(),
                self.u_indices.clone(),
                fallback_ones,
                n_users,
                n_items,
            )
            .expect("source graph is valid")
        });
        Self::from_view(&dropped.as_view())
    }

    fn aggregate_side(
        indptr: &[i64],
        indices: &[i32],
        dst_norm: &[f32],
        src_norm: &[f32],
        src_emb: &[f32],
        k: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; dst_norm.len() * k];
        let step = |(row, dst): (usize, &mut [f32])| {
            let (lo, hi) = (indptr[row] as usize, indptr[row + 1] as usize);
            if lo == hi {
                return;
            }
            let nr = dst_norm[row];
            for &col_raw in &indices[lo..hi] {
                let col = col_raw as usize;
                simd::axpy(nr * src_norm[col], &src_emb[col * k..(col + 1) * k], dst);
            }
        };
        #[cfg(feature = "parallel")]
        out.par_chunks_mut(k).enumerate().for_each(step);
        #[cfg(not(feature = "parallel"))]
        out.chunks_mut(k).enumerate().for_each(step);
        out
    }

    // Mean of propagated layers 0..=n_layers under symmetric normalized adjacency.
    fn propagate(&self, e_u: &[f32], e_i: &[f32], k: usize, n_layers: usize) -> (Vec<f32>, Vec<f32>) {
        let mut sum_u = e_u.to_vec();
        let mut sum_i = e_i.to_vec();
        let mut cur_u = e_u.to_vec();
        let mut cur_i = e_i.to_vec();

        for _ in 0..n_layers {
            let next_u = Self::aggregate_side(
                &self.u_indptr,
                &self.u_indices,
                &self.inv_sqrt_u,
                &self.inv_sqrt_i,
                &cur_i,
                k,
            );
            let next_i = Self::aggregate_side(
                &self.i_indptr,
                &self.i_indices,
                &self.inv_sqrt_i,
                &self.inv_sqrt_u,
                &cur_u,
                k,
            );
            for (a, &b) in sum_u.iter_mut().zip(&next_u) {
                *a += b;
            }
            for (a, &b) in sum_i.iter_mut().zip(&next_i) {
                *a += b;
            }
            cur_u = next_u;
            cur_i = next_i;
        }

        let inv_layers = 1.0f32 / (n_layers as f32 + 1.0);
        for v in &mut sum_u {
            *v *= inv_layers;
        }
        for v in &mut sum_i {
            *v *= inv_layers;
        }
        (sum_u, sum_i)
    }
}

fn init_scaled(n: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = XorShift64::new(seed);
    let scale = 0.1 / (k as f32).sqrt();
    (0..n * k).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
}

fn l2_normalize_rows(src: &[f32], n: usize, k: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut unit = vec![0.0f32; n * k];
    let mut norms = vec![0.0f32; n];
    for (r, norm_slot) in norms.iter_mut().enumerate().take(n) {
        let lo = r * k;
        let len = simd::norm(&src[lo..lo + k]);
        *norm_slot = len;
        if len > eps {
            let inv = 1.0 / len;
            for f in 0..k {
                unit[lo + f] = src[lo + f] * inv;
            }
        }
    }
    (unit, norms)
}

// Numerically stable InfoNCE gradients w.r.t. unnormalized views (v1, v2) via L2 chain rule.
fn infonce_gradients(v1: &[f32], v2: &[f32], n: usize, k: usize, temp: f32, chunk: usize) -> (Vec<f32>, Vec<f32>) {
    if n == 0 || k == 0 {
        return (vec![0.0; n * k], vec![0.0; n * k]);
    }
    let eps = 1e-8f32;
    let inv_t = 1.0 / temp.max(1e-4);
    let (u1, n1) = l2_normalize_rows(v1, n, k, eps);
    let (u2, n2) = l2_normalize_rows(v2, n, k, eps);

    let mut g1 = vec![0.0f32; n * k];
    let mut g2 = vec![0.0f32; n * k];
    let bs = chunk.max(1);
    let mut logits = Vec::with_capacity(bs);
    let mut probs = Vec::with_capacity(bs);
    let mut gn1 = vec![0.0f32; k];

    for start in (0..n).step_by(bs) {
        let end = (start + bs).min(n);
        for i in start..end {
            if n1[i] <= eps || n2[i] <= eps {
                continue;
            }
            let row_i = &u1[i * k..(i + 1) * k];
            logits.clear();
            let mut peak = f32::NEG_INFINITY;
            for j in start..end {
                let s = simd::dot(row_i, &u2[j * k..(j + 1) * k]) * inv_t;
                peak = peak.max(s);
                logits.push(s);
            }
            if !peak.is_finite() {
                continue;
            }
            probs.clear();
            let mut sum_exp = 0.0f32;
            for &l in &logits {
                let e = (l - peak).exp();
                probs.push(e);
                sum_exp += e;
            }
            if sum_exp <= 0.0 || !sum_exp.is_finite() {
                continue;
            }
            let inv_sum = 1.0 / sum_exp;
            gn1.fill(0.0);

            for (offset, &raw_p) in probs.iter().enumerate() {
                let j = start + offset;
                let p = raw_p * inv_sum;
                let gf = (if j == i { p - 1.0 } else { p }) * inv_t;
                let row_j = &u2[j * k..(j + 1) * k];
                simd::axpy(gf, row_j, &mut gn1);

                if n2[j] > eps {
                    let dot_ij = simd::dot(row_i, row_j) * gf;
                    let inv_nj = 1.0 / n2[j];
                    let dst = &mut g2[j * k..(j + 1) * k];
                    for f in 0..k {
                        dst[f] += (gf * row_i[f] - dot_ij * row_j[f]) * inv_nj;
                    }
                }
            }

            let dot_g1 = simd::dot(&gn1, row_i);
            let inv_ni = 1.0 / n1[i];
            let dst = &mut g1[i * k..(i + 1) * k];
            for f in 0..k {
                dst[f] += (gn1[f] - dot_g1 * row_i[f]) * inv_ni;
            }
        }
    }
    (g1, g2)
}

fn adam_update(
    param: &mut [f32],
    grad_main: &[f32],
    grad_ssl: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    reg: f32,
    step: f32,
) {
    const B1: f32 = 0.9;
    const B2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    for i in 0..param.len() {
        let g = grad_main[i] + grad_ssl[i] + reg * param[i];
        m[i] = B1 * m[i] + (1.0 - B1) * g;
        v[i] = B2 * v[i] + (1.0 - B2) * g * g;
        param[i] -= step * m[i] / (v[i].sqrt() + EPS);
    }
}

#[derive(Debug, Clone)]
pub struct LightGcn {
    pub factors: usize,
    pub n_layers: usize,
    pub learning_rate: f32,
    pub regularization: f32,
    pub ssl_ratio: f32,
    pub ssl_temp: f32,
    pub ssl_weight: f32,
    pub iterations: usize,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn n_layers(mut self, n_layers: usize) -> Self {
        self.n_layers = n_layers;
        self
    }

    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    pub fn ssl_ratio(mut self, ssl_ratio: f32) -> Self {
        self.ssl_ratio = ssl_ratio;
        self
    }

    pub fn ssl_temp(mut self, ssl_temp: f32) -> Self {
        self.ssl_temp = ssl_temp;
        self
    }

    pub fn ssl_weight(mut self, ssl_weight: f32) -> Self {
        self.ssl_weight = ssl_weight;
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<LightGcnModel> {
        self.fit_with_progress(interactions, None)
    }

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

        let canon = (!interactions.is_canonical()).then(|| {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            m
        });
        let u_view = canon.as_ref().map_or(*interactions, CsrMatrix::as_view);
        let graph = BipartiteGraph::from_view(&u_view);

        let n_users = u_view.n_rows();
        let n_items = u_view.n_cols();
        let k = self.factors;

        let mut e_u = init_scaled(n_users, k, self.seed);
        let mut e_i = init_scaled(n_items, k, self.seed.wrapping_add(1));
        let mut m_u = vec![0.0f32; n_users * k];
        let mut v_u = vec![0.0f32; n_users * k];
        let mut m_i = vec![0.0f32; n_items * k];
        let mut v_i = vec![0.0f32; n_items * k];

        #[cfg(feature = "parallel")]
        let n_parts = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let n_parts = 1usize;

        let users_per_part = n_users.div_ceil(n_parts).max(1);
        let ssl_active = self.ssl_ratio > 0.0 && self.ssl_weight > 0.0;

        for iter in 0..self.iterations {
            let (prop_u, prop_i) = graph.propagate(&e_u, &e_i, k, self.n_layers);

            let run_part = |pid: usize| -> (f32, Vec<f32>, Vec<f32>) {
                let u_lo = pid * users_per_part;
                let u_hi = (u_lo + users_per_part).min(n_users);
                let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(pid as u64 * 997));
                let mut loss = 0.0f32;
                let mut gu = vec![0.0f32; u_hi.saturating_sub(u_lo) * k];
                let mut gi = vec![0.0f32; n_items * k];

                for u in u_lo..u_hi {
                    let s = graph.u_indptr[u] as usize;
                    let e = graph.u_indptr[u + 1] as usize;
                    if s == e || e - s >= n_items {
                        continue;
                    }
                    let seen = &graph.u_indices[s..e];
                    let u_vec = &prop_u[u * k..(u + 1) * k];
                    let gu_dst = &mut gu[(u - u_lo) * k..(u - u_lo + 1) * k];

                    for &pos_raw in seen {
                        let pos = pos_raw as usize;
                        let mut neg = None;
                        for _ in 0..32 {
                            let cand = rng.next_usize(n_items);
                            if cand != pos && seen.binary_search(&(cand as i32)).is_err() {
                                neg = Some(cand);
                                break;
                            }
                        }
                        let Some(j) = neg else { continue };
                        let yi = &prop_i[pos * k..(pos + 1) * k];
                        let yj = &prop_i[j * k..(j + 1) * k];
                        let diff = simd::dot(u_vec, yi) - simd::dot(u_vec, yj);
                        loss -= log_sigmoid(diff);
                        let g = sigmoid(diff) - 1.0;
                        for f in 0..k {
                            gu_dst[f] += g * (yi[f] - yj[f]);
                        }
                        simd::axpy(g, u_vec, &mut gi[pos * k..(pos + 1) * k]);
                        simd::axpy(-g, u_vec, &mut gi[j * k..(j + 1) * k]);
                    }
                }
                (loss, gu, gi)
            };

            #[cfg(feature = "parallel")]
            let parts: Vec<(f32, Vec<f32>, Vec<f32>)> = (0..n_parts).into_par_iter().map(run_part).collect();
            #[cfg(not(feature = "parallel"))]
            let parts: Vec<(f32, Vec<f32>, Vec<f32>)> = (0..n_parts).map(run_part).collect();

            let mut total_loss = 0.0f32;
            let mut g_fu = vec![0.0f32; n_users * k];
            let mut g_fi = vec![0.0f32; n_items * k];
            for (pid, (l, gu_part, gi_part)) in parts.into_iter().enumerate() {
                total_loss += l;
                let u_lo = pid * users_per_part;
                let u_hi = (u_lo + users_per_part).min(n_users);
                if u_lo < u_hi {
                    g_fu[u_lo * k..u_hi * k].copy_from_slice(&gu_part);
                }
                for (dst, &src) in g_fi.iter_mut().zip(&gi_part) {
                    *dst += src;
                }
            }

            let mut g_ssl_u = vec![0.0f32; n_users * k];
            let mut g_ssl_i = vec![0.0f32; n_items * k];
            if ssl_active {
                let g1 = graph.dropout(n_items, self.ssl_ratio, self.seed.wrapping_add(iter as u64 * 3 + 11));
                let g2 = graph.dropout(n_items, self.ssl_ratio, self.seed.wrapping_add(iter as u64 * 7 + 23));
                let (v1_u, v1_i) = g1.propagate(&e_u, &e_i, k, self.n_layers);
                let (v2_u, v2_i) = g2.propagate(&e_u, &e_i, k, self.n_layers);
                let (du1, du2) = infonce_gradients(&v1_u, &v2_u, n_users, k, self.ssl_temp, 256);
                let (di1, di2) = infonce_gradients(&v1_i, &v2_i, n_items, k, self.ssl_temp, 256);
                let (bu1, bi1) = g1.propagate(&du1, &di1, k, self.n_layers);
                let (bu2, bi2) = g2.propagate(&du2, &di2, k, self.n_layers);
                for idx in 0..g_ssl_u.len() {
                    g_ssl_u[idx] = (bu1[idx] + bu2[idx]) * self.ssl_weight;
                }
                for idx in 0..g_ssl_i.len() {
                    g_ssl_i[idx] = (bi1[idx] + bi2[idx]) * self.ssl_weight;
                }
            }

            let (g_eu, g_ei) = graph.propagate(&g_fu, &g_fi, k, self.n_layers);
            let t = (iter + 1) as f32;
            let step = self.learning_rate * (1.0 - 0.999f32.powf(t)).sqrt() / (1.0 - 0.9f32.powf(t));
            adam_update(&mut e_u, &g_eu, &g_ssl_u, &mut m_u, &mut v_u, self.regularization, step);
            adam_update(&mut e_i, &g_ei, &g_ssl_i, &mut m_i, &mut v_i, self.regularization, step);

            if !total_loss.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "LightGcn diverged at epoch {}",
                    iter + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(iter + 1, self.iterations, "lightgcn");
            }
        }

        let (final_u, final_i) = graph.propagate(&e_u, &e_i, k, self.n_layers);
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

#[derive(Debug, Clone)]
pub struct LightGcnModel {
    pub user_embeddings: Vec<f32>,
    pub item_embeddings: Vec<f32>,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
}

impl LightGcnModel {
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
        top_k_for_vector(
            &self.user_embeddings[user_id * k..(user_id + 1) * k],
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

    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |c| (Some(c.indptr()), Some(c.indices())));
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
            SCORE_BUDGET_BYTES,
        )
    }
}
