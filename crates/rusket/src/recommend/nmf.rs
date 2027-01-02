use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::progress::ProgressObserver;

const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Nmf {
    pub factors: usize,
    pub iterations: usize,
    pub regularization: f32,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<NmfModel> {
        self.fit_with_progress(interactions, None)
    }

    pub fn fit_with_progress(
        &self,
        interactions: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<NmfModel> {
        let k = self.factors;
        if k == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
        }

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let data = interactions.data();
        let mut total_v = 0.0f64;
        for (pos, &v) in data.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "NMF requires non-negative finite inputs; got {v} at offset {pos}"
                )));
            }
            total_v += v as f64;
        }

        let mean_v = if data.is_empty() {
            0.0
        } else {
            total_v / (n_users * n_items).max(1) as f64
        };
        let scale = (mean_v / k as f64).sqrt().max(1e-4) as f32;

        let mut rng = XorShift64::new(self.seed);
        let mut w: Vec<f32> = (0..n_users * k).map(|_| (0.1 + 0.9 * rng.next_f32()) * scale).collect();
        let mut h: Vec<f32> = (0..n_items * k).map(|_| (0.1 + 0.9 * rng.next_f32()) * scale).collect();

        if !data.is_empty() && self.iterations > 0 {
            let transposed = interactions.transpose();
            let mut rhs_w = vec![0.0f32; n_users * k];
            let mut rhs_h = vec![0.0f32; n_items * k];
            let mut gram_buf = vec![0.0f32; k * k];

            for iter in 0..self.iterations {
                csr_dense_matmul(
                    interactions.indptr(),
                    interactions.indices(),
                    data,
                    n_users,
                    &h,
                    k,
                    &mut rhs_w,
                );
                sym_gram(&h, n_items, k, &mut gram_buf);
                hals_update(&mut w, n_users, k, &rhs_w, &gram_buf, self.regularization);

                csr_dense_matmul(
                    transposed.indptr(),
                    transposed.indices(),
                    transposed.data(),
                    n_items,
                    &w,
                    k,
                    &mut rhs_h,
                );
                sym_gram(&w, n_users, k, &mut gram_buf);
                hals_update(&mut h, n_items, k, &rhs_h, &gram_buf, self.regularization);

                if let Some(obs) = progress {
                    obs.on_step(iter + 1, self.iterations, "nmf");
                }
            }
        } else if let Some(obs) = progress {
            obs.on_step(self.iterations, self.iterations, "nmf");
        }

        Ok(NmfModel {
            user_factors: w,
            item_factors: h,
            n_users,
            n_items,
            factors: k,
        })
    }
}

fn csr_dense_matmul(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    n_rows: usize,
    dense: &[f32],
    k: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    for r in 0..n_rows {
        let lo = indptr[r] as usize;
        let hi = indptr[r + 1] as usize;
        let dst = &mut out[r * k..(r + 1) * k];
        for (&col_raw, &val) in indices[lo..hi].iter().zip(&data[lo..hi]) {
            let src = &dense[col_raw as usize * k..(col_raw as usize + 1) * k];
            for f in 0..k {
                dst[f] += val * src[f];
            }
        }
    }
}

fn sym_gram(mat: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
    out.fill(0.0);
    for r in 0..n_rows {
        let row = &mat[r * k..(r + 1) * k];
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

fn hals_update(factors: &mut [f32], n_rows: usize, k: usize, rhs: &[f32], gram: &[f32], reg: f32) {
    const EPS: f32 = 1e-12;
    for f in 0..k {
        let diag = gram[f * k + f] + reg;
        if diag <= EPS {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for r in 0..n_rows {
            let off = r * k;
            let mut cross = 0.0f32;
            for g in 0..k {
                if g != f {
                    cross += factors[off + g] * gram[g * k + f];
                }
            }
            factors[off + f] = ((rhs[off + f] - cross) * inv_diag).max(0.0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct NmfModel {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
}

impl NmfModel {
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
            &self.user_factors[user_id * k..(user_id + 1) * k],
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

    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |c| (Some(c.indptr()), Some(c.indices())));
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
            SCORE_BUDGET_BYTES,
        )
    }

    pub fn reconstruction_error(&self, interactions: &CsrView<'_>) -> f64 {
        let k = self.factors;
        let mut sq_err = 0.0f64;
        let mut dense_row = vec![0.0f32; self.n_items];
        for u in 0..self.n_users {
            dense_row.fill(0.0);
            let lo = interactions.indptr()[u] as usize;
            let hi = interactions.indptr()[u + 1] as usize;
            for (&col, &val) in interactions.indices()[lo..hi].iter().zip(&interactions.data()[lo..hi]) {
                dense_row[col as usize] += val;
            }
            let wu = &self.user_factors[u * k..(u + 1) * k];
            for (i, &target) in dense_row.iter().enumerate() {
                let hi_row = &self.item_factors[i * k..(i + 1) * k];
                let pred: f64 = wu.iter().zip(hi_row).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let diff = (target as f64) - pred;
                sq_err += diff * diff;
            }
        }
        sq_err.sqrt()
    }
}
