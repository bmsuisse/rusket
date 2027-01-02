use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::{XorShift64, random_factors};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

fn check_svd_hyperparams(factors: usize, lr: f32, reg: f32) -> Result<()> {
    if factors == 0 {
        return Err(Error::InvalidParameter("factors must be > 0".into()));
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
    }
    if !reg.is_finite() || reg < 0.0 {
        return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
    }
    Ok(())
}

fn mean_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        0.0
    } else {
        (vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64) as f32
    }
}

#[derive(Debug, Clone)]
pub struct FunkSvd {
    pub factors: usize,
    pub learning_rate: f32,
    pub regularization: f32,
    pub iterations: usize,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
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

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, ratings: &CsrView<'_>) -> Result<SvdModel> {
        self.fit_with_progress(ratings, None)
    }

    pub fn fit_with_progress(
        &self,
        ratings: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<SvdModel> {
        check_svd_hyperparams(self.factors, self.learning_rate, self.regularization)?;
        let n_users = ratings.n_rows();
        let n_items = ratings.n_cols();
        let k = self.factors;
        let data = ratings.data();
        let global_mean = mean_f32(data);

        let mut user_factors = random_factors(n_users, k, self.seed);
        let mut item_factors = random_factors(n_items, k, self.seed.wrapping_add(1));
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        if data.is_empty() || self.iterations == 0 {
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

        let mut samples: Vec<(u32, u32, f32)> = Vec::with_capacity(data.len());
        for u in 0..n_users {
            let (cols, vals) = ratings.row(u)?;
            for (&i, &r) in cols.iter().zip(vals) {
                samples.push((u as u32, i as u32, r));
            }
        }
        let mut perm: Vec<u32> = (0..samples.len() as u32).collect();
        let (lr, reg, lr_reg) = (
            self.learning_rate,
            self.regularization,
            self.learning_rate * self.regularization,
        );

        for iter in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(999));
            rng.shuffle(&mut perm);
            let mut sse = 0.0f64;

            for &idx in &perm {
                let (u_raw, i_raw, r) = samples[idx as usize];
                let (u, i) = (u_raw as usize, i_raw as usize);
                let (u_off, i_off) = (u * k, i * k);
                let pred = global_mean
                    + user_biases[u]
                    + item_biases[i]
                    + simd::dot(&user_factors[u_off..u_off + k], &item_factors[i_off..i_off + k]);
                let err = r - pred;
                sse += (err as f64) * (err as f64);

                user_biases[u] += lr * (err - reg * user_biases[u]);
                item_biases[i] += lr * (err - reg * item_biases[i]);

                let step = lr * err;
                for f in 0..k {
                    let pu = user_factors[u_off + f];
                    let qi = item_factors[i_off + f];
                    user_factors[u_off + f] = pu + step * qi - lr_reg * pu;
                    item_factors[i_off + f] = qi + step * pu - lr_reg * qi;
                }
            }
            if !sse.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "FunkSvd diverged at epoch {}",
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

#[derive(Debug, Clone)]
pub struct SvdModel {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub user_biases: Vec<f32>,
    pub item_biases: Vec<f32>,
    pub global_mean: f32,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
}

impl SvdModel {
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
            self.global_mean,
            self.user_biases[user_id],
            Some(&self.item_biases),
            exclude_sorted,
            n,
        )
    }

    pub fn recommend_users(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        top_k_for_vector(
            &self.item_factors[item_id * k..(item_id + 1) * k],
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

    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let biases = ScoreBiases {
            global: self.global_mean,
            user: Some(&self.user_biases),
            item: Some(&self.item_biases),
        };
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |c| (Some(c.indptr()), Some(c.indices())));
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
            SCORE_BUDGET_BYTES,
        )
    }

    pub fn rmse(&self, ratings: &CsrView<'_>) -> Result<f64> {
        let nnz = ratings.nnz();
        if nnz == 0 {
            return Ok(0.0);
        }
        let mut sse = 0.0f64;
        for u in 0..ratings.n_rows() {
            let (cols, vals) = ratings.row(u)?;
            for (&i, &r) in cols.iter().zip(vals) {
                let diff = (r as f64) - (self.predict(u, i as usize)? as f64);
                sse += diff * diff;
            }
        }
        Ok((sse / nnz as f64).sqrt())
    }
}

#[derive(Debug, Clone)]
pub struct SvdPp {
    pub factors: usize,
    pub learning_rate: f32,
    pub regularization: f32,
    pub iterations: usize,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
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

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, ratings: &CsrView<'_>) -> Result<SvdPpModel> {
        self.fit_with_progress(ratings, None)
    }

    pub fn fit_with_progress(
        &self,
        ratings: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<SvdPpModel> {
        check_svd_hyperparams(self.factors, self.learning_rate, self.regularization)?;
        let n_users = ratings.n_rows();
        let n_items = ratings.n_cols();
        let k = self.factors;
        let data = ratings.data();
        let global_mean = mean_f32(data);

        let mut user_factors = random_factors(n_users, k, self.seed);
        let mut item_factors = random_factors(n_items, k, self.seed.wrapping_add(1));
        let mut y_factors = vec![0.0f32; n_items * k];
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        if data.is_empty() || self.iterations == 0 {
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

        let (lr, reg, lr_reg) = (
            self.learning_rate,
            self.regularization,
            self.learning_rate * self.regularization,
        );
        let mut users: Vec<usize> = (0..n_users).collect();
        let mut y_sum = vec![0.0f32; k];
        let mut y_grad = vec![0.0f32; k];
        let mut pu_eff = vec![0.0f32; k];
        let mut qi_snap = vec![0.0f32; k];

        for iter in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(1337));
            rng.shuffle(&mut users);
            let mut sse = 0.0f64;

            for &u in &users {
                let (hist, vals) = ratings.row(u)?;
                if hist.is_empty() {
                    continue;
                }
                let norm = 1.0 / (hist.len() as f32).sqrt();
                y_sum.fill(0.0);
                for &j_raw in hist {
                    let j = j_raw as usize;
                    simd::axpy(norm, &y_factors[j * k..(j + 1) * k], &mut y_sum);
                }

                y_grad.fill(0.0);
                let u_off = u * k;
                for (&i_raw, &r) in hist.iter().zip(vals) {
                    let i = i_raw as usize;
                    let i_off = i * k;
                    for f in 0..k {
                        pu_eff[f] = user_factors[u_off + f] + y_sum[f];
                        qi_snap[f] = item_factors[i_off + f];
                    }
                    let pred = global_mean + user_biases[u] + item_biases[i] + simd::dot(&pu_eff, &qi_snap);
                    let err = r - pred;
                    sse += (err as f64) * (err as f64);

                    user_biases[u] += lr * (err - reg * user_biases[u]);
                    item_biases[i] += lr * (err - reg * item_biases[i]);
                    simd::axpy(err, &qi_snap, &mut y_grad);

                    let step = lr * err;
                    for f in 0..k {
                        let pu = user_factors[u_off + f];
                        let qi = qi_snap[f];
                        user_factors[u_off + f] = pu + step * qi - lr_reg * pu;
                        item_factors[i_off + f] = qi + step * pu_eff[f] - lr_reg * qi;
                    }
                }

                // Single batched implicit-factor update per user: O(|N(u)| * k).
                let y_step = lr * norm;
                for &j_raw in hist {
                    let yj = &mut y_factors[j_raw as usize * k..(j_raw as usize + 1) * k];
                    for f in 0..k {
                        yj[f] += y_step * y_grad[f] - lr_reg * yj[f];
                    }
                }
            }

            if !sse.is_finite() {
                return Err(Error::NumericalFailure(format!("SvdPp diverged at epoch {}", iter + 1)));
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

#[derive(Debug, Clone)]
pub struct SvdPpModel {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub y_factors: Vec<f32>,
    pub user_biases: Vec<f32>,
    pub item_biases: Vec<f32>,
    pub global_mean: f32,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
}

impl SvdPpModel {
    fn effective_user(&self, user_id: usize, history: &[i32]) -> Result<Vec<f32>> {
        let k = self.factors;
        let mut out = self.user_factors[user_id * k..(user_id + 1) * k].to_vec();
        if !history.is_empty() {
            let norm = 1.0 / (history.len() as f32).sqrt();
            for &j_raw in history {
                if j_raw < 0 || (j_raw as usize) >= self.n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item index {j_raw} out of bounds for n_items={}",
                        self.n_items
                    )));
                }
                let j = j_raw as usize;
                simd::axpy(norm, &self.y_factors[j * k..(j + 1) * k], &mut out);
            }
        }
        Ok(out)
    }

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
        let u_vec = self.effective_user(user_id, history)?;
        let qi = &self.item_factors[item_id * k..(item_id + 1) * k];
        Ok(self.global_mean + self.user_biases[user_id] + self.item_biases[item_id] + simd::dot(&u_vec, qi))
    }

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
        let u_vec = self.effective_user(user_id, history)?;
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

    pub fn recommend_all(
        &self,
        n: usize,
        interactions: &CsrView<'_>,
        exclude: Option<&CsrView<'_>>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let k = self.factors;
        let mut eff_u = vec![0.0f32; self.n_users * k];
        for u in 0..self.n_users {
            let (hist, _) = interactions.row(u)?;
            let row = self.effective_user(u, hist)?;
            eff_u[u * k..(u + 1) * k].copy_from_slice(&row);
        }
        let biases = ScoreBiases {
            global: self.global_mean,
            user: Some(&self.user_biases),
            item: Some(&self.item_biases),
        };
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |c| (Some(c.indptr()), Some(c.indices())));
        score_users_tiled(
            &eff_u,
            self.n_users,
            &self.item_factors,
            self.n_items,
            k,
            biases,
            exc_ip,
            exc_ix,
            None,
            n,
            SCORE_BUDGET_BYTES,
        )
    }

    pub fn rmse(&self, ratings: &CsrView<'_>) -> Result<f64> {
        let nnz = ratings.nnz();
        if nnz == 0 {
            return Ok(0.0);
        }
        let k = self.factors;
        let mut sse = 0.0f64;
        for u in 0..ratings.n_rows() {
            let (hist, vals) = ratings.row(u)?;
            let u_vec = self.effective_user(u, hist)?;
            for (&i_raw, &r) in hist.iter().zip(vals) {
                let i = i_raw as usize;
                let pred = self.global_mean
                    + self.user_biases[u]
                    + self.item_biases[i]
                    + simd::dot(&u_vec, &self.item_factors[i * k..(i + 1) * k]);
                let diff = (r as f64) - (pred as f64);
                sse += diff * diff;
            }
        }
        Ok((sse / nnz as f64).sqrt())
    }
}
