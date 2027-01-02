mod eals;
mod solvers;

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Mat, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::random_factors;
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

use eals::solve_side_eals;
use solvers::{AndersonMixer, solve_side_cg, solve_side_cholesky};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlsSolver {
    #[default]
    Cg,
    Cholesky,
    Eals,
}

#[derive(Debug, Clone)]
pub struct AlsConfig {
    pub factors: usize,
    pub regularization: f32,
    pub alpha: f32,
    pub iterations: usize,
    pub seed: u64,
    pub solver: AlsSolver,
    pub cg_iters: usize,
    pub eals_iters: usize,
    pub anderson_m: usize,
    pub item_pop_weights: Option<Vec<f32>>,
    pub use_biases: bool,
}

impl Default for AlsConfig {
    fn default() -> Self {
        Self {
            factors: 64,
            regularization: 0.01,
            alpha: 40.0,
            iterations: 15,
            seed: 42,
            solver: AlsSolver::Cg,
            cg_iters: 10,
            eals_iters: 1,
            anderson_m: 0,
            item_pop_weights: None,
            use_biases: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Als {
    config: AlsConfig,
}

impl Als {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_config(config: AlsConfig) -> Self {
        Self { config }
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.config.factors = factors;
        self
    }

    pub fn regularization(mut self, reg: f32) -> Self {
        self.config.regularization = reg;
        self
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.config.alpha = alpha;
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.config.iterations = iterations;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    pub fn solver(mut self, solver: AlsSolver) -> Self {
        self.config.solver = solver;
        self
    }

    pub fn cg_iters(mut self, cg_iters: usize) -> Self {
        self.config.cg_iters = cg_iters;
        self
    }

    pub fn eals_iters(mut self, eals_iters: usize) -> Self {
        self.config.eals_iters = eals_iters;
        self
    }

    pub fn anderson_m(mut self, anderson_m: usize) -> Self {
        self.config.anderson_m = anderson_m;
        self
    }

    pub fn item_pop_weights(mut self, weights: Vec<f32>) -> Self {
        self.config.item_pop_weights = Some(weights);
        self
    }

    pub fn use_biases(mut self, use_biases: bool) -> Self {
        self.config.use_biases = use_biases;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<AlsModel> {
        self.fit_with_progress(interactions, None)
    }

    pub fn fit_with_progress(
        &self,
        interactions: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<AlsModel> {
        let cfg = &self.config;
        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let k = cfg.factors;

        if k == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !cfg.regularization.is_finite() || cfg.regularization < 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
        }
        if !cfg.alpha.is_finite() || cfg.alpha < 0.0 {
            return Err(Error::InvalidParameter("alpha must be finite and >= 0".into()));
        }
        if let Some(ref weights) = cfg.item_pop_weights {
            if weights.len() != n_items {
                return Err(Error::InvalidShape(format!(
                    "item_pop_weights length {} != n_items ({n_items})",
                    weights.len()
                )));
            }
            if weights.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(Error::InvalidParameter(
                    "item_pop_weights must be finite and >= 0".into(),
                ));
            }
        }

        let transposed = interactions.transpose();
        let (ip, ix, id) = (interactions.indptr(), interactions.indices(), interactions.data());
        let (ti, tx, td) = (transposed.indptr(), transposed.indices(), transposed.data());

        let mut user_factors = random_factors(n_users, k, cfg.seed);
        let mut item_factors = random_factors(n_items, k, cfg.seed.wrapping_add(1));

        let global_bias = if cfg.use_biases && !id.is_empty() {
            (id.iter().map(|&v| v as f64).sum::<f64>() / id.len() as f64) as f32
        } else {
            0.0
        };
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        let ipw = cfg.item_pop_weights.as_deref();
        let mut mixer = (cfg.anderson_m > 0).then(|| AndersonMixer::new(cfg.anderson_m));

        for step in 0..cfg.iterations {
            let prev_state = mixer.as_ref().map(|_| {
                let mut flat = Vec::with_capacity(user_factors.len() + item_factors.len());
                flat.extend_from_slice(&user_factors);
                flat.extend_from_slice(&item_factors);
                flat
            });

            let g_items = match (cfg.solver, ipw) {
                (AlsSolver::Eals, Some(w)) => compute_weighted_gram(&item_factors, w, n_items, k),
                _ => compute_gram(&item_factors, n_items, k),
            };
            dispatch_side(ip, ix, id, &item_factors, &g_items, &mut user_factors, k, cfg, false)?;

            let g_users = compute_gram(&user_factors, n_users, k);
            dispatch_side(ti, tx, td, &user_factors, &g_users, &mut item_factors, k, cfg, true)?;

            if let (Some(aa), Some(old)) = (mixer.as_mut(), prev_state) {
                let mut cur = Vec::with_capacity(old.len());
                cur.extend_from_slice(&user_factors);
                cur.extend_from_slice(&item_factors);
                let resid: Vec<f32> = cur.iter().zip(&old).map(|(&a, &b)| a - b).collect();
                let mixed = aa.step(old, resid);
                let split = n_users * k;
                user_factors.copy_from_slice(&mixed[..split]);
                item_factors.copy_from_slice(&mixed[split..]);
            }

            if cfg.use_biases {
                refresh_biases(
                    ip,
                    ix,
                    id,
                    ti,
                    tx,
                    td,
                    &user_factors,
                    &item_factors,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    global_bias,
                    &mut user_biases,
                    &mut item_biases,
                );
            }

            if let Some(obs) = progress {
                obs.on_step(step + 1, cfg.iterations, "als");
            }
        }

        Ok(AlsModel {
            user_factors,
            item_factors,
            n_users,
            n_items,
            factors: k,
            global_bias,
            user_biases,
            item_biases,
            use_biases: cfg.use_biases,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AlsModel {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
    pub global_bias: f32,
    pub user_biases: Vec<f32>,
    pub item_biases: Vec<f32>,
    pub use_biases: bool,
}

impl AlsModel {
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
        let expected_uf = self
            .n_users
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("n_users * factors overflow".into()))?;
        let expected_if = self
            .n_items
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("n_items * factors overflow".into()))?;
        if self.user_factors.len() != expected_uf {
            return Err(Error::InvalidShape(format!(
                "user_factors length {} != n_users * factors ({expected_uf})",
                self.user_factors.len()
            )));
        }
        if self.item_factors.len() != expected_if {
            return Err(Error::InvalidShape(format!(
                "item_factors length {} != n_items * factors ({expected_if})",
                self.item_factors.len()
            )));
        }
        if self.use_biases && (self.user_biases.len() != self.n_users || self.item_biases.len() != self.n_items) {
            return Err(Error::InvalidShape(format!(
                "bias lengths ({}, {}) != ({}, {})",
                self.user_biases.len(),
                self.item_biases.len(),
                self.n_users,
                self.n_items
            )));
        }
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

    pub fn recommend_users(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let query = &self.item_factors[item_id * k..(item_id + 1) * k];
        let (gb, ib, ub) = if self.use_biases {
            (
                self.global_bias,
                self.item_biases[item_id],
                Some(self.user_biases.as_slice()),
            )
        } else {
            (0.0, 0.0, None)
        };
        top_k_for_vector(query, &self.user_factors, self.n_users, k, gb, ib, ub, None, n)
    }

    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let biases = if self.use_biases {
            ScoreBiases {
                global: self.global_bias,
                user: Some(&self.user_biases),
                item: Some(&self.item_biases),
            }
        } else {
            ScoreBiases::default()
        };
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |csr| (Some(csr.indptr()), Some(csr.indices())));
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

    pub fn recalculate_user(&self, indices: &[i32], data: &[f32], config: &AlsConfig) -> Result<Vec<f32>> {
        if indices.len() != data.len() {
            return Err(Error::InvalidShape(format!(
                "indices length {} != data length {}",
                indices.len(),
                data.len()
            )));
        }
        if let Some(&bad) = indices.iter().find(|&&idx| idx < 0 || (idx as usize) >= self.n_items) {
            return Err(Error::InvalidIndex(format!(
                "item index {bad} out of bounds for n_items={}",
                self.n_items
            )));
        }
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
        let k = self.factors;
        let g_items = match (config.solver, ipw) {
            (AlsSolver::Eals, Some(w)) => compute_weighted_gram(&self.item_factors, w, self.n_items, k),
            _ => compute_gram(&self.item_factors, self.n_items, k),
        };
        let mut out = vec![0.0f32; k];
        let ip = [0i64, indices.len() as i64];
        dispatch_side(
            &ip,
            indices,
            data,
            &self.item_factors,
            &g_items,
            &mut out,
            k,
            config,
            false,
        )?;
        Ok(out)
    }

    pub fn loss(&self, interactions: &CsrView<'_>, alpha: f32, regularization: f32) -> f64 {
        let k = self.factors;
        let (n_users, n_items) = (interactions.n_rows(), interactions.n_cols());
        let gx = compute_gram(&self.user_factors, n_users, k);
        let gy = compute_gram(&self.item_factors, n_items, k);

        let mut total: f64 = gx.iter().zip(&gy).map(|(&a, &b)| a * b).sum();
        let alpha_f64 = alpha as f64;
        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        for u in 0..n_users {
            let xu = &self.user_factors[u * k..(u + 1) * k];
            for pos in ip[u] as usize..ip[u + 1] as usize {
                let i = ix[pos] as usize;
                let c = 1.0 + alpha_f64 * dt[pos] as f64;
                let pred = simd::dot(xu, &self.item_factors[i * k..(i + 1) * k]) as f64;
                let diff = 1.0 - pred;
                total += c * diff * diff - pred * pred;
            }
        }
        let norm_sq: f64 = self
            .user_factors
            .iter()
            .chain(&self.item_factors)
            .map(|&v| {
                let d = v as f64;
                d * d
            })
            .sum();
        total + regularization as f64 * norm_sq
    }
}

#[inline]
fn faer_par() -> Par {
    #[cfg(feature = "parallel")]
    {
        Par::rayon(0)
    }
    #[cfg(not(feature = "parallel"))]
    {
        Par::Seq
    }
}

fn compute_gram(factors: &[f32], n: usize, k: usize) -> Vec<f64> {
    if n == 0 || k == 0 {
        return vec![0.0f64; k * k];
    }
    let y = MatRef::from_row_major_slice(factors, n, k);
    let mut g = Mat::<f32>::zeros(k, k);
    tri_matmul(
        g.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        y.transpose(),
        BlockStructure::Rectangular,
        y,
        BlockStructure::Rectangular,
        1.0f32,
        faer_par(),
    );
    let mut out = vec![0.0f64; k * k];
    for r in 0..k {
        for c in 0..=r {
            let v = g[(r, c)] as f64;
            out[r * k + c] = v;
            out[c * k + r] = v;
        }
    }
    out
}

fn compute_weighted_gram(factors: &[f32], weights: &[f32], n: usize, k: usize) -> Vec<f64> {
    if n == 0 || k == 0 {
        return vec![0.0f64; k * k];
    }
    let mut scaled = vec![0.0f64; n * k];
    for (i, &wi) in weights.iter().enumerate().take(n) {
        let sw = (wi.max(0.0) as f64).sqrt();
        let src = &factors[i * k..(i + 1) * k];
        let dst = &mut scaled[i * k..(i + 1) * k];
        for (d_slot, &sv) in dst.iter_mut().zip(src) {
            *d_slot = sw * sv as f64;
        }
    }
    let y = MatRef::from_row_major_slice(&scaled, n, k);
    let mut g = Mat::<f64>::zeros(k, k);
    matmul(g.as_mut(), Accum::Replace, y.transpose(), y, 1.0f64, faer_par());
    let mut out = vec![0.0f64; k * k];
    for r in 0..k {
        for c in 0..k {
            out[r * k + c] = g[(r, c)];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dispatch_side(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    other: &[f32],
    gram: &[f64],
    out: &mut [f32],
    k: usize,
    cfg: &AlsConfig,
    is_item_side: bool,
) -> Result<()> {
    if k == 0 || out.is_empty() {
        return Ok(());
    }
    if gram.len() != k * k {
        return Err(Error::InvalidShape(format!(
            "gramian length {} != k*k ({})",
            gram.len(),
            k * k
        )));
    }
    match cfg.solver {
        AlsSolver::Cg => solve_side_cg(
            indptr,
            indices,
            data,
            other,
            gram,
            k,
            cfg.regularization,
            cfg.alpha,
            cfg.cg_iters,
            out,
        ),
        AlsSolver::Cholesky => solve_side_cholesky(
            indptr,
            indices,
            data,
            other,
            gram,
            k,
            cfg.regularization,
            cfg.alpha,
            out,
        ),
        AlsSolver::Eals => solve_side_eals(
            indptr,
            indices,
            data,
            other,
            gram,
            out,
            k,
            cfg.regularization,
            cfg.alpha,
            cfg.eals_iters,
            cfg.item_pop_weights.as_deref(),
            is_item_side,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn update_bias_side(
    ip: &[i64],
    ix: &[i32],
    dt: &[f32],
    self_f: &[f32],
    other_f: &[f32],
    other_b: &[f32],
    k: usize,
    eff_reg: f64,
    alpha_f64: f64,
    gb: f64,
    out_b: &mut [f32],
) {
    let step = |(row, slot): (usize, &mut f32)| {
        let sv = &self_f[row * k..(row + 1) * k];
        let mut num = 0.0f64;
        let mut den = eff_reg;
        for pos in ip[row] as usize..ip[row + 1] as usize {
            let col = ix[pos] as usize;
            let r = dt[pos] as f64;
            let c = 1.0 + alpha_f64 * r;
            let pred = simd::dot(sv, &other_f[col * k..(col + 1) * k]) as f64 + other_b[col] as f64 + gb;
            num += c * (r - pred);
            den += c;
        }
        *slot = (num / den) as f32;
    };
    #[cfg(feature = "parallel")]
    out_b.par_iter_mut().enumerate().for_each(step);
    #[cfg(not(feature = "parallel"))]
    out_b.iter_mut().enumerate().for_each(step);
}

#[allow(clippy::too_many_arguments)]
fn refresh_biases(
    indptr: &[i64],
    indices: &[i32],
    data: &[f32],
    indptr_t: &[i64],
    indices_t: &[i32],
    data_t: &[f32],
    user_factors: &[f32],
    item_factors: &[f32],
    k: usize,
    lambda: f32,
    alpha: f32,
    global_bias: f32,
    user_biases: &mut [f32],
    item_biases: &mut [f32],
) {
    let eff_reg = lambda.max(1e-6) as f64;
    let alpha_f64 = alpha as f64;
    let gb = global_bias as f64;

    update_bias_side(
        indptr,
        indices,
        data,
        user_factors,
        item_factors,
        item_biases,
        k,
        eff_reg,
        alpha_f64,
        gb,
        user_biases,
    );
    update_bias_side(
        indptr_t,
        indices_t,
        data_t,
        item_factors,
        user_factors,
        user_biases,
        k,
        eff_reg,
        alpha_f64,
        gb,
        item_biases,
    );
}
