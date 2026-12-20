//! Implicit Alternating Least Squares (ALS) collaborative filtering.

mod anderson;
mod cg;
mod cholesky;
mod eals;
mod model;

pub use model::AlsModel;

use faer::linalg::matmul::matmul;
use faer::{Accum, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::random_factors;
use crate::math::simd;
use crate::progress::ProgressObserver;

use anderson::AndersonAccel;
use cg::solve_one_side_cg;
use cholesky::solve_one_side_cholesky;
use eals::solve_one_side_eals;

/// Solver backend for ALS normal equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlsSolver {
    /// Warm-started Conjugate Gradient solver (default, scalable).
    #[default]
    Cg,
    /// Exact direct Cholesky (LLT) factorization solver.
    Cholesky,
    /// Element-wise ALS (cyclic coordinate descent).
    Eals,
}

/// Configuration for [`Als`] model fitting.
#[derive(Debug, Clone)]
pub struct AlsConfig {
    /// Number of latent factors `k`.
    pub factors: usize,
    /// L2 regularization strength `lambda`.
    pub regularization: f32,
    /// Confidence scaling parameter `alpha` in `c = 1 + alpha * r`.
    pub alpha: f32,
    /// Number of outer alternating iterations.
    pub iterations: usize,
    /// PRNG seed for deterministic initialization.
    pub seed: u64,
    /// Solver backend.
    pub solver: AlsSolver,
    /// Inner iterations when using [`AlsSolver::Cg`].
    pub cg_iters: usize,
    /// Inner passes when using [`AlsSolver::Eals`].
    pub eals_iters: usize,
    /// Anderson acceleration history depth (`0` disables it).
    pub anderson_m: usize,
    /// Optional per-item popularity weights for eALS unobserved entries (length `n_items`).
    pub item_pop_weights: Option<Vec<f32>>,
    /// Whether to fit global, user, and item bias terms.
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

/// Builder for fitting an implicit [`AlsModel`].
#[derive(Debug, Clone)]
pub struct Als {
    config: AlsConfig,
}

impl Default for Als {
    fn default() -> Self {
        Self::new()
    }
}

impl Als {
    /// Create a new ALS builder with default configuration.
    pub fn new() -> Self {
        Self {
            config: AlsConfig::default(),
        }
    }

    /// Create an ALS builder from an explicit [`AlsConfig`].
    pub fn from_config(config: AlsConfig) -> Self {
        Self { config }
    }

    /// Set the number of latent factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.config.factors = factors;
        self
    }

    /// Set L2 regularization strength.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.config.regularization = reg;
        self
    }

    /// Set confidence scaling factor `alpha`.
    pub fn alpha(mut self, alpha: f32) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set number of alternating iterations.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.config.iterations = iterations;
        self
    }

    /// Set deterministic initialization seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Choose the ALS inner solver.
    pub fn solver(mut self, solver: AlsSolver) -> Self {
        self.config.solver = solver;
        self
    }

    /// Set number of inner Conjugate Gradient iterations.
    pub fn cg_iters(mut self, cg_iters: usize) -> Self {
        self.config.cg_iters = cg_iters;
        self
    }

    /// Set number of inner eALS coordinate-descent passes.
    pub fn eals_iters(mut self, eals_iters: usize) -> Self {
        self.config.eals_iters = eals_iters;
        self
    }

    /// Set Anderson acceleration history depth (`0` to disable).
    pub fn anderson_m(mut self, anderson_m: usize) -> Self {
        self.config.anderson_m = anderson_m;
        self
    }

    /// Supply optional per-item popularity weights for eALS.
    pub fn item_pop_weights(mut self, weights: Vec<f32>) -> Self {
        self.config.item_pop_weights = Some(weights);
        self
    }

    /// Enable or disable global, user, and item bias terms.
    pub fn use_biases(mut self, use_biases: bool) -> Self {
        self.config.use_biases = use_biases;
        self
    }

    /// Fit the ALS model on an implicit interaction matrix without progress reporting.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<AlsModel> {
        self.fit_with_progress(interactions, None)
    }

    /// Fit the ALS model with an optional [`ProgressObserver`].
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
        if let Some(ref w) = cfg.item_pop_weights {
            if w.len() != n_items {
                return Err(Error::InvalidShape(format!(
                    "item_pop_weights length {} != n_items ({n_items})",
                    w.len()
                )));
            }
            if w.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(Error::InvalidParameter(
                    "item_pop_weights must be finite and >= 0".into(),
                ));
            }
        }

        let transposed = interactions.transpose();
        let ip = interactions.indptr();
        let ix = interactions.indices();
        let id = interactions.data();
        let ti = transposed.indptr();
        let tx = transposed.indices();
        let td = transposed.data();

        let mut user_factors = random_factors(n_users, k, cfg.seed);
        let mut item_factors = random_factors(n_items, k, cfg.seed.wrapping_add(1));

        let mut global_bias = 0.0f32;
        let mut user_biases = vec![0.0f32; n_users];
        let mut item_biases = vec![0.0f32; n_items];

        if cfg.use_biases && !id.is_empty() {
            let sum: f64 = id.iter().map(|&v| v as f64).sum();
            global_bias = (sum / id.len() as f64) as f32;
        }

        let use_aa = cfg.anderson_m > 0;
        let mut accel = AndersonAccel::new(cfg.anderson_m);
        let ipw = cfg.item_pop_weights.as_deref();

        for iter in 0..cfg.iterations {
            let x_old: Vec<f32> = if use_aa {
                let mut v = Vec::with_capacity(user_factors.len() + item_factors.len());
                v.extend_from_slice(&user_factors);
                v.extend_from_slice(&item_factors);
                v
            } else {
                Vec::new()
            };

            let g_item = if cfg.solver == AlsSolver::Eals && ipw.is_some() {
                weighted_gramian_f64(&item_factors, ipw.unwrap_or(&[]), n_items, k)
            } else {
                gramian_f64(&item_factors, n_items, k)
            };

            match cfg.solver {
                AlsSolver::Cg => solve_one_side_cg(
                    ip,
                    ix,
                    id,
                    &item_factors,
                    &g_item,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    cfg.cg_iters,
                    &mut user_factors,
                )?,
                AlsSolver::Cholesky => solve_one_side_cholesky(
                    ip,
                    ix,
                    id,
                    &item_factors,
                    &g_item,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    &mut user_factors,
                )?,
                AlsSolver::Eals => solve_one_side_eals(
                    ip,
                    ix,
                    id,
                    &item_factors,
                    &g_item,
                    &mut user_factors,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    cfg.eals_iters,
                    ipw,
                    false,
                )?,
            }

            let g_user = gramian_f64(&user_factors, n_users, k);

            match cfg.solver {
                AlsSolver::Cg => solve_one_side_cg(
                    ti,
                    tx,
                    td,
                    &user_factors,
                    &g_user,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    cfg.cg_iters,
                    &mut item_factors,
                )?,
                AlsSolver::Cholesky => solve_one_side_cholesky(
                    ti,
                    tx,
                    td,
                    &user_factors,
                    &g_user,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    &mut item_factors,
                )?,
                AlsSolver::Eals => solve_one_side_eals(
                    ti,
                    tx,
                    td,
                    &user_factors,
                    &g_user,
                    &mut item_factors,
                    k,
                    cfg.regularization,
                    cfg.alpha,
                    cfg.eals_iters,
                    ipw,
                    true,
                )?,
            }

            if use_aa {
                let mut x_new = Vec::with_capacity(user_factors.len() + item_factors.len());
                x_new.extend_from_slice(&user_factors);
                x_new.extend_from_slice(&item_factors);
                let f: Vec<f32> = x_new.iter().zip(&x_old).map(|(a, b)| a - b).collect();
                let x_mixed = accel.push_and_mix(x_old, f);
                let uf_len = n_users * k;
                user_factors.copy_from_slice(&x_mixed[..uf_len]);
                item_factors.copy_from_slice(&x_mixed[uf_len..]);
            }

            if cfg.use_biases {
                update_biases(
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
                obs.on_step(iter + 1, cfg.iterations, "als");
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

/// Compute Gramian `Y^T Y` in `f32` via lower-triangular `faer` matmul and promote the
/// tiny `k x k` result to `f64` (avoids copying the full `n x k` factor matrix to `f64`).
pub(crate) fn gramian_f64(factors: &[f32], n: usize, k: usize) -> Vec<f64> {
    use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};

    if n == 0 || k == 0 {
        return vec![0.0f64; k * k];
    }
    let y = MatRef::from_row_major_slice(factors, n, k);
    let mut g = faer::Mat::<f32>::zeros(k, k);
    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;
    tri_matmul(
        g.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        y.transpose(),
        BlockStructure::Rectangular,
        y,
        BlockStructure::Rectangular,
        1.0f32,
        par,
    );

    let mut r = vec![0.0f64; k * k];
    for a in 0..k {
        for b in 0..=a {
            let v = g[(a, b)] as f64;
            r[a * k + b] = v;
            r[b * k + a] = v;
        }
    }
    r
}

/// Compute weighted Gramian `sum_i w_i y_i y_i^T` in `f64`.
pub(crate) fn weighted_gramian_f64(factors: &[f32], weights: &[f32], n: usize, k: usize) -> Vec<f64> {
    if n == 0 || k == 0 {
        return vec![0.0f64; k * k];
    }
    let mut scaled = vec![0.0f64; n * k];
    for i in 0..n {
        let sw = (weights[i].max(0.0) as f64).sqrt();
        let src = &factors[i * k..(i + 1) * k];
        let dst = &mut scaled[i * k..(i + 1) * k];
        for f in 0..k {
            dst[f] = sw * src[f] as f64;
        }
    }
    let y = MatRef::from_row_major_slice(&scaled, n, k);
    let mut g = faer::Mat::<f64>::zeros(k, k);
    #[cfg(feature = "parallel")]
    let par = Par::rayon(0);
    #[cfg(not(feature = "parallel"))]
    let par = Par::Seq;
    matmul(g.as_mut(), Accum::Replace, y.transpose(), y, 1.0f64, par);

    let mut r = vec![0.0f64; k * k];
    for a in 0..k {
        for b in 0..k {
            r[a * k + b] = g[(a, b)];
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn update_biases(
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
    let eff_lambda = lambda.max(1e-6) as f64;
    let alpha_f64 = alpha as f64;
    let gb = global_bias as f64;

    let update_u = |(u, bu): (usize, &mut f32)| {
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        let xu = &user_factors[u * k..(u + 1) * k];
        let mut num = 0.0f64;
        let mut den = eff_lambda;
        for idx in s..e {
            let i = indices[idx] as usize;
            let r = data[idx] as f64;
            let c = 1.0 + alpha_f64 * r;
            let pred = simd::dot(xu, &item_factors[i * k..(i + 1) * k]) as f64 + item_biases[i] as f64 + gb;
            num += c * (r - pred);
            den += c;
        }
        *bu = (num / den) as f32;
    };

    #[cfg(feature = "parallel")]
    user_biases.par_iter_mut().enumerate().for_each(update_u);
    #[cfg(not(feature = "parallel"))]
    user_biases.iter_mut().enumerate().for_each(update_u);

    let update_i = |(i, bi): (usize, &mut f32)| {
        let s = indptr_t[i] as usize;
        let e = indptr_t[i + 1] as usize;
        let yi = &item_factors[i * k..(i + 1) * k];
        let mut num = 0.0f64;
        let mut den = eff_lambda;
        for idx in s..e {
            let u = indices_t[idx] as usize;
            let r = data_t[idx] as f64;
            let c = 1.0 + alpha_f64 * r;
            let pred = simd::dot(&user_factors[u * k..(u + 1) * k], yi) as f64 + user_biases[u] as f64 + gb;
            num += c * (r - pred);
            den += c;
        }
        *bi = (num / den) as f32;
    };

    #[cfg(feature = "parallel")]
    item_biases.par_iter_mut().enumerate().for_each(update_i);
    #[cfg(not(feature = "parallel"))]
    item_biases.iter_mut().enumerate().for_each(update_i);
}
