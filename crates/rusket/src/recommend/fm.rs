//! Safe Factorization Machines (FM) for binary classification with AdaGrad.
//!
//! Uses actual CSR feature values `x_i`, separate L2 regularization for linear
//! weights (`reg_w`) and interaction factors (`reg_v`), and zero Hogwild UB.

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::activations::{bce_with_logits, sigmoid};
use crate::math::rng::{XorShift64, random_factors_flat};
use crate::progress::ProgressObserver;

/// Builder for fitting a binary-classification [`FmModel`] using AdaGrad.
#[derive(Debug, Clone)]
pub struct Fm {
    /// Number of latent interaction factors `k`.
    pub factors: usize,
    /// Base AdaGrad learning rate.
    pub learning_rate: f32,
    /// L2 regularization for linear weights `w`.
    pub reg_w: f32,
    /// L2 regularization for latent factor vectors `V`.
    pub reg_v: f32,
    /// Number of training epochs.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for Fm {
    fn default() -> Self {
        Self {
            factors: 8,
            learning_rate: 0.1,
            reg_w: 0.01,
            reg_v: 0.01,
            iterations: 20,
            seed: 42,
        }
    }
}

impl Fm {
    /// Create a new [`Fm`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of latent interaction factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the AdaGrad base learning rate.
    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Set L2 regularization for linear weights `w`.
    pub fn reg_w(mut self, reg_w: f32) -> Self {
        self.reg_w = reg_w;
        self
    }

    /// Set L2 regularization for latent factors `V`.
    pub fn reg_v(mut self, reg_v: f32) -> Self {
        self.reg_v = reg_v;
        self
    }

    /// Set both `reg_w` and `reg_v` to the same L2 regularization value.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.reg_w = reg;
        self.reg_v = reg;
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

    /// Fit the FM model on sparse feature matrix `features` and binary targets `y` in `{0, 1}`.
    pub fn fit(&self, features: &CsrView<'_>, y: &[f32]) -> Result<FmModel> {
        self.fit_with_progress(features, y, None)
    }

    /// Fit the FM model with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        features: &CsrView<'_>,
        y: &[f32],
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<FmModel> {
        let n_samples = features.n_rows();
        let n_features = features.n_cols();
        let k = self.factors;

        if y.len() != n_samples {
            return Err(Error::InvalidShape(format!(
                "y length {} != n_samples ({n_samples})",
                y.len()
            )));
        }
        if k == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter(
                "learning_rate must be finite and > 0".into(),
            ));
        }
        if !self.reg_w.is_finite() || self.reg_w < 0.0 || !self.reg_v.is_finite() || self.reg_v < 0.0
        {
            return Err(Error::InvalidParameter(
                "reg_w and reg_v must be finite and >= 0".into(),
            ));
        }

        let mut w0 = 0.0f32;
        let mut w = vec![0.0f32; n_features];
        let mut v = random_factors_flat(n_features * k, self.seed);

        if n_samples == 0 || n_features == 0 || self.iterations == 0 {
            return Ok(FmModel {
                w0,
                w,
                v,
                n_features,
                factors: k,
            });
        }

        // AdaGrad squared gradient accumulators.
        let mut g_w0 = 1e-8f32;
        let mut g_w = vec![1e-8f32; n_features];
        let mut g_v = vec![1e-8f32; n_features * k];

        let lr = self.learning_rate;
        let reg_w = self.reg_w;
        let reg_v = self.reg_v;

        let mut order: Vec<usize> = (0..n_samples).collect();
        let mut sum_vx = vec![0.0f32; k];
        let mut sum_sq_vx = vec![0.0f32; k];

        for iter in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(4099));
            rng.shuffle(&mut order);

            let mut total_loss = 0.0f64;

            for &s in &order {
                let target = y[s];
                let start = features.indptr()[s] as usize;
                let end = features.indptr()[s + 1] as usize;
                let cols = &features.indices()[start..end];
                let vals = &features.data()[start..end];

                sum_vx.fill(0.0);
                sum_sq_vx.fill(0.0);
                let mut logit = w0;

                for (&col, &x_val) in cols.iter().zip(vals.iter()) {
                    let i = col as usize;
                    logit += w[i] * x_val;
                    let v_i = &v[i * k..(i + 1) * k];
                    for f in 0..k {
                        let vx = v_i[f] * x_val;
                        sum_vx[f] += vx;
                        sum_sq_vx[f] += vx * vx;
                    }
                }

                let mut cross = 0.0f32;
                for f in 0..k {
                    cross += sum_vx[f] * sum_vx[f] - sum_sq_vx[f];
                }
                logit += 0.5 * cross;

                total_loss += bce_with_logits(logit, target) as f64;
                let err = sigmoid(logit) - target;

                // Update bias w0 with AdaGrad.
                g_w0 += err * err;
                w0 -= lr * err / g_w0.sqrt();

                // Update linear weights w and latent factors V with AdaGrad.
                for (&col, &x_val) in cols.iter().zip(vals.iter()) {
                    let i = col as usize;
                    let grad_w = err * x_val + reg_w * w[i];
                    g_w[i] += grad_w * grad_w;
                    w[i] -= lr * grad_w / g_w[i].sqrt();

                    let v_off = i * k;
                    for f in 0..k {
                        let v_if = v[v_off + f];
                        let grad_v = err * x_val * (sum_vx[f] - v_if * x_val) + reg_v * v_if;
                        g_v[v_off + f] += grad_v * grad_v;
                        v[v_off + f] -= lr * grad_v / g_v[v_off + f].sqrt();
                    }
                }
            }

            if !total_loss.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "Fm diverged (non-finite loss) at epoch {}",
                    iter + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(iter + 1, self.iterations, "fm");
            }
        }

        Ok(FmModel {
            w0,
            w,
            v,
            n_features,
            factors: k,
        })
    }
}

/// Fitted Factorization Machine binary classifier.
#[derive(Debug, Clone)]
pub struct FmModel {
    /// Global bias term `w_0`.
    pub w0: f32,
    /// Linear feature weights of length `n_features`.
    pub w: Vec<f32>,
    /// Row-major latent factor matrix of shape `(n_features, factors)`.
    pub v: Vec<f32>,
    /// Number of input features.
    pub n_features: usize,
    /// Latent factor dimension.
    pub factors: usize,
}

impl FmModel {
    /// Predict class-1 probabilities `sigmoid(y_hat)` for each row in `features`.
    pub fn predict_proba(&self, features: &CsrView<'_>) -> Result<Vec<f32>> {
        if features.n_cols() != self.n_features {
            return Err(Error::InvalidShape(format!(
                "features n_cols {} != model n_features ({})",
                features.n_cols(),
                self.n_features
            )));
        }
        let n_samples = features.n_rows();
        let k = self.factors;
        let mut probs = Vec::with_capacity(n_samples);
        let mut sum_vx = vec![0.0f32; k];
        let mut sum_sq_vx = vec![0.0f32; k];

        for s in 0..n_samples {
            let (cols, vals) = features.row(s)?;
            let mut logit = self.w0;
            sum_vx.fill(0.0);
            sum_sq_vx.fill(0.0);

            for (&col, &x_val) in cols.iter().zip(vals.iter()) {
                let i = col as usize;
                logit += self.w[i] * x_val;
                let v_i = &self.v[i * k..(i + 1) * k];
                for f in 0..k {
                    let vx = v_i[f] * x_val;
                    sum_vx[f] += vx;
                    sum_sq_vx[f] += vx * vx;
                }
            }

            let mut cross = 0.0f32;
            for f in 0..k {
                cross += sum_vx[f] * sum_vx[f] - sum_sq_vx[f];
            }
            logit += 0.5 * cross;
            probs.push(sigmoid(logit));
        }

        Ok(probs)
    }

    /// Compute average binary log-loss on `(features, y)`.
    pub fn log_loss(&self, features: &CsrView<'_>, y: &[f32]) -> Result<f64> {
        if y.len() != features.n_rows() {
            return Err(Error::InvalidShape(format!(
                "y length {} != n_samples ({})",
                y.len(),
                features.n_rows()
            )));
        }
        if y.is_empty() {
            return Ok(0.0);
        }
        let probs = self.predict_proba(features)?;
        let mut sum = 0.0f64;
        for (&t, &p) in y.iter().zip(&probs) {
            let pc = (p as f64).clamp(1e-7, 1.0 - 1e-7);
            sum += -(t as f64 * pc.ln() + (1.0 - t as f64) * (1.0 - pc).ln());
        }
        Ok(sum / y.len() as f64)
    }
}
