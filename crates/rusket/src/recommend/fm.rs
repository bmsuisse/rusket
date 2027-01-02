use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::activations::{bce_with_logits, sigmoid};
use crate::math::rng::{XorShift64, random_factors_flat};
use crate::progress::ProgressObserver;

#[derive(Debug, Clone)]
pub struct Fm {
    pub factors: usize,
    pub learning_rate: f32,
    pub reg_w: f32,
    pub reg_v: f32,
    pub iterations: usize,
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

    pub fn reg_w(mut self, reg_w: f32) -> Self {
        self.reg_w = reg_w;
        self
    }

    pub fn reg_v(mut self, reg_v: f32) -> Self {
        self.reg_v = reg_v;
        self
    }

    pub fn regularization(mut self, reg: f32) -> Self {
        self.reg_w = reg;
        self.reg_v = reg;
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

    pub fn fit(&self, features: &CsrView<'_>, y: &[f32]) -> Result<FmModel> {
        self.fit_with_progress(features, y, None)
    }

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
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if !self.reg_w.is_finite() || self.reg_w < 0.0 || !self.reg_v.is_finite() || self.reg_v < 0.0 {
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

        let mut g_w0 = 1e-8f32;
        let mut g_w = vec![1e-8f32; n_features];
        let mut g_v = vec![1e-8f32; n_features * k];
        let mut order: Vec<usize> = (0..n_samples).collect();
        let mut vx_sum = vec![0.0f32; k];
        let mut vx_sq_sum = vec![0.0f32; k];

        let (lr, rw, rv) = (self.learning_rate, self.reg_w, self.reg_v);
        let (ip, ix, dt) = (features.indptr(), features.indices(), features.data());

        for epoch in 0..self.iterations {
            let mut rng = XorShift64::new(self.seed.wrapping_add(epoch as u64).wrapping_add(4099));
            rng.shuffle(&mut order);

            let mut loss_sum = 0.0f64;
            for &row_id in &order {
                let lo = ip[row_id] as usize;
                let hi = ip[row_id + 1] as usize;
                let (cols, vals) = (&ix[lo..hi], &dt[lo..hi]);

                let logit = eval_logit(w0, &w, &v, k, cols, vals, &mut vx_sum, &mut vx_sq_sum);
                let target = y[row_id];
                loss_sum += bce_with_logits(logit, target) as f64;
                let err = sigmoid(logit) - target;

                g_w0 += err * err;
                w0 -= lr * err / g_w0.sqrt();

                for (&col, &xv) in cols.iter().zip(vals) {
                    let i = col as usize;
                    let gw = err * xv + rw * w[i];
                    g_w[i] += gw * gw;
                    w[i] -= lr * gw / g_w[i].sqrt();

                    let base = i * k;
                    for f in 0..k {
                        let vif = v[base + f];
                        let gv = err * xv * (vx_sum[f] - vif * xv) + rv * vif;
                        g_v[base + f] += gv * gv;
                        v[base + f] -= lr * gv / g_v[base + f].sqrt();
                    }
                }
            }

            if !loss_sum.is_finite() {
                return Err(Error::NumericalFailure(format!(
                    "Fm diverged (non-finite loss) at epoch {}",
                    epoch + 1
                )));
            }
            if let Some(obs) = progress {
                obs.on_step(epoch + 1, self.iterations, "fm");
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_logit(
    w0: f32,
    w: &[f32],
    v: &[f32],
    k: usize,
    cols: &[i32],
    vals: &[f32],
    vx_sum: &mut [f32],
    vx_sq_sum: &mut [f32],
) -> f32 {
    vx_sum.fill(0.0);
    vx_sq_sum.fill(0.0);
    let mut logit = w0;
    for (&col, &xv) in cols.iter().zip(vals) {
        let i = col as usize;
        logit += w[i] * xv;
        let vi = &v[i * k..(i + 1) * k];
        for f in 0..k {
            let p = vi[f] * xv;
            vx_sum[f] += p;
            vx_sq_sum[f] += p * p;
        }
    }
    let mut pair_term = 0.0f32;
    for f in 0..k {
        pair_term += vx_sum[f] * vx_sum[f] - vx_sq_sum[f];
    }
    logit + 0.5 * pair_term
}

#[derive(Debug, Clone)]
pub struct FmModel {
    pub w0: f32,
    pub w: Vec<f32>,
    pub v: Vec<f32>,
    pub n_features: usize,
    pub factors: usize,
}

impl FmModel {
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
        let mut out = Vec::with_capacity(n_samples);
        let mut vx_sum = vec![0.0f32; k];
        let mut vx_sq_sum = vec![0.0f32; k];
        for s in 0..n_samples {
            let (cols, vals) = features.row(s)?;
            let logit = eval_logit(self.w0, &self.w, &self.v, k, cols, vals, &mut vx_sum, &mut vx_sq_sum);
            out.push(sigmoid(logit));
        }
        Ok(out)
    }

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
        let total: f64 = y
            .iter()
            .zip(&probs)
            .map(|(&t, &p)| {
                let pc = (p as f64).clamp(1e-7, 1.0 - 1e-7);
                let tf = t as f64;
                -(tf * pc.ln() + (1.0 - tf) * (1.0 - pc).ln())
            })
            .sum();
        Ok(total / y.len() as f64)
    }
}
