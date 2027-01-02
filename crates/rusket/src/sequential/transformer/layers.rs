use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};

use crate::math::rng::XorShift64;

pub(crate) const LN_EPS: f32 = 1e-6;
const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC: f32 = 0.044_715;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Activation {
    Relu,
    Gelu,
}

impl Activation {
    #[inline]
    pub(super) fn eval(self, x: f32) -> f32 {
        match self {
            Self::Relu => x.max(0.0),
            Self::Gelu => {
                let inner = GELU_SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
        }
    }

    #[inline]
    pub(super) fn deriv(self, x: f32) -> f32 {
        match self {
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Gelu => {
                let x2 = x * x;
                let t = (GELU_SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x2)).tanh();
                let dt = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_CUBIC * x2);
                0.5 * (1.0 + t + x * (1.0 - t * t) * dt)
            }
        }
    }
}

pub(super) fn inverted_dropout(buf: &mut [f32], prob: f32, rng: Option<&mut XorShift64>) -> Option<Vec<f32>> {
    if prob <= 0.0 {
        return None;
    }
    let rng = rng?;
    let keep = 1.0 - prob;
    let scale = 1.0 / keep;
    let mut mask = Vec::with_capacity(buf.len());
    for slot in buf.iter_mut() {
        let m = if rng.next_f32() < keep { scale } else { 0.0 };
        *slot *= m;
        mask.push(m);
    }
    Some(mask)
}

#[derive(Debug, Clone, Copy)]
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamW {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

impl AdamW {
    pub fn new(weight_decay: f32) -> Self {
        Self {
            weight_decay,
            ..Self::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_slice(
        &self,
        param: &mut [f32],
        grad: &[f32],
        m: &mut [f32],
        v: &mut [f32],
        lr: f32,
        step: u64,
        apply_decay: bool,
    ) {
        let t = step.max(1) as f64;
        let inv_bc1 = 1.0 / (1.0 - (self.beta1 as f64).powf(t)) as f32;
        let inv_bc2 = 1.0 / (1.0 - (self.beta2 as f64).powf(t)) as f32;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let c1 = 1.0 - b1;
        let c2 = 1.0 - b2;
        let decay = if apply_decay && self.weight_decay > 0.0 {
            (1.0 - lr * self.weight_decay).max(0.0)
        } else {
            1.0
        };

        for (((p, &g), m_slot), v_slot) in param.iter_mut().zip(grad).zip(m.iter_mut()).zip(v.iter_mut()) {
            let m_next = b1 * *m_slot + c1 * g;
            let v_next = b2 * *v_slot + c2 * g * g;
            *m_slot = m_next;
            *v_slot = v_next;
            let step_val = (m_next * inv_bc1) / ((v_next * inv_bc2).sqrt() + self.eps);
            *p = *p * decay - lr * step_val;
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamWState {
    pub fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }
}

// Tracks per-row Adam moments and deferred multiplicative weight decay via cumulative scale ratios.
#[derive(Debug, Clone)]
pub struct SparseEmbAdam {
    n_rows: usize,
    d: usize,
    m: Vec<f32>,
    v: Vec<f32>,
    row_step: Vec<u64>,
    row_decay: Vec<f64>,
    cum_decay: f64,
    stamp_by_row: Vec<u32>,
    epoch_stamp: u32,
    dirty_rows: Vec<usize>,
}

impl SparseEmbAdam {
    pub fn new(n_rows: usize, d: usize) -> Self {
        let len = n_rows * d;
        Self {
            n_rows,
            d,
            m: vec![0.0; len],
            v: vec![0.0; len],
            row_step: vec![0; n_rows],
            row_decay: vec![1.0; n_rows],
            cum_decay: 1.0,
            stamp_by_row: vec![0; n_rows],
            epoch_stamp: 1,
            dirty_rows: Vec::new(),
        }
    }

    #[inline]
    pub fn mark_touched(&mut self, row: usize) {
        if self.stamp_by_row[row] != self.epoch_stamp {
            self.stamp_by_row[row] = self.epoch_stamp;
            self.dirty_rows.push(row);
        }
    }

    #[inline]
    pub fn materialize_row(&mut self, param: &mut [f32], row: usize) {
        let prev = self.row_decay[row];
        if prev != self.cum_decay && prev > 0.0 {
            let ratio = (self.cum_decay / prev) as f32;
            self.row_decay[row] = self.cum_decay;
            let lo = row * self.d;
            for x in &mut param[lo..lo + self.d] {
                *x *= ratio;
            }
        }
    }

    pub fn step_touched(&mut self, param: &mut [f32], grads: &mut [f32], opt: &AdamW, lr: f32) {
        let d = self.d;
        if self.n_rows == 0 || d == 0 {
            self.dirty_rows.clear();
            return;
        }
        let step_decay = if opt.weight_decay > 0.0 {
            (1.0 - (lr as f64) * (opt.weight_decay as f64)).max(0.0)
        } else {
            1.0
        };
        if step_decay == 0.0 {
            param.fill(0.0);
            self.cum_decay = 1.0;
            self.row_decay.fill(1.0);
        } else {
            self.cum_decay *= step_decay;
            if self.cum_decay < 1e-12 {
                self.flush_decay(param);
            }
        }

        let (b1, b2, c1, c2) = (opt.beta1, opt.beta2, 1.0 - opt.beta1, 1.0 - opt.beta2);
        for &row in &self.dirty_rows {
            let prev = self.row_decay[row];
            let ratio = if step_decay == 0.0 || prev <= 0.0 {
                1.0f32
            } else {
                (self.cum_decay / prev) as f32
            };
            self.row_decay[row] = self.cum_decay;
            let t = self.row_step[row].saturating_add(1);
            self.row_step[row] = t;
            let inv_bc1 = 1.0 / (1.0 - (b1 as f64).powf(t as f64)) as f32;
            let inv_bc2 = 1.0 / (1.0 - (b2 as f64).powf(t as f64)) as f32;

            let lo = row * d;
            for idx in lo..lo + d {
                let g = grads[idx];
                let m_next = b1 * self.m[idx] + c1 * g;
                let v_next = b2 * self.v[idx] + c2 * g * g;
                self.m[idx] = m_next;
                self.v[idx] = v_next;
                param[idx] = param[idx] * ratio - lr * (m_next * inv_bc1) / ((v_next * inv_bc2).sqrt() + opt.eps);
                grads[idx] = 0.0;
            }
        }

        self.dirty_rows.clear();
        self.epoch_stamp = self.epoch_stamp.wrapping_add(1);
        if self.epoch_stamp == 0 {
            self.stamp_by_row.fill(0);
            self.epoch_stamp = 1;
        }
    }

    pub fn flush_decay(&mut self, param: &mut [f32]) {
        if self.cum_decay == 1.0 && self.row_decay.iter().all(|&r| r == 1.0) {
            return;
        }
        let d = self.d;
        for row in 0..self.n_rows {
            let prev = self.row_decay[row];
            if prev > 0.0 {
                let ratio = (self.cum_decay / prev) as f32;
                if ratio != 1.0 {
                    let lo = row * d;
                    for x in &mut param[lo..lo + d] {
                        *x *= ratio;
                    }
                }
            }
            self.row_decay[row] = 1.0;
        }
        self.cum_decay = 1.0;
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LayerNorm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerNormGrads {
    pub d_gamma: Vec<f32>,
    pub d_beta: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LayerNormAdamState {
    pub gamma: AdamWState,
    pub beta: AdamWState,
}

#[derive(Debug, Clone)]
pub struct LayerNormCache {
    x_hat: Vec<f32>,
    inv_std: Vec<f32>,
}

impl LayerNorm {
    pub fn validate(&self, d_model: usize, label: &str) -> std::result::Result<(), String> {
        if self.gamma.len() != d_model || self.beta.len() != d_model {
            return Err(format!(
                "{label} length mismatch: gamma={}, beta={}, expected {d_model}",
                self.gamma.len(),
                self.beta.len()
            ));
        }
        Ok(())
    }

    pub fn new(d_model: usize) -> Self {
        Self {
            gamma: vec![1.0; d_model],
            beta: vec![0.0; d_model],
        }
    }

    pub fn zero_grads(&self) -> LayerNormGrads {
        LayerNormGrads {
            d_gamma: vec![0.0; self.gamma.len()],
            d_beta: vec![0.0; self.beta.len()],
        }
    }

    pub fn init_adam_state(&self) -> LayerNormAdamState {
        LayerNormAdamState {
            gamma: AdamWState::zeros(self.gamma.len()),
            beta: AdamWState::zeros(self.beta.len()),
        }
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, LayerNormCache) {
        let d = self.gamma.len();
        let inv_d = 1.0 / d as f32;
        let mut out = vec![0.0; seq_len * d];
        let mut x_hat = vec![0.0; seq_len * d];
        let mut inv_std = vec![0.0; seq_len];

        for (row_idx, inv_slot) in inv_std.iter_mut().enumerate().take(seq_len) {
            let off = row_idx * d;
            let row = &x[off..off + d];
            let mean = row.iter().sum::<f32>() * inv_d;
            let var = row
                .iter()
                .map(|&v| {
                    let diff = v - mean;
                    diff * diff
                })
                .sum::<f32>()
                * inv_d;
            let rstd = 1.0 / (var + LN_EPS).sqrt();
            *inv_slot = rstd;
            for j in 0..d {
                let norm = (row[j] - mean) * rstd;
                x_hat[off + j] = norm;
                out[off + j] = self.gamma[j] * norm + self.beta[j];
            }
        }
        (out, LayerNormCache { x_hat, inv_std })
    }

    pub fn forward_row_in_place(&self, row: &mut [f32]) {
        let d = self.gamma.len();
        let inv_d = 1.0 / d as f32;
        let mean = row[..d].iter().sum::<f32>() * inv_d;
        let var = row[..d]
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f32>()
            * inv_d;
        let rstd = 1.0 / (var + LN_EPS).sqrt();
        for ((slot, &g), &b) in row[..d].iter_mut().zip(&self.gamma).zip(&self.beta) {
            *slot = g * ((*slot - mean) * rstd) + b;
        }
    }

    pub fn backward(
        &self,
        d_out: &[f32],
        cache: &LayerNormCache,
        seq_len: usize,
        grads: &mut LayerNormGrads,
    ) -> Vec<f32> {
        let d = self.gamma.len();
        let inv_d = 1.0 / d as f32;
        let mut d_x = vec![0.0; seq_len * d];

        for row_idx in 0..seq_len {
            let off = row_idx * d;
            let rstd = cache.inv_std[row_idx];
            let mut sum_dyh = 0.0f32;
            let mut sum_dyh_xh = 0.0f32;

            for j in 0..d {
                let dy = d_out[off + j];
                let xh = cache.x_hat[off + j];
                grads.d_gamma[j] += dy * xh;
                grads.d_beta[j] += dy;
                let dyh = dy * self.gamma[j];
                sum_dyh += dyh;
                sum_dyh_xh += dyh * xh;
            }

            let mean_dyh = sum_dyh * inv_d;
            let mean_dyh_xh = sum_dyh_xh * inv_d;
            for j in 0..d {
                let dyh = d_out[off + j] * self.gamma[j];
                d_x[off + j] = rstd * (dyh - mean_dyh - cache.x_hat[off + j] * mean_dyh_xh);
            }
        }
        d_x
    }

    pub fn apply_adamw(
        &mut self,
        grads: &mut LayerNormGrads,
        state: &mut LayerNormAdamState,
        opt: &AdamW,
        lr: f32,
        step: u64,
    ) {
        opt.step_slice(
            &mut self.gamma,
            &grads.d_gamma,
            &mut state.gamma.m,
            &mut state.gamma.v,
            lr,
            step,
            false,
        );
        opt.step_slice(
            &mut self.beta,
            &grads.d_beta,
            &mut state.beta.m,
            &mut state.beta.v,
            lr,
            step,
            false,
        );
        grads.d_gamma.fill(0.0);
        grads.d_beta.fill(0.0);
    }
}

#[inline]
pub(super) fn gemm_replace(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        c.fill(0.0);
        return;
    }
    let am = MatRef::from_row_major_slice(a, m, k);
    let bm = MatRef::from_row_major_slice(b, k, n);
    let mut cm = MatMut::from_row_major_slice_mut(c, m, n);
    faer_matmul(cm.as_mut(), Accum::Replace, am, bm, 1.0f32, Par::Seq);
}

#[inline]
pub(super) fn gemm_at_b_add(a: &[f32], dc: &[f32], db: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let am = MatRef::from_row_major_slice(a, m, k);
    let dcm = MatRef::from_row_major_slice(dc, m, n);
    let mut dbm = MatMut::from_row_major_slice_mut(db, k, n);
    faer_matmul(dbm.as_mut(), Accum::Add, am.transpose(), dcm, 1.0f32, Par::Seq);
}

#[inline]
pub(super) fn gemm_a_bt_add(dc: &[f32], b: &[f32], da: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let dcm = MatRef::from_row_major_slice(dc, m, n);
    let bm = MatRef::from_row_major_slice(b, k, n);
    let mut dam = MatMut::from_row_major_slice_mut(da, m, k);
    faer_matmul(dam.as_mut(), Accum::Add, dcm, bm.transpose(), 1.0f32, Par::Seq);
}
