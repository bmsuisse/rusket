//! Pure-Rust Transformer building blocks with exact analytical backpropagation and AdamW.
//!
//! Provides:
//! - [`LayerNorm`] with exact mean/variance backward pass.
//! - [`TransformerBlock`] with Pre-LayerNorm, multi-head self-attention (causal or
//!   bidirectional with optional padding mask), ReLU/GELU point-wise FFN, residual
//!   connections, and deterministic inverted dropout.
//! - [`AdamW`] decoupled weight-decay optimizer state and parameter update helpers.
//! - [`gbce_loss_and_grad`] calibrated Generalized Binary Cross-Entropy loss (Petrov &
//!   Macdonald, RecSys 2023).
//!
//! All code is safe Rust (zero `unsafe`).

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};

use crate::math::activations::{log_sigmoid, sigmoid, softmax_in_place};
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::simd::dot;

/// Layer normalization epsilon.
pub(crate) const LN_EPS: f32 = 1e-6;

/// Constant `sqrt(2 / pi)` for tanh-approximation GELU.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// Tanh-approximation GELU cubic coefficient.
const GELU_ALPHA: f32 = 0.044_715;

/// Activation function used in the Transformer point-wise FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Activation {
    /// Rectified Linear Unit: `max(0, x)`.
    Relu,
    /// Gaussian Error Linear Unit (tanh approximation).
    Gelu,
}

#[inline]
fn apply_activation(x: f32, act: Activation) -> f32 {
    match act {
        Activation::Relu => x.max(0.0),
        Activation::Gelu => {
            let x3 = x * x * x;
            let u = SQRT_2_OVER_PI * (x + GELU_ALPHA * x3);
            0.5 * x * (1.0 + u.tanh())
        }
    }
}

#[inline]
fn activation_deriv(x: f32, act: Activation) -> f32 {
    match act {
        Activation::Relu => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Activation::Gelu => {
            let x2 = x * x;
            let u = SQRT_2_OVER_PI * (x + GELU_ALPHA * x * x2);
            let t = u.tanh();
            let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_ALPHA * x2);
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
        }
    }
}

/// Apply deterministic inverted dropout in place when `dropout > 0.0` and `rng` is `Some`.
fn apply_dropout(x: &mut [f32], dropout: f32, rng: Option<&mut XorShift64>) -> Option<Vec<f32>> {
    if dropout <= 0.0 {
        return None;
    }
    let r = rng?;
    let keep = 1.0 - dropout;
    let inv_keep = 1.0 / keep;
    let mask: Vec<f32> = (0..x.len())
        .map(|_| if r.next_f32() < keep { inv_keep } else { 0.0 })
        .collect();
    for (v, &m) in x.iter_mut().zip(&mask) {
        *v *= m;
    }
    Some(mask)
}

/// Pure-Rust AdamW optimizer hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct AdamW {
    /// First-moment exponential decay rate (default `0.9`).
    pub beta1: f32,
    /// Second-moment exponential decay rate (default `0.999`).
    pub beta2: f32,
    /// Numerical stability epsilon (default `1e-8`).
    pub eps: f32,
    /// Decoupled weight decay coefficient.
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
    /// Create a new [`AdamW`] configuration with the given decoupled weight decay.
    pub fn new(weight_decay: f32) -> Self {
        Self {
            weight_decay,
            ..Self::default()
        }
    }

    /// Apply one AdamW update step to `param` using `grad` and moment buffers `m`, `v`.
    ///
    /// `step` is 1-indexed (bias correction uses `1 - beta^step`).
    /// When `apply_decay` is `false` (e.g. biases and LayerNorm parameters), decoupled
    /// weight decay is skipped.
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
        let s = step.max(1) as f64;
        let bc1 = (1.0 - (self.beta1 as f64).powf(s)) as f32;
        let bc2 = (1.0 - (self.beta2 as f64).powf(s)) as f32;
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;
        let decay = if apply_decay && self.weight_decay > 0.0 {
            (1.0 - lr * self.weight_decay).max(0.0)
        } else {
            1.0
        };

        for i in 0..param.len() {
            let g = grad[i];
            let mi = self.beta1 * m[i] + one_minus_b1 * g;
            let vi = self.beta2 * v[i] + one_minus_b2 * g * g;
            m[i] = mi;
            v[i] = vi;
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            param[i] = param[i] * decay - lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
}

/// First- and second-moment buffers for a single dense parameter tensor.
#[derive(Debug, Clone)]
pub struct AdamWState {
    /// Exponential moving average of gradients.
    pub m: Vec<f32>,
    /// Exponential moving average of squared gradients.
    pub v: Vec<f32>,
}

impl AdamWState {
    /// Allocate zero-initialized moment buffers of length `len`.
    pub fn zeros(len: usize) -> Self {
        Self {
            m: vec![0.0_f32; len],
            v: vec![0.0_f32; len],
        }
    }
}

/// Sparse per-row AdamW state with exact lazy decoupled weight decay.
///
/// Updates only rows touched during a step in `O(n_touched * d)` while keeping
/// untouched rows mathematically equivalent via [`Self::flush_decay`].
#[derive(Debug, Clone)]
pub struct SparseEmbAdam {
    n_rows: usize,
    d: usize,
    m: Vec<f32>,
    v: Vec<f32>,
    row_step: Vec<u64>,
    row_decay: Vec<f64>,
    cum_decay: f64,
    touched_stamp: Vec<u32>,
    current_stamp: u32,
    touched_rows: Vec<usize>,
}

impl SparseEmbAdam {
    /// Allocate zero-initialized sparse AdamW state for `(n_rows, d)` embeddings.
    pub fn new(n_rows: usize, d: usize) -> Self {
        let total = n_rows * d;
        Self {
            n_rows,
            d,
            m: vec![0.0_f32; total],
            v: vec![0.0_f32; total],
            row_step: vec![0_u64; n_rows],
            row_decay: vec![1.0_f64; n_rows],
            cum_decay: 1.0,
            touched_stamp: vec![0_u32; n_rows],
            current_stamp: 1,
            touched_rows: Vec::new(),
        }
    }

    /// Record `row` as having accumulated gradients for the current step.
    #[inline]
    pub fn mark_touched(&mut self, row: usize) {
        if self.touched_stamp[row] != self.current_stamp {
            self.touched_stamp[row] = self.current_stamp;
            self.touched_rows.push(row);
        }
    }

    /// Materialize any pending lazy decoupled weight decay on `row` before a forward read.
    #[inline]
    pub fn materialize_row(&mut self, param: &mut [f32], row: usize) {
        let prev = self.row_decay[row];
        if prev != self.cum_decay && prev > 0.0 {
            let decay = (self.cum_decay / prev) as f32;
            self.row_decay[row] = self.cum_decay;
            let off = row * self.d;
            for v in &mut param[off..off + self.d] {
                *v *= decay;
            }
        }
    }

    /// Apply lazy decoupled weight decay and Adam update to all touched rows, then zero their grads.
    pub fn step_touched(&mut self, param: &mut [f32], grads: &mut [f32], opt: &AdamW, lr: f32) {
        let d = self.d;
        if self.n_rows == 0 || d == 0 {
            self.touched_rows.clear();
            return;
        }
        let factor = if opt.weight_decay > 0.0 {
            (1.0 - (lr as f64) * (opt.weight_decay as f64)).max(0.0)
        } else {
            1.0
        };
        if factor == 0.0 {
            param.fill(0.0);
            self.cum_decay = 1.0;
            self.row_decay.fill(1.0);
        } else {
            self.cum_decay *= factor;
            if self.cum_decay < 1e-12 {
                self.flush_decay(param);
            }
        }

        let one_minus_b1 = 1.0 - opt.beta1;
        let one_minus_b2 = 1.0 - opt.beta2;
        for &row in &self.touched_rows {
            let prev = self.row_decay[row];
            let decay = if factor == 0.0 || prev <= 0.0 {
                1.0_f32
            } else {
                (self.cum_decay / prev) as f32
            };
            self.row_decay[row] = self.cum_decay;
            let rs = self.row_step[row].saturating_add(1);
            self.row_step[row] = rs;
            let bc1 = (1.0 - (opt.beta1 as f64).powf(rs as f64)) as f32;
            let bc2 = (1.0 - (opt.beta2 as f64).powf(rs as f64)) as f32;

            let off = row * d;
            for i in off..off + d {
                let g = grads[i];
                let mi = opt.beta1 * self.m[i] + one_minus_b1 * g;
                let vi = opt.beta2 * self.v[i] + one_minus_b2 * g * g;
                self.m[i] = mi;
                self.v[i] = vi;
                let m_hat = mi / bc1;
                let v_hat = vi / bc2;
                param[i] = param[i] * decay - lr * m_hat / (v_hat.sqrt() + opt.eps);
                grads[i] = 0.0;
            }
        }

        self.touched_rows.clear();
        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.touched_stamp.fill(0);
            self.current_stamp = 1;
        }
    }

    /// Materialize pending lazy weight decay across all embedding rows (including untouched rows).
    pub fn flush_decay(&mut self, param: &mut [f32]) {
        if self.cum_decay == 1.0 && self.row_decay.iter().all(|&r| r == 1.0) {
            return;
        }
        let d = self.d;
        for row in 0..self.n_rows {
            let prev = self.row_decay[row];
            let scale = if prev > 0.0 {
                (self.cum_decay / prev) as f32
            } else {
                1.0
            };
            if scale != 1.0 {
                let off = row * d;
                for v in &mut param[off..off + d] {
                    *v *= scale;
                }
            }
            self.row_decay[row] = 1.0;
        }
        self.cum_decay = 1.0;
    }
}

/// Learnable affine LayerNorm parameters and cached activations for exact backprop.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LayerNorm {
    /// Scale parameters of length `d_model`.
    pub gamma: Vec<f32>,
    /// Shift parameters of length `d_model`.
    pub beta: Vec<f32>,
}

/// Accumulated gradients for [`LayerNorm`].
#[derive(Debug, Clone)]
pub struct LayerNormGrads {
    /// Gradient w.r.t. `gamma`.
    pub d_gamma: Vec<f32>,
    /// Gradient w.r.t. `beta`.
    pub d_beta: Vec<f32>,
}

/// AdamW moment buffers for [`LayerNorm`].
#[derive(Debug, Clone)]
pub struct LayerNormAdamState {
    /// Moment state for `gamma`.
    pub gamma: AdamWState,
    /// Moment state for `beta`.
    pub beta: AdamWState,
}

/// Cached values from a [`LayerNorm::forward`] call.
#[derive(Debug, Clone)]
pub struct LayerNormCache {
    /// Normalized inputs `(seq_len, d_model)` before affine transform.
    x_hat: Vec<f32>,
    /// Reciprocal standard deviation per row `(seq_len,)`.
    inv_std: Vec<f32>,
}

impl LayerNorm {
    /// Validate internal buffer dimensions against `d_model`.
    pub fn validate(&self, d_model: usize, label: &str) -> Result<(), String> {
        if self.gamma.len() != d_model || self.beta.len() != d_model {
            return Err(format!(
                "{label} length mismatch: gamma={}, beta={}, expected {d_model}",
                self.gamma.len(),
                self.beta.len()
            ));
        }
        Ok(())
    }

    /// Create a new [`LayerNorm`] with `gamma = 1` and `beta = 0`.
    pub fn new(d_model: usize) -> Self {
        Self {
            gamma: vec![1.0_f32; d_model],
            beta: vec![0.0_f32; d_model],
        }
    }

    /// Allocate zeroed gradient buffers matching this LayerNorm.
    pub fn zero_grads(&self) -> LayerNormGrads {
        LayerNormGrads {
            d_gamma: vec![0.0_f32; self.gamma.len()],
            d_beta: vec![0.0_f32; self.beta.len()],
        }
    }

    /// Allocate zeroed AdamW moment buffers matching this LayerNorm.
    pub fn init_adam_state(&self) -> LayerNormAdamState {
        LayerNormAdamState {
            gamma: AdamWState::zeros(self.gamma.len()),
            beta: AdamWState::zeros(self.beta.len()),
        }
    }

    /// Forward pass over a `(seq_len, d_model)` row-major matrix, returning output and cache.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, LayerNormCache) {
        let d = self.gamma.len();
        let mut out = vec![0.0_f32; seq_len * d];
        let mut x_hat = vec![0.0_f32; seq_len * d];
        let mut inv_std = vec![0.0_f32; seq_len];
        let inv_d = 1.0 / d as f32;

        for i in 0..seq_len {
            let row = &x[i * d..(i + 1) * d];
            let mean = row.iter().sum::<f32>() * inv_d;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
            let r = 1.0 / (var + LN_EPS).sqrt();
            inv_std[i] = r;
            let off = i * d;
            for j in 0..d {
                let xh = (row[j] - mean) * r;
                x_hat[off + j] = xh;
                out[off + j] = self.gamma[j] * xh + self.beta[j];
            }
        }

        (out, LayerNormCache { x_hat, inv_std })
    }

    /// Inference-only in-place forward pass over a single row of length `d_model`.
    pub fn forward_row_in_place(&self, row: &mut [f32]) {
        let d = self.gamma.len();
        let inv_d = 1.0 / d as f32;
        let mean = row.iter().sum::<f32>() * inv_d;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let r = 1.0 / (var + LN_EPS).sqrt();
        for (j, val) in row.iter_mut().enumerate().take(d) {
            *val = self.gamma[j] * ((*val - mean) * r) + self.beta[j];
        }
    }

    /// Exact backward pass accumulating `d_gamma` and `d_beta` and returning `d_x`.
    pub fn backward(
        &self,
        d_out: &[f32],
        cache: &LayerNormCache,
        seq_len: usize,
        grads: &mut LayerNormGrads,
    ) -> Vec<f32> {
        let d = self.gamma.len();
        let mut d_x = vec![0.0_f32; seq_len * d];
        let inv_d = 1.0 / d as f32;

        for i in 0..seq_len {
            let off = i * d;
            let r = cache.inv_std[i];
            let mut sum_dyh = 0.0_f32;
            let mut sum_dyh_xh = 0.0_f32;

            for j in 0..d {
                let dy = d_out[off + j];
                let xh = cache.x_hat[off + j];
                grads.d_gamma[j] += dy * xh;
                grads.d_beta[j] += dy;
                let dyh = dy * self.gamma[j];
                sum_dyh += dyh;
                sum_dyh_xh += dyh * xh;
            }

            let m1 = sum_dyh * inv_d;
            let m2 = sum_dyh_xh * inv_d;
            for j in 0..d {
                let dyh = d_out[off + j] * self.gamma[j];
                let xh = cache.x_hat[off + j];
                d_x[off + j] = r * (dyh - m1 - xh * m2);
            }
        }

        d_x
    }

    /// Update parameters with AdamW (no weight decay on affine norm params).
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

/// Pre-LayerNorm Transformer encoder block supporting causal or bidirectional attention.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransformerBlock {
    /// Model embedding dimension.
    pub d_model: usize,
    /// Number of attention heads (must divide `d_model`).
    pub n_heads: usize,
    /// Feed-forward hidden dimension.
    pub d_ff: usize,
    /// Activation used in the point-wise FFN.
    pub activation: Activation,
    /// Whether to apply causal masking (`j > i`).
    pub causal: bool,
    /// Dropout probability in `[0, 1)`.
    pub dropout: f32,

    /// Pre-attention LayerNorm.
    pub ln1: LayerNorm,
    /// Query projection matrix `(d_model, d_model)`.
    pub w_q: Vec<f32>,
    /// Key projection matrix `(d_model, d_model)`.
    pub w_k: Vec<f32>,
    /// Value projection matrix `(d_model, d_model)`.
    pub w_v: Vec<f32>,
    /// Output projection matrix `(d_model, d_model)`.
    pub w_o: Vec<f32>,

    /// Pre-FFN LayerNorm.
    pub ln2: LayerNorm,
    /// First FFN weight matrix `(d_model, d_ff)`.
    pub w1: Vec<f32>,
    /// First FFN bias vector `(d_ff,)`.
    pub b1: Vec<f32>,
    /// Second FFN weight matrix `(d_ff, d_model)`.
    pub w2: Vec<f32>,
    /// Second FFN bias vector `(d_model,)`.
    pub b2: Vec<f32>,
}

/// Accumulated gradients for all parameters of a [`TransformerBlock`].
#[derive(Debug, Clone)]
pub struct TransformerBlockGrads {
    /// Gradients for `ln1`.
    pub ln1: LayerNormGrads,
    /// Gradient for `w_q`.
    pub d_wq: Vec<f32>,
    /// Gradient for `w_k`.
    pub d_wk: Vec<f32>,
    /// Gradient for `w_v`.
    pub d_wv: Vec<f32>,
    /// Gradient for `w_o`.
    pub d_wo: Vec<f32>,
    /// Gradients for `ln2`.
    pub ln2: LayerNormGrads,
    /// Gradient for `w1`.
    pub d_w1: Vec<f32>,
    /// Gradient for `b1`.
    pub d_b1: Vec<f32>,
    /// Gradient for `w2`.
    pub d_w2: Vec<f32>,
    /// Gradient for `b2`.
    pub d_b2: Vec<f32>,
}

impl TransformerBlockGrads {
    /// Zero all accumulated gradients.
    pub fn zero(&mut self) {
        self.ln1.d_gamma.fill(0.0);
        self.ln1.d_beta.fill(0.0);
        self.d_wq.fill(0.0);
        self.d_wk.fill(0.0);
        self.d_wv.fill(0.0);
        self.d_wo.fill(0.0);
        self.ln2.d_gamma.fill(0.0);
        self.ln2.d_beta.fill(0.0);
        self.d_w1.fill(0.0);
        self.d_b1.fill(0.0);
        self.d_w2.fill(0.0);
        self.d_b2.fill(0.0);
    }
}

/// AdamW optimizer state for a [`TransformerBlock`].
#[derive(Debug, Clone)]
pub struct TransformerBlockAdamState {
    ln1: LayerNormAdamState,
    w_q: AdamWState,
    w_k: AdamWState,
    w_v: AdamWState,
    w_o: AdamWState,
    ln2: LayerNormAdamState,
    w1: AdamWState,
    b1: AdamWState,
    w2: AdamWState,
    b2: AdamWState,
}

/// Cached activations saved during [`TransformerBlock::forward_train`].
#[derive(Debug, Clone)]
pub struct TransformerBlockCache {
    seq_len: usize,
    valid_mask: Option<Vec<bool>>,
    ln1_cache: LayerNormCache,
    n1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    ctx: Vec<f32>,
    drop1_mask: Option<Vec<f32>>,
    ln2_cache: LayerNormCache,
    n2: Vec<f32>,
    z: Vec<f32>,
    h: Vec<f32>,
    drop2_mask: Option<Vec<f32>>,
}

/// Dense matrix multiply `C = A * B`, where `A: (m, k)`, `B: (k, n)`, `C: (m, n)`.
#[inline]
fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        c.fill(0.0);
        return;
    }
    let a_mat = MatRef::from_row_major_slice(a, m, k);
    let b_mat = MatRef::from_row_major_slice(b, k, n);
    let mut c_mat = MatMut::from_row_major_slice_mut(c, m, n);
    faer_matmul(c_mat.as_mut(), Accum::Replace, a_mat, b_mat, 1.0_f32, Par::Seq);
}

/// Accumulate `dB += A^T * dC`, where `A: (m, k)`, `dC: (m, n)`, `dB: (k, n)`.
#[inline]
fn matmul_at_b_acc(a: &[f32], dc: &[f32], db: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let a_mat = MatRef::from_row_major_slice(a, m, k);
    let dc_mat = MatRef::from_row_major_slice(dc, m, n);
    let mut db_mat = MatMut::from_row_major_slice_mut(db, k, n);
    faer_matmul(
        db_mat.as_mut(),
        Accum::Add,
        a_mat.transpose(),
        dc_mat,
        1.0_f32,
        Par::Seq,
    );
}

/// Accumulate `dA += dC * B^T`, where `dC: (m, n)`, `B: (k, n)`, `dA: (m, k)`.
#[inline]
fn matmul_a_bt_acc(dc: &[f32], b: &[f32], da: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let dc_mat = MatRef::from_row_major_slice(dc, m, n);
    let b_mat = MatRef::from_row_major_slice(b, k, n);
    let mut da_mat = MatMut::from_row_major_slice_mut(da, m, k);
    faer_matmul(
        da_mat.as_mut(),
        Accum::Add,
        dc_mat,
        b_mat.transpose(),
        1.0_f32,
        Par::Seq,
    );
}

impl TransformerBlock {
    /// Initialize a new [`TransformerBlock`] with deterministic Xavier-scaled weights.
    ///
    /// # Panics
    ///
    /// Panics if `d_model == 0`, `n_heads == 0`, or `d_model % n_heads != 0`.
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        activation: Activation,
        causal: bool,
        dropout: f32,
        seed: u64,
    ) -> Self {
        assert!(d_model > 0 && n_heads > 0 && d_model.is_multiple_of(n_heads));
        let scale_attn = (2.0 / (d_model + d_model) as f32).sqrt();
        let scale_ffn = (2.0 / (d_model + d_ff) as f32).sqrt();

        Self {
            d_model,
            n_heads,
            d_ff,
            activation,
            causal,
            dropout,
            ln1: LayerNorm::new(d_model),
            w_q: randn_vec(d_model * d_model, scale_attn, seed.wrapping_add(1)),
            w_k: randn_vec(d_model * d_model, scale_attn, seed.wrapping_add(2)),
            w_v: randn_vec(d_model * d_model, scale_attn, seed.wrapping_add(3)),
            w_o: randn_vec(d_model * d_model, scale_attn, seed.wrapping_add(4)),
            ln2: LayerNorm::new(d_model),
            w1: randn_vec(d_model * d_ff, scale_ffn, seed.wrapping_add(5)),
            b1: vec![0.0_f32; d_ff],
            w2: randn_vec(d_ff * d_model, scale_ffn, seed.wrapping_add(6)),
            b2: vec![0.0_f32; d_model],
        }
    }

    /// Allocate zeroed gradients for this block.
    pub fn zero_grads(&self) -> TransformerBlockGrads {
        let d = self.d_model;
        TransformerBlockGrads {
            ln1: self.ln1.zero_grads(),
            d_wq: vec![0.0; d * d],
            d_wk: vec![0.0; d * d],
            d_wv: vec![0.0; d * d],
            d_wo: vec![0.0; d * d],
            ln2: self.ln2.zero_grads(),
            d_w1: vec![0.0; d * self.d_ff],
            d_b1: vec![0.0; self.d_ff],
            d_w2: vec![0.0; self.d_ff * d],
            d_b2: vec![0.0; d],
        }
    }

    /// Allocate zeroed AdamW moment buffers for this block.
    pub fn init_adam_state(&self) -> TransformerBlockAdamState {
        let d = self.d_model;
        TransformerBlockAdamState {
            ln1: self.ln1.init_adam_state(),
            w_q: AdamWState::zeros(d * d),
            w_k: AdamWState::zeros(d * d),
            w_v: AdamWState::zeros(d * d),
            w_o: AdamWState::zeros(d * d),
            ln2: self.ln2.init_adam_state(),
            w1: AdamWState::zeros(d * self.d_ff),
            b1: AdamWState::zeros(self.d_ff),
            w2: AdamWState::zeros(self.d_ff * d),
            b2: AdamWState::zeros(d),
        }
    }

    /// Forward pass returning output `(seq_len, d_model)` and cache for exact backprop.
    ///
    /// When `valid_mask` is `Some(mask)`, entries with `mask[j] == false` are masked out
    /// as keys and their output rows are zeroed.
    pub fn forward_train(
        &self,
        x: &[f32],
        seq_len: usize,
        valid_mask: Option<&[bool]>,
        rng: Option<&mut XorShift64>,
    ) -> (Vec<f32>, TransformerBlockCache) {
        let d = self.d_model;
        let d_h = d / self.n_heads;
        let scale = 1.0 / (d_h as f32).sqrt();

        // 1. Pre-LN1
        let (n1, ln1_cache) = self.ln1.forward(x, seq_len);

        // 2. Q, K, V projections
        let mut q = vec![0.0_f32; seq_len * d];
        let mut k = vec![0.0_f32; seq_len * d];
        let mut v = vec![0.0_f32; seq_len * d];
        matmul(&n1, &self.w_q, &mut q, seq_len, d, d);
        matmul(&n1, &self.w_k, &mut k, seq_len, d, d);
        matmul(&n1, &self.w_v, &mut v, seq_len, d, d);

        // 3. Multi-head scaled dot-product attention
        let mut attn = vec![0.0_f32; self.n_heads * seq_len * seq_len];
        let mut ctx = vec![0.0_f32; seq_len * d];
        for h in 0..self.n_heads {
            let h_off = h * d_h;
            let attn_base = h * seq_len * seq_len;
            for i in 0..seq_len {
                if valid_mask.is_some_and(|m| !m[i]) {
                    continue;
                }
                let row_off = attn_base + i * seq_len;
                let max_j = if self.causal { i + 1 } else { seq_len };
                let row = &mut attn[row_off..row_off + seq_len];
                row.fill(f32::NEG_INFINITY);

                let qi = &q[i * d + h_off..i * d + h_off + d_h];
                let mut any_valid = false;
                for j in 0..max_j {
                    if valid_mask.is_some_and(|m| !m[j]) {
                        continue;
                    }
                    any_valid = true;
                    let kj = &k[j * d + h_off..j * d + h_off + d_h];
                    row[j] = dot(qi, kj) * scale;
                }
                if !any_valid {
                    row.fill(0.0);
                    continue;
                }
                softmax_in_place(&mut row[..max_j]);
                for slot in &mut row[max_j..] {
                    *slot = 0.0;
                }

                let ctx_i = &mut ctx[i * d + h_off..i * d + h_off + d_h];
                for j in 0..max_j {
                    let w = row[j];
                    if w == 0.0 {
                        continue;
                    }
                    let vj = &v[j * d + h_off..j * d + h_off + d_h];
                    for c in 0..d_h {
                        ctx_i[c] += w * vj[c];
                    }
                }
            }
        }

        // 4. Output projection + optional inverted dropout + residual
        let mut attn_out = vec![0.0_f32; seq_len * d];
        matmul(&ctx, &self.w_o, &mut attn_out, seq_len, d, d);
        let mut rng_opt = rng;
        let drop1_mask = apply_dropout(&mut attn_out, self.dropout, rng_opt.as_deref_mut());
        let u: Vec<f32> = x.iter().zip(&attn_out).map(|(a, b)| a + b).collect();

        // 5. Pre-LN2 + FFN
        let (n2, ln2_cache) = self.ln2.forward(&u, seq_len);
        let mut z = vec![0.0_f32; seq_len * self.d_ff];
        matmul(&n2, &self.w1, &mut z, seq_len, d, self.d_ff);
        let mut h = vec![0.0_f32; seq_len * self.d_ff];
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                let zij = z[off + j] + self.b1[j];
                z[off + j] = zij;
                h[off + j] = apply_activation(zij, self.activation);
            }
        }
        let mut ffn_out = vec![0.0_f32; seq_len * d];
        matmul(&h, &self.w2, &mut ffn_out, seq_len, self.d_ff, d);
        for i in 0..seq_len {
            let off = i * d;
            for j in 0..d {
                ffn_out[off + j] += self.b2[j];
            }
        }
        let drop2_mask = apply_dropout(&mut ffn_out, self.dropout, rng_opt);
        let out: Vec<f32> = u.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();

        let cache = TransformerBlockCache {
            seq_len,
            valid_mask: valid_mask.map(|m| m.to_vec()),
            ln1_cache,
            n1,
            q,
            k,
            v,
            attn,
            ctx,
            drop1_mask,
            ln2_cache,
            n2,
            z,
            h,
            drop2_mask,
        };
        (out, cache)
    }

    /// Validate all tensor dimensions and attention configuration invariants.
    pub fn validate(&self, d_model: usize, n_heads: usize) -> Result<(), String> {
        if d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(format!(
                "invalid TransformerBlock dims: d_model={d_model}, n_heads={n_heads}"
            ));
        }
        if self.d_model != d_model || self.n_heads != n_heads {
            return Err(format!(
                "TransformerBlock mismatch: got d_model={}, n_heads={}, expected ({d_model}, {n_heads})",
                self.d_model, self.n_heads
            ));
        }
        if self.d_ff == 0 {
            return Err("TransformerBlock d_ff must be > 0".into());
        }
        self.ln1.validate(d_model, "ln1")?;
        self.ln2.validate(d_model, "ln2")?;
        let d2 = d_model.checked_mul(d_model).ok_or("d_model^2 overflow")?;
        let dff = d_model.checked_mul(self.d_ff).ok_or("d_model*d_ff overflow")?;
        if self.w_q.len() != d2 || self.w_k.len() != d2 || self.w_v.len() != d2 || self.w_o.len() != d2 {
            return Err("TransformerBlock attention projection length mismatch".into());
        }
        if self.w1.len() != dff || self.b1.len() != self.d_ff || self.w2.len() != dff || self.b2.len() != d_model {
            return Err("TransformerBlock FFN weight/bias length mismatch".into());
        }
        Ok(())
    }

    /// Inference-only forward pass (no dropout, no activation caching, minimal scratch buffers).
    pub fn forward_eval(&self, x: &[f32], seq_len: usize, valid_mask: Option<&[bool]>) -> Vec<f32> {
        let d = self.d_model;
        let d_h = d / self.n_heads;
        let scale = 1.0 / (d_h as f32).sqrt();

        // 1. Pre-LN1 into single buffer (no cache).
        let mut n1 = x.to_vec();
        for i in 0..seq_len {
            self.ln1.forward_row_in_place(&mut n1[i * d..(i + 1) * d]);
        }

        // 2. Q, K, V projections.
        let mut q = vec![0.0_f32; seq_len * d];
        let mut k = vec![0.0_f32; seq_len * d];
        let mut v = vec![0.0_f32; seq_len * d];
        matmul(&n1, &self.w_q, &mut q, seq_len, d, d);
        matmul(&n1, &self.w_k, &mut k, seq_len, d, d);
        matmul(&n1, &self.w_v, &mut v, seq_len, d, d);

        // 3. Multi-head scaled dot-product attention reusing one seq_len score buffer.
        let mut ctx = vec![0.0_f32; seq_len * d];
        let mut attn_row = vec![0.0_f32; seq_len];
        for h in 0..self.n_heads {
            let h_off = h * d_h;
            for i in 0..seq_len {
                if valid_mask.is_some_and(|m| !m[i]) {
                    continue;
                }
                let max_j = if self.causal { i + 1 } else { seq_len };
                attn_row[..max_j].fill(f32::NEG_INFINITY);

                let qi = &q[i * d + h_off..i * d + h_off + d_h];
                let mut any_valid = false;
                for j in 0..max_j {
                    if valid_mask.is_some_and(|m| !m[j]) {
                        continue;
                    }
                    any_valid = true;
                    let kj = &k[j * d + h_off..j * d + h_off + d_h];
                    attn_row[j] = dot(qi, kj) * scale;
                }
                if !any_valid {
                    continue;
                }
                softmax_in_place(&mut attn_row[..max_j]);

                let ctx_i = &mut ctx[i * d + h_off..i * d + h_off + d_h];
                for j in 0..max_j {
                    let w = attn_row[j];
                    if w == 0.0 {
                        continue;
                    }
                    let vj = &v[j * d + h_off..j * d + h_off + d_h];
                    for c in 0..d_h {
                        ctx_i[c] += w * vj[c];
                    }
                }
            }
        }

        // 4. Output projection + residual into `u`.
        let mut u = vec![0.0_f32; seq_len * d];
        matmul(&ctx, &self.w_o, &mut u, seq_len, d, d);
        for (dst, &src) in u.iter_mut().zip(x) {
            *dst += src;
        }

        // 5. Pre-LN2 + FFN + residual, reusing buffers.
        let mut n2 = u.clone();
        for i in 0..seq_len {
            self.ln2.forward_row_in_place(&mut n2[i * d..(i + 1) * d]);
        }
        let mut h = vec![0.0_f32; seq_len * self.d_ff];
        matmul(&n2, &self.w1, &mut h, seq_len, d, self.d_ff);
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                h[off + j] = apply_activation(h[off + j] + self.b1[j], self.activation);
            }
        }
        let mut ffn_out = vec![0.0_f32; seq_len * d];
        matmul(&h, &self.w2, &mut ffn_out, seq_len, self.d_ff, d);
        for i in 0..seq_len {
            let off = i * d;
            for j in 0..d {
                u[off + j] += ffn_out[off + j] + self.b2[j];
            }
        }
        u
    }

    /// Exact backward pass accumulating parameter gradients and returning `d_x`.
    pub fn backward(
        &self,
        d_out: &[f32],
        cache: &TransformerBlockCache,
        grads: &mut TransformerBlockGrads,
    ) -> Vec<f32> {
        let seq_len = cache.seq_len;
        let d = self.d_model;
        let d_h = d / self.n_heads;
        let scale = 1.0 / (d_h as f32).sqrt();

        // Residual branch 2: out = u + ffn_out
        let mut d_ffn_out = d_out.to_vec();
        if let Some(mask) = &cache.drop2_mask {
            for (g, &m) in d_ffn_out.iter_mut().zip(mask) {
                *g *= m;
            }
        }

        // FFN backward: b2, w2, activation, b1, w1
        for i in 0..seq_len {
            let off = i * d;
            for j in 0..d {
                grads.d_b2[j] += d_ffn_out[off + j];
            }
        }
        matmul_at_b_acc(&cache.h, &d_ffn_out, &mut grads.d_w2, seq_len, self.d_ff, d);
        let mut d_h_buf = vec![0.0_f32; seq_len * self.d_ff];
        matmul_a_bt_acc(&d_ffn_out, &self.w2, &mut d_h_buf, seq_len, self.d_ff, d);

        let mut d_z = vec![0.0_f32; seq_len * self.d_ff];
        for i in 0..seq_len {
            let off = i * self.d_ff;
            for j in 0..self.d_ff {
                let dz = d_h_buf[off + j] * activation_deriv(cache.z[off + j], self.activation);
                d_z[off + j] = dz;
                grads.d_b1[j] += dz;
            }
        }
        matmul_at_b_acc(&cache.n2, &d_z, &mut grads.d_w1, seq_len, d, self.d_ff);
        let mut d_n2 = vec![0.0_f32; seq_len * d];
        matmul_a_bt_acc(&d_z, &self.w1, &mut d_n2, seq_len, d, self.d_ff);

        // Pre-LN2 backward
        let d_u_from_ln2 = self.ln2.backward(&d_n2, &cache.ln2_cache, seq_len, &mut grads.ln2);
        let mut d_u = d_out.to_vec();
        for i in 0..seq_len * d {
            d_u[i] += d_u_from_ln2[i];
        }

        // Residual branch 1: u = x + attn_out
        let mut d_attn_out = d_u.clone();
        if let Some(mask) = &cache.drop1_mask {
            for (g, &m) in d_attn_out.iter_mut().zip(mask) {
                *g *= m;
            }
        }

        // Output projection backward
        matmul_at_b_acc(&cache.ctx, &d_attn_out, &mut grads.d_wo, seq_len, d, d);
        let mut d_ctx = vec![0.0_f32; seq_len * d];
        matmul_a_bt_acc(&d_attn_out, &self.w_o, &mut d_ctx, seq_len, d, d);

        // Multi-head attention backward
        let mut d_q = vec![0.0_f32; seq_len * d];
        let mut d_k = vec![0.0_f32; seq_len * d];
        let mut d_v = vec![0.0_f32; seq_len * d];
        let mut d_attn_row = vec![0.0_f32; seq_len];

        let valid = cache.valid_mask.as_deref();
        for h in 0..self.n_heads {
            let h_off = h * d_h;
            let attn_base = h * seq_len * seq_len;
            for i in 0..seq_len {
                if valid.is_some_and(|m| !m[i]) {
                    continue;
                }
                let max_j = if self.causal { i + 1 } else { seq_len };
                let row = &cache.attn[attn_base + i * seq_len..attn_base + i * seq_len + seq_len];
                let d_ctx_i = &d_ctx[i * d + h_off..i * d + h_off + d_h];

                let mut dot_a_da = 0.0_f32;
                for j in 0..max_j {
                    let a_ij = row[j];
                    if a_ij == 0.0 {
                        d_attn_row[j] = 0.0;
                        continue;
                    }
                    let vj = &cache.v[j * d + h_off..j * d + h_off + d_h];
                    let dvj = &mut d_v[j * d + h_off..j * d + h_off + d_h];
                    let mut da = 0.0_f32;
                    for c in 0..d_h {
                        da += d_ctx_i[c] * vj[c];
                        dvj[c] += a_ij * d_ctx_i[c];
                    }
                    d_attn_row[j] = da;
                    dot_a_da += a_ij * da;
                }

                let qi = &cache.q[i * d + h_off..i * d + h_off + d_h];
                for j in 0..max_j {
                    let a_ij = row[j];
                    if a_ij == 0.0 {
                        continue;
                    }
                    let ds = a_ij * (d_attn_row[j] - dot_a_da) * scale;
                    let kj = &cache.k[j * d + h_off..j * d + h_off + d_h];
                    for c in 0..d_h {
                        d_q[i * d + h_off + c] += ds * kj[c];
                        d_k[j * d + h_off + c] += ds * qi[c];
                    }
                }
            }
        }

        // Q, K, V projections backward
        matmul_at_b_acc(&cache.n1, &d_q, &mut grads.d_wq, seq_len, d, d);
        matmul_at_b_acc(&cache.n1, &d_k, &mut grads.d_wk, seq_len, d, d);
        matmul_at_b_acc(&cache.n1, &d_v, &mut grads.d_wv, seq_len, d, d);

        let mut d_n1 = vec![0.0_f32; seq_len * d];
        matmul_a_bt_acc(&d_q, &self.w_q, &mut d_n1, seq_len, d, d);
        matmul_a_bt_acc(&d_k, &self.w_k, &mut d_n1, seq_len, d, d);
        matmul_a_bt_acc(&d_v, &self.w_v, &mut d_n1, seq_len, d, d);

        // Pre-LN1 backward
        let d_x_from_ln1 = self.ln1.backward(&d_n1, &cache.ln1_cache, seq_len, &mut grads.ln1);
        let mut d_x = d_u;
        for i in 0..seq_len * d {
            d_x[i] += d_x_from_ln1[i];
        }
        d_x
    }

    /// Update all parameters using AdamW and clear the gradients.
    pub fn apply_adamw(
        &mut self,
        grads: &mut TransformerBlockGrads,
        state: &mut TransformerBlockAdamState,
        opt: &AdamW,
        lr: f32,
        step: u64,
    ) {
        self.ln1.apply_adamw(&mut grads.ln1, &mut state.ln1, opt, lr, step);
        opt.step_slice(
            &mut self.w_q,
            &grads.d_wq,
            &mut state.w_q.m,
            &mut state.w_q.v,
            lr,
            step,
            true,
        );
        opt.step_slice(
            &mut self.w_k,
            &grads.d_wk,
            &mut state.w_k.m,
            &mut state.w_k.v,
            lr,
            step,
            true,
        );
        opt.step_slice(
            &mut self.w_v,
            &grads.d_wv,
            &mut state.w_v.m,
            &mut state.w_v.v,
            lr,
            step,
            true,
        );
        opt.step_slice(
            &mut self.w_o,
            &grads.d_wo,
            &mut state.w_o.m,
            &mut state.w_o.v,
            lr,
            step,
            true,
        );
        self.ln2.apply_adamw(&mut grads.ln2, &mut state.ln2, opt, lr, step);
        opt.step_slice(
            &mut self.w1,
            &grads.d_w1,
            &mut state.w1.m,
            &mut state.w1.v,
            lr,
            step,
            true,
        );
        opt.step_slice(
            &mut self.b1,
            &grads.d_b1,
            &mut state.b1.m,
            &mut state.b1.v,
            lr,
            step,
            false,
        );
        opt.step_slice(
            &mut self.w2,
            &grads.d_w2,
            &mut state.w2.m,
            &mut state.w2.v,
            lr,
            step,
            true,
        );
        opt.step_slice(
            &mut self.b2,
            &grads.d_b2,
            &mut state.b2.m,
            &mut state.b2.v,
            lr,
            step,
            false,
        );
        grads.zero();
    }
}

/// Compute calibrated gBCE loss and logit gradients for one positive and `K` negatives.
///
/// Follows Petrov & Macdonald (RecSys 2023):
/// - `alpha = n_negatives / (n_items - 1).max(1)`
/// - `beta = 1.0 - t * (1.0 - alpha)` (reduces to `alpha * ((1 - 1/alpha) * t + 1/alpha)`)
/// - `L = -beta * log(sigmoid(s_pos)) - (1 / K) * sum_j log(1 - sigmoid(s_neg_j))`
///
/// Returns `(loss, d_pos_logit, d_neg_logits_written_to_out)`.
pub fn gbce_loss_and_grad(
    s_pos: f32,
    s_negs: &[f32],
    n_items: usize,
    gbce_t: f32,
    d_negs_out: &mut [f32],
) -> (f32, f32) {
    let k = s_negs.len();
    let denom = n_items.saturating_sub(1).max(1) as f32;
    let alpha = (k as f32 / denom).min(1.0);
    let t = gbce_t.clamp(0.0, 1.0);
    let beta = (1.0 - t * (1.0 - alpha)).clamp(1e-6, 1.0);

    let loss_pos = -beta * log_sigmoid(s_pos);
    let d_pos = -beta * sigmoid(-s_pos);

    if k == 0 {
        return (loss_pos, d_pos);
    }

    let inv_k = 1.0 / k as f32;
    let mut loss_neg = 0.0_f32;
    for (j, &sn) in s_negs.iter().enumerate() {
        loss_neg += -log_sigmoid(-sn);
        d_negs_out[j] = inv_k * sigmoid(sn);
    }
    (loss_pos + inv_k * loss_neg, d_pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(len: usize, seed: u64) -> Vec<f32> {
        randn_vec(len, 0.5, seed)
    }

    #[test]
    fn finite_diff_gradient_check() {
        let eps = 1e-3_f32;
        let max_abs_tol = 1e-3_f32;
        let max_rel_tol = 5e-3_f32;

        let check = |name: &str, ana: f32, num: f32| {
            let diff = (ana - num).abs();
            let scale = ana.abs().max(num.abs()).max(1.0);
            assert!(
                diff <= max_abs_tol || diff / scale <= max_rel_tol,
                "{name}: analytical={ana:.6}, numerical={num:.6}, diff={diff:.6}"
            );
        };

        // 1. LayerNorm gradient check
        {
            let seq_len = 3;
            let d = 4;
            let ln = LayerNorm {
                gamma: vec![1.1, 0.8, 1.3, 0.9],
                beta: vec![0.1, -0.2, 0.05, 0.3],
            };
            let x = rand_vec(seq_len * d, 101);
            let w_loss = rand_vec(seq_len * d, 102);

            let (_, cache) = ln.forward(&x, seq_len);
            let mut grads = ln.zero_grads();
            let d_x = ln.backward(&w_loss, &cache, seq_len, &mut grads);

            let loss_fn = |ln_in: &LayerNorm, x_in: &[f32]| -> f32 {
                let (y, _) = ln_in.forward(x_in, seq_len);
                y.iter().zip(&w_loss).map(|(a, b)| a * b).sum()
            };

            for i in 0..x.len() {
                let mut xp = x.clone();
                xp[i] += eps;
                let mut xm = x.clone();
                xm[i] -= eps;
                let num = (loss_fn(&ln, &xp) - loss_fn(&ln, &xm)) / (2.0 * eps);
                check(&format!("LN.x[{i}]"), d_x[i], num);
            }
            for i in 0..ln.gamma.len() {
                let mut lp = ln.clone();
                lp.gamma[i] += eps;
                let mut lm = ln.clone();
                lm.gamma[i] -= eps;
                check(
                    &format!("LN.gamma[{i}]"),
                    grads.d_gamma[i],
                    (loss_fn(&lp, &x) - loss_fn(&lm, &x)) / (2.0 * eps),
                );
                let mut lp = ln.clone();
                lp.beta[i] += eps;
                let mut lm = ln.clone();
                lm.beta[i] -= eps;
                check(
                    &format!("LN.beta[{i}]"),
                    grads.d_beta[i],
                    (loss_fn(&lp, &x) - loss_fn(&lm, &x)) / (2.0 * eps),
                );
            }
        }

        // 2. Full TransformerBlock check for all 4 combinations:
        //    (causal vs bidirectional) x (ReLU vs GELU)
        for &causal in &[true, false] {
            for &act in &[Activation::Relu, Activation::Gelu] {
                let seq_len = 4;
                let d_model = 4;
                let n_heads = 2;
                let d_ff = 6;
                let block = TransformerBlock::new(d_model, n_heads, d_ff, act, causal, 0.0, 777);
                let x = rand_vec(seq_len * d_model, 201);
                let w_loss = rand_vec(seq_len * d_model, 202);
                let valid = if causal {
                    None
                } else {
                    Some(vec![true, true, true, false])
                };

                let (_, cache) = block.forward_train(&x, seq_len, valid.as_deref(), None);
                let mut grads = block.zero_grads();
                let d_x = block.backward(&w_loss, &cache, &mut grads);

                let tag = format!("Block(causal={causal}, act={act:?})");
                let loss_fn = |b: &TransformerBlock, x_in: &[f32]| -> f32 {
                    let y = b.forward_eval(x_in, seq_len, valid.as_deref());
                    y.iter().zip(&w_loss).map(|(a, b)| a * b).sum()
                };

                // Check input gradients
                for i in 0..x.len() {
                    let mut xp = x.clone();
                    xp[i] += eps;
                    let mut xm = x.clone();
                    xm[i] -= eps;
                    let num = (loss_fn(&block, &xp) - loss_fn(&block, &xm)) / (2.0 * eps);
                    check(&format!("{tag}.x[{i}]"), d_x[i], num);
                }

                // Check sampled weight gradients across every tensor in the block
                let check_idx = [0usize, 3, 7, 11];
                macro_rules! check_param {
                    ($field:ident, $gfield:ident) => {
                        for &idx in &check_idx {
                            if idx >= block.$field.len() {
                                continue;
                            }
                            let mut bp = block.clone();
                            bp.$field[idx] += eps;
                            let mut bm = block.clone();
                            bm.$field[idx] -= eps;
                            let num = (loss_fn(&bp, &x) - loss_fn(&bm, &x)) / (2.0 * eps);
                            check(
                                &format!("{tag}.{}[{idx}]", stringify!($field)),
                                grads.$gfield[idx],
                                num,
                            );
                        }
                    };
                }
                check_param!(w_q, d_wq);
                check_param!(w_k, d_wk);
                check_param!(w_v, d_wv);
                check_param!(w_o, d_wo);
                check_param!(w1, d_w1);
                check_param!(b1, d_b1);
                check_param!(w2, d_w2);
                check_param!(b2, d_b2);
            }
        }
    }

    #[test]
    fn adamw_updates_decrease_quadratic_loss() {
        let opt = AdamW::new(0.01);
        let mut p = vec![3.0_f32, -2.0_f32];
        let mut s = AdamWState::zeros(2);
        let init_loss: f32 = p.iter().map(|x| x * x).sum();
        for step in 1..=50 {
            let g: Vec<f32> = p.iter().map(|x| 2.0 * x).collect();
            opt.step_slice(&mut p, &g, &mut s.m, &mut s.v, 0.1, step, true);
        }
        let final_loss: f32 = p.iter().map(|x| x * x).sum();
        assert!(
            final_loss < init_loss * 0.01,
            "loss did not shrink: {final_loss} vs {init_loss}"
        );
    }

    #[test]
    fn forward_eval_matches_forward_train_without_dropout() {
        let seq_len = 5;
        let d = 8;
        let x = randn_vec(seq_len * d, 0.4, 7);
        for causal in [false, true] {
            for act in [Activation::Relu, Activation::Gelu] {
                for valid in [None, Some(vec![true, true, false, true, true])] {
                    let block = TransformerBlock::new(d, 2, 16, act, causal, 0.25, 19);
                    let (train_out, _) = block.forward_train(&x, seq_len, valid.as_deref(), None);
                    let eval_out = block.forward_eval(&x, seq_len, valid.as_deref());
                    for (i, (a, b)) in train_out.iter().zip(&eval_out).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-5,
                            "causal={causal} act={act:?} valid={valid:?} idx={i}: train={a} eval={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_emb_adam_flushes_untouched_rows() {
        let opt = AdamW::new(0.5);
        let mut emb = vec![1.0_f32, 2.0, 3.0, 4.0];
        let mut grads = vec![0.0_f32; 4];
        let mut state = SparseEmbAdam::new(2, 2);
        grads[0] = 0.25;
        state.mark_touched(0);
        state.step_touched(&mut emb, &mut grads, &opt, 0.1);
        assert_eq!(grads, vec![0.0; 4]);
        // Untouched row 1 is unchanged until flush_decay, then shrinks by (1 - 0.1 * 0.5).
        assert_eq!(&emb[2..4], &[3.0, 4.0]);
        state.flush_decay(&mut emb);
        assert!((emb[2] - 3.0 * 0.95).abs() < 1e-6);
        assert!((emb[3] - 4.0 * 0.95).abs() < 1e-6);
    }
}
