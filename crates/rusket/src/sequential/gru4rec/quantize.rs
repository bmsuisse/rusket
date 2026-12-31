//! Symmetric per-row INT8 quantization and integer-kernel inference for [`Gru4RecModel`].

use crate::math::activations::sigmoid;
use crate::math::simd::{dot, dot_i8};

use super::{BOS_TOKEN, Gru4RecModel, SPECIAL_TOKENS, UNK_TOKEN};

/// Row-major matrix quantized symmetrically to `i8` with one `f32` scale per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedMatrixI8 {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Quantized entries of length `rows * cols`.
    pub data: Vec<i8>,
    /// Per-row scale factors of length `rows` (`max_abs / 127.0`, or `0.0` for all-zero rows).
    pub scales: Vec<f32>,
}

impl QuantizedMatrixI8 {
    /// Quantize a row-major `f32` slice of shape `(rows, cols)` symmetrically per row.
    pub fn from_f32_row_major(src: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(src.len(), rows * cols, "QuantizedMatrixI8: source length mismatch");
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        for (r, scale_out) in scales.iter_mut().enumerate() {
            let off = r * cols;
            *scale_out = quantize_vec_i8(&src[off..off + cols], &mut data[off..off + cols]);
        }
        Self {
            rows,
            cols,
            data,
            scales,
        }
    }

    /// Compute the dequantized dot product between quantized `row` and quantized vector `(x_q, x_scale)`.
    #[inline]
    pub fn matvec_row_dot(&self, row: usize, x_q: &[i8], x_scale: f32) -> f32 {
        let off = row * self.cols;
        let row_q = &self.data[off..off + self.cols];
        (dot_i8(row_q, x_q) as f32) * self.scales[row] * x_scale
    }

    /// Validate matrix dimensions, buffer lengths, and finite scale factors.
    pub fn validate(&self, expected_rows: usize, expected_cols: usize) -> std::result::Result<(), String> {
        if self.rows != expected_rows || self.cols != expected_cols {
            return Err(format!(
                "QuantizedMatrixI8 shape ({}, {}) != expected ({expected_rows}, {expected_cols})",
                self.rows, self.cols
            ));
        }
        let expected_len = expected_rows
            .checked_mul(expected_cols)
            .ok_or("QuantizedMatrixI8 size overflow")?;
        if self.data.len() != expected_len {
            return Err(format!(
                "QuantizedMatrixI8 data len {} != expected {expected_len}",
                self.data.len()
            ));
        }
        if self.scales.len() != expected_rows {
            return Err(format!(
                "QuantizedMatrixI8 scales len {} != expected {expected_rows}",
                self.scales.len()
            ));
        }
        if self.scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
            return Err("QuantizedMatrixI8 scales must be finite and non-negative".into());
        }
        Ok(())
    }
}

/// Quantize a single `f32` vector symmetrically into `out` and return its scale factor.
#[inline]
pub fn quantize_vec_i8(v: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(v.len(), out.len(), "quantize_vec_i8: slice lengths must match");
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 1.0 / scale;
    for (o, &val) in out.iter_mut().zip(v) {
        *o = (val * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Symmetric per-row INT8 weights for fast CPU [`Gru4RecModel`] inference.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gru4RecInt8Weights {
    /// Quantized full input embedding table `(SPECIAL_TOKENS + n_items + n_aux_tokens, d)`.
    pub item_emb: QuantizedMatrixI8,
    /// Quantized input-to-reset weight `(d, d)`.
    pub w_ir: QuantizedMatrixI8,
    /// Quantized input-to-update weight `(d, d)`.
    pub w_iz: QuantizedMatrixI8,
    /// Quantized input-to-new weight `(d, d)`.
    pub w_in: QuantizedMatrixI8,
    /// Quantized hidden-to-reset weight `(d, d)`.
    pub w_hr: QuantizedMatrixI8,
    /// Quantized hidden-to-update weight `(d, d)`.
    pub w_hz: QuantizedMatrixI8,
    /// Quantized hidden-to-new weight `(d, d)`.
    pub w_hn: QuantizedMatrixI8,
}

impl Gru4RecInt8Weights {
    /// Quantize the embedding and GRU weight matrices of `model` to INT8.
    pub fn from_model(model: &Gru4RecModel) -> Self {
        let d = model.factors;
        let vocab_rows = SPECIAL_TOKENS + model.n_items + model.n_aux_tokens;
        Self {
            item_emb: QuantizedMatrixI8::from_f32_row_major(&model.item_emb, vocab_rows, d),
            w_ir: QuantizedMatrixI8::from_f32_row_major(&model.w_ir, d, d),
            w_iz: QuantizedMatrixI8::from_f32_row_major(&model.w_iz, d, d),
            w_in: QuantizedMatrixI8::from_f32_row_major(&model.w_in, d, d),
            w_hr: QuantizedMatrixI8::from_f32_row_major(&model.w_hr, d, d),
            w_hz: QuantizedMatrixI8::from_f32_row_major(&model.w_hz, d, d),
            w_hn: QuantizedMatrixI8::from_f32_row_major(&model.w_hn, d, d),
        }
    }

    /// Validate all quantized tensors match the parent model's dimensions.
    pub fn validate(&self, vocab_rows: usize, d: usize) -> std::result::Result<(), String> {
        self.item_emb.validate(vocab_rows, d)?;
        for (name, mat) in [
            ("w_ir", &self.w_ir),
            ("w_iz", &self.w_iz),
            ("w_in", &self.w_in),
            ("w_hr", &self.w_hr),
            ("w_hz", &self.w_hz),
            ("w_hn", &self.w_hn),
        ] {
            mat.validate(d, d)
                .map_err(|e| format!("Gru4RecInt8Weights {name}: {e}"))?;
        }
        Ok(())
    }
}

/// Run the GRU forward pass using INT8 weights and dynamic INT8 hidden states into `h` (length `d`).
#[allow(clippy::too_many_arguments)]
fn forward_last_int8_into(
    model: &Gru4RecModel,
    q: &Gru4RecInt8Weights,
    prefix: &[usize],
    user: usize,
    contexts: &[usize],
    h: &mut [f32],
    h_next: &mut [f32],
    h_q: &mut [i8],
) {
    let d = model.factors;
    model.fill_initial_hidden(user, contexts, h);
    let n_vocab = model.n_items + model.n_aux_tokens;
    let start = prefix.len().saturating_sub(model.max_seq);
    let mut a = h;
    let mut b = h_next;

    for step_idx in 0..=(prefix.len() - start) {
        let tok = if step_idx == 0 {
            BOS_TOKEN
        } else {
            let it = prefix[start + step_idx - 1];
            if it < n_vocab { it + SPECIAL_TOKENS } else { UNK_TOKEN }
        };
        let x_off = tok * d;
        let x_q = &q.item_emb.data[x_off..x_off + d];
        let x_scale = q.item_emb.scales[tok];
        let h_scale = quantize_vec_i8(a, h_q);

        for j in 0..d {
            let ar = q.w_ir.matvec_row_dot(j, x_q, x_scale)
                + model.b_ir[j]
                + q.w_hr.matvec_row_dot(j, h_q, h_scale)
                + model.b_hr[j];
            let az = q.w_iz.matvec_row_dot(j, x_q, x_scale)
                + model.b_iz[j]
                + q.w_hz.matvec_row_dot(j, h_q, h_scale)
                + model.b_hz[j];
            let r = sigmoid(ar);
            let z = sigmoid(az);
            let pre_h = q.w_hn.matvec_row_dot(j, h_q, h_scale) + model.b_hn[j];
            let n = (q.w_in.matvec_row_dot(j, x_q, x_scale) + model.b_in[j] + r * pre_h).tanh();
            b[j] = (1.0 - z) * n + z * a[j];
        }
        std::mem::swap(&mut a, &mut b);
    }
    if (prefix.len() - start + 1) % 2 == 1 {
        b.copy_from_slice(a);
    }
}

/// Score only target catalog items `0..n_items` using INT8 quantized weights and embeddings into `out`.
pub(super) fn score_prefix_int8_into(
    model: &Gru4RecModel,
    q: &Gru4RecInt8Weights,
    prefix: &[usize],
    user: usize,
    contexts: &[usize],
    out: &mut [f32],
) {
    let d = model.factors;
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<i8>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let (h, h_next, h_q) = &mut *buf;
        h.resize(d, 0.0);
        h_next.resize(d, 0.0);
        h_q.resize(d, 0);
        forward_last_int8_into(model, q, prefix, user, contexts, h, h_next, h_q);
        let h_scale = quantize_vec_i8(h, h_q);
        for (item, score_out) in out.iter_mut().enumerate() {
            *score_out = q.item_emb.matvec_row_dot(item + SPECIAL_TOKENS, h_q, h_scale);
        }
    });
}

/// Predict EOS termination probability using the INT8 GRU backbone and FP32 EOS head.
pub(super) fn predict_end_probability_int8(
    model: &Gru4RecModel,
    q: &Gru4RecInt8Weights,
    prefix: &[usize],
    user: usize,
    contexts: &[usize],
) -> f32 {
    if !model.has_eos_head() {
        return 0.0;
    }
    let d = model.factors;
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<i8>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let (h, h_next, h_q) = &mut *buf;
        h.resize(d, 0.0);
        h_next.resize(d, 0.0);
        h_q.resize(d, 0);
        forward_last_int8_into(model, q, prefix, user, contexts, h, h_next, h_q);
        sigmoid(dot(h, &model.w_eos) + model.b_eos)
    })
}
