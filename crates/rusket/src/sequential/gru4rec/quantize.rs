use crate::math::simd::dot_i8;
use crate::sequential::gru4rec::model::{Gru4RecModel, SPECIAL_TOKENS};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedMatrixI8 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl QuantizedMatrixI8 {
    pub fn from_f32_row_major(src: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(src.len(), rows * cols, "QuantizedMatrixI8: source length mismatch");
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        for (r, sc) in scales.iter_mut().enumerate() {
            let off = r * cols;
            *sc = quantize_vec_i8(&src[off..off + cols], &mut data[off..off + cols]);
        }
        Self {
            rows,
            cols,
            data,
            scales,
        }
    }

    #[inline]
    pub fn matvec_row_dot(&self, row: usize, x_q: &[i8], x_scale: f32) -> f32 {
        let off = row * self.cols;
        (dot_i8(&self.data[off..off + self.cols], x_q) as f32) * self.scales[row] * x_scale
    }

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
        if self.scales.iter().any(|&s| !s.is_finite() || s < 0.0) {
            return Err("QuantizedMatrixI8 scales must be finite and non-negative".into());
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn quantize_vec_i8(v: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(v.len(), out.len(), "quantize_vec_i8: slice lengths must match");
    let peak = v.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
    if peak == 0.0 || !peak.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let scale = peak / 127.0;
    let inv = 1.0 / scale;
    for (dst, &val) in out.iter_mut().zip(v) {
        *dst = (val * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gru4RecInt8Weights {
    pub item_emb: QuantizedMatrixI8,
    pub w_ir: QuantizedMatrixI8,
    pub w_iz: QuantizedMatrixI8,
    pub w_in: QuantizedMatrixI8,
    pub w_hr: QuantizedMatrixI8,
    pub w_hz: QuantizedMatrixI8,
    pub w_hn: QuantizedMatrixI8,
}

impl Gru4RecInt8Weights {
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

    pub fn validate(&self, vocab_rows: usize, d: usize) -> std::result::Result<(), String> {
        self.item_emb.validate(vocab_rows, d)?;
        for (label, mat) in [
            ("w_ir", &self.w_ir),
            ("w_iz", &self.w_iz),
            ("w_in", &self.w_in),
            ("w_hr", &self.w_hr),
            ("w_hz", &self.w_hz),
            ("w_hn", &self.w_hn),
        ] {
            mat.validate(d, d)
                .map_err(|e| format!("Gru4RecInt8Weights {label}: {e}"))?;
        }
        Ok(())
    }
}
