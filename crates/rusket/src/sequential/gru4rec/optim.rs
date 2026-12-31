//! Gradient buffers, activation cache, and dense/sparse AdamW optimizer state for GRU4Rec.

use ahash::AHashSet;

use super::{Gru4RecModel, SPECIAL_TOKENS};

pub(super) struct GruCache {
    pub(super) h_states: Vec<f32>,
    pub(super) r_gates: Vec<f32>,
    pub(super) z_gates: Vec<f32>,
    pub(super) n_gates: Vec<f32>,
    pub(super) pre_n_h: Vec<f32>,
}

impl GruCache {
    pub(super) fn new() -> Self {
        Self {
            h_states: Vec::new(),
            r_gates: Vec::new(),
            z_gates: Vec::new(),
            n_gates: Vec::new(),
            pre_n_h: Vec::new(),
        }
    }

    pub(super) fn resize(&mut self, t_len: usize, d: usize) {
        self.h_states.resize((t_len + 1) * d, 0.0);
        self.r_gates.resize(t_len * d, 0.0);
        self.z_gates.resize(t_len * d, 0.0);
        self.n_gates.resize(t_len * d, 0.0);
        self.pre_n_h.resize(t_len * d, 0.0);
    }
}

pub(super) struct GruGrads {
    pub(super) item_emb: Vec<f32>,
    pub(super) user_emb: Vec<f32>,
    pub(super) context_emb: Vec<f32>,
    pub(super) extra_context_embs: Vec<Vec<f32>>,
    pub(super) w_ir: Vec<f32>,
    pub(super) w_iz: Vec<f32>,
    pub(super) w_in: Vec<f32>,
    pub(super) w_hr: Vec<f32>,
    pub(super) w_hz: Vec<f32>,
    pub(super) w_hn: Vec<f32>,
    pub(super) b_ir: Vec<f32>,
    pub(super) b_iz: Vec<f32>,
    pub(super) b_in: Vec<f32>,
    pub(super) b_hr: Vec<f32>,
    pub(super) b_hz: Vec<f32>,
    pub(super) b_hn: Vec<f32>,
    pub(super) w_eos: Vec<f32>,
    pub(super) b_eos: f32,
}

impl GruGrads {
    pub(super) fn new(m: &Gru4RecModel) -> Self {
        Self {
            item_emb: vec![0.0; m.item_emb.len()],
            user_emb: vec![0.0; m.user_emb.len()],
            context_emb: vec![0.0; m.context_emb.len()],
            extra_context_embs: m.extra_context_embs.iter().map(|e| vec![0.0; e.len()]).collect(),
            w_ir: vec![0.0; m.w_ir.len()],
            w_iz: vec![0.0; m.w_iz.len()],
            w_in: vec![0.0; m.w_in.len()],
            w_hr: vec![0.0; m.w_hr.len()],
            w_hz: vec![0.0; m.w_hz.len()],
            w_hn: vec![0.0; m.w_hn.len()],
            b_ir: vec![0.0; m.b_ir.len()],
            b_iz: vec![0.0; m.b_iz.len()],
            b_in: vec![0.0; m.b_in.len()],
            b_hr: vec![0.0; m.b_hr.len()],
            b_hz: vec![0.0; m.b_hz.len()],
            b_hn: vec![0.0; m.b_hn.len()],
            w_eos: vec![0.0; m.w_eos.len()],
            b_eos: 0.0,
        }
    }

    pub(super) fn clear_touched(
        &mut self,
        d: usize,
        items: &[usize],
        users: &[usize],
        contexts: &[usize],
        extra_contexts: &[Vec<usize>],
    ) {
        for &r in items {
            self.item_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in users {
            self.user_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for &r in contexts {
            self.context_emb[r * d..(r + 1) * d].fill(0.0);
        }
        for (slot_grads, rows) in self.extra_context_embs.iter_mut().zip(extra_contexts) {
            for &r in rows {
                slot_grads[r * d..(r + 1) * d].fill(0.0);
            }
        }
        self.w_ir.fill(0.0);
        self.w_iz.fill(0.0);
        self.w_in.fill(0.0);
        self.w_hr.fill(0.0);
        self.w_hz.fill(0.0);
        self.w_hn.fill(0.0);
        self.b_ir.fill(0.0);
        self.b_iz.fill(0.0);
        self.b_in.fill(0.0);
        self.b_hr.fill(0.0);
        self.b_hz.fill(0.0);
        self.b_hn.fill(0.0);
        self.w_eos.fill(0.0);
        self.b_eos = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scale_touched(
        &mut self,
        scale: f32,
        d: usize,
        items: &AHashSet<usize>,
        users: &AHashSet<usize>,
        contexts: &AHashSet<usize>,
        extra_contexts: &[AHashSet<usize>],
    ) {
        for &r in items {
            for v in &mut self.item_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for &r in users {
            for v in &mut self.user_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for &r in contexts {
            for v in &mut self.context_emb[r * d..(r + 1) * d] {
                *v *= scale;
            }
        }
        for (slot_grads, rows) in self.extra_context_embs.iter_mut().zip(extra_contexts) {
            for &r in rows {
                for v in &mut slot_grads[r * d..(r + 1) * d] {
                    *v *= scale;
                }
            }
        }
        for buf in [
            &mut self.w_ir,
            &mut self.w_iz,
            &mut self.w_in,
            &mut self.w_hr,
            &mut self.w_hz,
            &mut self.w_hn,
            &mut self.b_ir,
            &mut self.b_iz,
            &mut self.b_in,
            &mut self.b_hr,
            &mut self.b_hz,
            &mut self.b_hn,
            &mut self.w_eos,
        ] {
            for v in buf.iter_mut() {
                *v *= scale;
            }
        }
        self.b_eos *= scale;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn clip_l2(
        &mut self,
        max_norm: f32,
        d: usize,
        items: &AHashSet<usize>,
        users: &AHashSet<usize>,
        contexts: &AHashSet<usize>,
        extra_contexts: &[AHashSet<usize>],
    ) {
        let mut sq = 0.0f64;
        for &r in items {
            for &v in &self.item_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for &r in users {
            for &v in &self.user_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for &r in contexts {
            for &v in &self.context_emb[r * d..(r + 1) * d] {
                sq += (v as f64) * (v as f64);
            }
        }
        for (slot_grads, rows) in self.extra_context_embs.iter().zip(extra_contexts) {
            for &r in rows {
                for &v in &slot_grads[r * d..(r + 1) * d] {
                    sq += (v as f64) * (v as f64);
                }
            }
        }
        for buf in [
            &self.w_ir,
            &self.w_iz,
            &self.w_in,
            &self.w_hr,
            &self.w_hz,
            &self.w_hn,
            &self.b_ir,
            &self.b_iz,
            &self.b_in,
            &self.b_hr,
            &self.b_hz,
            &self.b_hn,
            &self.w_eos,
        ] {
            for &v in buf {
                sq += (v as f64) * (v as f64);
            }
        }
        sq += (self.b_eos as f64) * (self.b_eos as f64);
        let norm = sq.sqrt() as f32;
        if norm > max_norm && norm > 0.0 {
            self.scale_touched(max_norm / norm, d, items, users, contexts, extra_contexts);
        }
    }
}

pub(super) struct DenseAdam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl DenseAdam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn update(&mut self, param: &mut [f32], grad: &[f32], lr: f32, wd: f32, step: u64) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..param.len() {
            let g = grad[i];
            let m = beta1 * self.m[i] + (1.0 - beta1) * g;
            let v = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let m_hat = m / bc1;
            let v_hat = v / bc2;
            param[i] *= 1.0 - lr * wd;
            param[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

pub(super) struct SparseAdam {
    m: Vec<f32>,
    v: Vec<f32>,
    row_steps: Vec<u64>,
    d: usize,
}

impl SparseAdam {
    fn new(n_rows: usize, d: usize) -> Self {
        Self {
            m: vec![0.0; n_rows * d],
            v: vec![0.0; n_rows * d],
            row_steps: vec![0; n_rows],
            d,
        }
    }

    fn update_rows(&mut self, param: &mut [f32], grad: &[f32], rows: &AHashSet<usize>, lr: f32, wd: f32) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let d = self.d;
        for &r in rows {
            self.row_steps[r] += 1;
            let t = self.row_steps[r] as i32;
            let bc1 = 1.0 - beta1.powi(t);
            let bc2 = 1.0 - beta2.powi(t);
            let off = r * d;
            for j in 0..d {
                let idx = off + j;
                let g = grad[idx];
                let m = beta1 * self.m[idx] + (1.0 - beta1) * g;
                let v = beta2 * self.v[idx] + (1.0 - beta2) * g * g;
                self.m[idx] = m;
                self.v[idx] = v;
                let m_hat = m / bc1;
                let v_hat = v / bc2;
                param[idx] *= 1.0 - lr * wd;
                param[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }
}

pub(super) struct GruOptState {
    step: u64,
    item_emb: SparseAdam,
    user_emb: SparseAdam,
    context_emb: SparseAdam,
    extra_context_embs: Vec<SparseAdam>,
    w_ir: DenseAdam,
    w_iz: DenseAdam,
    w_in: DenseAdam,
    w_hr: DenseAdam,
    w_hz: DenseAdam,
    w_hn: DenseAdam,
    b_ir: DenseAdam,
    b_iz: DenseAdam,
    b_in: DenseAdam,
    b_hr: DenseAdam,
    b_hz: DenseAdam,
    b_hn: DenseAdam,
    w_eos: DenseAdam,
    b_eos: DenseAdam,
}

impl GruOptState {
    pub(super) fn new(m: &Gru4RecModel) -> Self {
        let d = m.factors;
        let vocab_rows = m.n_items + m.n_aux_tokens + SPECIAL_TOKENS;
        Self {
            step: 0,
            item_emb: SparseAdam::new(vocab_rows, d),
            user_emb: SparseAdam::new(m.n_users + 1, d),
            context_emb: SparseAdam::new(m.n_contexts + 1, d),
            extra_context_embs: m
                .extra_n_contexts
                .iter()
                .map(|&nk| SparseAdam::new(nk + 1, d))
                .collect(),
            w_ir: DenseAdam::new(d * d),
            w_iz: DenseAdam::new(d * d),
            w_in: DenseAdam::new(d * d),
            w_hr: DenseAdam::new(d * d),
            w_hz: DenseAdam::new(d * d),
            w_hn: DenseAdam::new(d * d),
            b_ir: DenseAdam::new(d),
            b_iz: DenseAdam::new(d),
            b_in: DenseAdam::new(d),
            b_hr: DenseAdam::new(d),
            b_hz: DenseAdam::new(d),
            b_hn: DenseAdam::new(d),
            w_eos: DenseAdam::new(if m.predict_end { d } else { 0 }),
            b_eos: DenseAdam::new(if m.predict_end { 1 } else { 0 }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_adamw(
        &mut self,
        m: &mut Gru4RecModel,
        g: &GruGrads,
        lr: f32,
        wd: f32,
        touched_items: &AHashSet<usize>,
        touched_users: &AHashSet<usize>,
        touched_contexts: &AHashSet<usize>,
        touched_extra_contexts: &[AHashSet<usize>],
    ) {
        self.step += 1;
        let s = self.step;
        self.item_emb
            .update_rows(&mut m.item_emb, &g.item_emb, touched_items, lr, wd);
        self.user_emb
            .update_rows(&mut m.user_emb, &g.user_emb, touched_users, lr, wd);
        self.context_emb
            .update_rows(&mut m.context_emb, &g.context_emb, touched_contexts, lr, wd);
        for (((opt_k, param_k), grad_k), rows_k) in self
            .extra_context_embs
            .iter_mut()
            .zip(m.extra_context_embs.iter_mut())
            .zip(g.extra_context_embs.iter())
            .zip(touched_extra_contexts.iter())
        {
            opt_k.update_rows(param_k, grad_k, rows_k, lr, wd);
        }
        self.w_ir.update(&mut m.w_ir, &g.w_ir, lr, wd, s);
        self.w_iz.update(&mut m.w_iz, &g.w_iz, lr, wd, s);
        self.w_in.update(&mut m.w_in, &g.w_in, lr, wd, s);
        self.w_hr.update(&mut m.w_hr, &g.w_hr, lr, wd, s);
        self.w_hz.update(&mut m.w_hz, &g.w_hz, lr, wd, s);
        self.w_hn.update(&mut m.w_hn, &g.w_hn, lr, wd, s);
        self.b_ir.update(&mut m.b_ir, &g.b_ir, lr, 0.0, s);
        self.b_iz.update(&mut m.b_iz, &g.b_iz, lr, 0.0, s);
        self.b_in.update(&mut m.b_in, &g.b_in, lr, 0.0, s);
        self.b_hr.update(&mut m.b_hr, &g.b_hr, lr, 0.0, s);
        self.b_hz.update(&mut m.b_hz, &g.b_hz, lr, 0.0, s);
        self.b_hn.update(&mut m.b_hn, &g.b_hn, lr, 0.0, s);
        if m.predict_end {
            self.w_eos.update(&mut m.w_eos, &g.w_eos, lr, wd, s);
            let mut b_arr = [m.b_eos];
            let g_arr = [g.b_eos];
            self.b_eos.update(&mut b_arr, &g_arr, lr, 0.0, s);
            m.b_eos = b_arr[0];
        }
    }
}
