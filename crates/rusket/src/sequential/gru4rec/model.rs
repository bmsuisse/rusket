//! Fitted [`Gru4RecModel`] storage, forward/backward passes, warm start, EOS head, and inference.

use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::cmp_score_desc;
use crate::math::simd::dot;

use super::optim::{GruCache, GruGrads};
use super::quantize::{Gru4RecInt8Weights, predict_end_probability_int8};
use super::{BOS_TOKEN, ContextSlotMatch, SPECIAL_TOKENS, UNK_TOKEN};

/// Fitted pure-Rust weight-tied GRU4Rec model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gru4RecModel {
    pub(super) n_items: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) n_aux_tokens: usize,
    pub(super) n_users: usize,
    pub(super) n_contexts: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) extra_n_contexts: Vec<usize>,
    pub(super) factors: usize,
    pub(super) max_seq: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) predict_end: bool,
    /// Input embeddings of shape `(SPECIAL_TOKENS + n_items + n_aux_tokens, factors)`. Row 0 is PAD.
    pub(super) item_emb: Vec<f32>,
    /// User embeddings of shape `(n_users + 1, factors)`. Row 0 is unknown/missing.
    pub(super) user_emb: Vec<f32>,
    /// Slot 0 context embeddings of shape `(n_contexts + 1, factors)`. Row 0 is missing/default bias.
    pub(super) context_emb: Vec<f32>,
    /// Additional context slot tables (slots `1..K`), each `(extra_n_contexts[s] + 1, factors)`.
    /// Row 0 of each extra table is kept strictly zero.
    #[cfg_attr(feature = "serde", serde(default))]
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
    /// Binary EOS stop-probability head weights `(factors,)` when `predict_end == true`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) w_eos: Vec<f32>,
    /// Binary EOS stop-probability head bias when `predict_end == true`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) b_eos: f32,
    /// Optional cached INT8 quantized weights for fast CPU inference.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub(super) int8_weights: Option<Gru4RecInt8Weights>,
}

impl Gru4RecModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init_random(
        n_items: usize,
        n_aux_tokens: usize,
        n_users: usize,
        n_contexts: usize,
        extra_n_contexts: &[usize],
        factors: usize,
        max_seq: usize,
        predict_end: bool,
        seed: u64,
    ) -> Result<Self> {
        let d = factors;
        let vocab_rows = n_items
            .checked_add(n_aux_tokens)
            .and_then(|v| v.checked_add(SPECIAL_TOKENS))
            .ok_or_else(|| Error::InvalidParameter("item vocabulary size overflow".into()))?;
        let item_len = vocab_rows
            .checked_mul(d)
            .ok_or_else(|| Error::InvalidParameter("item_emb size overflow".into()))?;
        let user_len = n_users
            .checked_add(1)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| Error::InvalidParameter("user_emb size overflow".into()))?;
        let ctx_len = n_contexts
            .checked_add(1)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| Error::InvalidParameter("context_emb size overflow".into()))?;
        let d2 = d
            .checked_mul(d)
            .ok_or_else(|| Error::InvalidParameter("factors^2 overflow".into()))?;

        let mut rng = XorShift64::new(seed);
        let emb_scale = 0.05f32;
        let gru_scale = (1.0 / (d as f32)).sqrt() * 0.5;

        let mut item_emb = randn_vec(item_len, emb_scale, rng.next_u64());
        item_emb[0..d].fill(0.0); // PAD = 0
        let mut user_emb = randn_vec(user_len, emb_scale, rng.next_u64());
        user_emb[0..d].fill(0.0); // unknown user = 0
        let context_emb = randn_vec(ctx_len, emb_scale, rng.next_u64());

        let w_ir = randn_vec(d2, gru_scale, rng.next_u64());
        let w_iz = randn_vec(d2, gru_scale, rng.next_u64());
        let w_in = randn_vec(d2, gru_scale, rng.next_u64());
        let w_hr = randn_vec(d2, gru_scale, rng.next_u64());
        let w_hz = randn_vec(d2, gru_scale, rng.next_u64());
        let w_hn = randn_vec(d2, gru_scale, rng.next_u64());

        let mut extra_context_embs = Vec::with_capacity(extra_n_contexts.len());
        for &nk in extra_n_contexts {
            let ek_len = nk
                .checked_add(1)
                .and_then(|v| v.checked_mul(d))
                .ok_or_else(|| Error::InvalidParameter("extra context_emb size overflow".into()))?;
            let mut tbl = randn_vec(ek_len, emb_scale, rng.next_u64());
            tbl[0..d].fill(0.0);
            extra_context_embs.push(tbl);
        }
        let w_eos = if predict_end {
            randn_vec(d, emb_scale, rng.next_u64())
        } else {
            Vec::new()
        };

        Ok(Self {
            n_items,
            n_aux_tokens,
            n_users,
            n_contexts,
            extra_n_contexts: extra_n_contexts.to_vec(),
            factors: d,
            max_seq,
            predict_end,
            item_emb,
            user_emb,
            context_emb,
            extra_context_embs,
            w_ir,
            w_iz,
            w_in,
            w_hr,
            w_hz,
            w_hn,
            b_ir: vec![0.0; d],
            b_iz: vec![0.0; d],
            b_in: vec![0.0; d],
            b_hr: vec![0.0; d],
            b_hz: vec![0.0; d],
            b_hn: vec![0.0; d],
            w_eos,
            b_eos: 0.0,
            int8_weights: None,
        })
    }

    /// Validate deserialized model dimensions and buffer lengths before inference.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let d = self.factors;
        if d == 0 || self.max_seq == 0 {
            return Err(format!(
                "invalid Gru4RecModel dims: factors={d}, max_seq={}",
                self.max_seq
            ));
        }
        let vocab_rows = self
            .n_items
            .checked_add(self.n_aux_tokens)
            .and_then(|v| v.checked_add(SPECIAL_TOKENS))
            .ok_or("vocab row count overflow")?;
        let item_len = vocab_rows.checked_mul(d).ok_or("item_emb size overflow")?;
        let user_len = self
            .n_users
            .checked_add(1)
            .and_then(|r| r.checked_mul(d))
            .ok_or("user_emb size overflow")?;
        let ctx_len = self
            .n_contexts
            .checked_add(1)
            .and_then(|r| r.checked_mul(d))
            .ok_or("context_emb size overflow")?;
        let d2 = d.checked_mul(d).ok_or("factors^2 overflow")?;
        if self.item_emb.len() != item_len {
            return Err(format!(
                "Gru4RecModel item_emb len {} != expected {item_len}",
                self.item_emb.len()
            ));
        }
        if self.user_emb.len() != user_len || self.context_emb.len() != ctx_len {
            return Err("Gru4RecModel user/context embedding length mismatch".into());
        }
        if self.extra_n_contexts.len() != self.extra_context_embs.len() {
            return Err("Gru4RecModel extra_n_contexts and extra_context_embs length mismatch".into());
        }
        for (slot, (&nk, buf)) in self.extra_n_contexts.iter().zip(&self.extra_context_embs).enumerate() {
            let expected = nk
                .checked_add(1)
                .and_then(|r| r.checked_mul(d))
                .ok_or("extra context emb size overflow")?;
            if buf.len() != expected {
                return Err(format!(
                    "Gru4RecModel extra_context_embs[{slot}] len {} != expected {expected}",
                    buf.len()
                ));
            }
        }
        for (name, buf) in [
            ("w_ir", &self.w_ir),
            ("w_iz", &self.w_iz),
            ("w_in", &self.w_in),
            ("w_hr", &self.w_hr),
            ("w_hz", &self.w_hz),
            ("w_hn", &self.w_hn),
        ] {
            if buf.len() != d2 {
                return Err(format!("Gru4RecModel {name} len {} != expected {d2}", buf.len()));
            }
        }
        for (name, buf) in [
            ("b_ir", &self.b_ir),
            ("b_iz", &self.b_iz),
            ("b_in", &self.b_in),
            ("b_hr", &self.b_hr),
            ("b_hz", &self.b_hz),
            ("b_hn", &self.b_hn),
        ] {
            if buf.len() != d {
                return Err(format!("Gru4RecModel {name} len {} != expected {d}", buf.len()));
            }
        }
        if !self.b_eos.is_finite() {
            return Err("Gru4RecModel b_eos must be finite".into());
        }
        if self.predict_end && self.w_eos.len() != d {
            return Err(format!(
                "Gru4RecModel invalid EOS head: w_eos len {} != {d}",
                self.w_eos.len()
            ));
        }
        if let Some(ref q) = self.int8_weights {
            q.validate(vocab_rows, d)?;
        }
        Ok(())
    }

    /// Reconstruct a [`Gru4RecModel`] from validated buffers and metadata.
    #[cfg_attr(not(feature = "safetensors"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        n_items: usize,
        n_aux_tokens: usize,
        n_users: usize,
        n_contexts: usize,
        extra_n_contexts: Vec<usize>,
        factors: usize,
        max_seq: usize,
        predict_end: bool,
        item_emb: Vec<f32>,
        user_emb: Vec<f32>,
        context_emb: Vec<f32>,
        extra_context_embs: Vec<Vec<f32>>,
        w_ir: Vec<f32>,
        w_iz: Vec<f32>,
        w_in: Vec<f32>,
        w_hr: Vec<f32>,
        w_hz: Vec<f32>,
        w_hn: Vec<f32>,
        b_ir: Vec<f32>,
        b_iz: Vec<f32>,
        b_in: Vec<f32>,
        b_hr: Vec<f32>,
        b_hz: Vec<f32>,
        b_hn: Vec<f32>,
        w_eos: Vec<f32>,
        b_eos: f32,
        int8_weights: Option<Gru4RecInt8Weights>,
    ) -> Result<Self> {
        let model = Self {
            n_items,
            n_aux_tokens,
            n_users,
            n_contexts,
            extra_n_contexts,
            factors,
            max_seq,
            predict_end,
            item_emb,
            user_emb,
            context_emb,
            extra_context_embs,
            w_ir,
            w_iz,
            w_in,
            w_hr,
            w_hz,
            w_hn,
            b_ir,
            b_iz,
            b_in,
            b_hr,
            b_hz,
            b_hn,
            w_eos,
            b_eos,
            int8_weights,
        };
        model.validate().map_err(Error::InvalidModel)?;
        Ok(model)
    }

    /// Transfer GRU weights and matched embedding rows from a prior single-context model.
    pub fn warm_start_from(
        &mut self,
        prev: &Gru4RecModel,
        item_matches: &[(usize, usize)],
        user_matches: &[(usize, usize)],
        context_matches: &[(usize, usize)],
    ) -> Result<()> {
        let slot_matches = if context_matches.is_empty() {
            Vec::new()
        } else {
            vec![(0usize, 0usize, context_matches.to_vec())]
        };
        self.warm_start_from_full(prev, item_matches, &[], user_matches, &slot_matches)
    }

    /// Transfer GRU weights, EOS head, target/aux embeddings, users, and multi-slot contexts.
    pub fn warm_start_from_full(
        &mut self,
        prev: &Gru4RecModel,
        item_matches: &[(usize, usize)],
        aux_matches: &[(usize, usize)],
        user_matches: &[(usize, usize)],
        context_slot_matches: &[ContextSlotMatch],
    ) -> Result<()> {
        if self.factors != prev.factors {
            return Err(Error::InvalidParameter(format!(
                "warm-start factors mismatch: new={}, prev={}",
                self.factors, prev.factors
            )));
        }
        let d = self.factors;
        self.w_ir.copy_from_slice(&prev.w_ir);
        self.w_iz.copy_from_slice(&prev.w_iz);
        self.w_in.copy_from_slice(&prev.w_in);
        self.w_hr.copy_from_slice(&prev.w_hr);
        self.w_hz.copy_from_slice(&prev.w_hz);
        self.w_hn.copy_from_slice(&prev.w_hn);
        self.b_ir.copy_from_slice(&prev.b_ir);
        self.b_iz.copy_from_slice(&prev.b_iz);
        self.b_in.copy_from_slice(&prev.b_in);
        self.b_hr.copy_from_slice(&prev.b_hr);
        self.b_hz.copy_from_slice(&prev.b_hz);
        self.b_hn.copy_from_slice(&prev.b_hn);

        // Always copy special token rows (PAD, BOS, UNK) and row 0 of user/slot-0 context embeddings.
        self.item_emb[0..SPECIAL_TOKENS * d].copy_from_slice(&prev.item_emb[0..SPECIAL_TOKENS * d]);
        self.user_emb[0..d].copy_from_slice(&prev.user_emb[0..d]);
        self.context_emb[0..d].copy_from_slice(&prev.context_emb[0..d]);

        if self.predict_end && prev.has_eos_head() {
            self.w_eos.copy_from_slice(&prev.w_eos);
            self.b_eos = prev.b_eos;
        }

        for &(new_i, old_i) in item_matches {
            if new_i < self.n_items && old_i < prev.n_items {
                let dst = (new_i + SPECIAL_TOKENS) * d;
                let src = (old_i + SPECIAL_TOKENS) * d;
                self.item_emb[dst..dst + d].copy_from_slice(&prev.item_emb[src..src + d]);
            }
        }
        for &(new_a, old_a) in aux_matches {
            if new_a < self.n_aux_tokens && old_a < prev.n_aux_tokens {
                let dst = (new_a + SPECIAL_TOKENS + self.n_items) * d;
                let src = (old_a + SPECIAL_TOKENS + prev.n_items) * d;
                self.item_emb[dst..dst + d].copy_from_slice(&prev.item_emb[src..src + d]);
            }
        }
        for &(new_u, old_u) in user_matches {
            if new_u > 0 && new_u <= self.n_users && old_u > 0 && old_u <= prev.n_users {
                let dst = new_u * d;
                let src = old_u * d;
                self.user_emb[dst..dst + d].copy_from_slice(&prev.user_emb[src..src + d]);
            }
        }
        for (new_slot, old_slot, pairs) in context_slot_matches {
            let Some((new_n_c, dst_tbl)) = self.context_table_mut(*new_slot) else {
                continue;
            };
            let Some((old_n_c, src_tbl)) = prev.context_table(*old_slot) else {
                continue;
            };
            for &(new_c, old_c) in pairs {
                if new_c > 0 && new_c <= new_n_c && old_c > 0 && old_c <= old_n_c {
                    let dst = new_c * d;
                    let src = old_c * d;
                    dst_tbl[dst..dst + d].copy_from_slice(&src_tbl[src..src + d]);
                }
            }
        }
        self.int8_weights = None;
        Ok(())
    }

    fn context_table(&self, slot: usize) -> Option<(usize, &[f32])> {
        if slot == 0 {
            Some((self.n_contexts, &self.context_emb))
        } else {
            let idx = slot - 1;
            Some((*self.extra_n_contexts.get(idx)?, self.extra_context_embs.get(idx)?))
        }
    }

    fn context_table_mut(&mut self, slot: usize) -> Option<(usize, &mut [f32])> {
        if slot == 0 {
            Some((self.n_contexts, &mut self.context_emb))
        } else {
            let idx = slot - 1;
            Some((*self.extra_n_contexts.get(idx)?, self.extra_context_embs.get_mut(idx)?))
        }
    }

    pub(super) fn fill_initial_hidden(&self, user: usize, contexts: &[usize], out: &mut [f32]) {
        let d = self.factors;
        let user_id = if user > 0 && user <= self.n_users { user } else { 0 };
        let c0_raw = contexts.first().copied().unwrap_or(0);
        let c0_id = if c0_raw > 0 && c0_raw <= self.n_contexts {
            c0_raw
        } else {
            0
        };
        let u_row = &self.user_emb[user_id * d..(user_id + 1) * d];
        let c0_row = &self.context_emb[c0_id * d..(c0_id + 1) * d];
        for j in 0..d {
            out[j] = u_row[j] + c0_row[j];
        }
        for (s, (&nk, tbl)) in self.extra_n_contexts.iter().zip(&self.extra_context_embs).enumerate() {
            let raw = contexts.get(s + 1).copied().unwrap_or(0);
            if raw > 0 && raw <= nk {
                let row = &tbl[raw * d..(raw + 1) * d];
                for j in 0..d {
                    out[j] += row[j];
                }
            }
        }
    }

    pub(super) fn forward_cache_into(&self, tokens: &[usize], user_id: usize, ctx_ids: &[usize], cache: &mut GruCache) {
        let d = self.factors;
        let t_len = tokens.len();
        cache.resize(t_len, d);
        self.fill_initial_hidden(user_id, ctx_ids, &mut cache.h_states[0..d]);

        for (t, &tok) in tokens.iter().enumerate() {
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let h_off = t * d;
            let h_next_off = (t + 1) * d;
            let (h_prev_slice, h_tail) = cache.h_states.split_at_mut(h_next_off);
            let h_prev = &h_prev_slice[h_off..h_next_off];
            let h_next = &mut h_tail[0..d];
            let r = &mut cache.r_gates[h_off..h_next_off];
            let z = &mut cache.z_gates[h_off..h_next_off];
            let n = &mut cache.n_gates[h_off..h_next_off];
            let nh = &mut cache.pre_n_h[h_off..h_next_off];

            for j in 0..d {
                let off = j * d;
                let ar = dot(&self.w_ir[off..off + d], x)
                    + self.b_ir[j]
                    + dot(&self.w_hr[off..off + d], h_prev)
                    + self.b_hr[j];
                let az = dot(&self.w_iz[off..off + d], x)
                    + self.b_iz[j]
                    + dot(&self.w_hz[off..off + d], h_prev)
                    + self.b_hz[j];
                r[j] = sigmoid(ar);
                z[j] = sigmoid(az);
                let pre_h = dot(&self.w_hn[off..off + d], h_prev) + self.b_hn[j];
                nh[j] = pre_h;
                let an = dot(&self.w_in[off..off + d], x) + self.b_in[j] + r[j] * pre_h;
                n[j] = an.tanh();
                h_next[j] = (1.0 - z[j]) * n[j] + z[j] * h_prev[j];
            }
        }
    }

    #[cfg(test)]
    pub(super) fn forward_cache(&self, tokens: &[usize], user_id: usize, ctx_ids: &[usize]) -> GruCache {
        let mut cache = GruCache::new();
        self.forward_cache_into(tokens, user_id, ctx_ids, &mut cache);
        cache
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_cache_with_scratch(
        &self,
        tokens: &[usize],
        user_id: usize,
        ctx_ids: &[usize],
        cache: &GruCache,
        d_h: &mut [f32],
        d_h_prev: &mut [f32],
        d_x: &mut [f32],
        grads: &mut GruGrads,
        touched_items: &mut AHashSet<usize>,
        touched_users: &mut AHashSet<usize>,
        touched_contexts: &mut AHashSet<usize>,
        touched_extra_contexts: &mut [AHashSet<usize>],
    ) {
        let d = self.factors;

        for t in (0..tokens.len()).rev() {
            let tok = tokens[t];
            touched_items.insert(tok);
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let off_t = t * d;
            let h_prev = &cache.h_states[off_t..off_t + d];
            let r = &cache.r_gates[off_t..off_t + d];
            let z = &cache.z_gates[off_t..off_t + d];
            let n = &cache.n_gates[off_t..off_t + d];
            let nh = &cache.pre_n_h[off_t..off_t + d];

            d_h_prev.fill(0.0);
            d_x.fill(0.0);

            for j in 0..d {
                let dh = d_h[j];
                d_h_prev[j] += dh * z[j];
                let d_n = dh * (1.0 - z[j]);
                let d_z = dh * (h_prev[j] - n[j]);
                let d_az = d_z * z[j] * (1.0 - z[j]);
                let d_an = d_n * (1.0 - n[j] * n[j]);
                let d_r = d_an * nh[j];
                let d_nh = d_an * r[j];
                let d_ar = d_r * r[j] * (1.0 - r[j]);

                grads.b_ir[j] += d_ar;
                grads.b_hr[j] += d_ar;
                grads.b_iz[j] += d_az;
                grads.b_hz[j] += d_az;
                grads.b_in[j] += d_an;
                grads.b_hn[j] += d_nh;

                let off = j * d;
                for i in 0..d {
                    let xi = x[i];
                    let hi = h_prev[i];
                    let idx = off + i;

                    grads.w_ir[idx] += d_ar * xi;
                    grads.w_iz[idx] += d_az * xi;
                    grads.w_in[idx] += d_an * xi;
                    grads.w_hr[idx] += d_ar * hi;
                    grads.w_hz[idx] += d_az * hi;
                    grads.w_hn[idx] += d_nh * hi;

                    d_x[i] += d_ar * self.w_ir[idx] + d_az * self.w_iz[idx] + d_an * self.w_in[idx];
                    d_h_prev[i] += d_ar * self.w_hr[idx] + d_az * self.w_hz[idx] + d_nh * self.w_hn[idx];
                }
            }

            let g_row = &mut grads.item_emb[tok * d..(tok + 1) * d];
            for i in 0..d {
                g_row[i] += d_x[i];
            }
            d_h.copy_from_slice(d_h_prev);
        }

        if user_id > 0 && user_id <= self.n_users {
            touched_users.insert(user_id);
            let gu = &mut grads.user_emb[user_id * d..(user_id + 1) * d];
            for j in 0..d {
                gu[j] += d_h[j];
            }
        }
        let c0_raw = ctx_ids.first().copied().unwrap_or(0);
        let c0_id = if c0_raw > 0 && c0_raw <= self.n_contexts {
            c0_raw
        } else {
            0
        };
        touched_contexts.insert(c0_id);
        let gc0 = &mut grads.context_emb[c0_id * d..(c0_id + 1) * d];
        for j in 0..d {
            gc0[j] += d_h[j];
        }
        for (s, &nk) in self.extra_n_contexts.iter().enumerate() {
            let ck = ctx_ids.get(s + 1).copied().unwrap_or(0);
            if ck > 0 && ck <= nk {
                touched_extra_contexts[s].insert(ck);
                let gck = &mut grads.extra_context_embs[s][ck * d..(ck + 1) * d];
                for j in 0..d {
                    gck[j] += d_h[j];
                }
            }
        }
    }

    fn forward_last_multi_into(
        &self,
        prefix: &[usize],
        user: usize,
        contexts: &[usize],
        h: &mut [f32],
        h_next: &mut [f32],
    ) {
        let d = self.factors;
        self.fill_initial_hidden(user, contexts, h);
        let n_vocab = self.n_items + self.n_aux_tokens;
        let start = prefix.len().saturating_sub(self.max_seq);
        let mut a = h;
        let mut b = h_next;
        for step_idx in 0..=(prefix.len() - start) {
            let tok = if step_idx == 0 {
                BOS_TOKEN
            } else {
                let it = prefix[start + step_idx - 1];
                if it < n_vocab { it + SPECIAL_TOKENS } else { UNK_TOKEN }
            };
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            for j in 0..d {
                let off = j * d;
                let r = sigmoid(
                    dot(&self.w_ir[off..off + d], x) + self.b_ir[j] + dot(&self.w_hr[off..off + d], a) + self.b_hr[j],
                );
                let z = sigmoid(
                    dot(&self.w_iz[off..off + d], x) + self.b_iz[j] + dot(&self.w_hz[off..off + d], a) + self.b_hz[j],
                );
                let pre_h = dot(&self.w_hn[off..off + d], a) + self.b_hn[j];
                let n = (dot(&self.w_in[off..off + d], x) + self.b_in[j] + r * pre_h).tanh();
                b[j] = (1.0 - z) * n + z * a[j];
            }
            std::mem::swap(&mut a, &mut b);
        }
        // `a` holds the final state; if swapped an odd number of times, copy back into original `h`?
        // Actually callers pass `h` and `h_next` via thread_local; let's just copy when needed via return flag.
        let steps = prefix.len() - start + 1;
        if steps % 2 == 1 {
            // After odd swaps, `a` points to original `h_next` and `b` points to original `h`.
            b.copy_from_slice(a);
        }
    }

    /// Compute raw dot-product logits for all target items `0..n_items` with a single context slot.
    ///
    /// Pass an empty slice `&[]` to score position 0 (cold start using `BOS` + user/context).
    pub fn score_prefix(&self, prefix: &[usize], user: usize, context: usize) -> Vec<f32> {
        self.score_prefix_multi(prefix, user, &[context])
    }

    /// Compute raw dot-product logits for all target items `0..n_items` with multi-slot contexts
    /// into caller-provided `out` (length `n_items`).
    pub fn score_prefix_multi_into(&self, prefix: &[usize], user: usize, contexts: &[usize], out: &mut [f32]) {
        assert_eq!(out.len(), self.n_items, "score_prefix_multi_into: output len mismatch");
        if let Some(ref q) = self.int8_weights {
            super::quantize::score_prefix_int8_into(self, q, prefix, user, contexts, out);
            return;
        }
        let d = self.factors;
        thread_local! {
            static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (h, h_next) = &mut *buf;
            h.resize(d, 0.0);
            h_next.resize(d, 0.0);
            self.forward_last_multi_into(prefix, user, contexts, h, h_next);
            for (item, score_out) in out.iter_mut().enumerate() {
                let row = &self.item_emb[(item + SPECIAL_TOKENS) * d..(item + SPECIAL_TOKENS + 1) * d];
                *score_out = dot(h, row);
            }
        });
    }

    /// Compute raw dot-product logits for all target items `0..n_items` with multi-slot contexts.
    ///
    /// Auxiliary tokens (`>= n_items`) condition the hidden state but are never scored.
    pub fn score_prefix_multi(&self, prefix: &[usize], user: usize, contexts: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_items];
        self.score_prefix_multi_into(prefix, user, contexts, &mut out);
        out
    }

    /// Recommend top-`k` `(item_id, score)` pairs for a single prefix and context slot.
    pub fn recommend(
        &self,
        prefix: &[usize],
        user: usize,
        context: usize,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        self.recommend_multi(prefix, user, &[context], k, exclude_seen, active_items)
    }

    /// Recommend top-`k` `(item_id, score)` pairs for a single prefix and multi-slot contexts.
    pub fn recommend_multi(
        &self,
        prefix: &[usize],
        user: usize,
        contexts: &[usize],
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || self.n_items == 0 {
            return Vec::new();
        }
        let scores = self.score_prefix_multi(prefix, user, contexts);
        let seen: Option<AHashSet<usize>> = if exclude_seen {
            Some(prefix.iter().copied().filter(|&it| it < self.n_items).collect())
        } else {
            None
        };
        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(self.n_items);
        for (item, &s) in scores.iter().enumerate() {
            if !s.is_finite() {
                continue;
            }
            if let Some(active) = active_items
                && !active.contains(&item)
            {
                continue;
            }
            if let Some(seen_set) = seen.as_ref()
                && seen_set.contains(&item)
            {
                continue;
            }
            cands.push((item as i32, s));
        }
        if cands.len() > k {
            cands.select_nth_unstable_by(k - 1, cmp_score_desc);
            cands.truncate(k);
        }
        cands.sort_unstable_by(cmp_score_desc);
        cands.into_iter().map(|(i, s)| (i as usize, s)).collect()
    }

    /// Recommend top-`k` items for a batch of prefixes with single-slot contexts.
    pub fn recommend_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[usize]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let score_one = |idx: usize| {
            let u = users.and_then(|us| us.get(idx).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(idx).copied()).unwrap_or(0);
            self.recommend_multi(&prefixes[idx], u, &[c], k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        {
            (0..prefixes.len()).into_par_iter().map(score_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..prefixes.len()).map(score_one).collect()
        }
    }

    /// Recommend top-`k` items for a batch of prefixes with multi-slot contexts.
    pub fn recommend_batch_multi(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[Vec<usize>]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let score_one = |idx: usize| {
            let u = users.and_then(|us| us.get(idx).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(idx)).map(Vec::as_slice).unwrap_or(&[]);
            self.recommend_multi(&prefixes[idx], u, c, k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        {
            (0..prefixes.len()).into_par_iter().map(score_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..prefixes.len()).map(score_one).collect()
        }
    }

    /// Predict the sequence termination probability in `[0.0, 1.0]` for a single prefix.
    ///
    /// Returns `0.0` when the model was trained without an EOS head.
    pub fn predict_end_probability(&self, prefix: &[usize], user: usize, contexts: &[usize]) -> f32 {
        if !self.has_eos_head() {
            return 0.0;
        }
        if let Some(ref q) = self.int8_weights {
            return predict_end_probability_int8(self, q, prefix, user, contexts);
        }
        let d = self.factors;
        thread_local! {
            static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (h, h_next) = &mut *buf;
            h.resize(d, 0.0);
            h_next.resize(d, 0.0);
            self.forward_last_multi_into(prefix, user, contexts, h, h_next);
            sigmoid(dot(h, &self.w_eos) + self.b_eos)
        })
    }

    /// Predict sequence termination probabilities in `[0.0, 1.0]` for a batch of prefixes.
    pub fn predict_end_probabilities_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[Vec<usize>]>,
    ) -> Vec<f32> {
        let score_one = |idx: usize| {
            let u = users.and_then(|us| us.get(idx).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(idx)).map(Vec::as_slice).unwrap_or(&[]);
            self.predict_end_probability(&prefixes[idx], u, c)
        };
        #[cfg(feature = "parallel")]
        {
            (0..prefixes.len()).into_par_iter().map(score_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..prefixes.len()).map(score_one).collect()
        }
    }

    /// Quantize embeddings and GRU matrices to symmetric per-row INT8 in place.
    pub fn quantize_int8(&mut self) {
        self.int8_weights = Some(Gru4RecInt8Weights::from_model(self));
    }

    /// Return a cloned copy of this model with INT8 quantized weights enabled.
    pub fn with_quantized_int8(&self) -> Self {
        let mut cloned = self.clone();
        cloned.quantize_int8();
        cloned
    }

    /// Whether INT8 quantized inference weights are active.
    pub fn is_quantized_int8(&self) -> bool {
        self.int8_weights.is_some()
    }

    /// Borrow cached INT8 quantized weights if present.
    pub fn int8_weights(&self) -> Option<&Gru4RecInt8Weights> {
        self.int8_weights.as_ref()
    }

    /// Whether a trained binary EOS stop-probability head is present.
    pub fn has_eos_head(&self) -> bool {
        self.predict_end && self.w_eos.len() == self.factors
    }

    /// Borrow the EOS stop-probability head `(w_eos, b_eos)` if present.
    pub fn eos_weights(&self) -> Option<(&[f32], f32)> {
        if self.has_eos_head() {
            Some((&self.w_eos, self.b_eos))
        } else {
            None
        }
    }

    /// Number of target catalog items (0-based IDs `0..n_items`).
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Number of non-target auxiliary input tokens (IDs `n_items..n_items + n_aux_tokens`).
    pub fn n_aux_tokens(&self) -> usize {
        self.n_aux_tokens
    }

    /// Number of known users (1-based IDs `1..=n_users`; `0` is unknown).
    pub fn n_users(&self) -> usize {
        self.n_users
    }

    /// Number of slot-0 context buckets (`1..=n_contexts`; `0` is missing/default).
    pub fn n_contexts(&self) -> usize {
        self.n_contexts
    }

    /// Whether the model was configured with a binary EOS stop-probability head.
    pub fn predict_end(&self) -> bool {
        self.predict_end
    }

    /// Cardinalities of additional context slots `1..K`.
    pub fn extra_n_contexts(&self) -> &[usize] {
        &self.extra_n_contexts
    }

    /// Total number of context slots (at least 1).
    pub fn n_context_slots(&self) -> usize {
        1 + self.extra_n_contexts.len()
    }

    /// Cardinalities of all context slots `[slot_0, slot_1, ...]`.
    pub fn context_slot_sizes(&self) -> Vec<usize> {
        let mut sizes = Vec::with_capacity(1 + self.extra_n_contexts.len());
        sizes.push(self.n_contexts);
        sizes.extend_from_slice(&self.extra_n_contexts);
        sizes
    }

    /// Latent embedding and hidden dimension.
    pub fn factors(&self) -> usize {
        self.factors
    }

    /// Maximum input prefix length.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Full input embedding table `(SPECIAL_TOKENS + n_items + n_aux_tokens, factors)`.
    pub fn item_embeddings(&self) -> &[f32] {
        &self.item_emb
    }

    /// User embedding table `(n_users + 1, factors)`.
    pub fn user_embeddings(&self) -> &[f32] {
        &self.user_emb
    }

    /// Slot-0 context embedding table `(n_contexts + 1, factors)`.
    pub fn context_embeddings(&self) -> &[f32] {
        &self.context_emb
    }

    /// Additional context slot embedding tables (slots `1..K`).
    pub fn extra_context_embeddings(&self) -> &[Vec<f32>] {
        &self.extra_context_embs
    }

    /// Borrow context embedding table for any slot index `0..n_context_slots()`.
    pub fn context_slot_embeddings(&self, slot: usize) -> Option<&[f32]> {
        self.context_table(slot).map(|(_, tbl)| tbl)
    }

    /// Borrow all GRU weight matrices and bias vectors:
    /// `(w_ir, w_iz, w_in, w_hr, w_hz, w_hn, b_ir, b_iz, b_in, b_hr, b_hz, b_hn)`.
    #[allow(clippy::type_complexity)]
    pub fn gru_weights(
        &self,
    ) -> (
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
    ) {
        (
            &self.w_ir, &self.w_iz, &self.w_in, &self.w_hr, &self.w_hz, &self.w_hn, &self.b_ir, &self.b_iz, &self.b_in,
            &self.b_hr, &self.b_hz, &self.b_hn,
        )
    }
}
