use std::cell::RefCell;

use ahash::AHashSet;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::cmp_score_desc;
use crate::math::simd::{axpy, dot};
use crate::sequential::gru4rec::quantize::{Gru4RecInt8Weights, quantize_vec_i8};
use crate::sequential::gru4rec::train::{GruForwardCache, GruGradients, TouchedSets};

pub const PAD_TOKEN: usize = 0;
pub const BOS_TOKEN: usize = 1;
pub const UNK_TOKEN: usize = 2;
pub const SPECIAL_TOKENS: usize = 3;

pub type ContextSlotMatch = (usize, usize, Vec<(usize, usize)>);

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
    // Layout: [PAD, BOS, UNK, target items 0..n_items, aux tokens 0..n_aux_tokens].
    pub(super) item_emb: Vec<f32>,
    pub(super) user_emb: Vec<f32>,
    pub(super) context_emb: Vec<f32>,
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
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) w_eos: Vec<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(super) b_eos: f32,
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
        let emb_std = 0.05f32;
        let gru_std = 0.5 / (d as f32).sqrt();

        let mut item_emb = randn_vec(item_len, emb_std, rng.next_u64());
        item_emb[0..d].fill(0.0);
        let mut user_emb = randn_vec(user_len, emb_std, rng.next_u64());
        user_emb[0..d].fill(0.0);
        let context_emb = randn_vec(ctx_len, emb_std, rng.next_u64());

        let w_ir = randn_vec(d2, gru_std, rng.next_u64());
        let w_iz = randn_vec(d2, gru_std, rng.next_u64());
        let w_in = randn_vec(d2, gru_std, rng.next_u64());
        let w_hr = randn_vec(d2, gru_std, rng.next_u64());
        let w_hz = randn_vec(d2, gru_std, rng.next_u64());
        let w_hn = randn_vec(d2, gru_std, rng.next_u64());

        let mut extra_context_embs = Vec::with_capacity(extra_n_contexts.len());
        for &nk in extra_n_contexts {
            let len = nk
                .checked_add(1)
                .and_then(|v| v.checked_mul(d))
                .ok_or_else(|| Error::InvalidParameter("extra context_emb size overflow".into()))?;
            let mut tbl = randn_vec(len, emb_std, rng.next_u64());
            tbl[0..d].fill(0.0);
            extra_context_embs.push(tbl);
        }
        let w_eos = if predict_end {
            randn_vec(d, emb_std, rng.next_u64())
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
            .and_then(|v| v.checked_mul(d))
            .ok_or("user_emb size overflow")?;
        let ctx_len = self
            .n_contexts
            .checked_add(1)
            .and_then(|v| v.checked_mul(d))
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
                .and_then(|v| v.checked_mul(d))
                .ok_or("extra context emb size overflow")?;
            if buf.len() != expected {
                return Err(format!(
                    "Gru4RecModel extra_context_embs[{slot}] len {} != expected {expected}",
                    buf.len()
                ));
            }
        }
        for (label, buf) in [
            ("w_ir", &self.w_ir),
            ("w_iz", &self.w_iz),
            ("w_in", &self.w_in),
            ("w_hr", &self.w_hr),
            ("w_hz", &self.w_hz),
            ("w_hn", &self.w_hn),
        ] {
            if buf.len() != d2 {
                return Err(format!("Gru4RecModel {label} len {} != expected {d2}", buf.len()));
            }
        }
        for (label, buf) in [
            ("b_ir", &self.b_ir),
            ("b_iz", &self.b_iz),
            ("b_in", &self.b_in),
            ("b_hr", &self.b_hr),
            ("b_hz", &self.b_hz),
            ("b_hn", &self.b_hn),
        ] {
            if buf.len() != d {
                return Err(format!("Gru4RecModel {label} len {} != expected {d}", buf.len()));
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
            vec![(0, 0, context_matches.to_vec())]
        };
        self.warm_start_from_full(prev, item_matches, &[], user_matches, &slot_matches)
    }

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

        self.item_emb[0..SPECIAL_TOKENS * d].copy_from_slice(&prev.item_emb[0..SPECIAL_TOKENS * d]);
        self.user_emb[0..d].copy_from_slice(&prev.user_emb[0..d]);
        self.context_emb[0..d].copy_from_slice(&prev.context_emb[0..d]);

        if self.predict_end && prev.has_eos_head() {
            self.w_eos.copy_from_slice(&prev.w_eos);
            self.b_eos = prev.b_eos;
        }
        for &(ni, oi) in item_matches {
            if ni < self.n_items && oi < prev.n_items {
                let (dst, src) = ((ni + SPECIAL_TOKENS) * d, (oi + SPECIAL_TOKENS) * d);
                self.item_emb[dst..dst + d].copy_from_slice(&prev.item_emb[src..src + d]);
            }
        }
        for &(na, oa) in aux_matches {
            if na < self.n_aux_tokens && oa < prev.n_aux_tokens {
                let (dst, src) = (
                    (na + SPECIAL_TOKENS + self.n_items) * d,
                    (oa + SPECIAL_TOKENS + prev.n_items) * d,
                );
                self.item_emb[dst..dst + d].copy_from_slice(&prev.item_emb[src..src + d]);
            }
        }
        for &(nu, ou) in user_matches {
            if nu > 0 && nu <= self.n_users && ou > 0 && ou <= prev.n_users {
                self.user_emb[nu * d..(nu + 1) * d].copy_from_slice(&prev.user_emb[ou * d..(ou + 1) * d]);
            }
        }
        for (new_slot, old_slot, pairs) in context_slot_matches {
            let Some((new_lim, dst_tbl)) = self.context_table_mut(*new_slot) else {
                continue;
            };
            let Some((old_lim, src_tbl)) = prev.context_table(*old_slot) else {
                continue;
            };
            for &(nc, oc) in pairs {
                if nc > 0 && nc <= new_lim && oc > 0 && oc <= old_lim {
                    dst_tbl[nc * d..(nc + 1) * d].copy_from_slice(&src_tbl[oc * d..(oc + 1) * d]);
                }
            }
        }
        self.int8_weights = None;
        Ok(())
    }

    fn context_table(&self, slot: usize) -> Option<(usize, &[f32])> {
        if slot == 0 {
            Some((self.n_contexts, self.context_emb.as_slice()))
        } else {
            let idx = slot - 1;
            Some((
                *self.extra_n_contexts.get(idx)?,
                self.extra_context_embs.get(idx)?.as_slice(),
            ))
        }
    }

    fn context_table_mut(&mut self, slot: usize) -> Option<(usize, &mut [f32])> {
        if slot == 0 {
            Some((self.n_contexts, self.context_emb.as_mut_slice()))
        } else {
            let idx = slot - 1;
            Some((
                *self.extra_n_contexts.get(idx)?,
                self.extra_context_embs.get_mut(idx)?.as_mut_slice(),
            ))
        }
    }

    fn init_hidden_state(&self, user: usize, contexts: &[usize], out: &mut [f32]) {
        let d = self.factors;
        let uid = if user > 0 && user <= self.n_users { user } else { 0 };
        let c0 = contexts
            .first()
            .copied()
            .filter(|&c| c > 0 && c <= self.n_contexts)
            .unwrap_or(0);
        let u_row = &self.user_emb[uid * d..(uid + 1) * d];
        let c0_row = &self.context_emb[c0 * d..(c0 + 1) * d];
        for (dst, (&u, &c)) in out[..d].iter_mut().zip(u_row.iter().zip(c0_row)) {
            *dst = u + c;
        }
        for (slot, (&nk, tbl)) in self.extra_n_contexts.iter().zip(&self.extra_context_embs).enumerate() {
            let ck = contexts.get(slot + 1).copied().unwrap_or(0);
            if ck > 0 && ck <= nk {
                axpy(1.0, &tbl[ck * d..(ck + 1) * d], out);
            }
        }
    }

    pub(super) fn forward_cached(
        &self,
        tokens: &[usize],
        user_id: usize,
        ctx_ids: &[usize],
        cache: &mut GruForwardCache,
    ) {
        let d = self.factors;
        cache.resize(tokens.len(), d);
        self.init_hidden_state(user_id, ctx_ids, &mut cache.h_states[0..d]);

        for (t, &tok) in tokens.iter().enumerate() {
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let lo = t * d;
            let hi = (t + 1) * d;
            let (past, next_tail) = cache.h_states.split_at_mut(hi);
            let h_prev = &past[lo..hi];
            let h_next = &mut next_tail[0..d];
            let r_out = &mut cache.r_gates[lo..hi];
            let z_out = &mut cache.z_gates[lo..hi];
            let n_out = &mut cache.n_gates[lo..hi];
            let nh_out = &mut cache.pre_n_h[lo..hi];

            for j in 0..d {
                let row = j * d;
                let r = sigmoid(
                    dot(&self.w_ir[row..row + d], x)
                        + self.b_ir[j]
                        + dot(&self.w_hr[row..row + d], h_prev)
                        + self.b_hr[j],
                );
                let z = sigmoid(
                    dot(&self.w_iz[row..row + d], x)
                        + self.b_iz[j]
                        + dot(&self.w_hz[row..row + d], h_prev)
                        + self.b_hz[j],
                );
                let pre_h = dot(&self.w_hn[row..row + d], h_prev) + self.b_hn[j];
                let n = (dot(&self.w_in[row..row + d], x) + self.b_in[j] + r * pre_h).tanh();
                r_out[j] = r;
                z_out[j] = z;
                n_out[j] = n;
                nh_out[j] = pre_h;
                h_next[j] = (1.0 - z) * n + z * h_prev[j];
            }
        }
    }

    #[cfg(test)]
    pub(super) fn forward_cache(&self, tokens: &[usize], user_id: usize, ctx_ids: &[usize]) -> GruForwardCache {
        let mut cache = GruForwardCache::default();
        self.forward_cached(tokens, user_id, ctx_ids, &mut cache);
        cache
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bptt(
        &self,
        tokens: &[usize],
        user_id: usize,
        ctx_ids: &[usize],
        cache: &GruForwardCache,
        d_h: &mut [f32],
        d_h_prev: &mut [f32],
        d_x: &mut [f32],
        grads: &mut GruGradients,
        touched: &mut TouchedSets,
    ) {
        let d = self.factors;

        for t in (0..tokens.len()).rev() {
            let tok = tokens[t];
            touched.items.insert(tok);
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            let lo = t * d;
            let h_prev = &cache.h_states[lo..lo + d];
            let r = &cache.r_gates[lo..lo + d];
            let z = &cache.z_gates[lo..lo + d];
            let n = &cache.n_gates[lo..lo + d];
            let nh = &cache.pre_n_h[lo..lo + d];

            d_h_prev.fill(0.0);
            d_x.fill(0.0);

            for j in 0..d {
                let dh = d_h[j];
                d_h_prev[j] += dh * z[j];
                let d_az = dh * (h_prev[j] - n[j]) * z[j] * (1.0 - z[j]);
                let d_an = dh * (1.0 - z[j]) * (1.0 - n[j] * n[j]);
                let d_nh = d_an * r[j];
                let d_ar = d_an * nh[j] * r[j] * (1.0 - r[j]);

                grads.b_ir[j] += d_ar;
                grads.b_hr[j] += d_ar;
                grads.b_iz[j] += d_az;
                grads.b_hz[j] += d_az;
                grads.b_in[j] += d_an;
                grads.b_hn[j] += d_nh;

                let row = j * d;
                for i in 0..d {
                    let idx = row + i;
                    let xi = x[i];
                    let hi = h_prev[i];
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

            axpy(1.0, d_x, &mut grads.item_emb[tok * d..(tok + 1) * d]);
            d_h.copy_from_slice(d_h_prev);
        }

        if user_id > 0 && user_id <= self.n_users {
            touched.users.insert(user_id);
            axpy(1.0, d_h, &mut grads.user_emb[user_id * d..(user_id + 1) * d]);
        }
        let c0 = ctx_ids
            .first()
            .copied()
            .filter(|&c| c > 0 && c <= self.n_contexts)
            .unwrap_or(0);
        touched.contexts.insert(c0);
        axpy(1.0, d_h, &mut grads.context_emb[c0 * d..(c0 + 1) * d]);

        for (slot, &nk) in self.extra_n_contexts.iter().enumerate() {
            let ck = ctx_ids.get(slot + 1).copied().unwrap_or(0);
            if ck > 0 && ck <= nk {
                touched.extra[slot].insert(ck);
                axpy(1.0, d_h, &mut grads.extra_context_embs[slot][ck * d..(ck + 1) * d]);
            }
        }
    }

    fn run_fp32_final_hidden(&self, prefix: &[usize], user: usize, contexts: &[usize], h: &mut [f32], tmp: &mut [f32]) {
        let d = self.factors;
        self.init_hidden_state(user, contexts, h);
        let n_vocab = self.n_items + self.n_aux_tokens;
        let start = prefix.len().saturating_sub(self.max_seq);
        let steps = prefix.len() - start + 1;
        let (mut cur, mut nxt) = (h, tmp);

        for s in 0..steps {
            let tok = if s == 0 {
                BOS_TOKEN
            } else {
                let it = prefix[start + s - 1];
                if it < n_vocab { it + SPECIAL_TOKENS } else { UNK_TOKEN }
            };
            let x = &self.item_emb[tok * d..(tok + 1) * d];
            for j in 0..d {
                let row = j * d;
                let r = sigmoid(
                    dot(&self.w_ir[row..row + d], x) + self.b_ir[j] + dot(&self.w_hr[row..row + d], cur) + self.b_hr[j],
                );
                let z = sigmoid(
                    dot(&self.w_iz[row..row + d], x) + self.b_iz[j] + dot(&self.w_hz[row..row + d], cur) + self.b_hz[j],
                );
                let pre_h = dot(&self.w_hn[row..row + d], cur) + self.b_hn[j];
                let n = (dot(&self.w_in[row..row + d], x) + self.b_in[j] + r * pre_h).tanh();
                nxt[j] = (1.0 - z) * n + z * cur[j];
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        if steps % 2 == 1 {
            nxt.copy_from_slice(cur);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_int8_final_hidden(
        &self,
        q: &Gru4RecInt8Weights,
        prefix: &[usize],
        user: usize,
        contexts: &[usize],
        h: &mut [f32],
        tmp: &mut [f32],
        h_q: &mut [i8],
    ) {
        let d = self.factors;
        self.init_hidden_state(user, contexts, h);
        let n_vocab = self.n_items + self.n_aux_tokens;
        let start = prefix.len().saturating_sub(self.max_seq);
        let steps = prefix.len() - start + 1;
        let (mut cur, mut nxt) = (h, tmp);

        for s in 0..steps {
            let tok = if s == 0 {
                BOS_TOKEN
            } else {
                let it = prefix[start + s - 1];
                if it < n_vocab { it + SPECIAL_TOKENS } else { UNK_TOKEN }
            };
            let x_q = &q.item_emb.data[tok * d..(tok + 1) * d];
            let x_scale = q.item_emb.scales[tok];
            let h_scale = quantize_vec_i8(cur, h_q);

            for j in 0..d {
                let r = sigmoid(
                    q.w_ir.matvec_row_dot(j, x_q, x_scale)
                        + self.b_ir[j]
                        + q.w_hr.matvec_row_dot(j, h_q, h_scale)
                        + self.b_hr[j],
                );
                let z = sigmoid(
                    q.w_iz.matvec_row_dot(j, x_q, x_scale)
                        + self.b_iz[j]
                        + q.w_hz.matvec_row_dot(j, h_q, h_scale)
                        + self.b_hz[j],
                );
                let pre_h = q.w_hn.matvec_row_dot(j, h_q, h_scale) + self.b_hn[j];
                let n = (q.w_in.matvec_row_dot(j, x_q, x_scale) + self.b_in[j] + r * pre_h).tanh();
                nxt[j] = (1.0 - z) * n + z * cur[j];
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        if steps % 2 == 1 {
            nxt.copy_from_slice(cur);
        }
    }

    pub fn score_prefix(&self, prefix: &[usize], user: usize, context: usize) -> Vec<f32> {
        self.score_prefix_multi(prefix, user, &[context])
    }

    pub fn score_prefix_multi_into(&self, prefix: &[usize], user: usize, contexts: &[usize], out: &mut [f32]) {
        assert_eq!(out.len(), self.n_items, "score_prefix_multi_into: output len mismatch");
        let d = self.factors;
        thread_local! {
            static BUF: RefCell<(Vec<f32>, Vec<f32>, Vec<i8>)> =
                const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        BUF.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (h, tmp, h_q) = &mut *guard;
            h.resize(d, 0.0);
            tmp.resize(d, 0.0);
            if let Some(ref q) = self.int8_weights {
                h_q.resize(d, 0);
                self.run_int8_final_hidden(q, prefix, user, contexts, h, tmp, h_q);
                let h_scale = quantize_vec_i8(h, h_q);
                for (item, dst) in out.iter_mut().enumerate() {
                    *dst = q.item_emb.matvec_row_dot(item + SPECIAL_TOKENS, h_q, h_scale);
                }
            } else {
                self.run_fp32_final_hidden(prefix, user, contexts, h, tmp);
                for (item, dst) in out.iter_mut().enumerate() {
                    let off = (item + SPECIAL_TOKENS) * d;
                    *dst = dot(h, &self.item_emb[off..off + d]);
                }
            }
        });
    }

    pub fn score_prefix_multi(&self, prefix: &[usize], user: usize, contexts: &[usize]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_items];
        self.score_prefix_multi_into(prefix, user, contexts, &mut out);
        out
    }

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
        let seen: Option<AHashSet<usize>> =
            exclude_seen.then(|| prefix.iter().copied().filter(|&it| it < self.n_items).collect());

        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(self.n_items);
        for (item, &s) in scores.iter().enumerate() {
            if !s.is_finite() {
                continue;
            }
            if active_items.is_some_and(|act| !act.contains(&item)) {
                continue;
            }
            if seen.as_ref().is_some_and(|s_set| s_set.contains(&item)) {
                continue;
            }
            cands.push((item as i32, s));
        }
        if cands.len() > k {
            cands.select_nth_unstable_by(k - 1, cmp_score_desc);
            cands.truncate(k);
        }
        cands.sort_unstable_by(cmp_score_desc);
        cands.into_iter().map(|(id, s)| (id as usize, s)).collect()
    }

    pub fn recommend_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[usize]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let run = |i: usize| {
            let u = users.and_then(|us| us.get(i).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(i).copied()).unwrap_or(0);
            self.recommend_multi(&prefixes[i], u, &[c], k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        return (0..prefixes.len()).into_par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return (0..prefixes.len()).map(run).collect();
    }

    pub fn recommend_batch_multi(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[Vec<usize>]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let run = |i: usize| {
            let u = users.and_then(|us| us.get(i).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(i)).map(Vec::as_slice).unwrap_or(&[]);
            self.recommend_multi(&prefixes[i], u, c, k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        return (0..prefixes.len()).into_par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return (0..prefixes.len()).map(run).collect();
    }

    pub fn predict_end_probability(&self, prefix: &[usize], user: usize, contexts: &[usize]) -> f32 {
        if !self.has_eos_head() {
            return 0.0;
        }
        let d = self.factors;
        thread_local! {
            static BUF: RefCell<(Vec<f32>, Vec<f32>, Vec<i8>)> =
                const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        BUF.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (h, tmp, h_q) = &mut *guard;
            h.resize(d, 0.0);
            tmp.resize(d, 0.0);
            if let Some(ref q) = self.int8_weights {
                h_q.resize(d, 0);
                self.run_int8_final_hidden(q, prefix, user, contexts, h, tmp, h_q);
            } else {
                self.run_fp32_final_hidden(prefix, user, contexts, h, tmp);
            }
            sigmoid(dot(h, &self.w_eos) + self.b_eos)
        })
    }

    pub fn predict_end_probabilities_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[Vec<usize>]>,
    ) -> Vec<f32> {
        let run = |i: usize| {
            let u = users.and_then(|us| us.get(i).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(i)).map(Vec::as_slice).unwrap_or(&[]);
            self.predict_end_probability(&prefixes[i], u, c)
        };
        #[cfg(feature = "parallel")]
        return (0..prefixes.len()).into_par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return (0..prefixes.len()).map(run).collect();
    }

    pub fn quantize_int8(&mut self) {
        self.int8_weights = Some(Gru4RecInt8Weights::from_model(self));
    }

    pub fn with_quantized_int8(&self) -> Self {
        let mut copy = self.clone();
        copy.quantize_int8();
        copy
    }

    pub fn is_quantized_int8(&self) -> bool {
        self.int8_weights.is_some()
    }

    pub fn int8_weights(&self) -> Option<&Gru4RecInt8Weights> {
        self.int8_weights.as_ref()
    }

    pub fn has_eos_head(&self) -> bool {
        self.predict_end && self.w_eos.len() == self.factors
    }

    pub fn eos_weights(&self) -> Option<(&[f32], f32)> {
        self.has_eos_head().then_some((self.w_eos.as_slice(), self.b_eos))
    }

    pub fn n_items(&self) -> usize {
        self.n_items
    }

    pub fn n_aux_tokens(&self) -> usize {
        self.n_aux_tokens
    }

    pub fn n_users(&self) -> usize {
        self.n_users
    }

    pub fn n_contexts(&self) -> usize {
        self.n_contexts
    }

    pub fn predict_end(&self) -> bool {
        self.predict_end
    }

    pub fn extra_n_contexts(&self) -> &[usize] {
        &self.extra_n_contexts
    }

    pub fn n_context_slots(&self) -> usize {
        1 + self.extra_n_contexts.len()
    }

    pub fn context_slot_sizes(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(1 + self.extra_n_contexts.len());
        out.push(self.n_contexts);
        out.extend_from_slice(&self.extra_n_contexts);
        out
    }

    pub fn factors(&self) -> usize {
        self.factors
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn item_embeddings(&self) -> &[f32] {
        &self.item_emb
    }

    pub fn user_embeddings(&self) -> &[f32] {
        &self.user_emb
    }

    pub fn context_embeddings(&self) -> &[f32] {
        &self.context_emb
    }

    pub fn extra_context_embeddings(&self) -> &[Vec<f32>] {
        &self.extra_context_embs
    }

    pub fn context_slot_embeddings(&self, slot: usize) -> Option<&[f32]> {
        self.context_table(slot).map(|(_, tbl)| tbl)
    }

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
