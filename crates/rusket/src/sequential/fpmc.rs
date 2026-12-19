//! Factorized Personalized Markov Chains (FPMC) sequential recommender.
//!
//! Combines a matrix factorization term (`V_{U,I} · V_{I,U}`) with a first-order
//! Markov chain term (`V_{I,L} · V_{L,I}`) and optional elapsed-time bucket
//! embeddings (`V_{time}`). Trained with BPR loss using safe, deterministic,
//! transition-proportional SGD.

use ahash::AHashSet;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, random_factors_flat};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd::dot;
use crate::progress::ProgressObserver;

/// Maximum negative-sampling retries before skipping a transition.
const MAX_NEG_TRIES: usize = 16;

/// Configuration and trainer for Factorized Personalized Markov Chains (FPMC).
#[derive(Debug, Clone)]
pub struct Fpmc {
    /// Number of latent factors per embedding table.
    pub factors: usize,
    /// Number of daily elapsed-time buckets (`0` disables time embeddings).
    pub max_time_steps: usize,
    /// SGD learning rate.
    pub learning_rate: f32,
    /// L2 regularization coefficient.
    pub regularization: f32,
    /// Number of training epochs.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for Fpmc {
    fn default() -> Self {
        Self {
            factors: 32,
            max_time_steps: 0,
            learning_rate: 0.05,
            regularization: 0.001,
            iterations: 20,
            seed: 42,
        }
    }
}

impl Fpmc {
    /// Create a new [`Fpmc`] configuration with the given latent dimensionality.
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    /// Set the number of daily elapsed-time buckets (`0` disables time factors).
    pub fn with_max_time_steps(mut self, max_time_steps: usize) -> Self {
        self.max_time_steps = max_time_steps;
        self
    }

    /// Set the SGD learning rate.
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the L2 regularization coefficient.
    pub fn with_regularization(mut self, regularization: f32) -> Self {
        self.regularization = regularization;
        self
    }

    /// Set the number of training epochs.
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fit an [`FpmcModel`] on validated user interaction sequences.
    pub fn fit(&self, sequences: &Sequences) -> Result<FpmcModel> {
        self.fit_with_progress(sequences, None)
    }

    /// Fit an [`FpmcModel`] with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        sequences: &Sequences,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<FpmcModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be >= 1".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(Error::InvalidParameter(
                "learning_rate must be finite and >= 0".into(),
            ));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter(
                "regularization must be finite and >= 0".into(),
            ));
        }

        let n_users = sequences.n_users();
        let n_items = sequences.n_items();
        let k = self.factors;

        // Re-verify item bounds defensively in case invariants are ever altered.
        for &item in sequences.items() {
            if item < 0 || (item as usize) >= n_items {
                return Err(Error::InvalidIndex(format!(
                    "sequence item ID {item} out of bounds for n_items={n_items}"
                )));
            }
        }

        let use_time = self.max_time_steps > 0 && sequences.timestamps().is_some();
        let max_time_steps = if use_time { self.max_time_steps } else { 0 };

        let vu_len = n_users
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("vu size overflow".into()))?;
        let vi_len = n_items
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("item factor size overflow".into()))?;
        let vt_len = max_time_steps
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("vtime size overflow".into()))?;

        let mut vu = random_factors_flat(vu_len, self.seed);
        let mut viu = random_factors_flat(vi_len, self.seed.wrapping_add(1));
        let mut vil = random_factors_flat(vi_len, self.seed.wrapping_add(2));
        let mut vli = random_factors_flat(vi_len, self.seed.wrapping_add(3));
        let mut vtime = if use_time {
            random_factors_flat(vt_len, self.seed.wrapping_add(4))
        } else {
            Vec::new()
        };

        // Build cumulative transition counts so every transition (u, pos) is sampled uniformly.
        let mut cum_transitions: Vec<usize> = Vec::with_capacity(n_users);
        let mut user_seen: Vec<AHashSet<usize>> = Vec::with_capacity(n_users);
        let mut total_transitions = 0_usize;

        for u in 0..n_users {
            let seq = sequences.user_items(u);
            let n_trans = seq.len().saturating_sub(1);
            total_transitions += n_trans;
            cum_transitions.push(total_transitions);
            let seen: AHashSet<usize> = seq.iter().map(|&id| id as usize).collect();
            user_seen.push(seen);
        }

        if total_transitions == 0 || n_items < 2 || self.iterations == 0 {
            return Ok(FpmcModel {
                n_users,
                n_items,
                factors: k,
                max_time_steps,
                vu,
                viu,
                vil,
                vli,
                vtime,
            });
        }

        let lr = self.learning_rate;
        let reg = self.regularization;
        let mut rng = XorShift64::new(self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));

        // Reusable scratch buffers to compute updates cleanly without aliasing `&mut` slices.
        let mut w_u_buf = vec![0.0_f32; k];
        let mut w_iu_buf = vec![0.0_f32; k];
        let mut w_ju_buf = vec![0.0_f32; k];
        let mut w_il_buf = vec![0.0_f32; k];
        let mut w_jl_buf = vec![0.0_f32; k];
        let mut w_li_buf = vec![0.0_f32; k];
        let mut w_t_buf = vec![0.0_f32; k];

        for iter in 0..self.iterations {
            for _ in 0..total_transitions {
                let global_idx = rng.next_usize(total_transitions);
                let u = cum_transitions.partition_point(|&c| c <= global_idx);
                let prev_cum = if u == 0 { 0 } else { cum_transitions[u - 1] };
                let pos = (global_idx - prev_cum) + 1;

                let seq = sequences.user_items(u);
                let l = seq[pos - 1] as usize;
                let i = seq[pos] as usize;

                // Sample negative item j not seen by user u (and guaranteed j != i).
                let seen = &user_seen[u];
                if seen.len() >= n_items {
                    continue;
                }
                let mut j = None;
                for _ in 0..MAX_NEG_TRIES {
                    let cand = rng.next_usize(n_items);
                    if cand != i && !seen.contains(&cand) {
                        j = Some(cand);
                        break;
                    }
                }
                let Some(j) = j else {
                    continue;
                };

                let t_bucket = if use_time {
                    if let Some(ts) = sequences.user_timestamps(u) {
                        let time_diff = (ts[pos] - ts[pos - 1]).max(0);
                        let days_diff = (time_diff as f64 / 86_400.0).floor() as usize;
                        Some(days_diff.min(max_time_steps - 1))
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Snapshot factor rows into scratch buffers (zero aliasing, zero unsafe).
                w_u_buf.copy_from_slice(&vu[u * k..(u + 1) * k]);
                w_iu_buf.copy_from_slice(&viu[i * k..(i + 1) * k]);
                w_ju_buf.copy_from_slice(&viu[j * k..(j + 1) * k]);
                w_il_buf.copy_from_slice(&vil[i * k..(i + 1) * k]);
                w_jl_buf.copy_from_slice(&vil[j * k..(j + 1) * k]);
                w_li_buf.copy_from_slice(&vli[l * k..(l + 1) * k]);

                let mut p_i = dot(&w_u_buf, &w_iu_buf) + dot(&w_il_buf, &w_li_buf);
                let mut p_j = dot(&w_u_buf, &w_ju_buf) + dot(&w_jl_buf, &w_li_buf);

                if let Some(tb) = t_bucket {
                    w_t_buf.copy_from_slice(&vtime[tb * k..(tb + 1) * k]);
                    p_i += dot(&w_il_buf, &w_t_buf);
                    p_j += dot(&w_jl_buf, &w_t_buf);
                }

                let deriv = 1.0 - sigmoid(p_i - p_j);

                let u_off = u * k;
                let i_off = i * k;
                let j_off = j * k;
                let l_off = l * k;

                for f in 0..k {
                    let wu = w_u_buf[f];
                    let wiu = w_iu_buf[f];
                    let wju = w_ju_buf[f];
                    let wil = w_il_buf[f];
                    let wjl = w_jl_buf[f];
                    let wli = w_li_buf[f];

                    vu[u_off + f] = wu + lr * (deriv * (wiu - wju) - reg * wu);
                    viu[i_off + f] = wiu + lr * (deriv * wu - reg * wiu);
                    viu[j_off + f] = wju + lr * (deriv * (-wu) - reg * wju);

                    let wli_eff = if let Some(tb) = t_bucket {
                        let wt = w_t_buf[f];
                        vtime[tb * k + f] = wt + lr * (deriv * (wil - wjl) - reg * wt);
                        wli + wt
                    } else {
                        wli
                    };

                    vli[l_off + f] = wli + lr * (deriv * (wil - wjl) - reg * wli);
                    vil[i_off + f] = wil + lr * (deriv * wli_eff - reg * wil);
                    vil[j_off + f] = wjl + lr * (deriv * (-wli_eff) - reg * wjl);
                }
            }

            if let Some(obs) = progress {
                obs.on_step(
                    iter + 1,
                    self.iterations,
                    &format!("FPMC epoch {}/{}", iter + 1, self.iterations),
                );
            }
        }

        Ok(FpmcModel {
            n_users,
            n_items,
            factors: k,
            max_time_steps,
            vu,
            viu,
            vil,
            vli,
            vtime,
        })
    }
}

/// Fitted FPMC model parameters.
#[derive(Debug, Clone)]
pub struct FpmcModel {
    n_users: usize,
    n_items: usize,
    factors: usize,
    max_time_steps: usize,
    vu: Vec<f32>,
    viu: Vec<f32>,
    vil: Vec<f32>,
    vli: Vec<f32>,
    vtime: Vec<f32>,
}

impl FpmcModel {
    /// Number of users in the fitted model.
    #[inline]
    pub fn n_users(&self) -> usize {
        self.n_users
    }

    /// Number of items in the fitted model.
    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    /// Latent factor dimensionality.
    #[inline]
    pub fn factors(&self) -> usize {
        self.factors
    }

    /// Number of daily elapsed-time buckets (`0` when disabled).
    #[inline]
    pub fn max_time_steps(&self) -> usize {
        self.max_time_steps
    }

    /// Flat user-factor matrix of shape `(n_users, factors)`.
    #[inline]
    pub fn user_factors(&self) -> &[f32] {
        &self.vu
    }

    /// Flat item-for-user factor matrix of shape `(n_items, factors)`.
    #[inline]
    pub fn item_user_factors(&self) -> &[f32] {
        &self.viu
    }

    /// Flat item-next factor matrix of shape `(n_items, factors)`.
    #[inline]
    pub fn item_next_factors(&self) -> &[f32] {
        &self.vil
    }

    /// Flat item-previous factor matrix of shape `(n_items, factors)`.
    #[inline]
    pub fn item_prev_factors(&self) -> &[f32] {
        &self.vli
    }

    /// Flat elapsed-time factor matrix of shape `(max_time_steps, factors)` if enabled.
    #[inline]
    pub fn time_factors(&self) -> Option<&[f32]> {
        if self.vtime.is_empty() {
            None
        } else {
            Some(&self.vtime)
        }
    }

    /// Predict the FPMC affinity score for `(user, last_item) -> target_item`.
    pub fn predict_score(
        &self,
        user: usize,
        last_item: usize,
        target_item: usize,
        elapsed_days: Option<usize>,
    ) -> Result<f32> {
        if user >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user {user} out of bounds for n_users={}",
                self.n_users
            )));
        }
        if last_item >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "last_item {last_item} out of bounds for n_items={}",
                self.n_items
            )));
        }
        if target_item >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "target_item {target_item} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let u_vec = &self.vu[user * k..(user + 1) * k];
        let iu_vec = &self.viu[target_item * k..(target_item + 1) * k];
        let il_vec = &self.vil[target_item * k..(target_item + 1) * k];
        let li_vec = &self.vli[last_item * k..(last_item + 1) * k];

        let mut score = dot(u_vec, iu_vec) + dot(il_vec, li_vec);
        if self.max_time_steps > 0
            && let Some(days) = elapsed_days
        {
            let tb = days.min(self.max_time_steps - 1);
            let t_vec = &self.vtime[tb * k..(tb + 1) * k];
            score += dot(il_vec, t_vec);
        }
        Ok(score)
    }

    /// Score every catalog item for `(user, last_item)` with optional `elapsed_days`.
    pub fn predict_user(
        &self,
        user: usize,
        last_item: usize,
        elapsed_days: Option<usize>,
    ) -> Result<Vec<f32>> {
        if user >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user {user} out of bounds for n_users={}",
                self.n_users
            )));
        }
        if last_item >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "last_item {last_item} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let u_vec = &self.vu[user * k..(user + 1) * k];
        let li_vec = &self.vli[last_item * k..(last_item + 1) * k];

        let t_vec = if self.max_time_steps > 0 {
            elapsed_days.map(|days| {
                let tb = days.min(self.max_time_steps - 1);
                &self.vtime[tb * k..(tb + 1) * k]
            })
        } else {
            None
        };

        let mut scores = Vec::with_capacity(self.n_items);
        for item in 0..self.n_items {
            let iu_vec = &self.viu[item * k..(item + 1) * k];
            let il_vec = &self.vil[item * k..(item + 1) * k];
            let mut s = dot(u_vec, iu_vec) + dot(il_vec, li_vec);
            if let Some(tv) = t_vec {
                s += dot(il_vec, tv);
            }
            scores.push(s);
        }
        Ok(scores)
    }

    /// Return the top-`k` recommended item IDs and finite scores for `(user, last_item)`.
    ///
    /// Pass `exclude_seen` to omit items already interacted with by the user.
    pub fn recommend_items(
        &self,
        user: usize,
        last_item: usize,
        k: usize,
        exclude_seen: Option<&[i32]>,
        elapsed_days: Option<usize>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let scores = self.predict_user(user, last_item, elapsed_days)?;
        let mut excl_buf;
        let excl_sorted = match exclude_seen {
            Some(raw) if raw.windows(2).all(|w| w[0] <= w[1]) => Some(raw),
            Some(raw) => {
                excl_buf = raw.to_vec();
                excl_buf.sort_unstable();
                Some(excl_buf.as_slice())
            }
            None => None,
        };
        Ok(top_k_from_scores(&scores, k, excl_sorted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sequences() -> Sequences {
        let indptr = vec![0, 4, 8, 12];
        let items = vec![0, 1, 2, 3, 1, 2, 3, 4, 0, 2, 4, 5];
        Sequences::new(indptr, items, None, 3, 6).expect("valid sample sequences")
    }

    #[test]
    fn rejects_negative_item_ids() {
        let err = Sequences::new(vec![0, 2], vec![0, -1], None, 1, 5).unwrap_err();
        assert!(matches!(err, Error::InvalidIndex(_)));
    }

    #[test]
    fn deterministic_seeded_training() {
        let seqs = sample_sequences();
        let cfg = Fpmc::new(8).with_iterations(5).with_seed(123);
        let m1 = cfg.fit(&seqs).expect("fit 1");
        let m2 = cfg.fit(&seqs).expect("fit 2");
        assert_eq!(m1.user_factors(), m2.user_factors());
        assert_eq!(m1.item_user_factors(), m2.item_user_factors());
        assert_eq!(m1.item_next_factors(), m2.item_next_factors());
        assert_eq!(m1.item_prev_factors(), m2.item_prev_factors());
    }

    #[test]
    fn recommends_non_empty_finite_and_excludes_seen() {
        let seqs = sample_sequences();
        let model = Fpmc::new(8)
            .with_iterations(10)
            .with_seed(7)
            .fit(&seqs)
            .expect("fit");
        let seen = seqs.user_items(0);
        let (ids, scores) = model
            .recommend_items(0, 3, 3, Some(seen), None)
            .expect("recommend");
        assert!(!ids.is_empty());
        assert_eq!(ids.len(), scores.len());
        assert!(scores.iter().all(|s| s.is_finite()));
        for &id in &ids {
            assert!(!seen.contains(&id), "seen item {id} leaked into recs");
        }
    }

    #[test]
    fn handles_timestamps_and_zero_transitions() {
        let empty = Sequences::new(vec![0, 0, 1], vec![0], Some(vec![10]), 2, 3)
            .expect("valid short seqs");
        let model = Fpmc::new(4)
            .with_max_time_steps(5)
            .with_iterations(3)
            .fit(&empty)
            .expect("fit");
        assert_eq!(model.max_time_steps(), 5);
        let scores = model.predict_user(1, 0, Some(2)).expect("predict");
        assert_eq!(scores.len(), 3);
        assert!(scores.iter().all(|s| s.is_finite()));
    }
}
