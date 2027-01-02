use ahash::AHashSet;

use crate::data::Sequences;
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, random_factors_flat};
use crate::math::scoring::top_k_from_scores;
use crate::math::simd::dot;
use crate::progress::ProgressObserver;

const NEG_SAMPLE_LIMIT: usize = 16;

#[derive(Debug, Clone)]
pub struct Fpmc {
    pub factors: usize,
    pub max_time_steps: usize,
    pub learning_rate: f32,
    pub regularization: f32,
    pub iterations: usize,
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
    pub fn new(factors: usize) -> Self {
        Self {
            factors,
            ..Self::default()
        }
    }

    pub fn with_max_time_steps(mut self, max_time_steps: usize) -> Self {
        self.max_time_steps = max_time_steps;
        self
    }

    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn with_regularization(mut self, regularization: f32) -> Self {
        self.regularization = regularization;
        self
    }

    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, sequences: &Sequences) -> Result<FpmcModel> {
        self.fit_with_progress(sequences, None)
    }

    pub fn fit_with_progress(
        &self,
        sequences: &Sequences,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<FpmcModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be >= 1".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and >= 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
        }

        let n_users = sequences.n_users();
        let n_items = sequences.n_items();
        let k = self.factors;

        if let Some(&bad) = sequences.items().iter().find(|&&id| id < 0 || id as usize >= n_items) {
            return Err(Error::InvalidIndex(format!(
                "sequence item ID {bad} out of bounds for n_items={n_items}"
            )));
        }

        let max_time_steps = if sequences.timestamps().is_some() {
            self.max_time_steps
        } else {
            0
        };
        let u_cap = n_users
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("user factor matrix overflow".into()))?;
        let i_cap = n_items
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("item factor matrix overflow".into()))?;
        let t_cap = max_time_steps
            .checked_mul(k)
            .ok_or_else(|| Error::CapacityExceeded("time factor matrix overflow".into()))?;

        let mut vu = random_factors_flat(u_cap, self.seed);
        let mut viu = random_factors_flat(i_cap, self.seed.wrapping_add(1));
        let mut vil = random_factors_flat(i_cap, self.seed.wrapping_add(2));
        let mut vli = random_factors_flat(i_cap, self.seed.wrapping_add(3));
        let mut vtime = if max_time_steps > 0 {
            random_factors_flat(t_cap, self.seed.wrapping_add(4))
        } else {
            Vec::new()
        };

        let mut prefix_counts = Vec::with_capacity(n_users);
        let mut seen_by_user = Vec::with_capacity(n_users);
        let mut n_transitions = 0usize;
        for u in 0..n_users {
            let seq = sequences.user_items(u);
            n_transitions += seq.len().saturating_sub(1);
            prefix_counts.push(n_transitions);
            seen_by_user.push(seq.iter().map(|&id| id as usize).collect::<AHashSet<_>>());
        }

        if n_transitions == 0 || n_items < 2 || self.iterations == 0 {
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
        let mut snap = vec![0.0f32; 7 * k];

        for epoch in 0..self.iterations {
            for _ in 0..n_transitions {
                let draw = rng.next_usize(n_transitions);
                let u = prefix_counts.partition_point(|&c| c <= draw);
                let base = if u == 0 { 0 } else { prefix_counts[u - 1] };
                let pos = draw - base + 1;

                let seen = &seen_by_user[u];
                if seen.len() >= n_items {
                    continue;
                }
                let seq = sequences.user_items(u);
                let prev = seq[pos - 1] as usize;
                let pos_item = seq[pos] as usize;

                let Some(neg_item) = sample_unseen_item(&mut rng, seen, pos_item, n_items) else {
                    continue;
                };

                let bucket = (max_time_steps > 0)
                    .then(|| {
                        sequences.user_timestamps(u).map(|ts| {
                            let dt = (ts[pos] - ts[pos - 1]).max(0);
                            ((dt as f64 / 86_400.0).floor() as usize).min(max_time_steps - 1)
                        })
                    })
                    .flatten();

                // Pack snapshots into one flat scratch buffer: [u, iu, ju, il, jl, li, t].
                snap[0..k].copy_from_slice(&vu[u * k..(u + 1) * k]);
                snap[k..2 * k].copy_from_slice(&viu[pos_item * k..(pos_item + 1) * k]);
                snap[2 * k..3 * k].copy_from_slice(&viu[neg_item * k..(neg_item + 1) * k]);
                snap[3 * k..4 * k].copy_from_slice(&vil[pos_item * k..(pos_item + 1) * k]);
                snap[4 * k..5 * k].copy_from_slice(&vil[neg_item * k..(neg_item + 1) * k]);
                snap[5 * k..6 * k].copy_from_slice(&vli[prev * k..(prev + 1) * k]);

                let mut diff = (dot(&snap[0..k], &snap[k..2 * k]) - dot(&snap[0..k], &snap[2 * k..3 * k]))
                    + (dot(&snap[3 * k..4 * k], &snap[5 * k..6 * k]) - dot(&snap[4 * k..5 * k], &snap[5 * k..6 * k]));

                if let Some(tb) = bucket {
                    snap[6 * k..7 * k].copy_from_slice(&vtime[tb * k..(tb + 1) * k]);
                    diff +=
                        dot(&snap[3 * k..4 * k], &snap[6 * k..7 * k]) - dot(&snap[4 * k..5 * k], &snap[6 * k..7 * k]);
                }

                let grad = 1.0 - sigmoid(diff);
                let (uo, io, jo, lo) = (u * k, pos_item * k, neg_item * k, prev * k);

                for f in 0..k {
                    let wu = snap[f];
                    let wiu = snap[k + f];
                    let wju = snap[2 * k + f];
                    let wil = snap[3 * k + f];
                    let wjl = snap[4 * k + f];
                    let wli = snap[5 * k + f];

                    vu[uo + f] = wu + lr * (grad * (wiu - wju) - reg * wu);
                    viu[io + f] = wiu + lr * (grad * wu - reg * wiu);
                    viu[jo + f] = wju + lr * (-grad * wu - reg * wju);

                    let markov_ctx = if let Some(tb) = bucket {
                        let wt = snap[6 * k + f];
                        vtime[tb * k + f] = wt + lr * (grad * (wil - wjl) - reg * wt);
                        wli + wt
                    } else {
                        wli
                    };

                    vli[lo + f] = wli + lr * (grad * (wil - wjl) - reg * wli);
                    vil[io + f] = wil + lr * (grad * markov_ctx - reg * wil);
                    vil[jo + f] = wjl + lr * (-grad * markov_ctx - reg * wjl);
                }
            }

            if let Some(obs) = progress {
                obs.on_step(
                    epoch + 1,
                    self.iterations,
                    &format!("FPMC epoch {}/{}", epoch + 1, self.iterations),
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

#[inline]
fn sample_unseen_item(rng: &mut XorShift64, seen: &AHashSet<usize>, pos: usize, n_items: usize) -> Option<usize> {
    for _ in 0..NEG_SAMPLE_LIMIT {
        let cand = rng.next_usize(n_items);
        if cand != pos && !seen.contains(&cand) {
            return Some(cand);
        }
    }
    None
}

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
    #[inline]
    pub fn n_users(&self) -> usize {
        self.n_users
    }

    #[inline]
    pub fn n_items(&self) -> usize {
        self.n_items
    }

    #[inline]
    pub fn factors(&self) -> usize {
        self.factors
    }

    #[inline]
    pub fn max_time_steps(&self) -> usize {
        self.max_time_steps
    }

    #[inline]
    pub fn user_factors(&self) -> &[f32] {
        &self.vu
    }

    #[inline]
    pub fn item_user_factors(&self) -> &[f32] {
        &self.viu
    }

    #[inline]
    pub fn item_next_factors(&self) -> &[f32] {
        &self.vil
    }

    #[inline]
    pub fn item_prev_factors(&self) -> &[f32] {
        &self.vli
    }

    #[inline]
    pub fn time_factors(&self) -> Option<&[f32]> {
        (!self.vtime.is_empty()).then_some(self.vtime.as_slice())
    }

    fn time_slice(&self, elapsed_days: Option<usize>) -> Option<&[f32]> {
        if self.max_time_steps == 0 {
            return None;
        }
        let bucket = elapsed_days?.min(self.max_time_steps - 1);
        Some(&self.vtime[bucket * self.factors..(bucket + 1) * self.factors])
    }

    fn check_user_and_last(&self, user: usize, last_item: usize) -> Result<()> {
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
        Ok(())
    }

    pub fn predict_score(
        &self,
        user: usize,
        last_item: usize,
        target_item: usize,
        elapsed_days: Option<usize>,
    ) -> Result<f32> {
        self.check_user_and_last(user, last_item)?;
        if target_item >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "target_item {target_item} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        let u_row = &self.vu[user * k..(user + 1) * k];
        let iu_row = &self.viu[target_item * k..(target_item + 1) * k];
        let il_row = &self.vil[target_item * k..(target_item + 1) * k];
        let li_row = &self.vli[last_item * k..(last_item + 1) * k];
        let mut s = dot(u_row, iu_row) + dot(il_row, li_row);
        if let Some(t_row) = self.time_slice(elapsed_days) {
            s += dot(il_row, t_row);
        }
        Ok(s)
    }

    pub fn predict_user(&self, user: usize, last_item: usize, elapsed_days: Option<usize>) -> Result<Vec<f32>> {
        self.check_user_and_last(user, last_item)?;
        let k = self.factors;
        let u_row = &self.vu[user * k..(user + 1) * k];
        let li_row = &self.vli[last_item * k..(last_item + 1) * k];
        let t_row = self.time_slice(elapsed_days);

        let mut scores = Vec::with_capacity(self.n_items);
        for item in 0..self.n_items {
            let iu_row = &self.viu[item * k..(item + 1) * k];
            let il_row = &self.vil[item * k..(item + 1) * k];
            let mut s = dot(u_row, iu_row) + dot(il_row, li_row);
            if let Some(tv) = t_row {
                s += dot(il_row, tv);
            }
            scores.push(s);
        }
        Ok(scores)
    }

    pub fn recommend_items(
        &self,
        user: usize,
        last_item: usize,
        k: usize,
        exclude_seen: Option<&[i32]>,
        elapsed_days: Option<usize>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let scores = self.predict_user(user, last_item, elapsed_days)?;
        Ok(top_k_from_scores(&scores, k, exclude_seen))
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
        let model = Fpmc::new(8).with_iterations(10).with_seed(7).fit(&seqs).expect("fit");
        let seen = seqs.user_items(0);
        let (ids, scores) = model.recommend_items(0, 3, 3, Some(seen), None).expect("recommend");
        assert!(!ids.is_empty());
        assert_eq!(ids.len(), scores.len());
        assert!(scores.iter().all(|s| s.is_finite()));
        for &id in &ids {
            assert!(!seen.contains(&id), "seen item {id} leaked into recs");
        }
    }

    #[test]
    fn handles_timestamps_and_zero_transitions() {
        let empty = Sequences::new(vec![0, 0, 1], vec![0], Some(vec![10]), 2, 3).expect("valid short seqs");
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
