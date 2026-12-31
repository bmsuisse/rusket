//! Pure-Rust multi-order transition next-item predictor with cold-start profiles.
//!
//! Combines:
//! - Distance-decayed Markov transitions over the latest `window` items (`1 / distance^decay`).
//! - Optional position-specific first-item anchor transitions `(position, first_item) -> next`.
//! - Recurring item & user group eligibility filtering (`min_item_groups`, `min_user_groups`).
//! - Context, global start, and popularity priors with deterministic tie-breaking.
//! - Hierarchical recency-decayed cold-start backoff profiles (`2^(-(cutoff - ts) / half_life)`)
//!   plus Reciprocal-Rank Fusion (RRF) secondary context boosts for empty prefixes (`[]`).
//! - Active-catalog filtering at inference time.
//! - Empirical sequence termination estimator (`predict_end_probability`) from length and
//!   last-item hazard tables.
//!
//! Zero `unsafe` code; optional Rayon parallelism.

use std::cmp::Ordering;

use ahash::{AHashMap, AHashSet};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};

#[cfg(feature = "serde")]
mod serde_amap {
    use ahash::AHashMap;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::hash::Hash;

    pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize,
        V: Serialize,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let entries: Vec<(K, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

#[cfg(feature = "serde")]
mod serde_opt_aset {
    use ahash::AHashSet;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::hash::Hash;

    pub fn serialize<S, T>(opt: &Option<AHashSet<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        let vec_opt: Option<Vec<&T>> = opt.as_ref().map(|s| s.iter().collect());
        vec_opt.serialize(serializer)
    }

    pub fn deserialize<'de, D, T>(deserializer: D) -> Result<Option<AHashSet<T>>, D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de> + Eq + Hash,
    {
        let vec_opt: Option<Vec<T>> = Option::deserialize(deserializer)?;
        Ok(vec_opt.map(|v| v.into_iter().collect()))
    }
}

#[cfg(feature = "serde")]
mod serde_nested_amap {
    use ahash::AHashMap;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::hash::Hash;

    pub fn serialize<S, K, K2, V>(map: &AHashMap<K, AHashMap<K2, V>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize,
        K2: Serialize,
        V: Serialize,
    {
        let entries: Vec<(&K, Vec<(&K2, &V)>)> = map.iter().map(|(k, inner)| (k, inner.iter().collect())).collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D, K, K2, V>(deserializer: D) -> Result<AHashMap<K, AHashMap<K2, V>>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        K2: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let entries: Vec<(K, Vec<(K2, V)>)> = Vec::deserialize(deserializer)?;
        Ok(entries
            .into_iter()
            .map(|(k, inner)| (k, inner.into_iter().collect()))
            .collect())
    }
}

/// A single recency-decayed cold-start backoff tier.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColdStartTier {
    /// Minimum number of training observations required for a key to be retained.
    pub min_count: usize,
    /// Map from composite key string to ranked top-K item IDs.
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    pub rankings: AHashMap<String, Vec<usize>>,
}

/// A secondary cold-start profile blended via Reciprocal-Rank Fusion (RRF).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoostProfile {
    /// RRF blend weight added as `weight / rank`.
    pub weight: f32,
    /// Minimum number of training observations required for a key to be retained.
    pub min_count: usize,
    /// Map from key string to ranked top-K item IDs.
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    pub rankings: AHashMap<String, Vec<usize>>,
}

/// Configuration and trainer for [`NextItemTransitionModel`].
#[derive(Debug, Clone)]
pub struct NextItemTransition {
    /// Look-back window length for Markov transitions (default `4`).
    pub window: usize,
    /// Distance decay exponent `p` in `1 / distance^p` (default `1.0`).
    pub distance_decay: f32,
    /// Weight for `(position, first_item) -> next` anchor transitions (default `0.0`).
    pub first_item_weight: f32,
    /// Number of positions after position 0 where first-item anchors apply (default `3`).
    pub anchor_positions: usize,
    /// Weight on user start-item distribution prior (default `0.50`).
    pub user_weight: f32,
    /// Weight on context start-item distribution prior (default `0.20`).
    pub context_weight: f32,
    /// Weight on global start-item distribution prior (default `0.05`).
    pub start_weight: f32,
    /// Weight on global item popularity prior (default `0.01`).
    pub popularity_weight: f32,
    /// Minimum distinct groups an item must appear in to be eligible (default `1`).
    pub min_item_groups: usize,
    /// Minimum distinct groups a user must appear in to be eligible (default `1`).
    pub min_user_groups: usize,
    /// Recency half-life for cold-start profile decay in the same units as timestamps (default `90.0`).
    pub recency_half_life: f64,
    /// Maximum items stored per cold-start profile key and per context prior cache (default `20`).
    pub profile_top_k: usize,
}

impl Default for NextItemTransition {
    fn default() -> Self {
        Self {
            window: 4,
            distance_decay: 1.0,
            first_item_weight: 0.0,
            anchor_positions: 3,
            user_weight: 0.50,
            context_weight: 0.20,
            start_weight: 0.05,
            popularity_weight: 0.01,
            min_item_groups: 1,
            min_user_groups: 1,
            recency_half_life: 90.0,
            profile_top_k: 20,
        }
    }
}

impl NextItemTransition {
    /// Create a new [`NextItemTransition`] trainer with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the look-back transition window.
    pub fn with_window(mut self, window: usize) -> Self {
        self.window = window.max(1);
        self
    }

    /// Set the distance decay exponent `p` in `1 / distance^p`.
    pub fn with_distance_decay(mut self, decay: f32) -> Self {
        self.distance_decay = decay;
        self
    }

    /// Set the first-item anchor transition weight.
    pub fn with_first_item_weight(mut self, weight: f32) -> Self {
        self.first_item_weight = weight;
        self
    }

    /// Set the number of follow-up positions covered by first-item anchors.
    pub fn with_anchor_positions(mut self, positions: usize) -> Self {
        self.anchor_positions = positions;
        self
    }

    /// Set the user start-item prior weight.
    pub fn with_user_weight(mut self, weight: f32) -> Self {
        self.user_weight = weight;
        self
    }

    /// Set the context start-item prior weight.
    pub fn with_context_weight(mut self, weight: f32) -> Self {
        self.context_weight = weight;
        self
    }

    /// Set the global start-item prior weight.
    pub fn with_start_weight(mut self, weight: f32) -> Self {
        self.start_weight = weight;
        self
    }

    /// Set the global popularity prior weight.
    pub fn with_popularity_weight(mut self, weight: f32) -> Self {
        self.popularity_weight = weight;
        self
    }

    /// Set the minimum distinct groups required for an item to be eligible.
    pub fn with_min_item_groups(mut self, min_groups: usize) -> Self {
        self.min_item_groups = min_groups.max(1);
        self
    }

    /// Set the minimum distinct groups required for a user to be eligible.
    pub fn with_min_user_groups(mut self, min_groups: usize) -> Self {
        self.min_user_groups = min_groups.max(1);
        self
    }

    /// Set the recency decay half-life (same units as `timestamps`, e.g. days).
    pub fn with_recency_half_life(mut self, half_life: f64) -> Self {
        self.recency_half_life = half_life;
        self
    }

    /// Set the maximum number of items cached per cold-start profile key.
    pub fn with_profile_top_k(mut self, top_k: usize) -> Self {
        self.profile_top_k = top_k.max(1);
        self
    }

    /// Fit a [`NextItemTransitionModel`] from 0-based item sequences and optional metadata.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn fit(
        &self,
        sequences: &[Vec<usize>],
        n_items: usize,
        users: Option<&[usize]>,
        contexts: Option<&[usize]>,
        groups: Option<&[usize]>,
        timestamps: Option<&[f64]>,
        profile_tiers: Option<&[(usize, Vec<Option<String>>)]>,
        boost_profiles: Option<&[(f32, usize, Vec<Option<String>>)]>,
        active_items: Option<&AHashSet<usize>>,
    ) -> Result<NextItemTransitionModel> {
        if self.window == 0 {
            return Err(Error::InvalidParameter("window must be > 0".into()));
        }
        if let Some(u) = users
            && u.len() != sequences.len()
        {
            return Err(Error::InvalidShape("users length must match sequences length".into()));
        }
        if let Some(c) = contexts
            && c.len() != sequences.len()
        {
            return Err(Error::InvalidShape(
                "contexts length must match sequences length".into(),
            ));
        }
        if let Some(g) = groups
            && g.len() != sequences.len()
        {
            return Err(Error::InvalidShape("groups length must match sequences length".into()));
        }
        if let Some(ts) = timestamps
            && ts.len() != sequences.len()
        {
            return Err(Error::InvalidShape(
                "timestamps length must match sequences length".into(),
            ));
        }

        // Determine eligible items based on min_item_groups.
        let mut item_groups: AHashMap<usize, AHashSet<usize>> = AHashMap::new();
        for (s_idx, seq) in sequences.iter().enumerate() {
            let gid = groups.and_then(|g| g.get(s_idx).copied()).unwrap_or(s_idx);
            for &it in seq {
                if it < n_items {
                    item_groups.entry(it).or_default().insert(gid);
                }
            }
        }
        let eligible_set: AHashSet<usize> = item_groups
            .into_iter()
            .filter_map(|(it, gs)| (gs.len() >= self.min_item_groups).then_some(it))
            .collect();
        let mut eligible_items: Vec<usize> = eligible_set.iter().copied().collect();
        eligible_items.sort_unstable();

        // Determine eligible users based on min_user_groups.
        let mut user_groups: AHashMap<usize, AHashSet<usize>> = AHashMap::new();
        if let Some(us) = users {
            for (s_idx, &u) in us.iter().enumerate() {
                if u > 0 {
                    let gid = groups.and_then(|g| g.get(s_idx).copied()).unwrap_or(s_idx);
                    user_groups.entry(u).or_default().insert(gid);
                }
            }
        }
        let eligible_users: AHashSet<usize> = user_groups
            .into_iter()
            .filter_map(|(u, gs)| (gs.len() >= self.min_user_groups).then_some(u))
            .collect();

        let mut starts: AHashMap<usize, f32> = AHashMap::new();
        let mut context_starts: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut user_starts: AHashMap<(usize, usize), AHashMap<usize, f32>> = AHashMap::new();
        let mut popularity: AHashMap<usize, f32> = AHashMap::new();
        let mut trans_raw: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut first_raw: AHashMap<(usize, usize), AHashMap<usize, f32>> = AHashMap::new();

        // Termination hazard statistics.
        let mut reached_by_len: Vec<u64> = Vec::new();
        let mut ended_by_len: Vec<u64> = Vec::new();
        let mut ctx_reached_by_len: AHashMap<usize, Vec<u64>> = AHashMap::new();
        let mut ctx_ended_by_len: AHashMap<usize, Vec<u64>> = AHashMap::new();
        let mut seen_item: AHashMap<usize, u64> = AHashMap::new();
        let mut ended_after_item: AHashMap<usize, u64> = AHashMap::new();
        let mut total_sequences: u64 = 0;
        let mut total_items: u64 = 0;

        for (s_idx, seq) in sequences.iter().enumerate() {
            if seq.is_empty() {
                continue;
            }
            let ctx = contexts.and_then(|c| c.get(s_idx).copied()).unwrap_or(0);
            let user = users.and_then(|u| u.get(s_idx).copied()).unwrap_or(0);
            let first = seq[0];

            // Record start priors.
            if eligible_set.contains(&first) {
                *starts.entry(first).or_insert(0.0) += 1.0;
                *context_starts.entry(ctx).or_default().entry(first).or_insert(0.0) += 1.0;
                if user > 0 && eligible_users.contains(&user) {
                    *user_starts.entry((user, ctx)).or_default().entry(first).or_insert(0.0) += 1.0;
                }
            }

            // Record popularity & transitions.
            for (pos, &target) in seq.iter().enumerate() {
                let len = pos + 1;
                if reached_by_len.len() <= len {
                    reached_by_len.resize(len + 1, 0);
                    ended_by_len.resize(len + 1, 0);
                }
                reached_by_len[len] += 1;
                let cr = ctx_reached_by_len.entry(ctx).or_default();
                if cr.len() <= len {
                    cr.resize(len + 1, 0);
                    ctx_ended_by_len.entry(ctx).or_default().resize(len + 1, 0);
                }
                cr[len] += 1;
                if target < n_items {
                    *seen_item.entry(target).or_insert(0) += 1;
                }
                total_items += 1;

                if !eligible_set.contains(&target) {
                    continue;
                }
                *popularity.entry(target).or_insert(0.0) += 1.0;
                let win_start = pos.saturating_sub(self.window);
                for (dist_idx, &prev) in seq[win_start..pos].iter().rev().enumerate() {
                    if eligible_set.contains(&prev) {
                        let dist = (dist_idx + 1) as f32;
                        let w = 1.0 / dist.powf(self.distance_decay);
                        *trans_raw.entry(prev).or_default().entry(target).or_insert(0.0) += w;
                    }
                }
                if self.first_item_weight > 0.0
                    && pos >= 1
                    && pos <= self.anchor_positions
                    && eligible_set.contains(&first)
                {
                    *first_raw.entry((pos, first)).or_default().entry(target).or_insert(0.0) += 1.0;
                }
            }

            // Record sequence termination at seq.len().
            let final_len = seq.len();
            if ended_by_len.len() <= final_len {
                reached_by_len.resize(final_len + 1, 0);
                ended_by_len.resize(final_len + 1, 0);
            }
            ended_by_len[final_len] += 1;
            let ce = ctx_ended_by_len.entry(ctx).or_default();
            if ce.len() <= final_len {
                ce.resize(final_len + 1, 0);
                ctx_reached_by_len.entry(ctx).or_default().resize(final_len + 1, 0);
            }
            ce[final_len] += 1;
            if let Some(&last) = seq.last()
                && last < n_items
            {
                *ended_after_item.entry(last).or_insert(0) += 1;
            }
            total_sequences += 1;
        }

        // Convert raw transition maps into sorted compact Vecs + totals.
        let mut transitions: AHashMap<usize, Vec<(usize, f32)>> = AHashMap::with_capacity(trans_raw.len());
        let mut transition_totals: AHashMap<usize, f32> = AHashMap::with_capacity(trans_raw.len());
        for (src, targets) in trans_raw {
            let total: f32 = targets.values().sum();
            let mut vec: Vec<(usize, f32)> = targets.into_iter().collect();
            vec.sort_unstable_by(cmp_pair_desc);
            transition_totals.insert(src, total);
            transitions.insert(src, vec);
        }

        let mut first_links: AHashMap<(usize, usize), Vec<(usize, f32)>> = AHashMap::with_capacity(first_raw.len());
        let mut first_link_totals: AHashMap<(usize, usize), f32> = AHashMap::with_capacity(first_raw.len());
        for (key, targets) in first_raw {
            let total: f32 = targets.values().sum();
            let mut vec: Vec<(usize, f32)> = targets.into_iter().collect();
            vec.sort_unstable_by(cmp_pair_desc);
            first_link_totals.insert(key, total);
            first_links.insert(key, vec);
        }

        // Precompute context priors (weighted start + context_start + popularity).
        let starts_total: f32 = starts.values().sum();
        let pop_total: f32 = popularity.values().sum();
        let mut context_priors: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut context_prior_top: AHashMap<usize, Vec<(usize, f32)>> = AHashMap::new();

        let mut all_ctxs: Vec<usize> = context_starts.keys().copied().collect();
        if !all_ctxs.contains(&0) {
            all_ctxs.push(0);
        }
        all_ctxs.sort_unstable();

        for ctx in all_ctxs {
            let mut map: AHashMap<usize, f32> = AHashMap::new();
            if let Some(cs) = context_starts.get(&ctx) {
                let cs_tot: f32 = cs.values().sum();
                if cs_tot > 0.0 {
                    for (&it, &c) in cs {
                        *map.entry(it).or_insert(0.0) += self.context_weight * c / cs_tot;
                    }
                }
            }
            if starts_total > 0.0 {
                for (&it, &c) in &starts {
                    *map.entry(it).or_insert(0.0) += self.start_weight * c / starts_total;
                }
            }
            if pop_total > 0.0 {
                for (&it, &c) in &popularity {
                    *map.entry(it).or_insert(0.0) += self.popularity_weight * c / pop_total;
                }
            }
            let mut top: Vec<(usize, f32)> = map.iter().map(|(&i, &s)| (i, s)).collect();
            top.sort_unstable_by(cmp_pair_desc);
            context_priors.insert(ctx, map);
            context_prior_top.insert(ctx, top);
        }

        // Normalize user_starts to distributions.
        let mut user_prior_dist: AHashMap<(usize, usize), Vec<(usize, f32)>> =
            AHashMap::with_capacity(user_starts.len());
        for (key, counts) in user_starts {
            let tot: f32 = counts.values().sum();
            if tot > 0.0 {
                let mut vec: Vec<(usize, f32)> = counts.into_iter().map(|(i, c)| (i, c / tot)).collect();
                vec.sort_unstable_by(cmp_pair_desc);
                user_prior_dist.insert(key, vec);
            }
        }

        // Build recency-decayed cold-start backoff tiers.
        let cutoff_ts = timestamps.and_then(|ts| {
            ts.iter()
                .copied()
                .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |m| m.max(v))))
        });
        let half_life = self.recency_half_life.max(1e-9);

        let recency_weight = |s_idx: usize| -> f64 {
            match (timestamps, cutoff_ts) {
                (Some(ts), Some(cut)) => {
                    let age = (cut - ts[s_idx]).max(0.0);
                    2.0f64.powf(-age / half_life)
                }
                _ => 1.0,
            }
        };

        let mut built_tiers: Vec<ColdStartTier> = Vec::new();
        if let Some(tiers) = profile_tiers {
            for (min_count, keys) in tiers {
                if keys.len() != sequences.len() {
                    return Err(Error::InvalidShape(
                        "profile_tier keys length must match sequences length".into(),
                    ));
                }
                let rankings = build_recency_rankings(
                    sequences,
                    keys,
                    &eligible_set,
                    *min_count,
                    self.profile_top_k,
                    &recency_weight,
                );
                built_tiers.push(ColdStartTier {
                    min_count: *min_count,
                    rankings,
                });
            }
        }

        let mut built_boosts: Vec<BoostProfile> = Vec::new();
        if let Some(boosts) = boost_profiles {
            for (weight, min_count, keys) in boosts {
                if keys.len() != sequences.len() {
                    return Err(Error::InvalidShape(
                        "boost_profile keys length must match sequences length".into(),
                    ));
                }
                let rankings = build_recency_rankings(
                    sequences,
                    keys,
                    &eligible_set,
                    *min_count,
                    self.profile_top_k,
                    &recency_weight,
                );
                built_boosts.push(BoostProfile {
                    weight: *weight,
                    min_count: *min_count,
                    rankings,
                });
            }
        }

        Ok(NextItemTransitionModel {
            n_items,
            window: self.window,
            distance_decay: self.distance_decay,
            first_item_weight: self.first_item_weight,
            anchor_positions: self.anchor_positions,
            user_weight: self.user_weight,
            eligible_items,
            active_items: active_items.cloned(),
            transitions,
            transition_totals,
            first_links,
            first_link_totals,
            context_priors,
            context_prior_top,
            user_prior_dist,
            profile_tiers: built_tiers,
            boost_profiles: built_boosts,
            reached_by_len,
            ended_by_len,
            ctx_reached_by_len,
            ctx_ended_by_len,
            seen_item,
            ended_after_item,
            total_sequences,
            total_items,
        })
    }
}

fn build_recency_rankings(
    sequences: &[Vec<usize>],
    keys: &[Option<String>],
    eligible_set: &AHashSet<usize>,
    min_count: usize,
    top_k: usize,
    recency_weight: &dyn Fn(usize) -> f64,
) -> AHashMap<String, Vec<usize>> {
    let mut counts: AHashMap<&str, usize> = AHashMap::new();
    let mut weighted: AHashMap<&str, AHashMap<usize, f64>> = AHashMap::new();
    for (s_idx, seq) in sequences.iter().enumerate() {
        if seq.is_empty() {
            continue;
        }
        let target = seq[0];
        if !eligible_set.contains(&target) {
            continue;
        }
        if let Some(Some(key)) = keys.get(s_idx) {
            *counts.entry(key.as_str()).or_insert(0) += 1;
            let w = recency_weight(s_idx);
            *weighted.entry(key.as_str()).or_default().entry(target).or_insert(0.0) += w;
        }
    }
    let mut out = AHashMap::new();
    for (key, total) in counts {
        if total < min_count {
            continue;
        }
        if let Some(w_map) = weighted.remove(key) {
            let mut items: Vec<(usize, f64)> = w_map.into_iter().collect();
            items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            items.truncate(top_k);
            out.insert(key.to_owned(), items.into_iter().map(|(i, _)| i).collect());
        }
    }
    out
}

#[inline]
fn cmp_pair_desc(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

/// Fitted pure-Rust multi-order transition next-item recommender.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NextItemTransitionModel {
    n_items: usize,
    window: usize,
    distance_decay: f32,
    first_item_weight: f32,
    anchor_positions: usize,
    user_weight: f32,
    eligible_items: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(with = "serde_opt_aset"))]
    active_items: Option<AHashSet<usize>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    transitions: AHashMap<usize, Vec<(usize, f32)>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    transition_totals: AHashMap<usize, f32>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    first_links: AHashMap<(usize, usize), Vec<(usize, f32)>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    first_link_totals: AHashMap<(usize, usize), f32>,
    #[cfg_attr(feature = "serde", serde(with = "serde_nested_amap"))]
    context_priors: AHashMap<usize, AHashMap<usize, f32>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    context_prior_top: AHashMap<usize, Vec<(usize, f32)>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    user_prior_dist: AHashMap<(usize, usize), Vec<(usize, f32)>>,
    profile_tiers: Vec<ColdStartTier>,
    boost_profiles: Vec<BoostProfile>,
    reached_by_len: Vec<u64>,
    ended_by_len: Vec<u64>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    ctx_reached_by_len: AHashMap<usize, Vec<u64>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    ctx_ended_by_len: AHashMap<usize, Vec<u64>>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    seen_item: AHashMap<usize, u64>,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    ended_after_item: AHashMap<usize, u64>,
    total_sequences: u64,
    total_items: u64,
}

impl NextItemTransitionModel {
    /// Validate deserialized invariants before inference.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.window == 0 {
            return Err("NextItemTransitionModel window must be > 0".into());
        }
        if self.reached_by_len.len() != self.ended_by_len.len() {
            return Err("NextItemTransitionModel length hazard table mismatch".into());
        }
        if self.ctx_reached_by_len.len() != self.ctx_ended_by_len.len() {
            return Err("NextItemTransitionModel context hazard map key count mismatch".into());
        }
        for (&ctx, reached) in &self.ctx_reached_by_len {
            let Some(ended) = self.ctx_ended_by_len.get(&ctx) else {
                return Err(format!(
                    "NextItemTransitionModel missing ctx_ended_by_len for context {ctx}"
                ));
            };
            if reached.len() != ended.len() {
                return Err(format!("NextItemTransitionModel context {ctx} hazard length mismatch"));
            }
        }
        if !self.distance_decay.is_finite() || !self.first_item_weight.is_finite() || !self.user_weight.is_finite() {
            return Err("NextItemTransitionModel contains non-finite hyperparameters".into());
        }
        for &item in &self.eligible_items {
            if item >= self.n_items {
                return Err(format!(
                    "NextItemTransitionModel eligible item {item} out of bounds for n_items={}",
                    self.n_items
                ));
            }
        }
        for (&src, targets) in &self.transitions {
            if src >= self.n_items {
                return Err(format!("transition source item {src} out of bounds"));
            }
            for &(dst, w) in targets {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid transition target ({dst}, {w})"));
                }
            }
        }
        for (&(first, last), targets) in &self.first_links {
            if first >= self.n_items || last >= self.n_items {
                return Err("first_links key item out of bounds".into());
            }
            for &(dst, w) in targets {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid first_link target ({dst}, {w})"));
                }
            }
        }
        for (&ctx, entries) in &self.context_prior_top {
            for &(dst, w) in entries {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid context_prior_top entry for ctx={ctx}: ({dst}, {w})"));
                }
            }
        }
        for (&ctx, priors) in &self.context_priors {
            for (&dst, &w) in priors {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid context_priors entry for ctx={ctx}: ({dst}, {w})"));
                }
            }
        }
        for (&(u, ctx), entries) in &self.user_prior_dist {
            for &(dst, w) in entries {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid user_prior_dist entry for ({u}, {ctx}): ({dst}, {w})"));
                }
            }
        }
        for tier in &self.profile_tiers {
            for (k, items) in &tier.rankings {
                if items.iter().any(|&i| i >= self.n_items) {
                    return Err(format!("profile tier key {k:?} contains out-of-bounds item"));
                }
            }
        }
        for bp in &self.boost_profiles {
            if !bp.weight.is_finite() {
                return Err(format!("boost profile has non-finite weight {}", bp.weight));
            }
            for (k, items) in &bp.rankings {
                if items.iter().any(|&i| i >= self.n_items) {
                    return Err(format!("boost profile key {k:?} contains out-of-bounds item"));
                }
            }
        }
        Ok(())
    }

    /// Recommend top-`k` `(item_id, score)` pairs for a single prefix.
    ///
    /// When `prefix` is empty and cold-start `profile_tiers` were fitted, uses hierarchical
    /// recency-decayed backoff followed by RRF `boost_profiles`.
    #[allow(clippy::too_many_arguments)]
    pub fn recommend(
        &self,
        prefix: &[usize],
        user: usize,
        context: usize,
        profile_keys: &[Option<&str>],
        boost_keys: &[Option<&str>],
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let active = active_items.or(self.active_items.as_ref());

        // Position-0 cold-start path using tiered profiles + RRF boosts (with prior backfill).
        if prefix.is_empty() && (!self.profile_tiers.is_empty() || !self.boost_profiles.is_empty()) {
            return self.recommend_cold_start(context, profile_keys, boost_keys, k, active);
        }

        let seen: Option<AHashSet<usize>> = if exclude_seen {
            Some(prefix.iter().copied().collect())
        } else {
            None
        };
        let is_allowed = |it: usize| -> bool {
            if let Some(act) = active
                && !act.contains(&it)
            {
                return false;
            }
            if let Some(s) = seen.as_ref()
                && s.contains(&it)
            {
                return false;
            }
            true
        };

        let mut scores: AHashMap<usize, f32> = AHashMap::new();

        // Multi-order distance-decayed Markov transitions.
        let win_start = prefix.len().saturating_sub(self.window);
        for (dist_idx, &prev) in prefix[win_start..].iter().rev().enumerate() {
            if let (Some(targets), Some(&tot)) = (self.transitions.get(&prev), self.transition_totals.get(&prev))
                && tot > 0.0
            {
                let scale = 1.0 / ((dist_idx + 1) as f32).powf(self.distance_decay) / tot;
                for &(sku, cnt) in targets {
                    if is_allowed(sku) {
                        *scores.entry(sku).or_insert(0.0) += cnt * scale;
                    }
                }
            }
        }

        // First-item anchor transition boost.
        let pos = prefix.len();
        if self.first_item_weight > 0.0 && pos >= 1 && pos <= self.anchor_positions {
            let first = prefix[0];
            if let (Some(targets), Some(&tot)) = (
                self.first_links.get(&(pos, first)),
                self.first_link_totals.get(&(pos, first)),
            ) && tot > 0.0
            {
                let scale = self.first_item_weight / tot;
                for &(sku, cnt) in targets {
                    if is_allowed(sku) {
                        *scores.entry(sku).or_insert(0.0) += cnt * scale;
                    }
                }
            }
        }

        // User start-item prior.
        if user > 0
            && self.user_weight > 0.0
            && let Some(dist) = self.user_prior_dist.get(&(user, context))
        {
            for &(sku, prob) in dist {
                if is_allowed(sku) {
                    *scores.entry(sku).or_insert(0.0) += self.user_weight * prob;
                }
            }
        }

        // Context + global start + popularity prior (fall back to context 0 if unseen).
        let prior_ctx = if self.context_priors.contains_key(&context) {
            context
        } else {
            0
        };
        if let Some(prior_map) = self.context_priors.get(&prior_ctx) {
            for (&sku, s) in &mut scores {
                if let Some(&p) = prior_map.get(&sku) {
                    *s += p;
                }
            }
        }
        if let Some(prior_top) = self.context_prior_top.get(&prior_ctx) {
            let mut added = 0usize;
            for &(sku, p) in prior_top {
                if !is_allowed(sku) {
                    continue;
                }
                scores.entry(sku).or_insert(p);
                added += 1;
                if added >= k {
                    break;
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().filter(|&(_, s)| s.is_finite()).collect();
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k - 1, cmp_pair_desc);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(cmp_pair_desc);
        ranked
    }

    fn recommend_cold_start(
        &self,
        context: usize,
        profile_keys: &[Option<&str>],
        boost_keys: &[Option<&str>],
        k: usize,
        active: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        let mut ranking: Vec<usize> = Vec::new();
        let mut seen: AHashSet<usize> = AHashSet::new();

        for (tier_idx, tier) in self.profile_tiers.iter().enumerate() {
            if let Some(Some(key)) = profile_keys.get(tier_idx)
                && let Some(items) = tier.rankings.get(*key)
            {
                for &it in items {
                    if let Some(act) = active
                        && !act.contains(&it)
                    {
                        continue;
                    }
                    if seen.insert(it) {
                        ranking.push(it);
                    }
                }
            }
        }

        let mut scores: AHashMap<usize, f32> = AHashMap::with_capacity(ranking.len());
        for (rank_idx, &it) in ranking.iter().enumerate() {
            scores.insert(it, 1.0 / ((rank_idx + 1) as f32));
        }

        for (boost_idx, boost) in self.boost_profiles.iter().enumerate() {
            if boost.weight <= 0.0 {
                continue;
            }
            if let Some(Some(key)) = boost_keys.get(boost_idx)
                && let Some(items) = boost.rankings.get(*key)
            {
                let mut rank = 0usize;
                for &it in items {
                    if let Some(act) = active
                        && !act.contains(&it)
                    {
                        continue;
                    }
                    rank += 1;
                    *scores.entry(it).or_insert(0.0) += boost.weight / (rank as f32);
                }
            }
        }

        // Backfill remaining slots from context/global prior so cold-start never returns empty.
        if scores.len() < k {
            let prior_ctx = if self.context_prior_top.contains_key(&context) {
                context
            } else {
                0
            };
            if let Some(prior_top) = self.context_prior_top.get(&prior_ctx) {
                let mut rank = scores.len();
                for &(it, p) in prior_top {
                    if let Some(act) = active
                        && !act.contains(&it)
                    {
                        continue;
                    }
                    if !scores.contains_key(&it) {
                        rank += 1;
                        // Keep prior backfill strictly below profile hits while preserving order.
                        scores.insert(it, p / (1000.0 + rank as f32));
                        if scores.len() >= k {
                            break;
                        }
                    }
                }
            }
        }

        let mut out: Vec<(usize, f32)> = scores.into_iter().collect();
        if out.len() > k {
            out.select_nth_unstable_by(k - 1, cmp_pair_desc);
            out.truncate(k);
        }
        out.sort_unstable_by(cmp_pair_desc);
        out
    }

    /// Recommend top-`k` items for a batch of prefixes (Rayon-parallelized when `parallel` is enabled).
    #[allow(clippy::too_many_arguments)]
    pub fn recommend_batch(
        &self,
        prefixes: &[Vec<usize>],
        users: Option<&[usize]>,
        contexts: Option<&[usize]>,
        profile_keys: Option<&[Vec<Option<String>>]>,
        boost_keys: Option<&[Vec<Option<String>>]>,
        k: usize,
        exclude_seen: bool,
        active_items: Option<&AHashSet<usize>>,
    ) -> Vec<Vec<(usize, f32)>> {
        let score_one = |idx: usize| {
            let u = users.and_then(|us| us.get(idx).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(idx).copied()).unwrap_or(0);
            let p_refs: Vec<Option<&str>> = profile_keys
                .and_then(|pk| pk.get(idx))
                .map(|row| row.iter().map(|o| o.as_deref()).collect())
                .unwrap_or_default();
            let b_refs: Vec<Option<&str>> = boost_keys
                .and_then(|bk| bk.get(idx))
                .map(|row| row.iter().map(|o| o.as_deref()).collect())
                .unwrap_or_default();
            self.recommend(&prefixes[idx], u, c, &p_refs, &b_refs, k, exclude_seen, active_items)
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

    /// Estimate the probability in `[0.0, 1.0]` that the sequence ends after `prefix`.
    ///
    /// Blends empirical length-specific termination hazard (with Bayesian smoothing toward
    /// the global termination rate) and the last item's empirical end rate.
    pub fn predict_end_probability(&self, prefix: &[usize], context: usize) -> f32 {
        if self.total_items == 0 || prefix.is_empty() {
            return 0.0;
        }
        let global_rate = (self.total_sequences as f64) / (self.total_items as f64);
        let prior_strength = 5.0f64;
        let len = prefix.len();

        let (g_r, g_e) = if len < self.reached_by_len.len() {
            (self.reached_by_len[len] as f64, self.ended_by_len[len] as f64)
        } else {
            (0.0, 0.0)
        };
        let len_rate = (g_e + prior_strength * global_rate) / (g_r + prior_strength);

        let ctx_len_rate = match (
            self.ctx_reached_by_len.get(&context),
            self.ctx_ended_by_len.get(&context),
        ) {
            (Some(cr), Some(ce)) if len < cr.len() => {
                (ce[len] as f64 + prior_strength * len_rate) / (cr[len] as f64 + prior_strength)
            }
            _ => len_rate,
        };

        let last = *prefix.last().unwrap();
        let item_r = self.seen_item.get(&last).copied().unwrap_or(0) as f64;
        let item_e = self.ended_after_item.get(&last).copied().unwrap_or(0) as f64;
        let item_rate = (item_e + prior_strength * ctx_len_rate) / (item_r + prior_strength);

        let blended = 0.5 * ctx_len_rate + 0.5 * item_rate;
        blended.clamp(0.0, 1.0) as f32
    }

    /// Replace or clear the default active-catalog filter.
    pub fn set_active_items(&mut self, active_items: Option<AHashSet<usize>>) {
        self.active_items = active_items;
    }

    /// Sorted list of eligible item IDs retained after `min_item_groups` filtering.
    pub fn eligible_items(&self) -> &[usize] {
        &self.eligible_items
    }

    /// Total catalog size passed at fit time.
    pub fn n_items(&self) -> usize {
        self.n_items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_decayed_transitions_and_tie_breaking() {
        let seqs = vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 3, 2], vec![0, 1, 4]];
        let model = NextItemTransition::new()
            .with_window(4)
            .with_distance_decay(1.0)
            .fit(&seqs, 5, None, None, None, None, None, None, None)
            .unwrap();

        let recs = model.recommend(&[0, 1], 0, 0, &[], &[], 3, false, None);
        assert_eq!(recs[0].0, 2);
        // Active filter removes item 2.
        let active: AHashSet<usize> = [0, 1, 3, 4].into_iter().collect();
        let filtered = model.recommend(&[0, 1], 0, 0, &[], &[], 2, true, Some(&active));
        assert!(filtered.iter().all(|&(id, _)| id == 3 || id == 4));
    }

    #[test]
    fn first_item_anchor_and_min_item_groups() {
        let seqs = vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 5], vec![3, 1, 4], vec![3, 1, 4]];
        let groups = vec![0, 1, 2, 3, 4];
        let model = NextItemTransition::new()
            .with_first_item_weight(2.0)
            .with_min_item_groups(2)
            .fit(&seqs, 6, None, None, Some(&groups), None, None, None, None)
            .unwrap();

        // Item 5 appears in only 1 group and must be filtered out.
        assert!(!model.eligible_items().contains(&5));
        assert_eq!(model.recommend(&[0, 1], 0, 0, &[], &[], 1, false, None)[0].0, 2);
        assert_eq!(model.recommend(&[3, 1], 0, 0, &[], &[], 1, false, None)[0].0, 4);
    }

    #[test]
    fn cold_start_recency_backoff_and_rrf_boost() {
        let seqs = vec![vec![0], vec![1], vec![1], vec![2]];
        let timestamps = vec![0.0, 100.0, 100.0, 100.0];
        let tier_specific = vec![
            Some("u1|north".to_string()),
            Some("u1|north".to_string()),
            Some("u1|north".to_string()),
            None,
        ];
        let tier_fallback = vec![
            Some("north".to_string()),
            Some("north".to_string()),
            Some("north".to_string()),
            Some("north".to_string()),
        ];
        let boost = vec![Some("projA".to_string()), None, None, Some("projA".to_string())];
        let model = NextItemTransition::new()
            .with_recency_half_life(10.0)
            .fit(
                &seqs,
                3,
                None,
                None,
                None,
                Some(&timestamps),
                Some(&[(2, tier_specific), (1, tier_fallback)]),
                Some(&[(5.0, 1, boost)]),
                None,
            )
            .unwrap();

        // With matching specific tier and no boost, item 1 leads over stale item 0.
        let r1 = model.recommend(&[], 0, 0, &[Some("u1|north"), Some("north")], &[], 3, false, None);
        assert_eq!(r1[0].0, 1);

        // With strong project boost pointing to projA ({0, 2}), item 2 rises above unboosted item 1.
        let r2 = model.recommend(
            &[],
            0,
            0,
            &[Some("u1|north"), Some("north")],
            &[Some("projA")],
            3,
            false,
            None,
        );
        assert!(r2[0].0 == 0 || r2[0].0 == 2);
    }

    #[test]
    fn predict_end_probability_ranks_terminal_items_higher() {
        let seqs = vec![vec![0, 1, 2]; 20];
        let model = NextItemTransition::new()
            .fit(&seqs, 3, None, None, None, None, None, None, None)
            .unwrap();
        let p_mid = model.predict_end_probability(&[0], 0);
        let p_end = model.predict_end_probability(&[0, 1, 2], 0);
        assert!(p_end > p_mid, "expected p_end={p_end} > p_mid={p_mid}");
        assert!((0.0..=1.0).contains(&p_end));
    }
}
