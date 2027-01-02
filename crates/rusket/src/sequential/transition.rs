use std::cmp::Ordering;
use std::hash::Hash;

use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
#[cfg(feature = "serde")]
use crate::math::serde_helpers::{serde_amap, serde_nested_amap, serde_opt_aset};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColdStartTier {
    pub min_count: usize,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    pub rankings: AHashMap<String, Vec<usize>>,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoostProfile {
    pub weight: f32,
    pub min_count: usize,
    #[cfg_attr(feature = "serde", serde(with = "serde_amap"))]
    pub rankings: AHashMap<String, Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct NextItemTransition {
    pub window: usize,
    pub distance_decay: f32,
    pub first_item_weight: f32,
    pub anchor_positions: usize,
    pub user_weight: f32,
    pub user_purchase_weight: f32,
    pub context_weight: f32,
    pub start_weight: f32,
    pub popularity_weight: f32,
    pub min_item_groups: usize,
    pub min_user_groups: usize,
    pub recency_half_life: f64,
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
            user_purchase_weight: 0.0,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_window(mut self, window: usize) -> Self {
        self.window = window.max(1);
        self
    }

    pub fn with_distance_decay(mut self, decay: f32) -> Self {
        self.distance_decay = decay;
        self
    }

    pub fn with_first_item_weight(mut self, weight: f32) -> Self {
        self.first_item_weight = weight;
        self
    }

    pub fn with_anchor_positions(mut self, positions: usize) -> Self {
        self.anchor_positions = positions;
        self
    }

    pub fn with_user_weight(mut self, weight: f32) -> Self {
        self.user_weight = weight;
        self
    }

    pub fn with_user_purchase_weight(mut self, weight: f32) -> Self {
        self.user_purchase_weight = weight;
        self
    }

    pub fn with_context_weight(mut self, weight: f32) -> Self {
        self.context_weight = weight;
        self
    }

    pub fn with_start_weight(mut self, weight: f32) -> Self {
        self.start_weight = weight;
        self
    }

    pub fn with_popularity_weight(mut self, weight: f32) -> Self {
        self.popularity_weight = weight;
        self
    }

    pub fn with_min_item_groups(mut self, min_groups: usize) -> Self {
        self.min_item_groups = min_groups.max(1);
        self
    }

    pub fn with_min_user_groups(mut self, min_groups: usize) -> Self {
        self.min_user_groups = min_groups.max(1);
        self
    }

    pub fn with_recency_half_life(mut self, half_life: f64) -> Self {
        self.recency_half_life = half_life;
        self
    }

    pub fn with_profile_top_k(mut self, top_k: usize) -> Self {
        self.profile_top_k = top_k.max(1);
        self
    }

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
        if !self.user_purchase_weight.is_finite() || self.user_purchase_weight < 0.0 {
            return Err(Error::InvalidParameter(
                "user_purchase_weight must be finite and >= 0".into(),
            ));
        }
        let n_seq = sequences.len();
        for (opt_len, name) in [
            (users.map(<[usize]>::len), "users"),
            (contexts.map(<[usize]>::len), "contexts"),
            (groups.map(<[usize]>::len), "groups"),
            (timestamps.map(<[f64]>::len), "timestamps"),
        ] {
            if opt_len.is_some_and(|l| l != n_seq) {
                return Err(Error::InvalidShape(format!(
                    "{name} length must match sequences length"
                )));
            }
        }

        let mut item_groups: AHashMap<usize, AHashSet<usize>> = AHashMap::new();
        let mut user_groups: AHashMap<usize, AHashSet<usize>> = AHashMap::new();
        for (sid, seq) in sequences.iter().enumerate() {
            let gid = groups.and_then(|g| g.get(sid).copied()).unwrap_or(sid);
            for &it in seq {
                if it < n_items {
                    item_groups.entry(it).or_default().insert(gid);
                }
            }
            if let Some(u) = users.and_then(|us| us.get(sid).copied())
                && u > 0
            {
                user_groups.entry(u).or_default().insert(gid);
            }
        }
        let eligible_set: AHashSet<usize> = item_groups
            .into_iter()
            .filter_map(|(it, gs)| (gs.len() >= self.min_item_groups).then_some(it))
            .collect();
        let mut eligible_items: Vec<usize> = eligible_set.iter().copied().collect();
        eligible_items.sort_unstable();

        let eligible_users: AHashSet<usize> = user_groups
            .into_iter()
            .filter_map(|(u, gs)| (gs.len() >= self.min_user_groups).then_some(u))
            .collect();

        let mut starts: AHashMap<usize, f32> = AHashMap::new();
        let mut ctx_starts: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut user_starts: AHashMap<(usize, usize), AHashMap<usize, f32>> = AHashMap::new();
        let mut user_purchases: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut popularity: AHashMap<usize, f32> = AHashMap::new();
        let mut raw_trans: AHashMap<usize, AHashMap<usize, f32>> = AHashMap::new();
        let mut raw_first: AHashMap<(usize, usize), AHashMap<usize, f32>> = AHashMap::new();

        let mut reached_by_len: Vec<u64> = Vec::new();
        let mut ended_by_len: Vec<u64> = Vec::new();
        let mut ctx_reached_by_len: AHashMap<usize, Vec<u64>> = AHashMap::new();
        let mut ctx_ended_by_len: AHashMap<usize, Vec<u64>> = AHashMap::new();
        let mut seen_item: AHashMap<usize, u64> = AHashMap::new();
        let mut ended_after_item: AHashMap<usize, u64> = AHashMap::new();
        let mut total_sequences = 0u64;
        let mut total_items = 0u64;

        for (sid, seq) in sequences.iter().enumerate() {
            if seq.is_empty() {
                continue;
            }
            let ctx = contexts.and_then(|c| c.get(sid).copied()).unwrap_or(0);
            let user = users.and_then(|u| u.get(sid).copied()).unwrap_or(0);
            let user_ok = user > 0 && eligible_users.contains(&user);
            let first = seq[0];
            let first_ok = eligible_set.contains(&first);

            if first_ok {
                *starts.entry(first).or_insert(0.0) += 1.0;
                *ctx_starts.entry(ctx).or_default().entry(first).or_insert(0.0) += 1.0;
                if user_ok {
                    *user_starts.entry((user, ctx)).or_default().entry(first).or_insert(0.0) += 1.0;
                }
            }

            let final_len = seq.len();
            if reached_by_len.len() <= final_len {
                reached_by_len.resize(final_len + 1, 0);
                ended_by_len.resize(final_len + 1, 0);
            }
            let cr = ctx_reached_by_len.entry(ctx).or_default();
            if cr.len() <= final_len {
                cr.resize(final_len + 1, 0);
            }
            let ce = ctx_ended_by_len.entry(ctx).or_default();
            if ce.len() <= final_len {
                ce.resize(final_len + 1, 0);
            }

            for (pos, &target) in seq.iter().enumerate() {
                let len = pos + 1;
                reached_by_len[len] += 1;
                cr[len] += 1;
                if target < n_items {
                    *seen_item.entry(target).or_insert(0) += 1;
                }
                total_items += 1;

                if !eligible_set.contains(&target) {
                    continue;
                }
                if self.user_purchase_weight > 0.0 && user_ok {
                    *user_purchases.entry(user).or_default().entry(target).or_insert(0.0) += 1.0;
                }
                *popularity.entry(target).or_insert(0.0) += 1.0;

                let win_lo = pos.saturating_sub(self.window);
                for (d_idx, &prev) in seq[win_lo..pos].iter().rev().enumerate() {
                    if eligible_set.contains(&prev) {
                        let w = 1.0 / ((d_idx + 1) as f32).powf(self.distance_decay);
                        *raw_trans.entry(prev).or_default().entry(target).or_insert(0.0) += w;
                    }
                }
                if self.first_item_weight > 0.0 && pos >= 1 && pos <= self.anchor_positions && first_ok {
                    *raw_first.entry((pos, first)).or_default().entry(target).or_insert(0.0) += 1.0;
                }
            }

            ended_by_len[final_len] += 1;
            ce[final_len] += 1;
            if let Some(&last) = seq.last()
                && last < n_items
            {
                *ended_after_item.entry(last).or_insert(0) += 1;
            }
            total_sequences += 1;
        }

        let (transitions, transition_totals) = finalize_weighted_lists(raw_trans);
        let (first_links, first_link_totals) = finalize_weighted_lists(raw_first);

        let starts_sum: f32 = starts.values().sum();
        let pop_sum: f32 = popularity.values().sum();
        let mut all_ctxs: Vec<usize> = ctx_starts.keys().copied().collect();
        if !all_ctxs.contains(&0) {
            all_ctxs.push(0);
        }
        all_ctxs.sort_unstable();

        let mut context_priors = AHashMap::with_capacity(all_ctxs.len());
        let mut context_prior_top = AHashMap::with_capacity(all_ctxs.len());
        for ctx in all_ctxs {
            let mut blended: AHashMap<usize, f32> = AHashMap::new();
            if let Some(cs) = ctx_starts.get(&ctx) {
                let cs_sum: f32 = cs.values().sum();
                if cs_sum > 0.0 {
                    for (&it, &c) in cs {
                        *blended.entry(it).or_insert(0.0) += self.context_weight * c / cs_sum;
                    }
                }
            }
            if starts_sum > 0.0 {
                for (&it, &c) in &starts {
                    *blended.entry(it).or_insert(0.0) += self.start_weight * c / starts_sum;
                }
            }
            if pop_sum > 0.0 {
                for (&it, &c) in &popularity {
                    *blended.entry(it).or_insert(0.0) += self.popularity_weight * c / pop_sum;
                }
            }
            let mut top: Vec<(usize, f32)> = blended.iter().map(|(&i, &s)| (i, s)).collect();
            top.sort_unstable_by(cmp_score_desc_usize);
            context_priors.insert(ctx, blended);
            context_prior_top.insert(ctx, top);
        }

        let user_prior_dist = normalize_distributions(user_starts);
        let user_purchase_dist = normalize_distributions(user_purchases);

        let cutoff = timestamps.and_then(|ts| ts.iter().copied().reduce(f64::max));
        let half_life = self.recency_half_life.max(1e-9);
        let recency = |sid: usize| -> f64 {
            match (timestamps, cutoff) {
                (Some(ts), Some(cut)) => 2.0f64.powf(-(cut - ts[sid]).max(0.0) / half_life),
                _ => 1.0,
            }
        };

        let mut built_tiers = Vec::new();
        if let Some(tiers) = profile_tiers {
            for (min_count, keys) in tiers {
                if keys.len() != n_seq {
                    return Err(Error::InvalidShape(
                        "profile_tier keys length must match sequences length".into(),
                    ));
                }
                built_tiers.push(ColdStartTier {
                    min_count: *min_count,
                    rankings: rank_cold_start_keys(
                        sequences,
                        keys,
                        &eligible_set,
                        *min_count,
                        self.profile_top_k,
                        &recency,
                    ),
                });
            }
        }

        let mut built_boosts = Vec::new();
        if let Some(boosts) = boost_profiles {
            for (weight, min_count, keys) in boosts {
                if keys.len() != n_seq {
                    return Err(Error::InvalidShape(
                        "boost_profile keys length must match sequences length".into(),
                    ));
                }
                built_boosts.push(BoostProfile {
                    weight: *weight,
                    min_count: *min_count,
                    rankings: rank_cold_start_keys(
                        sequences,
                        keys,
                        &eligible_set,
                        *min_count,
                        self.profile_top_k,
                        &recency,
                    ),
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
            user_purchase_weight: self.user_purchase_weight,
            eligible_items,
            active_items: active_items.cloned(),
            transitions,
            transition_totals,
            first_links,
            first_link_totals,
            context_priors,
            context_prior_top,
            user_prior_dist,
            user_purchase_dist,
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

fn rank_cold_start_keys(
    sequences: &[Vec<usize>],
    keys: &[Option<String>],
    eligible: &AHashSet<usize>,
    min_count: usize,
    top_k: usize,
    recency: &dyn Fn(usize) -> f64,
) -> AHashMap<String, Vec<usize>> {
    let mut obs: AHashMap<&str, usize> = AHashMap::new();
    let mut scores: AHashMap<&str, AHashMap<usize, f64>> = AHashMap::new();
    for (sid, seq) in sequences.iter().enumerate() {
        let Some(&first) = seq.first() else {
            continue;
        };
        if !eligible.contains(&first) {
            continue;
        }
        if let Some(Some(key)) = keys.get(sid) {
            *obs.entry(key.as_str()).or_insert(0) += 1;
            *scores.entry(key.as_str()).or_default().entry(first).or_insert(0.0) += recency(sid);
        }
    }

    let mut out = AHashMap::new();
    for (key, n) in obs {
        if n < min_count {
            continue;
        }
        if let Some(item_scores) = scores.remove(key) {
            let mut ranked: Vec<(usize, f64)> = item_scores.into_iter().collect();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(top_k);
            out.insert(key.to_owned(), ranked.into_iter().map(|(i, _)| i).collect());
        }
    }
    out
}

type WeightedLists<K> = AHashMap<K, Vec<(usize, f32)>>;

fn finalize_weighted_lists<K: Eq + Hash + Copy>(
    raw: AHashMap<K, AHashMap<usize, f32>>,
) -> (WeightedLists<K>, AHashMap<K, f32>) {
    let mut lists = AHashMap::with_capacity(raw.len());
    let mut totals = AHashMap::with_capacity(raw.len());
    for (k, map) in raw {
        let tot: f32 = map.values().sum();
        let mut pairs: Vec<(usize, f32)> = map.into_iter().collect();
        pairs.sort_unstable_by(cmp_score_desc_usize);
        totals.insert(k, tot);
        lists.insert(k, pairs);
    }
    (lists, totals)
}

fn normalize_distributions<K: Eq + Hash>(raw: AHashMap<K, AHashMap<usize, f32>>) -> WeightedLists<K> {
    let mut out = AHashMap::with_capacity(raw.len());
    for (k, counts) in raw {
        let sum: f32 = counts.values().sum();
        if sum > 0.0 {
            let mut dist: Vec<(usize, f32)> = counts.into_iter().map(|(i, c)| (i, c / sum)).collect();
            dist.sort_unstable_by(cmp_score_desc_usize);
            out.insert(k, dist);
        }
    }
    out
}

#[inline]
fn cmp_score_desc_usize(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn select_top_k_usize(mut items: Vec<(usize, f32)>, k: usize) -> Vec<(usize, f32)> {
    if items.len() > k {
        items.select_nth_unstable_by(k - 1, cmp_score_desc_usize);
        items.truncate(k);
    }
    items.sort_unstable_by(cmp_score_desc_usize);
    items
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NextItemTransitionModel {
    n_items: usize,
    window: usize,
    distance_decay: f32,
    first_item_weight: f32,
    anchor_positions: usize,
    user_weight: f32,
    #[cfg_attr(feature = "serde", serde(default))]
    user_purchase_weight: f32,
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
    #[cfg_attr(feature = "serde", serde(default, with = "serde_amap"))]
    user_purchase_dist: AHashMap<usize, Vec<(usize, f32)>>,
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
            let ended = self
                .ctx_ended_by_len
                .get(&ctx)
                .ok_or_else(|| format!("NextItemTransitionModel missing ctx_ended_by_len for context {ctx}"))?;
            if reached.len() != ended.len() {
                return Err(format!("NextItemTransitionModel context {ctx} hazard length mismatch"));
            }
        }
        if !self.distance_decay.is_finite() || !self.first_item_weight.is_finite() || !self.user_weight.is_finite() {
            return Err("NextItemTransitionModel contains non-finite hyperparameters".into());
        }
        if !self.user_purchase_weight.is_finite() || self.user_purchase_weight < 0.0 {
            return Err("NextItemTransitionModel user_purchase_weight must be finite and >= 0".into());
        }

        let check_pairs = |pairs: &[(usize, f32)], non_neg: bool, label: &str| -> std::result::Result<(), String> {
            for &(dst, w) in pairs {
                if dst >= self.n_items || !w.is_finite() || (non_neg && w < 0.0) {
                    return Err(format!("invalid {label} ({dst}, {w})"));
                }
            }
            Ok(())
        };
        let check_rankings = |rankings: &AHashMap<String, Vec<usize>>, kind: &str| -> std::result::Result<(), String> {
            for (key, items) in rankings {
                if items.iter().any(|&it| it >= self.n_items) {
                    return Err(format!("{kind} key {key:?} contains out-of-bounds item"));
                }
            }
            Ok(())
        };

        if let Some(&bad) = self.eligible_items.iter().find(|&&it| it >= self.n_items) {
            return Err(format!(
                "NextItemTransitionModel eligible item {bad} out of bounds for n_items={}",
                self.n_items
            ));
        }
        for (&src, targets) in &self.transitions {
            if src >= self.n_items {
                return Err(format!("transition source item {src} out of bounds"));
            }
            check_pairs(targets, false, "transition target")?;
        }
        for (&(pos, first), targets) in &self.first_links {
            if pos == 0 || pos > self.anchor_positions || first >= self.n_items {
                return Err("first_links key (pos, first) out of bounds".into());
            }
            check_pairs(targets, false, "first_link target")?;
        }
        for (&ctx, entries) in &self.context_prior_top {
            check_pairs(entries, false, &format!("context_prior_top entry for ctx={ctx}:"))?;
        }
        for (&ctx, priors) in &self.context_priors {
            for (&dst, &w) in priors {
                if dst >= self.n_items || !w.is_finite() {
                    return Err(format!("invalid context_priors entry for ctx={ctx}: ({dst}, {w})"));
                }
            }
        }
        for (&(u, ctx), entries) in &self.user_prior_dist {
            check_pairs(entries, false, &format!("user_prior_dist entry for ({u}, {ctx}):"))?;
        }
        for (&u, entries) in &self.user_purchase_dist {
            check_pairs(entries, true, &format!("user_purchase_dist entry for u={u}:"))?;
        }
        for tier in &self.profile_tiers {
            check_rankings(&tier.rankings, "profile tier")?;
        }
        for bp in &self.boost_profiles {
            if !bp.weight.is_finite() {
                return Err(format!("boost profile has non-finite weight {}", bp.weight));
            }
            check_rankings(&bp.rankings, "boost profile")?;
        }
        Ok(())
    }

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
        if prefix.is_empty() && (!self.profile_tiers.is_empty() || !self.boost_profiles.is_empty()) {
            return self.recommend_cold_start(context, profile_keys, boost_keys, k, active);
        }

        let seen: Option<AHashSet<usize>> = exclude_seen.then(|| prefix.iter().copied().collect());
        let allowed = |it: usize| -> bool {
            !active.is_some_and(|act| !act.contains(&it)) && !seen.as_ref().is_some_and(|s| s.contains(&it))
        };

        let mut scores: AHashMap<usize, f32> = AHashMap::new();

        let win_lo = prefix.len().saturating_sub(self.window);
        for (d_idx, &prev) in prefix[win_lo..].iter().rev().enumerate() {
            if let (Some(targets), Some(&tot)) = (self.transitions.get(&prev), self.transition_totals.get(&prev))
                && tot > 0.0
            {
                let scale = 1.0 / ((d_idx + 1) as f32).powf(self.distance_decay) / tot;
                for &(dst, w) in targets {
                    if allowed(dst) {
                        *scores.entry(dst).or_insert(0.0) += w * scale;
                    }
                }
            }
        }

        let pos = prefix.len();
        if self.first_item_weight > 0.0
            && pos >= 1
            && pos <= self.anchor_positions
            && let (Some(targets), Some(&tot)) = (
                self.first_links.get(&(pos, prefix[0])),
                self.first_link_totals.get(&(pos, prefix[0])),
            )
            && tot > 0.0
        {
            let scale = self.first_item_weight / tot;
            for &(dst, w) in targets {
                if allowed(dst) {
                    *scores.entry(dst).or_insert(0.0) += w * scale;
                }
            }
        }

        if !prefix.is_empty() && !scores.is_empty() && user > 0 && self.user_purchase_weight > 0.0 {
            if let Some(dist) = self.user_purchase_dist.get(&user) {
                for &(dst, share) in dist {
                    if let Some(cur) = scores.get_mut(&dst) {
                        *cur += self.user_purchase_weight * share;
                    }
                }
            }
        } else if user > 0
            && self.user_weight > 0.0
            && let Some(dist) = self.user_prior_dist.get(&(user, context))
        {
            for &(dst, prob) in dist {
                if allowed(dst) {
                    *scores.entry(dst).or_insert(0.0) += self.user_weight * prob;
                }
            }
        }

        let prior_ctx = if self.context_priors.contains_key(&context) {
            context
        } else {
            0
        };
        if let Some(prior_map) = self.context_priors.get(&prior_ctx) {
            for (&dst, sc) in &mut scores {
                if let Some(&p) = prior_map.get(&dst) {
                    *sc += p;
                }
            }
        }
        if let Some(prior_top) = self.context_prior_top.get(&prior_ctx) {
            let mut added = 0usize;
            for &(dst, p) in prior_top {
                if !allowed(dst) {
                    continue;
                }
                scores.entry(dst).or_insert(p);
                added += 1;
                if added >= k {
                    break;
                }
            }
        }

        let finite: Vec<(usize, f32)> = scores.into_iter().filter(|&(_, s)| s.is_finite()).collect();
        select_top_k_usize(finite, k)
    }

    fn recommend_cold_start(
        &self,
        context: usize,
        profile_keys: &[Option<&str>],
        boost_keys: &[Option<&str>],
        k: usize,
        active: Option<&AHashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        let mut ordered: Vec<usize> = Vec::new();
        let mut seen: AHashSet<usize> = AHashSet::new();

        for (idx, tier) in self.profile_tiers.iter().enumerate() {
            if let Some(Some(key)) = profile_keys.get(idx)
                && let Some(items) = tier.rankings.get(*key)
            {
                for &it in items {
                    if !active.is_some_and(|act| !act.contains(&it)) && seen.insert(it) {
                        ordered.push(it);
                    }
                }
            }
        }

        let mut scores: AHashMap<usize, f32> = ordered
            .iter()
            .enumerate()
            .map(|(r, &it)| (it, 1.0 / (r + 1) as f32))
            .collect();

        for (idx, boost) in self.boost_profiles.iter().enumerate() {
            if boost.weight <= 0.0 {
                continue;
            }
            if let Some(Some(key)) = boost_keys.get(idx)
                && let Some(items) = boost.rankings.get(*key)
            {
                let mut rank = 0usize;
                for &it in items {
                    if active.is_some_and(|act| !act.contains(&it)) {
                        continue;
                    }
                    rank += 1;
                    *scores.entry(it).or_insert(0.0) += boost.weight / rank as f32;
                }
            }
        }

        if scores.len() < k {
            let prior_ctx = if self.context_prior_top.contains_key(&context) {
                context
            } else {
                0
            };
            if let Some(prior_top) = self.context_prior_top.get(&prior_ctx) {
                let mut rank = scores.len();
                for &(it, p) in prior_top {
                    if active.is_some_and(|act| !act.contains(&it)) || scores.contains_key(&it) {
                        continue;
                    }
                    rank += 1;
                    scores.insert(it, p / (1000.0 + rank as f32));
                    if scores.len() >= k {
                        break;
                    }
                }
            }
        }

        select_top_k_usize(scores.into_iter().collect(), k)
    }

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
        let run = |i: usize| {
            let u = users.and_then(|us| us.get(i).copied()).unwrap_or(0);
            let c = contexts.and_then(|cs| cs.get(i).copied()).unwrap_or(0);
            let p_refs: Vec<Option<&str>> = profile_keys
                .and_then(|pk| pk.get(i))
                .map(|row| row.iter().map(Option::as_deref).collect())
                .unwrap_or_default();
            let b_refs: Vec<Option<&str>> = boost_keys
                .and_then(|bk| bk.get(i))
                .map(|row| row.iter().map(Option::as_deref).collect())
                .unwrap_or_default();
            self.recommend(&prefixes[i], u, c, &p_refs, &b_refs, k, exclude_seen, active_items)
        };
        #[cfg(feature = "parallel")]
        return (0..prefixes.len()).into_par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return (0..prefixes.len()).map(run).collect();
    }

    pub fn predict_end_probability(&self, prefix: &[usize], context: usize) -> f32 {
        let Some(&last) = prefix.last() else {
            return 0.0;
        };
        if self.total_items == 0 {
            return 0.0;
        }
        const PRIOR: f64 = 5.0;
        let global_rate = self.total_sequences as f64 / self.total_items as f64;
        let len = prefix.len();

        let (g_r, g_e) = if len < self.reached_by_len.len() {
            (self.reached_by_len[len] as f64, self.ended_by_len[len] as f64)
        } else {
            (0.0, 0.0)
        };
        let len_rate = (g_e + PRIOR * global_rate) / (g_r + PRIOR);

        let ctx_rate = match (
            self.ctx_reached_by_len.get(&context),
            self.ctx_ended_by_len.get(&context),
        ) {
            (Some(cr), Some(ce)) if len < cr.len() => (ce[len] as f64 + PRIOR * len_rate) / (cr[len] as f64 + PRIOR),
            _ => len_rate,
        };

        let item_r = self.seen_item.get(&last).copied().unwrap_or(0) as f64;
        let item_e = self.ended_after_item.get(&last).copied().unwrap_or(0) as f64;
        let item_rate = (item_e + PRIOR * ctx_rate) / (item_r + PRIOR);

        (0.5 * (ctx_rate + item_rate)).clamp(0.0, 1.0) as f32
    }

    pub fn set_active_items(&mut self, active_items: Option<AHashSet<usize>>) {
        self.active_items = active_items;
    }

    pub fn eligible_items(&self) -> &[usize] {
        &self.eligible_items
    }

    pub fn n_items(&self) -> usize {
        self.n_items
    }
}

#[cfg(test)]
#[path = "transition_tests.rs"]
mod tests;
