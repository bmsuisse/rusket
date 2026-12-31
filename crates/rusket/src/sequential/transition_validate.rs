use ahash::AHashMap;

use super::NextItemTransitionModel;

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
            for (k, items) in rankings {
                if items.iter().any(|&i| i >= self.n_items) {
                    return Err(format!("{kind} key {k:?} contains out-of-bounds item"));
                }
            }
            Ok(())
        };
        if let Some(&item) = self.eligible_items.iter().find(|&&i| i >= self.n_items) {
            return Err(format!(
                "NextItemTransitionModel eligible item {item} out of bounds for n_items={}",
                self.n_items
            ));
        }
        for (&src, targets) in &self.transitions {
            if src >= self.n_items {
                return Err(format!("transition source item {src} out of bounds"));
            }
            check_pairs(targets, false, "transition target")?;
        }
        for (&(first, last), targets) in &self.first_links {
            if first >= self.n_items || last >= self.n_items {
                return Err("first_links key item out of bounds".into());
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
}
