//! Exact score attribution explanations and unordered/weighted set completion.

use std::cmp::Ordering;

use ahash::{AHashMap, AHashSet};

use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc};
use crate::recommend::graph_prior::SparsePrior;

/// Per-history-item additive contribution to a sparse or dense item-item score.
#[derive(Debug, Clone, PartialEq)]
pub struct ItemContribution {
    /// Contributing history item ID.
    pub item_id: i32,
    /// Aggregated user/session weight on `item_id`.
    pub history_weight: f32,
    /// Model edge weight `W[item_id, target_item]`.
    pub edge_weight: f32,
    /// Additive contribution `history_weight * edge_weight`.
    pub contribution: f32,
    /// Optional typed prior relation provenance `(relation_id, weight)` for `(item_id, target_item)`.
    pub relations: Vec<(u32, f32)>,
}

/// Per-latent-factor additive contribution to a factor-model dot product score.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorContribution {
    /// Latent factor index.
    pub factor_idx: usize,
    /// User factor coordinate value.
    pub user_val: f32,
    /// Item factor coordinate value.
    pub item_val: f32,
    /// Additive contribution `user_val * item_val`.
    pub contribution: f32,
}

/// Exact additive explanation of a predicted item score in terms of history items.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreExplanation {
    /// Explained target item ID.
    pub target_item: i32,
    /// Total predicted score before top-`k` truncation of contributions.
    pub total_score: f32,
    /// Additive bias term (`0.0` for pure item-item linear models).
    pub bias: f32,
    /// Remainder so `total_score ≈ bias + sum(contributions) + residual`.
    pub residual: f32,
    /// Top-`k` contributing history items in ranked order.
    pub contributions: Vec<ItemContribution>,
}

/// Exact additive explanation of a predicted item score in terms of latent factors.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorExplanation {
    /// Explained target item ID.
    pub target_item: i32,
    /// Total predicted score (`bias + sum_f user_vec[f] * item_vec[f]`).
    pub total_score: f32,
    /// Combined additive bias (`global_bias + user_bias + item_bias`).
    pub bias: f32,
    /// Remainder so `total_score ≈ bias + sum(contributions) + residual`.
    pub residual: f32,
    /// Top-`k` contributing latent factors in ranked order.
    pub contributions: Vec<FactorContribution>,
}

fn validate_indptr_len(indptr: &[i64], n_items: usize, name: &str) -> Result<()> {
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflows usize".into()))?;
    if indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "{name} length ({}) must equal n_items + 1 ({expected})",
            indptr.len()
        )));
    }
    Ok(())
}

fn aggregate_history(history_ids: &[i32], history_vals: &[f32], n_items: usize) -> Result<Vec<(i32, f64)>> {
    if history_ids.len() != history_vals.len() {
        return Err(Error::InvalidShape(format!(
            "history_ids length ({}) != history_vals length ({})",
            history_ids.len(),
            history_vals.len()
        )));
    }
    let mut acc: AHashMap<i32, f64> = AHashMap::with_capacity(history_ids.len());
    for (&id, &val) in history_ids.iter().zip(history_vals.iter()) {
        if id < 0 || (id as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "history item {id} out of bounds for n_items={n_items}"
            )));
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite history weight {val} for item {id}"
            )));
        }
        *acc.entry(id).or_insert(0.0) += val as f64;
    }
    let mut items: Vec<(i32, f64)> = acc.into_iter().collect();
    items.sort_unstable_by_key(|&(id, _)| id);
    Ok(items)
}

#[inline]
fn cmp_contrib_desc(a_val: f32, a_id: usize, b_val: f32, b_id: usize, sort_by_abs: bool) -> Ordering {
    let ka = if sort_by_abs { a_val.abs() } else { a_val };
    let kb = if sort_by_abs { b_val.abs() } else { b_val };
    match (ka.is_finite(), kb.is_finite()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a_id.cmp(&b_id),
        (true, true) => kb.total_cmp(&ka).then_with(|| a_id.cmp(&b_id)),
    }
}

/// Explain the predicted score `(x * W)[target_item]` for a sparse CSR item-item matrix.
///
/// Duplicate `history_ids` are aggregated by summing their weights (consistent with `x * W`).
/// Only rows of `W` referenced by `history_ids` are inspected via [`checked_csr_row`].
/// When `prior_provenance` is provided, each contribution's `relations` field is populated
/// with the typed edge provenance from `(item_id, target_item)`.
#[allow(clippy::too_many_arguments)]
pub fn explain_csr_score(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    history_ids: &[i32],
    history_vals: &[f32],
    target_item: usize,
    top_k: usize,
    sort_by_abs: bool,
    prior_provenance: Option<&SparsePrior>,
) -> Result<ScoreExplanation> {
    validate_indptr_len(w_indptr, n_items, "w_indptr")?;
    if target_item >= n_items {
        return Err(Error::InvalidIndex(format!(
            "target_item {target_item} out of bounds for n_items={n_items}"
        )));
    }
    let target_i32 = i32::try_from(target_item)
        .map_err(|_| Error::CapacityExceeded(format!("target_item ({target_item}) exceeds i32::MAX")))?;
    if let Some(prior) = prior_provenance
        && prior.n_items() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "prior_provenance n_items ({}) != n_items ({n_items})",
            prior.n_items()
        )));
    }

    let history = aggregate_history(history_ids, history_vals, n_items)?;
    let mut total_score = 0.0_f64;
    let mut contributions: Vec<ItemContribution> = Vec::new();

    for (item_id, x_i) in history {
        let row = item_id as usize;
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, row, n_items)?;
        if x_i == 0.0 {
            continue;
        }
        let mut edge_w = 0.0_f64;
        for (&col, &val) in cols.iter().zip(vals.iter()) {
            if col == target_i32 {
                edge_w += val as f64;
            }
        }
        if edge_w == 0.0 {
            continue;
        }
        let contrib = x_i * edge_w;
        if !contrib.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite contribution for ({item_id}, {target_item})"
            )));
        }
        total_score += contrib;
        let relations = prior_provenance
            .map(|p| p.relations_for_edge(row, target_item).to_vec())
            .unwrap_or_default();
        contributions.push(ItemContribution {
            item_id,
            history_weight: x_i as f32,
            edge_weight: edge_w as f32,
            contribution: contrib as f32,
            relations,
        });
    }

    if !total_score.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite total score for target_item {target_item}"
        )));
    }

    contributions.sort_unstable_by(|a, b| {
        cmp_contrib_desc(
            a.contribution,
            a.item_id as usize,
            b.contribution,
            b.item_id as usize,
            sort_by_abs,
        )
    });
    contributions.truncate(top_k);
    let displayed_sum: f64 = contributions.iter().map(|c| c.contribution as f64).sum();
    let residual = (total_score - displayed_sum) as f32;

    Ok(ScoreExplanation {
        target_item: target_i32,
        total_score: total_score as f32,
        bias: 0.0,
        residual,
        contributions,
    })
}

/// Explain the predicted score `(x * W)[target_item]` for a dense row-major EASE weight matrix.
#[allow(clippy::too_many_arguments)]
pub fn explain_dense_ease_score(
    weights: &[f32],
    n_items: usize,
    history_ids: &[i32],
    history_vals: &[f32],
    target_item: usize,
    top_k: usize,
    sort_by_abs: bool,
) -> Result<ScoreExplanation> {
    let expected = n_items
        .checked_mul(n_items)
        .ok_or_else(|| Error::CapacityExceeded("n_items * n_items overflows usize".into()))?;
    if weights.len() != expected {
        return Err(Error::InvalidShape(format!(
            "weights length ({}) != n_items * n_items ({expected})",
            weights.len()
        )));
    }
    if target_item >= n_items {
        return Err(Error::InvalidIndex(format!(
            "target_item {target_item} out of bounds for n_items={n_items}"
        )));
    }
    let target_i32 = i32::try_from(target_item)
        .map_err(|_| Error::CapacityExceeded(format!("target_item ({target_item}) exceeds i32::MAX")))?;

    let history = aggregate_history(history_ids, history_vals, n_items)?;
    let mut total_score = 0.0_f64;
    let mut contributions: Vec<ItemContribution> = Vec::new();

    for (item_id, x_i) in history {
        let edge_w = weights[item_id as usize * n_items + target_item];
        if !edge_w.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite dense weight at ({item_id}, {target_item})"
            )));
        }
        if x_i == 0.0 || edge_w == 0.0 {
            continue;
        }
        let contrib = x_i * (edge_w as f64);
        if !contrib.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite contribution for ({item_id}, {target_item})"
            )));
        }
        total_score += contrib;
        contributions.push(ItemContribution {
            item_id,
            history_weight: x_i as f32,
            edge_weight: edge_w,
            contribution: contrib as f32,
            relations: Vec::new(),
        });
    }

    if !total_score.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite total score for target_item {target_item}"
        )));
    }

    contributions.sort_unstable_by(|a, b| {
        cmp_contrib_desc(
            a.contribution,
            a.item_id as usize,
            b.contribution,
            b.item_id as usize,
            sort_by_abs,
        )
    });
    contributions.truncate(top_k);
    let displayed_sum: f64 = contributions.iter().map(|c| c.contribution as f64).sum();
    let residual = (total_score - displayed_sum) as f32;

    Ok(ScoreExplanation {
        target_item: target_i32,
        total_score: total_score as f32,
        bias: 0.0,
        residual,
        contributions,
    })
}

/// Explain a latent factor model score `global_bias + user_bias + item_bias + dot(user_vec, item_vec)`.
#[allow(clippy::too_many_arguments)]
pub fn explain_factor_score(
    user_vec: &[f32],
    item_vec: &[f32],
    target_item: usize,
    global_bias: f32,
    user_bias: f32,
    item_bias: f32,
    top_k: usize,
    sort_by_abs: bool,
) -> Result<FactorExplanation> {
    if user_vec.len() != item_vec.len() {
        return Err(Error::InvalidShape(format!(
            "user_vec length ({}) != item_vec length ({})",
            user_vec.len(),
            item_vec.len()
        )));
    }
    let target_i32 = i32::try_from(target_item)
        .map_err(|_| Error::CapacityExceeded(format!("target_item ({target_item}) exceeds i32::MAX")))?;
    if !global_bias.is_finite() || !user_bias.is_finite() || !item_bias.is_finite() {
        return Err(Error::InvalidParameter("bias terms must be finite".into()));
    }

    let bias_f64 = global_bias as f64 + user_bias as f64 + item_bias as f64;
    let mut dot_f64 = 0.0_f64;
    let mut contributions = Vec::with_capacity(user_vec.len());

    for (factor_idx, (&u, &v)) in user_vec.iter().zip(item_vec.iter()).enumerate() {
        if !u.is_finite() || !v.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite factor value at index {factor_idx}"
            )));
        }
        let contrib = (u as f64) * (v as f64);
        if !contrib.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite factor contribution at index {factor_idx}"
            )));
        }
        dot_f64 += contrib;
        contributions.push(FactorContribution {
            factor_idx,
            user_val: u,
            item_val: v,
            contribution: contrib as f32,
        });
    }

    let total_f64 = bias_f64 + dot_f64;
    if !total_f64.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite total factor score for target_item {target_item}"
        )));
    }

    contributions.sort_unstable_by(|a, b| {
        cmp_contrib_desc(a.contribution, a.factor_idx, b.contribution, b.factor_idx, sort_by_abs)
    });
    contributions.truncate(top_k);
    let displayed_sum: f64 = contributions.iter().map(|c| c.contribution as f64).sum();
    let residual = (total_f64 - bias_f64 - displayed_sum) as f32;

    Ok(FactorExplanation {
        target_item: target_i32,
        total_score: total_f64 as f32,
        bias: bias_f64 as f32,
        residual,
        contributions,
    })
}

/// Recommend top-`n` completion items from an unordered basket or weighted item history on a CSR graph.
///
/// - When `item_weights` is `None`, duplicate `item_ids` are deduplicated and each receives weight `1.0`.
/// - When `item_weights` is `Some(ws)`, duplicate `item_ids` sum their finite weights.
/// - Only rows referenced by `item_ids` are accessed via [`checked_csr_row`].
/// - When `positive_only` is `false`, exact zero and negative scores are eligible and ranked
///   deterministically with ascending-item-ID tie breaking (matching dense `x * W` scoring).
#[allow(clippy::too_many_arguments)]
pub fn recommend_from_items_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_ids: &[i32],
    item_weights: Option<&[f32]>,
    n: usize,
    exclude_input: bool,
    active_mask: Option<&[bool]>,
    positive_only: bool,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_indptr_len(w_indptr, n_items, "w_indptr")?;
    if let Some(ws) = item_weights
        && ws.len() != item_ids.len()
    {
        return Err(Error::InvalidShape(format!(
            "item_weights length ({}) != item_ids length ({})",
            ws.len(),
            item_ids.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask length ({}) != n_items ({n_items})",
            mask.len()
        )));
    }

    let mut input_weights: AHashMap<i32, f64> = AHashMap::with_capacity(item_ids.len());
    match item_weights {
        None => {
            for &id in item_ids {
                if id < 0 || (id as usize) >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item_id {id} out of bounds for n_items={n_items}"
                    )));
                }
                input_weights.entry(id).or_insert(1.0);
            }
        }
        Some(ws) => {
            for (&id, &w) in item_ids.iter().zip(ws.iter()) {
                if id < 0 || (id as usize) >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item_id {id} out of bounds for n_items={n_items}"
                    )));
                }
                if !w.is_finite() {
                    return Err(Error::NumericalFailure(format!(
                        "non-finite item weight {w} for item {id}"
                    )));
                }
                *input_weights.entry(id).or_insert(0.0) += w as f64;
            }
        }
    }

    if n == 0 || n_items == 0 || input_weights.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    // Iterate in ascending item ID order for deterministic accumulation.
    let mut unique_inputs: Vec<(i32, f64)> = input_weights.iter().map(|(&id, &w)| (id, w)).collect();
    unique_inputs.sort_unstable_by_key(|&(id, _)| id);

    let mut scores: AHashMap<i32, f64> = AHashMap::new();
    for (item_id, x_i) in unique_inputs {
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, item_id as usize, n_items)?;
        if x_i == 0.0 {
            continue;
        }
        for (&col, &val) in cols.iter().zip(vals.iter()) {
            *scores.entry(col).or_insert(0.0) += x_i * (val as f64);
        }
    }

    let is_eligible = |id: i32| -> bool {
        if exclude_input && input_weights.contains_key(&id) {
            return false;
        }
        active_mask.is_none_or(|m| m[id as usize])
    };

    let mut pos: Vec<(i32, f32)> = Vec::new();
    let mut neg: Vec<(i32, f32)> = Vec::new();
    let mut touched_nonzero_or_nonfinite: AHashSet<i32> = AHashSet::new();
    for (&id, &s) in &scores {
        if !is_eligible(id) {
            continue;
        }
        let sf = s as f32;
        if !sf.is_finite() {
            touched_nonzero_or_nonfinite.insert(id);
            continue;
        }
        if sf > 0.0 {
            touched_nonzero_or_nonfinite.insert(id);
            pos.push((id, sf));
        } else if !positive_only && sf < 0.0 {
            touched_nonzero_or_nonfinite.insert(id);
            neg.push((id, sf));
        }
    }

    let mut result: Vec<(i32, f32)>;
    if positive_only || pos.len() >= n {
        if pos.len() > n {
            pos.select_nth_unstable_by(n - 1, cmp_score_desc);
            pos.truncate(n);
        }
        pos.sort_unstable_by(cmp_score_desc);
        result = pos;
    } else {
        // Need zero-scored (untouched or cancelled) and possibly negative items to fill n.
        pos.sort_unstable_by(cmp_score_desc);
        result = pos;
        let remaining = n - result.len();
        let mut zeros_added = 0usize;
        for idx in 0..n_items {
            if zeros_added >= remaining {
                break;
            }
            let id = idx as i32;
            if is_eligible(id) && !touched_nonzero_or_nonfinite.contains(&id) {
                result.push((id, 0.0));
                zeros_added += 1;
            }
        }
        if result.len() < n && !neg.is_empty() {
            let need = n - result.len();
            if neg.len() > need {
                neg.select_nth_unstable_by(need - 1, cmp_score_desc);
                neg.truncate(need);
            }
            neg.sort_unstable_by(cmp_score_desc);
            result.extend(neg);
        }
    }

    Ok(result.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recommend::graph_prior::RowNorm;

    #[test]
    fn explain_csr_aggregates_duplicates_tracks_residual_and_provenance() {
        // 3 items: 0->2 (1.5), 1->2 (2.0), 2->0 (0.5)
        let indptr = [0_i64, 1, 2, 3];
        let indices = [2_i32, 2, 0];
        let data = [1.5_f32, 2.0, 0.5];
        let prior = SparsePrior::from_edges(
            3,
            &[0, 0],
            &[2, 2],
            &[0.5, 1.0],
            Some(&[7, 3]),
            None,
            true,
            RowNorm::None,
        )
        .unwrap();

        // Item 0 appears twice (1.0 + 0.5 = 1.5 -> 2.25); item 1 appears once (0.5 -> 1.0).
        let exp = explain_csr_score(
            &indptr,
            &indices,
            &data,
            3,
            &[0, 1, 0],
            &[1.0, 0.5, 0.5],
            2,
            1,
            true,
            Some(&prior),
        )
        .unwrap();

        assert_eq!(exp.target_item, 2);
        assert_eq!(exp.bias, 0.0);
        assert!((exp.total_score - 3.25).abs() < 1e-6);
        assert_eq!(exp.contributions.len(), 1);
        assert_eq!(exp.contributions[0].item_id, 0);
        assert!((exp.contributions[0].history_weight - 1.5).abs() < 1e-6);
        assert!((exp.contributions[0].edge_weight - 1.5).abs() < 1e-6);
        assert!((exp.contributions[0].contribution - 2.25).abs() < 1e-6);
        assert_eq!(exp.contributions[0].relations, vec![(3, 1.0), (7, 0.5)]);
        assert!((exp.residual - 1.0).abs() < 1e-6);
        let displayed: f32 = exp.contributions.iter().map(|c| c.contribution).sum();
        assert!((exp.total_score - (exp.bias + displayed + exp.residual)).abs() < 1e-6);
    }

    #[test]
    fn explain_dense_ease_and_sort_by_abs() {
        // 3x3 dense weights: W[0, 2] = -3.0, W[1, 2] = 1.0
        let w = [
            0.0_f32, 0.0, -3.0, // row 0
            0.0, 0.0, 1.0, // row 1
            0.0, 0.0, 0.0, // row 2
        ];
        let by_abs = explain_dense_ease_score(&w, 3, &[0, 1], &[1.0, 2.0], 2, 1, true).unwrap();
        assert!((by_abs.total_score - (-1.0)).abs() < 1e-6);
        assert_eq!(by_abs.contributions[0].item_id, 0);
        assert!((by_abs.contributions[0].contribution - (-3.0)).abs() < 1e-6);
        assert!((by_abs.residual - 2.0).abs() < 1e-6);

        let by_signed = explain_dense_ease_score(&w, 3, &[0, 1], &[1.0, 2.0], 2, 1, false).unwrap();
        assert_eq!(by_signed.contributions[0].item_id, 1);
        assert!((by_signed.contributions[0].contribution - 2.0).abs() < 1e-6);
        assert!((by_signed.residual - (-3.0)).abs() < 1e-6);
    }

    #[test]
    fn explain_factor_score_exact_residual() {
        let u = [2.0_f32, -3.0, 0.5];
        let v = [1.5_f32, 2.0, 4.0];
        // dot = 3.0 - 6.0 + 2.0 = -1.0; bias = 0.5 + 0.25 + (-0.1) = 0.65; total = -0.35
        let exp = explain_factor_score(&u, &v, 7, 0.5, 0.25, -0.1, 2, true).unwrap();
        assert_eq!(exp.target_item, 7);
        assert!((exp.bias - 0.65).abs() < 1e-6);
        assert!((exp.total_score - (-0.35)).abs() < 1e-6);
        assert_eq!(exp.contributions.len(), 2);
        assert_eq!(exp.contributions[0].factor_idx, 1);
        assert!((exp.contributions[0].contribution - (-6.0)).abs() < 1e-6);
        assert_eq!(exp.contributions[1].factor_idx, 0);
        assert!((exp.contributions[1].contribution - 3.0).abs() < 1e-6);
        assert!((exp.residual - 2.0).abs() < 1e-6);
        let displayed: f32 = exp.contributions.iter().map(|c| c.contribution).sum();
        assert!((exp.total_score - (exp.bias + displayed + exp.residual)).abs() < 1e-6);
        assert!(explain_factor_score(&[1.0], &[1.0, 2.0], 0, 0.0, 0.0, 0.0, 1, true).is_err());
    }

    #[test]
    fn recommend_from_items_basket_weighted_and_non_positive() {
        // Row 0 -> 1 (0.5), 2 (1.0), 3 (-0.5)
        // Row 1 -> 2 (0.4), 4 (0.2)
        // Item 4 untouched by row 0; item 5 untouched by all.
        let indptr = [0_i64, 3, 5, 5, 5, 5, 5];
        let indices = [1_i32, 2, 3, 2, 4];
        let data = [0.5_f32, 1.0, -0.5, 0.4, 0.2];

        // Unordered basket deduplicates duplicate item 0 (weight stays 1.0).
        let (ids, scores) =
            recommend_from_items_csr(&indptr, &indices, &data, 6, &[0, 0, 1], None, 5, true, None, true).unwrap();
        assert_eq!(ids, vec![2, 4]);
        assert!((scores[0] - 1.4).abs() < 1e-6);
        assert!((scores[1] - 0.2).abs() < 1e-6);

        // Weighted history sums duplicate item 0 (0.5 + 1.5 = 2.0).
        let (w_ids, w_scores) = recommend_from_items_csr(
            &indptr,
            &indices,
            &data,
            6,
            &[0, 0],
            Some(&[0.5, 1.5]),
            5,
            true,
            Some(&[true, false, true, true, true, true]),
            false,
        )
        .unwrap();
        // Item 0 excluded, item 1 masked out -> 2 (+2.0), 4 (0.0), 5 (0.0), 3 (-1.0)
        assert_eq!(w_ids, vec![2, 4, 5, 3]);
        assert!((w_scores[0] - 2.0).abs() < 1e-6);
        assert_eq!(w_scores[1], 0.0);
        assert_eq!(w_scores[2], 0.0);
        assert!((w_scores[3] - (-1.0)).abs() < 1e-6);

        assert!(
            recommend_from_items_csr(
                &indptr,
                &indices,
                &data,
                6,
                &[0],
                Some(&[1.0, 2.0]),
                2,
                true,
                None,
                true
            )
            .is_err()
        );
    }
}
