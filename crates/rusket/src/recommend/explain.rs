use std::cmp::Ordering;

use ahash::{AHashMap, AHashSet};

use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc};
use crate::recommend::graph_prior::SparsePrior;

#[derive(Debug, Clone, PartialEq)]
pub struct ItemContribution {
    pub item_id: i32,
    pub history_weight: f32,
    pub edge_weight: f32,
    pub contribution: f32,
    pub relations: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorContribution {
    pub factor_idx: usize,
    pub user_val: f32,
    pub item_val: f32,
    pub contribution: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreExplanation {
    pub target_item: i32,
    pub total_score: f32,
    pub bias: f32,
    pub residual: f32,
    pub contributions: Vec<ItemContribution>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorExplanation {
    pub target_item: i32,
    pub total_score: f32,
    pub bias: f32,
    pub residual: f32,
    pub contributions: Vec<FactorContribution>,
}

fn check_indptr_size(indptr: &[i64], n_items: usize, name: &str) -> Result<()> {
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

fn sum_history_weights(ids: &[i32], vals: &[f32], n_items: usize) -> Result<Vec<(i32, f64)>> {
    if ids.len() != vals.len() {
        return Err(Error::InvalidShape(format!(
            "history_ids length ({}) != history_vals length ({})",
            ids.len(),
            vals.len()
        )));
    }
    let mut totals: AHashMap<i32, f64> = AHashMap::with_capacity(ids.len());
    for (&id, &w) in ids.iter().zip(vals) {
        if id < 0 || (id as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "history item {id} out of bounds for n_items={n_items}"
            )));
        }
        if !w.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite history weight {w} for item {id}"
            )));
        }
        *totals.entry(id).or_insert(0.0) += w as f64;
    }
    let mut out: Vec<(i32, f64)> = totals.into_iter().collect();
    out.sort_unstable_by_key(|&(id, _)| id);
    Ok(out)
}

#[inline]
fn order_contrib(a_val: f32, a_key: usize, b_val: f32, b_key: usize, by_abs: bool) -> Ordering {
    let ka = if by_abs { a_val.abs() } else { a_val };
    let kb = if by_abs { b_val.abs() } else { b_val };
    match (ka.is_finite(), kb.is_finite()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a_key.cmp(&b_key),
        (true, true) => kb.total_cmp(&ka).then_with(|| a_key.cmp(&b_key)),
    }
}

fn finalize_item_explanation(
    target_i32: i32,
    total_score: f64,
    mut contributions: Vec<ItemContribution>,
    top_k: usize,
    sort_by_abs: bool,
) -> Result<ScoreExplanation> {
    if !total_score.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite total score for target_item {target_i32}"
        )));
    }
    contributions.sort_unstable_by(|a, b| {
        order_contrib(
            a.contribution,
            a.item_id as usize,
            b.contribution,
            b.item_id as usize,
            sort_by_abs,
        )
    });
    contributions.truncate(top_k);
    let shown: f64 = contributions.iter().map(|c| c.contribution as f64).sum();
    Ok(ScoreExplanation {
        target_item: target_i32,
        total_score: total_score as f32,
        bias: 0.0,
        residual: (total_score - shown) as f32,
        contributions,
    })
}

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
    check_indptr_size(w_indptr, n_items, "w_indptr")?;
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

    let history = sum_history_weights(history_ids, history_vals, n_items)?;
    let mut total_score = 0.0f64;
    let mut contributions = Vec::new();

    for (item_id, x_i) in history {
        let row = item_id as usize;
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, row, n_items)?;
        if x_i == 0.0 {
            continue;
        }
        let mut edge_w = 0.0f64;
        for (&c, &v) in cols.iter().zip(vals) {
            if c == target_i32 {
                edge_w += v as f64;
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

    finalize_item_explanation(target_i32, total_score, contributions, top_k, sort_by_abs)
}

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

    let history = sum_history_weights(history_ids, history_vals, n_items)?;
    let mut total_score = 0.0f64;
    let mut contributions = Vec::new();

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
        let contrib = x_i * edge_w as f64;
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

    finalize_item_explanation(target_i32, total_score, contributions, top_k, sort_by_abs)
}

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

    let bias_sum = global_bias as f64 + user_bias as f64 + item_bias as f64;
    let mut dot_sum = 0.0f64;
    let mut contributions = Vec::with_capacity(user_vec.len());

    for (factor_idx, (&u, &v)) in user_vec.iter().zip(item_vec).enumerate() {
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
        dot_sum += contrib;
        contributions.push(FactorContribution {
            factor_idx,
            user_val: u,
            item_val: v,
            contribution: contrib as f32,
        });
    }

    let total = bias_sum + dot_sum;
    if !total.is_finite() {
        return Err(Error::NumericalFailure(format!(
            "non-finite total factor score for target_item {target_item}"
        )));
    }

    contributions.sort_unstable_by(|a, b| {
        order_contrib(a.contribution, a.factor_idx, b.contribution, b.factor_idx, sort_by_abs)
    });
    contributions.truncate(top_k);
    let shown: f64 = contributions.iter().map(|c| c.contribution as f64).sum();

    Ok(FactorExplanation {
        target_item: target_i32,
        total_score: total as f32,
        bias: bias_sum as f32,
        residual: (total - bias_sum - shown) as f32,
        contributions,
    })
}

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
    check_indptr_size(w_indptr, n_items, "w_indptr")?;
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

    let mut input_map: AHashMap<i32, f64> = AHashMap::with_capacity(item_ids.len());
    match item_weights {
        None => {
            for &id in item_ids {
                if id < 0 || (id as usize) >= n_items {
                    return Err(Error::InvalidIndex(format!(
                        "item_id {id} out of bounds for n_items={n_items}"
                    )));
                }
                input_map.entry(id).or_insert(1.0);
            }
        }
        Some(ws) => {
            for (&id, &w) in item_ids.iter().zip(ws) {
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
                *input_map.entry(id).or_insert(0.0) += w as f64;
            }
        }
    }

    if n == 0 || n_items == 0 || input_map.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut ordered_inputs: Vec<(i32, f64)> = input_map.iter().map(|(&id, &w)| (id, w)).collect();
    ordered_inputs.sort_unstable_by_key(|&(id, _)| id);

    let mut acc: AHashMap<i32, f64> = AHashMap::new();
    for (item_id, x_i) in ordered_inputs {
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, item_id as usize, n_items)?;
        if x_i == 0.0 {
            continue;
        }
        for (&col, &val) in cols.iter().zip(vals) {
            *acc.entry(col).or_insert(0.0) += x_i * val as f64;
        }
    }

    let eligible = |id: i32| -> bool {
        !(exclude_input && input_map.contains_key(&id)) && active_mask.is_none_or(|m| m[id as usize])
    };

    let mut pos: Vec<(i32, f32)> = Vec::new();
    let mut neg: Vec<(i32, f32)> = Vec::new();
    let mut non_zero_or_bad: AHashSet<i32> = AHashSet::new();

    for (&id, &raw) in &acc {
        if !eligible(id) {
            continue;
        }
        let s = raw as f32;
        if !s.is_finite() {
            non_zero_or_bad.insert(id);
        } else if s > 0.0 {
            non_zero_or_bad.insert(id);
            pos.push((id, s));
        } else if !positive_only && s < 0.0 {
            non_zero_or_bad.insert(id);
            neg.push((id, s));
        }
    }

    if positive_only || pos.len() >= n {
        if pos.len() > n {
            pos.select_nth_unstable_by(n - 1, cmp_score_desc);
            pos.truncate(n);
        }
        pos.sort_unstable_by(cmp_score_desc);
        return Ok(pos.into_iter().unzip());
    }

    pos.sort_unstable_by(cmp_score_desc);
    let mut chosen = pos;
    for idx in 0..n_items {
        if chosen.len() >= n {
            break;
        }
        let id = idx as i32;
        if eligible(id) && !non_zero_or_bad.contains(&id) {
            chosen.push((id, 0.0));
        }
    }
    if chosen.len() < n && !neg.is_empty() {
        let rem = n - chosen.len();
        if neg.len() > rem {
            neg.select_nth_unstable_by(rem - 1, cmp_score_desc);
            neg.truncate(rem);
        }
        neg.sort_unstable_by(cmp_score_desc);
        chosen.extend(neg);
    }

    Ok(chosen.into_iter().unzip())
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
