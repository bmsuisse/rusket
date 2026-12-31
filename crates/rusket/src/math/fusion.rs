//! Reciprocal Rank Fusion (RRF) and ranking combination helpers.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::math::scoring::cmp_score_desc;

/// Combine multiple ranked item lists using weighted Reciprocal Rank Fusion.
///
/// For each list `m` with weight `w_m` (default `1.0`) and 1-based rank `r`
/// (first occurrence per item within list `m`), adds `w_m / (rrf_k + r)`.
///
/// Results are sorted descending by fused score with deterministic ascending
/// item-ID tie breaking and truncated to `top_n`.
pub fn rrf_fuse(
    rankings: &[&[i32]],
    weights: Option<&[f32]>,
    rrf_k: f32,
    top_n: usize,
) -> Result<(Vec<i32>, Vec<f32>)> {
    if !rrf_k.is_finite() || rrf_k <= 0.0 {
        return Err(Error::InvalidParameter("rrf_k must be finite and > 0".into()));
    }
    if let Some(ws) = weights {
        if ws.len() != rankings.len() {
            return Err(Error::InvalidShape(format!(
                "weights length ({}) must match rankings length ({})",
                ws.len(),
                rankings.len()
            )));
        }
        if ws.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(Error::InvalidParameter(
                "all RRF weights must be finite and >= 0".into(),
            ));
        }
    }
    if top_n == 0 || rankings.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut scores: HashMap<i32, f64> = HashMap::new();
    let k_f64 = rrf_k as f64;
    let mut seen_in_list: HashMap<i32, usize> = HashMap::new();

    for (list_idx, ranking) in rankings.iter().enumerate() {
        let w = weights.map_or(1.0f64, |ws| ws[list_idx] as f64);
        if w == 0.0 {
            continue;
        }
        seen_in_list.clear();
        let mut rank = 0usize;
        for &item_id in *ranking {
            if item_id < 0 {
                continue;
            }
            if seen_in_list.contains_key(&item_id) {
                continue;
            }
            rank += 1;
            seen_in_list.insert(item_id, rank);
            *scores.entry(item_id).or_insert(0.0) += w / (k_f64 + rank as f64);
        }
    }

    let mut ranked: Vec<(i32, f32)> = scores
        .into_iter()
        .filter_map(|(id, s)| {
            let sf = s as f32;
            sf.is_finite().then_some((id, sf))
        })
        .collect();

    if ranked.len() > top_n {
        ranked.select_nth_unstable_by(top_n - 1, cmp_score_desc);
        ranked.truncate(top_n);
    }
    ranked.sort_unstable_by(cmp_score_desc);
    Ok(ranked.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_fuse_exact_and_deduplicates_within_list() {
        let r1 = [10, 20, 10, 30];
        let r2 = [20, 10, 40];
        let (ids, scores) = rrf_fuse(&[&r1, &r2], Some(&[1.0, 2.0]), 60.0, 4).unwrap();
        // item 20: 1/62 + 2/61; item 10: 1/61 + 2/62; item 30: 1/63; item 40: 2/63
        assert_eq!(ids[0], 20);
        assert_eq!(ids[1], 10);
        assert_eq!(ids[2], 40);
        assert_eq!(ids[3], 30);
        assert!((scores[0] - (1.0 / 62.0 + 2.0 / 61.0)).abs() < 1e-6);
        assert!((scores[1] - (1.0 / 61.0 + 2.0 / 62.0)).abs() < 1e-6);
    }

    #[test]
    fn rrf_fuse_tie_breaks_ascending_and_validates() {
        let r1 = [5, 2];
        let r2 = [2, 5];
        let (ids, _) = rrf_fuse(&[&r1, &r2], None, 60.0, 2).unwrap();
        assert_eq!(ids, vec![2, 5]);
        assert!(rrf_fuse(&[&r1], None, 0.0, 2).is_err());
        assert!(rrf_fuse(&[&r1], Some(&[-1.0]), 60.0, 2).is_err());
        assert!(rrf_fuse(&[&r1], Some(&[1.0, 1.0]), 60.0, 2).is_err());
    }
}
