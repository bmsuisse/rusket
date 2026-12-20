//! Single-pass ranking metrics: precision@k, recall@k, hit-rate@k, and NDCG@k.

use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};

/// Per-user batched evaluation metrics returned by [`metrics_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchMetrics {
    /// Per-user NDCG@k values.
    pub ndcg: Vec<f32>,
    /// Per-user Hit Rate@k values (`1.0` if at least one hit, else `0.0`).
    pub hit_rate: Vec<f32>,
    /// Per-user Precision@k values.
    pub precision: Vec<f32>,
    /// Per-user Recall@k values.
    pub recall: Vec<f32>,
}

/// Precompute `1.0 / log2(2 + i)` for `i in 0..k`.
#[inline]
fn build_discount_table(k: usize) -> Vec<f32> {
    (0..k).map(|i| 1.0 / (2.0 + i as f32).log2()).collect()
}

/// Compute `(ndcg, hit_rate, precision, recall)` in a single pass for one user.
///
/// Uses a single [`AHashSet`] for the user's relevant items and a shared
/// precomputed `log2` discount table.
#[inline]
fn all_metrics_single_pass(actual: &[i32], predicted: &[i32], k: usize, discounts: &[f32]) -> (f32, f32, f32, f32) {
    if actual.is_empty() || k == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let k_actual = k.min(predicted.len());
    if k_actual == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mut actual_set: AHashSet<i32> = AHashSet::with_capacity(actual.len());
    for &item in actual {
        actual_set.insert(item);
    }
    let n_rel = actual_set.len();
    if n_rel == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mut hits = 0usize;
    let mut dcg = 0.0f32;
    if actual.len() <= 8 && k_actual <= 16 {
        // Allocation-free fast path for typical small-k / small-relevance evaluations.
        for (i, &item) in predicted[..k_actual].iter().enumerate() {
            if actual_set.contains(&item) && !predicted[..i].contains(&item) {
                hits += 1;
                let disc = if i < discounts.len() {
                    discounts[i]
                } else {
                    1.0 / (2.0 + i as f32).log2()
                };
                dcg += disc;
            }
        }
    } else {
        let mut seen_pred: AHashSet<i32> = AHashSet::with_capacity(k_actual);
        for (i, &item) in predicted[..k_actual].iter().enumerate() {
            if seen_pred.insert(item) && actual_set.contains(&item) {
                hits += 1;
                let disc = if i < discounts.len() {
                    discounts[i]
                } else {
                    1.0 / (2.0 + i as f32).log2()
                };
                dcg += disc;
            }
        }
    }

    let idcg_len = k_actual.min(n_rel);
    let mut idcg = 0.0f32;
    for i in 0..idcg_len {
        idcg += if i < discounts.len() {
            discounts[i]
        } else {
            1.0 / (2.0 + i as f32).log2()
        };
    }

    let ndcg = if idcg == 0.0 { 0.0 } else { dcg / idcg };
    let hit_rate = if hits > 0 { 1.0 } else { 0.0 };
    let precision = hits as f32 / k as f32;
    let recall = hits as f32 / n_rel as f32;
    (ndcg, hit_rate, precision, recall)
}

/// Compute Precision@k for a single user (duplicate predictions are counted at most once).
pub fn precision_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    if actual.is_empty() || k == 0 {
        return 0.0;
    }
    let k_actual = k.min(predicted.len());
    if k_actual == 0 {
        return 0.0;
    }
    let actual_set: AHashSet<i32> = actual.iter().copied().collect();
    let mut seen_pred: AHashSet<i32> = AHashSet::with_capacity(k_actual);
    let hits = predicted[..k_actual]
        .iter()
        .filter(|&&i| seen_pred.insert(i) && actual_set.contains(&i))
        .count();
    hits as f32 / k as f32
}

/// Compute Recall@k for a single user (duplicate predictions are counted at most once).
pub fn recall_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    if actual.is_empty() || k == 0 {
        return 0.0;
    }
    let k_actual = k.min(predicted.len());
    if k_actual == 0 {
        return 0.0;
    }
    let actual_set: AHashSet<i32> = actual.iter().copied().collect();
    let mut seen_pred: AHashSet<i32> = AHashSet::with_capacity(k_actual);
    let hits = predicted[..k_actual]
        .iter()
        .filter(|&&i| seen_pred.insert(i) && actual_set.contains(&i))
        .count();
    hits as f32 / actual_set.len() as f32
}

/// Compute Hit Rate@k for a single user (`1.0` if any hit in top `k`, else `0.0`).
pub fn hit_rate_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    if actual.is_empty() || k == 0 {
        return 0.0;
    }
    let k_actual = k.min(predicted.len());
    if k_actual == 0 {
        return 0.0;
    }
    let actual_set: AHashSet<i32> = actual.iter().copied().collect();
    if predicted[..k_actual].iter().any(|i| actual_set.contains(i)) {
        1.0
    } else {
        0.0
    }
}

/// Compute NDCG@k (binary relevance) for a single user.
pub fn ndcg_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    let discounts = build_discount_table(k.min(predicted.len()));
    all_metrics_single_pass(actual, predicted, k, &discounts).0
}

/// Compute NDCG@k, Hit Rate@k, Precision@k, and Recall@k for a batch of users in a single pass.
///
/// Ground-truth items are supplied in CSR layout (`actual_indptr`, `actual_flat`),
/// and predictions as a row-major `(n_users, row_width)` slice where negative values
/// act as end-of-row padding sentinels.
pub fn metrics_batch(
    actual_indptr: &[i64],
    actual_flat: &[i32],
    pred: &[i32],
    n_users: usize,
    row_width: usize,
    k: usize,
) -> Result<BatchMetrics> {
    let expected_indptr = n_users
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_users + 1 overflows usize".into()))?;
    if actual_indptr.len() != expected_indptr {
        return Err(Error::InvalidSparseMatrix(format!(
            "actual_indptr length {} does not match n_users + 1 ({expected_indptr})",
            actual_indptr.len()
        )));
    }
    let expected_pred = n_users
        .checked_mul(row_width)
        .ok_or_else(|| Error::CapacityExceeded("prediction matrix size overflows usize".into()))?;
    if pred.len() != expected_pred {
        return Err(Error::InvalidShape(format!(
            "pred length {} does not match n_users * row_width ({n_users} * {row_width} = {expected_pred})",
            pred.len()
        )));
    }

    let flat_len = actual_flat.len() as i64;
    for (u, w) in actual_indptr.windows(2).enumerate() {
        if w[0] < 0 || w[1] < w[0] || w[1] > flat_len {
            return Err(Error::InvalidSparseMatrix(format!(
                "actual_indptr invalid at user {u}: ({}, {}) for actual_flat len {flat_len}",
                w[0], w[1]
            )));
        }
    }

    if n_users == 0 {
        return Ok(BatchMetrics {
            ndcg: Vec::new(),
            hit_rate: Vec::new(),
            precision: Vec::new(),
            recall: Vec::new(),
        });
    }

    let discounts = build_discount_table(k.min(row_width));

    let eval_user = |u: usize| -> (f32, f32, f32, f32) {
        let a_start = actual_indptr[u] as usize;
        let a_end = actual_indptr[u + 1] as usize;
        let actual = &actual_flat[a_start..a_end];

        let p_start = u * row_width;
        let p_row = &pred[p_start..p_start + row_width];
        let valid_len = p_row.iter().position(|&x| x < 0).unwrap_or(row_width);
        let predicted = &p_row[..valid_len];

        all_metrics_single_pass(actual, predicted, k, &discounts)
    };

    #[cfg(feature = "parallel")]
    let per_user: Vec<(f32, f32, f32, f32)> = (0..n_users).into_par_iter().map(eval_user).collect();
    #[cfg(not(feature = "parallel"))]
    let per_user: Vec<(f32, f32, f32, f32)> = (0..n_users).map(eval_user).collect();

    let mut ndcg = Vec::with_capacity(n_users);
    let mut hit_rate = Vec::with_capacity(n_users);
    let mut precision = Vec::with_capacity(n_users);
    let mut recall = Vec::with_capacity(n_users);
    for (n_, h_, p_, r_) in per_user {
        ndcg.push(n_);
        hit_rate.push(h_);
        precision.push(p_);
        recall.push(r_);
    }

    Ok(BatchMetrics {
        ndcg,
        hit_rate,
        precision,
        recall,
    })
}
