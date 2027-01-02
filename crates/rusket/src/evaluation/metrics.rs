use ahash::AHashSet;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct BatchMetrics {
    pub ndcg: Vec<f32>,
    pub hit_rate: Vec<f32>,
    pub precision: Vec<f32>,
    pub recall: Vec<f32>,
}

#[inline]
fn discount_table(len: usize) -> Vec<f32> {
    (0..len).map(|rank| 1.0 / (rank as f32 + 2.0).log2()).collect()
}

#[inline]
fn discount_at(rank: usize, table: &[f32]) -> f32 {
    table
        .get(rank)
        .copied()
        .unwrap_or_else(|| 1.0 / (rank as f32 + 2.0).log2())
}

// Counts unique predicted items in top-k that belong to `actual`, returning `(hits, unique_actual)`.
fn count_unique_hits(actual: &[i32], predicted: &[i32], k: usize) -> (usize, usize) {
    let cutoff = k.min(predicted.len());
    if actual.is_empty() || cutoff == 0 {
        return (0, 0);
    }
    let truth: AHashSet<i32> = actual.iter().copied().collect();
    let mut visited = AHashSet::with_capacity(cutoff);
    let mut hits = 0usize;
    for &item in &predicted[..cutoff] {
        if visited.insert(item) && truth.contains(&item) {
            hits += 1;
        }
    }
    (hits, truth.len())
}

fn score_single_user(actual: &[i32], predicted: &[i32], k: usize, discounts: &[f32]) -> (f32, f32, f32, f32) {
    let cutoff = k.min(predicted.len());
    if actual.is_empty() || cutoff == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let truth: AHashSet<i32> = actual.iter().copied().collect();
    let n_rel = truth.len();
    if n_rel == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let top_pred = &predicted[..cutoff];
    let mut hits = 0usize;
    let mut dcg = 0.0f32;

    if actual.len() <= 8 && cutoff <= 16 {
        // Avoid allocating a second hash set for small evaluation cutoffs.
        for (rank, &item) in top_pred.iter().enumerate() {
            if truth.contains(&item) && !top_pred[..rank].contains(&item) {
                hits += 1;
                dcg += discount_at(rank, discounts);
            }
        }
    } else {
        let mut seen = AHashSet::with_capacity(cutoff);
        for (rank, &item) in top_pred.iter().enumerate() {
            if seen.insert(item) && truth.contains(&item) {
                hits += 1;
                dcg += discount_at(rank, discounts);
            }
        }
    }

    let idcg: f32 = (0..k.min(n_rel)).map(|r| discount_at(r, discounts)).sum();
    let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };
    let hr = if hits > 0 { 1.0 } else { 0.0 };
    let prec = hits as f32 / k as f32;
    let rec = hits as f32 / n_rel as f32;
    (ndcg, hr, prec, rec)
}

pub fn precision_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    if k == 0 {
        return 0.0;
    }
    let (hits, n_rel) = count_unique_hits(actual, predicted, k);
    if n_rel == 0 { 0.0 } else { hits as f32 / k as f32 }
}

pub fn recall_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    let (hits, n_rel) = count_unique_hits(actual, predicted, k);
    if n_rel == 0 { 0.0 } else { hits as f32 / n_rel as f32 }
}

pub fn hit_rate_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    let cutoff = k.min(predicted.len());
    if actual.is_empty() || cutoff == 0 {
        return 0.0;
    }
    let truth: AHashSet<i32> = actual.iter().copied().collect();
    if predicted[..cutoff].iter().any(|item| truth.contains(item)) {
        1.0
    } else {
        0.0
    }
}

pub fn ndcg_at_k(actual: &[i32], predicted: &[i32], k: usize) -> f32 {
    let discounts = discount_table(k.min(predicted.len()));
    score_single_user(actual, predicted, k, &discounts).0
}

// Negative values in `pred` rows mark end-of-row padding.
pub fn metrics_batch(
    actual_indptr: &[i64],
    actual_flat: &[i32],
    pred: &[i32],
    n_users: usize,
    row_width: usize,
    k: usize,
) -> Result<BatchMetrics> {
    let need_indptr = n_users
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_users + 1 overflows usize".into()))?;
    if actual_indptr.len() != need_indptr {
        return Err(Error::InvalidSparseMatrix(format!(
            "actual_indptr len {} != n_users + 1 ({need_indptr})",
            actual_indptr.len()
        )));
    }
    let need_pred = n_users
        .checked_mul(row_width)
        .ok_or_else(|| Error::CapacityExceeded("pred buffer size overflows usize".into()))?;
    if pred.len() != need_pred {
        return Err(Error::InvalidShape(format!(
            "pred len {} != n_users * row_width ({need_pred})",
            pred.len()
        )));
    }

    let flat_bound = actual_flat.len() as i64;
    for (u, pair) in actual_indptr.windows(2).enumerate() {
        if pair[0] < 0 || pair[1] < pair[0] || pair[1] > flat_bound {
            return Err(Error::InvalidSparseMatrix(format!(
                "invalid actual_indptr range [{}, {}) at user {u} (actual_flat len {flat_bound})",
                pair[0], pair[1]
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

    let discounts = discount_table(k.min(row_width));
    let eval_row = |u: usize| {
        let lo = actual_indptr[u] as usize;
        let hi = actual_indptr[u + 1] as usize;
        let row = &pred[u * row_width..(u + 1) * row_width];
        let valid = row.iter().position(|&v| v < 0).unwrap_or(row_width);
        score_single_user(&actual_flat[lo..hi], &row[..valid], k, &discounts)
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<(f32, f32, f32, f32)> = (0..n_users).into_par_iter().map(eval_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<(f32, f32, f32, f32)> = (0..n_users).map(eval_row).collect();

    let mut ndcg = Vec::with_capacity(n_users);
    let mut hit_rate = Vec::with_capacity(n_users);
    let mut precision = Vec::with_capacity(n_users);
    let mut recall = Vec::with_capacity(n_users);
    for (n, h, p, r) in rows {
        ndcg.push(n);
        hit_rate.push(h);
        precision.push(p);
        recall.push(r);
    }

    Ok(BatchMetrics {
        ndcg,
        hit_rate,
        precision,
        recall,
    })
}
