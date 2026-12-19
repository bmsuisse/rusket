//! Deterministic train/test and leave-one-out dataset splitting.

use ahash::AHashMap;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;

/// Randomly split `n_rows` interactions into train (`false`) and test (`true`).
///
/// Validates that `test_ratio` is finite and strictly inside `(0.0, 1.0)`.
/// Returns a deterministic boolean mask controlled by `seed`.
pub fn train_test_split(n_rows: usize, test_ratio: f64, seed: u64) -> Result<Vec<bool>> {
    if !test_ratio.is_finite() || test_ratio <= 0.0 || test_ratio >= 1.0 {
        return Err(Error::InvalidParameter(format!(
            "test_ratio must be finite and in (0.0, 1.0), got {test_ratio}"
        )));
    }
    if n_rows == 0 {
        return Ok(Vec::new());
    }

    let mut indices: Vec<usize> = (0..n_rows).collect();
    let mut rng = XorShift64::new(seed);
    rng.shuffle(&mut indices);

    let test_size = ((n_rows as f64) * test_ratio).round() as usize;
    let test_size = test_size.min(n_rows);

    let mut is_test = vec![false; n_rows];
    for &idx in &indices[..test_size] {
        is_test[idx] = true;
    }
    Ok(is_test)
}

/// Perform per-user leave-one-out splitting, returning a boolean mask (`true` = test).
///
/// Users with only one interaction remain strictly in the training set (`false`).
/// When `timestamps` is provided, full `i64` precision is preserved and the
/// interaction with the largest timestamp is held out (ties keep the earliest index).
/// When `timestamps` is `None`, one interaction per user is selected uniformly at
/// random using a deterministic [`XorShift64`] PRNG seeded by `seed`.
pub fn leave_one_out(
    user_ids: &[i32],
    timestamps: Option<&[i64]>,
    seed: u64,
) -> Result<Vec<bool>> {
    let n = user_ids.len();
    if let Some(ts) = timestamps
        && ts.len() != n
    {
        return Err(Error::InvalidShape(format!(
            "timestamps length {} does not match user_ids length {n}",
            ts.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    // Group interaction indices by user while preserving insertion order for determinism.
    let mut user_interactions: AHashMap<i32, Vec<usize>> = AHashMap::new();
    let mut user_order: Vec<i32> = Vec::new();
    for (i, &u) in user_ids.iter().enumerate() {
        let entry = user_interactions.entry(u).or_insert_with(|| {
            user_order.push(u);
            Vec::new()
        });
        entry.push(i);
    }

    let mut is_test = vec![false; n];
    let mut rng = XorShift64::new(seed);

    for uid in user_order {
        let Some(indices) = user_interactions.get(&uid) else {
            continue;
        };
        if indices.len() <= 1 {
            continue;
        }
        let test_idx = if let Some(ts) = timestamps {
            let mut max_idx = indices[0];
            let mut max_t = ts[max_idx];
            for &idx in &indices[1..] {
                if ts[idx] > max_t {
                    max_t = ts[idx];
                    max_idx = idx;
                }
            }
            max_idx
        } else {
            let pick = rng.next_usize(indices.len());
            indices[pick]
        };
        is_test[test_idx] = true;
    }

    Ok(is_test)
}
