use ahash::AHashMap;

use crate::error::{Error, Result};
use crate::math::rng::XorShift64;

pub fn train_test_split(n_rows: usize, test_ratio: f64, seed: u64) -> Result<Vec<bool>> {
    if !test_ratio.is_finite() || test_ratio <= 0.0 || test_ratio >= 1.0 {
        return Err(Error::InvalidParameter(format!(
            "test_ratio must be finite and in (0.0, 1.0), got {test_ratio}"
        )));
    }
    if n_rows == 0 {
        return Ok(Vec::new());
    }

    let mut perm: Vec<usize> = (0..n_rows).collect();
    XorShift64::new(seed).shuffle(&mut perm);

    let n_test = ((n_rows as f64) * test_ratio).round() as usize;
    let mut mask = vec![false; n_rows];
    for &idx in &perm[..n_test.min(n_rows)] {
        mask[idx] = true;
    }
    Ok(mask)
}

// Holds out 1 interaction per user with >=2 rows (largest timestamp or random); single-row users stay in train.
pub fn leave_one_out(user_ids: &[i32], timestamps: Option<&[i64]>, seed: u64) -> Result<Vec<bool>> {
    let n = user_ids.len();
    if let Some(ts) = timestamps
        && ts.len() != n
    {
        return Err(Error::InvalidShape(format!(
            "timestamps len {} != user_ids len {n}",
            ts.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut buckets: AHashMap<i32, Vec<usize>> = AHashMap::new();
    let mut order: Vec<i32> = Vec::new();
    for (row, &uid) in user_ids.iter().enumerate() {
        buckets
            .entry(uid)
            .or_insert_with(|| {
                order.push(uid);
                Vec::new()
            })
            .push(row);
    }

    let mut mask = vec![false; n];
    let mut rng = XorShift64::new(seed);
    for uid in order {
        let rows = &buckets[&uid];
        if rows.len() < 2 {
            continue;
        }
        let held_out = match timestamps {
            Some(ts) => {
                let mut best_row = rows[0];
                let mut best_ts = ts[best_row];
                for &r in &rows[1..] {
                    if ts[r] > best_ts {
                        best_ts = ts[r];
                        best_row = r;
                    }
                }
                best_row
            }
            None => rows[rng.next_usize(rows.len())],
        };
        mask[held_out] = true;
    }
    Ok(mask)
}
