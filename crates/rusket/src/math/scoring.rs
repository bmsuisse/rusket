use std::cmp::Ordering;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

// Descending score, ascending item ID tie-break; non-finite scores always sort last.
#[inline]
pub fn cmp_score_desc(a: &(i32, f32), b: &(i32, f32)) -> Ordering {
    match (a.1.is_finite(), b.1.is_finite()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.0.cmp(&b.0),
        (true, true) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    }
}

fn check_factor_matrix(buf: &[f32], rows: usize, k: usize, label: &str) -> Result<()> {
    let expected = rows
        .checked_mul(k)
        .ok_or_else(|| Error::CapacityExceeded(format!("{label} size overflow")))?;
    if buf.len() != expected {
        return Err(Error::InvalidShape(format!(
            "{label} len {} != {rows} * {k}",
            buf.len()
        )));
    }
    Ok(())
}

fn ensure_sorted_i32<'a>(ids: &'a [i32], scratch: &'a mut Vec<i32>) -> &'a [i32] {
    if ids.windows(2).all(|w| w[0] <= w[1]) {
        ids
    } else {
        scratch.clear();
        scratch.extend_from_slice(ids);
        scratch.sort_unstable();
        scratch.as_slice()
    }
}

fn keep_top_k(buf: &mut Vec<(i32, f32)>, k: usize) {
    if buf.len() > k {
        buf.select_nth_unstable_by(k - 1, cmp_score_desc);
        buf.truncate(k);
    }
}

pub fn top_k_from_scores(scores: &[f32], k: usize, exclude_ids: Option<&[i32]>) -> (Vec<i32>, Vec<f32>) {
    top_k_from_scores_masked(scores, k, exclude_ids, None)
}

pub fn top_k_from_scores_masked(
    scores: &[f32],
    k: usize,
    exclude_ids: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> (Vec<i32>, Vec<f32>) {
    if k == 0 || scores.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut picked: Vec<(i32, f32)> = Vec::with_capacity(scores.len().min(k.saturating_mul(4).max(64)));
    let mut scratch = Vec::new();
    let excl = exclude_ids.map(|e| ensure_sorted_i32(e, &mut scratch));
    let mut ex_idx = 0usize;

    for (idx, &score) in scores.iter().enumerate() {
        let id = idx as i32;
        if let Some(ex) = excl {
            while ex_idx < ex.len() && ex[ex_idx] < id {
                ex_idx += 1;
            }
            if ex_idx < ex.len() && ex[ex_idx] == id {
                continue;
            }
        }
        if active_mask.is_some_and(|m| !m.get(idx).copied().unwrap_or(false)) {
            continue;
        }
        if score.is_finite() {
            picked.push((id, score));
        }
    }

    keep_top_k(&mut picked, k);
    picked.sort_unstable_by(cmp_score_desc);
    picked.into_iter().unzip()
}

pub fn checked_csr_row<'a>(
    indptr: &[i64],
    indices: &'a [i32],
    data: &'a [f32],
    row: usize,
    n_cols: usize,
) -> Result<(&'a [i32], &'a [f32])> {
    if indices.len() != data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "CSR indices len {} != data len {}",
            indices.len(),
            data.len()
        )));
    }
    let next = row
        .checked_add(1)
        .filter(|&n| n < indptr.len())
        .ok_or_else(|| Error::InvalidIndex(format!("CSR row {row} out of bounds")))?;
    let (raw_lo, raw_hi) = (indptr[row], indptr[next]);
    if raw_lo < 0 || raw_hi < raw_lo {
        return Err(Error::InvalidSparseMatrix(format!(
            "invalid CSR slice [{raw_lo}, {raw_hi}) at row {row}"
        )));
    }
    let lo = usize::try_from(raw_lo).map_err(|_| Error::InvalidSparseMatrix("indptr overflow".into()))?;
    let hi = usize::try_from(raw_hi).map_err(|_| Error::InvalidSparseMatrix("indptr overflow".into()))?;
    if hi > indices.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "CSR row {row} end {hi} exceeds nnz {}",
            indices.len()
        )));
    }
    let cols = &indices[lo..hi];
    let vals = &data[lo..hi];
    for (&c, &v) in cols.iter().zip(vals) {
        if c < 0 || (c as usize) >= n_cols {
            return Err(Error::InvalidSparseMatrix(format!(
                "CSR col {c} out of bounds for n_cols={n_cols}"
            )));
        }
        if !v.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite CSR value at row {row} col {c}"
            )));
        }
    }
    Ok((cols, vals))
}

#[allow(clippy::too_many_arguments)]
pub fn score_candidates_for_vector(
    query: &[f32],
    item_factors: &[f32],
    n_items: usize,
    k: usize,
    global_bias: f32,
    user_bias: f32,
    item_biases: Option<&[f32]>,
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    if query.len() != k {
        return Err(Error::InvalidShape(format!("query len {} != {k}", query.len())));
    }
    check_factor_matrix(item_factors, n_items, k, "item_factors")?;
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != {n_items}",
            ib.len()
        )));
    }
    let base = global_bias + user_bias;
    let mut scores = Vec::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate {cid} out of bounds for n_items={n_items}"
            )));
        }
        let i = cid as usize;
        let mut s = base + simd::dot(query, &item_factors[i * k..(i + 1) * k]);
        if let Some(ib) = item_biases {
            s += ib[i];
        }
        scores.push(s);
    }
    Ok(scores)
}

#[allow(clippy::too_many_arguments)]
pub fn top_k_for_vector(
    query: &[f32],
    item_factors: &[f32],
    n_items: usize,
    k: usize,
    global_bias: f32,
    user_bias: f32,
    item_biases: Option<&[f32]>,
    exclude_sorted: Option<&[i32]>,
    top_n: usize,
) -> Result<(Vec<i32>, Vec<f32>)> {
    if query.len() != k {
        return Err(Error::InvalidShape(format!("query len {} != {k}", query.len())));
    }
    check_factor_matrix(item_factors, n_items, k, "item_factors")?;
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != {n_items}",
            ib.len()
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let base = global_bias + user_bias;
    let scores: Vec<f32> = (0..n_items)
        .map(|i| {
            let dot = simd::dot(query, &item_factors[i * k..(i + 1) * k]);
            base + dot + item_biases.map_or(0.0, |ib| ib[i])
        })
        .collect();
    Ok(top_k_from_scores(&scores, top_n, exclude_sorted))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScoreBiases<'a> {
    pub global: f32,
    pub user: Option<&'a [f32]>,
    pub item: Option<&'a [f32]>,
}

#[allow(clippy::too_many_arguments)]
pub fn score_users_tiled(
    user_factors: &[f32],
    n_users: usize,
    item_factors: &[f32],
    n_items: usize,
    k: usize,
    biases: ScoreBiases<'_>,
    exclude_indptr: Option<&[i64]>,
    exclude_indices: Option<&[i32]>,
    user_ids: Option<&[usize]>,
    top_n: usize,
    budget_bytes: usize,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
    check_factor_matrix(user_factors, n_users, k, "user_factors")?;
    check_factor_matrix(item_factors, n_items, k, "item_factors")?;
    if let Some(ub) = biases.user
        && ub.len() != n_users
    {
        return Err(Error::InvalidShape(format!(
            "user_biases len {} != {n_users}",
            ub.len()
        )));
    }
    if let Some(ib) = biases.item
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != {n_items}",
            ib.len()
        )));
    }
    if let Some(ptr) = exclude_indptr
        && exclude_indices.is_some()
        && ptr.len() < n_users + 1
    {
        return Err(Error::InvalidShape(format!(
            "exclude_indptr len {} < {}",
            ptr.len(),
            n_users + 1
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let all_users: Vec<usize>;
    let targets: &[usize] = match user_ids {
        Some(ids) => {
            if let Some(&bad) = ids.iter().find(|&&u| u >= n_users) {
                return Err(Error::InvalidIndex(format!(
                    "user {bad} out of bounds for n_users={n_users}"
                )));
            }
            ids
        }
        None => {
            all_users = (0..n_users).collect();
            &all_users
        }
    };
    if targets.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    // Bound per-user scratch memory to `budget_bytes`, using at least 1024 items per tile.
    let tile_len = n_items.min((budget_bytes / std::mem::size_of::<f32>()).max(1024).max(top_n));

    let score_one = |u: usize| -> (i32, Vec<(i32, f32)>) {
        let uvec = &user_factors[u * k..(u + 1) * k];
        let u_bias = biases.global + biases.user.map_or(0.0, |ub| ub[u]);

        let mut excl_scratch = Vec::new();
        let excl = match (exclude_indptr, exclude_indices) {
            (Some(ptr), Some(idx)) if u + 1 < ptr.len() => {
                let lo = ptr[u].max(0) as usize;
                let hi = (ptr[u + 1].max(0) as usize).min(idx.len());
                (lo <= hi).then(|| ensure_sorted_i32(&idx[lo..hi], &mut excl_scratch))
            }
            _ => None,
        };

        let mut best: Vec<(i32, f32)> = Vec::with_capacity(top_n);
        let mut tile_buf: Vec<(i32, f32)> = Vec::with_capacity(tile_len);
        let mut ex_pos = 0usize;

        for tile_start in (0..n_items).step_by(tile_len) {
            let tile_end = (tile_start + tile_len).min(n_items);
            tile_buf.clear();
            for i in tile_start..tile_end {
                let id = i as i32;
                if let Some(ex) = excl {
                    while ex_pos < ex.len() && ex[ex_pos] < id {
                        ex_pos += 1;
                    }
                    if ex_pos < ex.len() && ex[ex_pos] == id {
                        continue;
                    }
                }
                let mut score = u_bias + simd::dot(uvec, &item_factors[i * k..(i + 1) * k]);
                if let Some(ib) = biases.item {
                    score += ib[i];
                }
                if score.is_finite() {
                    tile_buf.push((id, score));
                }
            }
            keep_top_k(&mut tile_buf, top_n);
            best.extend_from_slice(&tile_buf);
            keep_top_k(&mut best, top_n);
        }
        best.sort_unstable_by(cmp_score_desc);
        (u as i32, best)
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<(i32, Vec<(i32, f32)>)> = targets.par_iter().map(|&u| score_one(u)).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<(i32, Vec<(i32, f32)>)> = targets.iter().map(|&u| score_one(u)).collect();

    let total: usize = rows.iter().map(|(_, v)| v.len()).sum();
    let (mut out_u, mut out_i, mut out_s) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    for (u, recs) in rows {
        for (item, score) in recs {
            out_u.push(u);
            out_i.push(item);
            out_s.push(score);
        }
    }
    Ok((out_u, out_i, out_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_excludes_and_truncates_when_few_remain() {
        let scores = [1.0f32, 5.0, 3.0, f32::NEG_INFINITY, f32::NAN];
        let (ids, vals) = top_k_from_scores(&scores, 5, Some(&[1]));
        assert_eq!(ids, vec![2, 0]);
        assert_eq!(vals, vec![3.0, 1.0]);
    }

    #[test]
    fn tiled_scoring_matches_single_user_with_biases() {
        let uf = vec![1.0f32, 0.0, 0.0, 1.0];
        let itf = vec![1.0, 0.0, 0.5, 0.0, 0.0, 2.0, 0.1, 0.1];
        let ib = [0.0f32, 10.0, 0.0, 0.0];
        let biases = ScoreBiases {
            global: 0.5,
            user: Some(&[0.1, 0.2]),
            item: Some(&ib),
        };
        let (u, i, s) = score_users_tiled(&uf, 2, &itf, 4, 2, biases, None, None, Some(&[0]), 2, 1024).unwrap();
        assert_eq!(u, vec![0, 0]);
        assert_eq!(i, vec![1, 0]);
        assert!((s[0] - 11.1).abs() < 1e-5);
        assert!((s[1] - 1.6).abs() < 1e-5);
    }
}
