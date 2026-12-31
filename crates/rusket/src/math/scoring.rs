//! Shared top-k selection and memory-bounded tiled matrix scoring.

use std::cmp::Ordering;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::simd;

/// Compare `(id, score)` descending by score, with deterministic ascending-id tie breaking.
///
/// Non-finite scores sort strictly after finite scores.
#[inline]
pub fn cmp_score_desc(a: &(i32, f32), b: &(i32, f32)) -> Ordering {
    match (a.1.is_finite(), b.1.is_finite()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.0.cmp(&b.0),
        (true, true) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    }
}

/// Select the top `k` finite entries from `scores`, optionally masking sorted `exclude_ids`.
///
/// Returns fewer than `k` entries when fewer eligible finite items remain.
pub fn top_k_from_scores(scores: &[f32], k: usize, exclude_ids: Option<&[i32]>) -> (Vec<i32>, Vec<f32>) {
    top_k_from_scores_masked(scores, k, exclude_ids, None)
}

/// Select the top `k` finite entries from `scores`, optionally filtering by `exclude_ids`
/// and a boolean `active_mask` (`true` = eligible).
///
/// Uses deterministic descending-score, ascending-item-ID ordering.
pub fn top_k_from_scores_masked(
    scores: &[f32],
    k: usize,
    exclude_ids: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> (Vec<i32>, Vec<f32>) {
    if k == 0 || scores.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(scores.len().min(k.saturating_mul(4).max(64)));
    let is_active = |idx: usize| -> bool { active_mask.is_none_or(|m| m.get(idx).copied().unwrap_or(false)) };
    if let Some(excl) = exclude_ids {
        // Fast O(n) two-pointer merge scan when sorted; sort once if unsorted.
        let sorted_owned: Vec<i32>;
        let excl_sorted = if excl.windows(2).all(|w| w[0] <= w[1]) {
            excl
        } else {
            let mut tmp = excl.to_vec();
            tmp.sort_unstable();
            sorted_owned = tmp;
            &sorted_owned
        };
        let mut ex_pos = 0usize;
        for (idx, &s) in scores.iter().enumerate() {
            let id = idx as i32;
            while ex_pos < excl_sorted.len() && excl_sorted[ex_pos] < id {
                ex_pos += 1;
            }
            if ex_pos < excl_sorted.len() && excl_sorted[ex_pos] == id {
                continue;
            }
            if is_active(idx) && s.is_finite() {
                candidates.push((id, s));
            }
        }
    } else {
        for (idx, &s) in scores.iter().enumerate() {
            if is_active(idx) && s.is_finite() {
                candidates.push((idx as i32, s));
            }
        }
    }
    if candidates.len() > k {
        candidates.select_nth_unstable_by(k - 1, cmp_score_desc);
        candidates.truncate(k);
    }
    candidates.sort_unstable_by(cmp_score_desc);
    let mut ids = Vec::with_capacity(candidates.len());
    let mut vals = Vec::with_capacity(candidates.len());
    for (id, s) in candidates {
        ids.push(id);
        vals.push(s);
    }
    (ids, vals)
}

/// Validate and borrow a single CSR row in `O(row_nnz)` without scanning the full matrix.
pub fn checked_csr_row<'a>(
    indptr: &[i64],
    indices: &'a [i32],
    data: &'a [f32],
    row: usize,
    n_cols: usize,
) -> Result<(&'a [i32], &'a [f32])> {
    if indices.len() != data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "CSR indices length ({}) != data length ({})",
            indices.len(),
            data.len()
        )));
    }
    if row.checked_add(1).is_none_or(|next| next >= indptr.len()) {
        return Err(Error::InvalidIndex(format!(
            "CSR row {row} out of bounds for n_rows={}",
            indptr.len().saturating_sub(1)
        )));
    }
    let start_raw = indptr[row];
    let end_raw = indptr[row + 1];
    if start_raw < 0 || end_raw < start_raw {
        return Err(Error::InvalidSparseMatrix(format!(
            "invalid CSR row pointers [{start_raw}, {end_raw}) at row {row}"
        )));
    }
    let start =
        usize::try_from(start_raw).map_err(|_| Error::InvalidSparseMatrix("CSR indptr overflows usize".into()))?;
    let end = usize::try_from(end_raw).map_err(|_| Error::InvalidSparseMatrix("CSR indptr overflows usize".into()))?;
    if end > indices.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "CSR row {row} end {end} exceeds nnz {}",
            indices.len()
        )));
    }
    let row_ix = &indices[start..end];
    let row_dt = &data[start..end];
    for (&col, &val) in row_ix.iter().zip(row_dt.iter()) {
        if col < 0 || (col as usize) >= n_cols {
            return Err(Error::InvalidSparseMatrix(format!(
                "CSR column index {col} out of bounds for n_cols={n_cols}"
            )));
        }
        if !val.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite CSR data at row {row} col {col}"
            )));
        }
    }
    Ok((row_ix, row_dt))
}

/// Score an explicit list of candidate item IDs against a latent user vector and optional biases.
///
/// Preserves candidate order and duplicates; rejects negative or out-of-bounds candidate IDs.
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
        return Err(Error::InvalidShape(format!(
            "query len {} != factor dim {k}",
            query.len()
        )));
    }
    let expected = n_items
        .checked_mul(k)
        .ok_or_else(|| Error::CapacityExceeded("item_factors size overflow".into()))?;
    if item_factors.len() != expected {
        return Err(Error::InvalidShape(format!(
            "item_factors len {} != {n_items} * {k}",
            item_factors.len()
        )));
    }
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != n_items ({n_items})",
            ib.len()
        )));
    }
    let base_bias = global_bias + user_bias;
    let mut out = Vec::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        let i = cid as usize;
        let item_vec = &item_factors[i * k..(i + 1) * k];
        let mut s = base_bias + simd::dot(query, item_vec);
        if let Some(ib) = item_biases {
            s += ib[i];
        }
        out.push(s);
    }
    Ok(out)
}

/// Score a single user vector against all item vectors, adding optional biases, and return top-`k`.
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
        return Err(Error::InvalidShape(format!(
            "query len {} != factor dim {k}",
            query.len()
        )));
    }
    let expected = n_items
        .checked_mul(k)
        .ok_or_else(|| Error::CapacityExceeded("item_factors size overflow".into()))?;
    if item_factors.len() != expected {
        return Err(Error::InvalidShape(format!(
            "item_factors len {} != {n_items} * {k}",
            item_factors.len()
        )));
    }
    if let Some(ib) = item_biases
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != n_items ({n_items})",
            ib.len()
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let base_bias = global_bias + user_bias;
    let mut scores = Vec::with_capacity(n_items);
    for i in 0..n_items {
        let item_vec = &item_factors[i * k..(i + 1) * k];
        let mut s = base_bias + simd::dot(query, item_vec);
        if let Some(ib) = item_biases {
            s += ib[i];
        }
        scores.push(s);
    }
    Ok(top_k_from_scores(&scores, top_n, exclude_sorted))
}

/// Optional biases shared across scoring, evaluation, and cross-validation.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScoreBiases<'a> {
    /// Global scalar bias term.
    pub global: f32,
    /// Per-user bias slice (length `n_users`).
    pub user: Option<&'a [f32]>,
    /// Per-item bias slice (length `n_items`).
    pub item: Option<&'a [f32]>,
}

/// Adaptive memory-budgeted tiled batch top-k scoring.
///
/// Computes top-`top_n` items for each user in `user_ids` (or all `0..n_users` when `None`)
/// by tiling both users and items so the temporary score buffer never exceeds `budget_bytes`.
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
    let uf_expected = n_users
        .checked_mul(k)
        .ok_or_else(|| Error::CapacityExceeded("user_factors size overflow".into()))?;
    let if_expected = n_items
        .checked_mul(k)
        .ok_or_else(|| Error::CapacityExceeded("item_factors size overflow".into()))?;
    if user_factors.len() != uf_expected {
        return Err(Error::InvalidShape(format!(
            "user_factors len {} != {n_users} * {k}",
            user_factors.len()
        )));
    }
    if item_factors.len() != if_expected {
        return Err(Error::InvalidShape(format!(
            "item_factors len {} != {n_items} * {k}",
            item_factors.len()
        )));
    }
    if let Some(ub) = biases.user
        && ub.len() != n_users
    {
        return Err(Error::InvalidShape(format!(
            "user_biases len {} != n_users ({n_users})",
            ub.len()
        )));
    }
    if let Some(ib) = biases.item
        && ib.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "item_biases len {} != n_items ({n_items})",
            ib.len()
        )));
    }
    if let Some(indptr) = exclude_indptr
        && exclude_indices.is_some()
        && indptr.len() < n_users + 1
    {
        return Err(Error::InvalidShape(format!(
            "exclude_indptr len {} < n_users + 1 ({})",
            indptr.len(),
            n_users + 1
        )));
    }
    if top_n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let owned_users: Vec<usize>;
    let target_users: &[usize] = match user_ids {
        Some(ids) => {
            for &u in ids {
                if u >= n_users {
                    return Err(Error::InvalidIndex(format!(
                        "user index {u} out of bounds for n_users={n_users}"
                    )));
                }
            }
            ids
        }
        None => {
            owned_users = (0..n_users).collect();
            &owned_users
        }
    };
    if target_users.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    // Tile items so a single user's item tile fits easily inside budget_bytes (min 1024 items).
    let max_floats = (budget_bytes / std::mem::size_of::<f32>()).max(1024);
    let item_tile = n_items.min(max_floats.max(top_n));

    let compute_user = |u: usize| -> (i32, Vec<(i32, f32)>) {
        let uvec = &user_factors[u * k..(u + 1) * k];
        let u_bias = biases.global + biases.user.map_or(0.0, |ub| ub[u]);

        let mut excl_buf: Vec<i32> = Vec::new();
        let excl_slice: Option<&[i32]> = match (exclude_indptr, exclude_indices) {
            (Some(indptr), Some(indices)) if u + 1 < indptr.len() => {
                let s = indptr[u].max(0) as usize;
                let e = (indptr[u + 1].max(0) as usize).min(indices.len());
                if s <= e {
                    let raw = &indices[s..e];
                    if raw.windows(2).all(|w| w[0] <= w[1]) {
                        Some(raw)
                    } else {
                        excl_buf.extend_from_slice(raw);
                        excl_buf.sort_unstable();
                        Some(&excl_buf)
                    }
                } else {
                    None
                }
            }
            _ => None,
        };

        let mut best: Vec<(i32, f32)> = Vec::with_capacity(top_n);
        let mut tile_candidates: Vec<(i32, f32)> = Vec::with_capacity(item_tile);

        let mut i_start = 0;
        let mut ex_pos = 0usize;
        while i_start < n_items {
            let i_end = (i_start + item_tile).min(n_items);
            tile_candidates.clear();
            for i in i_start..i_end {
                let id = i as i32;
                if let Some(ex) = excl_slice {
                    while ex_pos < ex.len() && ex[ex_pos] < id {
                        ex_pos += 1;
                    }
                    if ex_pos < ex.len() && ex[ex_pos] == id {
                        continue;
                    }
                }
                let ivec = &item_factors[i * k..(i + 1) * k];
                let mut score = u_bias + simd::dot(uvec, ivec);
                if let Some(ib) = biases.item {
                    score += ib[i];
                }
                if score.is_finite() {
                    tile_candidates.push((id, score));
                }
            }
            if tile_candidates.len() > top_n {
                tile_candidates.select_nth_unstable_by(top_n - 1, cmp_score_desc);
                tile_candidates.truncate(top_n);
            }
            best.extend_from_slice(&tile_candidates);
            if best.len() > top_n {
                best.select_nth_unstable_by(top_n - 1, cmp_score_desc);
                best.truncate(top_n);
            }
            i_start = i_end;
        }
        best.sort_unstable_by(cmp_score_desc);
        (u as i32, best)
    };

    #[cfg(feature = "parallel")]
    let per_user: Vec<(i32, Vec<(i32, f32)>)> = target_users.par_iter().map(|&u| compute_user(u)).collect();
    #[cfg(not(feature = "parallel"))]
    let per_user: Vec<(i32, Vec<(i32, f32)>)> = target_users.iter().map(|&u| compute_user(u)).collect();

    let total_out: usize = per_user.iter().map(|(_, v)| v.len()).sum();
    let mut out_users = Vec::with_capacity(total_out);
    let mut out_items = Vec::with_capacity(total_out);
    let mut out_scores = Vec::with_capacity(total_out);
    for (u, recs) in per_user {
        for (i, s) in recs {
            out_users.push(u);
            out_items.push(i);
            out_scores.push(s);
        }
    }
    Ok((out_users, out_items, out_scores))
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
