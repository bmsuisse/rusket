//! Unified Item-KNN and User-KNN collaborative filtering via Gustavson sparse Gram + top-K.

use std::cell::RefCell;

use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc};

type GramScratch = (Vec<f32>, Vec<bool>, Vec<u32>, Vec<u32>);

thread_local! {
    /// Per-thread scratch buffers `(scores, seen, touched, counts)` for sparse row accumulation.
    static GRAM_SCRATCH: RefCell<GramScratch> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Neighborhood orientation for [`Knn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KnnMode {
    /// Item-item similarity (`W = A^T B`, shape `n_items x n_items`).
    #[default]
    Item,
    /// User-user similarity (`W = A B^T`, shape `n_users x n_users`).
    User,
}

/// Compute a fused sparse Gram product and retain the top-`k` non-diagonal entries per row.
///
/// - For [`KnnMode::Item`]: computes `W = A^T * B` of shape `(n_items, n_items)` where `A` and `B`
///   have shape `(n_users, n_items)`.
/// - For [`KnnMode::User`]: computes `W = A * B^T` of shape `(n_users, n_users)` where `A` and `B`
///   have shape `(n_users, n_items)`.
///
/// When `shrinkage > 0.0`, applies similarity shrinkage `s * co_count / (co_count + shrinkage)`.
pub fn fused_gram_top_k(
    a: &CsrView<'_>,
    b: &CsrView<'_>,
    mode: KnnMode,
    k: usize,
    shrinkage: f32,
) -> Result<CsrMatrix> {
    if a.n_rows() != b.n_rows() || a.n_cols() != b.n_cols() {
        return Err(Error::InvalidShape(format!(
            "fused_gram_top_k shape mismatch: ({}, {}) vs ({}, {})",
            a.n_rows(),
            a.n_cols(),
            b.n_rows(),
            b.n_cols()
        )));
    }
    if !shrinkage.is_finite() || shrinkage < 0.0 {
        return Err(Error::InvalidParameter("shrinkage must be finite and >= 0".into()));
    }

    // Standardize to left * right of shape (n_out, n_inner) * (n_inner, n_out),
    // borrowing the non-transposed CSR view directly to avoid cloning it.
    let transposed_owned;
    let (left, right, n_out): (CsrView<'_>, CsrView<'_>, usize) = match mode {
        KnnMode::Item => {
            transposed_owned = a.transpose();
            (transposed_owned.as_view(), *b, a.n_cols())
        }
        KnnMode::User => {
            transposed_owned = b.transpose();
            (*a, transposed_owned.as_view(), a.n_rows())
        }
    };

    let use_shrinkage = shrinkage > 0.0;

    let compute_row = |row_idx: usize| -> (Vec<i32>, Vec<f32>) {
        GRAM_SCRATCH.with(|cell| {
            let (scores, seen, touched, counts) = &mut *cell.borrow_mut();
            if scores.len() < n_out {
                scores.resize(n_out, 0.0);
                seen.resize(n_out, false);
            }
            if use_shrinkage && counts.len() < n_out {
                counts.resize(n_out, 0);
            }
            touched.clear();

            let l_start = left.indptr()[row_idx] as usize;
            let l_end = left.indptr()[row_idx + 1] as usize;
            for (&mid_raw, &val_l) in left.indices()[l_start..l_end]
                .iter()
                .zip(left.data()[l_start..l_end].iter())
            {
                let mid = mid_raw as usize;
                let r_start = right.indptr()[mid] as usize;
                let r_end = right.indptr()[mid + 1] as usize;
                for (&col_raw, &val_r) in right.indices()[r_start..r_end]
                    .iter()
                    .zip(right.data()[r_start..r_end].iter())
                {
                    let col = col_raw as usize;
                    if !seen[col] {
                        seen[col] = true;
                        touched.push(col as u32);
                    }
                    scores[col] += val_l * val_r;
                    if use_shrinkage {
                        counts[col] += 1;
                    }
                }
            }

            let mut row_data: Vec<(i32, f32)> = Vec::with_capacity(touched.len());
            for &col_u32 in touched.iter() {
                let col = col_u32 as usize;
                let mut val = scores[col];
                if use_shrinkage {
                    let c = counts[col] as f32;
                    val *= c / (c + shrinkage);
                    counts[col] = 0;
                }
                scores[col] = 0.0;
                seen[col] = false;
                if col != row_idx && val != 0.0 && val.is_finite() {
                    row_data.push((col as i32, val));
                }
            }

            if k == 0 || row_data.is_empty() {
                return (Vec::new(), Vec::new());
            }
            if row_data.len() > k {
                row_data.select_nth_unstable_by(k - 1, cmp_score_desc);
                row_data.truncate(k);
            }
            row_data.sort_unstable_by_key(|&(idx, _)| idx);

            let out_idx = row_data.iter().map(|&(idx, _)| idx).collect();
            let out_val = row_data.iter().map(|&(_, val)| val).collect();
            (out_idx, out_val)
        })
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<(Vec<i32>, Vec<f32>)> = (0..n_out).into_par_iter().map(compute_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<(Vec<i32>, Vec<f32>)> = (0..n_out).map(compute_row).collect();

    let mut indptr = Vec::with_capacity(n_out + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for (idx, _) in &rows {
        total_nnz += idx.len();
        indptr.push(total_nnz as i64);
    }
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    for (idx, val) in rows {
        indices.extend(idx);
        data.extend(val);
    }
    CsrMatrix::new(indptr, indices, data, n_out, n_out)
}

/// L2-normalize each row (User mode) or column (Item mode) for cosine similarity.
fn normalize_for_cosine(mat: &CsrView<'_>, mode: KnnMode) -> CsrMatrix {
    match mode {
        KnnMode::User => {
            let n_rows = mat.n_rows();
            let mut data = mat.data().to_vec();
            for r in 0..n_rows {
                let s = mat.indptr()[r] as usize;
                let e = mat.indptr()[r + 1] as usize;
                let norm_sq: f64 = data[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
                let norm = norm_sq.sqrt() as f32;
                if norm > 0.0 {
                    let inv = 1.0 / norm;
                    for v in &mut data[s..e] {
                        *v *= inv;
                    }
                }
            }
            CsrMatrix::new(
                mat.indptr().to_vec(),
                mat.indices().to_vec(),
                data,
                mat.n_rows(),
                mat.n_cols(),
            )
            .unwrap_or_else(|_| mat.to_owned())
        }
        KnnMode::Item => {
            let n_cols = mat.n_cols();
            let mut col_norm_sq = vec![0.0f64; n_cols];
            for (&col, &val) in mat.indices().iter().zip(mat.data().iter()) {
                col_norm_sq[col as usize] += (val as f64) * (val as f64);
            }
            let inv_norms: Vec<f32> = col_norm_sq
                .into_iter()
                .map(|ns| {
                    let n = ns.sqrt();
                    if n > 0.0 { (1.0 / n) as f32 } else { 0.0 }
                })
                .collect();
            let data: Vec<f32> = mat
                .indices()
                .iter()
                .zip(mat.data().iter())
                .map(|(&col, &val)| val * inv_norms[col as usize])
                .collect();
            CsrMatrix::new(
                mat.indptr().to_vec(),
                mat.indices().to_vec(),
                data,
                mat.n_rows(),
                mat.n_cols(),
            )
            .unwrap_or_else(|_| mat.to_owned())
        }
    }
}

/// Builder for fitting a unified Item-KNN or User-KNN [`KnnModel`].
#[derive(Debug, Clone)]
pub struct Knn {
    /// Whether to compute item-item or user-user neighborhoods.
    pub mode: KnnMode,
    /// Maximum number of nearest neighbors kept per entity.
    pub k: usize,
    /// Shrinkage factor applied to raw cosine similarities (`0.0` disables).
    pub shrinkage: f32,
}

impl Default for Knn {
    fn default() -> Self {
        Self {
            mode: KnnMode::Item,
            k: 50,
            shrinkage: 0.0,
        }
    }
}

impl Knn {
    /// Create a new [`Knn`] builder with the given [`KnnMode`].
    pub fn new(mode: KnnMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    /// Set the neighborhood size `k`.
    pub fn k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Set the cosine similarity shrinkage parameter.
    pub fn shrinkage(mut self, shrinkage: f32) -> Self {
        self.shrinkage = shrinkage;
        self
    }

    /// Fit the KNN cosine similarity graph on `interactions`.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<KnnModel> {
        let canon_owned = if interactions.is_canonical() {
            None
        } else {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            Some(m)
        };
        let canon_view = canon_owned.as_ref().map(CsrMatrix::as_view).unwrap_or(*interactions);
        let normed = normalize_for_cosine(&canon_view, self.mode);
        let nv = normed.as_view();
        let similarity = fused_gram_top_k(&nv, &nv, self.mode, self.k, self.shrinkage)?;
        Ok(KnnModel {
            mode: self.mode,
            similarity,
            n_users: interactions.n_rows(),
            n_items: interactions.n_cols(),
            k: self.k,
            shrinkage: self.shrinkage,
        })
    }
}

/// Fitted Item-KNN or User-KNN model backed by a sparse similarity CSR matrix.
#[derive(Debug, Clone)]
pub struct KnnModel {
    /// Neighborhood orientation.
    pub mode: KnnMode,
    /// Sparse row-truncated similarity matrix (`n_items x n_items` or `n_users x n_users`).
    pub similarity: CsrMatrix,
    /// Number of users in the training matrix.
    pub n_users: usize,
    /// Number of items in the training matrix.
    pub n_items: usize,
    /// Neighborhood size `k`.
    pub k: usize,
    /// Shrinkage parameter used during fitting.
    pub shrinkage: f32,
}

impl KnnModel {
    /// Recommend top-`n` items for `user_id`, scoring only touched non-zero candidates.
    pub fn top_n_recommend(
        &self,
        interactions: &CsrView<'_>,
        user_id: usize,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_id >= interactions.n_rows() {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_rows={}",
                interactions.n_rows()
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let n_items = self.n_items;
        let mut scores = vec![0.0f32; n_items];
        let mut seen = vec![false; n_items];
        let mut touched: Vec<usize> = Vec::new();

        match self.mode {
            KnnMode::Item => {
                let (u_items, u_vals) = interactions.row(user_id)?;
                for (&j_raw, &u_val) in u_items.iter().zip(u_vals.iter()) {
                    let j = j_raw as usize;
                    if j >= self.similarity.n_rows() {
                        continue;
                    }
                    let (nbrs, sims) = self.similarity.as_view().row(j)?;
                    for (&i_raw, &sim) in nbrs.iter().zip(sims.iter()) {
                        let i = i_raw as usize;
                        if i < n_items {
                            if !seen[i] {
                                seen[i] = true;
                                touched.push(i);
                            }
                            scores[i] += sim * u_val;
                        }
                    }
                }
            }
            KnnMode::User => {
                if user_id < self.similarity.n_rows() {
                    let (nbrs, sims) = self.similarity.as_view().row(user_id)?;
                    for (&v_raw, &sim) in nbrs.iter().zip(sims.iter()) {
                        let v = v_raw as usize;
                        if v >= interactions.n_rows() {
                            continue;
                        }
                        let (v_items, v_vals) = interactions.row(v)?;
                        for (&i_raw, &v_val) in v_items.iter().zip(v_vals.iter()) {
                            let i = i_raw as usize;
                            if i < n_items {
                                if !seen[i] {
                                    seen[i] = true;
                                    touched.push(i);
                                }
                                scores[i] += sim * v_val;
                            }
                        }
                    }
                }
            }
        }

        let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(touched.len());
        for i in touched {
            let s = scores[i];
            if s <= 0.0 || !s.is_finite() {
                continue;
            }
            let id = i as i32;
            if let Some(excl) = exclude_sorted
                && excl.binary_search(&id).is_ok()
            {
                continue;
            }
            candidates.push((id, s));
        }

        if candidates.len() > n {
            candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
            candidates.truncate(n);
        }
        candidates.sort_unstable_by(cmp_score_desc);

        let ids = candidates.iter().map(|&(id, _)| id).collect();
        let vals = candidates.iter().map(|&(_, s)| s).collect();
        Ok((ids, vals))
    }
}

fn validate_knn_csr_params(w_indptr: &[i64], n_items: usize, active_mask: Option<&[bool]>) -> Result<()> {
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflows usize".into()))?;
    if w_indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "w_indptr length ({}) must equal n_items + 1 ({expected})",
            w_indptr.len()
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
    Ok(())
}

/// Recommend top-`n` items from a borrowed Item-KNN similarity CSR matrix.
///
/// Only rows referenced by `user_indices` are inspected via [`checked_csr_row`].
/// Preserves Item-KNN's positive-only (`score > 0.0`) ranking contract.
#[allow(clippy::too_many_arguments)]
pub fn itemknn_recommend_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_knn_csr_params(w_indptr, n_items, active_mask)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length ({}) != user_data length ({})",
            user_indices.len(),
            user_data.len()
        )));
    }

    let mut scores: AHashMap<i32, f64> = AHashMap::new();
    for (&j_raw, &u_val) in user_indices.iter().zip(user_data.iter()) {
        if j_raw < 0 || (j_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "user item index {j_raw} out of bounds for n_items={n_items}"
            )));
        }
        if !u_val.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite user value {u_val} for item {j_raw}"
            )));
        }
        let (nbrs, sims) = checked_csr_row(w_indptr, w_indices, w_data, j_raw as usize, n_items)?;
        if u_val == 0.0 || n == 0 {
            continue;
        }
        for (&i_raw, &sim) in nbrs.iter().zip(sims.iter()) {
            *scores.entry(i_raw).or_insert(0.0) += (sim as f64) * (u_val as f64);
        }
    }

    if n == 0 || scores.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let excl_set: Option<AHashSet<i32>> = exclude_sorted.and_then(|ex| {
        if ex.windows(2).all(|w| w[0] <= w[1]) {
            None
        } else {
            Some(ex.iter().copied().collect())
        }
    });

    let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(scores.len());
    for (id, s) in scores {
        let sf = s as f32;
        if sf <= 0.0 || !sf.is_finite() {
            continue;
        }
        if active_mask.is_some_and(|m| !m[id as usize]) {
            continue;
        }
        if let Some(ref set) = excl_set {
            if set.contains(&id) {
                continue;
            }
        } else if let Some(excl) = exclude_sorted
            && excl.binary_search(&id).is_ok()
        {
            continue;
        }
        candidates.push((id, sf));
    }

    if candidates.len() > n {
        candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
        candidates.truncate(n);
    }
    candidates.sort_unstable_by(cmp_score_desc);
    Ok(candidates.into_iter().unzip())
}

/// Return the top-`n` most similar active items to `item_id` from a borrowed Item-KNN CSR matrix.
///
/// Excludes `item_id` itself and retains only strictly positive finite similarities.
pub fn itemknn_similar_items_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    validate_knn_csr_params(w_indptr, n_items, active_mask)?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if w_indices.len() != w_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "indices len ({}) != data len ({})",
            w_indices.len(),
            w_data.len()
        )));
    }
    let start =
        usize::try_from(w_indptr[item_id]).map_err(|_| Error::InvalidIndex(format!("negative indptr[{item_id}]")))?;
    let end = usize::try_from(w_indptr[item_id + 1])
        .map_err(|_| Error::InvalidIndex(format!("negative indptr[{}]", item_id + 1)))?;
    if start > end || end > w_indices.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "invalid CSR row slice [{start}..{end}] for indices len {}",
            w_indices.len()
        )));
    }
    let nbrs = &w_indices[start..end];
    let sims = &w_data[start..end];
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let self_id = item_id as i32;
    let mut candidates: Vec<(i32, f32)> = Vec::with_capacity(nbrs.len());
    for (&col, &val) in nbrs.iter().zip(sims.iter()) {
        if col < 0 || (col as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "column index {col} out of bounds for n_items={n_items}"
            )));
        }
        if col == self_id || val <= 0.0 || !val.is_finite() {
            continue;
        }
        if active_mask.is_some_and(|m| !m[col as usize]) {
            continue;
        }
        candidates.push((col, val));
    }
    if candidates.len() > n {
        candidates.select_nth_unstable_by(n - 1, cmp_score_desc);
        candidates.truncate(n);
    }
    candidates.sort_unstable_by(cmp_score_desc);
    Ok(candidates.into_iter().unzip())
}

/// Return top-`n` most similar active items for a batch of query items from a borrowed Item-KNN CSR matrix.
pub fn itemknn_similar_items_batch_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    validate_knn_csr_params(w_indptr, n_items, active_mask)?;
    #[cfg(feature = "parallel")]
    let out: Result<Vec<_>> = item_ids
        .par_iter()
        .map(|&id| itemknn_similar_items_from_csr(w_indptr, w_indices, w_data, n_items, id, n, active_mask))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let out: Result<Vec<_>> = item_ids
        .iter()
        .map(|&id| itemknn_similar_items_from_csr(w_indptr, w_indices, w_data, n_items, id, n, active_mask))
        .collect();
    out
}

/// Score an explicit list of candidate items from a borrowed Item-KNN CSR matrix.
///
/// Preserves candidate order and duplicates; rejects negative or out-of-bounds candidate IDs.
pub fn itemknn_score_candidates_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    validate_knn_csr_params(w_indptr, n_items, None)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length ({}) != user_data length ({})",
            user_indices.len(),
            user_data.len()
        )));
    }
    let mut cand_scores: AHashMap<i32, f64> = AHashMap::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        cand_scores.entry(cid).or_insert(0.0);
    }

    for (&j_raw, &u_val) in user_indices.iter().zip(user_data.iter()) {
        if j_raw < 0 || (j_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "user item index {j_raw} out of bounds for n_items={n_items}"
            )));
        }
        if !u_val.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite user value {u_val} for item {j_raw}"
            )));
        }
        let (nbrs, sims) = checked_csr_row(w_indptr, w_indices, w_data, j_raw as usize, n_items)?;
        if u_val == 0.0 || candidate_ids.is_empty() {
            continue;
        }
        for (&i_raw, &sim) in nbrs.iter().zip(sims.iter()) {
            if let Some(acc) = cand_scores.get_mut(&i_raw) {
                *acc += (sim as f64) * (u_val as f64);
            }
        }
    }

    Ok(candidate_ids.iter().map(|cid| cand_scores[cid] as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn itemknn_csr_helpers_match_contract_and_mask() {
        // 5 items:
        // row 0 -> 1 (0.8), 2 (0.5), 3 (-0.2)
        // row 1 -> 0 (0.8), 2 (0.4), 4 (0.9)
        let indptr = [0_i64, 3, 6, 6, 6, 6];
        let indices = [1_i32, 2, 3, 0, 2, 4];
        let data = [0.8_f32, 0.5, -0.2, 0.8, 0.4, 0.9];

        let mask = [true, true, false, true, true];
        let (ids, scores) = itemknn_recommend_from_csr(
            &indptr,
            &indices,
            &data,
            5,
            &[0, 1],
            &[1.0, 1.0],
            5,
            Some(&[0, 1]),
            Some(&mask),
        )
        .unwrap();
        // Item 2 masked out, item 3 has negative score -0.2 (dropped by positive-only contract).
        assert_eq!(ids, vec![4]);
        assert!((scores[0] - 0.9).abs() < 1e-6);

        let (sim_ids, sim_scores) =
            itemknn_similar_items_from_csr(&indptr, &indices, &data, 5, 0, 3, Some(&mask)).unwrap();
        assert_eq!(sim_ids, vec![1]);
        assert!((sim_scores[0] - 0.8).abs() < 1e-6);

        let batch = itemknn_similar_items_batch_from_csr(&indptr, &indices, &data, 5, &[0, 1], 2, Some(&mask)).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].0, vec![1]);
        assert_eq!(batch[1].0, vec![4, 0]);

        let cands = itemknn_score_candidates_from_csr(&indptr, &indices, &data, 5, &[0, 1], &[1.0, 1.0], &[3, 2, 4, 2])
            .unwrap();
        assert!((cands[0] - (-0.2)).abs() < 1e-6);
        assert!((cands[1] - 0.9).abs() < 1e-6);
        assert!((cands[2] - 0.9).abs() < 1e-6);
        assert_eq!(cands[1], cands[3]);

        // Validation errors.
        assert!(itemknn_recommend_from_csr(&indptr, &indices, &data, 5, &[0], &[1.0, 2.0], 2, None, None).is_err());
        assert!(itemknn_similar_items_from_csr(&indptr, &indices, &data, 5, 9, 2, None).is_err());
        assert!(itemknn_similar_items_batch_from_csr(&indptr, &indices, &data, 5, &[0], 2, Some(&[true])).is_err());
        assert!(itemknn_score_candidates_from_csr(&indptr, &indices, &data, 5, &[0], &[1.0], &[5]).is_err());
    }
}
