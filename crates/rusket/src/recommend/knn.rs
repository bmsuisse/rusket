use std::cell::RefCell;

use ahash::{AHashMap, AHashSet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc};

struct RowScratch {
    vals: Vec<f32>,
    stamp: Vec<u32>,
    epoch: u32,
    touched: Vec<u32>,
    co_counts: Vec<u32>,
}

impl RowScratch {
    const fn new() -> Self {
        Self {
            vals: Vec::new(),
            stamp: Vec::new(),
            epoch: 0,
            touched: Vec::new(),
            co_counts: Vec::new(),
        }
    }

    fn reset(&mut self, n: usize, track_counts: bool) {
        if self.vals.len() < n {
            self.vals.resize(n, 0.0);
            self.stamp.resize(n, 0);
        }
        if track_counts && self.co_counts.len() < n {
            self.co_counts.resize(n, 0);
        }
        if self.epoch == u32::MAX {
            self.stamp.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
        self.touched.clear();
    }
}

thread_local! {
    static KNN_SCRATCH: RefCell<RowScratch> = const { RefCell::new(RowScratch::new()) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KnnMode {
    #[default]
    Item,
    User,
}

// Item mode computes A^T * B (n_items x n_items); User mode computes A * B^T (n_users x n_users).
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

    let transposed: CsrMatrix;
    let (lhs, rhs, n_out): (CsrView<'_>, CsrView<'_>, usize) = match mode {
        KnnMode::Item => {
            transposed = a.transpose();
            (transposed.as_view(), *b, a.n_cols())
        }
        KnnMode::User => {
            transposed = b.transpose();
            (*a, transposed.as_view(), a.n_rows())
        }
    };

    let apply_shrink = shrinkage > 0.0;
    let build_row = |row: usize| -> Vec<(i32, f32)> {
        if k == 0 {
            return Vec::new();
        }
        KNN_SCRATCH.with(|cell| {
            let ws = &mut *cell.borrow_mut();
            ws.reset(n_out, apply_shrink);
            let tag = ws.epoch;

            let l_lo = lhs.indptr()[row] as usize;
            let l_hi = lhs.indptr()[row + 1] as usize;
            for (&mid_raw, &lv) in lhs.indices()[l_lo..l_hi].iter().zip(&lhs.data()[l_lo..l_hi]) {
                let mid = mid_raw as usize;
                let r_lo = rhs.indptr()[mid] as usize;
                let r_hi = rhs.indptr()[mid + 1] as usize;
                for (&col_raw, &rv) in rhs.indices()[r_lo..r_hi].iter().zip(&rhs.data()[r_lo..r_hi]) {
                    let c = col_raw as usize;
                    if ws.stamp[c] != tag {
                        ws.stamp[c] = tag;
                        ws.vals[c] = 0.0;
                        if apply_shrink {
                            ws.co_counts[c] = 0;
                        }
                        ws.touched.push(c as u32);
                    }
                    ws.vals[c] += lv * rv;
                    if apply_shrink {
                        ws.co_counts[c] += 1;
                    }
                }
            }

            let mut entries: Vec<(i32, f32)> = Vec::with_capacity(ws.touched.len());
            for &c_u32 in &ws.touched {
                let c = c_u32 as usize;
                if c == row {
                    continue;
                }
                let mut v = ws.vals[c];
                if apply_shrink {
                    let cnt = ws.co_counts[c] as f32;
                    v *= cnt / (cnt + shrinkage);
                }
                if v != 0.0 && v.is_finite() {
                    entries.push((c as i32, v));
                }
            }

            if entries.len() > k {
                entries.select_nth_unstable_by(k - 1, cmp_score_desc);
                entries.truncate(k);
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            entries
        })
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_out).into_par_iter().map(build_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<(i32, f32)>> = (0..n_out).map(build_row).collect();

    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(n_out + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    indptr.push(0i64);
    for row in rows {
        for (c, v) in row {
            indices.push(c);
            data.push(v);
        }
        indptr.push(indices.len() as i64);
    }
    CsrMatrix::new(indptr, indices, data, n_out, n_out)
}

fn cosine_normalize(mat: &CsrView<'_>, mode: KnnMode) -> Result<CsrMatrix> {
    let mut data = mat.data().to_vec();
    match mode {
        KnnMode::User => {
            for r in 0..mat.n_rows() {
                let lo = mat.indptr()[r] as usize;
                let hi = mat.indptr()[r + 1] as usize;
                let norm = data[lo..hi]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt();
                if norm > 0.0 {
                    let inv = (1.0 / norm) as f32;
                    for v in &mut data[lo..hi] {
                        *v *= inv;
                    }
                }
            }
        }
        KnnMode::Item => {
            let mut col_sq = vec![0.0f64; mat.n_cols()];
            for (&c, &v) in mat.indices().iter().zip(&data) {
                col_sq[c as usize] += (v as f64) * (v as f64);
            }
            let inv_col: Vec<f32> = col_sq
                .into_iter()
                .map(|sq| if sq > 0.0 { (1.0 / sq.sqrt()) as f32 } else { 0.0 })
                .collect();
            for (&c, v) in mat.indices().iter().zip(&mut data) {
                *v *= inv_col[c as usize];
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
}

#[derive(Debug, Clone)]
pub struct Knn {
    pub mode: KnnMode,
    pub k: usize,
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
    pub fn new(mode: KnnMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    pub fn k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    pub fn shrinkage(mut self, shrinkage: f32) -> Self {
        self.shrinkage = shrinkage;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<KnnModel> {
        let canon = (!interactions.is_canonical()).then(|| {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            m
        });
        let view = canon.as_ref().map_or(*interactions, CsrMatrix::as_view);
        let normed = cosine_normalize(&view, self.mode)?;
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

#[derive(Debug, Clone)]
pub struct KnnModel {
    pub mode: KnnMode,
    pub similarity: CsrMatrix,
    pub n_users: usize,
    pub n_items: usize,
    pub k: usize,
    pub shrinkage: f32,
}

impl KnnModel {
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
        if n == 0 || self.n_items == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut acc: AHashMap<i32, f64> = AHashMap::new();
        let sim_view = self.similarity.as_view();
        match self.mode {
            KnnMode::Item => {
                let (u_items, u_vals) = interactions.row(user_id)?;
                for (&j_raw, &u_val) in u_items.iter().zip(u_vals) {
                    let j = j_raw as usize;
                    if j >= sim_view.n_rows() {
                        continue;
                    }
                    let (nbrs, sims) = sim_view.row(j)?;
                    for (&item, &sim) in nbrs.iter().zip(sims) {
                        if (item as usize) < self.n_items {
                            *acc.entry(item).or_insert(0.0) += (sim as f64) * (u_val as f64);
                        }
                    }
                }
            }
            KnnMode::User => {
                if user_id < sim_view.n_rows() {
                    let (nbrs, sims) = sim_view.row(user_id)?;
                    for (&v_raw, &sim) in nbrs.iter().zip(sims) {
                        let v = v_raw as usize;
                        if v >= interactions.n_rows() {
                            continue;
                        }
                        let (v_items, v_vals) = interactions.row(v)?;
                        for (&item, &v_val) in v_items.iter().zip(v_vals) {
                            if (item as usize) < self.n_items {
                                *acc.entry(item).or_insert(0.0) += (sim as f64) * (v_val as f64);
                            }
                        }
                    }
                }
            }
        }

        let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(acc.len());
        for (id, total) in acc {
            let score = total as f32;
            if score <= 0.0 || !score.is_finite() {
                continue;
            }
            if exclude_sorted.is_some_and(|ex| ex.binary_search(&id).is_ok()) {
                continue;
            }
            ranked.push((id, score));
        }
        if ranked.len() > n {
            ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
            ranked.truncate(n);
        }
        ranked.sort_unstable_by(cmp_score_desc);
        Ok(ranked.into_iter().unzip())
    }
}

fn check_csr_shape(w_indptr: &[i64], n_items: usize, active_mask: Option<&[bool]>) -> Result<()> {
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if w_indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "w_indptr len ({}) != n_items + 1 ({expected})",
            w_indptr.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask len ({}) != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

fn check_user_vec(user_indices: &[i32], user_data: &[f32], n_items: usize) -> Result<()> {
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len ({}) != user_data len ({})",
            user_indices.len(),
            user_data.len()
        )));
    }
    for (&id, &v) in user_indices.iter().zip(user_data) {
        if id < 0 || (id as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "user item index {id} out of bounds for n_items={n_items}"
            )));
        }
        if !v.is_finite() {
            return Err(Error::NumericalFailure(format!(
                "non-finite user weight {v} for item {id}"
            )));
        }
    }
    Ok(())
}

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
    check_csr_shape(w_indptr, n_items, active_mask)?;
    check_user_vec(user_indices, user_data, n_items)?;

    let mut acc: AHashMap<i32, f64> = AHashMap::new();
    for (&j_raw, &u_val) in user_indices.iter().zip(user_data) {
        let (nbrs, sims) = checked_csr_row(w_indptr, w_indices, w_data, j_raw as usize, n_items)?;
        if u_val == 0.0 || n == 0 {
            continue;
        }
        let uv = u_val as f64;
        for (&col, &sim) in nbrs.iter().zip(sims) {
            *acc.entry(col).or_insert(0.0) += (sim as f64) * uv;
        }
    }
    if n == 0 || acc.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let unsorted_excl: Option<AHashSet<i32>> = exclude_sorted
        .filter(|ex| !ex.windows(2).all(|w| w[0] <= w[1]))
        .map(|ex| ex.iter().copied().collect());

    let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(acc.len());
    for (id, total) in acc {
        let score = total as f32;
        if score <= 0.0 || !score.is_finite() {
            continue;
        }
        if active_mask.is_some_and(|m| !m[id as usize]) {
            continue;
        }
        let excluded = match (&unsorted_excl, exclude_sorted) {
            (Some(set), _) => set.contains(&id),
            (None, Some(sorted)) => sorted.binary_search(&id).is_ok(),
            _ => false,
        };
        if !excluded {
            ranked.push((id, score));
        }
    }
    if ranked.len() > n {
        ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
        ranked.truncate(n);
    }
    ranked.sort_unstable_by(cmp_score_desc);
    Ok(ranked.into_iter().unzip())
}

pub fn itemknn_similar_items_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_csr_shape(w_indptr, n_items, active_mask)?;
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
    let lo =
        usize::try_from(w_indptr[item_id]).map_err(|_| Error::InvalidIndex(format!("negative indptr[{item_id}]")))?;
    let hi = usize::try_from(w_indptr[item_id + 1])
        .map_err(|_| Error::InvalidIndex(format!("negative indptr[{}]", item_id + 1)))?;
    if lo > hi || hi > w_indices.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "invalid CSR row slice [{lo}..{hi}] for indices len {}",
            w_indices.len()
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let self_id = item_id as i32;
    let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(hi - lo);
    for (&col, &val) in w_indices[lo..hi].iter().zip(&w_data[lo..hi]) {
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
        ranked.push((col, val));
    }
    if ranked.len() > n {
        ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
        ranked.truncate(n);
    }
    ranked.sort_unstable_by(cmp_score_desc);
    Ok(ranked.into_iter().unzip())
}

pub fn itemknn_similar_items_batch_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_csr_shape(w_indptr, n_items, active_mask)?;
    let run = |&id: &usize| itemknn_similar_items_from_csr(w_indptr, w_indices, w_data, n_items, id, n, active_mask);
    #[cfg(feature = "parallel")]
    return item_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return item_ids.iter().map(run).collect();
}

pub fn itemknn_score_candidates_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    check_csr_shape(w_indptr, n_items, None)?;
    check_user_vec(user_indices, user_data, n_items)?;

    let mut targets: AHashMap<i32, f64> = AHashMap::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        targets.entry(cid).or_insert(0.0);
    }

    for (&j_raw, &u_val) in user_indices.iter().zip(user_data) {
        let (nbrs, sims) = checked_csr_row(w_indptr, w_indices, w_data, j_raw as usize, n_items)?;
        if u_val == 0.0 || candidate_ids.is_empty() {
            continue;
        }
        let uv = u_val as f64;
        for (&col, &sim) in nbrs.iter().zip(sims) {
            if let Some(slot) = targets.get_mut(&col) {
                *slot += (sim as f64) * uv;
            }
        }
    }
    Ok(candidate_ids.iter().map(|cid| targets[cid] as f32).collect())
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
