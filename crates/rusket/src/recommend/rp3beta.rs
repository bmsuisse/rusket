use std::cell::RefCell;

use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::scoring::{checked_csr_row, cmp_score_desc, top_k_from_scores, top_k_from_scores_masked};

struct WalkScratch {
    acc: Vec<f64>,
    stamp: Vec<u32>,
    epoch: u32,
    touched: Vec<usize>,
}

impl WalkScratch {
    const fn new() -> Self {
        Self {
            acc: Vec::new(),
            stamp: Vec::new(),
            epoch: 0,
            touched: Vec::new(),
        }
    }

    fn reset(&mut self, n: usize) {
        if self.acc.len() < n {
            self.acc.resize(n, 0.0);
            self.stamp.resize(n, 0);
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
    static WALK_SCRATCH: RefCell<WalkScratch> = const { RefCell::new(WalkScratch::new()) };
}

#[derive(Debug, Clone)]
pub struct Rp3Beta {
    pub alpha: f32,
    pub beta: f32,
    pub top_k: usize,
    pub normalize_similarity: bool,
}

impl Default for Rp3Beta {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            beta: 0.4,
            top_k: 100,
            normalize_similarity: false,
        }
    }
}

impl Rp3Beta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn normalize_similarity(mut self, normalize_similarity: bool) -> Self {
        self.normalize_similarity = normalize_similarity;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<Rp3BetaModel> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidParameter("alpha must be finite and >= 0".into()));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(Error::InvalidParameter("beta must be finite and >= 0".into()));
        }

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        if n_users == 0 || n_items == 0 || self.top_k == 0 {
            return Ok(Rp3BetaModel {
                indptr: vec![0usize; n_items + 1],
                indices: Vec::new(),
                data: Vec::new(),
                n_items,
            });
        }

        let ip = interactions.indptr();
        let ix = interactions.indices();
        let dt = interactions.data();

        let mut user_deg = vec![0.0f64; n_users];
        let mut item_deg = vec![0.0f64; n_items];
        let mut item_counts = vec![0usize; n_items + 1];
        for u in 0..n_users {
            let (lo, hi) = (ip[u] as usize, ip[u + 1] as usize);
            let mut sum_u = 0.0f64;
            for p in lo..hi {
                let v = dt[p] as f64;
                if v > 0.0 {
                    let it = ix[p] as usize;
                    sum_u += v;
                    item_deg[it] += v;
                    item_counts[it + 1] += 1;
                }
            }
            user_deg[u] = sum_u;
        }
        for i in 0..n_items {
            item_counts[i + 1] += item_counts[i];
        }

        let p_ui: Vec<f64> = {
            let mut out = vec![0.0f64; dt.len()];
            for u in 0..n_users {
                let du = user_deg[u];
                if du <= 0.0 {
                    continue;
                }
                let inv_u = 1.0 / du;
                let (lo, hi) = (ip[u] as usize, ip[u + 1] as usize);
                for p in lo..hi {
                    let v = dt[p] as f64;
                    if v > 0.0 {
                        out[p] = v * inv_u;
                    }
                }
            }
            out
        };

        let nnz_pos = item_counts[n_items];
        let mut p_iu_users = vec![0usize; nnz_pos];
        let mut p_iu_vals = vec![0.0f64; nnz_pos];
        let mut cursor = item_counts[..n_items].to_vec();
        for u in 0..n_users {
            let (lo, hi) = (ip[u] as usize, ip[u + 1] as usize);
            for p in lo..hi {
                let v = dt[p] as f64;
                if v > 0.0 {
                    let it = ix[p] as usize;
                    let slot = cursor[it];
                    p_iu_users[slot] = u;
                    p_iu_vals[slot] = v / item_deg[it];
                    cursor[it] += 1;
                }
            }
        }

        let alpha = self.alpha as f64;
        let beta = self.beta as f64;
        let pop_penalty: Vec<f64> = item_deg
            .iter()
            .map(|&d| {
                if d <= 0.0 {
                    0.0
                } else if beta == 0.0 {
                    1.0
                } else {
                    d.powf(-beta)
                }
            })
            .collect();

        let top_k = self.top_k;
        let normalize = self.normalize_similarity;

        let compute_row = |item_i: usize| -> (Vec<usize>, Vec<f32>) {
            WALK_SCRATCH.with(|cell| {
                let ws = &mut *cell.borrow_mut();
                ws.reset(n_items);
                let tag = ws.epoch;

                for p in item_counts[item_i]..item_counts[item_i + 1] {
                    let u = p_iu_users[p];
                    let w_iu = p_iu_vals[p];
                    if w_iu == 0.0 {
                        continue;
                    }
                    let (u_lo, u_hi) = (ip[u] as usize, ip[u + 1] as usize);
                    for up in u_lo..u_hi {
                        let w_uj = p_ui[up];
                        if w_uj == 0.0 {
                            continue;
                        }
                        let j = ix[up] as usize;
                        if j == item_i {
                            continue;
                        }
                        if ws.stamp[j] != tag {
                            ws.stamp[j] = tag;
                            ws.acc[j] = 0.0;
                            ws.touched.push(j);
                        }
                        ws.acc[j] += w_iu * w_uj;
                    }
                }

                let mut scored: Vec<(i32, f32)> = Vec::with_capacity(ws.touched.len());
                for &j in &ws.touched {
                    let raw = ws.acc[j];
                    if raw <= 0.0 || !raw.is_finite() {
                        continue;
                    }
                    let powered = if alpha == 1.0 {
                        raw
                    } else if alpha == 0.0 {
                        1.0
                    } else {
                        raw.powf(alpha)
                    };
                    let val = (powered * pop_penalty[j]) as f32;
                    if val > 0.0 && val.is_finite() {
                        scored.push((j as i32, val));
                    }
                }
                if scored.is_empty() {
                    return (Vec::new(), Vec::new());
                }
                if scored.len() > top_k {
                    scored.select_nth_unstable_by(top_k - 1, cmp_score_desc);
                    scored.truncate(top_k);
                }
                scored.sort_unstable_by_key(|&(c, _)| c);

                if normalize {
                    let total: f64 = scored.iter().map(|&(_, v)| v as f64).sum();
                    if total <= 0.0 || !total.is_finite() {
                        return (Vec::new(), Vec::new());
                    }
                    let inv = 1.0 / total;
                    let cols = scored.iter().map(|&(c, _)| c as usize).collect();
                    let vals = scored.iter().map(|&(_, v)| (v as f64 * inv) as f32).collect();
                    (cols, vals)
                } else {
                    let cols = scored.iter().map(|&(c, _)| c as usize).collect();
                    let vals = scored.iter().map(|&(_, v)| v).collect();
                    (cols, vals)
                }
            })
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<(Vec<usize>, Vec<f32>)> = (0..n_items).into_par_iter().map(compute_row).collect();
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<(Vec<usize>, Vec<f32>)> = (0..n_items).map(compute_row).collect();

        let total_nnz: usize = rows.iter().map(|(c, _)| c.len()).sum();
        let mut indptr = Vec::with_capacity(n_items + 1);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut data = Vec::with_capacity(total_nnz);
        indptr.push(0usize);
        for (cols, vals) in rows {
            indices.extend(cols);
            data.extend(vals);
            indptr.push(indices.len());
        }
        Ok(Rp3BetaModel {
            indptr,
            indices,
            data,
            n_items,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Rp3BetaModel {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f32>,
    pub n_items: usize,
}

impl Rp3BetaModel {
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_indices.len() != user_data.len() {
            return Err(Error::InvalidShape(format!(
                "user_indices len {} != user_data len {}",
                user_indices.len(),
                user_data.len()
            )));
        }
        if n == 0 || self.n_items == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut scores = vec![0.0f32; self.n_items];
        for (&it_raw, &w) in user_indices.iter().zip(user_data) {
            if it_raw < 0 || (it_raw as usize) >= self.n_items {
                return Err(Error::InvalidIndex(format!(
                    "item index {it_raw} out of bounds for n_items={}",
                    self.n_items
                )));
            }
            let it = it_raw as usize;
            for p in self.indptr[it]..self.indptr[it + 1] {
                scores[self.indices[p]] += w * self.data[p];
            }
        }
        Ok(top_k_from_scores(&scores, n, exclude_sorted))
    }

    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
            let (ix, dt) = interactions.row(uid)?;
            self.recommend_items(ix, dt, n, exclude_seen.then_some(ix))
        };
        #[cfg(feature = "parallel")]
        return user_ids.par_iter().map(run).collect();
        #[cfg(not(feature = "parallel"))]
        return user_ids.iter().map(run).collect();
    }

    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let lo = self.indptr[item_id];
        let hi = self.indptr[item_id + 1];
        let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(hi - lo);
        for p in lo..hi {
            let j = self.indices[p];
            let v = self.data[p];
            if j != item_id && v.is_finite() {
                ranked.push((j as i32, v));
            }
        }
        if ranked.len() > n {
            ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
            ranked.truncate(n);
        }
        ranked.sort_unstable_by(cmp_score_desc);
        Ok(ranked.into_iter().unzip())
    }
}

fn check_rp3_slices(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    active_mask: Option<&[bool]>,
) -> Result<()> {
    let expected = n_items
        .checked_add(1)
        .ok_or_else(|| Error::CapacityExceeded("n_items + 1 overflow".into()))?;
    if w_indptr.len() != expected {
        return Err(Error::InvalidShape(format!(
            "w_indptr len {} != n_items + 1 ({expected})",
            w_indptr.len()
        )));
    }
    if w_indices.len() != w_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "w_indices len ({}) != w_data len ({})",
            w_indices.len(),
            w_data.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask len {} != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_from_csr(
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
    check_rp3_slices(w_indptr, w_indices, w_data, n_items, active_mask)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len {} != user_data len {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut scores = vec![0.0f32; n_items];
    for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
        if it_raw < 0 || (it_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {it_raw} out of bounds for n_items={n_items}"
            )));
        }
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, it_raw as usize, n_items)?;
        for (&j, &w_ij) in cols.iter().zip(vals) {
            scores[j as usize] += u_val * w_ij;
        }
    }
    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

#[allow(clippy::too_many_arguments)]
pub fn rp3beta_recommend_batch_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    fit_indptr: &[i64],
    fit_indices: &[i32],
    fit_data: &[f32],
    user_ids: &[usize],
    n: usize,
    exclude_seen: bool,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_rp3_slices(w_indptr, w_indices, w_data, n_items, active_mask)?;
    if fit_indices.len() != fit_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "fit_indices len ({}) != fit_data len ({})",
            fit_indices.len(),
            fit_data.len()
        )));
    }
    let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        let (ix, dt) = checked_csr_row(fit_indptr, fit_indices, fit_data, uid, n_items)?;
        rp3beta_recommend_from_csr(
            w_indptr,
            w_indices,
            w_data,
            n_items,
            ix,
            dt,
            n,
            exclude_seen.then_some(ix),
            active_mask,
        )
    };
    #[cfg(feature = "parallel")]
    return user_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return user_ids.iter().map(run).collect();
}

pub fn rp3beta_similar_items_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_rp3_slices(w_indptr, w_indices, w_data, n_items, active_mask)?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, item_id, n_items)?;
    let mut ranked: Vec<(i32, f32)> = Vec::with_capacity(cols.len());
    for (&j_raw, &v) in cols.iter().zip(vals) {
        let j = j_raw as usize;
        if j != item_id && v.is_finite() && active_mask.is_none_or(|m| m[j]) {
            ranked.push((j_raw, v));
        }
    }
    if ranked.len() > n {
        ranked.select_nth_unstable_by(n - 1, cmp_score_desc);
        ranked.truncate(n);
    }
    ranked.sort_unstable_by(cmp_score_desc);
    Ok(ranked.into_iter().unzip())
}

pub fn rp3beta_similar_items_batch_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_rp3_slices(w_indptr, w_indices, w_data, n_items, active_mask)?;
    let run = |&id: &usize| rp3beta_similar_items_from_csr(w_indptr, w_indices, w_data, n_items, id, n, active_mask);
    #[cfg(feature = "parallel")]
    return item_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return item_ids.iter().map(run).collect();
}

pub fn rp3beta_score_candidates_from_csr(
    w_indptr: &[i64],
    w_indices: &[i32],
    w_data: &[f32],
    n_items: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    check_rp3_slices(w_indptr, w_indices, w_data, n_items, None)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices len {} != user_data len {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    for &it_raw in user_indices {
        if it_raw < 0 || (it_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {it_raw} out of bounds for n_items={n_items}"
            )));
        }
    }
    let mut targets: AHashMap<i32, f32> = AHashMap::with_capacity(candidate_ids.len());
    for &cid in candidate_ids {
        if cid < 0 || (cid as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "candidate item_id {cid} out of bounds for n_items={n_items}"
            )));
        }
        targets.entry(cid).or_insert(0.0);
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }
    for (&it_raw, &u_val) in user_indices.iter().zip(user_data) {
        let (cols, vals) = checked_csr_row(w_indptr, w_indices, w_data, it_raw as usize, n_items)?;
        for (&j, &w_ij) in cols.iter().zip(vals) {
            if let Some(slot) = targets.get_mut(&j) {
                *slot += u_val * w_ij;
            }
        }
    }
    Ok(candidate_ids.iter().map(|cid| targets[cid]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;

    fn clustered_csr() -> CsrMatrix {
        // Cluster A: items 0, 1, 2, 3 (users 0, 1, 2, 3)
        // Cluster B: items 4, 5, 6, 7 (users 4, 5, 6, 7)
        let rows = [
            0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, // cluster A
            4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, // cluster B
        ];
        let cols = [
            0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3, // cluster A
            4, 5, 6, 4, 5, 7, 4, 6, 7, 5, 6, 7, // cluster B
        ];
        let vals = [1.0f32; 24];
        CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
    }

    #[test]
    fn rp3beta_recovers_clusters_and_excludes_seen() {
        let csr = clustered_csr();
        let model = Rp3Beta::new()
            .alpha(0.85)
            .beta(0.4)
            .top_k(10)
            .fit(&csr.as_view())
            .unwrap();

        // User 0 has seen {0, 1, 2}, should rank item 3 highest.
        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores[0] > 0.0);
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        // Diagonal must be zero.
        for i in 0..model.n_items {
            let s = model.indptr[i];
            let e = model.indptr[i + 1];
            assert!(!model.indices[s..e].contains(&i), "diagonal entry at {i}");
        }

        // similar_items for item 0 should return items from {1, 2, 3}.
        let (sim_ids, _) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        for &id in &sim_ids {
            assert!((1..=3).contains(&id), "unexpected neighbor {id}");
        }
    }

    #[test]
    fn rp3beta_normalize_and_batch_and_determinism() {
        let csr = clustered_csr();
        let builder = Rp3Beta::new()
            .alpha(0.75)
            .beta(0.25)
            .top_k(4)
            .normalize_similarity(true);
        let m1 = builder.fit(&csr.as_view()).unwrap();
        let m2 = builder.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.indptr, m2.indptr);
        assert_eq!(m1.indices, m2.indices);
        assert_eq!(m1.data, m2.data);

        for i in 0..m1.n_items {
            let s = m1.indptr[i];
            let e = m1.indptr[i + 1];
            let row_sum: f32 = m1.data[s..e].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-5, "row {i} sum={row_sum}");
        }

        let batch = m1.recommend_batch(&csr.as_view(), &[0, 4], 2, true).unwrap();
        assert_eq!(batch[0].0[0], 3);
        assert_eq!(batch[1].0[0], 7);
    }

    #[test]
    fn rp3beta_validates_inputs() {
        let csr = clustered_csr();
        assert!(Rp3Beta::new().alpha(-0.1).fit(&csr.as_view()).is_err());
        assert!(Rp3Beta::new().beta(f32::NAN).fit(&csr.as_view()).is_err());
        let model = Rp3Beta::new().fit(&csr.as_view()).unwrap();
        assert!(model.similar_items(99, 5).is_err());
        assert!(model.recommend_items(&[0, 1], &[1.0], 5, None).is_err());
    }

    fn model_csr_i64_i32(model: &Rp3BetaModel) -> (Vec<i64>, Vec<i32>) {
        let ip = model.indptr.iter().map(|&v| v as i64).collect();
        let ix = model.indices.iter().map(|&v| v as i32).collect();
        (ip, ix)
    }

    #[test]
    fn rp3beta_borrowed_slice_kernels_match_owned_model() {
        let csr = clustered_csr();
        let model = Rp3Beta::new()
            .alpha(0.85)
            .beta(0.4)
            .top_k(10)
            .fit(&csr.as_view())
            .unwrap();
        let (w_ip, w_ix) = model_csr_i64_i32(&model);
        let fit_v = csr.as_view();
        let (u_ix, u_dt) = fit_v.row(0).unwrap();

        // recommend_from_csr parity
        let expected = model.recommend_items(u_ix, u_dt, 5, Some(u_ix)).unwrap();
        let actual = rp3beta_recommend_from_csr(
            &w_ip,
            &w_ix,
            &model.data,
            model.n_items,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            None,
        )
        .unwrap();
        assert_eq!(actual, expected);

        // recommend_from_csr with active_mask
        let mut mask = vec![true; model.n_items];
        mask[3] = false;
        let masked = rp3beta_recommend_from_csr(
            &w_ip,
            &w_ix,
            &model.data,
            model.n_items,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            Some(&mask),
        )
        .unwrap();
        assert!(!masked.0.contains(&3));

        // recommend_batch_from_csr parity
        let batch_expected = model.recommend_batch(&fit_v, &[0, 4], 4, true).unwrap();
        let batch_actual = rp3beta_recommend_batch_from_csr(
            &w_ip,
            &w_ix,
            &model.data,
            model.n_items,
            fit_v.indptr(),
            fit_v.indices(),
            fit_v.data(),
            &[0, 4],
            4,
            true,
            None,
        )
        .unwrap();
        assert_eq!(batch_actual, batch_expected);

        // similar_items and similar_items_batch parity + active_mask
        let sim_exp = model.similar_items(0, 4).unwrap();
        let sim_act = rp3beta_similar_items_from_csr(&w_ip, &w_ix, &model.data, model.n_items, 0, 4, None).unwrap();
        assert_eq!(sim_act, sim_exp);
        let sim_batch =
            rp3beta_similar_items_batch_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[0, 4], 3, Some(&mask))
                .unwrap();
        assert!(!sim_batch[0].0.contains(&3));
        assert_eq!(
            sim_batch[1],
            rp3beta_similar_items_from_csr(&w_ip, &w_ix, &model.data, model.n_items, 4, 3, Some(&mask)).unwrap()
        );

        // score_candidates parity including duplicates
        let all_ids: Vec<i32> = (0..model.n_items as i32).collect();
        let (full_ids, full_scores) = model.recommend_items(u_ix, u_dt, model.n_items, None).unwrap();
        let cands = [3, 0, 7, 3, 2];
        let cand_scores =
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, u_ix, u_dt, &cands).unwrap();
        assert_eq!(cand_scores.len(), cands.len());
        assert_eq!(cand_scores[0], cand_scores[3]);
        for (&cid, &sc) in cands.iter().zip(cand_scores.iter()) {
            let pos = full_ids.iter().position(|&id| id == cid).unwrap();
            assert_eq!(sc, full_scores[pos]);
        }
        assert_eq!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, u_ix, u_dt, &all_ids)
                .unwrap()
                .len(),
            model.n_items
        );
    }

    #[test]
    fn rp3beta_borrowed_slice_validation_and_zero_len() {
        let csr = clustered_csr();
        let model = Rp3Beta::new().fit(&csr.as_view()).unwrap();
        let (w_ip, w_ix) = model_csr_i64_i32(&model);
        let bad_mask = [true; 2];

        assert!(
            rp3beta_recommend_from_csr(&w_ip[..3], &w_ix, &model.data, model.n_items, &[], &[], 3, None, None).is_err()
        );
        assert!(
            rp3beta_recommend_from_csr(
                &w_ip,
                &w_ix,
                &model.data,
                model.n_items,
                &[],
                &[],
                3,
                None,
                Some(&bad_mask)
            )
            .is_err()
        );
        assert!(
            rp3beta_similar_items_from_csr(&w_ip, &w_ix, &model.data, model.n_items, 0, 3, Some(&bad_mask)).is_err()
        );
        assert!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[0], &[1.0, 2.0], &[1])
                .is_err()
        );
        assert!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[99], &[1.0], &[1]).is_err()
        );
        assert!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[0], &[1.0], &[-1]).is_err()
        );
        assert!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[0], &[1.0], &[99]).is_err()
        );
        assert!(
            rp3beta_score_candidates_from_csr(&w_ip, &w_ix, &model.data, model.n_items, &[0], &[1.0], &[])
                .unwrap()
                .is_empty()
        );
        assert!(
            rp3beta_recommend_from_csr(&[0], &[], &[], 0, &[], &[], 5, None, Some(&[]))
                .unwrap()
                .0
                .is_empty()
        );
    }
}
