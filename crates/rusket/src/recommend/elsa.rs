use ahash::AHashMap;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::CsrView;
use crate::error::{Error, Result};
use crate::math::rng::XorShift64;
use crate::math::scoring::{checked_csr_row, cmp_score_desc, top_k_from_scores_masked};
use crate::math::simd;

#[derive(Debug, Clone)]
pub struct Elsa {
    pub factors: usize,
    pub iterations: usize,
    pub learning_rate: f32,
    pub batch_size: usize,
    pub seed: u64,
}

impl Default for Elsa {
    fn default() -> Self {
        Self {
            factors: 64,
            iterations: 5,
            learning_rate: 0.01,
            batch_size: 1024,
            seed: 42,
        }
    }
}

impl Elsa {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<ElsaModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if self.batch_size == 0 {
            return Err(Error::InvalidParameter("batch_size must be > 0".into()));
        }

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let rank = self.factors.min(n_items.max(1));
        if n_items == 0 || n_users == 0 {
            return Ok(ElsaModel {
                factors: vec![0.0f32; n_items * rank],
                n_items,
                n_factors: rank,
            });
        }

        let (ip, ix, dt) = (interactions.indptr(), interactions.indices(), interactions.data());
        let mut rng = XorShift64::new(self.seed);
        let n_elem = n_items * rank;
        let mut a: Vec<f32> = (0..n_elem).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        unit_normalize_rows(&mut a, rank);

        let inv_user_norm: Vec<f32> = (0..n_users)
            .map(|u| {
                let sq: f64 = dt[ip[u] as usize..ip[u + 1] as usize]
                    .iter()
                    .map(|&v| {
                        let d = v as f64;
                        d * d
                    })
                    .sum();
                if sq > 0.0 { (1.0 / sq.sqrt()) as f32 } else { 0.0 }
            })
            .collect();

        let mut active_users: Vec<usize> = (0..n_users).filter(|&u| inv_user_norm[u] > 0.0).collect();
        if active_users.is_empty() {
            return Ok(ElsaModel {
                factors: a,
                n_items,
                n_factors: rank,
            });
        }

        #[cfg(feature = "parallel")]
        let par = Par::rayon(0);
        #[cfg(not(feature = "parallel"))]
        let par = Par::Seq;

        let max_bs = self.batch_size.min(active_users.len());
        let mut m1 = vec![0.0f32; n_elem];
        let mut m2 = vec![0.0f32; n_elem];
        let mut grad = vec![0.0f32; n_elem];
        let mut z_buf = vec![0.0f32; max_bs * rank];
        let mut t_buf = vec![0.0f32; max_bs * rank];
        let mut ga = vec![0.0f32; rank * rank];
        let mut gz = vec![0.0f32; rank * rank];

        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        let mut step = 0u32;

        for _ in 0..self.iterations {
            rng.shuffle(&mut active_users);
            for batch in active_users.chunks(self.batch_size) {
                let bs = batch.len();
                let inv_bs = 1.0 / bs as f32;
                let z = &mut z_buf[..bs * rank];
                let t = &mut t_buf[..bs * rank];

                let project_batch = |(b, z_row): (usize, &mut [f32])| {
                    z_row.fill(0.0);
                    let u = batch[b];
                    let norm = inv_user_norm[u];
                    for pos in ip[u] as usize..ip[u + 1] as usize {
                        let item = ix[pos] as usize;
                        simd::axpy(dt[pos] * norm, &a[item * rank..(item + 1) * rank], z_row);
                    }
                };
                #[cfg(feature = "parallel")]
                z.par_chunks_exact_mut(rank).enumerate().for_each(project_batch);
                #[cfg(not(feature = "parallel"))]
                z.chunks_exact_mut(rank).enumerate().for_each(project_batch);

                // Factored ELSA gradient avoids materializing the (bs x n_items) residual matrix.
                let a_ref = MatRef::from_row_major_slice(&a, n_items, rank);
                let z_ref = MatRef::from_row_major_slice(z, bs, rank);

                matmul(
                    MatMut::from_row_major_slice_mut(&mut ga, rank, rank),
                    Accum::Replace,
                    a_ref.transpose(),
                    a_ref,
                    1.0f32,
                    par,
                );
                for d in 0..rank {
                    ga[d * rank + d] -= 4.0;
                }
                matmul(
                    MatMut::from_row_major_slice_mut(&mut gz, rank, rank),
                    Accum::Replace,
                    z_ref.transpose(),
                    z_ref,
                    1.0f32,
                    par,
                );

                matmul(
                    MatMut::from_row_major_slice_mut(t, bs, rank),
                    Accum::Replace,
                    z_ref,
                    MatRef::from_row_major_slice(&ga, rank, rank),
                    1.0f32,
                    par,
                );
                matmul(
                    MatMut::from_row_major_slice_mut(&mut grad, n_items, rank),
                    Accum::Replace,
                    a_ref,
                    MatRef::from_row_major_slice(&gz, rank, rank),
                    inv_bs,
                    par,
                );

                for (b, &u) in batch.iter().enumerate() {
                    let scale = inv_user_norm[u] * inv_bs;
                    let t_row = &t[b * rank..(b + 1) * rank];
                    for pos in ip[u] as usize..ip[u + 1] as usize {
                        let item = ix[pos] as usize;
                        simd::axpy(dt[pos] * scale, t_row, &mut grad[item * rank..(item + 1) * rank]);
                    }
                }

                step = step.saturating_add(1);
                let lr_t =
                    self.learning_rate * (1.0 - BETA2.powi(step as i32)).sqrt() / (1.0 - BETA1.powi(step as i32));
                type AdamRow<'a> = (&'a mut [f32], (&'a mut [f32], (&'a mut [f32], &'a [f32])));
                let adam_row = |(a_row, (m1_row, (m2_row, g_row))): AdamRow<'_>| {
                    for f in 0..rank {
                        let g = g_row[f];
                        m1_row[f] = BETA1 * m1_row[f] + (1.0 - BETA1) * g;
                        m2_row[f] = BETA2 * m2_row[f] + (1.0 - BETA2) * g * g;
                        a_row[f] -= lr_t * m1_row[f] / (m2_row[f].sqrt() + EPS);
                    }
                    normalize_vec(a_row);
                };

                #[cfg(feature = "parallel")]
                a.par_chunks_exact_mut(rank)
                    .zip(
                        m1.par_chunks_exact_mut(rank)
                            .zip(m2.par_chunks_exact_mut(rank).zip(grad.par_chunks_exact(rank))),
                    )
                    .for_each(adam_row);
                #[cfg(not(feature = "parallel"))]
                a.chunks_exact_mut(rank)
                    .zip(
                        m1.chunks_exact_mut(rank)
                            .zip(m2.chunks_exact_mut(rank).zip(grad.chunks_exact(rank))),
                    )
                    .for_each(adam_row);
            }
        }

        unit_normalize_rows(&mut a, rank);
        Ok(ElsaModel {
            factors: a,
            n_items,
            n_factors: rank,
        })
    }
}

#[inline]
fn normalize_vec(row: &mut [f32]) {
    let sq = simd::dot(row, row) as f64;
    if sq > 1e-24 && sq.is_finite() {
        let inv = (1.0 / sq.sqrt()) as f32;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn unit_normalize_rows(buf: &mut [f32], width: usize) {
    #[cfg(feature = "parallel")]
    buf.par_chunks_exact_mut(width).for_each(normalize_vec);
    #[cfg(not(feature = "parallel"))]
    buf.chunks_exact_mut(width).for_each(normalize_vec);
}

#[derive(Debug, Clone)]
pub struct ElsaModel {
    pub factors: Vec<f32>,
    pub n_items: usize,
    pub n_factors: usize,
}

impl ElsaModel {
    pub fn recommend_items(
        &self,
        user_indices: &[i32],
        user_data: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        elsa_recommend_from_slice(
            &self.factors,
            self.n_items,
            self.n_factors,
            user_indices,
            user_data,
            n,
            exclude_sorted,
            None,
        )
    }

    pub fn recommend_batch(
        &self,
        interactions: &CsrView<'_>,
        user_ids: &[usize],
        n: usize,
        exclude_seen: bool,
    ) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
        elsa_recommend_batch_from_slice(
            &self.factors,
            self.n_items,
            self.n_factors,
            interactions.indptr(),
            interactions.indices(),
            interactions.data(),
            user_ids,
            n,
            exclude_seen,
            None,
        )
    }

    pub fn similar_items(&self, item_id: usize, n: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        elsa_similar_items_from_slice(&self.factors, self.n_items, self.n_factors, item_id, n, None)
    }
}

fn check_elsa_dims(factors: &[f32], n_items: usize, n_factors: usize, active_mask: Option<&[bool]>) -> Result<()> {
    let expected = n_items
        .checked_mul(n_factors)
        .ok_or_else(|| Error::CapacityExceeded("factors size overflow".into()))?;
    if factors.len() != expected {
        return Err(Error::InvalidShape(format!(
            "factors length {} != {n_items} * {n_factors}",
            factors.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != n_items
    {
        return Err(Error::InvalidShape(format!(
            "active_mask length {} != n_items ({n_items})",
            mask.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    n: usize,
    exclude_sorted: Option<&[i32]>,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_elsa_dims(factors, n_items, n_factors, active_mask)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if n == 0 || n_items == 0 || n_factors == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut latent = vec![0.0f32; n_factors];
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data) {
        if i_raw < 0 || (i_raw as usize) >= n_items {
            return Err(Error::InvalidIndex(format!(
                "item index {i_raw} out of bounds for n_items={n_items}"
            )));
        }
        let i = i_raw as usize;
        simd::axpy(u_i, &factors[i * n_factors..(i + 1) * n_factors], &mut latent);
    }

    let mut scores = vec![0.0f32; n_items];
    for (i, slot) in scores.iter_mut().enumerate() {
        *slot = simd::dot(&factors[i * n_factors..(i + 1) * n_factors], &latent);
    }
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data) {
        scores[i_raw as usize] -= u_i;
    }
    Ok(top_k_from_scores_masked(&scores, n, exclude_sorted, active_mask))
}

#[allow(clippy::too_many_arguments)]
pub fn elsa_recommend_batch_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    fit_indptr: &[i64],
    fit_indices: &[i32],
    fit_data: &[f32],
    user_ids: &[usize],
    n: usize,
    exclude_seen: bool,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_elsa_dims(factors, n_items, n_factors, active_mask)?;
    if fit_indices.len() != fit_data.len() {
        return Err(Error::InvalidSparseMatrix(format!(
            "fit_indices length ({}) != fit_data length ({})",
            fit_indices.len(),
            fit_data.len()
        )));
    }
    let run = |&uid: &usize| -> Result<(Vec<i32>, Vec<f32>)> {
        let (idx, val) = checked_csr_row(fit_indptr, fit_indices, fit_data, uid, n_items)?;
        let excl = exclude_seen.then_some(idx);
        elsa_recommend_from_slice(factors, n_items, n_factors, idx, val, n, excl, active_mask)
    };
    #[cfg(feature = "parallel")]
    return user_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return user_ids.iter().map(run).collect();
}

pub fn elsa_similar_items_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    item_id: usize,
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<(Vec<i32>, Vec<f32>)> {
    check_elsa_dims(factors, n_items, n_factors, active_mask)?;
    if item_id >= n_items {
        return Err(Error::InvalidIndex(format!(
            "item_id {item_id} out of bounds for n_items={n_items}"
        )));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let query = &factors[item_id * n_factors..(item_id + 1) * n_factors];
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(n_items - 1);
    for i in 0..n_items {
        if i == item_id || active_mask.is_some_and(|m| !m[i]) {
            continue;
        }
        let s = simd::dot(query, &factors[i * n_factors..(i + 1) * n_factors]);
        if s.is_finite() {
            cands.push((i as i32, s));
        }
    }
    if cands.len() > n {
        cands.select_nth_unstable_by(n - 1, cmp_score_desc);
        cands.truncate(n);
    }
    cands.sort_unstable_by(cmp_score_desc);
    Ok(cands.into_iter().unzip())
}

pub fn elsa_similar_items_batch_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    item_ids: &[usize],
    n: usize,
    active_mask: Option<&[bool]>,
) -> Result<Vec<(Vec<i32>, Vec<f32>)>> {
    check_elsa_dims(factors, n_items, n_factors, active_mask)?;
    let run = |&id: &usize| elsa_similar_items_from_slice(factors, n_items, n_factors, id, n, active_mask);
    #[cfg(feature = "parallel")]
    return item_ids.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    return item_ids.iter().map(run).collect();
}

pub fn elsa_score_candidates_from_slice(
    factors: &[f32],
    n_items: usize,
    n_factors: usize,
    user_indices: &[i32],
    user_data: &[f32],
    candidate_ids: &[i32],
) -> Result<Vec<f32>> {
    check_elsa_dims(factors, n_items, n_factors, None)?;
    if user_indices.len() != user_data.len() {
        return Err(Error::InvalidShape(format!(
            "user_indices length {} != user_data length {}",
            user_indices.len(),
            user_data.len()
        )));
    }
    if let Some(&bad) = user_indices.iter().find(|&&i| i < 0 || (i as usize) >= n_items) {
        return Err(Error::InvalidIndex(format!(
            "item index {bad} out of bounds for n_items={n_items}"
        )));
    }
    if let Some(&bad) = candidate_ids.iter().find(|&&c| c < 0 || (c as usize) >= n_items) {
        return Err(Error::InvalidIndex(format!(
            "candidate item_id {bad} out of bounds for n_items={n_items}"
        )));
    }
    if candidate_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut latent = vec![0.0f32; n_factors];
    let mut seen_sum: AHashMap<i32, f32> = AHashMap::with_capacity(user_indices.len());
    for (&i_raw, &u_i) in user_indices.iter().zip(user_data) {
        if n_factors > 0 {
            let i = i_raw as usize;
            simd::axpy(u_i, &factors[i * n_factors..(i + 1) * n_factors], &mut latent);
        }
        *seen_sum.entry(i_raw).or_insert(0.0) += u_i;
    }

    let scores = candidate_ids
        .iter()
        .map(|&cid| {
            let dot = if n_factors > 0 {
                let i = cid as usize;
                simd::dot(&factors[i * n_factors..(i + 1) * n_factors], &latent)
            } else {
                0.0
            };
            dot - seen_sum.get(&cid).copied().unwrap_or(0.0)
        })
        .collect();
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;

    fn clustered_csr() -> CsrMatrix {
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
    fn elsa_learns_clusters_and_unit_normalizes_rows() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(200)
            .learning_rate(0.02)
            .batch_size(8)
            .seed(42)
            .fit(&csr.as_view())
            .unwrap();

        // Verify unit-row normalization.
        for i in 0..model.n_items {
            let row = &model.factors[i * model.n_factors..(i + 1) * model.n_factors];
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "row {i} norm={norm}");
        }

        let (excl, data) = csr.as_view().row(0).unwrap();
        let (ids, scores) = model.recommend_items(excl, data, 3, Some(excl)).unwrap();
        assert_eq!(ids[0], 3, "expected cluster peer item 3 first, got {ids:?}");
        assert!(scores.iter().all(|s| s.is_finite()));
        for &id in &ids {
            assert!(excl.binary_search(&id).is_err());
        }

        let (sim_ids, sim_scores) = model.similar_items(0, 3).unwrap();
        assert_eq!(sim_ids.len(), 3);
        assert!(!sim_ids.contains(&0), "similar_items must exclude query item 0");
        assert!(sim_scores.iter().all(|s| s.is_finite()));
        let in_cluster = sim_ids.iter().filter(|&&id| (1..=3).contains(&id)).count();
        assert!(
            in_cluster >= 2,
            "expected at least 2 cluster A peers in top-3, got {sim_ids:?} (scores={sim_scores:?})"
        );
    }

    #[test]
    fn elsa_is_deterministic_and_validates_inputs() {
        let csr = clustered_csr();
        let b = Elsa::new().factors(4).iterations(5).batch_size(4).seed(7);
        let m1 = b.fit(&csr.as_view()).unwrap();
        let m2 = b.fit(&csr.as_view()).unwrap();
        assert_eq!(m1.factors, m2.factors);

        assert!(Elsa::new().factors(0).fit(&csr.as_view()).is_err());
        assert!(Elsa::new().learning_rate(0.0).fit(&csr.as_view()).is_err());
        assert!(Elsa::new().batch_size(0).fit(&csr.as_view()).is_err());
        assert!(m1.similar_items(99, 2).is_err());
        assert!(m1.recommend_items(&[0], &[1.0, 2.0], 2, None).is_err());
    }

    #[test]
    fn elsa_borrowed_slice_kernels_match_owned_model() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(10)
            .batch_size(4)
            .seed(7)
            .fit(&csr.as_view())
            .unwrap();
        let fit_v = csr.as_view();
        let (u_ix, u_dt) = fit_v.row(0).unwrap();

        let expected = model.recommend_items(u_ix, u_dt, 5, Some(u_ix)).unwrap();
        let actual = elsa_recommend_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            None,
        )
        .unwrap();
        assert_eq!(actual, expected);

        let mut mask = vec![true; model.n_items];
        mask[3] = false;
        let masked = elsa_recommend_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            u_ix,
            u_dt,
            5,
            Some(u_ix),
            Some(&mask),
        )
        .unwrap();
        assert!(!masked.0.contains(&3));

        let batch_exp = model.recommend_batch(&fit_v, &[0, 4], 4, true).unwrap();
        let batch_act = elsa_recommend_batch_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            fit_v.indptr(),
            fit_v.indices(),
            fit_v.data(),
            &[0, 4],
            4,
            true,
            None,
        )
        .unwrap();
        assert_eq!(batch_act, batch_exp);

        let sim_exp = model.similar_items(0, 4).unwrap();
        let sim_act =
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 0, 4, None).unwrap();
        assert_eq!(sim_act, sim_exp);
        let sim_batch = elsa_similar_items_batch_from_slice(
            &model.factors,
            model.n_items,
            model.n_factors,
            &[0, 4],
            3,
            Some(&mask),
        )
        .unwrap();
        assert!(!sim_batch[0].0.contains(&3));
        assert_eq!(
            sim_batch[1],
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 4, 3, Some(&mask)).unwrap()
        );

        let (full_ids, full_scores) = model.recommend_items(u_ix, u_dt, model.n_items, None).unwrap();
        let cands = [3, 0, 7, 3, 2];
        let cand_scores =
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, u_ix, u_dt, &cands)
                .unwrap();
        assert_eq!(cand_scores.len(), cands.len());
        assert_eq!(cand_scores[0], cand_scores[3]);
        for (&cid, &sc) in cands.iter().zip(cand_scores.iter()) {
            let pos = full_ids.iter().position(|&id| id == cid).unwrap();
            assert_eq!(sc, full_scores[pos]);
        }
    }

    #[test]
    fn elsa_borrowed_slice_validation_and_zero_len() {
        let csr = clustered_csr();
        let model = Elsa::new()
            .factors(4)
            .iterations(2)
            .batch_size(4)
            .seed(7)
            .fit(&csr.as_view())
            .unwrap();
        let bad_mask = [true; 2];

        assert!(
            elsa_recommend_from_slice(
                &model.factors[..4],
                model.n_items,
                model.n_factors,
                &[],
                &[],
                3,
                None,
                None
            )
            .is_err()
        );
        assert!(
            elsa_recommend_from_slice(
                &model.factors,
                model.n_items,
                model.n_factors,
                &[],
                &[],
                3,
                None,
                Some(&bad_mask),
            )
            .is_err()
        );
        assert!(
            elsa_similar_items_from_slice(&model.factors, model.n_items, model.n_factors, 0, 3, Some(&bad_mask))
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0, 2.0], &[1],)
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[99], &[1.0], &[1])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[-1])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[99])
                .is_err()
        );
        assert!(
            elsa_score_candidates_from_slice(&model.factors, model.n_items, model.n_factors, &[0], &[1.0], &[])
                .unwrap()
                .is_empty()
        );
        assert!(
            elsa_recommend_from_slice(&[], 0, 0, &[], &[], 5, None, Some(&[]))
                .unwrap()
                .0
                .is_empty()
        );
    }
}
