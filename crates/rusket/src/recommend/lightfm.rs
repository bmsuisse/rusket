use ahash::AHashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, randn_vec};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_from_scores};
use crate::math::simd;

const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const EULER_GAMMA: f32 = 0.577_215_7;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightFmLoss {
    #[default]
    Warp,
    Bpr,
    Logistic,
}

#[derive(Debug, Clone)]
pub struct LightFm {
    pub factors: usize,
    pub loss: LightFmLoss,
    pub learning_rate: f32,
    pub user_alpha: f32,
    pub item_alpha: f32,
    pub max_sampled: usize,
    pub epochs: usize,
    pub seed: u64,
}

impl Default for LightFm {
    fn default() -> Self {
        Self {
            factors: 32,
            loss: LightFmLoss::Warp,
            learning_rate: 0.05,
            user_alpha: 0.0,
            item_alpha: 0.0,
            max_sampled: 10,
            epochs: 20,
            seed: 42,
        }
    }
}

struct FeatureParams {
    emb: Vec<f32>,
    bias: Vec<f32>,
    sq_emb: Vec<f32>,
    sq_bias: Vec<f32>,
    k: usize,
}

impl FeatureParams {
    fn new(n_features: usize, k: usize, seed: u64) -> Self {
        let scale = 0.5 / (k as f32).sqrt();
        Self {
            emb: randn_vec(n_features * k, scale, seed),
            bias: vec![0.0f32; n_features],
            sq_emb: vec![1.0f32; n_features * k],
            sq_bias: vec![1.0f32; n_features],
            k,
        }
    }

    #[inline]
    fn project(&self, idx: &[i32], val: &[f32], out: &mut [f32]) -> f32 {
        project_features(idx, val, &self.emb, &self.bias, self.k, out)
    }

    #[inline]
    fn adagrad_step(&mut self, idx: &[i32], val: &[f32], grad_rep: &[f32], grad_bias: f32, lr: f32, alpha: f32) {
        let k = self.k;
        for (&f_raw, &v) in idx.iter().zip(val) {
            let fi = f_raw as usize;
            let base = fi * k;
            for (d, &gr) in grad_rep.iter().enumerate().take(k) {
                let pos = base + d;
                let g = gr * v + alpha * self.emb[pos];
                self.sq_emb[pos] += g * g;
                self.emb[pos] -= (lr / self.sq_emb[pos].sqrt()) * g;
            }
            if grad_bias != 0.0 || alpha != 0.0 {
                let gb = grad_bias * v + alpha * self.bias[fi];
                self.sq_bias[fi] += gb * gb;
                self.bias[fi] -= (lr / self.sq_bias[fi].sqrt()) * gb;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn adagrad_step_diff(
        &mut self,
        pos_idx: &[i32],
        pos_val: &[f32],
        neg_idx: &[i32],
        neg_val: &[f32],
        grad_neg: &[f32],
        coeff: f32,
        lr: f32,
        alpha: f32,
        agg: &mut AHashMap<i32, f32>,
    ) {
        agg.clear();
        for (&f, &v) in pos_idx.iter().zip(pos_val) {
            *agg.entry(f).or_insert(0.0) -= v;
        }
        for (&f, &v) in neg_idx.iter().zip(neg_val) {
            *agg.entry(f).or_insert(0.0) += v;
        }
        let k = self.k;
        for (&f_raw, &net_v) in agg.iter() {
            if net_v == 0.0 && alpha == 0.0 {
                continue;
            }
            let fi = f_raw as usize;
            let base = fi * k;
            for (d, &gr) in grad_neg.iter().enumerate().take(k) {
                let pos = base + d;
                let g = gr * net_v + alpha * self.emb[pos];
                self.sq_emb[pos] += g * g;
                self.emb[pos] -= (lr / self.sq_emb[pos].sqrt()) * g;
            }
            if coeff != 0.0 || alpha != 0.0 {
                let gb = coeff * net_v + alpha * self.bias[fi];
                self.sq_bias[fi] += gb * gb;
                self.bias[fi] -= (lr / self.sq_bias[fi].sqrt()) * gb;
            }
        }
    }
}

#[inline]
fn project_features(idx: &[i32], val: &[f32], emb: &[f32], bias: &[f32], k: usize, out: &mut [f32]) -> f32 {
    out.fill(0.0);
    let mut b = 0.0f32;
    for (&f_raw, &v) in idx.iter().zip(val) {
        let fi = f_raw as usize;
        simd::axpy(v, &emb[fi * k..(fi + 1) * k], out);
        b += v * bias[fi];
    }
    b
}

fn identity_csr(n: usize) -> Result<CsrMatrix> {
    CsrMatrix::new((0..=n as i64).collect(), (0..n as i32).collect(), vec![1.0f32; n], n, n)
}

#[inline]
fn draw_negative(rng: &mut XorShift64, n_items: usize, seen_sorted: &[i32]) -> usize {
    loop {
        let cand = rng.next_usize(n_items);
        if seen_sorted.binary_search(&(cand as i32)).is_err() {
            return cand;
        }
    }
}

#[inline]
fn harmonic(r: usize) -> f32 {
    if r == 0 {
        return 0.0;
    }
    if r <= 1000 {
        (1..=r).map(|m| 1.0 / (m as f32)).sum()
    } else {
        (r as f32).ln() + EULER_GAMMA
    }
}

fn fold_feature_table(csr: &CsrView<'_>, emb: &[f32], bias: &[f32], k: usize) -> (Vec<f32>, Vec<f32>) {
    let n_rows = csr.n_rows();
    let fold_row = |r: usize| -> (Vec<f32>, f32) {
        let (idx, val) = csr.row(r).expect("row in bounds");
        let mut vec = vec![0.0f32; k];
        let b = project_features(idx, val, emb, bias, k, &mut vec);
        (vec, b)
    };
    #[cfg(feature = "parallel")]
    let rows: Vec<(Vec<f32>, f32)> = (0..n_rows).into_par_iter().map(fold_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<(Vec<f32>, f32)> = (0..n_rows).map(fold_row).collect();

    let mut factors = Vec::with_capacity(n_rows * k);
    let mut biases = Vec::with_capacity(n_rows);
    for (v, b) in rows {
        factors.extend_from_slice(&v);
        biases.push(b);
    }
    (factors, biases)
}

impl LightFm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn loss(mut self, loss: LightFmLoss) -> Self {
        self.loss = loss;
        self
    }

    pub fn learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn user_alpha(mut self, user_alpha: f32) -> Self {
        self.user_alpha = user_alpha;
        self
    }

    pub fn item_alpha(mut self, item_alpha: f32) -> Self {
        self.item_alpha = item_alpha;
        self
    }

    pub fn max_sampled(mut self, max_sampled: usize) -> Self {
        self.max_sampled = max_sampled;
        self
    }

    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn check_params(&self) -> Result<()> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if !self.user_alpha.is_finite() || self.user_alpha < 0.0 {
            return Err(Error::InvalidParameter("user_alpha must be finite and >= 0".into()));
        }
        if !self.item_alpha.is_finite() || self.item_alpha < 0.0 {
            return Err(Error::InvalidParameter("item_alpha must be finite and >= 0".into()));
        }
        if self.loss == LightFmLoss::Warp && self.max_sampled == 0 {
            return Err(Error::InvalidParameter("max_sampled must be > 0 for WARP loss".into()));
        }
        Ok(())
    }

    pub fn fit(
        &self,
        interactions: &CsrView<'_>,
        user_features: Option<&CsrView<'_>>,
        item_features: Option<&CsrView<'_>>,
    ) -> Result<LightFmModel> {
        self.check_params()?;
        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        if n_users == 0 || n_items == 0 {
            return Err(Error::InvalidShape(
                "interactions must have non-zero n_users and n_items".into(),
            ));
        }
        if let Some(uf) = user_features
            && uf.n_rows() != n_users
        {
            return Err(Error::InvalidShape(format!(
                "user_features has {} rows, expected {n_users}",
                uf.n_rows()
            )));
        }
        if let Some(itf) = item_features
            && itf.n_rows() != n_items
        {
            return Err(Error::InvalidShape(format!(
                "item_features has {} rows, expected {n_items}",
                itf.n_rows()
            )));
        }

        let id_u = user_features.is_none().then(|| identity_csr(n_users)).transpose()?;
        let id_i = item_features.is_none().then(|| identity_csr(n_items)).transpose()?;
        let uf_view = user_features
            .copied()
            .unwrap_or_else(|| id_u.as_ref().unwrap().as_view());
        let if_view = item_features
            .copied()
            .unwrap_or_else(|| id_i.as_ref().unwrap().as_view());

        let n_uf = uf_view.n_cols();
        let n_if = if_view.n_cols();
        let k = self.factors;

        let canon = (!interactions.is_canonical()).then(|| {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            m
        });
        let inter = canon.as_ref().map_or(*interactions, CsrMatrix::as_view);

        let mut positives: Vec<(usize, usize)> = Vec::with_capacity(inter.nnz());
        let mut user_pos: Vec<Vec<i32>> = vec![Vec::new(); n_users];
        for (u, pos_list) in user_pos.iter_mut().enumerate() {
            let (cols, vals) = inter.row(u)?;
            for (&c, &v) in cols.iter().zip(vals) {
                if v > 0.0 {
                    positives.push((u, c as usize));
                    pos_list.push(c);
                }
            }
        }

        let mut u_params = FeatureParams::new(n_uf, k, self.seed);
        let mut i_params = FeatureParams::new(n_if, k, self.seed.wrapping_add(1));

        if !positives.is_empty() && self.epochs > 0 {
            let mut rng = XorShift64::new(self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
            let (mut u_vec, mut pos_vec, mut neg_vec) = (vec![0.0f32; k], vec![0.0f32; k], vec![0.0f32; k]);
            let (mut gu, mut gi, mut gj) = (vec![0.0f32; k], vec![0.0f32; k], vec![0.0f32; k]);
            let mut agg_feats: AHashMap<i32, f32> = AHashMap::new();
            let (lr, u_alpha, i_alpha) = (self.learning_rate, self.user_alpha, self.item_alpha);

            for _ in 0..self.epochs {
                rng.shuffle(&mut positives);
                for &(u, pos_i) in &positives {
                    let seen = user_pos[u].as_slice();
                    if seen.len() >= n_items {
                        continue;
                    }
                    let (uf_ix, uf_v) = uf_view.row(u)?;
                    let (pi_ix, pi_v) = if_view.row(pos_i)?;
                    let ub = u_params.project(uf_ix, uf_v, &mut u_vec);
                    let pb = i_params.project(pi_ix, pi_v, &mut pos_vec);
                    let pos_score = ub + pb + simd::dot(&u_vec, &pos_vec);

                    match self.loss {
                        LightFmLoss::Warp => {
                            let mut trials = 0usize;
                            let mut picked = None;
                            for _ in 0..self.max_sampled {
                                let cand = draw_negative(&mut rng, n_items, seen);
                                trials += 1;
                                let (ni_ix, ni_v) = if_view.row(cand)?;
                                let nb = i_params.project(ni_ix, ni_v, &mut neg_vec);
                                if ub + nb + simd::dot(&u_vec, &neg_vec) + 1.0 > pos_score {
                                    picked = Some(cand);
                                    break;
                                }
                            }
                            if let Some(neg_j) = picked {
                                let w = harmonic(((n_items - 1) / trials.max(1)).max(1));
                                let (ni_ix, ni_v) = if_view.row(neg_j)?;
                                for d in 0..k {
                                    gu[d] = w * (neg_vec[d] - pos_vec[d]);
                                    gj[d] = w * u_vec[d];
                                }
                                u_params.adagrad_step(uf_ix, uf_v, &gu, 0.0, lr, u_alpha);
                                i_params.adagrad_step_diff(
                                    pi_ix,
                                    pi_v,
                                    ni_ix,
                                    ni_v,
                                    &gj,
                                    w,
                                    lr,
                                    i_alpha,
                                    &mut agg_feats,
                                );
                            }
                        }
                        LightFmLoss::Bpr => {
                            let neg_j = draw_negative(&mut rng, n_items, seen);
                            let (ni_ix, ni_v) = if_view.row(neg_j)?;
                            let nb = i_params.project(ni_ix, ni_v, &mut neg_vec);
                            let coeff = 1.0 - sigmoid(pos_score - (ub + nb + simd::dot(&u_vec, &neg_vec)));
                            for d in 0..k {
                                gu[d] = coeff * (neg_vec[d] - pos_vec[d]);
                                gj[d] = coeff * u_vec[d];
                            }
                            u_params.adagrad_step(uf_ix, uf_v, &gu, 0.0, lr, u_alpha);
                            i_params.adagrad_step_diff(
                                pi_ix,
                                pi_v,
                                ni_ix,
                                ni_v,
                                &gj,
                                coeff,
                                lr,
                                i_alpha,
                                &mut agg_feats,
                            );
                        }
                        LightFmLoss::Logistic => {
                            let g_pos = -(1.0 - sigmoid(pos_score));
                            for d in 0..k {
                                gu[d] = g_pos * pos_vec[d];
                                gi[d] = g_pos * u_vec[d];
                            }
                            u_params.adagrad_step(uf_ix, uf_v, &gu, g_pos, lr, u_alpha);
                            i_params.adagrad_step(pi_ix, pi_v, &gi, g_pos, lr, i_alpha);

                            let neg_j = draw_negative(&mut rng, n_items, seen);
                            let (ni_ix, ni_v) = if_view.row(neg_j)?;
                            let ub2 = u_params.project(uf_ix, uf_v, &mut u_vec);
                            let nb = i_params.project(ni_ix, ni_v, &mut neg_vec);
                            let g_neg = sigmoid(ub2 + nb + simd::dot(&u_vec, &neg_vec));
                            for d in 0..k {
                                gu[d] = g_neg * neg_vec[d];
                                gj[d] = g_neg * u_vec[d];
                            }
                            u_params.adagrad_step(uf_ix, uf_v, &gu, g_neg, lr, u_alpha);
                            i_params.adagrad_step(ni_ix, ni_v, &gj, g_neg, lr, i_alpha);
                        }
                    }
                }
            }
        }

        let (user_factors, user_biases) = fold_feature_table(&uf_view, &u_params.emb, &u_params.bias, k);
        let (item_factors, item_biases) = fold_feature_table(&if_view, &i_params.emb, &i_params.bias, k);

        Ok(LightFmModel {
            user_feature_embeddings: u_params.emb,
            item_feature_embeddings: i_params.emb,
            user_feature_biases: u_params.bias,
            item_feature_biases: i_params.bias,
            user_factors,
            item_factors,
            user_biases,
            item_biases,
            n_users,
            n_items,
            n_user_features: n_uf,
            n_item_features: n_if,
            factors: k,
        })
    }
}

#[derive(Debug, Clone)]
pub struct LightFmModel {
    pub user_feature_embeddings: Vec<f32>,
    pub item_feature_embeddings: Vec<f32>,
    pub user_feature_biases: Vec<f32>,
    pub item_feature_biases: Vec<f32>,
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub user_biases: Vec<f32>,
    pub item_biases: Vec<f32>,
    pub n_users: usize,
    pub n_items: usize,
    pub n_user_features: usize,
    pub n_item_features: usize,
    pub factors: usize,
}

impl LightFmModel {
    pub fn recommend_items(
        &self,
        user_id: usize,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if user_id >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_users={}",
                self.n_users
            )));
        }
        let k = self.factors;
        Ok(self.rank_for_vec(
            &self.user_factors[user_id * k..(user_id + 1) * k],
            self.user_biases[user_id],
            n,
            exclude_sorted,
        ))
    }

    pub fn recommend_cold_user(
        &self,
        feat_indices: &[i32],
        feat_values: &[f32],
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if feat_indices.len() != feat_values.len() {
            return Err(Error::InvalidShape(format!(
                "feat_indices len {} != feat_values len {}",
                feat_indices.len(),
                feat_values.len()
            )));
        }
        for (&f, &v) in feat_indices.iter().zip(feat_values) {
            if f < 0 || (f as usize) >= self.n_user_features {
                return Err(Error::InvalidIndex(format!(
                    "user feature index {f} out of bounds for n_user_features={}",
                    self.n_user_features
                )));
            }
            if !v.is_finite() {
                return Err(Error::NumericalFailure(format!("non-finite feature value {v}")));
            }
        }
        let mut u_vec = vec![0.0f32; self.factors];
        let u_bias = project_features(
            feat_indices,
            feat_values,
            &self.user_feature_embeddings,
            &self.user_feature_biases,
            self.factors,
            &mut u_vec,
        );
        Ok(self.rank_for_vec(&u_vec, u_bias, n, exclude_sorted))
    }

    #[allow(clippy::type_complexity)]
    pub fn recommend_batch(
        &self,
        user_ids: &[usize],
        n: usize,
        exclude_indptr: Option<&[i64]>,
        exclude_indices: Option<&[i32]>,
    ) -> Result<Vec<(i32, Vec<(i32, f32)>)>> {
        let biases = ScoreBiases {
            global: 0.0,
            user: Some(&self.user_biases),
            item: Some(&self.item_biases),
        };
        let (out_u, out_i, out_s) = score_users_tiled(
            &self.user_factors,
            self.n_users,
            &self.item_factors,
            self.n_items,
            self.factors,
            biases,
            exclude_indptr,
            exclude_indices,
            Some(user_ids),
            n,
            SCORE_BUDGET_BYTES,
        )?;
        let mut grouped = Vec::with_capacity(user_ids.len());
        let mut pos = 0usize;
        for &u in user_ids {
            let uid = u as i32;
            let mut items = Vec::new();
            while pos < out_u.len() && out_u[pos] == uid {
                items.push((out_i[pos], out_s[pos]));
                pos += 1;
            }
            grouped.push((uid, items));
        }
        Ok(grouped)
    }

    fn rank_for_vec(
        &self,
        u_vec: &[f32],
        u_bias: f32,
        n: usize,
        exclude_sorted: Option<&[i32]>,
    ) -> (Vec<i32>, Vec<f32>) {
        if n == 0 || self.n_items == 0 {
            return (Vec::new(), Vec::new());
        }
        let k = self.factors;
        let scores: Vec<f32> = (0..self.n_items)
            .map(|i| u_bias + self.item_biases[i] + simd::dot(u_vec, &self.item_factors[i * k..(i + 1) * k]))
            .collect();
        top_k_from_scores(&scores, n, exclude_sorted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_cluster_interactions() -> CsrMatrix {
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for u in 0..4i32 {
            for i in 0..4i32 {
                rows.push(u);
                cols.push(i);
                vals.push(1.0);
            }
        }
        for u in 4..8i32 {
            for i in 4..8i32 {
                rows.push(u);
                cols.push(i);
                vals.push(1.0);
            }
        }
        CsrMatrix::from_coo(&rows, &cols, &vals, 8, 8).unwrap()
    }

    #[test]
    fn warp_recovers_two_cluster_structure() {
        let inter = two_cluster_interactions();
        let model = LightFm::new()
            .factors(16)
            .loss(LightFmLoss::Warp)
            .learning_rate(0.1)
            .epochs(40)
            .max_sampled(8)
            .seed(42)
            .fit(&inter.as_view(), None, None)
            .unwrap();

        for u in 0..4usize {
            let (recs, _) = model.recommend_items(u, 4, None).unwrap();
            assert_eq!(recs.len(), 4);
            assert!(
                recs.iter().all(|&i| (0..4).contains(&i)),
                "cluster 0 user {u} got {recs:?}"
            );
        }
        for u in 4..8usize {
            let (recs, _) = model.recommend_items(u, 4, None).unwrap();
            assert_eq!(recs.len(), 4);
            assert!(
                recs.iter().all(|&i| (4..8).contains(&i)),
                "cluster 1 user {u} got {recs:?}"
            );
        }
        let batch = model.recommend_batch(&[0, 5], 2, None, None).unwrap();
        assert_eq!(batch.len(), 2);
        assert!(batch[0].1.iter().all(|&(i, _)| (0..4).contains(&i)));
        assert!(batch[1].1.iter().all(|&(i, _)| (4..8).contains(&i)));
    }

    #[test]
    fn bpr_and_logistic_are_deterministic() {
        let inter = two_cluster_interactions();
        for loss in [LightFmLoss::Bpr, LightFmLoss::Logistic] {
            let builder = LightFm::new()
                .factors(8)
                .loss(loss)
                .learning_rate(0.08)
                .epochs(15)
                .seed(123);
            let m1 = builder.fit(&inter.as_view(), None, None).unwrap();
            let m2 = builder.fit(&inter.as_view(), None, None).unwrap();
            assert_eq!(m1.user_factors, m2.user_factors);
            assert_eq!(m1.item_factors, m2.item_factors);
            assert_eq!(m1.user_biases, m2.user_biases);
            assert_eq!(m1.item_biases, m2.item_biases);
        }
    }

    #[test]
    fn cold_start_user_feature_scoring_matches_cluster() {
        let inter = two_cluster_interactions();
        let uf = CsrMatrix::from_coo(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 0, 0, 0, 1, 1, 1, 1], &[1.0; 8], 8, 2).unwrap();
        let itf = CsrMatrix::from_coo(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 0, 0, 0, 1, 1, 1, 1], &[1.0; 8], 8, 2).unwrap();
        let model = LightFm::new()
            .factors(8)
            .loss(LightFmLoss::Warp)
            .learning_rate(0.1)
            .epochs(30)
            .seed(7)
            .fit(&inter.as_view(), Some(&uf.as_view()), Some(&itf.as_view()))
            .unwrap();

        let (c0, _) = model.recommend_cold_user(&[0], &[1.0], 4, None).unwrap();
        assert!(c0.iter().all(|&i| (0..4).contains(&i)), "cold user 0 got {c0:?}");
        let (c1, _) = model.recommend_cold_user(&[1], &[1.0], 4, None).unwrap();
        assert!(c1.iter().all(|&i| (4..8).contains(&i)), "cold user 1 got {c1:?}");
    }

    #[test]
    fn invalid_shapes_and_parameters_return_err() {
        let inter = two_cluster_interactions();
        let bad = CsrMatrix::from_coo(&[0], &[0], &[1.0], 3, 2).unwrap();
        assert!(LightFm::new().factors(0).fit(&inter.as_view(), None, None).is_err());
        assert!(
            LightFm::new()
                .learning_rate(-0.1)
                .fit(&inter.as_view(), None, None)
                .is_err()
        );
        assert!(
            LightFm::new()
                .user_alpha(-1.0)
                .fit(&inter.as_view(), None, None)
                .is_err()
        );
        assert!(LightFm::new().max_sampled(0).fit(&inter.as_view(), None, None).is_err());
        assert!(
            LightFm::new()
                .fit(&inter.as_view(), Some(&bad.as_view()), None)
                .is_err()
        );
        assert!(
            LightFm::new()
                .fit(&inter.as_view(), None, Some(&bad.as_view()))
                .is_err()
        );

        let model = LightFm::new()
            .factors(4)
            .epochs(1)
            .fit(&inter.as_view(), None, None)
            .unwrap();
        assert!(model.recommend_items(99, 2, None).is_err());
        assert!(model.recommend_cold_user(&[0], &[1.0, 2.0], 2, None).is_err());
        assert!(model.recommend_cold_user(&[99], &[1.0], 2, None).is_err());
    }
}
