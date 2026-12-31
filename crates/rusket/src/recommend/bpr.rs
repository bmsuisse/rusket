//! Safe Bayesian Personalized Ranking (BPR) for implicit collaborative filtering.

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, random_factors};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

/// Builder for fitting a [`BprModel`] with safe partitioned/mini-batch SGD.
#[derive(Debug, Clone)]
pub struct Bpr {
    /// Number of latent factors.
    pub factors: usize,
    /// SGD learning rate.
    pub learning_rate: f32,
    /// L2 regularization strength.
    pub regularization: f32,
    /// Number of epochs (each samples `nnz` interaction triplets).
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Exponent for optional popularity-weighted negative sampling (`0.0` = uniform).
    pub neg_popularity_alpha: f32,
}

impl Default for Bpr {
    fn default() -> Self {
        Self {
            factors: 64,
            learning_rate: 0.05,
            regularization: 0.01,
            iterations: 30,
            seed: 42,
            neg_popularity_alpha: 0.0,
        }
    }
}

impl Bpr {
    /// Create a new [`Bpr`] builder with default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of latent factors.
    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    /// Set the SGD learning rate.
    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Set the L2 regularization strength.
    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    /// Set the number of training epochs.
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the exponent for popularity-weighted negative sampling (`0.0` = uniform).
    pub fn neg_popularity_alpha(mut self, alpha: f32) -> Self {
        self.neg_popularity_alpha = alpha;
        self
    }

    /// Fit the BPR model on an implicit interaction CSR matrix.
    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<BprModel> {
        self.fit_with_progress(interactions, None)
    }

    /// Fit the BPR model with an optional [`ProgressObserver`].
    pub fn fit_with_progress(
        &self,
        interactions: &CsrView<'_>,
        progress: Option<&dyn ProgressObserver>,
    ) -> Result<BprModel> {
        if self.factors == 0 {
            return Err(Error::InvalidParameter("factors must be > 0".into()));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::InvalidParameter("learning_rate must be finite and > 0".into()));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(Error::InvalidParameter("regularization must be finite and >= 0".into()));
        }
        if !self.neg_popularity_alpha.is_finite() || self.neg_popularity_alpha < 0.0 {
            return Err(Error::InvalidParameter(
                "neg_popularity_alpha must be finite and >= 0".into(),
            ));
        }

        let n_users = interactions.n_rows();
        let n_items = interactions.n_cols();
        let k = self.factors;

        let mut user_factors = random_factors(n_users, k, self.seed);
        let mut item_factors = random_factors(n_items, k, self.seed.wrapping_add(1));

        // Ensure canonical sorted rows so binary_search is always exact, and drop
        // non-positive weights so negative entries are never treated as positive
        // implicit interactions (matching RP3Beta and LightFM).
        let has_non_positive = interactions.data().iter().any(|&v| v <= 0.0);
        let owned_canon: Option<CsrMatrix> = if !has_non_positive && interactions.is_canonical() {
            None
        } else {
            let mut m = interactions.to_owned();
            m.sort_and_sum_duplicates();
            if m.data().iter().any(|&v| v <= 0.0) {
                m = filter_positive_csr(&m)?;
            }
            Some(m)
        };
        let csr = match &owned_canon {
            Some(m) => m.as_view(),
            None => *interactions,
        };

        let indptr = csr.indptr();
        let indices = csr.indices();
        let n_interactions = indices.len();

        if n_interactions == 0 || n_users == 0 || n_items <= 1 || self.iterations == 0 {
            return Ok(BprModel {
                user_factors,
                item_factors,
                n_users,
                n_items,
                factors: k,
            });
        }

        // Flatten interactions for uniform interaction-level sampling.
        let mut inter_users: Vec<u32> = Vec::with_capacity(n_interactions);
        let mut inter_items: Vec<u32> = Vec::with_capacity(n_interactions);
        for u in 0..n_users {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            for &it in &indices[s..e] {
                inter_users.push(u as u32);
                inter_items.push(it as u32);
            }
        }

        // Optional popularity-weighted negative sampling CDF.
        let neg_cdf: Option<Vec<f64>> = if self.neg_popularity_alpha > 0.0 {
            let mut counts = vec![0u64; n_items];
            for &it in indices {
                counts[it as usize] += 1;
            }
            let alpha = self.neg_popularity_alpha as f64;
            let mut cdf = Vec::with_capacity(n_items);
            let mut acc = 0.0f64;
            for c in counts {
                let w = ((c as f64) + 1.0).powf(alpha);
                acc += w;
                cdf.push(acc);
            }
            if acc > 0.0 {
                for v in &mut cdf {
                    *v /= acc;
                }
                Some(cdf)
            } else {
                None
            }
        } else {
            None
        };

        let lr = self.learning_rate;
        let reg = self.regularization;
        let lr_reg = lr * reg;

        #[cfg(feature = "parallel")]
        let use_parallel = n_users >= 64 && n_interactions >= 2048;
        #[cfg(not(feature = "parallel"))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;

                let n_chunks = (rayon::current_num_threads() * 2).clamp(2, 32).min(n_users);
                let users_per_chunk = n_users.div_ceil(n_chunks);
                let n_rounds = 4usize;

                // Pre-group interaction indices per disjoint user range.
                let mut chunk_inters: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_chunks];
                for u in 0..n_users {
                    let c = u / users_per_chunk;
                    let s = indptr[u] as usize;
                    let e = indptr[u + 1] as usize;
                    if e - s < n_items {
                        let dst = &mut chunk_inters[c];
                        for &it in &indices[s..e] {
                            dst.push((u as u32, it as u32));
                        }
                    }
                }

                // Split user_factors into disjoint mutable slices (zero unsafe).
                let mut user_slices: Vec<&mut [f32]> = user_factors.chunks_mut(users_per_chunk * k).collect();
                let actual_chunks = user_slices.len();
                let mut chunk_bufs: Vec<(Vec<f32>, Vec<u8>, Vec<u32>)> = (0..actual_chunks)
                    .map(|cid| {
                        if chunk_inters[cid].is_empty() {
                            (Vec::new(), Vec::new(), Vec::new())
                        } else {
                            (vec![0.0f32; n_items * k], vec![0u8; n_items], Vec::new())
                        }
                    })
                    .collect();

                for iter in 0..self.iterations {
                    for round in 0..n_rounds {
                        let round_seed = self
                            .seed
                            .wrapping_add((iter as u64).wrapping_mul(1_000_003))
                            .wrapping_add((round as u64).wrapping_mul(100_003));
                        let item_ro: &[f32] = &item_factors;

                        user_slices
                            .par_iter_mut()
                            .zip(chunk_bufs.par_iter_mut())
                            .enumerate()
                            .for_each(|(cid, (u_slice, (delta, seen, touched)))| {
                                let u_base = cid * users_per_chunk;
                                let local_inters = &chunk_inters[cid];
                                let n_local = local_inters.len();
                                if n_local == 0 {
                                    return;
                                }

                                let mut rng =
                                    XorShift64::new(round_seed.wrapping_add((cid as u64).wrapping_mul(97_531)));
                                let mut u_snap = vec![0.0f32; k];
                                let samples = n_local.div_ceil(n_rounds);

                                for _ in 0..samples {
                                    let &(u_global, i_raw) = &local_inters[rng.next_usize(n_local)];
                                    let u = u_global as usize;
                                    let u_loc = (u - u_base) * k;
                                    let i = i_raw as usize;

                                    let u_pos = &indices[indptr[u] as usize..indptr[u + 1] as usize];
                                    let mut found = None;
                                    for _ in 0..32 {
                                        let cand = match &neg_cdf {
                                            Some(cdf) => sample_cdf(cdf, rng.next_f64()),
                                            None => rng.next_usize(n_items),
                                        };
                                        if cand != i && u_pos.binary_search(&(cand as i32)).is_err() {
                                            found = Some(cand);
                                            break;
                                        }
                                    }
                                    let Some(j) = found else { continue };

                                    let u_row = &mut u_slice[u_loc..u_loc + k];
                                    let i_row = &item_ro[i * k..(i + 1) * k];
                                    let j_row = &item_ro[j * k..(j + 1) * k];
                                    let diff = simd::dot(u_row, i_row) - simd::dot(u_row, j_row);
                                    let lr_d = lr * (1.0 - sigmoid(diff));

                                    u_snap.copy_from_slice(u_row);
                                    for f in 0..k {
                                        u_row[f] = u_snap[f] + lr_d * (i_row[f] - j_row[f]) - lr_reg * u_snap[f];
                                    }
                                    if seen[i] == 0 {
                                        seen[i] = 1;
                                        touched.push(i as u32);
                                    }
                                    if seen[j] == 0 {
                                        seen[j] = 1;
                                        touched.push(j as u32);
                                    }
                                    simd::axpy(lr_d, &u_snap, &mut delta[i * k..(i + 1) * k]);
                                    simd::axpy(-lr_d, &u_snap, &mut delta[j * k..(j + 1) * k]);
                                }
                            });

                        // Deterministic merge in chunk order and sparse buffer reset.
                        let item_decay = 1.0 - (lr_reg / n_rounds as f32).min(0.5);
                        if item_decay != 1.0 {
                            for v in &mut item_factors {
                                *v *= item_decay;
                            }
                        }
                        for (delta, seen, touched) in &mut chunk_bufs {
                            for it_u32 in touched.drain(..) {
                                let it = it_u32 as usize;
                                simd::axpy(
                                    1.0,
                                    &delta[it * k..(it + 1) * k],
                                    &mut item_factors[it * k..(it + 1) * k],
                                );
                                delta[it * k..(it + 1) * k].fill(0.0);
                                seen[it] = 0;
                            }
                        }
                    }

                    if let Some(obs) = progress {
                        obs.on_step(iter + 1, self.iterations, "bpr");
                    }
                }
            }
        } else {
            let mut order: Vec<u32> = (0..n_interactions as u32).collect();
            let mut u_snap = vec![0.0f32; k];

            for iter in 0..self.iterations {
                let mut rng = XorShift64::new(self.seed.wrapping_add(iter as u64).wrapping_add(17_001));
                rng.shuffle(&mut order);

                for &raw_idx in &order {
                    let idx = raw_idx as usize;
                    let u = inter_users[idx] as usize;
                    let i = inter_items[idx] as usize;

                    let u_start = indptr[u] as usize;
                    let u_end = indptr[u + 1] as usize;
                    let u_pos = &indices[u_start..u_end];

                    // Skip saturated users who have interacted with every item.
                    if u_pos.len() >= n_items {
                        continue;
                    }

                    // Sample negative item j not in u's positive history.
                    let mut found = None;
                    for _ in 0..32 {
                        let cand = match &neg_cdf {
                            Some(cdf) => sample_cdf(cdf, rng.next_f64()),
                            None => rng.next_usize(n_items),
                        };
                        if cand != i && u_pos.binary_search(&(cand as i32)).is_err() {
                            found = Some(cand);
                            break;
                        }
                    }
                    let j = match found {
                        Some(v) => v,
                        None => continue,
                    };

                    let u_off = u * k;
                    let i_off = i * k;
                    let j_off = j * k;

                    u_snap.copy_from_slice(&user_factors[u_off..u_off + k]);
                    let diff = simd::dot(&u_snap, &item_factors[i_off..i_off + k])
                        - simd::dot(&u_snap, &item_factors[j_off..j_off + k]);
                    let deriv = 1.0 - sigmoid(diff);
                    let lr_d = lr * deriv;

                    for f in 0..k {
                        let uf = u_snap[f];
                        let if_ = item_factors[i_off + f];
                        let jf = item_factors[j_off + f];
                        user_factors[u_off + f] = uf + lr_d * (if_ - jf) - lr_reg * uf;
                        item_factors[i_off + f] = if_ + lr_d * uf - lr_reg * if_;
                        item_factors[j_off + f] = jf - lr_d * uf - lr_reg * jf;
                    }
                }

                if let Some(obs) = progress {
                    obs.on_step(iter + 1, self.iterations, "bpr");
                }
            }
        }

        Ok(BprModel {
            user_factors,
            item_factors,
            n_users,
            n_items,
            factors: k,
        })
    }
}

#[inline]
fn filter_positive_csr(mat: &CsrMatrix) -> Result<CsrMatrix> {
    let n_rows = mat.n_rows();
    let n_cols = mat.n_cols();
    let ip = mat.indptr();
    let ix = mat.indices();
    let dt = mat.data();
    let mut out_ip = Vec::with_capacity(n_rows + 1);
    let mut out_ix = Vec::with_capacity(ix.len());
    let mut out_dt = Vec::with_capacity(dt.len());
    out_ip.push(0i64);
    for r in 0..n_rows {
        let s = ip[r] as usize;
        let e = ip[r + 1] as usize;
        for pos in s..e {
            if dt[pos] > 0.0 {
                out_ix.push(ix[pos]);
                out_dt.push(dt[pos]);
            }
        }
        out_ip.push(out_ix.len() as i64);
    }
    CsrMatrix::new(out_ip, out_ix, out_dt, n_rows, n_cols)
}

#[inline]
fn sample_cdf(cdf: &[f64], u: f64) -> usize {
    let idx = cdf.partition_point(|&v| v < u);
    idx.min(cdf.len() - 1)
}

/// Fitted BPR recommender model.
#[derive(Debug, Clone)]
pub struct BprModel {
    /// Row-major user latent factor matrix `(n_users, factors)`.
    pub user_factors: Vec<f32>,
    /// Row-major item latent factor matrix `(n_items, factors)`.
    pub item_factors: Vec<f32>,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Latent factor dimension.
    pub factors: usize,
}

impl BprModel {
    /// Score a `(user_id, item_id)` pair.
    pub fn score(&self, user_id: usize, item_id: usize) -> Result<f32> {
        if user_id >= self.n_users {
            return Err(Error::InvalidIndex(format!(
                "user_id {user_id} out of bounds for n_users={}",
                self.n_users
            )));
        }
        if item_id >= self.n_items {
            return Err(Error::InvalidIndex(format!(
                "item_id {item_id} out of bounds for n_items={}",
                self.n_items
            )));
        }
        let k = self.factors;
        Ok(simd::dot(
            &self.user_factors[user_id * k..(user_id + 1) * k],
            &self.item_factors[item_id * k..(item_id + 1) * k],
        ))
    }

    /// Recommend top-`n` items for `user_id`.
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
        let query = &self.user_factors[user_id * k..(user_id + 1) * k];
        top_k_for_vector(
            query,
            &self.item_factors,
            self.n_items,
            k,
            0.0,
            0.0,
            None,
            exclude_sorted,
            n,
        )
    }

    /// Batch-recommend top-`n` items for all users.
    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = match exclude {
            Some(csr) => (Some(csr.indptr()), Some(csr.indices())),
            None => (None, None),
        };
        const BUDGET_BYTES: usize = 64 * 1024 * 1024;
        score_users_tiled(
            &self.user_factors,
            self.n_users,
            &self.item_factors,
            self.n_items,
            self.factors,
            ScoreBiases::default(),
            exc_ip,
            exc_ix,
            None,
            n,
            BUDGET_BYTES,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpr_ignores_non_positive_weights_and_sums_duplicates() {
        let pos = CsrMatrix::from_coo(&[0, 1, 1, 2, 2], &[0, 0, 1, 1, 2], &[1.0; 5], 3, 3).unwrap();
        let neg = CsrMatrix::from_coo(
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 1, 2],
            &[1.0, -2.0, 1.0, 1.0, 1.0, 1.0],
            3,
            3,
        )
        .unwrap();
        let m_pos = Bpr::new()
            .factors(4)
            .iterations(10)
            .seed(42)
            .fit(&pos.as_view())
            .unwrap();
        let m_neg = Bpr::new()
            .factors(4)
            .iterations(10)
            .seed(42)
            .fit(&neg.as_view())
            .unwrap();
        assert_eq!(m_pos.user_factors, m_neg.user_factors);
        assert_eq!(m_pos.item_factors, m_neg.item_factors);

        // Unsorted duplicate entries: (+2, -1) -> +1 (kept), (+1, -2) -> -1 (dropped).
        let raw_ip = [0i64, 4, 6, 8];
        let raw_ix = [1i32, 0, 0, 1, 0, 1, 1, 2];
        let raw_dt = [1.0f32, 2.0, -1.0, -2.0, 1.0, 1.0, 1.0, 1.0];
        let raw = CsrView::new(&raw_ip, &raw_ix, &raw_dt, 3, 3).unwrap();
        let m_raw = Bpr::new().factors(4).iterations(10).seed(42).fit(&raw).unwrap();
        assert_eq!(m_pos.user_factors, m_raw.user_factors);
        assert_eq!(m_pos.item_factors, m_raw.item_factors);
    }
}
