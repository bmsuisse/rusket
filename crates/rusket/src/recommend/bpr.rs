use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::math::activations::sigmoid;
use crate::math::rng::{XorShift64, random_factors};
use crate::math::scoring::{ScoreBiases, score_users_tiled, top_k_for_vector};
use crate::math::simd;
use crate::progress::ProgressObserver;

#[derive(Debug, Clone)]
pub struct Bpr {
    pub factors: usize,
    pub learning_rate: f32,
    pub regularization: f32,
    pub iterations: usize,
    pub seed: u64,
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn factors(mut self, factors: usize) -> Self {
        self.factors = factors;
        self
    }

    pub fn learning_rate(mut self, lr: f32) -> Self {
        self.learning_rate = lr;
        self
    }

    pub fn regularization(mut self, reg: f32) -> Self {
        self.regularization = reg;
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn neg_popularity_alpha(mut self, alpha: f32) -> Self {
        self.neg_popularity_alpha = alpha;
        self
    }

    pub fn fit(&self, interactions: &CsrView<'_>) -> Result<BprModel> {
        self.fit_with_progress(interactions, None)
    }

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

        // Canonicalize rows and keep only strictly positive summed interactions.
        let canonical = canonicalize_positive(interactions)?;
        let csr = canonical.as_ref().map_or(*interactions, CsrMatrix::as_view);
        let (indptr, indices) = (csr.indptr(), csr.indices());
        let nnz = indices.len();

        if nnz == 0 || n_users == 0 || n_items <= 1 || self.iterations == 0 {
            return Ok(BprModel {
                user_factors,
                item_factors,
                n_users,
                n_items,
                factors: k,
            });
        }

        let neg_cdf = build_popularity_cdf(indices, n_items, self.neg_popularity_alpha);
        let lr = self.learning_rate;
        let lr_reg = lr * self.regularization;

        #[cfg(feature = "parallel")]
        let parallel = n_users >= 64 && nnz >= 2048;
        #[cfg(not(feature = "parallel"))]
        let parallel = false;

        if parallel {
            #[cfg(feature = "parallel")]
            train_parallel(
                indptr,
                indices,
                n_users,
                n_items,
                k,
                lr,
                lr_reg,
                self.iterations,
                self.seed,
                neg_cdf.as_deref(),
                &mut user_factors,
                &mut item_factors,
                progress,
            );
        } else {
            train_sequential(
                indptr,
                indices,
                n_users,
                n_items,
                k,
                lr,
                lr_reg,
                self.iterations,
                self.seed,
                neg_cdf.as_deref(),
                &mut user_factors,
                &mut item_factors,
                progress,
            );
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

fn canonicalize_positive(view: &CsrView<'_>) -> Result<Option<CsrMatrix>> {
    if view.is_canonical() && view.data().iter().all(|&v| v > 0.0) {
        return Ok(None);
    }
    let mut owned = view.to_owned();
    owned.sort_and_sum_duplicates();
    if owned.data().iter().all(|&v| v > 0.0) {
        return Ok(Some(owned));
    }
    let n_rows = owned.n_rows();
    let n_cols = owned.n_cols();
    let (ip, ix, dt) = (owned.indptr(), owned.indices(), owned.data());
    let mut out_ip = Vec::with_capacity(n_rows + 1);
    let mut out_ix = Vec::with_capacity(ix.len());
    let mut out_dt = Vec::with_capacity(dt.len());
    out_ip.push(0i64);
    for r in 0..n_rows {
        for pos in ip[r] as usize..ip[r + 1] as usize {
            if dt[pos] > 0.0 {
                out_ix.push(ix[pos]);
                out_dt.push(dt[pos]);
            }
        }
        out_ip.push(out_ix.len() as i64);
    }
    Ok(Some(CsrMatrix::new(out_ip, out_ix, out_dt, n_rows, n_cols)?))
}

fn build_popularity_cdf(indices: &[i32], n_items: usize, alpha: f32) -> Option<Vec<f64>> {
    if alpha <= 0.0 {
        return None;
    }
    let mut counts = vec![0u64; n_items];
    for &item in indices {
        counts[item as usize] += 1;
    }
    let exp = alpha as f64;
    let mut cdf = Vec::with_capacity(n_items);
    let mut total = 0.0f64;
    for c in counts {
        total += ((c as f64) + 1.0).powf(exp);
        cdf.push(total);
    }
    if total <= 0.0 {
        return None;
    }
    for v in &mut cdf {
        *v /= total;
    }
    Some(cdf)
}

#[inline]
fn draw_negative(
    rng: &mut XorShift64,
    pos_items: &[i32],
    pos_item: usize,
    n_items: usize,
    cdf: Option<&[f64]>,
) -> Option<usize> {
    for _ in 0..32 {
        let cand = match cdf {
            Some(table) => table.partition_point(|&v| v < rng.next_f64()).min(table.len() - 1),
            None => rng.next_usize(n_items),
        };
        if cand != pos_item && pos_items.binary_search(&(cand as i32)).is_err() {
            return Some(cand);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn train_sequential(
    indptr: &[i64],
    indices: &[i32],
    n_users: usize,
    n_items: usize,
    k: usize,
    lr: f32,
    lr_reg: f32,
    iterations: usize,
    seed: u64,
    neg_cdf: Option<&[f64]>,
    user_factors: &mut [f32],
    item_factors: &mut [f32],
    progress: Option<&dyn ProgressObserver>,
) {
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(indices.len());
    for u in 0..n_users {
        for &it in &indices[indptr[u] as usize..indptr[u + 1] as usize] {
            pairs.push((u as u32, it as u32));
        }
    }
    let mut order: Vec<u32> = (0..pairs.len() as u32).collect();
    let mut u_snap = vec![0.0f32; k];

    for epoch in 0..iterations {
        let mut rng = XorShift64::new(seed.wrapping_add(epoch as u64).wrapping_add(17_001));
        rng.shuffle(&mut order);

        for &idx in &order {
            let (u_raw, i_raw) = pairs[idx as usize];
            let (u, i) = (u_raw as usize, i_raw as usize);
            let u_pos = &indices[indptr[u] as usize..indptr[u + 1] as usize];
            if u_pos.len() >= n_items {
                continue;
            }
            let Some(j) = draw_negative(&mut rng, u_pos, i, n_items, neg_cdf) else {
                continue;
            };

            let (u_off, i_off, j_off) = (u * k, i * k, j * k);
            u_snap.copy_from_slice(&user_factors[u_off..u_off + k]);
            let margin = simd::dot(&u_snap, &item_factors[i_off..i_off + k])
                - simd::dot(&u_snap, &item_factors[j_off..j_off + k]);
            let step = lr * (1.0 - sigmoid(margin));

            for f in 0..k {
                let (uf, if_, jf) = (u_snap[f], item_factors[i_off + f], item_factors[j_off + f]);
                user_factors[u_off + f] = uf + step * (if_ - jf) - lr_reg * uf;
                item_factors[i_off + f] = if_ + step * uf - lr_reg * if_;
                item_factors[j_off + f] = jf - step * uf - lr_reg * jf;
            }
        }
        if let Some(obs) = progress {
            obs.on_step(epoch + 1, iterations, "bpr");
        }
    }
}

#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn train_parallel(
    indptr: &[i64],
    indices: &[i32],
    n_users: usize,
    n_items: usize,
    k: usize,
    lr: f32,
    lr_reg: f32,
    iterations: usize,
    seed: u64,
    neg_cdf: Option<&[f64]>,
    user_factors: &mut [f32],
    item_factors: &mut [f32],
    progress: Option<&dyn ProgressObserver>,
) {
    use rayon::prelude::*;

    let n_chunks = (rayon::current_num_threads() * 2).clamp(2, 32).min(n_users);
    let users_per_chunk = n_users.div_ceil(n_chunks);
    const ROUNDS: usize = 4;

    let mut chunk_pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_chunks];
    for u in 0..n_users {
        let row = &indices[indptr[u] as usize..indptr[u + 1] as usize];
        if row.len() < n_items {
            let bucket = &mut chunk_pairs[u / users_per_chunk];
            for &it in row {
                bucket.push((u as u32, it as u32));
            }
        }
    }

    let mut user_slices: Vec<&mut [f32]> = user_factors.chunks_mut(users_per_chunk * k).collect();
    let mut item_accum: Vec<(Vec<f32>, Vec<u8>, Vec<u32>)> = (0..user_slices.len())
        .map(|cid| {
            if chunk_pairs[cid].is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                (vec![0.0f32; n_items * k], vec![0u8; n_items], Vec::new())
            }
        })
        .collect();

    let item_decay = 1.0 - (lr_reg / ROUNDS as f32).min(0.5);

    for epoch in 0..iterations {
        for round in 0..ROUNDS {
            let round_seed = seed
                .wrapping_add((epoch as u64).wrapping_mul(1_000_003))
                .wrapping_add((round as u64).wrapping_mul(100_003));
            let items_ro: &[f32] = item_factors;

            user_slices
                .par_iter_mut()
                .zip(item_accum.par_iter_mut())
                .enumerate()
                .for_each(|(cid, (u_slice, (delta, dirty, touched)))| {
                    let local = &chunk_pairs[cid];
                    if local.is_empty() {
                        return;
                    }
                    let u_base = cid * users_per_chunk;
                    let mut rng = XorShift64::new(round_seed.wrapping_add((cid as u64).wrapping_mul(97_531)));
                    let mut u_snap = vec![0.0f32; k];
                    let draws = local.len().div_ceil(ROUNDS);

                    for _ in 0..draws {
                        let (u_raw, i_raw) = local[rng.next_usize(local.len())];
                        let (u, i) = (u_raw as usize, i_raw as usize);
                        let u_pos = &indices[indptr[u] as usize..indptr[u + 1] as usize];
                        let Some(j) = draw_negative(&mut rng, u_pos, i, n_items, neg_cdf) else {
                            continue;
                        };

                        let u_loc = (u - u_base) * k;
                        let u_row = &mut u_slice[u_loc..u_loc + k];
                        let i_row = &items_ro[i * k..(i + 1) * k];
                        let j_row = &items_ro[j * k..(j + 1) * k];
                        let step = lr * (1.0 - sigmoid(simd::dot(u_row, i_row) - simd::dot(u_row, j_row)));

                        u_snap.copy_from_slice(u_row);
                        for f in 0..k {
                            u_row[f] = u_snap[f] + step * (i_row[f] - j_row[f]) - lr_reg * u_snap[f];
                        }
                        for &item in &[i, j] {
                            if dirty[item] == 0 {
                                dirty[item] = 1;
                                touched.push(item as u32);
                            }
                        }
                        simd::axpy(step, &u_snap, &mut delta[i * k..(i + 1) * k]);
                        simd::axpy(-step, &u_snap, &mut delta[j * k..(j + 1) * k]);
                    }
                });

            if item_decay != 1.0 {
                for v in item_factors.iter_mut() {
                    *v *= item_decay;
                }
            }
            for (delta, dirty, touched) in &mut item_accum {
                for it_u32 in touched.drain(..) {
                    let it = it_u32 as usize;
                    let sl = &mut delta[it * k..(it + 1) * k];
                    simd::axpy(1.0, sl, &mut item_factors[it * k..(it + 1) * k]);
                    sl.fill(0.0);
                    dirty[it] = 0;
                }
            }
        }
        if let Some(obs) = progress {
            obs.on_step(epoch + 1, iterations, "bpr");
        }
    }
}

#[derive(Debug, Clone)]
pub struct BprModel {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub n_users: usize,
    pub n_items: usize,
    pub factors: usize,
}

impl BprModel {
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

    pub fn recommend_all(&self, n: usize, exclude: Option<&CsrView<'_>>) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
        let (exc_ip, exc_ix) = exclude.map_or((None, None), |csr| (Some(csr.indptr()), Some(csr.indices())));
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
