use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::scoring::{ScoreBiases, cmp_score_desc, score_users_tiled};
use crate::math::simd;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MergeStrategy {
    Max,
    Sum,
    Mean,
    Rrf { k: f32 },
}

#[derive(Debug, Clone, Copy)]
pub struct RetrieverFactors<'a> {
    pub user_factors: &'a [f32],
    pub item_factors: &'a [f32],
    pub n_items: usize,
    pub k_factors: usize,
    pub biases: ScoreBiases<'a>,
}

#[derive(Debug, Clone, Copy)]
pub struct RerankerFactors<'a> {
    pub user_factors: &'a [f32],
    pub item_factors: &'a [f32],
    pub n_items: usize,
    pub k_factors: usize,
    pub biases: ScoreBiases<'a>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineResult {
    pub user_ids: Vec<i32>,
    pub item_ids: Vec<i32>,
    pub scores: Vec<f32>,
}

fn validate_reranker(rr: &RerankerFactors<'_>, n_users: usize) -> Result<()> {
    let uf_len = n_users
        .checked_mul(rr.k_factors)
        .ok_or_else(|| Error::CapacityExceeded("reranker user_factors size overflow".into()))?;
    let if_len = rr
        .n_items
        .checked_mul(rr.k_factors)
        .ok_or_else(|| Error::CapacityExceeded("reranker item_factors size overflow".into()))?;
    if rr.user_factors.len() != uf_len {
        return Err(Error::InvalidShape(format!(
            "reranker user_factors len {} != {n_users} * {}",
            rr.user_factors.len(),
            rr.k_factors
        )));
    }
    if rr.item_factors.len() != if_len {
        return Err(Error::InvalidShape(format!(
            "reranker item_factors len {} != {} * {}",
            rr.item_factors.len(),
            rr.n_items,
            rr.k_factors
        )));
    }
    if let Some(ub) = rr.biases.user
        && ub.len() != n_users
    {
        return Err(Error::InvalidShape(format!(
            "reranker user_biases len {} != n_users ({n_users})",
            ub.len()
        )));
    }
    if let Some(ib) = rr.biases.item
        && ib.len() != rr.n_items
    {
        return Err(Error::InvalidShape(format!(
            "reranker item_biases len {} != n_items ({})",
            ib.len(),
            rr.n_items
        )));
    }
    Ok(())
}

fn fuse_candidate_lists(lists: &[&[(i32, f32)]], strategy: MergeStrategy) -> Vec<(i32, f32)> {
    let mut acc: AHashMap<i32, (f32, u32)> = AHashMap::new();
    for &list in lists {
        for (rank, &(item, score)) in list.iter().enumerate() {
            match strategy {
                MergeStrategy::Max => {
                    let slot = acc.entry(item).or_insert((f32::NEG_INFINITY, 0));
                    if score > slot.0 {
                        slot.0 = score;
                    }
                    slot.1 += 1;
                }
                MergeStrategy::Sum | MergeStrategy::Mean => {
                    let slot = acc.entry(item).or_insert((0.0, 0));
                    slot.0 += score;
                    slot.1 += 1;
                }
                MergeStrategy::Rrf { k } => {
                    let slot = acc.entry(item).or_insert((0.0, 0));
                    slot.0 += 1.0 / (k + rank as f32 + 1.0);
                    slot.1 += 1;
                }
            }
        }
    }

    let mut merged: Vec<(i32, f32)> = acc
        .into_iter()
        .map(|(item, (total, cnt))| {
            let val = match strategy {
                MergeStrategy::Mean => total / cnt as f32,
                _ => total,
            };
            (item, val)
        })
        .collect();
    merged.sort_unstable_by(cmp_score_desc);
    merged
}

fn score_reranker(candidates: &[(i32, f32)], uid: usize, rr: &RerankerFactors<'_>) -> Vec<(i32, f32)> {
    let k = rr.k_factors;
    let u_lo = uid * k;
    let u_hi = u_lo + k;
    if k == 0 || u_hi > rr.user_factors.len() {
        return candidates.to_vec();
    }
    let u_vec = &rr.user_factors[u_lo..u_hi];
    let u_bias = rr.biases.global + rr.biases.user.map_or(0.0, |ub| ub[uid]);

    let mut rescored = Vec::with_capacity(candidates.len());
    for &(item, _) in candidates {
        if item < 0 || (item as usize) >= rr.n_items {
            rescored.push((item, f32::NEG_INFINITY));
            continue;
        }
        let i = item as usize;
        let i_vec = &rr.item_factors[i * k..(i + 1) * k];
        let mut score = u_bias + simd::dot(u_vec, i_vec);
        if let Some(ib) = rr.biases.item {
            score += ib[i];
        }
        rescored.push((item, score));
    }
    rescored.sort_unstable_by(cmp_score_desc);
    rescored
}

#[allow(clippy::too_many_arguments)]
pub fn pipeline_batch_recommend(
    retrievers: &[RetrieverFactors<'_>],
    n_users: usize,
    user_ids: Option<&[usize]>,
    top_k: usize,
    retrieve_k: usize,
    merge_strategy: MergeStrategy,
    exclude_indptr: Option<&[i64]>,
    exclude_indices: Option<&[i32]>,
    reranker: Option<RerankerFactors<'_>>,
    budget_bytes: usize,
) -> Result<PipelineResult> {
    if retrievers.is_empty() {
        return Err(Error::InvalidParameter("at least one retriever is required".into()));
    }
    if let MergeStrategy::Rrf { k } = merge_strategy
        && (!k.is_finite() || k < 0.0)
    {
        return Err(Error::InvalidParameter(format!(
            "RRF k must be finite and >= 0.0, got {k}"
        )));
    }
    if let Some(ref rr) = reranker {
        validate_reranker(rr, n_users)?;
    }

    let empty = || PipelineResult {
        user_ids: Vec::new(),
        item_ids: Vec::new(),
        scores: Vec::new(),
    };
    if top_k == 0 || retrieve_k == 0 || n_users == 0 {
        return Ok(empty());
    }

    let all_users: Vec<usize>;
    let targets: &[usize] = match user_ids {
        Some(ids) => {
            if let Some(&bad) = ids.iter().find(|&&u| u >= n_users) {
                return Err(Error::InvalidIndex(format!(
                    "user index {bad} out of bounds for n_users={n_users}"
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
        return Ok(empty());
    }

    // Score each unique user once per retriever while keeping caller order and duplicates.
    let mut uid_to_slot: AHashMap<usize, usize> = AHashMap::with_capacity(targets.len());
    let mut unique_users: Vec<usize> = Vec::with_capacity(targets.len());
    let mut target_slots: Vec<usize> = Vec::with_capacity(targets.len());
    for &u in targets {
        let slot = *uid_to_slot.entry(u).or_insert_with(|| {
            let idx = unique_users.len();
            unique_users.push(u);
            idx
        });
        target_slots.push(slot);
    }

    let mut stage1: Vec<Vec<Vec<(i32, f32)>>> = Vec::with_capacity(retrievers.len());
    for ret in retrievers {
        let (u_ids, i_ids, scores) = score_users_tiled(
            ret.user_factors,
            n_users,
            ret.item_factors,
            ret.n_items,
            ret.k_factors,
            ret.biases,
            exclude_indptr,
            exclude_indices,
            Some(&unique_users),
            retrieve_k,
            budget_bytes,
        )?;
        let mut buckets: Vec<Vec<(i32, f32)>> = vec![Vec::new(); unique_users.len()];
        for ((u, item), score) in u_ids.into_iter().zip(i_ids).zip(scores) {
            if let Some(&slot) = uid_to_slot.get(&(u as usize)) {
                buckets[slot].push((item, score));
            }
        }
        stage1.push(buckets);
    }

    let single = retrievers.len() == 1;
    let finalize = |pos: usize| -> Vec<(i32, i32, f32)> {
        let uid = targets[pos];
        let slot = target_slots[pos];
        let fused_owned: Vec<(i32, f32)>;
        let pool: &[(i32, f32)] = if single {
            &stage1[0][slot]
        } else {
            let slices: Vec<&[(i32, f32)]> = stage1.iter().map(|r| r[slot].as_slice()).collect();
            fused_owned = fuse_candidate_lists(&slices, merge_strategy);
            &fused_owned
        };
        let mut ranked = match reranker {
            Some(ref rr) => score_reranker(pool, uid, rr),
            None => pool.to_vec(),
        };
        ranked.truncate(top_k);
        ranked
            .into_iter()
            .map(|(item, score)| (uid as i32, item, score))
            .collect()
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<(i32, i32, f32)>> = (0..targets.len()).into_par_iter().map(finalize).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<(i32, i32, f32)>> = (0..targets.len()).map(finalize).collect();

    let total: usize = rows.iter().map(Vec::len).sum();
    let mut out_u = Vec::with_capacity(total);
    let mut out_i = Vec::with_capacity(total);
    let mut out_s = Vec::with_capacity(total);
    for row in rows {
        for (u, i, s) in row {
            out_u.push(u);
            out_i.push(i);
            out_s.push(s);
        }
    }

    Ok(PipelineResult {
        user_ids: out_u,
        item_ids: out_i,
        scores: out_s,
    })
}
