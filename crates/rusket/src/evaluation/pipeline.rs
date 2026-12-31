//! Memory-bounded multi-stage batch recommendation pipeline.

use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::scoring::{ScoreBiases, cmp_score_desc, score_users_tiled};
use crate::math::simd;

/// Strategy for combining candidate lists produced by multiple retrievers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MergeStrategy {
    /// Keep the maximum score across retrievers for each candidate item.
    Max,
    /// Sum scores across retrievers for each candidate item.
    Sum,
    /// Average scores across retrievers that retrieved each candidate item.
    Mean,
    /// Reciprocal Rank Fusion: `sum(1.0 / (k + rank + 1))` across retrievers.
    Rrf {
        /// Smoothing constant (commonly `60.0`). Must be finite and `>= 0.0`.
        k: f32,
    },
}

/// Borrowed factor matrices and optional biases for one retriever stage.
#[derive(Debug, Clone, Copy)]
pub struct RetrieverFactors<'a> {
    /// Row-major user factor matrix of shape `(n_users, k_factors)`.
    pub user_factors: &'a [f32],
    /// Row-major item factor matrix of shape `(n_items, k_factors)`.
    pub item_factors: &'a [f32],
    /// Number of items in this retriever.
    pub n_items: usize,
    /// Latent factor dimension.
    pub k_factors: usize,
    /// Optional scalar/user/item biases.
    pub biases: ScoreBiases<'a>,
}

/// Borrowed factor matrices and optional biases for an optional reranking stage.
#[derive(Debug, Clone, Copy)]
pub struct RerankerFactors<'a> {
    /// Row-major user factor matrix of shape `(n_users, k_factors)`.
    pub user_factors: &'a [f32],
    /// Row-major item factor matrix of shape `(n_items, k_factors)`.
    pub item_factors: &'a [f32],
    /// Number of items in the reranker.
    pub n_items: usize,
    /// Latent factor dimension.
    pub k_factors: usize,
    /// Optional scalar/user/item biases.
    pub biases: ScoreBiases<'a>,
}

/// Flattened `(user_ids, item_ids, scores)` recommendations from [`pipeline_batch_recommend`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineResult {
    /// User index for each recommendation.
    pub user_ids: Vec<i32>,
    /// Recommended item index for each recommendation.
    pub item_ids: Vec<i32>,
    /// Final merged or reranked score for each recommendation.
    pub scores: Vec<f32>,
}

fn merge_candidates(per_model: &[&[(i32, f32)]], strategy: MergeStrategy) -> Vec<(i32, f32)> {
    let mut merged: AHashMap<i32, (f32, f32)> = AHashMap::new();

    match strategy {
        MergeStrategy::Max => {
            for cands in per_model {
                for &(item_id, score) in *cands {
                    let entry = merged.entry(item_id).or_insert((f32::NEG_INFINITY, 0.0));
                    if score > entry.0 {
                        entry.0 = score;
                    }
                    entry.1 += 1.0;
                }
            }
        }
        MergeStrategy::Sum | MergeStrategy::Mean => {
            for cands in per_model {
                for &(item_id, score) in *cands {
                    let entry = merged.entry(item_id).or_insert((0.0, 0.0));
                    entry.0 += score;
                    entry.1 += 1.0;
                }
            }
        }
        MergeStrategy::Rrf { k } => {
            for cands in per_model {
                for (rank, &(item_id, _score)) in cands.iter().enumerate() {
                    let rrf = 1.0 / (k + (rank as f32) + 1.0);
                    let entry = merged.entry(item_id).or_insert((0.0, 0.0));
                    entry.0 += rrf;
                    entry.1 += 1.0;
                }
            }
        }
    }

    let mut out: Vec<(i32, f32)> = merged
        .into_iter()
        .map(|(id, (agg, count))| {
            let final_score = match strategy {
                MergeStrategy::Mean => agg / count,
                _ => agg,
            };
            (id, final_score)
        })
        .collect();
    out.sort_unstable_by(cmp_score_desc);
    out
}

fn rerank_user(candidates: &[(i32, f32)], user_id: usize, reranker: &RerankerFactors<'_>) -> Vec<(i32, f32)> {
    let k = reranker.k_factors;
    let u_start = user_id * k;
    let u_end = u_start + k;
    if k == 0 || u_end > reranker.user_factors.len() {
        return candidates.to_vec();
    }
    let user_vec = &reranker.user_factors[u_start..u_end];
    let base_bias = reranker.biases.global + reranker.biases.user.map_or(0.0, |ub| ub[user_id]);

    let mut out: Vec<(i32, f32)> = Vec::with_capacity(candidates.len());
    for &(item_id, _) in candidates {
        if item_id < 0 || (item_id as usize) >= reranker.n_items {
            out.push((item_id, f32::NEG_INFINITY));
            continue;
        }
        let idx = item_id as usize;
        let item_vec = &reranker.item_factors[idx * k..(idx + 1) * k];
        let mut s = base_bias + simd::dot(user_vec, item_vec);
        if let Some(ib) = reranker.biases.item {
            s += ib[idx];
        }
        out.push((item_id, s));
    }
    out.sort_unstable_by(cmp_score_desc);
    out
}

/// Run a memory-bounded retrieve -> merge -> rerank batch recommendation pipeline.
///
/// Unlike dense `U * I^T` scoring, this calls [`score_users_tiled`] for each retriever,
/// scoring only the requested `user_ids` (or all users `0..n_users` when `None`) without
/// allocating a full `n_users * n_items` matrix.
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
            "RRF smoothing constant k must be finite and >= 0.0, got {k}"
        )));
    }
    if let Some(ref rr) = reranker {
        let uf_expected = n_users
            .checked_mul(rr.k_factors)
            .ok_or_else(|| Error::CapacityExceeded("reranker user_factors overflow".into()))?;
        let if_expected = rr
            .n_items
            .checked_mul(rr.k_factors)
            .ok_or_else(|| Error::CapacityExceeded("reranker item_factors overflow".into()))?;
        if rr.user_factors.len() != uf_expected {
            return Err(Error::InvalidShape(format!(
                "reranker user_factors len {} != {n_users} * {}",
                rr.user_factors.len(),
                rr.k_factors
            )));
        }
        if rr.item_factors.len() != if_expected {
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
    }

    if top_k == 0 || retrieve_k == 0 || n_users == 0 {
        return Ok(PipelineResult {
            user_ids: Vec::new(),
            item_ids: Vec::new(),
            scores: Vec::new(),
        });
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
        return Ok(PipelineResult {
            user_ids: Vec::new(),
            item_ids: Vec::new(),
            scores: Vec::new(),
        });
    }

    // Deduplicate target users while preserving requested positions so score_users_tiled
    // runs once per unique user and duplicate requests still receive their results.
    let mut user_pos: AHashMap<usize, usize> = AHashMap::with_capacity(target_users.len());
    let mut unique_users: Vec<usize> = Vec::with_capacity(target_users.len());
    let mut target_to_unique: Vec<usize> = Vec::with_capacity(target_users.len());
    for &u in target_users {
        let upos = *user_pos.entry(u).or_insert_with(|| {
            let idx = unique_users.len();
            unique_users.push(u);
            idx
        });
        target_to_unique.push(upos);
    }

    // Stage 1: Tiled top-k retrieval per retriever, grouped by unique target user position.
    let n_unique = unique_users.len();
    let n_targets = target_users.len();
    let n_retrievers = retrievers.len();
    let mut per_retriever: Vec<Vec<Vec<(i32, f32)>>> = Vec::with_capacity(n_retrievers);
    for ret in retrievers {
        let (u_out, i_out, s_out) = score_users_tiled(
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
        let mut grouped: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_unique];
        for ((u, i), s) in u_out.into_iter().zip(i_out).zip(s_out) {
            if let Some(&pos) = user_pos.get(&(u as usize)) {
                grouped[pos].push((i, s));
            }
        }
        per_retriever.push(grouped);
    }

    // Stage 2 + 3: Merge (borrowing slices — zero redundant clones) + optional rerank.
    let finish_user = |pos: usize| -> Vec<(i32, i32, f32)> {
        let uid = target_users[pos];
        let upos = target_to_unique[pos];
        let merged_buf: Vec<(i32, f32)>;
        let merged_slice: &[(i32, f32)] = if n_retrievers == 1 {
            &per_retriever[0][upos]
        } else {
            let refs: Vec<&[(i32, f32)]> = per_retriever.iter().map(|r| r[upos].as_slice()).collect();
            merged_buf = merge_candidates(&refs, merge_strategy);
            &merged_buf
        };

        let mut final_cands: Vec<(i32, f32)> = if let Some(ref rr) = reranker {
            rerank_user(merged_slice, uid, rr)
        } else {
            merged_slice.to_vec()
        };
        final_cands.truncate(top_k);
        final_cands
            .into_iter()
            .map(|(item_id, score)| (uid as i32, item_id, score))
            .collect()
    };

    #[cfg(feature = "parallel")]
    let per_user: Vec<Vec<(i32, i32, f32)>> = (0..n_targets).into_par_iter().map(finish_user).collect();
    #[cfg(not(feature = "parallel"))]
    let per_user: Vec<Vec<(i32, i32, f32)>> = (0..n_targets).map(finish_user).collect();

    let total: usize = per_user.iter().map(Vec::len).sum();
    let mut out_users = Vec::with_capacity(total);
    let mut out_items = Vec::with_capacity(total);
    let mut out_scores = Vec::with_capacity(total);
    for row in per_user {
        for (u, i, s) in row {
            out_users.push(u);
            out_items.push(i);
            out_scores.push(s);
        }
    }

    Ok(PipelineResult {
        user_ids: out_users,
        item_ids: out_items,
        scores: out_scores,
    })
}
