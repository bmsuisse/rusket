//! Unified, model-agnostic cross-validation engine.

use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::evaluation::metrics::{hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k};
use crate::math::rng::XorShift64;
use crate::math::scoring::{score_users_tiled, ScoreBiases};
use crate::ProgressObserver;

/// Primary metric used to select the best configuration during cross-validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvMetric {
    /// Precision@k.
    Precision,
    /// Recall@k.
    Recall,
    /// NDCG@k.
    Ndcg,
    /// Hit Rate@k.
    HitRate,
}

impl CvMetric {
    /// Parse a metric name (`"precision"`, `"recall"`, `"ndcg"`, `"hr"` / `"hit_rate"`).
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "precision" => Ok(Self::Precision),
            "recall" => Ok(Self::Recall),
            "ndcg" => Ok(Self::Ndcg),
            "hr" | "hit_rate" => Ok(Self::HitRate),
            other => Err(Error::InvalidParameter(format!(
                "unknown metric '{other}'; expected one of: precision, recall, ndcg, hr"
            ))),
        }
    }
}

/// Fitted latent factors and optional bias terms returned by a CV trainer closure.
#[derive(Debug, Clone)]
pub struct FittedFactors {
    /// Row-major user factor matrix of shape `(n_users, k)`.
    pub user_factors: Vec<f32>,
    /// Row-major item factor matrix of shape `(n_items, k)`.
    pub item_factors: Vec<f32>,
    /// Global scalar bias term.
    pub global_bias: f32,
    /// Optional per-user bias vector of length `n_users`.
    pub user_biases: Option<Vec<f32>>,
    /// Optional per-item bias vector of length `n_items`.
    pub item_biases: Option<Vec<f32>>,
}

/// A single cross-validation fold with a canonical deduplicated training CSR matrix.
#[derive(Debug, Clone)]
pub struct CvFold {
    /// Canonical (sorted, duplicate-summed) training interaction matrix.
    pub train: CsrMatrix,
    /// Held-out user indices (aligned with `test_items`).
    pub test_users: Vec<i32>,
    /// Held-out item indices (aligned with `test_users`).
    pub test_items: Vec<i32>,
}

/// Generic hyperparameter configuration passed to the trainer closure.
#[derive(Debug, Clone)]
pub struct CvConfig {
    /// Number of latent factors.
    pub factors: usize,
    /// L2 regularization strength.
    pub regularization: f32,
    /// Confidence scaling factor (e.g., for ALS).
    pub alpha: f32,
    /// Number of training iterations / epochs.
    pub iterations: usize,
    /// Learning rate (for SGD-based trainers).
    pub learning_rate: f32,
    /// Whether to fit user/item/global bias terms.
    pub use_biases: bool,
    /// Deterministic random seed for model training.
    pub seed: u64,
    /// Human-readable label for progress reporting.
    pub label: String,
}

impl Default for CvConfig {
    fn default() -> Self {
        Self {
            factors: 32,
            regularization: 0.01,
            alpha: 1.0,
            iterations: 15,
            learning_rate: 0.01,
            use_biases: false,
            seed: 42,
            label: String::new(),
        }
    }
}

/// Ranking metrics recorded for a single fold (or aggregated mean/std).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CvFoldScores {
    /// Precision@k.
    pub precision: f32,
    /// Recall@k.
    pub recall: f32,
    /// NDCG@k.
    pub ndcg: f32,
    /// Hit Rate@k.
    pub hit_rate: f32,
}

impl CvFoldScores {
    /// Return the value corresponding to `metric`.
    #[inline]
    pub fn get(self, metric: CvMetric) -> f32 {
        match metric {
            CvMetric::Precision => self.precision,
            CvMetric::Recall => self.recall,
            CvMetric::Ndcg => self.ndcg,
            CvMetric::HitRate => self.hit_rate,
        }
    }
}

/// Aggregated cross-validation result for one configuration.
#[derive(Debug, Clone)]
pub struct CvConfigResult {
    /// Mean scores across executed folds.
    pub mean: CvFoldScores,
    /// Population standard deviation across executed folds.
    pub std: CvFoldScores,
    /// Per-fold metric records.
    pub fold_scores: Vec<CvFoldScores>,
    /// Whether this configuration was stopped early by the `on_fold` pruning callback.
    pub pruned: bool,
}

/// Full result returned by [`cross_validate_with`].
#[derive(Debug, Clone)]
pub struct CvResult {
    /// Index into the input `configs` slice of the best-performing configuration.
    pub best_config_idx: usize,
    /// Mean score of the best configuration on the optimization metric.
    pub best_mean_score: f32,
    /// Results for every configuration, aligned with the input slice.
    pub configs: Vec<CvConfigResult>,
}

/// Build `n_folds` canonical deduplicated CSR folds from COO triplets.
///
/// Hoisting fold construction outside the hyperparameter loop ensures each
/// configuration evaluates on identical, already-sorted CSR matrices.
pub fn build_cv_folds(
    users: &[i32],
    items: &[i32],
    values: &[f32],
    n_users: usize,
    n_items: usize,
    n_folds: usize,
    fold_seed: u64,
) -> Result<Vec<CvFold>> {
    let n = users.len();
    if items.len() != n || values.len() != n {
        return Err(Error::InvalidShape(format!(
            "COO lengths must match: users={n}, items={}, values={}",
            items.len(),
            values.len()
        )));
    }
    if n_folds < 2 {
        return Err(Error::InvalidParameter(format!(
            "n_folds must be >= 2, got {n_folds}"
        )));
    }
    if n < n_folds {
        return Err(Error::InvalidParameter(format!(
            "cannot create {n_folds} folds from only {n} interactions"
        )));
    }

    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = XorShift64::new(fold_seed);
    rng.shuffle(&mut indices);

    let fold_size = n / n_folds;
    let mut fold_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_folds);
    for fi in 0..n_folds {
        let start = fi * fold_size;
        let end = if fi == n_folds - 1 {
            n
        } else {
            (fi + 1) * fold_size
        };
        fold_ranges.push((start, end));
    }

    let mut folds = Vec::with_capacity(n_folds);
    for &(te_start, te_end) in &fold_ranges {
        let te_len = te_end - te_start;
        let tr_len = n - te_len;
        let mut tr_u = Vec::with_capacity(tr_len);
        let mut tr_i = Vec::with_capacity(tr_len);
        let mut tr_v = Vec::with_capacity(tr_len);
        let mut te_u = Vec::with_capacity(te_len);
        let mut te_i = Vec::with_capacity(te_len);

        for &idx in &indices[..te_start] {
            tr_u.push(users[idx]);
            tr_i.push(items[idx]);
            tr_v.push(values[idx]);
        }
        for &idx in &indices[te_start..te_end] {
            te_u.push(users[idx]);
            te_i.push(items[idx]);
        }
        for &idx in &indices[te_end..] {
            tr_u.push(users[idx]);
            tr_i.push(items[idx]);
            tr_v.push(values[idx]);
        }

        let train = CsrMatrix::from_coo(&tr_u, &tr_i, &tr_v, n_users, n_items)?;
        folds.push(CvFold {
            train,
            test_users: te_u,
            test_items: te_i,
        });
    }

    Ok(folds)
}

/// Evaluate fitted factors on a fold using memory-bounded tiled scoring (with biases).
fn evaluate_fold(
    factors: &FittedFactors,
    fold: &CvFold,
    k_latent: usize,
    top_k: usize,
    budget_bytes: usize,
) -> Result<CvFoldScores> {
    let n_users = fold.train.n_rows();
    let n_items = fold.train.n_cols();

    let mut user_test_items: AHashMap<usize, Vec<i32>> = AHashMap::new();
    let mut unique_users: Vec<usize> = Vec::new();
    for (&u, &i) in fold.test_users.iter().zip(fold.test_items.iter()) {
        if u < 0 || (u as usize) >= n_users {
            return Err(Error::InvalidIndex(format!(
                "test user {u} out of bounds for n_users={n_users}"
            )));
        }
        let uu = u as usize;
        let entry = user_test_items.entry(uu).or_insert_with(|| {
            unique_users.push(uu);
            Vec::new()
        });
        entry.push(i);
    }

    if unique_users.is_empty() || top_k == 0 {
        return Ok(CvFoldScores::default());
    }

    let biases = ScoreBiases {
        global: factors.global_bias,
        user: factors.user_biases.as_deref(),
        item: factors.item_biases.as_deref(),
    };

    let (out_u, out_i, _out_s) = score_users_tiled(
        &factors.user_factors,
        n_users,
        &factors.item_factors,
        n_items,
        k_latent,
        biases,
        Some(fold.train.indptr()),
        Some(fold.train.indices()),
        Some(&unique_users),
        top_k,
        budget_bytes,
    )?;

    let mut preds_by_user: AHashMap<usize, Vec<i32>> = AHashMap::with_capacity(unique_users.len());
    for (u, i) in out_u.into_iter().zip(out_i) {
        preds_by_user.entry(u as usize).or_default().push(i);
    }

    let mut sum_p = 0.0f32;
    let mut sum_r = 0.0f32;
    let mut sum_n = 0.0f32;
    let mut sum_h = 0.0f32;
    for &uu in &unique_users {
        let actual = user_test_items.get(&uu).map_or(&[][..], Vec::as_slice);
        let preds = preds_by_user.get(&uu).map_or(&[][..], Vec::as_slice);
        sum_p += precision_at_k(actual, preds, top_k);
        sum_r += recall_at_k(actual, preds, top_k);
        sum_n += ndcg_at_k(actual, preds, top_k);
        sum_h += hit_rate_at_k(actual, preds, top_k);
    }

    let inv_n = 1.0 / unique_users.len() as f32;
    Ok(CvFoldScores {
        precision: sum_p * inv_n,
        recall: sum_r * inv_n,
        ndcg: sum_n * inv_n,
        hit_rate: sum_h * inv_n,
    })
}

fn aggregate_scores(fold_scores: &[CvFoldScores], pruned: bool) -> CvConfigResult {
    let n = fold_scores.len();
    if n == 0 {
        return CvConfigResult {
            mean: CvFoldScores::default(),
            std: CvFoldScores::default(),
            fold_scores: Vec::new(),
            pruned,
        };
    }
    let nf = n as f32;
    let mut mean = CvFoldScores::default();
    for s in fold_scores {
        mean.precision += s.precision;
        mean.recall += s.recall;
        mean.ndcg += s.ndcg;
        mean.hit_rate += s.hit_rate;
    }
    mean.precision /= nf;
    mean.recall /= nf;
    mean.ndcg /= nf;
    mean.hit_rate /= nf;

    let mut var = CvFoldScores::default();
    for s in fold_scores {
        var.precision += (s.precision - mean.precision).powi(2);
        var.recall += (s.recall - mean.recall).powi(2);
        var.ndcg += (s.ndcg - mean.ndcg).powi(2);
        var.hit_rate += (s.hit_rate - mean.hit_rate).powi(2);
    }
    let std = CvFoldScores {
        precision: (var.precision / nf).sqrt(),
        recall: (var.recall / nf).sqrt(),
        ndcg: (var.ndcg / nf).sqrt(),
        hit_rate: (var.hit_rate / nf).sqrt(),
    };

    CvConfigResult {
        mean,
        std,
        fold_scores: fold_scores.to_vec(),
        pruned,
    }
}

/// Callback invoked after each fold completes; return `false` to prune the configuration.
pub type FoldCallback<'a> = &'a (dyn Fn(usize, usize, CvFoldScores) -> bool + Sync);

/// Run cross-validation across `configs` using a caller-supplied `trainer` closure.
///
/// The trainer receives `(train_view, config, fold_idx)` and returns [`FittedFactors`],
/// which are scored with [`score_users_tiled`] including any returned biases.
/// If `on_fold` returns `false`, remaining folds for that configuration are skipped.
#[allow(clippy::too_many_arguments)]
pub fn cross_validate_with<F>(
    folds: &[CvFold],
    configs: &[CvConfig],
    k: usize,
    metric: CvMetric,
    trainer: F,
    on_fold: Option<FoldCallback<'_>>,
    progress: Option<&dyn ProgressObserver>,
) -> Result<CvResult>
where
    F: Fn(&CsrView<'_>, &CvConfig, usize) -> Result<FittedFactors> + Sync,
{
    if folds.is_empty() {
        return Err(Error::InvalidParameter("folds must be non-empty".into()));
    }
    if configs.is_empty() {
        return Err(Error::InvalidParameter("configs must be non-empty".into()));
    }

    const DEFAULT_BUDGET_BYTES: usize = 64 * 1024 * 1024;
    let total_configs = configs.len();

    let run_config = |(ci, config): (usize, &CvConfig)| -> Result<CvConfigResult> {
        let mut fold_scores = Vec::with_capacity(folds.len());
        let mut pruned = false;

        for (fi, fold) in folds.iter().enumerate() {
            let view = fold.train.as_view();
            let fitted = trainer(&view, config, fi)?;
            let scores = evaluate_fold(&fitted, fold, config.factors, k, DEFAULT_BUDGET_BYTES)?;
            fold_scores.push(scores);

            if let Some(cb) = on_fold
                && !cb(ci, fi, scores)
            {
                pruned = true;
                break;
            }
        }

        if let Some(obs) = progress {
            obs.on_step(ci + 1, total_configs, &config.label);
        }

        Ok(aggregate_scores(&fold_scores, pruned))
    };

    #[cfg(feature = "parallel")]
    let results: Result<Vec<CvConfigResult>> = configs
        .par_iter()
        .enumerate()
        .map(run_config)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let results: Result<Vec<CvConfigResult>> = configs
        .iter()
        .enumerate()
        .map(run_config)
        .collect();

    let configs_out = results?;
    let mut best_config_idx = 0usize;
    let mut best_mean_score = f32::NEG_INFINITY;
    for (ci, res) in configs_out.iter().enumerate() {
        if res.pruned {
            continue;
        }
        let score = res.mean.get(metric);
        if score > best_mean_score {
            best_mean_score = score;
            best_config_idx = ci;
        }
    }
    if best_mean_score == f32::NEG_INFINITY {
        // All configs were pruned; fall back to the highest observed mean.
        for (ci, res) in configs_out.iter().enumerate() {
            let score = res.mean.get(metric);
            if score > best_mean_score {
                best_mean_score = score;
                best_config_idx = ci;
            }
        }
    }

    Ok(CvResult {
        best_config_idx,
        best_mean_score,
        configs: configs_out,
    })
}
