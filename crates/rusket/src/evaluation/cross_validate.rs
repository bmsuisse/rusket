use ahash::AHashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::ProgressObserver;
use crate::data::{CsrMatrix, CsrView};
use crate::error::{Error, Result};
use crate::evaluation::metrics::{hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k};
use crate::math::rng::XorShift64;
use crate::math::scoring::{ScoreBiases, score_users_tiled};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvMetric {
    Precision,
    Recall,
    Ndcg,
    HitRate,
}

impl CvMetric {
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

#[derive(Debug, Clone)]
pub struct FittedFactors {
    pub user_factors: Vec<f32>,
    pub item_factors: Vec<f32>,
    pub global_bias: f32,
    pub user_biases: Option<Vec<f32>>,
    pub item_biases: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct CvFold {
    pub train: CsrMatrix,
    pub test_users: Vec<i32>,
    pub test_items: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct CvConfig {
    pub factors: usize,
    pub regularization: f32,
    pub alpha: f32,
    pub iterations: usize,
    pub learning_rate: f32,
    pub use_biases: bool,
    pub seed: u64,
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

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CvFoldScores {
    pub precision: f32,
    pub recall: f32,
    pub ndcg: f32,
    pub hit_rate: f32,
}

impl CvFoldScores {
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

#[derive(Debug, Clone)]
pub struct CvConfigResult {
    pub mean: CvFoldScores,
    pub std: CvFoldScores,
    pub fold_scores: Vec<CvFoldScores>,
    pub pruned: bool,
}

#[derive(Debug, Clone)]
pub struct CvResult {
    pub best_config_idx: usize,
    pub best_mean_score: f32,
    pub configs: Vec<CvConfigResult>,
}

pub type FoldCallback<'a> = &'a (dyn Fn(usize, usize, CvFoldScores) -> bool + Sync);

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
            "COO lengths mismatch: users={n}, items={}, values={}",
            items.len(),
            values.len()
        )));
    }
    if n_folds < 2 {
        return Err(Error::InvalidParameter(format!("n_folds must be >= 2, got {n_folds}")));
    }
    if n < n_folds {
        return Err(Error::InvalidParameter(format!(
            "cannot build {n_folds} folds from {n} interactions"
        )));
    }

    let mut perm: Vec<usize> = (0..n).collect();
    XorShift64::new(fold_seed).shuffle(&mut perm);

    let chunk = n / n_folds;
    let mut folds = Vec::with_capacity(n_folds);
    for fi in 0..n_folds {
        let te_lo = fi * chunk;
        let te_hi = if fi + 1 == n_folds { n } else { te_lo + chunk };
        let te_len = te_hi - te_lo;
        let tr_len = n - te_len;

        let mut tr_u = Vec::with_capacity(tr_len);
        let mut tr_i = Vec::with_capacity(tr_len);
        let mut tr_v = Vec::with_capacity(tr_len);
        let mut te_u = Vec::with_capacity(te_len);
        let mut te_i = Vec::with_capacity(te_len);

        for (pos, &row) in perm.iter().enumerate() {
            if pos >= te_lo && pos < te_hi {
                te_u.push(users[row]);
                te_i.push(items[row]);
            } else {
                tr_u.push(users[row]);
                tr_i.push(items[row]);
                tr_v.push(values[row]);
            }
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

fn score_fold(
    fitted: &FittedFactors,
    fold: &CvFold,
    k_latent: usize,
    top_k: usize,
    budget_bytes: usize,
) -> Result<CvFoldScores> {
    let n_users = fold.train.n_rows();
    let n_items = fold.train.n_cols();

    let mut truth_by_user: AHashMap<usize, Vec<i32>> = AHashMap::new();
    let mut eval_users: Vec<usize> = Vec::new();
    for (&u, &item) in fold.test_users.iter().zip(&fold.test_items) {
        if u < 0 || (u as usize) >= n_users {
            return Err(Error::InvalidIndex(format!(
                "test user {u} out of bounds for n_users={n_users}"
            )));
        }
        let uid = u as usize;
        truth_by_user
            .entry(uid)
            .or_insert_with(|| {
                eval_users.push(uid);
                Vec::new()
            })
            .push(item);
    }

    if eval_users.is_empty() || top_k == 0 {
        return Ok(CvFoldScores::default());
    }

    let biases = ScoreBiases {
        global: fitted.global_bias,
        user: fitted.user_biases.as_deref(),
        item: fitted.item_biases.as_deref(),
    };
    let (out_u, out_i, _) = score_users_tiled(
        &fitted.user_factors,
        n_users,
        &fitted.item_factors,
        n_items,
        k_latent,
        biases,
        Some(fold.train.indptr()),
        Some(fold.train.indices()),
        Some(&eval_users),
        top_k,
        budget_bytes,
    )?;

    let mut pred_by_user: AHashMap<usize, Vec<i32>> = AHashMap::with_capacity(eval_users.len());
    for (u, item) in out_u.into_iter().zip(out_i) {
        pred_by_user.entry(u as usize).or_default().push(item);
    }

    let mut totals = [0.0f32; 4];
    for &uid in &eval_users {
        let actual = truth_by_user.get(&uid).map_or(&[][..], Vec::as_slice);
        let preds = pred_by_user.get(&uid).map_or(&[][..], Vec::as_slice);
        totals[0] += precision_at_k(actual, preds, top_k);
        totals[1] += recall_at_k(actual, preds, top_k);
        totals[2] += ndcg_at_k(actual, preds, top_k);
        totals[3] += hit_rate_at_k(actual, preds, top_k);
    }
    let scale = 1.0 / eval_users.len() as f32;
    Ok(CvFoldScores {
        precision: totals[0] * scale,
        recall: totals[1] * scale,
        ndcg: totals[2] * scale,
        hit_rate: totals[3] * scale,
    })
}

fn summarize_folds(scores: Vec<CvFoldScores>, pruned: bool) -> CvConfigResult {
    if scores.is_empty() {
        return CvConfigResult {
            mean: CvFoldScores::default(),
            std: CvFoldScores::default(),
            fold_scores: scores,
            pruned,
        };
    }
    let inv_n = 1.0 / scores.len() as f32;
    let stat = |f: fn(&CvFoldScores) -> f32| -> (f32, f32) {
        let mean = scores.iter().map(f).sum::<f32>() * inv_n;
        let var = scores.iter().map(|s| (f(s) - mean).powi(2)).sum::<f32>() * inv_n;
        (mean, var.sqrt())
    };
    let (mp, sp) = stat(|s| s.precision);
    let (mr, sr) = stat(|s| s.recall);
    let (mn, sn) = stat(|s| s.ndcg);
    let (mh, sh) = stat(|s| s.hit_rate);
    CvConfigResult {
        mean: CvFoldScores {
            precision: mp,
            recall: mr,
            ndcg: mn,
            hit_rate: mh,
        },
        std: CvFoldScores {
            precision: sp,
            recall: sr,
            ndcg: sn,
            hit_rate: sh,
        },
        fold_scores: scores,
        pruned,
    }
}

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

    const BUDGET_BYTES: usize = 64 * 1024 * 1024;
    let n_configs = configs.len();

    let eval_cfg = |(ci, cfg): (usize, &CvConfig)| -> Result<CvConfigResult> {
        let mut fold_scores = Vec::with_capacity(folds.len());
        let mut pruned = false;
        for (fi, fold) in folds.iter().enumerate() {
            let fitted = trainer(&fold.train.as_view(), cfg, fi)?;
            let score = score_fold(&fitted, fold, cfg.factors, k, BUDGET_BYTES)?;
            fold_scores.push(score);
            if on_fold.is_some_and(|cb| !cb(ci, fi, score)) {
                pruned = true;
                break;
            }
        }
        if let Some(obs) = progress {
            obs.on_step(ci + 1, n_configs, &cfg.label);
        }
        Ok(summarize_folds(fold_scores, pruned))
    };

    #[cfg(feature = "parallel")]
    let results: Vec<CvConfigResult> = configs.par_iter().enumerate().map(eval_cfg).collect::<Result<_>>()?;
    #[cfg(not(feature = "parallel"))]
    let results: Vec<CvConfigResult> = configs.iter().enumerate().map(eval_cfg).collect::<Result<_>>()?;

    let pick_best = |skip_pruned: bool| -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (ci, res) in results.iter().enumerate() {
            if skip_pruned && res.pruned {
                continue;
            }
            let val = res.mean.get(metric);
            if best.is_none_or(|(_, cur)| val > cur) {
                best = Some((ci, val));
            }
        }
        best
    };

    let (best_config_idx, best_mean_score) = pick_best(true)
        .or_else(|| pick_best(false))
        .unwrap_or((0, f32::NEG_INFINITY));

    Ok(CvResult {
        best_config_idx,
        best_mean_score,
        configs: results,
    })
}
