use ahash::AHashMap;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::CsrView;
use rusket::evaluation::{
    CvConfig, CvMetric, FittedFactors, MergeStrategy, RerankerFactors, RetrieverFactors, build_cv_folds,
    cross_validate_with, hit_rate_at_k as core_hit_rate, leave_one_out as core_loo,
    metrics_batch as core_metrics_batch, ndcg_at_k as core_ndcg, pipeline_batch_recommend as core_pipeline_batch,
    precision_at_k as core_precision, recall_at_k as core_recall, train_test_split as core_split,
};
use rusket::math::scoring::ScoreBiases;
use rusket::recommend::{Als, AlsSolver, Bpr, Ease, FunkSvd, LightGcn, SvdPp};

use crate::errors::{IntoPyResult, slice1, slice2};

#[pyfunction]
pub fn ndcg_at_k(actual: Vec<i32>, predicted: Vec<i32>, k: usize) -> f64 {
    core_ndcg(&actual, &predicted, k) as f64
}

#[pyfunction]
pub fn precision_at_k(actual: Vec<i32>, predicted: Vec<i32>, k: usize) -> f64 {
    core_precision(&actual, &predicted, k) as f64
}

#[pyfunction]
pub fn recall_at_k(actual: Vec<i32>, predicted: Vec<i32>, k: usize) -> f64 {
    core_recall(&actual, &predicted, k) as f64
}

#[pyfunction]
pub fn hit_rate_at_k(actual: Vec<i32>, predicted: Vec<i32>, k: usize) -> f64 {
    core_hit_rate(&actual, &predicted, k) as f64
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn metrics_batch<'py>(
    py: Python<'py>,
    actual_indptr: PyReadonlyArray1<'py, i64>,
    actual_flat: PyReadonlyArray1<'py, i32>,
    pred: PyReadonlyArray2<'py, i32>,
    k: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let ip = slice1(&actual_indptr, "actual_indptr")?;
    let flat = slice1(&actual_flat, "actual_flat")?;
    let pred_s = slice2(&pred, "pred")?;
    let (n_users, pred_width) = (pred.shape()[0], pred.shape()[1]);
    let res = py
        .detach(|| core_metrics_batch(ip, flat, pred_s, n_users, pred_width, k))
        .into_py_result()?;
    let to_f64 = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>().into_pyarray(py);
    Ok((
        to_f64(res.ndcg),
        to_f64(res.hit_rate),
        to_f64(res.precision),
        to_f64(res.recall),
    ))
}

#[derive(FromPyObject)]
pub enum Timestamps {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

fn split_mask_indices(mask: Vec<bool>) -> (Vec<usize>, Vec<usize>) {
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for (i, is_test) in mask.into_iter().enumerate() {
        if is_test {
            test.push(i);
        } else {
            train.push(i);
        }
    }
    (train, test)
}

fn loo_by_f64_time(user_ids: &[i32], timestamps: &[f64]) -> rusket::Result<Vec<bool>> {
    if timestamps.len() != user_ids.len() {
        return Err(rusket::Error::InvalidShape(format!(
            "timestamps len {} != user_ids len {}",
            timestamps.len(),
            user_ids.len()
        )));
    }
    let mut by_user: AHashMap<i32, Vec<usize>> = AHashMap::new();
    for (idx, &u) in user_ids.iter().enumerate() {
        by_user.entry(u).or_default().push(idx);
    }
    let mut is_test = vec![false; user_ids.len()];
    for positions in by_user.values() {
        if positions.len() < 2 {
            continue;
        }
        let mut best = positions[0];
        let mut best_t = timestamps[best];
        for &p in &positions[1..] {
            let t = timestamps[p];
            if t.is_finite() && (!best_t.is_finite() || t > best_t) {
                best = p;
                best_t = t;
            }
        }
        is_test[best] = true;
    }
    Ok(is_test)
}

#[pyfunction]
#[pyo3(signature = (user_ids, item_ids, timestamps=None, seed=42))]
pub fn leave_one_out(
    py: Python<'_>,
    user_ids: Vec<i32>,
    item_ids: Vec<i32>,
    timestamps: Option<Timestamps>,
    seed: u64,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let _ = item_ids;
    let mask = py
        .detach(|| match timestamps.as_ref() {
            Some(Timestamps::Int(ts)) => core_loo(&user_ids, Some(ts), seed),
            Some(Timestamps::Float(ts)) => loo_by_f64_time(&user_ids, ts),
            None => core_loo(&user_ids, None, seed),
        })
        .into_py_result()?;
    Ok(split_mask_indices(mask))
}

#[pyfunction]
#[pyo3(signature = (user_ids, test_ratio, seed=42))]
pub fn train_test_split(
    py: Python<'_>,
    user_ids: Vec<i32>,
    test_ratio: f64,
    seed: u64,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let mask = py
        .detach(|| core_split(user_ids.len(), test_ratio, seed))
        .into_py_result()?;
    Ok(split_mask_indices(mask))
}

fn check_opt_bias<'a>(
    arr: Option<&'a PyReadonlyArray1<'a, f32>>,
    expected: usize,
    label: &str,
) -> PyResult<Option<&'a [f32]>> {
    let Some(a) = arr else {
        return Ok(None);
    };
    let s = slice1(a, label)?;
    if s.len() != expected {
        return Err(PyValueError::new_err(format!(
            "{label} length {} != expected {expected}",
            s.len()
        )));
    }
    Ok(Some(s))
}

#[pyfunction]
#[pyo3(signature = (
    retriever_user_factors_list,
    retriever_item_factors_list,
    n_users,
    n_items_list,
    k_factors_list,
    top_k,
    retrieve_k,
    merge_strategy,
    exclude_indptr,
    exclude_indices,
    reranker_user_factors=None,
    reranker_item_factors=None,
    n_reranker_items=0,
    k_rerank=0,
    user_ids=None,
    budget_bytes=67_108_864,
    retriever_global_biases=None,
    retriever_user_biases_list=None,
    retriever_item_biases_list=None,
    reranker_global_bias=0.0,
    reranker_user_biases=None,
    reranker_item_biases=None,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn pipeline_batch_recommend<'py>(
    py: Python<'py>,
    retriever_user_factors_list: Vec<PyReadonlyArray2<'py, f32>>,
    retriever_item_factors_list: Vec<PyReadonlyArray2<'py, f32>>,
    n_users: usize,
    n_items_list: Vec<usize>,
    k_factors_list: Vec<usize>,
    top_k: usize,
    retrieve_k: usize,
    merge_strategy: u8,
    exclude_indptr: PyReadonlyArray1<'py, i64>,
    exclude_indices: PyReadonlyArray1<'py, i32>,
    reranker_user_factors: Option<PyReadonlyArray2<'py, f32>>,
    reranker_item_factors: Option<PyReadonlyArray2<'py, f32>>,
    n_reranker_items: usize,
    k_rerank: usize,
    user_ids: Option<PyReadonlyArray1<'py, usize>>,
    budget_bytes: usize,
    retriever_global_biases: Option<Vec<f32>>,
    retriever_user_biases_list: Option<Vec<Option<PyReadonlyArray1<'py, f32>>>>,
    retriever_item_biases_list: Option<Vec<Option<PyReadonlyArray1<'py, f32>>>>,
    reranker_global_bias: f32,
    reranker_user_biases: Option<PyReadonlyArray1<'py, f32>>,
    reranker_item_biases: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let n_ret = retriever_user_factors_list.len();
    if n_ret != retriever_item_factors_list.len() {
        return Err(PyValueError::new_err(
            "retriever_user_factors_list and retriever_item_factors_list must have equal length",
        ));
    }
    if retriever_global_biases.as_ref().is_some_and(|v| v.len() != n_ret) {
        return Err(PyValueError::new_err("retriever_global_biases length mismatch"));
    }
    if retriever_user_biases_list.as_ref().is_some_and(|v| v.len() != n_ret) {
        return Err(PyValueError::new_err("retriever_user_biases_list length mismatch"));
    }
    if retriever_item_biases_list.as_ref().is_some_and(|v| v.len() != n_ret) {
        return Err(PyValueError::new_err("retriever_item_biases_list length mismatch"));
    }

    let strategy = match merge_strategy {
        0 => MergeStrategy::Max,
        1 => MergeStrategy::Sum,
        2 => MergeStrategy::Mean,
        3 => MergeStrategy::Rrf { k: 60.0 },
        code => return Err(PyValueError::new_err(format!("unknown merge_strategy code {code}"))),
    };

    let mut retrievers = Vec::with_capacity(n_ret);
    for idx in 0..n_ret {
        let uf = &retriever_user_factors_list[idx];
        let itf = &retriever_item_factors_list[idx];
        let n_items = n_items_list.get(idx).copied().unwrap_or_else(|| itf.shape()[0]);
        let k_f = k_factors_list.get(idx).copied().unwrap_or_else(|| uf.shape()[1]);
        let ub = check_opt_bias(
            retriever_user_biases_list.as_ref().and_then(|v| v[idx].as_ref()),
            n_users,
            "retriever_user_biases",
        )?;
        let ib = check_opt_bias(
            retriever_item_biases_list.as_ref().and_then(|v| v[idx].as_ref()),
            n_items,
            "retriever_item_biases",
        )?;
        retrievers.push(RetrieverFactors {
            user_factors: slice2(uf, "retriever_user_factors")?,
            item_factors: slice2(itf, "retriever_item_factors")?,
            n_items,
            k_factors: k_f,
            biases: ScoreBiases {
                global: retriever_global_biases.as_ref().map_or(0.0, |v| v[idx]),
                user: ub,
                item: ib,
            },
        });
    }

    let reranker = match (&reranker_user_factors, &reranker_item_factors) {
        (Some(ruf), Some(rif)) => {
            let rr_n = if n_reranker_items > 0 {
                n_reranker_items
            } else {
                rif.shape()[0]
            };
            let rr_k = if k_rerank > 0 { k_rerank } else { ruf.shape()[1] };
            Some(RerankerFactors {
                user_factors: slice2(ruf, "reranker_user_factors")?,
                item_factors: slice2(rif, "reranker_item_factors")?,
                n_items: rr_n,
                k_factors: rr_k,
                biases: ScoreBiases {
                    global: reranker_global_bias,
                    user: check_opt_bias(reranker_user_biases.as_ref(), n_users, "reranker_user_biases")?,
                    item: check_opt_bias(reranker_item_biases.as_ref(), rr_n, "reranker_item_biases")?,
                },
            })
        }
        _ => None,
    };

    let excl_ip = slice1(&exclude_indptr, "exclude_indptr")?;
    let excl_ix = slice1(&exclude_indices, "exclude_indices")?;
    let uids = user_ids.as_ref().map(|a| slice1(a, "user_ids")).transpose()?;

    let out = py
        .detach(|| {
            core_pipeline_batch(
                &retrievers,
                n_users,
                uids,
                top_k,
                retrieve_k,
                strategy,
                Some(excl_ip),
                Some(excl_ix),
                reranker,
                budget_bytes,
            )
        })
        .into_py_result()?;
    Ok((
        out.user_ids.into_pyarray(py),
        out.item_ids.into_pyarray(py),
        out.scores.into_pyarray(py),
    ))
}

struct ModelExtra {
    solver: AlsSolver,
    cg_iters: usize,
    eals_iters: usize,
    anderson_m: usize,
    k_layers: usize,
    pop_weighting: String,
}

fn item_popularity_weights(train: &CsrView<'_>, mode: &str) -> rusket::Result<Option<Vec<f32>>> {
    if mode.is_empty() || mode == "none" {
        return Ok(None);
    }
    let n_items = train.n_cols();
    let mut freqs = vec![0.0f64; n_items];
    for &c in train.indices() {
        if c >= 0 && (c as usize) < n_items {
            freqs[c as usize] += 1.0;
        }
    }
    let inv_total = 1.0 / freqs.iter().sum::<f64>().max(1.0);
    for f in &mut freqs {
        *f *= inv_total;
    }
    let mut weights: Vec<f32> = match mode {
        "sqrt" => freqs.into_iter().map(|f| f.sqrt() as f32).collect(),
        "linear" => freqs.into_iter().map(|f| f as f32).collect(),
        "log" => {
            let n_f = n_items as f64;
            let mut w: Vec<f32> = freqs.into_iter().map(|f| (f * n_f).ln_1p() as f32).collect();
            let peak = w.iter().copied().fold(0.0f32, f32::max).max(1e-9);
            for v in &mut w {
                *v /= peak;
            }
            w
        }
        other => {
            return Err(rusket::Error::InvalidParameter(format!(
                "Unknown popularity_weighting: '{other}'. Expected 'none', 'sqrt', 'log', or 'linear'."
            )));
        }
    };
    for v in &mut weights {
        *v = v.max(1e-6);
    }
    Ok(Some(weights))
}

fn fit_fold_model(
    kind: &str,
    train: &CsrView<'_>,
    cfg: &CvConfig,
    extra: &ModelExtra,
    seed: u64,
) -> rusket::Result<FittedFactors> {
    match kind {
        "als" => {
            let mut b = Als::new()
                .factors(cfg.factors)
                .regularization(cfg.regularization)
                .alpha(cfg.alpha)
                .iterations(cfg.iterations)
                .solver(extra.solver)
                .cg_iters(extra.cg_iters)
                .eals_iters(extra.eals_iters)
                .anderson_m(extra.anderson_m)
                .use_biases(cfg.use_biases)
                .seed(seed);
            if extra.solver == AlsSolver::Eals
                && let Some(w) = item_popularity_weights(train, &extra.pop_weighting)?
            {
                b = b.item_pop_weights(w);
            }
            let m = b.fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_factors,
                item_factors: m.item_factors,
                global_bias: m.global_bias,
                user_biases: m.use_biases.then_some(m.user_biases),
                item_biases: m.use_biases.then_some(m.item_biases),
            })
        }
        "bpr" => {
            let m = Bpr::new()
                .factors(cfg.factors)
                .learning_rate(cfg.learning_rate)
                .regularization(cfg.regularization)
                .iterations(cfg.iterations)
                .seed(seed)
                .fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_factors,
                item_factors: m.item_factors,
                global_bias: 0.0,
                user_biases: None,
                item_biases: None,
            })
        }
        "svd" => {
            let m = FunkSvd::new()
                .factors(cfg.factors)
                .learning_rate(cfg.learning_rate)
                .regularization(cfg.regularization)
                .iterations(cfg.iterations)
                .seed(seed)
                .fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_factors,
                item_factors: m.item_factors,
                global_bias: m.global_mean,
                user_biases: Some(m.user_biases),
                item_biases: Some(m.item_biases),
            })
        }
        "svdpp" => {
            let m = SvdPp::new()
                .factors(cfg.factors)
                .learning_rate(cfg.learning_rate)
                .regularization(cfg.regularization)
                .iterations(cfg.iterations)
                .seed(seed)
                .fit(train)?;
            let mut u_eff = m.user_factors.clone();
            let k = m.factors;
            for u in 0..m.n_users {
                let lo = train.indptr()[u] as usize;
                let hi = train.indptr()[u + 1] as usize;
                if hi > lo {
                    let scale = 1.0 / ((hi - lo) as f32).sqrt();
                    let row = &mut u_eff[u * k..(u + 1) * k];
                    for &item in &train.indices()[lo..hi] {
                        let y = &m.y_factors[item as usize * k..(item as usize + 1) * k];
                        for (dst, &yv) in row.iter_mut().zip(y) {
                            *dst += scale * yv;
                        }
                    }
                }
            }
            Ok(FittedFactors {
                user_factors: u_eff,
                item_factors: m.item_factors,
                global_bias: m.global_mean,
                user_biases: Some(m.user_biases),
                item_biases: Some(m.item_biases),
            })
        }
        "lightgcn" => {
            let m = LightGcn::new()
                .factors(cfg.factors)
                .n_layers(extra.k_layers)
                .learning_rate(cfg.learning_rate)
                .regularization(cfg.regularization)
                .iterations(cfg.iterations)
                .seed(seed)
                .fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_embeddings,
                item_factors: m.item_embeddings,
                global_bias: 0.0,
                user_biases: None,
                item_biases: None,
            })
        }
        "ease" => {
            let _ = Ease::new().regularization(cfg.regularization).fit(train)?;
            Err(rusket::Error::InvalidParameter(
                "EASE cross-validation requires Python wrapper (no latent factors)".into(),
            ))
        }
        other => Err(rusket::Error::InvalidParameter(format!(
            "unsupported CV model kind '{other}'"
        ))),
    }
}

type CvPyOutput = (usize, f32, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);

#[pyfunction]
#[pyo3(signature = (
    kind,
    users,
    items,
    values,
    n_users,
    n_items,
    factors_list,
    regularization_list,
    iterations_list,
    seed_list,
    alpha_list,
    use_eals_list,
    eals_iters_list,
    cg_iters_list,
    use_cholesky_list,
    anderson_m_list,
    popularity_weighting_list,
    use_biases_list,
    learning_rate_list,
    k_layers_list,
    n_folds,
    k,
    metric,
    fold_seed,
    verbose,
))]
#[allow(clippy::too_many_arguments)]
pub fn cross_validate_generic(
    py: Python<'_>,
    kind: String,
    users: Vec<i32>,
    items: Vec<i32>,
    values: Vec<f32>,
    n_users: usize,
    n_items: usize,
    factors_list: Vec<usize>,
    regularization_list: Vec<f32>,
    iterations_list: Vec<usize>,
    seed_list: Vec<u64>,
    alpha_list: Vec<f32>,
    use_eals_list: Vec<bool>,
    eals_iters_list: Vec<usize>,
    cg_iters_list: Vec<usize>,
    use_cholesky_list: Vec<bool>,
    anderson_m_list: Vec<usize>,
    popularity_weighting_list: Vec<String>,
    use_biases_list: Vec<bool>,
    learning_rate_list: Vec<f32>,
    k_layers_list: Vec<usize>,
    n_folds: usize,
    k: usize,
    metric: String,
    fold_seed: u64,
    verbose: bool,
) -> PyResult<CvPyOutput> {
    let _ = verbose;
    let primary = CvMetric::parse(&metric).into_py_result()?;
    let n_cfg = factors_list.len();
    let mut configs = Vec::with_capacity(n_cfg);
    let mut extras = Vec::with_capacity(n_cfg);

    for (i, &factors) in factors_list.iter().enumerate() {
        let solver = if use_cholesky_list.get(i).copied().unwrap_or(false) {
            AlsSolver::Cholesky
        } else if use_eals_list.get(i).copied().unwrap_or(false) {
            AlsSolver::Eals
        } else {
            AlsSolver::Cg
        };
        configs.push(CvConfig {
            factors,
            regularization: regularization_list.get(i).copied().unwrap_or(0.01),
            alpha: alpha_list.get(i).copied().unwrap_or(40.0),
            iterations: iterations_list.get(i).copied().unwrap_or(15),
            learning_rate: learning_rate_list.get(i).copied().unwrap_or(0.01),
            use_biases: use_biases_list.get(i).copied().unwrap_or(false),
            seed: seed_list.get(i).copied().unwrap_or(42),
            label: format!("{kind}-{i}"),
        });
        extras.push(ModelExtra {
            solver,
            cg_iters: cg_iters_list.get(i).copied().unwrap_or(10),
            eals_iters: eals_iters_list.get(i).copied().unwrap_or(1),
            anderson_m: anderson_m_list.get(i).copied().unwrap_or(0),
            k_layers: k_layers_list.get(i).copied().unwrap_or(3),
            pop_weighting: popularity_weighting_list
                .get(i)
                .cloned()
                .unwrap_or_else(|| "none".to_owned()),
        });
    }

    let res = py
        .detach(|| -> rusket::Result<_> {
            let folds = build_cv_folds(&users, &items, &values, n_users, n_items, n_folds, fold_seed)?;
            cross_validate_with(
                &folds,
                &configs,
                k,
                primary,
                |train, cfg, fold_idx| {
                    let pos = cfg
                        .label
                        .rsplit('-')
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0);
                    fit_fold_model(&kind, train, cfg, &extras[pos], cfg.seed.wrapping_add(fold_idx as u64))
                },
                None,
                None,
            )
        })
        .into_py_result()?;

    let means = res
        .configs
        .iter()
        .map(|c| vec![c.mean.precision, c.mean.recall, c.mean.ndcg, c.mean.hit_rate])
        .collect();
    let stds = res
        .configs
        .iter()
        .map(|c| vec![c.std.precision, c.std.recall, c.std.ndcg, c.std.hit_rate])
        .collect();
    let folds_out = res
        .configs
        .iter()
        .map(|c| {
            c.fold_scores
                .iter()
                .map(|f| vec![f.precision, f.recall, f.ndcg, f.hit_rate])
                .collect()
        })
        .collect();
    Ok((res.best_config_idx, res.best_mean_score, means, stds, folds_out))
}

#[pyfunction]
#[pyo3(signature = (
    users,
    items,
    values,
    n_users,
    n_items,
    factors_list,
    regularization_list,
    alpha_list,
    iterations_list,
    use_eals_list,
    eals_iters_list,
    cg_iters_list,
    use_cholesky_list,
    seed_list,
    anderson_m_list,
    popularity_weighting_list,
    use_biases_list,
    n_folds,
    k,
    metric,
    fold_seed,
    verbose,
))]
#[allow(clippy::too_many_arguments)]
pub fn cross_validate_als(
    py: Python<'_>,
    users: Vec<i32>,
    items: Vec<i32>,
    values: Vec<f32>,
    n_users: usize,
    n_items: usize,
    factors_list: Vec<usize>,
    regularization_list: Vec<f32>,
    alpha_list: Vec<f32>,
    iterations_list: Vec<usize>,
    use_eals_list: Vec<bool>,
    eals_iters_list: Vec<usize>,
    cg_iters_list: Vec<usize>,
    use_cholesky_list: Vec<bool>,
    seed_list: Vec<u64>,
    anderson_m_list: Vec<usize>,
    popularity_weighting_list: Vec<String>,
    use_biases_list: Vec<bool>,
    n_folds: usize,
    k: usize,
    metric: String,
    fold_seed: u64,
    verbose: bool,
) -> PyResult<CvPyOutput> {
    let n_cfg = factors_list.len();
    cross_validate_generic(
        py,
        "als".to_owned(),
        users,
        items,
        values,
        n_users,
        n_items,
        factors_list,
        regularization_list,
        iterations_list,
        seed_list,
        alpha_list,
        use_eals_list,
        eals_iters_list,
        cg_iters_list,
        use_cholesky_list,
        anderson_m_list,
        popularity_weighting_list,
        use_biases_list,
        vec![0.0; n_cfg],
        vec![0; n_cfg],
        n_folds,
        k,
        metric,
        fold_seed,
        verbose,
    )
}
