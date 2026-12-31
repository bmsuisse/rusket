//! PyO3 bindings for `rusket::evaluation`.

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
    let pred_slice = slice2(&pred, "pred")?;
    let shape = pred.shape();
    let (n_users, pred_width) = (shape[0], shape[1]);
    let res = py
        .detach(|| core_metrics_batch(ip, flat, pred_slice, n_users, pred_width, k))
        .into_py_result()?;
    let ndcg: Vec<f64> = res.ndcg.into_iter().map(f64::from).collect();
    let hr: Vec<f64> = res.hit_rate.into_iter().map(f64::from).collect();
    let prec: Vec<f64> = res.precision.into_iter().map(f64::from).collect();
    let rec: Vec<f64> = res.recall.into_iter().map(f64::from).collect();
    Ok((
        ndcg.into_pyarray(py),
        hr.into_pyarray(py),
        prec.into_pyarray(py),
        rec.into_pyarray(py),
    ))
}

#[derive(FromPyObject)]
pub enum Timestamps {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

fn leave_one_out_f64(user_ids: &[i32], timestamps: &[f64]) -> rusket::Result<Vec<bool>> {
    let n = user_ids.len();
    if timestamps.len() != n {
        return Err(rusket::Error::InvalidShape(format!(
            "timestamps length {} does not match user_ids length {n}",
            timestamps.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut user_interactions: ahash::AHashMap<i32, Vec<usize>> = ahash::AHashMap::new();
    let mut user_order: Vec<i32> = Vec::new();
    for (i, &u) in user_ids.iter().enumerate() {
        let entry = user_interactions.entry(u).or_insert_with(|| {
            user_order.push(u);
            Vec::new()
        });
        entry.push(i);
    }
    let mut is_test = vec![false; n];
    for uid in user_order {
        let Some(indices) = user_interactions.get(&uid) else {
            continue;
        };
        if indices.len() <= 1 {
            continue;
        }
        let mut max_idx = indices[0];
        let mut max_t = timestamps[max_idx];
        for &idx in &indices[1..] {
            let t = timestamps[idx];
            if t.is_finite() && (!max_t.is_finite() || t > max_t) {
                max_t = t;
                max_idx = idx;
            }
        }
        is_test[max_idx] = true;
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
            Some(Timestamps::Int(v)) => core_loo(&user_ids, Some(v.as_slice()), seed),
            Some(Timestamps::Float(v)) => leave_one_out_f64(&user_ids, v.as_slice()),
            None => core_loo(&user_ids, None, seed),
        })
        .into_py_result()?;
    let mut train_idx = Vec::new();
    let mut test_idx = Vec::new();
    for (i, is_test) in mask.into_iter().enumerate() {
        if is_test {
            test_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    Ok((train_idx, test_idx))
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
    let mut train_idx = Vec::new();
    let mut test_idx = Vec::new();
    for (i, is_test) in mask.into_iter().enumerate() {
        if is_test {
            test_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    Ok((train_idx, test_idx))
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
    if let Some(ref gb) = retriever_global_biases
        && gb.len() != n_ret
    {
        return Err(PyValueError::new_err(format!(
            "retriever_global_biases length {} does not match retriever count {n_ret}",
            gb.len()
        )));
    }
    if let Some(ref ubs) = retriever_user_biases_list
        && ubs.len() != n_ret
    {
        return Err(PyValueError::new_err(format!(
            "retriever_user_biases_list length {} does not match retriever count {n_ret}",
            ubs.len()
        )));
    }
    if let Some(ref ibs) = retriever_item_biases_list
        && ibs.len() != n_ret
    {
        return Err(PyValueError::new_err(format!(
            "retriever_item_biases_list length {} does not match retriever count {n_ret}",
            ibs.len()
        )));
    }
    let strategy = match merge_strategy {
        0 => MergeStrategy::Max,
        1 => MergeStrategy::Sum,
        2 => MergeStrategy::Mean,
        3 => MergeStrategy::Rrf { k: 60.0 },
        other => {
            return Err(PyValueError::new_err(format!("unknown merge_strategy code {other}")));
        }
    };
    let mut retrievers = Vec::with_capacity(n_ret);
    for (idx, (uf, itf)) in retriever_user_factors_list
        .iter()
        .zip(retriever_item_factors_list.iter())
        .enumerate()
    {
        let uf_s = slice2(uf, "retriever_user_factors")?;
        let if_s = slice2(itf, "retriever_item_factors")?;
        let n_items = n_items_list.get(idx).copied().unwrap_or_else(|| itf.shape()[0]);
        let k_f = k_factors_list.get(idx).copied().unwrap_or_else(|| uf.shape()[1]);
        let g_bias = retriever_global_biases.as_ref().map_or(0.0, |v| v[idx]);
        let u_bias = if let Some(arr) = retriever_user_biases_list.as_ref().and_then(|v| v[idx].as_ref()) {
            let s = slice1(arr, "retriever_user_biases")?;
            if s.len() != n_users {
                return Err(PyValueError::new_err(format!(
                    "retriever[{idx}] user_biases length {} does not match n_users ({n_users})",
                    s.len()
                )));
            }
            Some(s)
        } else {
            None
        };
        let i_bias = if let Some(arr) = retriever_item_biases_list.as_ref().and_then(|v| v[idx].as_ref()) {
            let s = slice1(arr, "retriever_item_biases")?;
            if s.len() != n_items {
                return Err(PyValueError::new_err(format!(
                    "retriever[{idx}] item_biases length {} does not match n_items ({n_items})",
                    s.len()
                )));
            }
            Some(s)
        } else {
            None
        };
        retrievers.push(RetrieverFactors {
            user_factors: uf_s,
            item_factors: if_s,
            n_items,
            k_factors: k_f,
            biases: ScoreBiases {
                global: g_bias,
                user: u_bias,
                item: i_bias,
            },
        });
    }
    let reranker = match (&reranker_user_factors, &reranker_item_factors) {
        (Some(ruf), Some(rif)) => {
            let rr_n_items = if n_reranker_items > 0 {
                n_reranker_items
            } else {
                rif.shape()[0]
            };
            let rr_k = if k_rerank > 0 { k_rerank } else { ruf.shape()[1] };
            let rr_u_bias = if let Some(arr) = reranker_user_biases.as_ref() {
                let s = slice1(arr, "reranker_user_biases")?;
                if s.len() != n_users {
                    return Err(PyValueError::new_err(format!(
                        "reranker user_biases length {} does not match n_users ({n_users})",
                        s.len()
                    )));
                }
                Some(s)
            } else {
                None
            };
            let rr_i_bias = if let Some(arr) = reranker_item_biases.as_ref() {
                let s = slice1(arr, "reranker_item_biases")?;
                if s.len() != rr_n_items {
                    return Err(PyValueError::new_err(format!(
                        "reranker item_biases length {} does not match n_items ({rr_n_items})",
                        s.len()
                    )));
                }
                Some(s)
            } else {
                None
            };
            Some(RerankerFactors {
                user_factors: slice2(ruf, "reranker_user_factors")?,
                item_factors: slice2(rif, "reranker_item_factors")?,
                n_items: rr_n_items,
                k_factors: rr_k,
                biases: ScoreBiases {
                    global: reranker_global_bias,
                    user: rr_u_bias,
                    item: rr_i_bias,
                },
            })
        }
        _ => None,
    };
    let excl_ip = slice1(&exclude_indptr, "exclude_indptr")?;
    let excl_ix = slice1(&exclude_indices, "exclude_indices")?;
    let uids = user_ids.as_ref().map(|a| slice1(a, "user_ids")).transpose()?;

    let res = py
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
        res.user_ids.into_pyarray(py),
        res.item_ids.into_pyarray(py),
        res.scores.into_pyarray(py),
    ))
}

struct ExtraParams {
    solver: AlsSolver,
    cg_iters: usize,
    eals_iters: usize,
    anderson_m: usize,
    k_layers: usize,
    popularity_weighting: String,
}

fn compute_item_pop_weights(train: &CsrView<'_>, mode: &str) -> rusket::Result<Option<Vec<f32>>> {
    if mode == "none" || mode.is_empty() {
        return Ok(None);
    }
    let n_items = train.n_cols();
    let mut col_sums = vec![0.0f64; n_items];
    for &idx in train.indices() {
        if idx >= 0 && (idx as usize) < n_items {
            col_sums[idx as usize] += 1.0;
        }
    }
    let total = col_sums.iter().sum::<f64>().max(1.0);
    for c in &mut col_sums {
        *c /= total;
    }
    let mut weights: Vec<f32> = match mode {
        "sqrt" => col_sums.into_iter().map(|c| c.sqrt() as f32).collect(),
        "log" => {
            let n_f = n_items as f64;
            let mut w: Vec<f32> = col_sums.into_iter().map(|c| (c * n_f).ln_1p() as f32).collect();
            let max_w = w.iter().copied().fold(0.0f32, f32::max).max(1e-9);
            for v in &mut w {
                *v /= max_w;
            }
            w
        }
        "linear" => col_sums.into_iter().map(|c| c as f32).collect(),
        other => {
            return Err(rusket::Error::InvalidParameter(format!(
                "Unknown popularity_weighting: '{other}'. Must be one of: 'none', 'sqrt', 'log', 'linear'."
            )));
        }
    };
    for v in &mut weights {
        if *v < 1e-6 {
            *v = 1e-6;
        }
    }
    Ok(Some(weights))
}

fn fit_cv_model(
    kind: &str,
    train: &CsrView<'_>,
    cfg: &CvConfig,
    extra: &ExtraParams,
    seed: u64,
) -> rusket::Result<FittedFactors> {
    match kind {
        "als" => {
            let mut builder = Als::new()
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
                && let Some(ipw) = compute_item_pop_weights(train, &extra.popularity_weighting)?
            {
                builder = builder.item_pop_weights(ipw);
            }
            let m = builder.fit(train)?;
            Ok(FittedFactors {
                user_factors: m.user_factors,
                item_factors: m.item_factors,
                global_bias: m.global_bias,
                user_biases: if m.use_biases { Some(m.user_biases) } else { None },
                item_biases: if m.use_biases { Some(m.item_biases) } else { None },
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
                let s = train.indptr()[u] as usize;
                let e = train.indptr()[u + 1] as usize;
                let cnt = e - s;
                if cnt > 0 {
                    let norm = 1.0 / (cnt as f32).sqrt();
                    let row = &mut u_eff[u * k..(u + 1) * k];
                    for &item in &train.indices()[s..e] {
                        let y = &m.y_factors[item as usize * k..(item as usize + 1) * k];
                        for f in 0..k {
                            row[f] += norm * y[f];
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
                "EASE cross-validation uses Python wrapper (no latent factors)".into(),
            ))
        }
        other => Err(rusket::Error::InvalidParameter(format!(
            "unsupported CV model kind '{other}'"
        ))),
    }
}

type CvPyOutput = (usize, f32, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);

/// Unified cross-validation engine matching the legacy 5-tuple return signature.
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
    for (idx, &factors) in factors_list.iter().enumerate() {
        let solver = if use_cholesky_list.get(idx).copied().unwrap_or(false) {
            AlsSolver::Cholesky
        } else if use_eals_list.get(idx).copied().unwrap_or(false) {
            AlsSolver::Eals
        } else {
            AlsSolver::Cg
        };
        configs.push(CvConfig {
            factors,
            regularization: *regularization_list.get(idx).unwrap_or(&0.01),
            alpha: *alpha_list.get(idx).unwrap_or(&40.0),
            iterations: *iterations_list.get(idx).unwrap_or(&15),
            learning_rate: *learning_rate_list.get(idx).unwrap_or(&0.01),
            use_biases: use_biases_list.get(idx).copied().unwrap_or(false),
            seed: *seed_list.get(idx).unwrap_or(&42),
            label: format!("{kind}-{idx}"),
        });
        extras.push(ExtraParams {
            solver,
            cg_iters: *cg_iters_list.get(idx).unwrap_or(&10),
            eals_iters: *eals_iters_list.get(idx).unwrap_or(&1),
            anderson_m: *anderson_m_list.get(idx).unwrap_or(&0),
            k_layers: *k_layers_list.get(idx).unwrap_or(&3),
            popularity_weighting: popularity_weighting_list
                .get(idx)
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
                    fit_cv_model(&kind, train, cfg, &extras[pos], cfg.seed.wrapping_add(fold_idx as u64))
                },
                None,
                None,
            )
        })
        .into_py_result()?;
    let means: Vec<Vec<f32>> = res
        .configs
        .iter()
        .map(|c| vec![c.mean.precision, c.mean.recall, c.mean.ndcg, c.mean.hit_rate])
        .collect();
    let stds: Vec<Vec<f32>> = res
        .configs
        .iter()
        .map(|c| vec![c.std.precision, c.std.recall, c.std.ndcg, c.std.hit_rate])
        .collect();
    let folds_out: Vec<Vec<Vec<f32>>> = res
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

/// ALS cross-validation matching the legacy positional signature.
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
