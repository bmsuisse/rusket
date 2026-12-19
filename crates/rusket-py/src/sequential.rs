//! PyO3 bindings for `rusket::sequential`.

use ahash::AHashSet;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::Sequences;
use rusket::math::scoring::top_k_from_scores;
use rusket::math::simd;
use rusket::sequential::{Bert4Rec, Fpmc, SasRec};

use crate::errors::{IntoPyResult, slice1, slice2};

fn sequences_from_nested(
    seqs: &[Vec<usize>],
    timestamps: Option<&[Vec<i64>]>,
    n_items: usize,
) -> PyResult<Sequences> {
    let n_users = seqs.len();
    let mut indptr = Vec::with_capacity(n_users + 1);
    let mut items = Vec::new();
    let mut ts_flat = timestamps.map(|_| Vec::new());
    indptr.push(0i64);
    for (u, seq) in seqs.iter().enumerate() {
        for &item in seq {
            items.push(item as i32);
        }
        if let (Some(ts_all), Some(flat)) = (timestamps, ts_flat.as_mut()) {
            let ts_u = ts_all.get(u).ok_or_else(|| {
                PyValueError::new_err("timestamps length must match sequences length")
            })?;
            flat.extend_from_slice(ts_u);
        }
        indptr.push(items.len() as i64);
    }
    Sequences::new(indptr, items, ts_flat, n_users, n_items).into_py_result()
}

fn mat2<'py>(py: Python<'py>, data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    data.into_pyarray(py)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn pool_and_topk(
    item_emb: &[f32],
    n_emb_rows: usize,
    factors: usize,
    sequences: &[Vec<usize>],
    n_items: usize,
    max_seq: usize,
    k: usize,
    exclude_seen: bool,
    extra_token: Option<usize>,
) -> (Vec<i64>, Vec<f32>) {
    let n_users = sequences.len();
    let mut out_ids = vec![-1i64; n_users * k];
    let mut out_scores = vec![f32::NEG_INFINITY; n_users * k];
    let max_item = n_items.min(n_emb_rows.saturating_sub(1));

    for (u, seq) in sequences.iter().enumerate() {
        let start = seq.len().saturating_sub(max_seq);
        let window = &seq[start..];
        let mut query = vec![0.0f32; factors];
        let mut count = 0usize;
        let mut seen = AHashSet::new();
        for &item in window {
            if item > 0 && item <= max_item {
                let row = &item_emb[item * factors..(item + 1) * factors];
                simd::axpy(1.0, row, &mut query);
                count += 1;
                if exclude_seen {
                    seen.insert(item as i32);
                }
            }
        }
        if let Some(tok) = extra_token
            && tok < n_emb_rows
        {
            let row = &item_emb[tok * factors..(tok + 1) * factors];
            simd::axpy(1.0, row, &mut query);
            count += 1;
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            for v in &mut query {
                *v *= inv;
            }
        }
        let mut scores = vec![f32::NEG_INFINITY; max_item + 1];
        for i in 1..=max_item {
            if exclude_seen && seen.contains(&(i as i32)) {
                continue;
            }
            let row = &item_emb[i * factors..(i + 1) * factors];
            scores[i] = simd::dot(&query, row);
        }
        let (ids, vals) = top_k_from_scores(&scores, k, None);
        for (rank, (id, s)) in ids.into_iter().zip(vals).enumerate() {
            out_ids[u * k + rank] = id as i64;
            out_scores[u * k + rank] = s;
        }
    }
    (out_ids, out_scores)
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, timestamps, n_users, n_items, factors, max_time_steps, learning_rate, regularization, iterations, seed, verbose))]
pub fn fpmc_fit<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    timestamps: Option<PyReadonlyArray1<'py, i64>>,
    n_users: usize,
    n_items: usize,
    factors: usize,
    max_time_steps: usize,
    learning_rate: f32,
    regularization: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Option<Bound<'py, PyArray2<f32>>>,
)> {
    let _ = verbose;
    let ip = slice1(&indptr, "indptr")?.to_vec();
    let ix = slice1(&indices, "indices")?.to_vec();
    let ts = match timestamps {
        Some(t) => Some(slice1(&t, "timestamps")?.to_vec()),
        None => None,
    };
    let seqs = Sequences::new(ip, ix, ts, n_users, n_items).into_py_result()?;
    let model = py
        .detach(|| {
            Fpmc::new(factors)
                .with_learning_rate(learning_rate)
                .with_regularization(regularization)
                .with_iterations(iterations)
                .with_seed(seed)
                .with_max_time_steps(max_time_steps)
                .fit(&seqs)
        })
        .into_py_result()?;

    let vu = mat2(py, model.user_factors().to_vec(), n_users, factors)?;
    let viu = mat2(py, model.item_user_factors().to_vec(), n_items, factors)?;
    let vil = mat2(py, model.item_next_factors().to_vec(), n_items, factors)?;
    let vli = mat2(py, model.item_prev_factors().to_vec(), n_items, factors)?;
    let vt = match model.time_factors() {
        Some(t) if max_time_steps > 0 => Some(mat2(py, t.to_vec(), max_time_steps, factors)?),
        _ => None,
    };
    Ok((vu, viu, vil, vli, vt))
}

#[pyfunction]
#[pyo3(signature = (sequences, timestamps, n_items, factors, n_layers, max_seq, max_time_steps, learning_rate, lambda_, iterations, seed, verbose))]
pub fn sasrec_fit<'py>(
    py: Python<'py>,
    sequences: Vec<Vec<usize>>,
    timestamps: Option<Vec<Vec<i64>>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    max_seq: usize,
    max_time_steps: usize,
    learning_rate: f32,
    lambda_: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Option<Bound<'py, PyArray2<f32>>>)> {
    let _ = verbose;
    let seqs = sequences_from_nested(&sequences, timestamps.as_deref(), n_items + 1)?;
    let model = py
        .detach(|| {
            SasRec::new(factors)
                .with_n_layers(n_layers)
                .with_max_seq(max_seq)
                .with_learning_rate(learning_rate)
                .with_lambda(lambda_)
                .with_iterations(iterations)
                .with_seed(seed)
                .with_max_time_steps(max_time_steps)
                .fit(&seqs)
        })
        .into_py_result()?;
    let n_rows = model.item_embeddings().len() / factors.max(1);
    let item_emb = mat2(py, model.item_embeddings().to_vec(), n_rows, factors)?;
    let time_emb = match model.time_embeddings() {
        Some(te) if max_time_steps > 0 => Some(mat2(py, te.to_vec(), max_time_steps, factors)?),
        _ => None,
    };
    Ok((item_emb, time_emb))
}

#[pyfunction]
#[pyo3(signature = (item_emb_matrix, time_emb_matrix, sequences, timestamps, max_seq, max_time_steps, exclude_seen, n_items, k))]
pub fn sasrec_predict<'py>(
    py: Python<'py>,
    item_emb_matrix: PyReadonlyArray2<'py, f32>,
    time_emb_matrix: Option<PyReadonlyArray2<'py, f32>>,
    sequences: Vec<Vec<usize>>,
    timestamps: Option<Vec<Vec<i64>>>,
    max_seq: usize,
    max_time_steps: usize,
    exclude_seen: bool,
    n_items: usize,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
    let _ = (time_emb_matrix, timestamps, max_time_steps);
    let (n_emb_rows, factors) = (item_emb_matrix.shape()[0], item_emb_matrix.shape()[1]);
    let item_emb = slice2(&item_emb_matrix, "item_emb_matrix")?;
    let n_users = sequences.len();
    let (ids, scores) = py.detach(|| {
        pool_and_topk(
            item_emb,
            n_emb_rows,
            factors,
            &sequences,
            n_items,
            max_seq,
            k,
            exclude_seen,
            None,
        )
    });
    let ids_arr = ids
        .into_pyarray(py)
        .reshape([n_users, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let scores_arr = scores
        .into_pyarray(py)
        .reshape([n_users, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((ids_arr, scores_arr))
}

#[pyfunction]
#[pyo3(signature = (sequences, n_items, factors, n_layers, max_seq, mask_prob, learning_rate, lambda_, iterations, seed, verbose))]
pub fn bert4rec_fit<'py>(
    py: Python<'py>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    factors: usize,
    n_layers: usize,
    max_seq: usize,
    mask_prob: f32,
    learning_rate: f32,
    lambda_: f32,
    iterations: usize,
    seed: u64,
    verbose: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let _ = verbose;
    let seqs = sequences_from_nested(&sequences, None, n_items + 1)?;
    let model = py
        .detach(|| {
            Bert4Rec::new(factors)
                .with_n_layers(n_layers)
                .with_max_seq(max_seq)
                .with_mask_prob(mask_prob)
                .with_learning_rate(learning_rate)
                .with_lambda(lambda_)
                .with_iterations(iterations)
                .with_seed(seed)
                .fit(&seqs)
        })
        .into_py_result()?;
    let n_rows = model.item_embeddings().len() / factors.max(1);
    let mut emb = model.item_embeddings().to_vec();
    let expected_rows = n_items + 2;
    if n_rows < expected_rows {
        emb.resize(expected_rows * factors, 0.0f32);
    }
    mat2(py, emb, n_rows.max(expected_rows), factors)
}

#[pyfunction]
#[pyo3(signature = (item_emb_matrix, sequences, max_seq, exclude_seen, n_items, k))]
pub fn bert4rec_predict<'py>(
    py: Python<'py>,
    item_emb_matrix: PyReadonlyArray2<'py, f32>,
    sequences: Vec<Vec<usize>>,
    max_seq: usize,
    exclude_seen: bool,
    n_items: usize,
    k: usize,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
    let (n_emb_rows, factors) = (item_emb_matrix.shape()[0], item_emb_matrix.shape()[1]);
    let item_emb = slice2(&item_emb_matrix, "item_emb_matrix")?;
    let n_users = sequences.len();
    let mask_tok = if n_items + 1 < n_emb_rows {
        Some(n_items + 1)
    } else {
        None
    };
    let (ids, scores) = py.detach(|| {
        pool_and_topk(
            item_emb,
            n_emb_rows,
            factors,
            &sequences,
            n_items,
            max_seq,
            k,
            exclude_seen,
            mask_tok,
        )
    });
    let ids_arr = ids
        .into_pyarray(py)
        .reshape([n_users, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let scores_arr = scores
        .into_pyarray(py)
        .reshape([n_users, k])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((ids_arr, scores_arr))
}
