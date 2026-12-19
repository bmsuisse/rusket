//! PyO3 bindings for `rusket::mining`.

use arrow_array::RecordBatchReader;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusket::data::Transactions;
use rusket::mining::{
    AssociationRules, Eclat, Efim, Fin, FpGrowth, FrequentItemsets, Lcm, NegFin, PrefixSpan,
    StreamingMiner,
};

use crate::arrow_ffi::{import_stream, read_int_column};
use crate::errors::{IntoPyResult, slice1, slice2};

type FlatMiningOutput<'py> = (
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
);

type StreamingOutput<'py> = (
    usize,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
);

fn flat_to_py<'py>(py: Python<'py>, fi: FrequentItemsets) -> FlatMiningOutput<'py> {
    let offsets_u32: Vec<u32> = fi.offsets.into_iter().map(|v| v as u32).collect();
    (
        fi.counts.into_pyarray(py),
        offsets_u32.into_pyarray(py),
        fi.items.into_pyarray(py),
    )
}

fn txns_from_dense_py(arr: &Bound<'_, PyAny>) -> PyResult<Transactions> {
    let d: PyReadonlyArray2<'_, u8> = arr.extract()?;
    let shape = d.shape();
    let (n_rows, n_cols) = (shape[0], shape[1]);
    let data = slice2(&d, "data")?;
    Transactions::from_dense(data, n_rows, n_cols).into_py_result()
}

fn txns_from_csr_py(
    indptr: &PyReadonlyArray1<'_, i32>,
    indices: &PyReadonlyArray1<'_, i32>,
    n_items: usize,
) -> PyResult<Transactions> {
    let ip = slice1(indptr, "indptr")?;
    let ix = slice1(indices, "indices")?;
    Transactions::from_csr(ip, ix, n_items).into_py_result()
}

/// FP-Growth from dense `uint8` matrix.
#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn fpgrowth_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_dense_py(data)?;
    let fi = py
        .detach(|| {
            FpGrowth::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// FP-Growth from binary CSR arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, n_items, min_count, max_len=None))]
pub fn fpgrowth_from_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_csr_py(&indptr, &indices, n_items)?;
    let fi = py
        .detach(|| {
            FpGrowth::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// Eclat from dense `uint8` matrix.
#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn eclat_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_dense_py(data)?;
    let fi = py
        .detach(|| {
            Eclat::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// Eclat from binary CSR arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, n_items, min_count, max_len=None))]
pub fn eclat_from_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_csr_py(&indptr, &indices, n_items)?;
    let fi = py
        .detach(|| {
            Eclat::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// FIN from dense `uint8` matrix.
#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn fin_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_dense_py(data)?;
    let fi = py
        .detach(|| {
            Fin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// FIN from binary CSR arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, n_items, min_count, max_len=None))]
pub fn fin_from_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_csr_py(&indptr, &indices, n_items)?;
    let fi = py
        .detach(|| {
            Fin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// NegFIN from dense `uint8` matrix.
#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn negfin_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_dense_py(data)?;
    let fi = py
        .detach(|| {
            NegFin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// NegFIN from binary CSR arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, n_items, min_count, max_len=None))]
pub fn negfin_from_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_csr_py(&indptr, &indices, n_items)?;
    let fi = py
        .detach(|| {
            NegFin::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// LCM closed itemset mining from dense `uint8` matrix.
#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn lcm_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_dense_py(data)?;
    let fi = py
        .detach(|| {
            Lcm::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// LCM closed itemset mining from binary CSR arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, n_items, min_count, max_len=None))]
pub fn lcm_from_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = txns_from_csr_py(&indptr, &indices, n_items)?;
    let fi = py
        .detach(|| {
            Lcm::new()
                .min_count(min_count)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    Ok(flat_to_py(py, fi))
}

/// Association rules generation from Python itemset/support lists.
#[pyfunction]
#[pyo3(signature = (itemsets, supports, num_itemsets, metric, min_threshold, support_only, return_metrics))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn association_rules_inner(
    py: Python<'_>,
    itemsets: Vec<Vec<u32>>,
    supports: Vec<f64>,
    num_itemsets: usize,
    metric: String,
    min_threshold: f64,
    support_only: bool,
    return_metrics: Vec<String>,
) -> PyResult<(Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<f64>>)> {
    let _ = num_itemsets;
    let rule_set = py
        .detach(|| {
            let pairs: Vec<(&[u32], f64)> = itemsets
                .iter()
                .zip(supports.iter())
                .map(|(iset, &s)| (iset.as_slice(), s))
                .collect();
            AssociationRules::new()
                .metric(&metric)
                .min_threshold(min_threshold)
                .support_only(support_only)
                .generate_from_slices(&pairs)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;

    let col_indices: Vec<usize> = return_metrics
        .iter()
        .map(|name| {
            rusket::mining::METRIC_NAMES
                .iter()
                .position(|&m| m == name.as_str())
                .ok_or_else(|| PyValueError::new_err(format!("unknown metric '{name}'")))
        })
        .collect::<PyResult<_>>()?;

    let mut ants = Vec::with_capacity(rule_set.rules.len());
    let mut cons = Vec::with_capacity(rule_set.rules.len());
    let mut metric_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(rule_set.rules.len()); col_indices.len()];
    for r in rule_set.rules {
        ants.push(r.antecedent);
        cons.push(r.consequent);
        for (col, &idx) in metric_cols.iter_mut().zip(col_indices.iter()) {
            let v = if support_only && idx != 2 {
                f64::NAN
            } else {
                r.metrics[idx]
            };
            col.push(v);
        }
    }
    Ok((ants, cons, metric_cols))
}

/// PrefixSpan sequential pattern mining from CSR sequence arrays.
#[pyfunction]
#[pyo3(signature = (indptr, indices, min_count, max_len=None))]
pub fn prefixspan_mine_py<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, usize>,
    indices: PyReadonlyArray1<'py, u32>,
    min_count: usize,
    max_len: Option<usize>,
) -> PyResult<(Vec<usize>, Vec<Vec<u32>>)> {
    let ip = slice1(&indptr, "indptr")?;
    let ix = slice1(&indices, "indices")?;
    let fi = py
        .detach(|| {
            PrefixSpan::new(min_count)
                .max_len(max_len)
                .mine_csr(ip, ix)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
    let supports: Vec<usize> = fi.counts.into_iter().map(|c| c as usize).collect();
    let patterns: Vec<Vec<u32>> = fi
        .offsets
        .windows(2)
        .map(|w| fi.items[w[0] as usize..w[1] as usize].to_vec())
        .collect();
    Ok((supports, patterns))
}

/// EFIM / HUPM high-utility itemset mining.
#[pyfunction]
#[pyo3(signature = (items_list, utils_list, min_utility, max_len=None))]
pub fn hupm_mine_py(
    py: Python<'_>,
    items_list: Vec<Vec<u32>>,
    utils_list: Vec<Vec<f32>>,
    min_utility: f32,
    max_len: Option<usize>,
) -> PyResult<(Vec<f32>, Vec<Vec<u32>>)> {
    let res = py
        .detach(|| {
            let utils_f64: Vec<Vec<f64>> = utils_list
                .into_iter()
                .map(|row| row.into_iter().map(|v| v as f64).collect())
                .collect();
            let txns: Vec<(&[u32], &[f64])> = items_list
                .iter()
                .zip(utils_f64.iter())
                .map(|(it, ut)| (it.as_slice(), ut.as_slice()))
                .collect();
            Efim::new(min_utility as f64)
                .max_len(max_len)
                .mine(&txns)
        })
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;

    let mut utilities = Vec::with_capacity(res.len());
    let mut itemsets = Vec::with_capacity(res.len());
    for (u, s) in res.iter() {
        utilities.push(u as f32);
        itemsets.push(s.to_vec());
    }
    Ok((utilities, itemsets))
}

/// Streaming transaction accumulator returning NumPy arrays directly (zero list boxing).
#[pyclass]
pub struct FPMiner {
    inner: StreamingMiner,
}

#[pymethods]
impl FPMiner {
    #[new]
    #[pyo3(signature = (n_items, max_ram_mb=None, hint_n_transactions=None))]
    pub fn new(
        n_items: usize,
        max_ram_mb: Option<usize>,
        hint_n_transactions: Option<usize>,
    ) -> Self {
        Self {
            inner: StreamingMiner::new(n_items, max_ram_mb, hint_n_transactions),
        }
    }

    pub fn add_chunk(
        &mut self,
        txn_ids: PyReadonlyArray1<'_, i64>,
        item_ids: PyReadonlyArray1<'_, i32>,
    ) -> PyResult<()> {
        let txns = slice1(&txn_ids, "txn_ids")?;
        let items = slice1(&item_ids, "item_ids")?;
        self.inner.add_chunk(txns, items).into_py_result()
    }

    /// Ingest any Arrow PyCapsule stream (`__arrow_c_stream__`) directly into the accumulator.
    #[pyo3(signature = (stream_obj, txn_col, item_col))]
    pub fn add_arrow_stream(
        &mut self,
        stream_obj: &Bound<'_, PyAny>,
        txn_col: &str,
        item_col: &str,
    ) -> PyResult<()> {
        let reader = import_stream(stream_obj)?;
        let schema = reader.schema();
        let txn_idx = schema
            .index_of(txn_col)
            .map_err(|_| PyValueError::new_err(format!("column '{txn_col}' not found")))?;
        let item_idx = schema
            .index_of(item_col)
            .map_err(|_| PyValueError::new_err(format!("column '{item_col}' not found")))?;
        for batch_res in reader {
            let batch = batch_res.map_err(|e| PyValueError::new_err(e.to_string()))?;
            let txns_opt = read_int_column(batch.column(txn_idx))?;
            let items_opt = read_int_column(batch.column(item_idx))?;
            let mut txns = Vec::with_capacity(batch.num_rows());
            let mut items = Vec::with_capacity(batch.num_rows());
            for (t, i) in txns_opt.into_iter().zip(items_opt) {
                if let (Some(tv), Some(iv)) = (t, i) {
                    txns.push(tv);
                    items.push(iv as i32);
                }
            }
            self.inner.add_chunk(&txns, &items).into_py_result()?;
        }
        Ok(())
    }

    #[getter]
    pub fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    #[getter]
    pub fn n_items(&self) -> usize {
        self.inner.n_items()
    }

    #[getter]
    pub fn n_transactions(&self) -> usize {
        self.inner.n_transactions()
    }

    #[getter]
    pub fn max_ram_mb(&self) -> Option<usize> {
        self.inner.max_ram_mb()
    }

    #[pyo3(signature = (min_support, max_len=None))]
    pub fn mine_fpgrowth<'py>(
        &self,
        py: Python<'py>,
        min_support: f64,
        max_len: Option<usize>,
    ) -> PyResult<StreamingOutput<'py>> {
        let fi = py
            .detach(|| self.inner.mine_fpgrowth(min_support, max_len))
            .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
        let n_txn = fi.n_transactions as usize;
        let (c, o, i) = flat_to_py(py, fi);
        Ok((n_txn, c, o, i))
    }

    #[pyo3(signature = (min_support, max_len=None))]
    pub fn mine_eclat<'py>(
        &self,
        py: Python<'py>,
        min_support: f64,
        max_len: Option<usize>,
    ) -> PyResult<StreamingOutput<'py>> {
        let fi = py
            .detach(|| self.inner.mine_eclat(min_support, max_len))
            .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
        let n_txn = fi.n_transactions as usize;
        let (c, o, i) = flat_to_py(py, fi);
        Ok((n_txn, c, o, i))
    }

    #[pyo3(signature = (min_support, max_len=None))]
    pub fn mine_fin<'py>(
        &self,
        py: Python<'py>,
        min_support: f64,
        max_len: Option<usize>,
    ) -> PyResult<StreamingOutput<'py>> {
        let fi = py
            .detach(|| self.inner.mine_fin(min_support, max_len))
            .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
        let n_txn = fi.n_transactions as usize;
        let (c, o, i) = flat_to_py(py, fi);
        Ok((n_txn, c, o, i))
    }

    #[pyo3(signature = (min_support, max_len=None))]
    pub fn mine_negfin<'py>(
        &self,
        py: Python<'py>,
        min_support: f64,
        max_len: Option<usize>,
    ) -> PyResult<StreamingOutput<'py>> {
        let fi = py
            .detach(|| self.inner.mine_negfin(min_support, max_len))
            .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
        let n_txn = fi.n_transactions as usize;
        let (c, o, i) = flat_to_py(py, fi);
        Ok((n_txn, c, o, i))
    }

    #[pyo3(signature = (min_support, max_len=None))]
    pub fn mine_lcm<'py>(
        &self,
        py: Python<'py>,
        min_support: f64,
        max_len: Option<usize>,
    ) -> PyResult<StreamingOutput<'py>> {
        let fi = py
            .detach(|| self.inner.mine_lcm(min_support, max_len))
            .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("missing support") {
                pyo3::exceptions::PyKeyError::new_err(msg)
            } else {
                crate::errors::to_py_err(e)
            }
        })?;
        let n_txn = fi.n_transactions as usize;
        let (c, o, i) = flat_to_py(py, fi);
        Ok((n_txn, c, o, i))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
