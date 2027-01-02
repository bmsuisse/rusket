use arrow_array::RecordBatchReader;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use rusket::data::Transactions;
use rusket::mining::{
    AssociationRules, Eclat, Efim, Fin, FpGrowth, FrequentItemsets, Lcm, METRIC_NAMES, NegFin, PrefixSpan,
    StreamingMiner,
};

use crate::arrow_ffi::{import_stream, read_int_column};
use crate::errors::{IntoPyResult, slice1, slice2, to_py_err};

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

fn map_mining_err(err: rusket::Error) -> PyErr {
    let msg = err.to_string();
    if msg.contains("missing support") {
        PyKeyError::new_err(msg)
    } else {
        to_py_err(err)
    }
}

fn pack_itemsets<'py>(py: Python<'py>, fi: FrequentItemsets) -> FlatMiningOutput<'py> {
    let offsets: Vec<u32> = fi.offsets.into_iter().map(|o| o as u32).collect();
    (
        fi.counts.into_pyarray(py),
        offsets.into_pyarray(py),
        fi.items.into_pyarray(py),
    )
}

fn pack_streaming<'py>(py: Python<'py>, fi: FrequentItemsets) -> StreamingOutput<'py> {
    let n_txns = fi.n_transactions as usize;
    let (counts, offsets, items) = pack_itemsets(py, fi);
    (n_txns, counts, offsets, items)
}

fn parse_dense_txns(arr: &Bound<'_, PyAny>) -> PyResult<Transactions> {
    let dense: PyReadonlyArray2<'_, u8> = arr.extract()?;
    let [n_rows, n_cols] = [dense.shape()[0], dense.shape()[1]];
    Transactions::from_dense(slice2(&dense, "data")?, n_rows, n_cols).into_py_result()
}

fn parse_csr_txns(
    indptr: &PyReadonlyArray1<'_, i32>,
    indices: &PyReadonlyArray1<'_, i32>,
    n_items: usize,
) -> PyResult<Transactions> {
    Transactions::from_csr(slice1(indptr, "indptr")?, slice1(indices, "indices")?, n_items).into_py_result()
}

fn mine_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    runner: impl FnOnce(&Transactions) -> rusket::Result<FrequentItemsets> + Send,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = parse_dense_txns(data)?;
    let fi = py.detach(|| runner(&txns)).map_err(map_mining_err)?;
    Ok(pack_itemsets(py, fi))
}

fn mine_csr<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    n_items: usize,
    runner: impl FnOnce(&Transactions) -> rusket::Result<FrequentItemsets> + Send,
) -> PyResult<FlatMiningOutput<'py>> {
    let txns = parse_csr_txns(&indptr, &indices, n_items)?;
    let fi = py.detach(|| runner(&txns)).map_err(map_mining_err)?;
    Ok(pack_itemsets(py, fi))
}

#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn fpgrowth_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    mine_dense(py, data, |t| {
        FpGrowth::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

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
    mine_csr(py, indptr, indices, n_items, |t| {
        FpGrowth::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn eclat_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    mine_dense(py, data, |t| Eclat::new().min_count(min_count).max_len(max_len).mine(t))
}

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
    mine_csr(py, indptr, indices, n_items, |t| {
        Eclat::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn fin_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    mine_dense(py, data, |t| Fin::new().min_count(min_count).max_len(max_len).mine(t))
}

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
    mine_csr(py, indptr, indices, n_items, |t| {
        Fin::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn negfin_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    mine_dense(py, data, |t| {
        NegFin::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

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
    mine_csr(py, indptr, indices, n_items, |t| {
        NegFin::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

#[pyfunction]
#[pyo3(signature = (data, min_count, max_len=None))]
pub fn lcm_from_dense<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    min_count: u64,
    max_len: Option<usize>,
) -> PyResult<FlatMiningOutput<'py>> {
    mine_dense(py, data, |t| Lcm::new().min_count(min_count).max_len(max_len).mine(t))
}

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
    mine_csr(py, indptr, indices, n_items, |t| {
        Lcm::new().min_count(min_count).max_len(max_len).mine(t)
    })
}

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
    if itemsets.len() != supports.len() {
        return Err(PyValueError::new_err(format!(
            "itemsets length ({}) != supports length ({})",
            itemsets.len(),
            supports.len()
        )));
    }
    let col_positions: Vec<usize> = return_metrics
        .iter()
        .map(|name| {
            METRIC_NAMES
                .iter()
                .position(|&m| m == name.as_str())
                .ok_or_else(|| PyValueError::new_err(format!("unknown metric '{name}'")))
        })
        .collect::<PyResult<_>>()?;

    let rules = py
        .detach(|| {
            let pairs: Vec<(&[u32], f64)> = itemsets
                .iter()
                .zip(supports.iter())
                .map(|(it, &sup)| (it.as_slice(), sup))
                .collect();
            AssociationRules::new()
                .metric(&metric)
                .min_threshold(min_threshold)
                .support_only(support_only)
                .generate_from_slices(&pairs)
        })
        .map_err(map_mining_err)?;

    let n = rules.rules.len();
    let mut antecedents = Vec::with_capacity(n);
    let mut consequents = Vec::with_capacity(n);
    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); col_positions.len()];
    for rule in rules.rules {
        antecedents.push(rule.antecedent);
        consequents.push(rule.consequent);
        for (dst, &pos) in cols.iter_mut().zip(&col_positions) {
            // Index 2 in METRIC_NAMES is "support"; other metrics are NaN under support_only.
            dst.push(if support_only && pos != 2 {
                f64::NAN
            } else {
                rule.metrics[pos]
            });
        }
    }
    Ok((antecedents, consequents, cols))
}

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
        .detach(|| PrefixSpan::new(min_count).max_len(max_len).mine_csr(ip, ix))
        .map_err(map_mining_err)?;
    let counts: Vec<usize> = fi.counts.into_iter().map(|c| c as usize).collect();
    let patterns: Vec<Vec<u32>> = fi
        .offsets
        .windows(2)
        .map(|w| fi.items[w[0] as usize..w[1] as usize].to_vec())
        .collect();
    Ok((counts, patterns))
}

#[pyfunction]
#[pyo3(signature = (items_list, utils_list, min_utility, max_len=None))]
pub fn hupm_mine_py(
    py: Python<'_>,
    items_list: Vec<Vec<u32>>,
    utils_list: Vec<Vec<f64>>,
    min_utility: f64,
    max_len: Option<usize>,
) -> PyResult<(Vec<f64>, Vec<Vec<u32>>)> {
    if items_list.len() != utils_list.len() {
        return Err(PyValueError::new_err(format!(
            "items_list length ({}) != utils_list length ({})",
            items_list.len(),
            utils_list.len()
        )));
    }
    let found = py
        .detach(|| {
            let rows: Vec<(&[u32], &[f64])> = items_list
                .iter()
                .zip(utils_list.iter())
                .map(|(it, ut)| (it.as_slice(), ut.as_slice()))
                .collect();
            Efim::new(min_utility).max_len(max_len).mine(&rows)
        })
        .map_err(map_mining_err)?;
    let (utilities, itemsets) = found.iter().map(|(u, s)| (u, s.to_vec())).unzip();
    Ok((utilities, itemsets))
}

#[pyclass]
pub struct FPMiner {
    inner: StreamingMiner,
}

#[pymethods]
impl FPMiner {
    #[new]
    #[pyo3(signature = (n_items, max_ram_mb=None, hint_n_transactions=None))]
    pub fn new(n_items: usize, max_ram_mb: Option<usize>, hint_n_transactions: Option<usize>) -> Self {
        Self {
            inner: StreamingMiner::new(n_items, max_ram_mb, hint_n_transactions),
        }
    }

    pub fn add_chunk(
        &mut self,
        txn_ids: PyReadonlyArray1<'_, i64>,
        item_ids: PyReadonlyArray1<'_, i32>,
    ) -> PyResult<()> {
        self.inner
            .add_chunk(slice1(&txn_ids, "txn_ids")?, slice1(&item_ids, "item_ids")?)
            .into_py_result()
    }

    #[pyo3(signature = (stream_obj, txn_col, item_col))]
    pub fn add_arrow_stream(&mut self, stream_obj: &Bound<'_, PyAny>, txn_col: &str, item_col: &str) -> PyResult<()> {
        let reader = import_stream(stream_obj)?;
        let schema = reader.schema();
        let t_col = schema
            .index_of(txn_col)
            .map_err(|_| PyValueError::new_err(format!("column '{txn_col}' not found")))?;
        let i_col = schema
            .index_of(item_col)
            .map_err(|_| PyValueError::new_err(format!("column '{item_col}' not found")))?;
        for batch_res in reader {
            let batch = batch_res.map_err(|e| PyValueError::new_err(e.to_string()))?;
            let raw_t = read_int_column(batch.column(t_col))?;
            let raw_i = read_int_column(batch.column(i_col))?;
            let mut txns = Vec::with_capacity(batch.num_rows());
            let mut items = Vec::with_capacity(batch.num_rows());
            for (t, i) in raw_t.into_iter().zip(raw_i) {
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
            .map_err(map_mining_err)?;
        Ok(pack_streaming(py, fi))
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
            .map_err(map_mining_err)?;
        Ok(pack_streaming(py, fi))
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
            .map_err(map_mining_err)?;
        Ok(pack_streaming(py, fi))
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
            .map_err(map_mining_err)?;
        Ok(pack_streaming(py, fi))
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
            .map_err(map_mining_err)?;
        Ok(pack_streaming(py, fi))
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
