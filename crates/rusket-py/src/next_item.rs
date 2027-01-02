use ahash::AHashSet;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusket::sequential::{NextItemTransition, NextItemTransitionModel};

use crate::common::{
    Arr1F32, Arr2F32, Arr2I64, decode_err, encode_err, invalid_state_err, pack_batch_pairs_i64, pickle_reduce,
};
use crate::errors::IntoPyResult;

// --- Resident NextItemTransition ---

#[pyclass(name = "NextItemTransitionModel", module = "rusket._rusket")]
pub struct PyTransitionModel {
    inner: NextItemTransitionModel,
}

#[pymethods]
impl PyTransitionModel {
    #[pyo3(signature = (
        prefixes,
        k,
        users = None,
        contexts = None,
        profile_keys = None,
        boost_keys = None,
        exclude_seen = false,
        active_items = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn recommend_batch<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        k: usize,
        users: Option<Vec<usize>>,
        contexts: Option<Vec<usize>>,
        profile_keys: Option<Vec<Vec<Option<String>>>>,
        boost_keys: Option<Vec<Vec<Option<String>>>>,
        exclude_seen: bool,
        active_items: Option<Vec<usize>>,
    ) -> PyResult<(Arr2I64<'py>, Arr2F32<'py>)> {
        let active: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
        let rows = py.detach(|| {
            self.inner.recommend_batch(
                &prefixes,
                users.as_deref(),
                contexts.as_deref(),
                profile_keys.as_deref(),
                boost_keys.as_deref(),
                k,
                exclude_seen,
                active.as_ref(),
            )
        });
        pack_batch_pairs_i64(py, rows, k)
    }

    #[pyo3(signature = (prefixes, contexts = None))]
    pub fn predict_end_probabilities<'py>(
        &self,
        py: Python<'py>,
        prefixes: Vec<Vec<usize>>,
        contexts: Option<Vec<usize>>,
    ) -> Arr1F32<'py> {
        let probs: Vec<f32> = py.detach(|| {
            prefixes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let c = contexts.as_deref().and_then(|cs| cs.get(i).copied()).unwrap_or(0);
                    self.inner.predict_end_probability(p, c)
                })
                .collect()
        });
        probs.into_pyarray(py)
    }

    #[pyo3(signature = (active_items = None))]
    pub fn set_active_items(&mut self, active_items: Option<Vec<usize>>) {
        self.inner
            .set_active_items(active_items.map(|v| v.into_iter().collect()));
    }

    pub fn eligible_items(&self) -> Vec<usize> {
        self.inner.eligible_items().to_vec()
    }

    pub fn to_json_str(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| encode_err("NextItemTransitionModel", e))
    }

    #[staticmethod]
    pub fn from_json_str(s: &str) -> PyResult<Self> {
        let inner: NextItemTransitionModel =
            serde_json::from_str(s).map_err(|e| decode_err("NextItemTransitionModel", e))?;
        inner
            .validate()
            .map_err(|e| invalid_state_err("NextItemTransitionModel", e))?;
        Ok(Self { inner })
    }

    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = serde_json::to_vec(&self.inner).map_err(|e| encode_err("NextItemTransitionModel", e))?;
        Ok(PyBytes::new(py, &raw))
    }

    pub fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        *self = Self::_from_bytes(state)?;
        Ok(())
    }

    #[staticmethod]
    pub fn _from_bytes(state: &[u8]) -> PyResult<Self> {
        let inner: NextItemTransitionModel =
            serde_json::from_slice(state).map_err(|e| decode_err("NextItemTransitionModel", e))?;
        inner
            .validate()
            .map_err(|e| invalid_state_err("NextItemTransitionModel", e))?;
        Ok(Self { inner })
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        pickle_reduce::<Self>(py, self.__getstate__(py)?)
    }
}

#[pyfunction]
#[pyo3(signature = (
    sequences,
    n_items,
    window = 4,
    distance_decay = 1.0,
    first_item_weight = 0.0,
    anchor_positions = 3,
    user_weight = 0.50,
    context_weight = 0.20,
    start_weight = 0.05,
    popularity_weight = 0.01,
    min_item_groups = 1,
    min_user_groups = 1,
    recency_half_life = 90.0,
    profile_top_k = 20,
    users = None,
    contexts = None,
    groups = None,
    timestamps = None,
    profile_tiers = None,
    boost_profiles = None,
    active_items = None,
    user_purchase_weight = 0.0,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn transition_fit_model(
    py: Python<'_>,
    sequences: Vec<Vec<usize>>,
    n_items: usize,
    window: usize,
    distance_decay: f32,
    first_item_weight: f32,
    anchor_positions: usize,
    user_weight: f32,
    context_weight: f32,
    start_weight: f32,
    popularity_weight: f32,
    min_item_groups: usize,
    min_user_groups: usize,
    recency_half_life: f64,
    profile_top_k: usize,
    users: Option<Vec<usize>>,
    contexts: Option<Vec<usize>>,
    groups: Option<Vec<usize>>,
    timestamps: Option<Vec<f64>>,
    profile_tiers: Option<Vec<(usize, Vec<Option<String>>)>>,
    boost_profiles: Option<Vec<(f32, usize, Vec<Option<String>>)>>,
    active_items: Option<Vec<usize>>,
    user_purchase_weight: f32,
) -> PyResult<PyTransitionModel> {
    if !user_purchase_weight.is_finite() || user_purchase_weight < 0.0 {
        return Err(PyValueError::new_err("user_purchase_weight must be finite and >= 0"));
    }
    let active: Option<AHashSet<usize>> = active_items.map(|v| v.into_iter().collect());
    let inner = py
        .detach(|| {
            NextItemTransition::new()
                .with_window(window)
                .with_distance_decay(distance_decay)
                .with_first_item_weight(first_item_weight)
                .with_anchor_positions(anchor_positions)
                .with_user_weight(user_weight)
                .with_user_purchase_weight(user_purchase_weight)
                .with_context_weight(context_weight)
                .with_start_weight(start_weight)
                .with_popularity_weight(popularity_weight)
                .with_min_item_groups(min_item_groups)
                .with_min_user_groups(min_user_groups)
                .with_recency_half_life(recency_half_life)
                .with_profile_top_k(profile_top_k)
                .fit(
                    &sequences,
                    n_items,
                    users.as_deref(),
                    contexts.as_deref(),
                    groups.as_deref(),
                    timestamps.as_deref(),
                    profile_tiers.as_deref(),
                    boost_profiles.as_deref(),
                    active.as_ref(),
                )
        })
        .into_py_result()?;
    Ok(PyTransitionModel { inner })
}
