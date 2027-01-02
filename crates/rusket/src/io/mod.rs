//! Portable `.rusket` model serialization (`manifest.json` + `tensors.safetensors`).
//!
//! Files produced here are identical between Rust and Python, enabling zero-pickle
//! cross-language model interchange and memory-mapped serving.

pub mod covisit;
pub mod graph_prior;
#[cfg(feature = "sequential")]
pub mod gru4rec;

use std::borrow::Cow;
use std::fs;
use std::path::Path;

use safetensors::SafeTensorError;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::recommend::AlsModel;

pub use covisit::{CoVisitationManifest, load_covisit_model, save_covisit_model};
pub use graph_prior::{SparsePriorManifest, load_sparse_prior, save_sparse_prior};
#[cfg(feature = "sequential")]
pub use gru4rec::{Gru4RecManifest, load_gru4rec_model, save_gru4rec_model};

/// Current `.rusket` container format version.
pub const FORMAT_VERSION: u32 = 1;

const MANIFEST_FILE: &str = "manifest.json";
const TENSORS_FILE: &str = "tensors.safetensors";

/// Metadata stored in `manifest.json` inside a `.rusket` model directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    /// Format version (currently `1`).
    pub format_version: u32,
    /// Producer library version.
    pub producer_version: String,
    /// Canonical model type identifier (e.g. `"als"`, `"svd"`, `"ease"`).
    pub model_type: String,
    /// Number of users.
    pub n_users: usize,
    /// Number of items.
    pub n_items: usize,
    /// Latent factor dimensionality.
    pub factors: usize,
    /// Whether bias terms are stored.
    #[serde(default)]
    pub use_biases: bool,
    /// Scalar global bias.
    #[serde(default)]
    pub global_bias: f32,
}

pub(crate) fn validate_header(format_version: u32, model_type: &str, expected_type: &str) -> Result<()> {
    if format_version != FORMAT_VERSION {
        return Err(Error::InvalidModel(format!(
            "unsupported format_version {format_version} (expected {FORMAT_VERSION})"
        )));
    }
    if model_type != expected_type {
        return Err(Error::InvalidModel(format!(
            "expected model_type '{expected_type}', got '{model_type}'"
        )));
    }
    Ok(())
}

pub(crate) fn write_bundle<M: Serialize>(
    dir: &Path,
    manifest: &M,
    tensors: Vec<(String, TensorView<'_>)>,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let manifest_json = serde_json::to_string_pretty(manifest)
        .map_err(|e| Error::InvalidModel(format!("failed to serialize manifest: {e}")))?;
    let tensor_bytes = safetensors::serialize(tensors, &None)
        .map_err(|e| Error::InvalidModel(format!("failed to serialize safetensors: {e}")))?;
    let manifest_tmp = dir.join("manifest.json.tmp");
    let tensors_tmp = dir.join("tensors.safetensors.tmp");
    let write_res = (|| -> Result<()> {
        fs::write(&tensors_tmp, tensor_bytes)?;
        fs::write(&manifest_tmp, manifest_json)?;
        fs::rename(&tensors_tmp, dir.join(TENSORS_FILE))?;
        fs::rename(&manifest_tmp, dir.join(MANIFEST_FILE))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tensors_tmp);
        let _ = fs::remove_file(&manifest_tmp);
    }
    write_res
}

pub(crate) fn read_manifest_and_tensors<M: DeserializeOwned>(dir: &Path) -> Result<(M, Vec<u8>)> {
    let manifest_raw = fs::read_to_string(dir.join(MANIFEST_FILE))?;
    let manifest: M = serde_json::from_str(&manifest_raw)
        .map_err(|e| Error::InvalidModel(format!("invalid {MANIFEST_FILE}: {e}")))?;
    let tensor_bytes = fs::read(dir.join(TENSORS_FILE))?;
    Ok((manifest, tensor_bytes))
}

pub(crate) fn deserialize_tensors(tensor_bytes: &[u8]) -> Result<SafeTensors<'_>> {
    SafeTensors::deserialize(tensor_bytes).map_err(|e| Error::InvalidModel(format!("invalid {TENSORS_FILE}: {e}")))
}

pub(crate) fn make_view<'a>(dtype: Dtype, shape: Vec<usize>, bytes: &'a [u8]) -> Result<TensorView<'a>> {
    TensorView::new(dtype, shape, bytes).map_err(|e| Error::InvalidModel(e.to_string()))
}

pub(crate) fn encode_f32_le(values: &[f32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(values))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(values.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

pub(crate) fn encode_i64_le(values: &[i64]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(values))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(values.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

pub(crate) fn encode_i32_le(values: &[i32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(values))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(values.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

pub(crate) fn encode_u32_le(values: &[u32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(values))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(values.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

#[cfg(feature = "sequential")]
pub(crate) fn encode_i8(values: &[i8]) -> Cow<'_, [u8]> {
    Cow::Borrowed(bytemuck::cast_slice(values))
}

fn validate_dtype_and_shape(
    name: &str,
    view: &TensorView<'_>,
    dtype: Dtype,
    expected_shape: &[usize],
    elem_bytes: usize,
) -> Result<()> {
    if view.dtype() != dtype {
        return Err(Error::InvalidModel(format!(
            "tensor '{name}' must have dtype {dtype:?}, got {:?}",
            view.dtype()
        )));
    }
    if view.shape() != expected_shape {
        return Err(Error::InvalidModel(format!(
            "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
            view.shape()
        )));
    }
    let expected_len = expected_shape
        .iter()
        .try_fold(elem_bytes, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::InvalidModel(format!("tensor '{name}' byte length overflow")))?;
    if view.data().len() != expected_len {
        return Err(Error::InvalidModel(format!(
            "tensor '{name}' byte length {} != expected {expected_len}",
            view.data().len()
        )));
    }
    Ok(())
}

#[cfg(feature = "sequential")]
pub(crate) fn has_tensor(st: &SafeTensors<'_>, name: &str) -> Result<bool> {
    match st.tensor(name) {
        Ok(_) => Ok(true),
        Err(SafeTensorError::TensorNotFound(_)) => Ok(false),
        Err(e) => Err(Error::InvalidModel(format!("failed to inspect tensor '{name}': {e}"))),
    }
}

fn expect_tensor<'a>(st: &'a SafeTensors<'a>, name: &str) -> Result<TensorView<'a>> {
    st.tensor(name)
        .map_err(|e| Error::InvalidModel(format!("missing tensor '{name}': {e}")))
}

fn decode_f32_view(name: &str, view: &TensorView<'_>, expected_shape: &[usize]) -> Result<Vec<f32>> {
    validate_dtype_and_shape(name, view, Dtype::F32, expected_shape, 4)?;
    Ok(view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

pub(crate) fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = expect_tensor(st, name)?;
    decode_f32_view(name, &view, expected_shape)
}

pub(crate) fn read_optional_f32_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Option<Vec<f32>>> {
    match st.tensor(name) {
        Ok(view) => decode_f32_view(name, &view, expected_shape).map(Some),
        Err(SafeTensorError::TensorNotFound(_)) => Ok(None),
        Err(e) => Err(Error::InvalidModel(format!("failed to read tensor '{name}': {e}"))),
    }
}

pub(crate) fn read_i64_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<i64>> {
    let view = expect_tensor(st, name)?;
    validate_dtype_and_shape(name, &view, Dtype::I64, expected_shape, 8)?;
    Ok(view
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(i64::from_le_bytes)
        .collect())
}

pub(crate) fn read_i32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<i32>> {
    let view = expect_tensor(st, name)?;
    validate_dtype_and_shape(name, &view, Dtype::I32, expected_shape, 4)?;
    Ok(view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect())
}

pub(crate) fn read_u32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<u32>> {
    let view = expect_tensor(st, name)?;
    validate_dtype_and_shape(name, &view, Dtype::U32, expected_shape, 4)?;
    Ok(view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

#[cfg(feature = "sequential")]
pub(crate) fn read_i8_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<i8>> {
    let view = expect_tensor(st, name)?;
    validate_dtype_and_shape(name, &view, Dtype::I8, expected_shape, 1)?;
    Ok(view.data().iter().copied().map(|b| b as i8).collect())
}

#[cfg(feature = "sequential")]
pub(crate) fn ensure_finite_f32(name: &str, values: &[f32]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidModel(format!(
            "tensor '{name}' contains non-finite value"
        )));
    }
    Ok(())
}

/// Save a fitted [`AlsModel`] to a portable `.rusket` directory.
pub fn save_als_model(model: &AlsModel, dir: impl AsRef<Path>) -> Result<()> {
    let manifest = ModelManifest {
        format_version: FORMAT_VERSION,
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_type: "als".to_owned(),
        n_users: model.n_users,
        n_items: model.n_items,
        factors: model.factors,
        use_biases: model.use_biases,
        global_bias: model.global_bias,
    };

    let uf_bytes = encode_f32_le(&model.user_factors);
    let if_bytes = encode_f32_le(&model.item_factors);
    let ub_bytes = encode_f32_le(&model.user_biases);
    let ib_bytes = encode_f32_le(&model.item_biases);

    let tensors = vec![
        (
            "user_factors".to_owned(),
            make_view(Dtype::F32, vec![model.n_users, model.factors], uf_bytes.as_ref())?,
        ),
        (
            "item_factors".to_owned(),
            make_view(Dtype::F32, vec![model.n_items, model.factors], if_bytes.as_ref())?,
        ),
        (
            "user_biases".to_owned(),
            make_view(Dtype::F32, vec![model.n_users], ub_bytes.as_ref())?,
        ),
        (
            "item_biases".to_owned(),
            make_view(Dtype::F32, vec![model.n_items], ib_bytes.as_ref())?,
        ),
    ];
    write_bundle(dir.as_ref(), &manifest, tensors)
}

/// Load a fitted [`AlsModel`] from a portable `.rusket` directory.
pub fn load_als_model(dir: impl AsRef<Path>) -> Result<AlsModel> {
    let (manifest, tensor_bytes) = read_manifest_and_tensors::<ModelManifest>(dir.as_ref())?;
    validate_header(manifest.format_version, &manifest.model_type, "als")?;
    if manifest.factors == 0 {
        return Err(Error::InvalidParameter("ALS manifest factors must be >= 1".into()));
    }
    if !manifest.global_bias.is_finite() {
        return Err(Error::NumericalFailure(
            "ALS manifest global_bias must be finite".into(),
        ));
    }
    let st = deserialize_tensors(&tensor_bytes)?;

    let user_factors = read_f32_tensor(&st, "user_factors", &[manifest.n_users, manifest.factors])?;
    let item_factors = read_f32_tensor(&st, "item_factors", &[manifest.n_items, manifest.factors])?;
    let user_biases = read_optional_f32_tensor(&st, "user_biases", &[manifest.n_users])?
        .unwrap_or_else(|| vec![0.0; manifest.n_users]);
    let item_biases = read_optional_f32_tensor(&st, "item_biases", &[manifest.n_items])?
        .unwrap_or_else(|| vec![0.0; manifest.n_items]);
    ensure_finite_f32("user_factors", &user_factors)?;
    ensure_finite_f32("item_factors", &item_factors)?;
    ensure_finite_f32("user_biases", &user_biases)?;
    ensure_finite_f32("item_biases", &item_biases)?;

    Ok(AlsModel {
        user_factors,
        item_factors,
        n_users: manifest.n_users,
        n_items: manifest.n_items,
        factors: manifest.factors,
        global_bias: manifest.global_bias,
        user_biases,
        item_biases,
        use_biases: manifest.use_biases,
    })
}

#[cfg(test)]
pub(crate) fn temp_model_dir(label: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rusket_test_{label}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CsrMatrix;
    use crate::recommend::Als;

    #[test]
    fn als_safetensors_roundtrip() {
        let csr = CsrMatrix::from_coo(&[0, 0, 1, 2], &[0, 1, 1, 2], &[1.0; 4], 3, 3).unwrap();
        let model = Als::new()
            .factors(4)
            .iterations(5)
            .use_biases(true)
            .seed(7)
            .fit(&csr.as_view())
            .unwrap();
        let tmp = temp_model_dir("als_io");
        save_als_model(&model, &tmp).unwrap();
        let loaded = load_als_model(&tmp).unwrap();
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(model.n_users, loaded.n_users);
        assert_eq!(model.n_items, loaded.n_items);
        assert_eq!(model.factors, loaded.factors);
        assert_eq!(model.user_factors, loaded.user_factors);
        assert_eq!(model.item_factors, loaded.item_factors);
        assert_eq!(model.user_biases, loaded.user_biases);
        assert_eq!(model.item_biases, loaded.item_biases);
        assert_eq!(model.global_bias, loaded.global_bias);
    }
}
