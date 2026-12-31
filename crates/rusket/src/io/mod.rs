//! Portable `.rusket` model serialization (`manifest.json` + `tensors.safetensors`).
//!
//! Files produced here are identical between Rust and Python, enabling zero-pickle
//! cross-language model interchange and memory-mapped serving.

use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::recommend::AlsModel;

/// Current `.rusket` container format version.
pub const FORMAT_VERSION: u32 = 1;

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

/// Save a fitted [`AlsModel`] to a portable `.rusket` directory.
pub fn save_als_model(model: &AlsModel, dir: impl AsRef<Path>) -> Result<()> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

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
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| Error::InvalidModel(format!("failed to serialize manifest: {e}")))?;

    #[cfg(target_endian = "little")]
    let (uf_buf, if_buf, ub_buf, ib_buf) = (
        bytemuck::cast_slice::<f32, u8>(&model.user_factors),
        bytemuck::cast_slice::<f32, u8>(&model.item_factors),
        bytemuck::cast_slice::<f32, u8>(&model.user_biases),
        bytemuck::cast_slice::<f32, u8>(&model.item_biases),
    );
    #[cfg(target_endian = "big")]
    let uf_vec: Vec<u8> = model.user_factors.iter().flat_map(|x| x.to_le_bytes()).collect();
    #[cfg(target_endian = "big")]
    let if_vec: Vec<u8> = model.item_factors.iter().flat_map(|x| x.to_le_bytes()).collect();
    #[cfg(target_endian = "big")]
    let ub_vec: Vec<u8> = model.user_biases.iter().flat_map(|x| x.to_le_bytes()).collect();
    #[cfg(target_endian = "big")]
    let ib_vec: Vec<u8> = model.item_biases.iter().flat_map(|x| x.to_le_bytes()).collect();
    #[cfg(target_endian = "big")]
    let (uf_buf, if_buf, ub_buf, ib_buf) = (
        uf_vec.as_slice(),
        if_vec.as_slice(),
        ub_vec.as_slice(),
        ib_vec.as_slice(),
    );
    let (uf_bytes, if_bytes, ub_bytes, ib_bytes) = (uf_buf, if_buf, ub_buf, ib_buf);

    let tensors = vec![
        (
            "user_factors",
            TensorView::new(Dtype::F32, vec![model.n_users, model.factors], uf_bytes)
                .map_err(|e| Error::InvalidModel(e.to_string()))?,
        ),
        (
            "item_factors",
            TensorView::new(Dtype::F32, vec![model.n_items, model.factors], if_bytes)
                .map_err(|e| Error::InvalidModel(e.to_string()))?,
        ),
        (
            "user_biases",
            TensorView::new(Dtype::F32, vec![model.n_users], ub_bytes)
                .map_err(|e| Error::InvalidModel(e.to_string()))?,
        ),
        (
            "item_biases",
            TensorView::new(Dtype::F32, vec![model.n_items], ib_bytes)
                .map_err(|e| Error::InvalidModel(e.to_string()))?,
        ),
    ];
    let bytes = safetensors::serialize(tensors, &None)
        .map_err(|e| Error::InvalidModel(format!("failed to serialize safetensors: {e}")))?;
    let manifest_tmp = dir.join("manifest.json.tmp");
    let tensors_tmp = dir.join("tensors.safetensors.tmp");
    let write_res = (|| -> Result<()> {
        fs::write(&tensors_tmp, bytes)?;
        fs::write(&manifest_tmp, manifest_json)?;
        fs::rename(&tensors_tmp, dir.join("tensors.safetensors"))?;
        fs::rename(&manifest_tmp, dir.join("manifest.json"))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tensors_tmp);
        let _ = fs::remove_file(&manifest_tmp);
    }
    write_res
}

/// Load a fitted [`AlsModel`] from a portable `.rusket` directory.
pub fn load_als_model(dir: impl AsRef<Path>) -> Result<AlsModel> {
    let dir = dir.as_ref();
    let manifest_raw = fs::read_to_string(dir.join("manifest.json"))?;
    let manifest: ModelManifest =
        serde_json::from_str(&manifest_raw).map_err(|e| Error::InvalidModel(format!("invalid manifest.json: {e}")))?;
    if manifest.format_version != FORMAT_VERSION {
        return Err(Error::InvalidModel(format!(
            "unsupported format_version {} (expected {FORMAT_VERSION})",
            manifest.format_version
        )));
    }
    if manifest.model_type != "als" {
        return Err(Error::InvalidModel(format!(
            "expected model_type 'als', got '{}'",
            manifest.model_type
        )));
    }
    let tensor_bytes = fs::read(dir.join("tensors.safetensors"))?;
    let st = SafeTensors::deserialize(&tensor_bytes)
        .map_err(|e| Error::InvalidModel(format!("invalid tensors.safetensors: {e}")))?;

    let read_f32_view = |name: &str, view: safetensors::tensor::TensorView<'_>| -> Result<Vec<f32>> {
        if view.dtype() != Dtype::F32 {
            return Err(Error::InvalidModel(format!(
                "tensor '{name}' must have dtype F32, got {:?}",
                view.dtype()
            )));
        }
        let data = view.data();
        if data.len() % 4 != 0 {
            return Err(Error::InvalidModel(format!(
                "tensor '{name}' byte length {} is not a multiple of 4",
                data.len()
            )));
        }
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    };
    let read_f32 = |name: &str| -> Result<Vec<f32>> {
        let view = st
            .tensor(name)
            .map_err(|e| Error::InvalidModel(format!("missing tensor '{name}': {e}")))?;
        read_f32_view(name, view)
    };

    let user_factors = read_f32("user_factors")?;
    let item_factors = read_f32("item_factors")?;
    let user_biases = match st.tensor("user_biases") {
        Ok(v) => read_f32_view("user_biases", v)?,
        Err(_) => vec![0.0; manifest.n_users],
    };
    let item_biases = match st.tensor("item_biases") {
        Ok(v) => read_f32_view("item_biases", v)?,
        Err(_) => vec![0.0; manifest.n_items],
    };

    let expected_uf = manifest
        .n_users
        .checked_mul(manifest.factors)
        .ok_or_else(|| Error::InvalidModel("user_factors size overflow".into()))?;
    let expected_if = manifest
        .n_items
        .checked_mul(manifest.factors)
        .ok_or_else(|| Error::InvalidModel("item_factors size overflow".into()))?;
    if user_factors.len() != expected_uf {
        return Err(Error::InvalidModel("user_factors shape mismatch".into()));
    }
    if item_factors.len() != expected_if {
        return Err(Error::InvalidModel("item_factors shape mismatch".into()));
    }
    if user_biases.len() != manifest.n_users {
        return Err(Error::InvalidModel("user_biases shape mismatch".into()));
    }
    if item_biases.len() != manifest.n_items {
        return Err(Error::InvalidModel("item_biases shape mismatch".into()));
    }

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
        let tmp = std::env::temp_dir().join("rusket_test_als_io");
        let _ = fs::remove_dir_all(&tmp);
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
