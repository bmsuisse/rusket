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
    fs::write(dir.join("manifest.json"), manifest_json)?;

    let uf_bytes: &[u8] = bytemuck::cast_slice(&model.user_factors);
    let if_bytes: &[u8] = bytemuck::cast_slice(&model.item_factors);
    let ub_bytes: &[u8] = bytemuck::cast_slice(&model.user_biases);
    let ib_bytes: &[u8] = bytemuck::cast_slice(&model.item_biases);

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
    fs::write(dir.join("tensors.safetensors"), bytes)?;
    Ok(())
}

/// Load a fitted [`AlsModel`] from a portable `.rusket` directory.
pub fn load_als_model(dir: impl AsRef<Path>) -> Result<AlsModel> {
    let dir = dir.as_ref();
    let manifest_raw = fs::read_to_string(dir.join("manifest.json"))?;
    let manifest: ModelManifest = serde_json::from_str(&manifest_raw)
        .map_err(|e| Error::InvalidModel(format!("invalid manifest.json: {e}")))?;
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

    let read_f32 = |name: &str| -> Result<Vec<f32>> {
        let view = st
            .tensor(name)
            .map_err(|e| Error::InvalidModel(format!("missing tensor '{name}': {e}")))?;
        if view.dtype() != Dtype::F32 {
            return Err(Error::InvalidModel(format!(
                "tensor '{name}' must have dtype F32, got {:?}",
                view.dtype()
            )));
        }
        Ok(bytemuck::cast_slice::<u8, f32>(view.data()).to_vec())
    };

    let user_factors = read_f32("user_factors")?;
    let item_factors = read_f32("item_factors")?;
    let user_biases = st
        .tensor("user_biases")
        .ok()
        .map(|v| bytemuck::cast_slice::<u8, f32>(v.data()).to_vec())
        .unwrap_or_else(|| vec![0.0; manifest.n_users]);
    let item_biases = st
        .tensor("item_biases")
        .ok()
        .map(|v| bytemuck::cast_slice::<u8, f32>(v.data()).to_vec())
        .unwrap_or_else(|| vec![0.0; manifest.n_items]);

    if user_factors.len() != manifest.n_users * manifest.factors {
        return Err(Error::InvalidModel("user_factors shape mismatch".into()));
    }
    if item_factors.len() != manifest.n_items * manifest.factors {
        return Err(Error::InvalidModel("item_factors shape mismatch".into()));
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
