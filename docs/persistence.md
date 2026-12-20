# Model Persistence & MLflow

`rusket` recommends the **portable `.rusket` directory format** for saving and loading trained models. It avoids `pickle` entirely, stores numeric arrays in `safetensors` (with an automatic `numpy.savez` fallback when `safetensors` is not installed), writes human-readable JSON metadata, and preserves Rust-resident model state cleanly.

## Portable `.rusket` Directory Layout

```mermaid
flowchart TD
    Save["model.save('my_model.rusket')"] --> Dir["my_model.rusket/"]
    Dir --> Manifest["manifest.json\n(class, module, scalars, lists, skipped_attrs)"]
    Dir --> Tensors["tensors.safetensors\n(or tensors.npz fallback)"]
    Dir --> RustJSON["rust_model_*.json\n(Rust-resident model state via to_json_str)"]

    Load["rusket.load_model('my_model.rusket')"] --> Dir
    Load --> Restore["_normalize_rust_dtypes()\n+ _restore_lookup_maps()"]
    Restore --> Ready["Ready-to-serve model\n(lossless vocabularies & Rust dtypes)"]
```

---

## Saving & Loading Models

Any path ending in `.rusket` triggers the portable directory format automatically:

```python
import numpy as np
from scipy import sparse as sp
import rusket

mat = sp.csr_matrix(np.array([
    [1, 1, 0, 0],
    [0, 1, 1, 0],
    [1, 0, 1, 1],
], dtype=np.float32))

model = rusket.ALS(factors=8, iterations=5, seed=42).fit(mat)

# Save in portable .rusket format (no pickle!)
model.save("als_model.rusket")

# Load with automatic class resolution and dtype normalization
restored = rusket.load_model("als_model.rusket")
# Or load directly from the class:
restored_als = rusket.ALS.load("als_model.rusket")
```

### What Gets Saved

- **`manifest.json`**: Format version (`__rusket_version__: 2`), exact class/module name, tensor format, JSON-serializable hyperparameters and label lists (`attrs`), references to any Rust JSON artifacts (`rust_models`), and `skipped_attrs`.
- **`tensors.safetensors`** (or **`tensors.npz`**): All contiguous `numpy.ndarray` attributes (e.g., `_user_factors`, `_item_factors`, `_item_weights`, CSR arrays).
- **`rust_model_<attr>.json`**: Any Rust-backed object exposing `to_json_str()` / `from_json_str()` (for example `GRU4Rec`, `NextItemTransition`, `SASRec`, `BERT4Rec`, and `CoVisitation`).

---

## Lossless Integer-ID Vocabulary Round-Trips

When JSON serializes dictionary keys, Python `int` keys become strings (`"42"` instead of `42`). On load, `rusket` runs `_normalize_rust_dtypes(instance)` followed by `instance._restore_lookup_maps()`, which:

1. Coerces known Rust-bound array attributes (`w_indptr`, `w_indices`, `w_data`, `_user_factors`, `_item_factors`, etc.) to their exact contiguous C-order dtypes (`int64`, `int32`, `float32`).
2. Rebuilds lookup dictionaries (`_item_map`, `_user_map`, `_context_map`, etc.) from the preserved label lists (`_rev_item_map`, `_user_labels`, `_context_labels`) so original integer, tuple, or string IDs round-trip losslessly.

---

## Security: Portable Format vs Legacy Pickle

- **`.rusket` directory (recommended)**: Safe against arbitrary code execution — loads only JSON, `safetensors` (or `np.load(..., allow_pickle=False)`), and strictly validates that the target class belongs to the `rusket` package (`module == "rusket"` or `module.startswith("rusket.")`).
- **Legacy `.pkl` files**: Still supported for backward compatibility when `path` does not end with `.rusket`, but only load pickle files from trusted sources.

---

## MLflow Integration

`rusket.mlflow` integrates with MLflow tracking and model registries so you can log parameters, evaluation metrics, and portable model artifacts in one step:

```python
import rusket

# Log a fitted rusket model as an MLflow artifact
# rusket.mlflow.log_model(model, artifact_path="recommender")
# loaded = rusket.mlflow.load_model("runs:/<run_id>/recommender")
```

For full MLOps tracking and CI/CD workflows, see [MLOps & Tracking](mlops.md).
