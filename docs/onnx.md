# ONNX Export & Serving

`rusket` ships a **zero-dependency pure-Rust ONNX opset-17 protobuf encoder**. You can export fitted models without installing `onnx`, `torch`, or `onnxruntime`, then serve the resulting `.onnx` file in Python (`OnnxSession`), Rust (`ort`), C++, Go, Triton, or ONNX Runtime Web.

## Export-to-Serving Pipeline

```mermaid
flowchart LR
    Fit["Fitted rusket Model\n(MF, Linear, Graph, FM,\nFPMC, PCA, GRU4Rec, SASRec, BERT4Rec)"] --> Encode["Pure-Rust Protobuf Encoder\n(ONNX opset-17, zero Python deps)"]
    Encode --> Check{"Large weights?"}
    Check -->|No| Single["model.onnx\n(self-contained)"]
    Check -->|Yes| Spill["model.onnx + external_data\n(weights spilled to sidecar file)"]
    Single --> ORT["OnnxSession / onnxruntime\n(CPU, CUDA, CoreML, TensorRT)"]
    Spill --> ORT
    ORT --> Serve["score_users() / recommend() / run()"]
```

---

## Exporting Models

Both the top-level function `rusket.export_onnx(model, path)` and the model method `model.export_onnx(path)` produce standard opset-17 graphs:

```python
import numpy as np
from scipy import sparse as sp
import rusket

# Fit a simple ALS model
mat = sp.csr_matrix(np.array([
    [1, 1, 0, 0],
    [0, 1, 1, 0],
    [1, 0, 1, 1],
], dtype=np.float32))
model = rusket.ALS(factors=8, iterations=5, seed=42).fit(mat)

# Export via functional API or method
rusket.export_onnx(model, "als.onnx")
model.export_onnx("als_copy.onnx")
```

For large dense-graph models (`EASE`, `SANSA`, `RP3Beta`, `ItemKNN`, `CoVisitation`, `GFCF`), `export_onnx` checks the element count against `max_dense_elements` (default `250_000_000`) to prevent accidental out-of-memory spikes:

```python
ease_model = rusket.EASE(regularization=10.0).fit(mat)
rusket.export_onnx(ease_model, "ease.onnx", max_dense_elements=100_000_000)
```

For models whose serialized tensor weights exceed the protobuf size limit, the Rust encoder spills weight initializers into an `external_data` sidecar file automatically while keeping the graph topology in the `.onnx` file.

---

## Supported Model Matrix

| Family | Models | Graph Input / Output Pattern |
| :--- | :--- | :--- |
| **Matrix Factorization** | `ALS`, `eALS`, `BPR`, `SVD`, `NMF`, `LightGCN`, `LightFM` | `user_ids` (`int64[B]`) → full item score matrix (`float32[B, n_items]`) including biases when present |
| **Linear / Graph** | `EASE`, `ELSA`, `SANSA`, `RP3Beta`, `ItemKNN`, `GFCF`, `CoVisitation` | Dense user interaction vector(s) → reconstructed item scores (`ELSA` uses low-rank `(x @ A) @ A^T - x`) |
| **Factorization Machine** | `FM` | Feature matrix → sigmoid CTR probability |
| **Markov-MF Sequential** | `FPMC` | User and previous-item inputs → next-item scores |
| **Dimensionality Reduction** | `PCA`, `IncrementalPCA` | Feature vectors → centered & projected components |
| **Neural Sequential** | `GRU4Rec`, `SASRec`, `BERT4Rec` | Rust-resident neural sequence encoder → next-item logits (`GRU4Rec` adds 2D `context_ids [B, K]` for multi-slot contexts, optional `end_prob [B]` EOS output, and `quantize="int8"`) |

> [!NOTE]
> `GRU4Rec` supports optional symmetric per-row INT8 weight export via `model.export_onnx("gru4rec_int8.onnx", quantize="int8")`, or automatically when exported from a quantized model returned by `model.quantize_int8()`. When `n_context_slots == 1`, `context_ids` stays 1D `[batch]` for backward compatibility; when `n_context_slots > 1`, `context_ids` is 2D `[batch, n_context_slots]`.

> [!NOTE]
> `RP3Beta`, `SANSA`, `ItemKNN`, and `CoVisitation` store sparse CSR weights internally and are materialized to dense `float32` matrices during ONNX export. For very large catalogs, prefer low-rank models (`ALS`, `ELSA`, `LightFM`, `GRU4Rec`, `SASRec`).

---

## Serving with `OnnxSession`

Install the optional runtime dependency when you want to execute exported graphs from Python:

```bash
pip install 'rusket[onnx]'
```

```python
import numpy as np
import rusket

session = rusket.OnnxSession("als.onnx")  # or providers=["CUDAExecutionProvider", "CPUExecutionProvider"]

print("Inputs:", session.input_names)
print("Outputs:", session.output_names)
print("Metadata:", session.metadata)

# Raw score matrix for user indices [0, 2]
scores = session.score_users([0, 2])

# Top-K recommendation with seen-item masking
item_ids, top_scores = session.recommend(
    {"user_ids": np.array([0, 2], dtype=np.int64)},
    k=2,
    exclude_seen=[{0, 1}, {0, 2, 3}],
)
```
