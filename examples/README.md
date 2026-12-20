# Examples

Runnable Python scripts demonstrating `rusket`'s mining, recommendation, visualization, and serving workflows.

Run any example from the repository root with `uv run`:

```bash
uv run python examples/01_getting_started.py
```

| # | Script | Topic |
|---|---|---|
| 01 | [`01_getting_started.py`](01_getting_started.py) | Minimal FP-Growth & association rules on a pandas DataFrame |
| 02 | [`02_market_basket_faker.py`](02_market_basket_faker.py) | Synthetic retail market-basket analysis with Faker |
| 03 | [`03_polars_input.py`](03_polars_input.py) | Zero-copy Polars DataFrame input |
| 04 | [`04_sparse_input.py`](04_sparse_input.py) | Memory-efficient sparse pandas input |
| 05 | [`05_large_scale.py`](05_large_scale.py) | 100k-row × 1,000-item mining benchmark with timing & memory |
| 06 | [`06_recommender_hybrid.py`](06_recommender_hybrid.py) | Hybrid ALS + association rules + batch scoring + save/load |
| 07 | [`07_als_pca_visualization.py`](07_als_pca_visualization.py) | ALS embeddings projected with PCA |
| 08 | [`08_spark_guide_translation.py`](08_spark_guide_translation.py) | Translating PySpark ML ALS workflows to `rusket` |
| 09 | [`09_online_retail_basket_analysis.py`](09_online_retail_basket_analysis.py) | UCI Online Retail basket analysis |
| 10 | [`10_online_retail_hupm_profit.py`](10_online_retail_hupm_profit.py) | High-Utility Pattern Mining (EFIM) for profit-weighted bundles |
| 11 | [`11_instacart_recommender.py`](11_instacart_recommender.py) | Instacart (or `--synthetic`) ALS, BPR & PrefixSpan |
| 12 | [`12_faker_recommender.py`](12_faker_recommender.py) | End-to-end Faker collaborative filtering & evaluation |
| 13 | [`13_als_performance_eals.py`](13_als_performance_eals.py) | Exact Cholesky vs element-wise ALS (eALS) speedup comparison |
| 14 | [`14_lancedb_serving.py`](14_lancedb_serving.py) | Exporting ALS item factors and serving via LanceDB |
| 15 | [`15_time_aware_sequences.py`](15_time_aware_sequences.py) | Time-aware sequential recommendations with `SASRec` & `FPMC` |
| 16 | [`16_duckdb_integration.py`](16_duckdb_integration.py) | Direct zero-copy DuckDB ↔ `rusket` integration via Arrow PyCapsule (`mine_duckdb`, `FPMiner`, `from_transactions_csr`, `ALS`/`RP3Beta` → `recommend_table()` → DuckDB JOIN) |
| 17 | [`17_next_item_prediction.py`](17_next_item_prediction.py) | Pure-Rust next-item prediction with `GRU4Rec` (BOS cold start), `NextItemTransition` (distance decay + backoff + end probability), `group_temporal_split`, and `evaluate_next_item` |
| 18 | [`18_sota_covisit_lightfm_sid.py`](18_sota_covisit_lightfm_sid.py) | SOTA v0.3.0 showcase: multi-event time-decayed `CoVisitation`, `LightFM` (WARP + cold-start users), `SemanticIDTokenizer` (PRQ-KMeans), and `FEASE` / `RDLAE` |
| 19 | [`19_onnx_export_and_serving.py`](19_onnx_export_and_serving.py) | Zero-dependency pure-Rust ONNX export (`export_onnx()`) and optional `OnnxSession` serving (`rusket[onnx]`) |

> Some examples require optional packages (`faker`, `polars`, `lancedb`, `plotly`, `onnxruntime`) or download sample datasets on first run.
