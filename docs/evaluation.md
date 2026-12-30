# Evaluation, Splitting & Hyperparameter Tuning

`rusket` provides Rust-accelerated ranking metrics, leakage-free data splitters, k-fold cross-validation, and Optuna hyperparameter optimization.

## Evaluation Workflow

```mermaid
flowchart LR
    Data["Interactions / Event Log"] --> Split["Splitter\n(group_temporal_split,\nchronological_split,\nleave_one_out_split,\nuser_stratified_split)"]
    Split --> Train["Train Set"]
    Split --> Test["Validation / Test Set"]
    Train --> Model["Fit Model or\ncross_validate() / optuna_optimize()"]
    Model --> Metrics["evaluate() / evaluate_next_item()\ncoverage_at_k() / novelty_at_k()"]
    Test --> Metrics
```

---

## Ranking Metrics

`rusket.evaluate()` computes top-$K$ ranking metrics in Rust and automatically maps external user/item labels to internal 0-based indices when the model was built via `from_transactions()`:

- **`ndcg`**: Normalized Discounted Cumulative Gain@K
- **`hr`**: Hit Rate@K
- **`precision`**: Precision@K
- **`recall`**: Recall@K

In addition, `rusket.coverage_at_k()` measures catalog coverage and `rusket.novelty_at_k()` measures inverse-popularity self-information.

```python
import pandas as pd
import rusket

df = pd.DataFrame({
    "user": [0, 0, 0, 1, 1, 1, 2, 2, 2],
    "item": [0, 1, 2, 1, 2, 3, 0, 2, 3],
})

train_df, test_df = rusket.train_test_split(df, user_col="user", item_col="item", test_size=0.33, seed=42)
model = rusket.ALS.from_transactions(train_df, user_col="user", item_col="item", factors=8, iterations=5).fit()

scores = rusket.evaluate(model, test_df, k=5, metrics=["ndcg", "hr", "precision", "recall"])
print(scores)
```

> [!IMPORTANT]
> **Duplicate-prediction inflation guard:** `evaluate()` and `evaluate_next_item()` evaluate deduplicated ranked recommendations so that duplicate item IDs in a prediction list cannot inflate Hit Rate, Recall, Precision, NDCG, or MRR.

---

## Next-Item Sliced Evaluation (`evaluate_next_item`)

For sequential recommenders (`GRU4Rec`, `NextItemTransition`, `SASRec`, `BERT4Rec`, `FPMC`), `evaluate_next_item()` evaluates every prefix position `0..len(seq)` and reports `hit_at_1`, `hit_at_{k}`, `mrr_at_{k}`, `count`, and `unseen_item` across slices: `all`, `first`, `second`, `third`, `fourth`, `first_five`, and per-context slices when `contexts` are passed.

```python
seq_model = rusket.GRU4Rec(factors=8, epochs=3, batch_size=2, seed=42).fit(
    [["A", "B", "C"], ["B", "C", "D"], ["A", "C", "D"]],
    users=["u1", "u2", "u1"],
    contexts=["web", "app", "web"],
)
metrics = rusket.evaluate_next_item(
    seq_model,
    sequences=[["A", "B", "C"], ["B", "C", "D"]],
    k=3,
    users=["u1", "u2"],
    contexts=["web", "app"],
    exclude_seen=True,
    active_targets={"A", "B", "C", "D"},
)
print(metrics["all"])
print(metrics["first"])
```

---

## Data Splitting

| Splitter | Best For | Key Parameters |
| :--- | :--- | :--- |
| `train_test_split` | Quick random row split | `user_col`, `item_col`, `test_size`, `seed` |
| `leave_one_out_split` | Classic 1-item-per-user ranking benchmark | `user_col`, `item_col`, `timestamp_col`, `seed` |
| `chronological_split` | Global timestamp cutoff | `timestamp_col`, `test_size` |
| `user_stratified_split` | Per-user proportional holdout | `user_col`, `test_size`, `min_train_items`, `seed` |
| `group_temporal_split` | Strict zero-leakage train/val/test by group & time | `group_col`, `timestamp_col`, `val_from`, `test_from` |

```python
import pandas as pd
import rusket

events_df = pd.DataFrame({
    "order_id": ["o1", "o1", "o2", "o2", "o3", "o3"],
    "item_id": ["A", "B", "B", "C", "A", "C"],
    "ts": pd.to_datetime([
        "2026-01-10", "2026-01-11",
        "2026-02-10", "2026-02-11",
        "2026-03-10", "2026-03-11",
    ]),
})

# Zero-leakage group temporal split (quarantines groups spanning boundaries or with null timestamps)
train_df, val_df, test_df, excluded = rusket.group_temporal_split(
    events_df,
    group_col="order_id",
    timestamp_col="ts",
    val_from=pd.Timestamp("2026-02-01"),
    test_from=pd.Timestamp("2026-03-01"),
)
```

---

## Cross-Validation

`cross_validate` runs k-fold evaluation and returns a `CrossValidationResult` with per-fold metrics and summary statistics:

```python
import pandas as pd
import rusket

interactions_df = pd.DataFrame({
    "user": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
    "item": [0, 1, 2, 1, 2, 3, 0, 2, 3, 0, 1, 3],
})

result = rusket.cross_validate(
    rusket.ALS,
    interactions_df,
    param_grid={"factors": [8, 16], "regularization": [0.01, 0.1], "iterations": [5]},
    user_col="user",
    item_col="item",
    k=3,
    n_folds=3,
    metric="ndcg",
)
print(result.best_params, result.best_score)
```

---

## Optuna Hyperparameter Tuning

Use `optuna_optimize` and `OptunaSearchSpace` to run Bayesian hyperparameter search across any `rusket` recommender:

```python
import rusket

result = rusket.optuna_optimize(
    rusket.ALS,
    interactions_df,
    search_space=[
        rusket.OptunaSearchSpace.int("factors", 4, 16),
        rusket.OptunaSearchSpace.float("regularization", 1e-3, 1.0, log=True),
        rusket.OptunaSearchSpace.float("alpha", 1.0, 60.0),
    ],
    user_col="user",
    item_col="item",
    k=3,
    n_trials=3,
    n_folds=2,
    metric="ndcg",
)
print(result.best_params, result.best_score)
```

For a full walkthrough, see [Notebook 6: Optuna Hyperparameter Tuning](notebooks/6_optuna_tuning.md).
