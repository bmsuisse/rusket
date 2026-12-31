# Sequential & Next-Item Prediction

`rusket` provides five pure-Rust sequential recommenders covering everything from explainable Markov baselines to Transformer self-attention, paired with leakage-free temporal splitting (`group_temporal_split`) and position-sliced evaluation (`evaluate_next_item`).

## End-to-End Sequential Workflow

```mermaid
flowchart LR
    Logs["Event Logs\n(group, user, context, item, ts)"] --> Split["group_temporal_split\n(zero boundary leakage)"]
    Split --> Train["Train Sequences"]
    Split --> Val["Validation Sequences"]
    Split --> Test["Test Sequences"]

    Train --> Fit1["GRU4Rec\n(BOS + user/context + warm start)"]
    Train --> Fit2["NextItemTransition\n(Markov + backoff + end prob)"]
    Train --> Fit3["SASRec / BERT4Rec / FPMC"]

    Fit1 --> Eval["evaluate_next_item\n(all, first, first_five, per-context)"]
    Fit2 --> Eval
    Fit3 --> Eval
    Val --> Eval
    Test --> Eval
    Eval --> Export["save('.rusket') or export_onnx()"]
```

---

## Leakage-Free Temporal Splitting

Random row splits leak future events and related revisions across train/test boundaries. `group_temporal_split` enforces strict whole-group temporal boundaries and quarantines any group whose timestamps span `val_from` or `test_from` (as well as any group with missing timestamps).

```python
import pandas as pd
import rusket

events = pd.DataFrame({
    "order_id": ["o1", "o1", "o2", "o2", "o3", "o3", "o4", "o4"],
    "user_id":  ["u1", "u1", "u2", "u2", "u1", "u1", "u3", "u3"],
    "channel":  ["web", "web", "app", "app", "web", "web", "app", "app"],
    "item_id":  ["A", "B", "A", "C", "B", "D", "A", "B"],
    "ts": pd.to_datetime([
        "2026-01-05", "2026-01-06",
        "2026-01-10", "2026-01-11",
        "2026-02-05", "2026-02-06",
        "2026-03-05", "2026-03-06",
    ]),
})

train_df, val_df, test_df, excluded_groups = rusket.group_temporal_split(
    events,
    group_col="order_id",
    timestamp_col="ts",
    val_from=pd.Timestamp("2026-02-01"),
    test_from=pd.Timestamp("2026-03-01"),
)
print(f"Train rows: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}, Excluded: {excluded_groups}")
```

---

## `GRU4Rec` (BOS Cold Start, Typed Events, EOS Head, Multi-Context, INT8)

`GRU4Rec` is a weight-tied 1-layer GRU written in pure Rust with:

- **Position-0 cold start**: a learned `BOS` token lets you predict the very first item from an empty prefix `[]`.
- **Typed / heterogeneous sequence events**: pass `(event_type, value)` tuples (or `event_type_col` in `from_transactions`) with `target_event_type="item"`. Auxiliary events condition the GRU hidden state and receive BPTT gradients without ever entering the target softmax or top-K output.
- **Native EOS stop-probability head**: enabled by default (`predict_end=True`), exposing `predict_end_probability()` and `predict_end_probabilities()` while keeping EOS out of ranked items.
- **Multi-slot header context conditioning**: initializes hidden state $h_0 = \text{user\_emb}[u] + \sum_k \text{context\_emb}_k[c_k]$ with independent per-slot `context_dropout` (`context_cols` / `contexts: Mapping[str, Any]`, fully backward compatible with singular `context_col` / `context`).
- **Sampled softmax**: switches automatically from full softmax to negative sampling when `n_items > sampled_softmax_threshold`.
- **Warm start**: transfers GRU weights, EOS head, and matched target/auxiliary item, user, and named context-slot embedding rows when vocabularies grow.
- **INT8 quantized inference & ONNX export**: call `quantize_int8()` for symmetric per-row INT8 CPU serving or `export_onnx(..., quantize="int8")`.

```python
import rusket

train_seqs = [["A", "B", "C"], ["A", "C", "D"], ["B", "C", "A"], ["A", "B", "D"]]
train_users = ["u1", "u2", "u1", "u3"]
train_ctxs = ["web", "app", "web", "app"]

model = rusket.GRU4Rec(
    factors=32,
    max_seq=16,
    epochs=5,
    batch_size=4,
    learning_rate=0.005,
    unknown_dropout=0.05,
    context_dropout=0.15,
    seed=42,
)
model.fit(train_seqs, users=train_users, contexts=train_ctxs)

# Cold-start prediction at position 0 (empty prefix [])
items, scores = model.recommend_items([], n=3, user="u1", context="web")

# Predict sequence termination probability
p_end = model.predict_end_probability(["A", "B"], user="u1", context="web")

# Warm-start on a newer batch with an expanded item vocabulary
new_seqs = [["A", "B", "E"], ["B", "E", "C"], ["A", "C", "E"]]
updated = rusket.GRU4Rec(factors=32, max_seq=16, epochs=3, seed=42)
updated.fit(new_seqs, warm_start=model)
```

Typed events, multi-slot header contexts, and INT8 quantization:

```python
import rusket

typed_seqs = [
    [("section", "exterior"), ("item", "sku_101"), ("item", "sku_204")],
    [("section", "interior"), ("item", "sku_305"), ("promo", "bundle"), ("item", "sku_309")],
]
typed_ctxs = [
    {"channel": "web", "document_type": "order", "region": "eu"},
    {"channel": "app", "document_type": "quote", "region": "us"},
]

typed_model = rusket.GRU4Rec(factors=16, max_seq=16, epochs=5, seed=42).fit(
    typed_seqs,
    contexts=typed_ctxs,
    target_event_type="item",
)
recs, scores = typed_model.recommend_items(
    [("section", "exterior"), ("item", "sku_101")],
    n=3,
    contexts={"channel": "web", "document_type": "order", "region": "eu"},
)
stop_p = typed_model.predict_end_probability(
    [("section", "exterior"), ("item", "sku_101"), ("item", "sku_204")],
    contexts={"channel": "web", "document_type": "order", "region": "eu"},
)
int8_model = typed_model.quantize_int8()
```

---

## `NextItemTransition` (Multi-Order Markov + Backoff + End Probability)

`NextItemTransition` is a fast, interpretable, pure-Rust transition recommender combining:

- **Distance-decayed Markov transitions** over the last `window` items weighted by $1 / \text{distance}^p$ (`distance_decay`).
- **First-item anchor transitions** (`first_item_weight`, `anchor_positions`) for early-session positions.
- **Hierarchical recency-decayed cold-start backoff** using exponential decay (`recency_half_life`) and optional secondary RRF context boosts.
- **Empirical termination estimator** via `predict_end_probability()`.

```python
import rusket

seqs = [["A", "B", "C"], ["A", "B", "D"], ["A", "C"], ["B", "C", "D"]]
users = ["u1", "u1", "u2", "u3"]
ctxs = ["web", "web", "app", "app"]

trans = rusket.NextItemTransition(
    window=4,
    distance_decay=1.0,
    first_item_weight=0.2,
    anchor_positions=3,
    user_weight=0.5,
    context_weight=0.2,
    start_weight=0.05,
    popularity_weight=0.01,
    recency_half_life=90.0,
    profile_top_k=20,
)
trans.fit(seqs, users=users, contexts=ctxs)

# Recommend next item for an active session
next_items, next_scores = trans.recommend_items(["A", "B"], n=3, user="u1", context="web")

# Predict probability that the session ends after ["A", "B"]
p_end = trans.predict_end_probability(["A", "B"])
```

---

## `SASRec`, `BERT4Rec`, and `FPMC`

For longer histories or higher-order sequence patterns:

| Model | Architecture | Notable Parameters |
| :--- | :--- | :--- |
| **`SASRec`** | Causal self-attention Transformer | `factors`, `n_layers`, `n_heads`, `max_seq`, `time_aware`, `n_negatives`, `gbce_t` |
| **`BERT4Rec`** | Bidirectional masked Transformer | `factors`, `n_layers`, `n_heads`, `max_seq`, `mask_prob`, `n_negatives`, `gbce_t` |
| **`FPMC`** | MF + 1-step Markov chain | `factors`, `learning_rate`, `regularization`, `iterations`, `time_aware` |

```python
import rusket

sasrec = rusket.SASRec(factors=64, n_layers=2, n_heads=2, max_seq=50, iterations=20, gbce_t=0.75)
bert4rec = rusket.BERT4Rec(factors=64, n_layers=2, n_heads=2, max_seq=50, mask_prob=0.2, iterations=20)
fpmc = rusket.FPMC(factors=64, learning_rate=0.05, regularization=0.01, iterations=150)
```

---

## Sliced Next-Item Evaluation (`evaluate_next_item`)

`evaluate_next_item` expands each held-out sequence into every prefix position `0..len(seq)` and reports `hit_at_1`, `hit_at_{k}`, `mrr_at_{k}`, `count`, and `unseen_item` across slices (`all`, `first`, `second`, `third`, `fourth`, `first_five`, and per-context slices when `contexts` are supplied):

```python
metrics = rusket.evaluate_next_item(
    model,
    sequences=[["A", "B", "C"], ["B", "C", "D"]],
    k=3,
    users=["u1", "u2"],
    contexts=["web", "app"],
    exclude_seen=True,
)
print(metrics["all"])
print(metrics["first"])
print(metrics["context_web"])
```
