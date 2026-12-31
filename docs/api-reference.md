# API Reference

> This file is **auto-generated** by `scripts/gen_api_reference.py`.  Do not edit by hand — update the Python docstrings instead.

## Functional API

Convenience module-level functions.  For most use-cases these are the only entry points you need.

### `mine`

Mine frequent itemsets using the specified algorithm.

This module-level function relies on the Object-Oriented APIs.

```python
from rusket.miners.mine import mine

mine(df: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, method: 'str' = 'fpgrowth', verbose: 'int' = 0, column_names: 'list[str] | None' = None) -> 'pd.DataFrame'
```

---

### `fpgrowth`

Find frequent itemsets using the optimal algorithm (Eclat or FP-growth).

This module-level function relies on the Object-Oriented APIs.

```python
from rusket.miners.fpgrowth import fpgrowth

fpgrowth(df: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, method: 'str' = 'fpgrowth', verbose: 'int' = 0, column_names: 'list[str] | None' = None) -> 'pd.DataFrame'
```

---

### `eclat`

Find frequent itemsets using the Eclat algorithm.

This module-level function relies on the Object-Oriented APIs.

```python
from rusket.miners.eclat import eclat

eclat(df: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, column_names: 'list[str] | None' = None) -> 'pd.DataFrame'
```

---

### `association_rules`

```python
from rusket.miners.association_rules import association_rules

association_rules(df: 'pd.DataFrame | Any', num_itemsets: 'int | None' = None, df_orig: 'pd.DataFrame | None' = None, null_values: 'bool' = False, metric: 'str' = 'confidence', min_threshold: 'float' = 0.8, support_only: 'bool' = False, return_metrics: 'list[str]' = ['antecedent support', 'consequent support', 'support', 'confidence', 'lift', 'representativity', 'leverage', 'conviction', 'zhangs_metric', 'jaccard', 'certainty', 'kulczynski']) -> 'pd.DataFrame'
```

---

### `prefixspan`

Mine sequential patterns using the PrefixSpan algorithm.

This function discovers frequent sequences of items across multiple users/sessions.
Currently, this assumes sequences where each event consists of a single item
(e.g., a sequence of page views or a sequence of individual products bought over time).

```python
from rusket.miners.prefixspan import prefixspan

prefixspan(sequences: 'list[list[int]]', min_support: 'int | float', max_len: 'int | None' = None) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| sequences | list of list of int | A list of sequences, where each sequence is a list of integers representing items. Example: `[[1, 2, 3], [1, 3], [2, 3]]`. |
| min_support | int \| float | The minimum absolute support (number of sequences a pattern must appear in), or float percent. |
| max_len | int, optional | The maximum length of the sequential patterns to mine. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | A DataFrame containing 'support' and 'sequence' columns. |

---

### `hupm`

Mine high-utility itemsets.

This function discovers combinations of items that generate a high total utility
(e.g., profit) across all transactions, even if they aren't the most frequent.

```python
from rusket.miners.hupm import hupm

hupm(transactions: 'list[list[int]]', utilities: 'list[list[float]]', min_utility: 'float', max_len: 'int | None' = None) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| transactions | list of list of int | A list of transactions, where each transaction is a list of item IDs. |
| utilities | list of list of float | A list of identical structure to `transactions`, but containing the numeric utility (e.g., profit) of that item in that specific transaction. |
| min_utility | float | The minimum total utility required to consider a pattern "high-utility". |
| max_len | int, optional | The maximum length of the itemsets to mine. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | A DataFrame containing 'utility' and 'itemset' columns. |

---

### `sequences_from_event_log`

Convert an event log DataFrame into the sequence format required by PrefixSpan.

Accepts Pandas, Polars, or PySpark DataFrames. Data is grouped by `user_col`,
ordered by `time_col`, and `item_col` values are collected into sequences.

```python
from rusket.miners.prefixspan import sequences_from_event_log

sequences_from_event_log(df: 'Any', user_col: 'str', time_col: 'str', item_col: 'str') -> 'tuple[list[list[int]], dict[int, Any]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame \| pl.DataFrame \| pyspark.sql.DataFrame | Event log containing users, timestamps, and items. |
| user_col | str | Column name identifying the sequence (e.g., user_id or session_id). |
| time_col | str | Column name for ordering events. |
| item_col | str | Column name for the items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple of (indptr, indices, item_mapping) |  | - indptr: CSR-style index pointer list. - indices: Flattened item index list. - item_mapping: A dictionary mapping the integer IDs back to the original item labels. |

---

### `mine_hupm`

Mine high-utility itemsets from a long-format DataFrame.

Converts a Pandas or Polars DataFrame into the required list-of-lists format
and runs the High-Utility Pattern Mining (HUPM) algorithm.

```python
from rusket.miners.hupm import mine_hupm

mine_hupm(data: 'Any', transaction_col: 'str', item_col: 'str', utility_col: 'str', min_utility: 'float', max_len: 'int | None' = None) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| data | pd.DataFrame or pl.DataFrame | A long-format DataFrame where each row represents an item in a transaction. |
| transaction_col | str | Column name identifying the transaction ID. |
| item_col | str | Column name identifying the item ID (must be numeric integers). |
| utility_col | str | Column name identifying the numeric utility (e.g. price, profit) of the item. |
| min_utility | float | The minimum total utility required to consider a pattern "high-utility". |
| max_len | int, optional | Maximum length of the itemsets to mine. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | A DataFrame containing 'utility' and 'itemset' columns. |

---

### `mine_duckdb`

Stream directly from a DuckDB query via Arrow PyCapsule / RecordBatches.

This is extremely memory efficient, bypassing Pandas entirely.

```python
from rusket.miners.streaming import mine_duckdb

mine_duckdb(con: 'Any', query: 'str', n_items: 'int', txn_col: 'str', item_col: 'str', min_support: 'float' = 0.5, max_len: 'int | None' = None, chunk_size: 'int' = 1000000, method: "typing.Literal['fpgrowth', 'eclat', 'fin', 'negfin', 'lcm']" = 'fpgrowth', use_colnames: 'bool' = True, column_names: 'list[str] | None' = None) -> 'pd.DataFrame'
```

---

### `mine_spark`

Stream natively from a PySpark DataFrame on Databricks via Arrow.

Uses ``toArrow()`` when available and falls back to batched
``toLocalIterator()`` chunks.

```python
from rusket.miners.streaming import mine_spark

mine_spark(spark_df: 'Any', n_items: 'int', txn_col: 'str', item_col: 'str', min_support: 'float' = 0.5, max_len: 'int | None' = None, batch_size: 'int' = 100000) -> 'pd.DataFrame'
```

---

### `from_ratings`

Convert long-format user/item/rating data to a matrix.

When ``rating_col`` is ``None``, behaves like :func:`from_transactions`
and returns a boolean one-hot matrix. When ``rating_col`` is specified,
returns a float32 user-by-item matrix populated with the rating values
(summing duplicate user-item entries).

```python
from rusket.miners.transactions import from_ratings

from_ratings(data: 'DataFrame | Sequence[Sequence[str | int]] | Any', user_col: 'str | None' = None, item_col: 'str | None' = None, rating_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'Any'
```

---

### `from_transactions`

Convert long-format transactional data to a one-hot boolean matrix.

The return type mirrors the input type:

- **Polars** ``DataFrame`` → **Polars** ``DataFrame``
- **Pandas** ``DataFrame`` → **Pandas** ``DataFrame``
- **Spark** ``DataFrame``  → **Spark**  ``DataFrame``
- ``list[list[...]]``      → **Pandas** ``DataFrame``

```python
from rusket.miners.transactions import from_transactions

from_transactions(data: 'DataFrame | Sequence[Sequence[str | int]] | Any', transaction_col: 'str | None' = None, item_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| data |  | One of:  - **Pandas / Polars / Spark DataFrame** with (at least) two columns: one for the transaction identifier and one for the item. - **List of lists** where each inner list contains the items of a single transaction, e.g. ``[["bread", "milk"], ["bread", "eggs"]]``. |
| transaction_col |  | Name of the column that identifies transactions.  If ``None`` the first column is used.  Ignored for list-of-lists input. |
| item_col |  | Name of the column that contains item values.  If ``None`` the second column is used.  Ignored for list-of-lists input. |
| min_item_count |  | Minimum number of times an item must appear to be included in the resulting one-hot-encoded matrix. Default is 1. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| DataFrame |  | A boolean DataFrame (same type as input) ready for :func:`rusket.fpgrowth` or :func:`rusket.eclat`. Column names correspond to the unique items. |

**Examples**

```python
>>> import rusket
>>> import pandas as pd
>>> df = pd.DataFrame({
...     "order_id": [1, 1, 1, 2, 2, 3],
...     "item": [3, 4, 5, 3, 5, 8],
... })
>>> ohe = rusket.from_transactions(df)
>>> freq = rusket.fpgrowth(ohe, min_support=0.5, use_colnames=True)
```

---

### `from_transactions_csr`

Convert long-format transactional data to a CSR matrix + column names.

Unlike :func:`from_transactions`, this returns a raw
``scipy.sparse.csr_matrix`` that can be passed directly to
:func:`rusket.fpgrowth` or :func:`rusket.eclat` — **no pandas overhead**.

For billion-row datasets, this processes data in chunks of ``chunk_size``
rows, keeping peak memory to one chunk + the running CSR.

```python
from rusket.miners.transactions import from_transactions_csr

from_transactions_csr(data: 'DataFrame | str | Any', transaction_col: 'str | None' = None, item_col: 'str | None' = None, chunk_size: 'int' = 10000000) -> 'tuple[Any, list[str]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| data |  | One of:  - **Pandas DataFrame** with (at least) two columns. - **Polars DataFrame** or **Spark DataFrame** (converted internally). - **File path** (str / Path) to a Parquet file — read in chunks. |
| transaction_col |  | Name of the transaction-id column. Defaults to the first column. |
| item_col |  | Name of the item column. Defaults to the second column. |
| chunk_size |  | Number of rows per chunk. Lower values use less memory. Default: 10 million rows. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[scipy.sparse.csr_matrix, list[str]] |  | A CSR matrix and the list of column (item) names.  Pass directly::  csr, names = from_transactions_csr(df) freq = fpgrowth(csr, min_support=0.001, use_colnames=True, column_names=names) |

**Examples**

```python
>>> import rusket
>>> csr, names = rusket.from_transactions_csr("orders.parquet")
>>> freq = rusket.fpgrowth(csr, min_support=0.001,
...                        use_colnames=True, column_names=names)
```

---

### `from_pandas`

Shorthand for ``from_transactions(df, transaction_col, item_col)``.

```python
from rusket.miners.transactions import from_pandas

from_pandas(df: 'pd.DataFrame', transaction_col: 'str | None' = None, item_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'pd.DataFrame'
```

---

### `from_polars`

Shorthand for ``from_transactions(df, transaction_col, item_col)``.

```python
from rusket.miners.transactions import from_polars

from_polars(df: 'pl.DataFrame', transaction_col: 'str | None' = None, item_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'pl.DataFrame'
```

---

### `from_spark`

Shorthand for ``from_transactions(df, transaction_col, item_col)``.

```python
from rusket.miners.transactions import from_spark

from_spark(df: 'SparkDataFrame', transaction_col: 'str | None' = None, item_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'SparkDataFrame'
```

---

### `from_arrow`

Convert a PyArrow Table in long format to a one-hot boolean PyArrow Table.

This is a zero-copy-friendly shorthand for ``from_transactions(table, ...)``.  The
input table must have at least two columns: one for the transaction identifier and
one for the item.  The returned table has boolean columns (one per unique item).

```python
from rusket.miners.transactions import from_arrow

from_arrow(table: 'pa.Table', transaction_col: 'str | None' = None, item_col: 'str | None' = None, min_item_count: 'int' = 1, verbose: 'int' = 0) -> 'pa.Table'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| table |  | A ``pyarrow.Table`` with at least two columns (transaction id + item). |
| transaction_col |  | Name of the transaction-id column. Defaults to the first column. |
| item_col |  | Name of the item column. Defaults to the second column. |
| min_item_count |  | Minimum occurrences for an item to be included. Default is 1. |
| verbose |  | Verbosity level. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyarrow.Table |  | A boolean Table ready for :func:`rusket.fpgrowth` / :func:`rusket.eclat`. |

---

### `evaluate`

Evaluate a trained recommendation model on a test set.

Compute metrics like NDCG@k, Hit Rate@k, Precision@k, and Recall@k using
fast natively-backed Rust evaluation loops.

When a model has ``_user_labels`` / ``_item_labels`` (set by
``from_transactions()``), the test IDs are automatically mapped to
internal 0-based indices so that ``recommend_items()`` receives valid
indices and the recommended item indices can be compared with the
ground truth.

```python
from rusket.evaluation.metrics import evaluate

evaluate(model: 'Any', test_interactions: 'Any', k: 'int' = 10, metrics: 'list[MetricName] | None' = None) -> 'dict[str, float]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | Any | A trained recommendation model supporting ``recommend_items(user_id, k, exclude_seen)``. |
| test_interactions | np.ndarray or pd.DataFrame | Ground truth test interactions. Must either have columns "user" and "item", or be a 2D array format. |
| k | int, default=10 | The cutoff rank for evaluation. |
| metrics | list of str, optional | Metrics to compute. Default: ["ndcg", "hr", "precision", "recall"]. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| dict[str, float] |  | Dictionary of averaged metric values. |

---

### `evaluate_next_item`

Evaluate a next-item predictor across all prefix positions with sliced metrics.

Computes ``hit_at_1``, ``hit_at_{k}``, ``mrr_at_{k}``, ``count``, and
``unseen_item`` for slices: ``all``, ``first``, ``first_five``,
``second`` / ``third`` / ``fourth``, and per-context slices when
``contexts`` is supplied.

```python
from rusket.evaluation.metrics import evaluate_next_item

evaluate_next_item(model: 'Any', sequences: 'Any', k: 'int' = 5, *, users: 'Any' = None, contexts: 'Any' = None, profiles: 'Any' = None, boosts: 'Any' = None, exclude_seen: 'bool' = False, max_positions: 'int | None' = None, active_targets: 'set[Any] | None' = None) -> 'dict[str, dict[str, int | float]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | GRU4Rec \| NextItemTransition \| Any | Fitted sequential model exposing ``recommend_batch(...)``. |
| sequences | sequence of sequences | Held-out item sequences. |
| k | int, default=5 | Cutoff rank for Hit@k and MRR@k. |
| users, contexts, profiles, boosts | sequence, optional | Per-sequence optional conditioning inputs forwarded to ``recommend_batch``. |
| exclude_seen | bool, default=False | Whether to exclude prefix items from predictions. |
| max_positions | int, optional | If provided, only evaluates positions ``0..min(len(seq), max_positions)``. |
| active_targets | set, optional | If provided, only evaluates targets belonging to this active catalog set. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| dict[str, dict[str, int \| float]] |  | Mapping from slice name to metric dictionary. |

---

### `coverage_at_k`

Compute the catalog coverage at k.

Coverage is the proportion of the total item catalog that is recommended
to at least one user in the top-k list.

```python
from rusket.evaluation.metrics import coverage_at_k

coverage_at_k(all_pred: 'list[list[int]]', n_unique_items: 'int') -> 'float'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| all_pred | list of list of int | The top-k recommended item indices for each user. |
| n_unique_items | int | The total number of unique items in the catalog. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| float |  | The coverage at k (between 0.0 and 1.0). |

---

### `novelty_at_k`

Compute the mean novelty at k.

Novelty is calculated as the mean self-information of the recommended items.
Items that are rarely interacted with in the training set have higher self-information
(-log2(p)), indicating higher novelty.

```python
from rusket.evaluation.metrics import novelty_at_k

novelty_at_k(all_pred: 'list[list[int]]', item_popularity: 'dict[int, int]', total_users: 'int') -> 'float'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| all_pred | list of list of int | The top-k recommended item indices for each user. |
| item_popularity | dict[int, int] | A mapping from item index to its frequency in the training set. |
| total_users | int | The total number of users in the training set (used to compute item probability p). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| float |  | The mean novelty of the recommendations. |

---

### `train_test_split`

Split interactions into random train and test sets.

```python
from rusket.evaluation.splitting import train_test_split

train_test_split(df: 'pd.DataFrame', user_col: 'str', item_col: 'str', test_size: 'float' = 0.2, seed: 'int' = 42, random_state: 'int | None' = None) -> 'tuple[pd.DataFrame, pd.DataFrame]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame | The interaction dataframe. |
| user_col | str | Name of the user column. |
| item_col | str | Name of the item column. |
| test_size | float, default=0.2 | Percentage of data to put in the test set (must satisfy ``0 < test_size < 1``). |
| seed | int, default=42 | Random seed passed to the Rust backend. |
| random_state | int, optional | Deprecated alias for ``seed``. If provided, overrides ``seed``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[pd.DataFrame, pd.DataFrame] |  | train_df, test_df |

---

### `leave_one_out_split`

Leave exactly one interaction per user for the test set.

If a timestamp column is provided, the latest interaction is left out.
If no timestamp is provided, a random interaction is chosen.

```python
from rusket.evaluation.splitting import leave_one_out_split

leave_one_out_split(df: 'pd.DataFrame', user_col: 'str', item_col: 'str', timestamp_col: 'str | None' = None, seed: 'int' = 42) -> 'tuple[pd.DataFrame, pd.DataFrame]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame | The interaction dataframe. |
| user_col | str | Name of the user column (must be numeric encoded to i32 ideally, or pandas int). |
| item_col | str | Name of the item column. |
| timestamp_col | str, optional | Name of the timestamp or ordering column. |
| seed | int, default=42 | Random seed passed to the Rust backend when ``timestamp_col`` is None. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[pd.DataFrame, pd.DataFrame] |  | train_df, test_df |

---

### `chronological_split`

Split interactions chronologically.

Sorts the dataframe by timestamp and assigns the first ``1 - test_size``
fraction to the training set and the remainder to the test set.

```python
from rusket.evaluation.splitting import chronological_split

chronological_split(df: 'pd.DataFrame', timestamp_col: 'str', test_size: 'float' = 0.2) -> 'tuple[pd.DataFrame, pd.DataFrame]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame | The interaction dataframe. |
| timestamp_col | str | Name of the timestamp column. |
| test_size | float, default=0.2 | The proportion of the dataset to include in the test split. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[pd.DataFrame, pd.DataFrame] |  | train_df, test_df |

---

### `user_stratified_split`

Split interactions stratifying by user.

Assigns a fraction of each user's interactions to the test set, ensuring
that at least ``min_train_items`` remain in the train set. Users with fewer
than ``min_train_items`` interactions will have all their interactions
in the training set.

```python
from rusket.evaluation.splitting import user_stratified_split

user_stratified_split(df: 'pd.DataFrame', user_col: 'str', test_size: 'float' = 0.2, min_train_items: 'int' = 1, random_state: 'int | None' = None) -> 'tuple[pd.DataFrame, pd.DataFrame]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame | The interaction dataframe. |
| user_col | str | Name of the user column. |
| test_size | float, default=0.2 | The proportion of each user's interactions to include in the test split. |
| min_train_items | int, default=1 | Minimum number of interactions a user must have in the training set. |
| random_state | int or None, default=None | Controls the shuffling applied before the split. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[pd.DataFrame, pd.DataFrame] |  | train_df, test_df |

---

### `group_temporal_split`

Temporal whole-group train / validation / test split with zero leakage.

Groups whose timestamps span ``val_from`` or ``test_from`` are excluded so
that no linked documents/sessions leak across split boundaries.

```python
from rusket.evaluation.splitting import group_temporal_split

group_temporal_split(df: 'Any', group_col: 'str', timestamp_col: 'str', val_from: 'Any', test_from: 'Any') -> 'tuple[Any, Any, Any, int]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df | pd.DataFrame \| pl.DataFrame \| DuckDBPyRelation | Input event/document table. |
| group_col | str | Column identifying linked groups (e.g. order/revision family). |
| timestamp_col | str | Timestamp column comparable to ``val_from`` and ``test_from``. |
| val_from | comparable | Strict lower bound of the validation window. |
| test_from | comparable | Strict lower bound of the test window (must satisfy ``val_from < test_from``). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int] |  | ``(train_df, val_df, test_df, excluded_groups)``. |

---

### `cross_validate`

K-fold grid-search cross-validation for implicit recommenders.

Searches over every combination in *param_grid*, evaluating each one
with *n_folds*-fold cross-validation.  The configuration that
maximises the *metric* (averaged over folds) is returned as the best.

For **ALS** and **eALS** models the entire train→recommend→evaluate
loop runs natively in Rust with rayon parallelism across parameter
configurations — typically an order-of-magnitude faster than the
Python path used for other model classes.

```python
from rusket.evaluation.model_selection import cross_validate

cross_validate(model_class: 'type', df: 'pd.DataFrame', user_col: 'str', item_col: 'str', rating_col: 'str | None' = None, param_grid: 'dict[str, list[Any]] | None' = None, n_folds: 'int' = 3, k: 'int' = 10, metric: 'str' = 'precision', metrics: 'list[str] | None' = None, callbacks: 'list[Any] | None' = None, refit_best: 'bool' = False, verbose: 'bool' = True, seed: 'int' = 42) -> 'CrossValidationResult'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model_class | type | The recommender class (e.g. ``ALS``, ``eALS``, ``BPR``). |
| df | pd.DataFrame | The full interaction dataframe. |
| user_col | str | Name of the user column. |
| item_col | str | Name of the item column. |
| rating_col | str or None, default=None | Name of the rating/confidence column (pass ``None`` for binary). |
| param_grid | dict[str, list[Any]] or None | Hyperparameter grid.  Keys are constructor kwargs, values are lists of values to try.  Example::  {"factors": [32, 64], "alpha": [10, 40], "regularization": [0.01, 0.1]}  If ``None`` or empty, a single run with the class defaults is performed (useful for getting baseline metrics). |
| n_folds | int, default=3 | Number of cross-validation folds. |
| k | int, default=10 | Cutoff for ranking metrics (precision@k, ndcg@k, …). |
| metric | str, default="precision" | Primary metric to maximise.  One of ``"precision"``, ``"recall"``, ``"ndcg"``, ``"hr"``. |
| metrics | list[str] or None | All metrics to compute per fold.  Defaults to ``["precision", "recall", "ndcg", "hr"]``. |
| callbacks | list[PruningCallback] or None | List of callbacks to run during training. Useful for early stopping (e.g., pruning trials in Optuna). |
| refit_best | bool, default=False | If ``True``, retrain the best configuration on the entire dataset and store it in :attr:`CrossValidationResult.best_model`. |
| verbose | bool, default=True | Print progress to stdout. |
| seed | int, default=42 | Random seed for shuffling the folds. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| CrossValidationResult |  | Object containing best params, best score, full per-config results, and optionally a refitted model. |

**Examples**

```python
>>> import rusket
>>> result = rusket.cross_validate(
...     rusket.ALS,
...     df,
...     user_col="user_id",
...     item_col="item_id",
...     param_grid={"factors": [32, 64], "alpha": [10, 40]},
...     n_folds=3,
...     metric="precision",
... )
>>> print(result.best_params)
>>> print(result.best_score)
```

---

### `CrossValidationResult`

Result of a cross-validation hyperparameter search.

```python
from rusket.evaluation.model_selection import CrossValidationResult

CrossValidationResult(best_params: 'dict[str, Any]' = <factory>, best_score: 'float' = 0.0, results: 'list[dict[str, Any]]' = <factory>, best_model: 'Any | None' = None) -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| best_params | dict[str, Any] | Hyperparameter configuration that maximised the target metric. |
| best_score | float | Mean score of the best configuration across folds. |
| results | list[dict[str, Any]] | Full results for every parameter configuration. Each dict contains ``"params"``, ``"mean_<metric>"``, ``"std_<metric>"`` for all computed metrics, and ``"fold_scores"`` with per-fold detail. |
| best_model | Any \| None | If ``refit_best=True`` was passed to :func:`cross_validate`, this holds the model retrained on the **full** dataset with the best parameters.  Otherwise ``None``. |

---

### `optuna_optimize`

Bayesian hyperparameter optimisation using `Optuna <https://optuna.org>`_.

Uses Optuna's TPE (Tree-structured Parzen Estimator) sampler to
intelligently explore the hyperparameter space.  For **ALS** / **eALS**
models, each trial runs the Rust-native cross-validation backend,
making each evaluation extremely fast.

```python
from rusket.evaluation.optuna import optuna_optimize

optuna_optimize(model_class: 'type[Any]', df: 'pd.DataFrame', user_col: 'str', item_col: 'str', rating_col: 'str | None' = None, search_space: 'list[OptunaSearchSpace] | None' = None, n_trials: 'int' = 50, n_folds: 'int' = 3, k: 'int' = 10, metric: 'str' = 'precision', refit_best: 'bool' = False, verbose: 'bool' = True, seed: 'int' = 42, study: 'Any' = None, mlflow_tracking: 'bool' = False, enable_pruning: 'bool' = False, callbacks: 'list[Any] | None' = None, **study_kwargs: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model_class | type | The recommender class (e.g. ``ALS``, ``eALS``, ``BPR``). |
| df | pd.DataFrame | The full interaction dataframe. |
| user_col | str | Name of the user column. |
| item_col | str | Name of the item column. |
| rating_col | str or None, default=None | Name of the rating/confidence column (pass ``None`` for binary). |
| search_space | list[OptunaSearchSpace] or None | The search space.  If ``None``, a sensible default for ALS is used::  [ OptunaSearchSpace.int("factors", 16, 256, log=True), OptunaSearchSpace.float("alpha", 1.0, 100.0, log=True), OptunaSearchSpace.float("regularization", 1e-4, 1.0, log=True), OptunaSearchSpace.int("iterations", 5, 50), OptunaSearchSpace.categorical("use_eals", [True, False]), OptunaSearchSpace.categorical("popularity_weighting", ["none", "sqrt", "log", "linear"]), OptunaSearchSpace.categorical("use_biases", [True, False]), OptunaSearchSpace.int("anderson_m", 0, 5), ] |
| n_trials | int, default=50 | Number of Optuna trials. |
| n_folds | int, default=3 | Number of cross-validation folds. |
| k | int, default=10 | Cutoff for ranking metrics. |
| metric | str, default="precision" | Primary metric to maximise. |
| refit_best | bool, default=False | If ``True``, retrain the best configuration on the full dataset. |
| verbose | bool, default=True | Print progress. |
| seed | int, default=42 | Random seed. |
| study | optuna.Study or None | An existing Optuna study to resume.  If ``None``, a new one is created. |
| mlflow_tracking | bool, default=False | If ``True``, log every trial's parameters and metrics to MLflow using ``optuna_integration.MLflowCallback``.  Requires the ``mlflow`` and ``optuna-integration`` packages. |
| enable_pruning | bool, default=False | If ``True``, raises `optuna.TrialPruned` if intermediate evaluation score is deemed unpromising, saving evaluation time. |
| callbacks | list[Any] or None | Extra Optuna callbacks passed to ``study.optimize()``. |
| **study_kwargs |  | Extra kwargs passed to ``optuna.create_study()`` (e.g. ``sampler``). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| CrossValidationResult |  | Same result type as :func:`cross_validate`. |

**Examples**

```python
>>> import rusket
>>> result = rusket.optuna_optimize(
...     rusket.ALS,
...     df,
...     user_col="user_id",
...     item_col="item_id",
...     n_trials=30,
...     metric="ndcg",
... )
>>> print(result.best_params)
>>> print(result.best_score)

With MLflow tracking::

    result = rusket.optuna_optimize(
        rusket.ALS, df,
        user_col="user_id", item_col="item_id",
        n_trials=50, mlflow_tracking=True,
    )
```

---

### `OptunaSearchSpace`

Defines the search space for a single hyperparameter.

Use the class methods to create search space entries::

    OptunaSearchSpace.int("factors", 16, 256, log=True)
    OptunaSearchSpace.float("regularization", 1e-4, 1.0, log=True)
    OptunaSearchSpace.categorical("use_eals", [True, False])

```python
from rusket.evaluation.optuna import OptunaSearchSpace

OptunaSearchSpace(name: 'str', kind: 'str' = 'float', low: 'Any' = None, high: 'Any' = None, choices: 'list[Any] | None' = None, log: 'bool' = False, step: 'builtins.int | builtins.float | None' = None) -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| name | str | The hyperparameter name (must match the model constructor kwarg). |
| kind | str | One of ``"int"``, ``"float"``, or ``"categorical"``. |
| low | Any | Lower bound (for int/float). |
| high | Any | Upper bound (for int/float). |
| choices | list[Any] \| None | The list of choices (for categorical). |
| log | bool | Whether to sample in log-space (for int/float). |
| step | int \| float \| None | Step size (for int/float). |

---

### `load_model`

Load a previously saved model from disk.

Automatically determines the correct model class and instantiates it.
Supports both portable ``.rusket`` directories and legacy pickle files.

```python
from rusket.model._persistence import load_model

load_model(path: 'str | Path') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| path | str or Path | File or ``.rusket`` directory path to load from. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| BaseModel |  | The restored model. |

---

### `export_onnx`

Export a fitted ``rusket`` model to a standard ONNX opset-17 file.

Encoding happens in **pure Rust with zero external dependencies** (no
``onnx``, no ``torch``, no ``onnxruntime`` required to export).

Supported models:
- Matrix factorization: ``ALS``, ``eALS``, ``BPR``, ``SVD``, ``NMF``, ``LightGCN``, ``LightFM``
- Linear / graph: ``EASE``, ``ELSA``, ``SANSA``, ``RP3Beta``, ``ItemKNN``, ``GFCF``, ``CoVisitation``
- Sequential neural: ``GRU4Rec``, ``SASRec``, ``BERT4Rec``, ``FPMC``
- Factorization machines: ``FM``
- Dimensionality reduction: ``PCA``, ``IncrementalPCA``

```python
from rusket.export.onnx import export_onnx

export_onnx(model: 'Any', path: 'str | Path', *, max_dense_elements: 'int' = 250000000, quantize: "Literal['int8', 'fp32'] | None" = None) -> 'Path'
```

---

### `pca`

Project data into `n_components` dimensions using PCA.

```python
from rusket.viz.pca import pca

pca(x: 'npt.NDArray[Any]', n_components: 'int' = 2, svd_solver: 'str' = 'auto') -> 'ProjectedSpace'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| x | array-like of shape (n_samples, n_features) |  |
| n_components | int, default=2 |  |
| svd_solver | {"auto", "exact", "randomized"}, default="auto" |  |

---

### `pca2`

Project data into exactly 2 dimensions using PCA.

```python
from rusket.viz.pca import pca2

pca2(x: 'npt.NDArray[Any]', svd_solver: 'str' = 'auto') -> 'ProjectedSpace'
```

---

### `pca3`

Project data into exactly 3 dimensions using PCA.

```python
from rusket.viz.pca import pca3

pca3(x: 'npt.NDArray[Any]', svd_solver: 'str' = 'auto') -> 'ProjectedSpace'
```

---

### `pacmap`

Project data using PaCMAP.

```python
from rusket.viz.pacmap import pacmap

pacmap(x: 'npt.NDArray[Any]', n_components: 'int' = 2, **kwargs: 'Any') -> 'ProjectedSpace'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| x | array-like of shape (n_samples, n_features) |  |
| n_components | int, default=2 |  |
| **kwargs |  | Forwarded to ``PaCMAP()``. |

---

### `pacmap2`

Project data into exactly 2 dimensions using PaCMAP.

```python
from rusket.viz.pacmap import pacmap2

pacmap2(x: 'npt.NDArray[Any]', **kwargs: 'Any') -> 'ProjectedSpace'
```

---

### `pacmap3`

Project data into exactly 3 dimensions using PaCMAP.

```python
from rusket.viz.pacmap import pacmap3

pacmap3(x: 'npt.NDArray[Any]', **kwargs: 'Any') -> 'ProjectedSpace'
```

---

### `check_cuda_available`

Check if a CUDA backend is available without raising.

```python
from rusket.integrations.cuda import check_cuda_available

check_cuda_available() -> 'bool'
```

---

### `enable_cuda`

Enable CUDA acceleration globally for all rusket models.

After calling this, every model created without an explicit ``use_cuda``
argument will default to CUDA.  Individual models can still override
with ``use_cuda=False``.

```python
from rusket._internal._config import enable_cuda

enable_cuda() -> 'None'
```

---

### `disable_cuda`

Disable CUDA acceleration globally (the default).

```python
from rusket._internal._config import disable_cuda

disable_cuda() -> 'None'
```

---

### `is_cuda_enabled`

Return ``True`` if CUDA acceleration is globally enabled.

Resolves any still-pending autodetect probe first, so this reports the
true current state rather than the state before autodetection ran.

```python
from rusket._internal._config import is_cuda_enabled

is_cuda_enabled() -> 'bool'
```

---

### `check_gpu_available`

Check if a CUDA backend is available without raising.

```python
from rusket.integrations.cuda import check_gpu_available

check_gpu_available() -> 'bool'
```

---

### `enable_gpu`

Enable CUDA acceleration globally for all rusket models.

After calling this, every model created without an explicit ``use_cuda``
argument will default to CUDA.  Individual models can still override
with ``use_cuda=False``.

```python
from rusket._internal._config import enable_gpu

enable_gpu() -> 'None'
```

---

### `disable_gpu`

Disable CUDA acceleration globally (the default).

```python
from rusket._internal._config import disable_gpu

disable_gpu() -> 'None'
```

---

### `is_gpu_enabled`

Return ``True`` if CUDA acceleration is globally enabled.

Resolves any still-pending autodetect probe first, so this reports the
true current state rather than the state before autodetection ran.

```python
from rusket._internal._config import is_gpu_enabled

is_gpu_enabled() -> 'bool'
```

---

## OOP Mining API

All mining classes share a common `Miner.from_transactions()` / `.mine()` interface. `FPGrowth`, `Eclat`, `FIN`, `LCM`, and `HUPM` also inherit `RuleMinerMixin` which adds `.association_rules()` and `.recommend_items()` helpers.

### `FPGrowth`

FP-Growth frequent itemset miner.

This class wraps the fast, core Rust FP-Growth implementation.

```python
from rusket.miners.fpgrowth import FPGrowth

FPGrowth(data: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', item_names: 'list[str] | None' = None, min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `FPGrowth.mine`

Execute the FP-growth algorithm on the stored data.

```python
from rusket.miners.fpgrowth import FPGrowth.mine

FPGrowth.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with two columns: - `support`: the support score. - `itemsets`: list of items (indices or column names). |

---

---

### `Eclat`

Eclat frequent itemset miner.

Eclat is typically faster than FP-growth on dense datasets due to
efficient vertical bitset intersection logic.

```python
from rusket.miners.eclat import Eclat

Eclat(data: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', item_names: 'list[str] | None' = None, min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `Eclat.mine`

Execute the Eclat algorithm on the stored data.

```python
from rusket.miners.eclat import Eclat.mine

Eclat.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with two columns: - `support`: the support score. - `itemsets`: list of items (indices or column names). |

---

---

### `FIN`

FIN (Fast Itemset per Nodeset) frequent itemset miner.

This class wraps the fast core Rust FIN implementation.

```python
from rusket.miners.fin import FIN

FIN(data: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', item_names: 'list[str] | None' = None, min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `FIN.mine`

Execute the FIN algorithm on the stored data.

```python
from rusket.miners.fin import FIN.mine

FIN.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with two columns: - `support`: the support score. - `itemsets`: list of items (indices or column names). |

---

---

### `NegFIN`

NegFIN algorithm for frequent itemset mining.

NegFIN is highly optimized for very dense datasets. It operates natively
on bit-vectors (Bitsets) allowing for linear time exact intersection through
hardware-native bitwise operations, and introduces Parent Equivalence Pruning (PEP)
to mathematically prune redundant search spaces.

```python
from rusket.miners.negfin import NegFIN

NegFIN(data: 'pd.DataFrame | Any', item_names: 'list[str] | None' = None, min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `NegFIN.mine`

Mine frequent itemsets using the NegFIN algorithm.

```python
from rusket.miners.negfin import NegFIN.mine

NegFIN.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| **kwargs | Any | min_support: The minimum support threshold (default: self.kwargs.get("min_support", 0.5)) use_colnames: Use item names instead of IDs in the output (default: self.kwargs.get("use_colnames", True)) max_len: The maximum length of the itemsets (default: self.kwargs.get("max_len", None)) |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | DataFrame with columns 'support' and 'itemsets'. |

---

---

### `LCM`

LCM (Linear Closed Itemset Miner) frequent itemset miner.

This class wraps the fast core Rust LCM implementation using Prefix-Preserving Closure Extension.
It produces only *closed* frequent itemsets, offering massive memory savings
and faster execution out-of-the-box compared to classic algorithms on dense datasets.

```python
from rusket.miners.lcm import LCM

LCM(data: 'pd.DataFrame | pl.DataFrame | np.ndarray | Any', item_names: 'list[str] | None' = None, min_support: 'float' = 0.5, null_values: 'bool' = False, use_colnames: 'bool' = True, max_len: 'int | None' = None, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `LCM.mine`

Execute the LCM algorithm on the stored data to find closed itemsets.

```python
from rusket.miners.lcm import LCM.mine

LCM.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with two columns: - `support`: the support score. - `itemsets`: list of items (indices or column names). |

---

---

### `PrefixSpan`

Sequential Pattern Mining (PrefixSpan) model.

This class discovers frequent sequences of items across multiple users/sessions.

```python
from rusket.miners.prefixspan import PrefixSpan

PrefixSpan(data: 'list[list[int]]', min_support: 'int | float', max_len: 'int | None' = None, item_mapping: 'dict[int, Any] | None' = None)
```

#### `PrefixSpan.mine`

Mine sequential patterns using PrefixSpan.

```python
from rusket.miners.prefixspan import PrefixSpan.mine

PrefixSpan.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | A DataFrame containing 'support' and 'sequence' columns. Sequences are mapped back to original item names if `from_transactions` was used. |

---

---

### `HUPM`

High-Utility Pattern Mining (HUPM) model.

This class discovers combinations of items that generate a high total utility
(e.g., profit) across all transactions, even if they aren't the most frequent.

```python
from rusket.miners.hupm import HUPM

HUPM(transactions: 'list[list[int]]', utilities: 'list[list[float]]', min_utility: 'float', max_len: 'int | None' = None)
```

#### `HUPM.mine`

Mine high-utility itemsets.

```python
from rusket.miners.hupm import HUPM.mine

HUPM.mine(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | A DataFrame containing 'utility' and 'itemset' columns. |

---

---

### `FPMiner`

Streaming FP-Growth / Eclat accumulator for billion-row datasets.

Feeds (transaction_id, item_id) integer arrays to Rust one chunk at a
time.  Rust accumulates per-transaction item lists in a
``HashMap<i64, Vec<i32>>``.  Peak **Python** memory = one chunk.

```python
from rusket.miners.streaming import FPMiner

FPMiner(n_items: 'int', max_ram_mb: 'int | None' = -1, hint_n_transactions: 'int | None' = None) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_items | int | Number of distinct items (column count).  All item IDs fed via :meth:`add_chunk` must be in ``[0, n_items)``. |

**Examples**

```python
Process a Parquet file 10 M rows at a time:

>>> import pandas as pd
>>> import numpy as np
>>> from rusket import FPMiner
>>> miner = FPMiner(n_items=500_000)
>>> for chunk in pd.read_parquet("orders.parquet", chunksize=10_000_000):
...     txn = chunk["txn_id"].to_numpy(dtype="int64")
...     item = chunk["item_idx"].to_numpy(dtype="int32")
...     miner.add_chunk(txn, item)
>>> freq = miner.mine(min_support=0.001, max_len=3, use_colnames=True)
```

#### `FPMiner.add_arrow_batch`

Feed a PyArrow RecordBatch directly into the miner.
Zero-copy extraction is used if types match (Int64/Int32).

```python
from rusket.miners.streaming import FPMiner.add_arrow_batch

FPMiner.add_arrow_batch(batch: 'Any', txn_col: 'str', item_col: 'str') -> 'FPMiner'
```

---

#### `FPMiner.add_arrow_stream`

Feed an Arrow Table, RecordBatchReader, or PyCapsule stream directly into Rust.

Handles null values cleanly in Rust by skipping rows where either
``txn_col`` or ``item_col`` is null.

```python
from rusket.miners.streaming import FPMiner.add_arrow_stream

FPMiner.add_arrow_stream(table_or_reader: 'Any', txn_col: 'str', item_col: 'str') -> 'FPMiner'
```

---

#### `FPMiner.add_chunk`

Feed a chunk of (transaction_id, item_id) pairs.

```python
from rusket.miners.streaming import FPMiner.add_chunk

FPMiner.add_chunk(txn_ids: 'np.ndarray', item_ids: 'np.ndarray') -> 'FPMiner'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| txn_ids | np.ndarray[int64] | 1-D array of transaction identifiers (arbitrary 64-bit integers). |
| item_ids | np.ndarray[int32] | 1-D array of item column indices (0-based). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self  (for chaining) |  |  |

---

#### `FPMiner.fit`

Sklearn-compatible alias for ``mine()``. Runs the mining algorithm.

```python
from rusket.miners.streaming import FPMiner.fit

FPMiner.fit(**kwargs: 'Any') -> 'FPMiner'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self |  |  |

---

#### `FPMiner.mine`

Mine frequent itemsets from all accumulated transactions.

```python
from rusket.miners.streaming import FPMiner.mine

FPMiner.mine(min_support: 'float' = 0.5, max_len: 'int | None' = None, use_colnames: 'bool' = True, column_names: 'list[str] | None' = None, method: "typing.Literal['fpgrowth', 'eclat', 'fin', 'negfin', 'lcm']" = 'fpgrowth', verbose: 'int' = 0) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| min_support | float | Minimum support threshold in ``(0, 1]``. |
| max_len | int \| None | Maximum itemset length. |
| use_colnames | bool | If ``True``, itemsets contain column names instead of indices. |
| column_names | list[str] \| None | Column names to use when ``use_colnames=True``. |
| method | "fpgrowth" \| "eclat" \| "fin" \| "negfin" \| "lcm" | Mining algorithm to use. |
| verbose | int | Level of verbosity: >0 prints progress logs and times. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | Columns ``support`` and ``itemsets``. |

---

#### `FPMiner.predict`

Return the last mined result, or run ``fit()`` first.

```python
from rusket.miners.streaming import FPMiner.predict

FPMiner.predict(**kwargs: 'Any') -> 'pd.DataFrame'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | The frequent itemsets. |

---

#### `FPMiner.reset`

Free all accumulated data.

```python
from rusket.miners.streaming import FPMiner.reset

FPMiner.reset() -> 'None'
```

---

---

## `RuleMinerMixin` — Shared Miner Interface

`FPGrowth`, `Eclat`, `FIN`, `NegFIN`, `LCM`, and `HUPM` all inherit these methods from `RuleMinerMixin`.  You do not construct `RuleMinerMixin` directly.

### `RuleMinerMixin.association_rules`

Generate association rules from the mined frequent itemsets.

```python
from rusket.model._mixins import RuleMinerMixin.association_rules

RuleMinerMixin.association_rules(metric: 'str' = 'confidence', min_threshold: 'float' = 0.8, return_metrics: 'list[str] | None' = None) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| metric | str, default='confidence' | The metric to evaluate if a rule is of interest. |
| min_threshold | float, default=0.8 | The minimum threshold for the evaluation metric. |
| return_metrics | list[str] \| None, default=None | List of metrics to include in the resulting DataFrame. Defaults to all available metrics. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | DataFrame of strong association rules. |

---

### `RuleMinerMixin.recommend_items`

Deprecated: use :meth:`recommend_for_cart` instead.

```python
from rusket.model._mixins import RuleMinerMixin.recommend_items

RuleMinerMixin.recommend_items(items: 'list[Any]', n: 'int' = 5) -> 'list[Any]'
```

---

### `RuleMinerMixin._invalidate_rules_cache`

Clear the cached association rules (call after re-mining).

```python
from rusket.model._mixins import RuleMinerMixin._invalidate_rules_cache

RuleMinerMixin._invalidate_rules_cache() -> 'None'
```

---

## Recommenders

### `BaseModel`

Abstract base class for all rusket algorithms.

Provides unified data ingestion methods (from_transactions, from_pandas, etc.)
for any downstream Miner or Recommender, plus persistence
(``save``/``load``, mixed in from :class:`PersistenceMixin`).

```python
from rusket.model._base import BaseModel

BaseModel(*args, **kwargs)
```

---

### `ALS`

Implicit ALS collaborative filtering model.

```python
from rusket.recommenders.als import ALS

ALS(factors: 'int' = 64, regularization: 'float' = 0.01, alpha: 'float' = 40.0, iterations: 'int' = 15, seed: 'int' = 42, verbose: 'int' = 0, cg_iters: 'int | None' = None, use_cholesky: 'bool' = False, use_eals: 'bool' = False, eals_iters: 'int' = 1, anderson_m: 'int' = 0, popularity_weighting: 'str' = 'none', use_biases: 'bool' = False, alpha_view: 'float' = 10.0, view_target: 'float' = 0.5, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors. |
| regularization | float | L2 regularisation weight. |
| alpha | float | Confidence scaling: ``confidence = 1 + alpha * r``. |
| iterations | int | Number of ALS outer iterations. |
| seed | int | Random seed. |
| cg_iters | int, optional | Conjugate Gradient iterations per user/item solve (ignored when ``use_cholesky=True``). Defaults to ``5``.  Each outer iteration warm-starts CG from the previous iteration's factors, so only a few inner steps are needed to track the moving solution. Measured on 3.8M real interactions (38k users x 47k items, factors=256, 15 outer iterations), NDCG@10 by ``cg_iters``: 3 -> .0696, 5 -> .0721, 8 -> .0717, 15 -> .0716, i.e. converged by 5 and flat after it; the same holds at factors 32/64/128. Raising it only costs time. |
| use_cholesky | bool | Use a direct Cholesky solve instead of iterative CG. Exact solution; faster when users have many interactions relative to ``factors``. |
| use_eals | bool | Use element-wise ALS (eALS). Usually faster than Cholesky/CG and less memory intensive. |
| eals_iters | int | Number of inner iterations for eALS (default 1). |
| anderson_m | int | History window for **Anderson Acceleration** of the outer ALS loop (default 0 = disabled).  Recommended value: **5**.  ALS is a fixed-point iteration ``(U,V) → F(U,V)``.  Anderson mixing extrapolates over the last ``m`` residuals to reach the fixed point faster, typically reducing the number of outer iterations by 30–50 % at identical recommendation quality::  # Baseline: 15 iterations model = ALS(iterations=15, cg_iters=3)  # Anderson-accelerated: 10 iterations, ~2.5× faster, same quality model = ALS(iterations=10, cg_iters=3, anderson_m=5)  Memory overhead: ``m`` copies of the full ``(U ∥ V)`` matrix (~57 MB per copy at 25M ratings, k=64). |
| popularity_weighting | str | Weighting scheme for missing data in **eALS**. Items that are frequently interacted-with provide stronger negative signals when *not* chosen. Options: ``"none"`` (uniform, default), ``"sqrt"``, ``"log"``, ``"linear"``. Only used when ``use_eals=True``. |
| use_biases | bool | If True, learn global bias (μ), user biases (b_u), and item biases (b_i) so that prediction becomes ``μ + b_u + b_i + w_u · h_i``. |
| alpha_view | float | Confidence scaling for **view** interactions in VALS mode. Pass ``view_matrix`` to ``fit()`` to enable. Default 10.0. |
| view_target | float | Target value for view interactions (between 0.0 and 1.0). Purchases always target 1.0. Default 0.5. |
| use_cuda | bool | If True, use CUDA acceleration (CuPy or PyTorch) for batch recommendation. Falls back to CPU if no CUDA backend found. Default False. |

**Examples**

```python
Fold in a new user without retraining the entire model matrix:

>>> import rusket
>>> import numpy as np
>>> from scipy.sparse import csr_matrix
>>> # Fit model on some data
>>> model = rusket.ALS(factors=8).fit(csr_matrix(np.random.randint(0, 2, size=(10, 20))))
>>> # New user interacts with items 3, 5, and 12
>>> latent_factors = model.recalculate_user([3, 5, 12])
>>> # `latent_factors` is a 1D array of length `factors=8`
```

#### `ALS.batch_recommend`

Top-N items for all users efficiently computed in parallel.

```python
from rusket.recommenders.als import ALS.batch_recommend

ALS.batch_recommend(n: 'int' = 10, exclude_seen: 'bool' = True, format: "Literal['pandas', 'polars', 'spark']" = 'polars', exclude: 'Any' = None, *, active_items: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n | int, default=10 | The number of items to recommend per user. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with during training. |
| format | str, default="polars" | The DataFrame format to return. One of "pandas", "polars", or "spark". |
| exclude | sparse matrix, optional | Explicit ``(n_users, n_items)`` mask of items to exclude per user, in internal index space. Use this when the set to suppress is not the training matrix -- e.g. scoring cross-sell potential against "everything this customer has ever bought or been quoted", which is a wider set than what the model was fitted on. Takes precedence over ``exclude_seen``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| DataFrame |  | A DataFrame with columns `user_id`, `item_id`, and `score`. |

---

#### `ALS.build_ann_index`

Build an Approximate Nearest Neighbor index from item factors.

```python
from rusket.recommenders.als import ALS.build_ann_index

ALS.build_ann_index(backend: 'str' = 'native', index_type: 'str' = 'hnsw', **kwargs: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| backend | str | ``"native"`` uses the built-in Rust random-projection forest (:class:`~rusket.ApproximateNearestNeighbors`). ``"faiss"`` uses FAISS (requires ``pip install faiss-cpu``). |
| index_type | str | For ``"faiss"`` backend: ``"flat"``, ``"hnsw"``, ``"ivfflat"``, ``"ivfpq"``. Ignored for ``"native"`` backend. |
| **kwargs |  | Additional arguments passed to the index builder. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| index |  | A fitted ANN index with a ``query()`` / ``kneighbors()`` method. |

---

#### `ALS.fit`

Fit the model to the user-item interaction matrix.

```python
from rusket.recommenders.als import ALS.fit

ALS.fit(interactions: 'Any' = None, *, view_matrix: 'Any' = None) -> 'ALS'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | sparse matrix or numpy array, optional | If None, uses the matrix prepared by ``from_transactions()``. |
| view_matrix | sparse matrix or numpy array, optional | Optional view/browse interaction matrix (same shape as ``interactions``). When provided, enables **VALS** mode: views are treated as weaker positive signals with confidence ``alpha_view`` targeting ``view_target``. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model is already fitted. Create a new instance to refit. |
| TypeError |  | If the input matrix is not a recognizable sparse matrix or numpy array. |

---

#### `ALS.recalculate_user`

Calculate the latent factors for a new or existing user given their interacted items.

```python
from rusket.recommenders.als import ALS.recalculate_user

ALS.recalculate_user(user_items: 'Any') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_items | list of int or 1D array-like | The item indices the user has interacted with. If the model was fitted using a DataFrame with item names, these should be the mapped item indices from 0 to n_items - 1.  Note: Confidence values for interactions are currently treated as 1. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ndarray |  | A 1D numpy array of shape (factors,) containing the user's latent factors. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model is not fitted. |
| ValueError |  | If any item index is out of bounds. |

---

#### `ALS.recommend_items`

Top-N items for a user. Set exclude_seen=False to include already-seen items.

```python
from rusket.recommenders.als import ALS.recommend_items

ALS.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

---

#### `ALS.recommend_users`

Top-N users for an item.

```python
from rusket.recommenders.als import ALS.recommend_users

ALS.recommend_users(item_id: 'int', n: 'int' = 10) -> 'tuple[Any, Any]'
```

---

---

### `eALS`

Element-wise ALS (eALS) collaborative filtering model.

A convenience wrapper around :class:`ALS` that sets ``use_eals=True`` by default.
eALS updates latent factors element-by-element rather than block-wise, which
is often faster and less memory-intensive for implicit datasets while yielding
comparable or better recommendation quality.

```python
from rusket.recommenders.als import eALS

eALS(*args: 'Any', use_eals: 'bool' = True, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors. |
| regularization | float | L2 regularisation weight. |
| alpha | float | Confidence scaling: ``confidence = 1 + alpha * r``. |
| iterations | int | Number of ALS outer iterations. |
| seed | int | Random seed. |
| eals_iters | int | Number of inner iterations for eALS (default 1). |
| **kwargs |  | Additional arguments passed to :class:`ALS`. |

---

### `BPR`

Bayesian Personalized Ranking (BPR) model for implicit feedback.

BPR optimizes for ranking rather than reconstruction error (like ALS).
It works by drawing positive items the user interacted with, and negative items
they haven't, and adjusting latent factors to ensure the positive item scores higher.

```python
from rusket.recommenders.bpr import BPR

BPR(factors: 'int' = 64, learning_rate: 'float' = 0.05, regularization: 'float' = 0.01, iterations: 'int' = 150, seed: 'int' = 42, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors (default: 64). |
| learning_rate | float | SGD learning rate (default: 0.05). |
| regularization | float | L2 regularization weight (default: 0.01). |
| iterations | int | Number of passes over the entire interaction dataset (default: 150). |
| seed | int | Random seed for Hogwild! SGD sampling (default: 42). |
| use_cuda | bool | If True, use CUDA acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no CUDA backend found. Default False. |

#### `BPR.fit`

Fit the BPR model to the user-item interaction matrix.

```python
from rusket.recommenders.bpr import BPR.fit

BPR.fit(interactions: 'Any' = None) -> 'BPR'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | sparse matrix or numpy array, optional | If None, uses the matrix prepared by ``from_transactions()``. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model is already fitted. |
| TypeError |  | If the input matrix is not a recognizable sparse matrix or numpy array. |
| ArithmeticError |  | If ``interactions`` contains non-finite (``NaN`` or ``Inf``) values. |

---

#### `BPR.recommend_items`

Top-N items for a user.

```python
from rusket.recommenders.bpr import BPR.recommend_items

BPR.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

---

---

### `FM`

Factorization Machines (FM) context-aware model for predictive tasks (e.g. CTR).

This model supports binary classification tasks using Log Loss (Binary Cross Entropy).
Inputs should be formatted as a scipy sparse CSR matrix where features are binary (0/1).
Each row is a sample consisting of User, Item, and Context features.

```python
from rusket.recommenders.fm import FM

FM(factors: 'int' = 8, learning_rate: 'float' = 0.05, regularization: 'float' = 0.01, iterations: 'int' = 100, seed: 'int' = 42, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors for the cross terms (default: 8). |
| learning_rate | float | SGD learning rate (default: 0.05). |
| regularization | float | L2 regularization weight (default: 0.01). |
| iterations | int | Number of training epochs (default: 100). |
| seed | int | Random seed for SGD sampling (default: 42). |
| verbose | bool | Whether to print training progress (default: False). |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `FM.fit`

Fit the FM model to Context-aware Data.

```python
from rusket.recommenders.fm import FM.fit

FM.fit(X: 'Any', y: 'Any') -> 'FM'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | scipy.sparse.csr_matrix or numpy array | Sparse binary feature matrix of shape (n_samples, n_features). Each row represents a single interaction with all its context features. |
| y | numpy.ndarray | Binary target labels (0.0 or 1.0) of shape (n_samples,). |

---

#### `FM.predict`

Alias for :meth:`predict_proba`.

```python
from rusket.recommenders.fm import FM.predict

FM.predict(X: 'Any') -> 'Any'
```

---

#### `FM.predict_proba`

Predict the probability (CTR) of interactions.

```python
from rusket.recommenders.fm import FM.predict_proba

FM.predict_proba(X: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | scipy.sparse.csr_matrix or numpy array | Sparse binary feature matrix of shape (n_samples, n_features). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| numpy.ndarray |  | Predicted probabilities of shape (n_samples,). |

---

---

### `Recommender`

Hybrid recommender combining ALS collaborative filtering, semantic similarities, and association rules.

```python
from rusket.recommenders.recommend import Recommender

Recommender(model: 'Any | None' = None, rules_df: 'pd.DataFrame | None' = None, item_embeddings: 'np.ndarray | None' = None)
```

#### `Recommender.predict_next_chunk`

Batch-rank the next best products for every user in *user_history_df*.

```python
from rusket.recommenders.recommend import Recommender.predict_next_chunk

Recommender.predict_next_chunk(user_history_df: 'pd.DataFrame', user_col: 'str' = 'user_id', k: 'int' = 5) -> 'pd.DataFrame'
```

---

#### `Recommender.recommend_for_cart`

Suggest items to add to an active cart using association rules.

```python
from rusket.recommenders.recommend import Recommender.recommend_for_cart

Recommender.recommend_for_cart(cart_items: 'list[int]', n: 'int' = 5) -> 'list[int]'
```

---

#### `Recommender.recommend_for_user`

Top-N recommendations for a user via Hybrid ALS + Semantic.

```python
from rusket.recommenders.recommend import Recommender.recommend_for_user

Recommender.recommend_for_user(user_id: 'int | Any', n: 'int' = 5, alpha: 'float' = 0.5, target_item_for_semantic: 'int | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | The user ID to generate recommendations for. |
| n | int, default=5 | Number of items to return. |
| alpha | float, default=0.5 | Weight blending CF vs Semantic. ``alpha=1.0`` is pure CF. ``alpha=0.0`` is pure semantic. |
| target_item_for_semantic | int \| None, default=None | If provided, semantic similarity is computed against this item. If None, and alpha < 1.0, it computes semantic similarity against the user's most recently interacted item (if history is available) or falls back to pure CF. |

---

---

### `NextBestAction`

Hybrid recommender combining ALS collaborative filtering, semantic similarities, and association rules.

```python
from rusket.recommenders.recommend import NextBestAction

NextBestAction(model: 'Any | None' = None, rules_df: 'pd.DataFrame | None' = None, item_embeddings: 'np.ndarray | None' = None)
```

#### `NextBestAction.predict_next_chunk`

Batch-rank the next best products for every user in *user_history_df*.

```python
from rusket.recommenders.recommend import NextBestAction.predict_next_chunk

NextBestAction.predict_next_chunk(user_history_df: 'pd.DataFrame', user_col: 'str' = 'user_id', k: 'int' = 5) -> 'pd.DataFrame'
```

---

#### `NextBestAction.recommend_for_cart`

Suggest items to add to an active cart using association rules.

```python
from rusket.recommenders.recommend import NextBestAction.recommend_for_cart

NextBestAction.recommend_for_cart(cart_items: 'list[int]', n: 'int' = 5) -> 'list[int]'
```

---

#### `NextBestAction.recommend_for_user`

Top-N recommendations for a user via Hybrid ALS + Semantic.

```python
from rusket.recommenders.recommend import NextBestAction.recommend_for_user

NextBestAction.recommend_for_user(user_id: 'int | Any', n: 'int' = 5, alpha: 'float' = 0.5, target_item_for_semantic: 'int | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | The user ID to generate recommendations for. |
| n | int, default=5 | Number of items to return. |
| alpha | float, default=0.5 | Weight blending CF vs Semantic. ``alpha=1.0`` is pure CF. ``alpha=0.0`` is pure semantic. |
| target_item_for_semantic | int \| None, default=None | If provided, semantic similarity is computed against this item. If None, and alpha < 1.0, it computes semantic similarity against the user's most recently interacted item (if history is available) or falls back to pure CF. |

---

---

### `EASE`

Embarrassingly Shallow Autoencoders for Sparse Data (EASE).

An implicit collaborative filtering algorithm that computes a closed-form
item-item similarity matrix by solving a ridge regression problem. EASE
often achieves state-of-the-art recommendation quality and very fast
inference, particularly on datasets with strong item-item correlations.

```python
from rusket.recommenders.ease import EASE

EASE(regularization: 'float' = 500.0, verbose: 'int' = 0, use_cuda: 'bool | None' = None, *, diag_max: 'float | None' = None, delta: 'float' = 0.0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| regularization | float | L2 regularization weight (lambda). Higher values encourage smaller weights and reduce overfitting. Default is 500.0. |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `EASE.explain`

Explain a predicted item score as additive history-item contributions.

```python
from rusket.recommenders.ease import EASE.explain

EASE.explain(user_or_items: 'Any', item_id: 'int', *, top_k: 'int' = 5, weights: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int or Sequence[int] or np.ndarray | Internal user index, or an ad-hoc sequence of seed item indices. |
| item_id | int | Target internal item index to explain. |
| top_k | int, default=5 | Maximum number of contributing history items to return. |
| weights | Sequence[float] or np.ndarray, optional | Optional per-item weights when ``user_or_items`` is a sequence of items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ScoreExplanation |  | Exact additive score attribution over dense EASE weights. |

---

#### `EASE.fit`

Fit the model to the user-item interaction matrix (Rust-accelerated).

```python
from rusket.recommenders.ease import EASE.fit

EASE.fit(interactions: 'Any' = None, max_memory_gb: 'float' = 8.0, content_prior: 'Any' = None, delta: 'float | None' = None) -> 'EASE'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | sparse matrix or numpy array, optional | If None, uses the matrix prepared by ``from_transactions()``. |
| max_memory_gb | float | Safety cap on the estimated *peak transient* memory (GiB) EASE will need during the Cholesky solve, checked before any large allocation happens. EASE is inherently O(n_items^2) in memory: estimated peak bytes ~= 16 * n_items**2 (two dense n_items x n_items f64 matrices briefly alive at once inside the Rust solver). The default of 8 GiB caps this at ~22,000 items, which is safe on a typical dev machine and covers most catalogs. Raise this explicitly (e.g. to ~40 GiB) if you have a larger machine and truly need to fit EASE on a bigger catalog (the real 46,560-item production catalog needs ~32 GiB); on catalogs of that size, consider ItemKNN or ALS instead, which don't require a dense n_items^2 matrix. |

---

#### `EASE.recommend_from_items`

Recommend top-N items from an ad-hoc item basket or weighted history.

```python
from rusket.recommenders.ease import EASE.recommend_from_items

EASE.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices representing the seed basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude seed ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Optional finite per-item weights aligned with ``items``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking. |

---

#### `EASE.recommend_items`

Top-N items for a user. Set exclude_seen=False to include already-seen items.

```python
from rusket.recommenders.ease import EASE.recommend_items

EASE.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

---

#### `EASE.score_candidates`

Score an explicit list of candidate item IDs directly via ``item_weights``.

```python
from rusket.recommenders.ease import EASE.score_candidates

EASE.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Predicted scores aligned 1:1 with ``candidate_ids``. |

---

---

### `RP3Beta`

RP3beta graph-based implicit collaborative filtering recommender.

Computes the 3-step bipartite random walk transition probabilities
``P_ui = A_ui / d_u`` and ``P_iu = A_ui / d_i``, then builds the
popularity-debiased sparse item-item similarity matrix:

.. math::

    W_{ij} = \frac{(P_{iu}^T P_{ui})_{ij}^{\alpha}}{d_j^{\beta}}, \quad i \neq j

```python
from rusket.recommenders.rp3beta import RP3Beta

RP3Beta(alpha: 'float' = 0.85, beta: 'float' = 0.4, top_k: 'int' = 100, normalize_similarity: 'bool' = False, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| alpha | float, default=0.85 | Exponent applied to the 3-step random walk transition probabilities. |
| beta | float, default=0.4 | Popularity debiasing exponent applied to destination item degrees. |
| top_k | int, default=100 | Maximum number of neighbors retained per item row. |
| normalize_similarity | bool, default=False | If True, L1-normalize each row of the similarity matrix after top-K pruning. |
| verbose | int, default=0 | Verbosity level. |

#### `RP3Beta.apply_prior`

Blend a sparse item-item prior graph into the fitted RP3beta CSR matrix in place.

```python
from rusket.recommenders.rp3beta import RP3Beta.apply_prior

RP3Beta.apply_prior(prior: 'Any', weight: 'float' = 0.2, row_norm: 'str | None' = None) -> 'RP3Beta'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| prior | SparsePrior | Directed sparse prior graph aligned with the model's item indices. |
| weight | float, default=0.2 | Convex blend weight in ``[0.0, 1.0]`` assigned to ``prior``. |
| row_norm | {"l1", "l2", "none"} or None, default=None | Optional post-blend row normalization mode. ``None`` keeps the exact convex combination with the prior's baked-in normalization. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| RP3Beta |  | ``self`` after updating ``w_indptr``, ``w_indices``, and ``w_data`` in place. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model has not been fitted yet. |
| ValueError |  | If ``weight`` is non-finite or outside ``[0.0, 1.0]``, or ``row_norm`` is invalid. |

---

#### `RP3Beta.explain`

Explain the predicted RP3beta score for ``item_id`` via history-item attribution.

```python
from rusket.recommenders.rp3beta import RP3Beta.explain

RP3Beta.explain(user_or_items: 'int | Sequence[int] | Any', item_id: 'int', *, top_k: 'int' = 5, weights: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int or 1-D sequence of int | Either a zero-based user index or a basket/history of item indices. |
| item_id | int | Target zero-based item index to explain. |
| top_k | int, default=5 | Maximum number of contributing history items to return. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``user_or_items`` when passing item IDs. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ScoreExplanation |  | Exact additive score attribution including prior relation provenance when available. |

---

#### `RP3Beta.fit`

Fit the RP3beta similarity graph on the user-item interaction matrix.

```python
from rusket.recommenders.rp3beta import RP3Beta.fit

RP3Beta.fit(interactions: 'Any' = None) -> 'RP3Beta'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix or numpy.ndarray, optional | Interaction matrix of shape ``(n_users, n_items)``. If None, uses the matrix prepared by :meth:`from_transactions`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| RP3Beta |  | The fitted recommender instance. |

---

#### `RP3Beta.recommend_batch`

Recommend top-N items for a batch of users.

```python
from rusket.recommenders.rp3beta import RP3Beta.recommend_batch

RP3Beta.recommend_batch(user_ids: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | array-like of int | Sequence of zero-based user indices. |
| n | int, default=10 | Number of recommendations per user. |
| exclude_seen | bool, default=True | Whether to mask items each user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``. |

---

#### `RP3Beta.recommend_from_items`

Recommend top-N items from an unordered basket or weighted item history.

```python
from rusket.recommenders.rp3beta import RP3Beta.recommend_from_items

RP3Beta.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | 1-D array-like of int | Zero-based item indices in the query basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude items present in ``items``. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``items``. Duplicate items sum their weights when provided, and are deduplicated with weight ``1.0`` otherwise. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending finite score (zeros and negatives kept). |

---

#### `RP3Beta.recommend_items`

Recommend top-N items for a single user.

```python
from rusket.recommenders.rp3beta import RP3Beta.recommend_items

RP3Beta.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to mask items the user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending finite score. |

---

#### `RP3Beta.score_candidates`

Compute exact RP3beta scores for an explicit list of candidate items.

```python
from rusket.recommenders.rp3beta import RP3Beta.score_candidates

RP3Beta.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | 1-D array-like of int | Candidate item indices; output preserves exact input order and duplicates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `RP3Beta.similar_items`

Return the top-N most similar items to ``item_id``.

```python
from rusket.recommenders.rp3beta import RP3Beta.similar_items

RP3Beta.similar_items(item_id: 'int', n: 'int' = 10, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` excluding ``item_id``. |

---

#### `RP3Beta.similar_items_batch`

Return top-N similar items for a batch of query items.

```python
from rusket.recommenders.rp3beta import RP3Beta.similar_items_batch

RP3Beta.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | 1-D array-like of int | Zero-based item indices. |
| n | int, default=10 | Number of neighbors per query item. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with ``-1`` and ``-inf``. |

---

---

### `RP3beta`

RP3beta graph-based implicit collaborative filtering recommender.

Computes the 3-step bipartite random walk transition probabilities
``P_ui = A_ui / d_u`` and ``P_iu = A_ui / d_i``, then builds the
popularity-debiased sparse item-item similarity matrix:

.. math::

    W_{ij} = \frac{(P_{iu}^T P_{ui})_{ij}^{\alpha}}{d_j^{\beta}}, \quad i \neq j

```python
from rusket.recommenders.rp3beta import RP3beta

RP3beta(alpha: 'float' = 0.85, beta: 'float' = 0.4, top_k: 'int' = 100, normalize_similarity: 'bool' = False, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| alpha | float, default=0.85 | Exponent applied to the 3-step random walk transition probabilities. |
| beta | float, default=0.4 | Popularity debiasing exponent applied to destination item degrees. |
| top_k | int, default=100 | Maximum number of neighbors retained per item row. |
| normalize_similarity | bool, default=False | If True, L1-normalize each row of the similarity matrix after top-K pruning. |
| verbose | int, default=0 | Verbosity level. |

#### `RP3beta.apply_prior`

Blend a sparse item-item prior graph into the fitted RP3beta CSR matrix in place.

```python
from rusket.recommenders.rp3beta import RP3beta.apply_prior

RP3beta.apply_prior(prior: 'Any', weight: 'float' = 0.2, row_norm: 'str | None' = None) -> 'RP3Beta'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| prior | SparsePrior | Directed sparse prior graph aligned with the model's item indices. |
| weight | float, default=0.2 | Convex blend weight in ``[0.0, 1.0]`` assigned to ``prior``. |
| row_norm | {"l1", "l2", "none"} or None, default=None | Optional post-blend row normalization mode. ``None`` keeps the exact convex combination with the prior's baked-in normalization. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| RP3Beta |  | ``self`` after updating ``w_indptr``, ``w_indices``, and ``w_data`` in place. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model has not been fitted yet. |
| ValueError |  | If ``weight`` is non-finite or outside ``[0.0, 1.0]``, or ``row_norm`` is invalid. |

---

#### `RP3beta.explain`

Explain the predicted RP3beta score for ``item_id`` via history-item attribution.

```python
from rusket.recommenders.rp3beta import RP3beta.explain

RP3beta.explain(user_or_items: 'int | Sequence[int] | Any', item_id: 'int', *, top_k: 'int' = 5, weights: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int or 1-D sequence of int | Either a zero-based user index or a basket/history of item indices. |
| item_id | int | Target zero-based item index to explain. |
| top_k | int, default=5 | Maximum number of contributing history items to return. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``user_or_items`` when passing item IDs. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ScoreExplanation |  | Exact additive score attribution including prior relation provenance when available. |

---

#### `RP3beta.fit`

Fit the RP3beta similarity graph on the user-item interaction matrix.

```python
from rusket.recommenders.rp3beta import RP3beta.fit

RP3beta.fit(interactions: 'Any' = None) -> 'RP3Beta'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix or numpy.ndarray, optional | Interaction matrix of shape ``(n_users, n_items)``. If None, uses the matrix prepared by :meth:`from_transactions`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| RP3Beta |  | The fitted recommender instance. |

---

#### `RP3beta.recommend_batch`

Recommend top-N items for a batch of users.

```python
from rusket.recommenders.rp3beta import RP3beta.recommend_batch

RP3beta.recommend_batch(user_ids: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | array-like of int | Sequence of zero-based user indices. |
| n | int, default=10 | Number of recommendations per user. |
| exclude_seen | bool, default=True | Whether to mask items each user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``. |

---

#### `RP3beta.recommend_from_items`

Recommend top-N items from an unordered basket or weighted item history.

```python
from rusket.recommenders.rp3beta import RP3beta.recommend_from_items

RP3beta.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | 1-D array-like of int | Zero-based item indices in the query basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude items present in ``items``. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``items``. Duplicate items sum their weights when provided, and are deduplicated with weight ``1.0`` otherwise. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending finite score (zeros and negatives kept). |

---

#### `RP3beta.recommend_items`

Recommend top-N items for a single user.

```python
from rusket.recommenders.rp3beta import RP3beta.recommend_items

RP3beta.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to mask items the user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending finite score. |

---

#### `RP3beta.score_candidates`

Compute exact RP3beta scores for an explicit list of candidate items.

```python
from rusket.recommenders.rp3beta import RP3beta.score_candidates

RP3beta.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | 1-D array-like of int | Candidate item indices; output preserves exact input order and duplicates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `RP3beta.similar_items`

Return the top-N most similar items to ``item_id``.

```python
from rusket.recommenders.rp3beta import RP3beta.similar_items

RP3beta.similar_items(item_id: 'int', n: 'int' = 10, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` excluding ``item_id``. |

---

#### `RP3beta.similar_items_batch`

Return top-N similar items for a batch of query items.

```python
from rusket.recommenders.rp3beta import RP3beta.similar_items_batch

RP3beta.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | 1-D array-like of int | Zero-based item indices. |
| n | int, default=10 | Number of neighbors per query item. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with ``-1`` and ``-inf``. |

---

---

### `ELSA`

Scalable Linear Shallow Autoencoder (ELSA) for collaborative filtering.

Implements Vančura et al. (RecSys 2022), learning unit-row-normalized item
embeddings :math:`A \in \mathbb{R}^{|\mathcal{I}| \times k}` such that
the zero-diagonal similarity matrix is :math:`W = A A^T - I`.

Memory and inference scale as :math:`O(|\mathcal{I}| \cdot k)` rather than
:math:`O(|\mathcal{I}|^2)`.

```python
from rusket.recommenders.elsa import ELSA

ELSA(factors: 'int' = 64, iterations: 'int' = 5, learning_rate: 'float' = 0.01, batch_size: 'int' = 1024, seed: 'int' = 42, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int, default=64 | Latent embedding rank ``k``. |
| iterations | int, default=5 | Number of training epochs over all users. |
| learning_rate | float, default=0.01 | Adam optimizer learning rate. |
| batch_size | int, default=1024 | Mini-batch size (number of users per optimization step). |
| seed | int, default=42 | Deterministic PRNG seed for initialization and batch shuffling. |
| verbose | int, default=0 | Verbosity level. |

#### `ELSA.explain`

Explain the predicted ELSA score for ``(user_or_items, item_id)`` by latent factor coordinates.

Computes the exact decomposition of ``dot(x_u @ A, A[item_id]) - x_{u, item_id}``,
passing ``-x_{u, item_id}`` as the additive user bias term.

```python
from rusket.recommenders.elsa import ELSA.explain

ELSA.explain(user_or_items: 'Any', item_id: 'int', *, top_k: 'int' = 5) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int | Zero-based user index. |
| item_id | int | Target zero-based item index. |
| top_k | int, default=5 | Maximum number of contributing latent factors to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| FactorExplanation |  | Exact additive latent-factor explanation. |

---

#### `ELSA.fit`

Fit the ELSA model on the user-item interaction matrix.

```python
from rusket.recommenders.elsa import ELSA.fit

ELSA.fit(interactions: 'Any' = None) -> 'ELSA'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix or numpy.ndarray, optional | Interaction matrix of shape ``(n_users, n_items)``. If None, uses the matrix prepared by :meth:`from_transactions`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ELSA |  | The fitted recommender instance. |

---

#### `ELSA.recommend_batch`

Recommend top-N items for a batch of users.

```python
from rusket.recommenders.elsa import ELSA.recommend_batch

ELSA.recommend_batch(user_ids: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | array-like of int | Sequence of zero-based user indices. |
| n | int, default=10 | Number of recommendations per user. |
| exclude_seen | bool, default=True | Whether to mask items each user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``. |

---

#### `ELSA.recommend_from_items`

Recommend top-N items from an unordered basket or weighted item history.

```python
from rusket.recommenders.elsa import ELSA.recommend_from_items

ELSA.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | 1-D array-like of int | Zero-based item indices in the query basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude items present in ``items``. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``items``. Duplicate items sum their weights when provided, and are deduplicated with weight ``1.0`` otherwise. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `ELSA.recommend_items`

Recommend top-N items for a single user.

```python
from rusket.recommenders.elsa import ELSA.recommend_items

ELSA.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to mask items the user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `ELSA.score_candidates`

Compute exact ELSA scores for an explicit list of candidate items.

```python
from rusket.recommenders.elsa import ELSA.score_candidates

ELSA.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | 1-D array-like of int | Candidate item indices; output preserves exact input order and duplicates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `ELSA.similar_items`

Return the top-N most similar items to ``item_id``.

```python
from rusket.recommenders.elsa import ELSA.similar_items

ELSA.similar_items(item_id: 'int', n: 'int' = 10, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` excluding ``item_id``. |

---

#### `ELSA.similar_items_batch`

Return top-N similar items for a batch of query items.

```python
from rusket.recommenders.elsa import ELSA.similar_items_batch

ELSA.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | 1-D array-like of int | Zero-based item indices. |
| n | int, default=10 | Number of neighbors per query item. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with ``-1`` and ``-inf``. |

---

---

### `SANSA`

Scalable Approximations of Negative-weight Shallow Autoencoders (SANSA).

Implements Spišák et al. (RecSys 2023), approximating the closed-form EASE
precision matrix :math:`P = (X^T X + \lambda I)^{-1} \approx M^T M` with a
sparse Incomplete Cholesky factorization followed by iterative sparse
triangular refinement.

```python
from rusket.recommenders.sansa import SANSA

SANSA(l2: 'float' = 100.0, density: 'float' = 0.01, target_nnz_per_row: 'int' = 64, refinement_steps: 'int' = 2, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| l2 | float, default=100.0 | L2 regularization strength ``lambda > 0``. |
| density | float, default=0.01 | Target density fraction in ``(0, 1]`` for sparse factor retention. |
| target_nnz_per_row | int, default=64 | Hard upper bound on non-zeros kept per factor row. |
| refinement_steps | int, default=2 | Number of Neumann refinement steps for :math:`M \approx L^{-1}`. |
| verbose | int, default=0 | Verbosity level. |

#### `SANSA.fit`

Fit the SANSA sparse factored autoencoder on the interaction matrix.

```python
from rusket.recommenders.sansa import SANSA.fit

SANSA.fit(interactions: 'Any' = None) -> 'SANSA'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix or numpy.ndarray, optional | Interaction matrix of shape ``(n_users, n_items)``. If None, uses the matrix prepared by :meth:`from_transactions`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| SANSA |  | The fitted recommender instance. |

---

#### `SANSA.recommend_batch`

Recommend top-N items for a batch of users.

```python
from rusket.recommenders.sansa import SANSA.recommend_batch

SANSA.recommend_batch(user_ids: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | array-like of int | Sequence of zero-based user indices. |
| n | int, default=10 | Number of recommendations per user. |
| exclude_seen | bool, default=True | Whether to mask items each user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``. |

---

#### `SANSA.recommend_from_items`

Recommend top-N items from an unordered basket or weighted item history.

```python
from rusket.recommenders.sansa import SANSA.recommend_from_items

SANSA.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | 1-D array-like of int | Zero-based item indices in the query basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude items present in ``items``. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``items``. Duplicate items sum their weights when provided, and are deduplicated with weight ``1.0`` otherwise. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `SANSA.recommend_items`

Recommend top-N items for a single user.

```python
from rusket.recommenders.sansa import SANSA.recommend_items

SANSA.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to mask items the user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `SANSA.score_candidates`

Compute exact SANSA scores for an explicit list of candidate items.

```python
from rusket.recommenders.sansa import SANSA.score_candidates

SANSA.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | 1-D array-like of int | Candidate item indices; output preserves exact input order and duplicates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `SANSA.similar_items`

Return the top-N most similar items to ``item_id``.

```python
from rusket.recommenders.sansa import SANSA.similar_items

SANSA.similar_items(item_id: 'int', n: 'int' = 10, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` excluding ``item_id``. |

---

#### `SANSA.similar_items_batch`

Return top-N similar items for a batch of query items.

```python
from rusket.recommenders.sansa import SANSA.similar_items_batch

SANSA.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | 1-D array-like of int | Zero-based item indices. |
| n | int, default=10 | Number of neighbors per query item. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with ``-1`` and ``-inf``. |

---

---

### `GFCF`

Graph Signal Processing Collaborative Filtering (GF-CF).

Implements Shen et al. (CIKM 2021), combining an exact sparse 2-hop linear
graph filter on the degree-normalized bipartite adjacency
:math:`A_{\text{norm}} = D_U^{-1/2} R D_I^{-1/2}` with an ideal low-pass
spectral filter computed via QR-stabilized randomized SVD:

.. math::

    F = \alpha (A_{\text{norm}}^T A_{\text{norm}}) + (1 - \alpha) (V_k V_k^T)

```python
from rusket.recommenders.gfcf import GFCF

GFCF(factors: 'int' = 64, alpha: 'float' = 0.5, n_iter: 'int' = 2, seed: 'int' = 42, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int, default=64 | Number of right singular vectors ``k`` retained for the low-pass filter. |
| alpha | float, default=0.5 | Mixing weight in ``[0, 1]`` between the 2-hop linear filter and the low-pass spectral filter. |
| n_iter | int, default=2 | Number of QR-stabilized power iterations in randomized SVD. |
| seed | int, default=42 | Deterministic PRNG seed for the random Gaussian sketch. |
| verbose | int, default=0 | Verbosity level. |

#### `GFCF.fit`

Fit the GF-CF graph filter model on the user-item interaction matrix.

```python
from rusket.recommenders.gfcf import GFCF.fit

GFCF.fit(interactions: 'Any' = None) -> 'GFCF'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix or numpy.ndarray, optional | Interaction matrix of shape ``(n_users, n_items)``. If None, uses the matrix prepared by :meth:`from_transactions`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| GFCF |  | The fitted recommender instance. |

---

#### `GFCF.recommend_batch`

Recommend top-N items for a batch of users.

```python
from rusket.recommenders.gfcf import GFCF.recommend_batch

GFCF.recommend_batch(user_ids: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | array-like of int | Sequence of zero-based user indices. |
| n | int, default=10 | Number of recommendations per user. |
| exclude_seen | bool, default=True | Whether to mask items each user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays padded with ``-1`` and ``-inf``. |

---

#### `GFCF.recommend_from_items`

Recommend top-N items from an unordered basket or weighted item history.

```python
from rusket.recommenders.gfcf import GFCF.recommend_from_items

GFCF.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | 1-D array-like of int | Zero-based item indices in the query basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude items present in ``items``. |
| weights | 1-D array-like of float, optional | Optional finite weights aligned with ``items``. Duplicate items sum their weights when provided, and are deduplicated with weight ``1.0`` otherwise. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `GFCF.recommend_items`

Recommend top-N items for a single user.

```python
from rusket.recommenders.gfcf import GFCF.recommend_items

GFCF.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to mask items the user already interacted with. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

#### `GFCF.score_candidates`

Compute exact GF-CF scores for an explicit list of candidate items.

```python
from rusket.recommenders.gfcf import GFCF.score_candidates

GFCF.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | 1-D array-like of int | Candidate item indices; output preserves exact input order and duplicates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `GFCF.similar_items`

Return the top-N most similar items to ``item_id``.

```python
from rusket.recommenders.gfcf import GFCF.similar_items

GFCF.similar_items(item_id: 'int', n: 'int' = 10, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` excluding ``item_id``. |

---

#### `GFCF.similar_items_batch`

Return top-N similar items for a batch of query items.

```python
from rusket.recommenders.gfcf import GFCF.similar_items_batch

GFCF.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | 1-D array-like of int | Zero-based item indices. |
| n | int, default=10 | Number of neighbors per query item. |
| active_items | array-like, optional | Optional allow-list or boolean mask restricting eligible neighbors. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays of shape ``(len(item_ids), n)`` padded with ``-1`` and ``-inf``. |

---

---

### `CoVisitation`

Multi-event, time-decayed, popularity-debiased sparse Co-Visitation recommender.

Implements the sparse top-K co-visitation blueprint popularized by Kaggle
OTTO and KDD Cup winning pipelines — entirely in parallel pure Rust with
zero GPU requirement.

```python
from rusket.recommenders.covisit import CoVisitation

CoVisitation(max_time_gap: 'float' = 86400.0, time_decay: "Literal['inverse', 'exponential']" = 'inverse', time_decay_tau: 'float' = 3600.0, recency_half_life: 'float' = 0.0, alpha: 'float' = 0.5, beta: 'float' = 0.5, top_k_neighbors: 'int' = 50, max_session_len: 'int' = 50, symmetric: 'bool' = False, event_weights: 'dict[tuple[Any, Any], float] | None' = None, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| max_time_gap | float, default=86400.0 | Maximum allowed gap between paired events in the same session (``<= 0`` disables). |
| time_decay | {"inverse", "exponential"}, default="inverse" | Pairwise time decay kernel. |
| time_decay_tau | float, default=3600.0 | Decay scale parameter in the same units as timestamps. |
| recency_half_life | float, default=0.0 | Half-life for global recency decay relative to the latest timestamp (``<= 0`` disables). |
| alpha | float, default=0.5 | Source item degree debiasing exponent ``d_i^alpha``. |
| beta | float, default=0.5 | Target item degree debiasing exponent ``d_j^beta``. |
| top_k_neighbors | int, default=50 | Maximum co-visited neighbors retained per item row. |
| max_session_len | int, default=50 | Cap pair generation to the newest ``max_session_len`` events per session. |
| symmetric | bool, default=False | If ``True``, accumulate undirected pairs ``(i, j)`` and ``(j, i)``. |
| event_weights | dict[tuple[str \| int, str \| int], float], optional | Optional ``(src_event, dst_event) -> weight`` multipliers. |

#### `CoVisitation.apply_prior`

Blend a directed :class:`SparsePrior` into this fitted model in place.

```python
from rusket.recommenders.covisit import CoVisitation.apply_prior

CoVisitation.apply_prior(prior: 'SparsePrior', weight: 'float' = 0.2, row_norm: 'str | None' = None, *, top_k: 'int | None' = None, preserve_empty_prior_rows: 'bool' = True) -> 'CoVisitation'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| prior | SparsePrior | Directed sparse prior graph aligned with this model's item universe. |
| weight | float, default=0.2 | Blending coefficient in ``[0.0, 1.0]`` assigned to ``prior``. |
| row_norm | {"none", "l1", "l2"} \| None, default=None | Optional assertion validated against ``prior.row_norm``. When ``None``, the normalization baked into ``prior`` is used directly. |
| top_k | int \| None, default=None | Optional per-row neighbor cap after blending. |
| preserve_empty_prior_rows | bool, default=True | If ``True``, keep CF rows unscaled where the prior has no outgoing edges. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| CoVisitation |  | ``self`` with the blended sparse matrix installed. |

---

#### `CoVisitation.explain`

Explain the predicted score for ``item_id`` given ``history``.

When :meth:`apply_prior` has been called, relation provenance from the attached
:class:`SparsePrior` is automatically populated on each contribution.

```python
from rusket.recommenders.covisit import CoVisitation.explain

CoVisitation.explain(history: 'Sequence[Any]', item_id: 'Any', *, top_k: 'int' = 5, history_times: 'Sequence[float] | None' = None, history_events: 'Sequence[Any] | None' = None, sort_by_abs: 'bool' = True) -> 'ScoreExplanation'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| history | Sequence[Any] | Ordered session item labels. |
| item_id | Any | Target item label to explain. |
| top_k | int, default=5 | Maximum number of contributing history items returned. |
| history_times | Sequence[float] \| None, default=None | Optional timestamps aligned with ``history``. |
| history_events | Sequence[Any] \| None, default=None | Optional event labels aligned with ``history``. |
| sort_by_abs | bool, default=True | Sort contributions by descending absolute value when ``True``, else signed value. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ScoreExplanation |  | Exact additive score attribution with ``.to_dict()`` JSON serialization. |

---

#### `CoVisitation.export_neighbors`

Export the top-N neighbors for every item as a pandas DataFrame.

```python
from rusket.recommenders.covisit import CoVisitation.export_neighbors

CoVisitation.export_neighbors(n: 'int' = 10, *, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None, include_labels: 'bool' = True) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n | int, default=10 | Maximum number of neighbors exported per item. |
| active_items | Sequence[Any] \| set[Any] \| frozenset[Any] \| numpy.ndarray \| None, default=None | Optional allowlist of eligible item labels or boolean mask of length ``n_items``. |
| include_labels | bool, default=True | Map integer indices through the fitted item vocabulary when ``True``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with columns ``["item_id", "neighbor_id", "score"]``. |

---

#### `CoVisitation.fit`

Fit the sparse top-K Co-Visitation index in parallel Rust.

```python
from rusket.recommenders.covisit import CoVisitation.fit

CoVisitation.fit(sessions: 'Sequence[Sequence[Any]] | None' = None, *, session_times: 'Sequence[Sequence[float]] | None' = None, session_events: 'Sequence[Sequence[Any]] | None' = None) -> 'CoVisitation'
```

---

#### `CoVisitation.rank_candidates`

Rank an explicit sequence of candidate items by descending co-visitation score.

```python
from rusket.recommenders.covisit import CoVisitation.rank_candidates

CoVisitation.rank_candidates(history: 'Sequence[Any]', candidate_ids: 'Sequence[Any]', *, history_times: 'Sequence[float] | None' = None, history_events: 'Sequence[Any] | None' = None, n: 'int | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| history | Sequence[Any] | Ordered session item labels. |
| candidate_ids | Sequence[Any] | Candidate item labels to score and rank. |
| history_times | Sequence[float] \| None, default=None | Optional timestamps aligned with ``history``. |
| history_events | Sequence[Any] \| None, default=None | Optional event labels aligned with ``history``. |
| n | int \| None, default=None | Optional cap on returned candidates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[numpy.ndarray, numpy.ndarray] |  | ``(ranked_items, ranked_scores)`` sorted by descending score (stable tie breaking). |

---

#### `CoVisitation.recommend_batch`

Recommend top-N items for a batch of histories in parallel Rust.

```python
from rusket.recommenders.covisit import CoVisitation.recommend_batch

CoVisitation.recommend_batch(histories: 'Sequence[Sequence[Any]]', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None) -> 'tuple[list[list[Any]], np.ndarray]'
```

---

#### `CoVisitation.recommend_from_items`

Recommend top-N completion items from an unordered or weighted item basket.

```python
from rusket.recommenders.covisit import CoVisitation.recommend_from_items

CoVisitation.recommend_from_items(items: 'Sequence[Any]', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Sequence[float] | None' = None, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None, positive_only: 'bool' = True) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[Any] | Basket item labels. Unknown items are skipped. |
| n | int, default=10 | Maximum number of items to return. |
| exclude_seen | bool, default=True | Exclude basket items from recommendations. |
| weights | Sequence[float] \| None, default=None | Optional weights aligned with ``items``. When omitted, duplicate items are deduplicated with unit weight; when supplied, duplicate weights are summed. |
| active_items | Sequence[Any] \| set[Any] \| frozenset[Any] \| numpy.ndarray \| None, default=None | Optional allowlist of eligible item labels or boolean mask of length ``n_items``. |
| positive_only | bool, default=True | When ``True``, return only strictly positive scores. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[numpy.ndarray, numpy.ndarray] |  | ``(items, scores)`` arrays sorted by descending score. |

---

#### `CoVisitation.recommend_items`

Recommend top-N next items given a session history.

```python
from rusket.recommenders.covisit import CoVisitation.recommend_items

CoVisitation.recommend_items(history: 'Sequence[Any]', n: 'int' = 10, *, history_times: 'Sequence[float] | None' = None, history_events: 'Sequence[Any] | None' = None, exclude_seen: 'bool' = True, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| history | Sequence[Any] | Ordered session item labels. |
| n | int, default=10 | Number of items to recommend. |
| history_times | Sequence[float] \| None, default=None | Optional timestamps aligned with ``history``. |
| history_events | Sequence[Any] \| None, default=None | Optional event labels aligned with ``history``. |
| exclude_seen | bool, default=True | Exclude items present in ``history`` from recommendations. |
| active_items | Sequence[Any] \| set[Any] \| frozenset[Any] \| numpy.ndarray \| None, default=None | Optional allowlist of eligible item labels or boolean mask of length ``n_items``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[numpy.ndarray, numpy.ndarray] |  | ``(items, scores)`` arrays sorted by descending score. |

---

#### `CoVisitation.recommend_table`

Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

```python
from rusket.recommenders.covisit import CoVisitation.recommend_table

CoVisitation.recommend_table(histories: 'Sequence[Sequence[Any]]', n: 'int' = 10, *, users: 'Sequence[Any] | None' = None, exclude_seen: 'bool' = True, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None) -> 'Any'
```

---

#### `CoVisitation.score_candidates`

Score an explicit sequence of candidate item labels for a session history.

```python
from rusket.recommenders.covisit import CoVisitation.score_candidates

CoVisitation.score_candidates(history: 'Sequence[Any]', candidate_ids: 'Sequence[Any]', *, history_times: 'Sequence[float] | None' = None, history_events: 'Sequence[Any] | None' = None) -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| history | Sequence[Any] | Ordered session item labels. |
| candidate_ids | Sequence[Any] | Candidate item labels to score. Unknown items receive score ``0.0``. |
| history_times | Sequence[float] \| None, default=None | Optional timestamps aligned with ``history``. |
| history_events | Sequence[Any] \| None, default=None | Optional event labels aligned with ``history``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| numpy.ndarray |  | 1-D ``float32`` array aligned with ``candidate_ids``. |

---

#### `CoVisitation.similar_items`

Return top-N co-visited neighbor items for ``item_id``.

```python
from rusket.recommenders.covisit import CoVisitation.similar_items

CoVisitation.similar_items(item_id: 'Any', n: 'int' = 5, *, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

---

#### `CoVisitation.similar_items_batch`

Return top-N co-visited neighbors for a batch of items.

```python
from rusket.recommenders.covisit import CoVisitation.similar_items_batch

CoVisitation.similar_items_batch(item_ids: 'Sequence[Any]', n: 'int' = 5, *, active_items: 'Sequence[Any] | set[Any] | frozenset[Any] | np.ndarray | None' = None) -> 'tuple[list[list[Any]], np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | Sequence[Any] | Query item labels. Unknown labels produce empty rows. |
| n | int, default=5 | Maximum neighbors per query item. |
| active_items | Sequence[Any] \| set[Any] \| frozenset[Any] \| numpy.ndarray \| None, default=None | Optional allowlist of eligible item labels or boolean mask of length ``n_items``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[list[list[Any]], numpy.ndarray] |  | ``(neighbor_lists, scores)`` aligned with ``item_ids``. |

---

---

### `ItemKNN`

Ultra-fast Sparse Item-Item K-Nearest Neighbors Recommender.

Computes an item-item similarity matrix and only retains the top-K neighbors
per item. Similarity methods include BM25, TF-IDF, Cosine, or unweighted Count.

```python
from rusket.recommenders.item_knn import ItemKNN

ItemKNN(method: "Literal['bm25', 'tfidf', 'cosine', 'count']" = 'bm25', k: 'int' = 20, bm25_k1: 'float' = 1.2, bm25_b: 'float' = 0.75, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any')
```

#### `ItemKNN.apply_prior`

Blend a directed :class:`SparsePrior` into the similarity graph in place.

Updates ``w_indptr``, ``w_indices``, and ``w_data`` in place so ONNX
export and persistence stay consistent, and records ``prior`` for
relation provenance during :meth:`explain`.

```python
from rusket.recommenders.item_knn import ItemKNN.apply_prior

ItemKNN.apply_prior(prior: 'Any', weight: 'float' = 0.2, row_norm: 'str | None' = None) -> 'ItemKNN'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| prior | SparsePrior | Directed sparse typed item-item prior graph aligned with this catalog. |
| weight | float, default=0.2 | Convex blend weight in ``[0.0, 1.0]`` assigned to ``prior``. |
| row_norm | {"none", "l1", "l2"} or None, default=None | Optional per-row normalization applied after blending. ``None`` keeps the exact convex combination with the prior's baked-in normalization. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ItemKNN |  | ``self``, updated in place. |

---

#### `ItemKNN.explain`

Explain a predicted item score as additive history-item contributions.

```python
from rusket.recommenders.item_knn import ItemKNN.explain

ItemKNN.explain(user_or_items: 'Any', item_id: 'int', *, top_k: 'int' = 5, weights: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int or Sequence[int] or np.ndarray | Internal user index, or an ad-hoc sequence of seed item indices. |
| item_id | int | Target internal item index to explain. |
| top_k | int, default=5 | Maximum number of contributing history items to return. |
| weights | Sequence[float] or np.ndarray, optional | Optional per-item weights when ``user_or_items`` is a sequence of items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ScoreExplanation |  | Exact additive score attribution with optional prior relation provenance. |

---

#### `ItemKNN.fit`

Fit the ItemKNN model.

```python
from rusket.recommenders.item_knn import ItemKNN.fit

ItemKNN.fit(interactions: 'Any' = None) -> 'ItemKNN'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse.csr_matrix, optional | A sparse matrix of shape (n_users, n_items). If None, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ItemKNN |  | The fitted model. |

---

#### `ItemKNN.recommend_from_items`

Recommend top-N items from an ad-hoc item basket or weighted history.

```python
from rusket.recommenders.item_knn import ItemKNN.recommend_from_items

ItemKNN.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices representing the seed basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude seed ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Optional finite per-item weights aligned with ``items``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `ItemKNN.recommend_items`

Top-N items for a user.

```python
from rusket.recommenders.item_knn import ItemKNN.recommend_items

ItemKNN.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | The user ID to generate recommendations for. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `ItemKNN.score_candidates`

Score an explicit list of candidate item IDs for a user.

```python
from rusket.recommenders.item_knn import ItemKNN.score_candidates

ItemKNN.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Predicted scores aligned 1:1 with ``candidate_ids``. |

---

#### `ItemKNN.similar_items`

Return the top-N most similar items to ``item_id`` from the similarity graph.

Retains strictly positive finite similarities, excludes ``item_id``, and
breaks ties deterministically by ascending item ID.

```python
from rusket.recommenders.item_knn import ItemKNN.similar_items

ItemKNN.similar_items(item_id: 'int', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Zero-based item index. |
| n | int, default=10 | Number of similar items to return. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted descending by score with ascending item-ID tie breaking. |

---

#### `ItemKNN.similar_items_batch`

Return top-N similar items for a batch of query item IDs.

```python
from rusket.recommenders.item_knn import ItemKNN.similar_items_batch

ItemKNN.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |
| n | int, default=10 | Number of neighbors returned per query item. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(neighbor_ids, neighbor_scores)`` of shape ``(len(item_ids), n)`` with dtypes ``(int32, float32)``, padded with ``-1`` and ``-inf``. |

---

---

### `UserKNN`

User-Based K-Nearest Neighbors Recommender.

Computes a user-user similarity matrix and recommends items that similar
users have interacted with. Similarity methods include BM25, TF-IDF,
Cosine, or unweighted Count.

```python
from rusket.recommenders.user_knn import UserKNN

UserKNN(method: "Literal['bm25', 'tfidf', 'cosine', 'count']" = 'cosine', k: 'int' = 20, bm25_k1: 'float' = 1.2, bm25_b: 'float' = 0.75, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any')
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| method | {'bm25', 'tfidf', 'cosine', 'count'}, default='cosine' | Weighting scheme applied to the interaction matrix before computing user-user similarity. |
| k | int, default=20 | Number of nearest neighbors to retain per user. |
| bm25_k1 | float, default=1.2 | BM25 term-frequency saturation parameter (only used when method='bm25'). |
| bm25_b | float, default=0.75 | BM25 length-normalization parameter (only used when method='bm25'). |
| verbose | int, default=0 | Verbosity level. |

#### `UserKNN.fit`

Fit the UserKNN model.

```python
from rusket.recommenders.user_knn import UserKNN.fit

UserKNN.fit(interactions: 'Any' = None) -> 'UserKNN'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse.csr_matrix, optional | A sparse matrix of shape (n_users, n_items). If None, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| UserKNN |  | The fitted model. |

---

#### `UserKNN.recommend_from_items`

Recommend top-N items by matching an ad-hoc basket against fitted users.

Finds up to ``k`` users with highest positive overlap against the seed
items and aggregates their interaction rows.

```python
from rusket.recommenders.user_knn import UserKNN.recommend_from_items

UserKNN.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices representing the seed basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude seed ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Optional finite per-item weights aligned with ``items``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `UserKNN.recommend_items`

Top-N items for a user based on similar users.

```python
from rusket.recommenders.user_knn import UserKNN.recommend_items

UserKNN.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | The user ID to generate recommendations for. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `UserKNN.score_candidates`

Score an explicit list of candidate item IDs for a user.

```python
from rusket.recommenders.user_knn import UserKNN.score_candidates

UserKNN.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Predicted scores aligned 1:1 with ``candidate_ids``. |

---

---

### `FPMC`

Factorizing Personalized Markov Chains (FPMC) model for sequential recommendation.

FPMC combines Matrix Factorization (modeling user preferences) and Markov Chains
(modeling sequential transitions between items). It is highly effective for tasks
where both personal taste and sequential behavior matter (e.g., next-basket delivery).

```python
from rusket.sequential.fpmc import FPMC

FPMC(factors: 'int' = 64, learning_rate: 'float' = 0.05, regularization: 'float' = 0.01, iterations: 'int' = 150, seed: 'int' = 42, time_aware: 'bool' = False, max_time_steps: 'int' = 256, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors (default: 64). |
| learning_rate | float | SGD learning rate (default: 0.05). |
| regularization | float | L2 regularization weight (default: 0.01). |
| iterations | int | Number of passes over the transitions (default: 150). |
| seed | int | Random seed for sampling (default: 42). |
| verbose | bool | Whether to print training progress (default: False). |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `FPMC.fit`

Fit the FPMC model to a list of sequential interactions.

```python
from rusket.sequential.fpmc import FPMC.fit

FPMC.fit(sequences: 'list[list[int]] | None' = None, timestamps: 'list[list[int]] | None' = None, n_items: 'int | None' = None) -> 'FPMC'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| sequences | list of list of int, optional | List of item sequences, where each sequence belongs to a unique user. Users are assigned IDs from 0 to len(sequences)-1. If None, uses data prepared by ``from_transactions()``. |
| timestamps | list of list of int, optional | Corresponding unix timestamps for sequences if time_aware is True. |
| n_items | int \| None | Maximum number of items. If None, it is inferred from data. |

---

#### `FPMC.recommend_items`

Top-N sequential items for a user.

```python
from rusket.sequential.fpmc import FPMC.recommend_items

FPMC.recommend_items(user_id: 'int', timestamp: 'int | None' = None, n: 'int' = 10, exclude_seen: 'bool' = True) -> 'tuple[Any, Any]'
```

---

---

### `GRU4Rec`

Weight-tied 1-layer GRU sequential next-item predictor written in pure Rust.

Supports:
- Position-0 cold-start prediction from an empty prefix ``[]`` via a learned ``BOS`` token.
- Typed / heterogeneous sequence events (non-target auxiliary tokens condition ``h_t`` and
  receive BPTT gradients without entering the target softmax or top-K output).
- Native binary ``EOS`` stop-probability head via :meth:`predict_end_probability`.
- Single- or multi-slot categorical header context conditioning
  ``h_0 = user_emb[u] + sum_k context_emb_k[c_k]`` with per-slot ``context_dropout``.
- Warm-starting from a previously fitted :class:`GRU4Rec` model (transfers GRU weights,
  EOS head, target/aux embeddings, users, and context slots matched by name and label).
- Optional symmetric per-row INT8 quantization (:meth:`quantize_int8`) and ONNX export.

```python
from rusket.sequential.gru4rec import GRU4Rec

GRU4Rec(factors: 'int' = 64, max_seq: 'int' = 32, epochs: 'int' = 10, batch_size: 'int' = 64, learning_rate: 'float' = 0.003, weight_decay: 'float' = 0.0001, n_negatives: 'int' = 256, sampled_softmax_threshold: 'int' = 1024, unknown_dropout: 'float' = 0.05, context_dropout: 'float' = 0.15, max_grad_norm: 'float' = 5.0, min_item_groups: 'int' = 1, min_user_groups: 'int' = 1, seed: 'int' = 42, verbose: 'int' = 0, *, predict_end: 'bool' = True, target_event_type: 'Any' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int, default=64 | Embedding and GRU hidden dimension. |
| max_seq | int, default=32 | Maximum history prefix length (older items are dropped). |
| epochs | int, default=10 | Number of training epochs. |
| batch_size | int, default=64 | Mini-batch size of prefix examples per AdamW step. |
| learning_rate | float, default=0.003 | AdamW learning rate. |
| weight_decay | float, default=1e-4 | Decoupled AdamW weight decay coefficient. |
| n_negatives | int, default=256 | Number of negative samples used when sampled softmax is active. |
| sampled_softmax_threshold | int, default=1024 | Switch from full softmax to sampled softmax when ``n_items > threshold``. |
| unknown_dropout | float, default=0.05 | Probability of masking an input token to ``UNK`` during training. |
| context_dropout | float, default=0.15 | Probability of independently dropping user and context slots during training. |
| max_grad_norm | float, default=5.0 | Global L2 gradient clipping threshold (``<= 0`` disables clipping). |
| min_item_groups | int, default=1 | Minimum distinct sequences/groups a target item must appear in to enter the vocab. |
| min_user_groups | int, default=1 | Minimum distinct sequences/groups a user must appear in to enter the vocab. |
| predict_end | bool, default=True | Whether to train a binary ``EOS`` stop-probability head alongside next-item prediction. |
| target_event_type | Any, optional | When sequences contain ``(event_type, value)`` tuples, only tokens matching this event type enter the target prediction loss and output head; all other event types act as conditioning-only auxiliary tokens. |
| seed | int, default=42 | Deterministic PRNG seed. |

#### `GRU4Rec.fit`

Fit the pure-Rust GRU4Rec model.

```python
from rusket.sequential.gru4rec import GRU4Rec.fit

GRU4Rec.fit(sequences: 'Sequence[Sequence[Any]] | None' = None, *, users: 'Sequence[Any] | None' = None, contexts: 'Any' = None, groups: 'Sequence[Any] | None' = None, warm_start: 'GRU4Rec | None' = None, target_event_type: 'Any' = None) -> 'GRU4Rec'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| sequences | sequence of sequences, optional | Training sequences of items or ``(event_type, value)`` tuples when ``target_event_type`` is specified. When omitted, uses data loaded via :meth:`from_transactions`. |
| users | sequence, optional | Per-sequence user IDs (optional conditioning / cold-start). |
| contexts | sequence or mapping, optional | Per-sequence context labels (single-slot list), row-oriented list of ``{slot: value}`` dicts, or column-oriented ``{slot: [values...]}`` dict. |
| groups | sequence, optional | Per-sequence group IDs used for ``min_item_groups`` / ``min_user_groups``. |
| warm_start | GRU4Rec, optional | Previously fitted model with the same ``factors`` to transfer weights from. |
| target_event_type | Any, optional | Event type tag treated as target items when sequences contain ``(event_type, value)`` pairs. |

---

#### `GRU4Rec.predict_end_probabilities`

Predict termination probabilities in ``[0.0, 1.0]`` for a batch of prefixes.

```python
from rusket.sequential.gru4rec import GRU4Rec.predict_end_probabilities

GRU4Rec.predict_end_probabilities(sequences: 'Sequence[Sequence[Any]]', *, users: 'Sequence[Any] | None' = None, contexts: 'Any' = None) -> 'np.ndarray'
```

---

#### `GRU4Rec.predict_end_probability`

Predict the probability in ``[0.0, 1.0]`` that the session ends after ``prefix``.

```python
from rusket.sequential.gru4rec import GRU4Rec.predict_end_probability

GRU4Rec.predict_end_probability(prefix: 'Sequence[Any] | None' = None, *, sequence: 'Sequence[Any] | None' = None, user: 'Any' = None, context: 'Any' = None, contexts: 'Mapping[str, Any] | Sequence[Any] | None' = None) -> 'float'
```

---

#### `GRU4Rec.quantize_int8`

Quantize embeddings and GRU matrices to symmetric per-row INT8 for CPU serving.

```python
from rusket.sequential.gru4rec import GRU4Rec.quantize_int8

GRU4Rec.quantize_int8(*, inplace: 'bool' = False) -> 'GRU4Rec'
```

---

#### `GRU4Rec.recommend_batch`

Recommend top-N next target items for a batch of prefix sequences in parallel Rust.

```python
from rusket.sequential.gru4rec import GRU4Rec.recommend_batch

GRU4Rec.recommend_batch(sequences: 'Sequence[Sequence[Any]]', n: 'int' = 10, *, users: 'Sequence[Any] | None' = None, contexts: 'Any' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'tuple[list[list[Any]], np.ndarray]'
```

---

#### `GRU4Rec.recommend_items`

Recommend top-N next target items for a single prefix (may be empty ``[]``).

```python
from rusket.sequential.gru4rec import GRU4Rec.recommend_items

GRU4Rec.recommend_items(sequence: 'Sequence[Any] | None' = None, n: 'int' = 10, *, prefix: 'Sequence[Any] | None' = None, user: 'Any' = None, context: 'Any' = None, contexts: 'Mapping[str, Any] | Sequence[Any] | None' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

---

#### `GRU4Rec.recommend_table`

Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

Directly queryable in DuckDB SQL via ``FROM recs JOIN products USING (item_id)``.

```python
from rusket.sequential.gru4rec import GRU4Rec.recommend_table

GRU4Rec.recommend_table(sequences: 'Sequence[Sequence[Any]]', n: 'int' = 10, *, users: 'Sequence[Any] | None' = None, contexts: 'Any' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'Any'
```

---

---

### `NextItemTransition`

Multi-order distance-decayed transition recommender with cold-start profiles.

Combines:
- Distance-decayed Markov transitions over the latest ``window`` items (``1 / distance^decay``).
- Optional position-specific first-item anchor transitions.
- Recurring item & user group eligibility filtering (``min_item_groups``, ``min_user_groups``).
- Hierarchical recency-decayed cold-start backoff profiles and Reciprocal-Rank Fusion
  (RRF) secondary context boosts for empty prefixes (``[]``).
- Active-catalog filtering at inference time.
- Empirical sequence termination estimator (:meth:`predict_end_probability`).

```python
from rusket.sequential.transition import NextItemTransition

NextItemTransition(window: 'int' = 4, distance_decay: 'float' = 1.0, first_item_weight: 'float' = 0.0, anchor_positions: 'int' = 3, user_weight: 'float' = 0.5, context_weight: 'float' = 0.2, start_weight: 'float' = 0.05, popularity_weight: 'float' = 0.01, min_item_groups: 'int' = 1, min_user_groups: 'int' = 1, recency_half_life: 'float' = 90.0, profile_top_k: 'int' = 20, verbose: 'int' = 0, user_purchase_weight: 'float' = 0.0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| window | int, default=4 | Look-back window length for Markov transitions. |
| distance_decay | float, default=1.0 | Decay exponent ``p`` in ``1 / distance^p``. |
| first_item_weight | float, default=0.0 | Weight for ``(position, first_item) -> next`` anchor transitions. |
| anchor_positions | int, default=3 | Number of follow-up positions covered by first-item anchors. |
| user_weight | float, default=0.50 | Weight on user start-item distribution prior. |
| context_weight | float, default=0.20 | Weight on context start-item distribution prior. |
| start_weight | float, default=0.05 | Weight on global start-item distribution prior. |
| popularity_weight | float, default=0.01 | Weight on global item popularity prior. |
| min_item_groups | int, default=1 | Minimum distinct groups an item must appear in to be eligible. |
| min_user_groups | int, default=1 | Minimum distinct groups a user must appear in to be eligible. |
| recency_half_life | float, default=90.0 | Half-life for exponential recency decay in days (when timestamps are datetimes) or native numeric units. |
| profile_top_k | int, default=20 | Maximum items stored per cold-start profile key. |
| user_purchase_weight | float, default=0.0 | Weight on user full-history purchase-share lift over transition candidates for non-empty prefixes. Must be finite and ``>= 0.0``. |

#### `NextItemTransition.fit`

Fit the pure-Rust multi-order transition model.

```python
from rusket.sequential.transition import NextItemTransition.fit

NextItemTransition.fit(sequences: 'Sequence[Sequence[Any]] | None' = None, *, users: 'Sequence[Any] | None' = None, contexts: 'Sequence[Any] | None' = None, groups: 'Sequence[Any] | None' = None, timestamps: 'Sequence[float] | None' = None, profile_tiers: 'Sequence[tuple[int, Sequence[str | None]]] | None' = None, boost_profiles: 'Sequence[tuple[float, int, Sequence[str | None]]] | None' = None, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'NextItemTransition'
```

---

#### `NextItemTransition.predict_end_probabilities`

Estimate termination probabilities in ``[0, 1]`` for a batch of prefixes.

```python
from rusket.sequential.transition import NextItemTransition.predict_end_probabilities

NextItemTransition.predict_end_probabilities(sequences: 'Sequence[Sequence[Any]]', *, contexts: 'Sequence[Any] | None' = None) -> 'np.ndarray'
```

---

#### `NextItemTransition.predict_end_probability`

Estimate the probability in ``[0, 1]`` that the sequence ends after ``sequence``.

```python
from rusket.sequential.transition import NextItemTransition.predict_end_probability

NextItemTransition.predict_end_probability(sequence: 'Sequence[Any]', *, context: 'Any' = None) -> 'float'
```

---

#### `NextItemTransition.recommend_batch`

Recommend top-N next items for a batch of prefix sequences in parallel Rust.

```python
from rusket.sequential.transition import NextItemTransition.recommend_batch

NextItemTransition.recommend_batch(sequences: 'Sequence[Sequence[Any]]', n: 'int' = 10, *, users: 'Sequence[Any] | None' = None, contexts: 'Sequence[Any] | None' = None, profiles: 'Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None' = None, boosts: 'Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'tuple[list[list[Any]], np.ndarray]'
```

---

#### `NextItemTransition.recommend_items`

Recommend top-N next items for a single prefix sequence (may be empty ``[]``).

```python
from rusket.sequential.transition import NextItemTransition.recommend_items

NextItemTransition.recommend_items(sequence: 'Sequence[Any]', n: 'int' = 10, *, user: 'Any' = None, context: 'Any' = None, profile: 'Mapping[str, Any] | Sequence[str | None] | None' = None, boost: 'Mapping[str, Any] | Sequence[str | None] | None' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

---

#### `NextItemTransition.recommend_table`

Return recommendations as a zero-copy Arrow PyCapsule :class:`rusket.Table`.

```python
from rusket.sequential.transition import NextItemTransition.recommend_table

NextItemTransition.recommend_table(sequences: 'Sequence[Sequence[Any]]', n: 'int' = 10, *, users: 'Sequence[Any] | None' = None, contexts: 'Sequence[Any] | None' = None, profiles: 'Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None' = None, boosts: 'Sequence[Mapping[str, Any] | Sequence[str | None] | None] | None' = None, exclude_seen: 'bool' = False, active_items: 'Sequence[Any] | set[Any] | None' = None) -> 'Any'
```

---

#### `NextItemTransition.set_active_items`

Update or clear the default active-catalog filter.

```python
from rusket.sequential.transition import NextItemTransition.set_active_items

NextItemTransition.set_active_items(active_items: 'Sequence[Any] | set[Any] | None') -> 'None'
```

---

---

### `SVD`

Funk SVD collaborative filtering model.

Biased matrix factorization trained with SGD:
    r̂_ui = μ + b_u + b_i + p_u · q_i

```python
from rusket.recommenders.svd import SVD

SVD(factors: 'int' = 64, learning_rate: 'float' = 0.005, regularization: 'float' = 0.02, iterations: 'int' = 20, seed: 'int' = 42, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Number of latent factors. |
| learning_rate | float | SGD learning rate. |
| regularization | float | L2 regularisation weight. |
| iterations | int | Number of SGD epochs. |
| seed | int | Random seed for reproducibility. |
| verbose | int | Verbosity level (0 = silent, 1+ = progress). |
| use_cuda | bool | If True, use CUDA acceleration (CuPy or PyTorch) for recommendation scoring. Falls back to CPU if no CUDA backend found. Default False. |

#### `SVD.batch_recommend`

Top-N items for all users efficiently computed in parallel.

```python
from rusket.recommenders.svd import SVD.batch_recommend

SVD.batch_recommend(n: 'int' = 10, exclude_seen: 'bool' = True, format: 'str' = 'polars', *, active_items: 'Any | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n | int | Number of items per user. |
| exclude_seen | bool | Whether to filter already-seen items. |
| format | str | Output format: "polars" or "pandas". |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| DataFrame |  | A DataFrame with columns ``user_id``, ``item_id``, and ``score``. |

---

#### `SVD.fit`

Fit the model to the user-item interaction matrix.

```python
from rusket.recommenders.svd import SVD.fit

SVD.fit(interactions: 'Any' = None) -> 'SVD'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse matrix, np.ndarray, pd.DataFrame, or polars DataFrame, optional | User-item interaction matrix with explicit ratings. If None, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self |  |  |

---

#### `SVD.predict`

Predict the rating for a user-item pair.

```python
from rusket.recommenders.svd import SVD.predict

SVD.predict(user_id: 'int', item_id: 'int') -> 'float'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | User index. |
| item_id | int | Item index. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| float |  | Predicted rating. |

---

#### `SVD.recommend_items`

Top-N items for a user.

```python
from rusket.recommenders.svd import SVD.recommend_items

SVD.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | User index. |
| n | int | Number of items to recommend. |
| exclude_seen | bool | Whether to filter already-seen items. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | (item_ids, scores) |

---

#### `SVD.recommend_users`

Top-N users for an item.

```python
from rusket.recommenders.svd import SVD.recommend_users

SVD.recommend_users(item_id: 'int', n: 'int' = 10) -> 'tuple[Any, Any]'
```

---

---

### `LightGCN`

LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

A state-of-the-art collaborative filtering model that propagates embeddings
over the user–item bipartite graph without non-linear transformations.

Typical training time on ml-100k: < 0.5s/epoch.

```python
from rusket.recommenders.lightgcn import LightGCN

LightGCN(factors: 'int' = 64, k_layers: 'int' = 3, learning_rate: 'float' = 0.001, lambda_: 'float' = 0.0001, ssl_ratio: 'float' = 0.0, ssl_temp: 'float' = 0.2, ssl_weight: 'float' = 0.1, iterations: 'int' = 20, seed: 'int | None' = None, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Embedding dimensionality (latent factors). |
| k_layers | int | Number of graph-propagation layers (1–4). |
| learning_rate | float | Adam learning rate. |
| lambda\_ | float | L2 regularization coefficient. |
| iterations | int | Number of training epochs. |
| seed | int or None | Seed for reproducible training. |
| verbose | int | Print training progress. |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `LightGCN.fit`

Fit the model to a user-item interaction matrix.

```python
from rusket.recommenders.lightgcn import LightGCN.fit

LightGCN.fit(interactions: 'Any' = None) -> 'LightGCN'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse.csr_matrix or numpy.ndarray, optional | A sparse or dense user-item interaction matrix. If None, uses data prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| LightGCN |  | The fitted model. |

---

#### `LightGCN.recommend_items`

Top-N items for a user.

```python
from rusket.recommenders.lightgcn import LightGCN.recommend_items

LightGCN.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Original user ID (before encoding). |
| n | int, default=10 | Number of recommendations. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score with ascending internal item-ID tie breaking. |

---

---

### `LightFM`

Hybrid collaborative filtering with user and item side features in pure Rust.

Supports **WARP**, **BPR**, and **Logistic** losses with AdaGrad optimization.
Computes folded ``(user_factors, item_factors, user_biases, item_biases)`` so
serving, DuckDB ``recommend_table()``, and ONNX export are instant.

Unlike legacy Cython ``lightfm``, requires zero C compiler and runs cleanly
on Python 3.10–3.14 and NumPy 2.x.

```python
from rusket.recommenders.lightfm import LightFM

LightFM(factors: 'int' = 32, loss: "Literal['warp', 'bpr', 'logistic']" = 'warp', learning_rate: 'float' = 0.05, user_alpha: 'float' = 0.0, item_alpha: 'float' = 0.0, max_sampled: 'int' = 10, epochs: 'int' = 20, seed: 'int' = 42, verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int, default=32 | Latent embedding dimension. |
| loss | {"warp", "bpr", "logistic"}, default="warp" | Training objective. |
| learning_rate | float, default=0.05 | AdaGrad learning rate. |
| user_alpha | float, default=0.0 | L2 regularization on user feature embeddings. |
| item_alpha | float, default=0.0 | L2 regularization on item feature embeddings. |
| max_sampled | int, default=10 | Maximum negative samples per positive for WARP loss. |
| epochs | int, default=20 | Number of training epochs. |
| seed | int, default=42 | Deterministic PRNG seed. |

#### `LightFM.fit`

Fit LightFM on a user-item interaction CSR matrix and optional sparse side features.

```python
from rusket.recommenders.lightfm import LightFM.fit

LightFM.fit(interactions: 'Any' = None, *, user_features: 'Any' = None, item_features: 'Any' = None) -> 'LightFM'
```

---

#### `LightFM.recommend_cold_user`

Score all items for an unseen cold-start user from raw side features.

```python
from rusket.recommenders.lightfm import LightFM.recommend_cold_user

LightFM.recommend_cold_user(feature_indices: 'np.ndarray | list[int]', feature_values: 'np.ndarray | list[float] | None' = None, n: 'int' = 10) -> 'tuple[np.ndarray, np.ndarray]'
```

---

#### `LightFM.recommend_items`

Return top-N items and scores for a known user index.

```python
from rusket.recommenders.lightfm import LightFM.recommend_items

LightFM.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

---

---

### `SASRec`

SASRec – Self-Attentive Sequential Recommendation.

Applies a causal Transformer to user interaction sequences to predict
the next item. Significantly outperforms Markov-chain methods like FPMC
on long sequences.

```python
from rusket.sequential.sasrec import SASRec

SASRec(factors: 'int' = 64, n_layers: 'int' = 2, max_seq: 'int' = 50, learning_rate: 'float' = 0.0005, lambda_: 'float | None' = None, iterations: 'int' = 20, seed: 'int | None' = None, time_aware: 'bool' = False, max_time_steps: 'int' = 256, verbose: 'int' = 0, use_cuda: 'bool | None' = None, n_heads: 'int' = 1, dropout: 'float' = 0.0, n_negatives: 'int' = 16, gbce_t: 'float' = 0.75, weight_decay: 'float | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Embedding dimensionality. |
| n_layers | int | Number of Transformer blocks. |
| n_heads | int, default=1 | Number of attention heads (must divide ``factors``). |
| max_seq | int | Maximum input sequence length (older items are dropped). |
| dropout | float, default=0.0 | Dropout probability applied inside Transformer blocks. |
| learning_rate | float | AdamW learning rate (decays during training). |
| lambda\_ | float | Legacy L2 regularization coefficient. |
| weight_decay | float, default=1e-4 | Decoupled AdamW weight decay coefficient. |
| n_negatives | int, default=16 | Number of negative samples per positive position for gBCE loss. |
| gbce_t | float, default=0.75 | gBCE calibration parameter in ``[0.0, 1.0]``. |
| iterations | int | Number of training epochs. |
| seed | int or None | Seed for reproducibility. |
| time_aware | bool | If true, incorporates timestamp deltas into sequential modeling. |
| max_time_steps | int | Maximum number of time bins (e.g. days) to consider for time-awareness. |
| verbose | int | Print epoch progress. |
| use_cuda | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `SASRec.fit`

```python
from rusket.sequential.sasrec import SASRec.fit

SASRec.fit(sequences: 'list[list[int]] | None' = None, timestamps: 'list[list[int]] | None' = None) -> 'SASRec'
```

---

#### `SASRec.recommend_items`

Top-N items for a user or an ad-hoc sequence.

```python
from rusket.sequential.sasrec import SASRec.recommend_items

SASRec.recommend_items(user_id: 'int | list[Any]', timestamps: 'list[int] | None' = None, n: 'int' = 10, exclude_seen: 'bool' = True) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int or list[int] | The ID of the user (implicitly 0 to len(sequences)-1 from fit), or a list of items representing an ad-hoc sequence. |
| timestamps | list[int], optional | Corresponding unix timestamps if user_id is a list of items and time_aware=True. |
| n | int, default=10 | Number of recommendations. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

---

### `BERT4Rec`

BERT4Rec: Sequential Recommendation with Bidirectional Attention.

Unlike SASRec, which uses causal (left-to-right) attention, BERT4Rec uses
bidirectional attention to learn sequence representations, trained via a Cloze
(Masked Item Prediction) objective.

```python
from rusket.sequential.bert4rec import BERT4Rec

BERT4Rec(factors: 'int' = 64, n_layers: 'int' = 2, max_seq: 'int' = 50, mask_prob: 'float' = 0.2, learning_rate: 'float' = 0.001, lambda_: 'float | None' = None, iterations: 'int' = 20, seed: 'int | None' = None, verbose: 'int' = 0, use_cuda: 'bool | None' = None, n_heads: 'int' = 1, dropout: 'float' = 0.0, n_negatives: 'int' = 16, gbce_t: 'float' = 0.75, weight_decay: 'float | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int | Embedding dimensionality (latent factors). |
| n_layers | int | Number of transformer blocks. |
| n_heads | int, default=1 | Number of attention heads (must divide ``factors``). |
| max_seq | int | Maximum sequence length to consider. |
| dropout | float, default=0.0 | Dropout probability applied inside Transformer blocks. |
| mask_prob | float, default=0.2 | Probability of masking an item during the Cloze task training. |
| learning_rate | float | AdamW learning rate. |
| lambda\_ | float | Legacy L2 regularization coefficient. |
| weight_decay | float, default=1e-4 | Decoupled AdamW weight decay coefficient. |
| n_negatives | int, default=16 | Number of negative samples per masked position for gBCE loss. |
| gbce_t | float, default=0.75 | gBCE calibration parameter in ``[0.0, 1.0]``. |
| iterations | int | Number of training epochs. |
| seed | int or None | Seed for reproducible training. |
| verbose | int | Print training progress. |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `BERT4Rec.fit`

Fit the model to a list of item sequences.

```python
from rusket.sequential.bert4rec import BERT4Rec.fit

BERT4Rec.fit(sequences: 'Sequence[Sequence[Any]] | None' = None) -> 'BERT4Rec'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| sequences | list of list of items, optional | Each inner list represents a user's chronological interaction history. If None, uses data prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| BERT4Rec |  | The fitted model. |

---

#### `BERT4Rec.recommend_items`

Top-N next-item recommendations for a user ID or interaction sequence.

```python
from rusket.sequential.bert4rec import BERT4Rec.recommend_items

BERT4Rec.recommend_items(sequence_or_user: 'Sequence[Any] | int', n: 'int' = 10, exclude_seen: 'bool' = True) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| sequence_or_user | Sequence[Any] \| int | Either a user ID (0 to ``len(sequences) - 1`` from :meth:`fit`) or a sequence representing the user's recent interaction history. |
| n | int, default=10 | Number of recommendations. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score. |

---

---

### `PopularityRecommender`

Recommend items by global popularity (interaction count).

A non-personalised baseline that ranks every item by the total number
of interactions it received.  Useful as a sanity-check baseline when
evaluating more sophisticated models.

```python
from rusket.recommenders.popularity import PopularityRecommender

PopularityRecommender(verbose: 'int' = 0, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| verbose | int, default=0 | Verbosity level. |

#### `PopularityRecommender.fit`

Fit the model by counting interactions per item.

```python
from rusket.recommenders.popularity import PopularityRecommender.fit

PopularityRecommender.fit(interactions: 'Any' = None) -> 'PopularityRecommender'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | sparse matrix or numpy array, optional | User-item interaction matrix.  If *None*, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| PopularityRecommender |  | The fitted model. |

---

#### `PopularityRecommender.recommend_from_items`

Return top-N popular items, optionally excluding ``items`` and inactive items.

```python
from rusket.recommenders.popularity import PopularityRecommender.recommend_from_items

PopularityRecommender.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices treated as already seen when ``exclude_seen=True``. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Validated if provided (unused by global popularity ranking). |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending popularity with ascending item-ID tie breaking. |

---

#### `PopularityRecommender.recommend_items`

Return the *n* most popular items for a user.

```python
from rusket.recommenders.popularity import PopularityRecommender.recommend_items

PopularityRecommender.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal user index. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending popularity with ascending item-ID tie breaking. |

---

#### `PopularityRecommender.score_candidates`

Return global popularity scores for an explicit list of candidates.

```python
from rusket.recommenders.popularity import PopularityRecommender.score_candidates

PopularityRecommender.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Popularity scores aligned 1:1 with ``candidate_ids``. |

---

---

### `ContentBased`

Content-based recommender using TF-IDF vectorization and cosine similarity.

Recommends items similar to a given item based on textual features
(descriptions, tags, genres, etc.).

```python
from rusket.recommenders.content_based import ContentBased

ContentBased(max_features: 'int' = 5000, ngram_range: 'tuple[int, int]' = (1, 2), **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| max_features | int, default=5000 | Maximum number of TF-IDF features to extract. |
| ngram_range | tuple[int, int], default=(1, 2) | Range of n-grams for TF-IDF vectorisation. |

#### `ContentBased.fit`

Compute TF-IDF vectors and the pairwise cosine similarity matrix (Rust-accelerated).

```python
from rusket.recommenders.content_based import ContentBased.fit

ContentBased.fit() -> 'ContentBased'
```

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ContentBased |  | The fitted model. |

---

#### `ContentBased.recommend_similar`

Find the *n* most similar items to a given item.

```python
from rusket.recommenders.content_based import ContentBased.recommend_similar

ContentBased.recommend_similar(item: 'Any', n: 'int' = 10) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item | Any | Item ID (as it appeared in ``item_col`` of the source DataFrame). |
| n | int, default=10 | Number of similar items to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, similarity_scores)`` sorted by descending similarity. |

---

---

### `HybridRecommender`

Weighted ensemble of multiple recommendation models.

Blends the output of several pre-fitted models by combining their
``recommend_items`` scores with configurable weights.

```python
from rusket.recommenders.hybrid import HybridRecommender

HybridRecommender(models_and_weights: 'list[tuple[Any, float]]') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| models_and_weights | list[tuple[Any, float]] | List of ``(model, weight)`` pairs.  Each model must implement ``recommend_items(user_id, n, exclude_seen) -> (ids, scores)``. |

#### `HybridRecommender.fit`

No-op — constituent models must be pre-fitted.

```python
from rusket.recommenders.hybrid import HybridRecommender.fit

HybridRecommender.fit() -> 'HybridRecommender'
```

---

#### `HybridRecommender.recommend_items`

Blend recommendations from all constituent models.

For each model, requests a large candidate set (``n * 3``), maps item
scores into a shared score vector, applies the weight, and returns the
top-*n* from the blended result.

```python
from rusket.recommenders.hybrid import HybridRecommender.recommend_items

HybridRecommender.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal user index. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude items already seen. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, blended_scores)`` sorted by descending score. |

---

---

### `RuleBasedRecommender`

A recommender that injects explicit business rules or curated lists.

Rules can be defined as a mapping from item to a list of associated items,
or as a pandas DataFrame containing antecedent, consequent, and optionally score.

This class integrates perfectly with ``HybridRecommender``, allowing you to
blend business logic with algorithmic models like ALS or BPR.

```python
from rusket.recommenders.rules import RuleBasedRecommender

RuleBasedRecommender(rules: 'dict[Any, list[Any]] | pd.DataFrame', antecedent_col: 'str' = 'antecedent', consequent_col: 'str' = 'consequent', score_col: 'str | None' = 'score', default_score: 'float' = 1.0, verbose: 'int' = 0, **kwargs: 'Any')
```

#### `RuleBasedRecommender.fit`

Builds the item-to-item recommendation matrix based on the provided explicit rules.

```python
from rusket.recommenders.rules import RuleBasedRecommender.fit

RuleBasedRecommender.fit(interactions: 'Any' = None) -> 'RuleBasedRecommender'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | scipy.sparse.csr_matrix, optional | A sparse matrix of shape (n_users, n_items). If None, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| RuleBasedRecommender |  | The fitted model. |

---

#### `RuleBasedRecommender.recommend_from_items`

Recommend top-N items from an ad-hoc item basket under the rule graph.

```python
from rusket.recommenders.rules import RuleBasedRecommender.recommend_from_items

RuleBasedRecommender.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices representing the seed basket or history. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude seed ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Optional finite per-item weights aligned with ``items``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `RuleBasedRecommender.recommend_items`

Top-N items for a user based on explicit rules.

```python
from rusket.recommenders.rules import RuleBasedRecommender.recommend_items

RuleBasedRecommender.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | The user ID to generate recommendations for. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score with ascending item-ID tie breaking (strictly positive scores only). |

---

#### `RuleBasedRecommender.score_candidates`

Score an explicit list of candidate item IDs under the rule matrix.

```python
from rusket.recommenders.rules import RuleBasedRecommender.score_candidates

RuleBasedRecommender.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Predicted scores aligned 1:1 with ``candidate_ids``. |

---

---

### `NMF`

Non-negative Matrix Factorization for collaborative filtering.

Decomposes the user-item interaction matrix **R** into two non-negative
matrices **W** (users × factors) and **H** (factors × items) such that
``R ≈ W @ H``.  The multiplicative update rules guarantee non-negativity
without a projection step.

```python
from rusket.recommenders.nmf import NMF

NMF(factors: 'int' = 64, iterations: 'int' = 100, regularization: 'float' = 0.01, seed: 'int' = 42, verbose: 'int' = 0, use_cuda: 'bool | None' = None, **kwargs: 'Any') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | int, default=64 | Number of latent factors. |
| iterations | int, default=100 | Number of multiplicative update iterations. |
| regularization | float, default=0.01 | L2 regularisation penalty applied to both W and H. |
| seed | int, default=42 | Random seed for initialisation. |
| verbose | int, default=0 | Verbosity level. |
| use_gpu | bool | If True, use GPU acceleration (CuPy or PyTorch) for recommendation. Falls back to CPU if no GPU backend found. Default False. |

#### `NMF.fit`

Fit via multiplicative update rules (Rust-accelerated).

```python
from rusket.recommenders.nmf import NMF.fit

NMF.fit(interactions: 'Any' = None) -> 'NMF'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| interactions | sparse matrix or numpy array, optional | User-item interaction matrix.  If *None*, uses the matrix prepared by ``from_transactions()``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| NMF |  | The fitted model. |

---

#### `NMF.recommend_items`

Top-N items for a user via W @ H^T.

```python
from rusket.recommenders.nmf import NMF.recommend_items

NMF.recommend_items(user_id: 'int', n: 'int' = 10, exclude_seen: 'bool' = True, *, active_items: 'Any | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal user index. |
| n | int, default=10 | Number of items to return. |
| exclude_seen | bool, default=True | Whether to exclude already-seen items. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` sorted by descending score with ascending item-ID tie breaking. |

---

---

### `SparsePrior`

Directed sparse typed item-item prior graph backed by pure Rust.

Supports multi-relation edge provenance, deterministic duplicate aggregation,
and per-row normalization (``"none"``, ``"l1"``, or ``"l2"``).

```python
from rusket.recommenders.graph_prior import SparsePrior

SparsePrior(inner: 'Any', item_labels: 'Sequence[Any] | None' = None) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| inner | rusket._rusket.SparsePrior | Underlying Rust prior object. |
| item_labels | Sequence[Any] \| None, optional | Optional external item labels indexed by contiguous item ID ``0..n_items``. |

#### `SparsePrior.relations_for_edge`

Return typed relation names attached to directed edge ``src -> dst``.

```python
from rusket.recommenders.graph_prior import SparsePrior.relations_for_edge

SparsePrior.relations_for_edge(src: 'Any', dst: 'Any') -> 'list[str]'
```

---

#### `SparsePrior.to_csr`

Return underlying CSR arrays ``(indptr_i64, indices_i32, data_f32)``.

```python
from rusket.recommenders.graph_prior import SparsePrior.to_csr

SparsePrior.to_csr() -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'
```

---

#### `SparsePrior.to_json_str`

Serialize the underlying Rust prior graph and relation names to JSON.

```python
from rusket.recommenders.graph_prior import SparsePrior.to_json_str

SparsePrior.to_json_str() -> 'str'
```

---

---

### `ScoreExplanation`

Additive explanation of a predicted item score over history items.

```python
from rusket.recommenders.graph_prior import ScoreExplanation

ScoreExplanation(item_id: 'int', item_label: 'Any', total_score: 'float', bias: 'float', residual: 'float', contributions: 'tuple[ItemContribution, ...]' = ()) -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Internal contiguous integer index of the explained target item. |
| item_label | Any | External item label (falls back to ``item_id`` when no label map is present). |
| total_score | float | Full predicted score before top-``k`` truncation of ``contributions``. |
| bias | float | Additive bias term. |
| residual | float | Remainder so ``total_score ≈ bias + sum(c.contribution for c in contributions) + residual``. |
| contributions | tuple[ItemContribution, ...] | Top-``k`` contributing history items in ranked order. |

#### `ScoreExplanation.to_dict`

Serialize this explanation to a JSON-safe dictionary.

```python
from rusket.recommenders.graph_prior import ScoreExplanation.to_dict

ScoreExplanation.to_dict() -> 'dict[str, Any]'
```

---

---

### `ItemContribution`

Single history item's additive contribution to an item-item score.

```python
from rusket.recommenders.graph_prior import ItemContribution

ItemContribution(item_id: 'int', item_label: 'Any', history_weight: 'float', edge_weight: 'float', contribution: 'float', relations: 'tuple[str, ...]' = ()) -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Internal contiguous integer index of the contributing history item. |
| item_label | Any | External item label (falls back to ``item_id`` when no label map is present). |
| history_weight | float | Effective weight applied to the history item. |
| edge_weight | float | Model edge weight ``W[item_id, target_item]``. |
| contribution | float | Additive contribution ``history_weight * edge_weight``. |
| relations | tuple[str, ...] | Typed prior relation names associated with the edge ``(item_id, target_item)``. |

#### `ItemContribution.to_dict`

Serialize this contribution to a JSON-safe dictionary.

```python
from rusket.recommenders.graph_prior import ItemContribution.to_dict

ItemContribution.to_dict() -> 'dict[str, Any]'
```

---

---

### `FactorExplanation`

Additive explanation of a latent-factor dot-product score.

```python
from rusket.recommenders.graph_prior import FactorExplanation

FactorExplanation(item_id: 'int', item_label: 'Any', total_score: 'float', bias: 'float', residual: 'float', contributions: 'tuple[FactorContribution, ...]' = ()) -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Internal contiguous integer index of the explained target item. |
| item_label | Any | External item label (falls back to ``item_id`` when no label map is present). |
| total_score | float | Full predicted score including ``bias``. |
| bias | float | Additive bias term. |
| residual | float | Remainder so ``total_score ≈ bias + sum(c.contribution for c in contributions) + residual``. |
| contributions | tuple[FactorContribution, ...] | Top-``k`` contributing latent factors in ranked order. |

#### `FactorExplanation.to_dict`

Serialize this factor explanation to a JSON-safe dictionary.

```python
from rusket.recommenders.graph_prior import FactorExplanation.to_dict

FactorExplanation.to_dict() -> 'dict[str, Any]'
```

---

---

### `FactorContribution`

Single latent factor's additive contribution to a dot-product score.

```python
from rusket.recommenders.graph_prior import FactorContribution

FactorContribution(factor_index: 'int', user_value: 'float', item_value: 'float', contribution: 'float') -> None
```

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| factor_index | int | Latent factor coordinate index. |
| user_value | float | User latent coordinate value. |
| item_value | float | Item latent coordinate value. |
| contribution | float | Additive contribution ``user_value * item_value``. |

#### `FactorContribution.to_dict`

Serialize this factor contribution to a JSON-safe dictionary.

```python
from rusket.recommenders.graph_prior import FactorContribution.to_dict

FactorContribution.to_dict() -> 'dict[str, Any]'
```

---

---

## `ImplicitRecommender` — Shared Serving Contract

All implicit collaborative-filtering recommenders inherit these serving, ranking, export, and explanation methods from `ImplicitRecommender`.

### `ImplicitRecommender.score_candidates`

Score an explicit 1-D sequence of candidate item IDs, preserving order and duplicates.

```python
from rusket.model._recommender import ImplicitRecommender.score_candidates

ImplicitRecommender.score_candidates(user_id: 'int', candidate_ids: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | Internal item indices in ``[0, n_items)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray of float32 |  | Predicted scores aligned 1:1 with ``candidate_ids``. |

---

### `ImplicitRecommender.rank_candidates`

Score and rank an explicit list of candidate item IDs for a user.

Filters out non-finite scores and breaks ties deterministically by
ascending candidate item ID.

```python
from rusket.model._recommender import ImplicitRecommender.rank_candidates

ImplicitRecommender.rank_candidates(user_id: 'int', candidate_ids: 'Any', n: 'int | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Internal zero-based user index. |
| candidate_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |
| n | int or None, default=None | Maximum number of ranked candidates to return. ``None`` returns all finite candidates. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking. |

---

### `ImplicitRecommender.recommend_from_items`

Recommend top-N items from an ad-hoc item basket or weighted history.

For factor models, computes a weighted average of ``item_factors[items]``
and scores all eligible catalog items. Duplicate ``items`` are deduplicated
when ``weights`` is ``None`` and summed when ``weights`` is provided.

```python
from rusket.model._recommender import ImplicitRecommender.recommend_from_items

ImplicitRecommender.recommend_from_items(items: 'Any', n: 'int' = 10, exclude_seen: 'bool' = True, *, weights: 'Any | None' = None, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| items | Sequence[int] or np.ndarray | Internal item indices representing the seed basket or history. |
| n | int, default=10 | Number of recommendations to return. |
| exclude_seen | bool, default=True | Whether to exclude the seed ``items`` from results. |
| weights | Sequence[float] or np.ndarray, optional | Optional finite per-item weights aligned with ``items``. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids_int32, scores_float32)`` sorted by descending score with ascending item-ID tie breaking. |

---

### `ImplicitRecommender.similar_items_batch`

Find the top-N most similar items for a batch of query item IDs.

```python
from rusket.model._recommender import ImplicitRecommender.similar_items_batch

ImplicitRecommender.similar_items_batch(item_ids: 'Any', n: 'int' = 10, *, active_items: 'Any | None' = None) -> 'tuple[Any, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_ids | Sequence[int] or np.ndarray | 1-D sequence of internal item indices in ``[0, n_items)``. |
| n | int, default=10 | Number of neighbors returned per query item. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal item indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(neighbor_ids, neighbor_scores)`` of shape ``(len(item_ids), n)`` with dtypes ``(int32, float32)``, padded with ``-1`` and ``-inf``. |

---

### `ImplicitRecommender.export_neighbors`

Export the top-N nearest neighbors for every item as a pandas DataFrame.

```python
from rusket.model._recommender import ImplicitRecommender.export_neighbors

ImplicitRecommender.export_neighbors(n: 'int' = 10, *, active_items: 'Any | None' = None, include_labels: 'bool' = True) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n | int, default=10 | Maximum number of neighbors to export per item. |
| active_items | Iterable[int], optional | Optional allowlist of eligible internal neighbor item indices. |
| include_labels | bool, default=True | Map integer indices through ``_item_labels`` when available. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pandas.DataFrame |  | DataFrame with columns ``["item_id", "neighbor_id", "score"]``. |

---

### `ImplicitRecommender.explain`

Explain a predicted score by attributing it to latent factors.

```python
from rusket.model._recommender import ImplicitRecommender.explain

ImplicitRecommender.explain(user_or_items: 'Any', item_id: 'int', *, top_k: 'int' = 5) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_or_items | int or Sequence[int] | Internal zero-based user index (item-item models also accept a basket of items). |
| item_id | int | Internal zero-based item index. |
| top_k | int, default=5 | Maximum number of contributing latent factors to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| FactorExplanation |  | Exact additive latent-factor attribution with bias and residual. |

**Raises**

| Exception | Condition |
| --- | --- |
| RuntimeError |  | If the model has not been fitted. |
| NotImplementedError |  | If the model does not expose latent factors and does not override this method. |

---

## Analytics & Utilities

### `Table`

In-memory Arrow table exposed via `__arrow_c_stream__` and `__arrow_c_schema__`.

Works with Pandas 3.0+, Polars, PyArrow, DuckDB, and any Arrow PyCapsule consumer
with zero required Python dependencies.

```python
from rusket._rusket import Table

Table(*args, **kwargs)
```

---

### `score_potential`

Cross-selling potential scores — shape ``(n_users, n_items)`` or ``(n_users, len(target_categories))``.

Items the user has already interacted with are masked to ``-inf``.

```python
from rusket.recommenders.recommend import score_potential

score_potential(user_history: 'list[list[int]]', model: 'Any', target_categories: 'list[int] | None' = None) -> 'np.ndarray'
```

---

### `similar_items`

Find the most similar items to a given item ID based on latent factors.

Computes cosine similarity between the specified item's latent vector
and all other item vectors in the ``item_factors`` matrix. Ties break
deterministically by ascending item index.

```python
from rusket._internal.similarity import similar_items

similar_items(model: 'SupportsItemFactors', item_id: 'int', n: 'int' = 5, *, active_mask: 'np.ndarray | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | SupportsItemFactors | A fitted model instance with an ``item_factors`` property. |
| item_id | int | The internal integer index of the target item. |
| n | int, default=5 | Number of most similar items to return. |
| active_mask | np.ndarray of bool, optional | Optional 1-D boolean mask of length ``n_items`` where ``True`` marks eligible items. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, cosine_similarities)`` sorted in descending order with ascending item-ID tie breaking. |

---

### `find_substitutes`

Substitute/cannibalizing products via negative association rules.

Items with high individual support but low co-occurrence (lift < 1.0)
likely cannibalize each other.

```python
from rusket._internal.analytics import find_substitutes

find_substitutes(rules_df: 'pd.DataFrame', max_lift: 'float' = 0.8) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| rules_df |  | DataFrame output from ``rusket.association_rules``. |
| max_lift |  | Upper bound for lift; lift < 1.0 implies negative correlation. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame sorted ascending by lift (most severe cannibalization first). |  |  |

---

### `customer_saturation`

Customer saturation by unique items/categories bought, split into deciles.

```python
from rusket._internal.analytics import customer_saturation

customer_saturation(df: 'pd.DataFrame', user_col: 'str', category_col: 'str | None' = None, item_col: 'str | None' = None) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | Interaction DataFrame. |
| user_col |  | Column identifying the user. |
| category_col |  | Category column (optional; at least one of category/item required). |
| item_col |  | Item column (optional). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame with ``unique_count``, ``saturation_pct``, and ``decile`` columns. |  |  |

---

### `export_item_factors`

Exports latent item factors as a DataFrame or Arrow table for Vector DBs.

This format is ideal for ingesting into FAISS, Pinecone, or Qdrant for
Retrieval-Augmented Generation (RAG) and semantic search.

```python
from rusket.export.factors import export_item_factors

export_item_factors(model: 'SupportsItemFactors', include_labels: 'bool' = True, normalize: 'bool' = False, format: 'str' = 'pandas') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | SupportsItemFactors | A fitted model instance with an ``item_factors`` property. |
| include_labels | bool, default=True | Whether to include the string item labels (if available from the model's fitting method). |
| normalize | bool, default=False | Whether to L2-normalize the factors before export. |
| format | str, default="pandas" | The output format to return. One of ``"pandas"``, ``"polars"``, ``"arrow"``, or ``"spark"``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| Any |  | A DataFrame (or ``pyarrow.Table``) where each row is an item with columns ``item_id``, optionally ``item_label``, and ``vector``. |

**Examples**

```python
>>> model = rusket.ALS(factors=32).fit(interactions)
>>> df = rusket.export_item_factors(model)
>>> # Ingest into FAISS / Pinecone / Qdrant
>>> vectors = np.stack(df["vector"].values)
```

---

### `export_user_factors`

Exports latent user factors as a DataFrame or Arrow table.

```python
from rusket.export.factors import export_user_factors

export_user_factors(model: 'SupportsUserFactors', include_labels: 'bool' = True, normalize: 'bool' = False, format: 'str' = 'pandas') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | SupportsUserFactors | A fitted model instance with a ``user_factors`` property. |
| include_labels | bool, default=True | Whether to include the string user labels (if available). |
| normalize | bool, default=False | Whether to L2-normalize the factors before export. |
| format | str, default="pandas" | The output format to return. One of ``"pandas"``, ``"polars"``, ``"arrow"``, or ``"spark"``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| Any |  | A DataFrame (or ``pyarrow.Table``) where each row is a user with columns ``user_id``, optionally ``user_label``, and ``vector``. |

---

### `export_vectors`

Upload factor vectors to a vector database.

The backend is **auto-detected** from the ``client`` object type.

```python
from rusket.export.vector_export import export_vectors

export_vectors(factors: 'np.ndarray', client: 'Any', collection_name: 'str' = 'item_factors', *, ids: 'list[Any] | np.ndarray | None' = None, payloads: 'list[dict[str, Any]] | None' = None, batch_size: 'int' = 1000, recreate: 'bool | None' = None, **kwargs: 'Any') -> 'int'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | ndarray of shape (n, d) | The latent factor matrix (e.g. ``model.item_factors``). |
| client |  | An initialized vector DB client or database connection:  - ``qdrant_client.QdrantClient`` - ``meilisearch.Client`` - ``psycopg2.connection`` or ``psycopg.Connection`` (pgvector) - ``chromadb.Client`` / ``chromadb.PersistentClient`` - ``pinecone.Index`` - ``weaviate.Client`` / ``weaviate.WeaviateClient`` - ``pymilvus.Collection`` - ``elasticsearch.Elasticsearch`` / ``opensearchpy.OpenSearch`` - ``pymongo.database.Database`` (MongoDB Atlas) - ``lancedb.DBConnection`` - ``typesense.Client`` |
| collection_name | str | Target collection/index/table name. |
| ids | list or ndarray, optional | Point/document IDs. Defaults to ``range(n)``. |
| payloads | list[dict], optional | Optional metadata per vector (e.g. item names, categories). |
| batch_size | int | Upload batch size. |
| recreate | bool \| None, default=None | If True, drop and recreate the collection/table. Defaults to ``False`` for Meilisearch (to avoid wiping live indexes) and ``True`` for all other backends. |
| **kwargs |  | Backend-specific options (e.g. ``distance="Cosine"`` for Qdrant). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| int |  | Number of vectors uploaded. |

**Examples**

```python
pgvector (PostgreSQL)::

    import psycopg2
    conn = psycopg2.connect("dbname=mydb")
    rusket.export_vectors(model.item_factors, conn, "item_embeddings")

Qdrant::

    from qdrant_client import QdrantClient
    rusket.export_vectors(model.item_factors, QdrantClient("localhost"))

ChromaDB::

    import chromadb
    client = chromadb.PersistentClient("./chroma_db")
    rusket.export_vectors(model.item_factors, client, "items")
```

---

### `export_multi_vectors`

Upload multiple named vector spaces to a vector database.

Instead of fusing embeddings client-side, this exports each embedding
space as a separate named vector, allowing the database to handle
fusion / re-ranking at query time.

```python
from rusket.export.vector_export import export_multi_vectors

export_multi_vectors(named_vectors: 'dict[str, np.ndarray]', client: 'Any', collection_name: 'str' = 'item_factors', *, ids: 'list[Any] | np.ndarray | None' = None, payloads: 'list[dict[str, Any]] | None' = None, batch_size: 'int' = 1000, recreate: 'bool | None' = None, **kwargs: 'Any') -> 'int'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| named_vectors | dict[str, ndarray] | Mapping of vector space name → (n, d) embedding matrix. Example: ``{"cf": cf_factors, "semantic": text_vectors}``. All matrices must have the same number of rows. |
| client |  | An initialized vector DB client.  Only backends that natively support multiple vectors per point are accepted:  - ``qdrant_client.QdrantClient`` (named vectors) - ``meilisearch.Client`` (multiple embedders) - ``weaviate.WeaviateClient`` (named vectors, v4) |
| collection_name | str | Target collection / index name. |
| ids | list or ndarray, optional | Point / document IDs.  Defaults to ``range(n)``. |
| payloads | list[dict], optional | Optional metadata per vector. |
| batch_size | int | Upload batch size. |
| recreate | bool \| None, default=None | If True, drop and recreate the collection. Defaults to ``False`` for Meilisearch (to avoid wiping live indexes) and ``True`` for all other backends. |
| **kwargs |  | Backend-specific options (e.g. ``distance="Cosine"`` for Qdrant). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| int |  | Number of points uploaded. |

**Raises**

| Exception | Condition |
| --- | --- |
| ValueError |  | If *named_vectors* is empty or matrices have mismatched row counts. |
| NotImplementedError |  | If the detected backend does not support multi-vector storage. |

**Examples**

```python
Qdrant named vectors::

    from qdrant_client import QdrantClient
    rusket.export_multi_vectors(
        {"cf": model.item_factors, "semantic": text_vectors},
        QdrantClient("localhost"),
        "hybrid_items",
    )

Meilisearch multi-embedder::

    import meilisearch
    rusket.export_multi_vectors(
        {"cf": model.item_factors, "semantic": text_vectors},
        meilisearch.Client("http://localhost:7700"),
        "items",
    )
```

---

### `export_meilisearch`

Export one vector matrix to a Meilisearch ``userProvided`` embedder.

```python
from rusket.export.meilisearch import export_meilisearch

export_meilisearch(factors: 'Any', client: 'Any', collection_name: 'str' = 'item_factors', *, ids: 'Sequence[Any] | np.ndarray | None' = None, payloads: 'Sequence[Mapping[str, Any]] | None' = None, batch_size: 'int' = 1000, recreate: 'bool' = False, replace_documents: 'bool' = False, embedder_name: 'str' = 'default', primary_key: 'str' = 'id', wait: 'bool' = True, timeout_ms: 'int' = 30000, distributions: 'Mapping[str, Mapping[str, float]] | None' = None, filterable_attributes: 'Sequence[str] | None' = None, semantic_id_tokens: 'Sequence[Sequence[str]] | None' = None, semantic_id_field: 'str' = 'semantic_ids', mips_to_cosine: 'bool' = False, item_biases: 'Any | None' = None, max_norm: 'float | None' = None, headroom: 'float' = 1.05) -> 'int'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | Any | 2-D finite float matrix ``(n, d)``. |
| client | Any | Initialized Meilisearch client. |
| collection_name | str, default="item_factors" | Target Meilisearch index UID. |
| embedder_name | str, default="default" | Target embedder name. |
| mips_to_cosine | bool, default=False | Apply one catalog-wide MIPS-to-Cosine transform before batching. |
| item_biases | Any \| None, default=None | Optional 1-D item biases (requires ``mips_to_cosine=True``). |
| max_norm | float \| None, default=None | Optional precomputed norm bound ``M``. |
| headroom | float, default=1.05 | Safety multiplier applied when computing ``M`` automatically. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| int |  | Number of documents exported. |

---

### `export_meilisearch_multi`

Export multiple named ``userProvided`` embedders via merge by default.

```python
from rusket.export.meilisearch import export_meilisearch_multi

export_meilisearch_multi(named_vectors: 'Mapping[str, Any]', client: 'Any', collection_name: 'str', *, ids: 'Sequence[Any] | np.ndarray | None' = None, payloads: 'Sequence[Mapping[str, Any]] | None' = None, batch_size: 'int' = 1000, recreate: 'bool' = False, replace_documents: 'bool' = False, primary_key: 'str' = 'id', wait: 'bool' = True, timeout_ms: 'int' = 30000, distributions: 'Mapping[str, Mapping[str, float]] | None' = None, filterable_attributes: 'Sequence[str] | None' = None, semantic_id_tokens: 'Sequence[Sequence[str]] | None' = None, semantic_id_field: 'str' = 'semantic_ids') -> 'int'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| named_vectors | Mapping[str, Any] | Mapping of embedder name to 2-D finite float matrix ``(n, d)``. |
| client | Any | Initialized Meilisearch client. |
| collection_name | str | Target Meilisearch index UID. |
| ids, payloads, batch_size, recreate, replace_documents, primary_key, wait, |  |  |
| timeout_ms, distributions, filterable_attributes, semantic_id_tokens, |  |  |
| semantic_id_field |  | Optional export controls. Defaults to ``recreate=False`` and ``replace_documents=False`` (calls ``index.update_documents``). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| int |  | Number of documents exported. |

**Raises**

| Exception | Condition |
| --- | --- |
| ValueError |  | On empty, mismatched, non-finite inputs or incompatible embedders. |
| RuntimeError |  | If an awaited Meilisearch task fails or is canceled. |

---

### `export_meilisearch_dual_cf`

Export paired ``cf_mips`` and ``cf_cos`` embedders non-destructively.

```python
from rusket.export.meilisearch import export_meilisearch_dual_cf

export_meilisearch_dual_cf(client: 'Any', collection_name: 'str', item_factors: 'Any', *, ids: 'Sequence[Any] | np.ndarray | None' = None, payloads: 'Sequence[Mapping[str, Any]] | None' = None, item_biases: 'Any | None' = None, max_norm: 'float | None' = None, headroom: 'float' = 1.05, mips_embedder: 'str' = 'cf_mips', cos_embedder: 'str' = 'cf_cos', primary_key: 'str' = 'id', batch_size: 'int' = 1000, recreate: 'bool' = False, wait: 'bool' = True, timeout_ms: 'int' = 30000, filterable_attributes: 'Sequence[str] | None' = None) -> 'dict[str, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| client | Any | Initialized Meilisearch client. |
| collection_name | str | Target Meilisearch index UID. |
| item_factors | Any | 2-D finite float matrix ``(n_items, dim)``. |
| mips_embedder, cos_embedder | str | Embedder names for MIPS-to-Cosine retrieval and L2-normalized ``/similar``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| dict[str, Any] |  | ``{"count", "max_norm", "cf_mips_dim", "cf_cos_dim", "has_bias"}``. |

---

### `MeilisearchRetriever`

Coordinate non-destructive model syncing and hybrid Meilisearch retrieval.

```python
from rusket.export.meilisearch_retriever import MeilisearchRetriever

MeilisearchRetriever(client: 'Any', index_name: 'str', *, model: 'Any | None' = None, id_to_item_idx: 'Mapping[str, int] | None' = None, item_idx_to_id: 'Sequence[Any] | Mapping[int, Any] | None' = None, primary_key: 'str' = 'id', text_embedder: 'str | None' = None, cf_mips_embedder: 'str' = 'cf_mips', cf_cos_embedder: 'str' = 'cf_cos', rrf_k: 'float' = 60.0, timeout_ms: 'int' = 30000) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| client | Any | Initialized Meilisearch client. |
| index_name | str | Target Meilisearch index UID. |
| model | Any \| None, default=None | Fitted ``rusket`` recommender model. |
| id_to_item_idx | Mapping[str, int] \| None, default=None | Optional mapping from document IDs to 0-based model item indices. |
| item_idx_to_id | Sequence[Any] \| Mapping[int, Any] \| None, default=None | Optional inverse mapping from item indices to document IDs. |
| primary_key | str, default="id" | Index primary key field name. |
| text_embedder | str \| None, default=None | Optional semantic text embedder name. |
| cf_mips_embedder, cf_cos_embedder | str | Embedder names for MIPS-to-Cosine retrieval and ``/similar``. |
| rrf_k | float, default=60.0 | Reciprocal Rank Fusion smoothing constant. |
| timeout_ms | int, default=30_000 | Task wait timeout in milliseconds for ``sync_model``. |

#### `MeilisearchRetriever.recommend_hybrid`

Retrieve hybrid search + CF recommendations fused with RRF.

```python
from rusket.export.meilisearch_retriever import MeilisearchRetriever.recommend_hybrid

MeilisearchRetriever.recommend_hybrid(query: 'str', user_id_or_history: 'Any | None' = None, *, n: 'int' = 10, candidate_k: 'int' = 200, filter: 'str | list[Any] | None' = None, strategy: 'str' = 'rerank', query_text_vector: 'Any | None' = None, user_vector: 'Any | None' = None, rrf_weights: 'Sequence[float] | None' = None, exclude_seen: 'bool' = True, active_items: 'Sequence[Any] | None' = None) -> 'list[dict[str, Any]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| query | str | Keyword query string sent to Meilisearch. |
| user_id_or_history | Any \| None, default=None | Internal user ID or interaction history list. |
| n, candidate_k | int | Output limit and per-leg candidate pool size. |
| filter | str \| list[Any] \| None, default=None | Mandatory Meilisearch filter applied to every leg. |
| strategy | {"rerank", "multi_search"}, default="rerank" | ``"rerank"`` scores filtered hits via ``model.score_candidates`` or ``user_vector``; ``"multi_search"`` runs independent legs with *filter*. |
| query_text_vector, user_vector | Any \| None, default=None | Optional 1-D semantic query vector and raw CF user factor vector. |
| rrf_weights | Sequence[float] \| None, default=None | Optional per-leg weights for ``rrf_fuse``. |
| exclude_seen | bool, default=True | Exclude seen items from results. |
| active_items | Sequence[Any] \| None, default=None | Optional allow-list of external IDs or internal indices. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| list[dict[str, Any]] |  | Ranked list of ``{"id": doc_id, "score": float, "hit": dict}``. |

---

#### `MeilisearchRetriever.similar_items`

Retrieve similar items using the L2-normalized cosine CF embedder.

```python
from rusket.export.meilisearch_retriever import MeilisearchRetriever.similar_items

MeilisearchRetriever.similar_items(item_id: 'Any', *, n: 'int' = 10, embedder: 'str | None' = None, filter: 'str | list[Any] | None' = None) -> 'list[dict[str, Any]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | Any | Seed document ID. |
| n | int, default=10 | Maximum number of similar items to return. |
| embedder | str \| None, default=None | Target embedder name (defaults to ``self.cf_cos_embedder``). |
| filter | str \| list[Any] \| None, default=None | Optional Meilisearch filter expression. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| list[dict[str, Any]] |  | Ranked list of ``{"id": doc_id, "score": float, "hit": dict}``. |

**Raises**

| Exception | Condition |
| --- | --- |
| ValueError |  | If *embedder* equals ``self.cf_mips_embedder``. |

---

#### `MeilisearchRetriever.sync_model`

Non-destructively sync model vectors and metadata to Meilisearch.

```python
from rusket.export.meilisearch_retriever import MeilisearchRetriever.sync_model

MeilisearchRetriever.sync_model(model: 'Any | None' = None, *, ids: 'Sequence[Any] | np.ndarray | None' = None, payloads: 'Sequence[Mapping[str, Any]] | None' = None, text_vectors: 'Any | None' = None, text_embedder: 'str' = 'text', item_biases: 'Any | None' = None, max_norm: 'float | None' = None, headroom: 'float' = 1.05, semantic_id_tokens: 'Sequence[Sequence[str]] | None' = None, filterable_attributes: 'Sequence[str] | None' = None, batch_size: 'int' = 1000, wait: 'bool' = True) -> 'dict[str, Any]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| model | Any \| None, default=None | Optional model to sync (defaults to ``self.model``). |
| ids, payloads, filterable_attributes, batch_size, wait |  | Optional export controls (always merges via ``update_documents``). |
| text_vectors | Any \| None, default=None | Optional 2-D semantic embeddings stored under *text_embedder*. |
| text_embedder | str, default="text" | Embedder name for *text_vectors*. |
| item_biases, max_norm, headroom |  | Optional MIPS-to-Cosine controls for ``cf_mips``. |
| semantic_id_tokens | Sequence[Sequence[str]] \| None, default=None | Optional filterable semantic ID token lists (``"semantic_ids"``). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| dict[str, Any] |  | Summary with ``count``, ``embedders``, and optional CF metadata. |

---

---

### `EmbeddingAligner`

Weighted ridge projection aligning semantic embeddings into collaborative factor space.

Solves the regularized multivariate linear projection in ``f64`` inside Rust,
automatically choosing the primal or dual Cholesky formulation.

```python
from rusket.export.alignment import EmbeddingAligner

EmbeddingAligner(*, regularization: 'float' = 1.0, fit_intercept: 'bool' = True, normalize_weights: 'bool' = True) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| regularization | float, default=1.0 | Positive L2 ridge penalty ``lambda``. |
| fit_intercept | bool, default=True | Whether to fit an unregularized intercept vector. |
| normalize_weights | bool, default=True | Whether to rescale active sample weights to sum to ``n_effective``. |

#### `EmbeddingAligner.blend`

Project ``semantic_embeddings`` and blend with ``observed_factors``.

Uses empirical-Bayes shrinkage ``alpha = count / (count + prior_strength)``.
Rows with ``interaction_counts[i] == 0`` return the projected semantic vector
directly without reading ``observed_factors[i]`` (safe for ``NaN``/``Inf`` rows).
For already-aligned vectors, call :func:`blend_embeddings`.

```python
from rusket.export.alignment import EmbeddingAligner.blend

EmbeddingAligner.blend(observed_factors: 'Any', semantic_embeddings: 'Any', interaction_counts: 'Any', *, prior_strength: 'float' = 10.0) -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| observed_factors | array-like of shape (n_items, cf_dim) | Observed collaborative item factors (may contain ``NaN``/``Inf`` on zero-count rows). |
| semantic_embeddings | array-like of shape (n_items, semantic_dim) | Unprojected source embeddings to transform before blending. |
| interaction_counts | array-like of shape (n_items,) | Non-negative interaction counts per item. |
| prior_strength | float, default=10.0 | Shrinkage prior count strength ``>= 0``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Blended ``float32`` matrix of shape ``(n_items, cf_dim)``. |

---

#### `EmbeddingAligner.fit`

Fit the projection from ``semantic_embeddings`` to ``cf_factors``.

```python
from rusket.export.alignment import EmbeddingAligner.fit

EmbeddingAligner.fit(semantic_embeddings: 'Any', cf_factors: 'Any', *, weights: 'Any | None' = None) -> 'EmbeddingAligner'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| semantic_embeddings | array-like of shape (n_samples, semantic_dim) | Source content or LLM embeddings. |
| cf_factors | array-like of shape (n_samples, cf_dim) | Target collaborative filtering factors. |
| weights | array-like of shape (n_samples,) \| None, default=None | Optional non-negative sample weights (zero-weight rows are excluded). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| EmbeddingAligner |  | This fitted aligner instance. |

---

#### `EmbeddingAligner.fit_transform`

Fit on ``(semantic_embeddings, cf_factors)`` and return aligned factors.

```python
from rusket.export.alignment import EmbeddingAligner.fit_transform

EmbeddingAligner.fit_transform(semantic_embeddings: 'Any', cf_factors: 'Any', *, weights: 'Any | None' = None) -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| semantic_embeddings | array-like of shape (n_samples, semantic_dim) | Source embeddings. |
| cf_factors | array-like of shape (n_samples, cf_dim) | Target collaborative factors. |
| weights | array-like of shape (n_samples,) \| None, default=None | Optional non-negative sample weights. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Projected ``float32`` matrix of shape ``(n_samples, cf_dim)``. |

---

#### `EmbeddingAligner.transform`

Project ``semantic_embeddings`` into collaborative factor space.

```python
from rusket.export.alignment import EmbeddingAligner.transform

EmbeddingAligner.transform(semantic_embeddings: 'Any') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| semantic_embeddings | array-like of shape (n_samples, semantic_dim) | Source embeddings to project. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Projected ``float32`` matrix of shape ``(n_samples, cf_dim)``. |

---

---

### `align_embeddings`

Fit and return an :class:`EmbeddingAligner` projection model.

```python
from rusket.export.alignment import align_embeddings

align_embeddings(semantic_embeddings: 'Any', cf_factors: 'Any', *, weights: 'Any | None' = None, regularization: 'float' = 1.0, fit_intercept: 'bool' = True, normalize_weights: 'bool' = True) -> 'EmbeddingAligner'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| semantic_embeddings | array-like of shape (n_samples, semantic_dim) | Source content or LLM embeddings. |
| cf_factors | array-like of shape (n_samples, cf_dim) | Target collaborative filtering factors. |
| weights | array-like of shape (n_samples,) \| None, default=None | Optional non-negative sample weights. |
| regularization | float, default=1.0 | Positive L2 ridge penalty. |
| fit_intercept | bool, default=True | Whether to fit an unregularized intercept vector. |
| normalize_weights | bool, default=True | Whether to rescale active sample weights to sum to ``n_effective``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| EmbeddingAligner |  | Fitted aligner instance. |

---

### `blend_embeddings`

Blend ``observed_factors`` with pre-aligned ``aligned_factors``.

Rows with ``interaction_counts[i] == 0`` copy ``aligned_factors[i]`` directly
without reading ``observed_factors[i]`` (safe for ``NaN``/``Inf`` cold rows).

```python
from rusket.export.alignment import blend_embeddings

blend_embeddings(observed_factors: 'Any', aligned_factors: 'Any', interaction_counts: 'Any', *, prior_strength: 'float' = 10.0) -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| observed_factors | array-like of shape (n_items, dim) | Observed collaborative factors. |
| aligned_factors | array-like of shape (n_items, dim) | Already-aligned semantic embeddings. |
| interaction_counts | array-like of shape (n_items,) | Non-negative interaction counts per item. |
| prior_strength | float, default=10.0 | Shrinkage prior count strength ``>= 0``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Blended ``float32`` matrix of shape ``(n_items, dim)``. |

---

### `mips_to_cosine_items`

Transform item factor vectors into asymmetric MIPS-to-Cosine space.

```python
from rusket.export.alignment import mips_to_cosine_items

mips_to_cosine_items(item_factors: 'Any', *, item_biases: 'Any | None' = None, max_norm: 'float | None' = None, headroom: 'float' = 1.05) -> 'tuple[np.ndarray, float]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_factors | array-like of shape (n_items, dim) | Finite item factor matrix. |
| item_biases | array-like of shape (n_items,) \| None, default=None | Optional item bias terms appended before normalization. |
| max_norm | float \| None, default=None | Optional persisted catalog-wide norm bound ``M``. |
| headroom | float, default=1.05 | Safety multiplier ``>= 1.0`` used when computing ``M`` automatically. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, float] |  | ``(augmented_items, max_norm_used)`` where ``augmented_items`` has dtype ``float32`` and width ``dim + (2 if item_biases is not None else 1)``. |

---

### `mips_to_cosine_queries`

Transform 2-D user factor vectors into asymmetric MIPS-to-Cosine query space.

```python
from rusket.export.alignment import mips_to_cosine_queries

mips_to_cosine_queries(user_factors: 'Any', *, has_bias: 'bool' = False) -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_factors | array-like of shape (n_users, dim) | Finite 2-D user factor matrix. |
| has_bias | bool, default=False | Whether item vectors were augmented with item biases. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Augmented ``float32`` query matrix of shape ``(n_users, dim + (2 if has_bias else 1))``. |

---

### `l2_normalize_rows`

L2-normalize each row of a 2-D float32 matrix (zero rows remain zero).

```python
from rusket.export.alignment import l2_normalize_rows

l2_normalize_rows(matrix: 'Any') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| matrix | array-like of shape (n_rows, dim) | Finite 2-D matrix. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Row-normalized ``float32`` matrix with the same shape. |

---

### `rrf_fuse`

Combine multiple ranked item lists via weighted Reciprocal Rank Fusion (RRF).

```python
from rusket.export.alignment import rrf_fuse

rrf_fuse(rankings: 'Sequence[Sequence[int] | np.ndarray]', *, weights: 'Sequence[float] | np.ndarray | None' = None, rrf_k: 'float' = 60.0, top_n: 'int' = 10) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| rankings | Sequence[Sequence[int] \| np.ndarray] | Ranked lists of non-negative integer item IDs (negative IDs ignored; duplicates within a list count at their first occurrence). |
| weights | Sequence[float] \| np.ndarray \| None, default=None | Optional non-negative per-list weights (defaults to ``1.0`` each). |
| rrf_k | float, default=60.0 | Positive smoothing constant ``k`` in ``w / (k + rank)``. |
| top_n | int, default=10 | Maximum number of fused results to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` with dtypes ``(int32, float32)``. |

---

### `HybridEmbeddingIndex`

Fuse CF and semantic embeddings, then query via cosine similarity or ANN.

```python
from rusket.export.hybrid_embedding import HybridEmbeddingIndex

HybridEmbeddingIndex(cf_embeddings: 'npt.NDArray[np.float32]', semantic_embeddings: 'npt.NDArray[np.float32]', strategy: 'str' = 'weighted_concat', alpha: 'float' = 0.5, projection_dim: 'int | None' = None) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| cf_embeddings | ndarray of shape (n_items, d_cf) | Collaborative-filtering item factors (e.g. ``model.item_factors``). |
| semantic_embeddings | ndarray of shape (n_items, d_sem) | Text / content embeddings. |
| strategy | str, default="weighted_concat" | Fusion strategy: ``"concat"``, ``"weighted_concat"``, ``"projection"``. |
| alpha | float, default=0.5 | Weight for CF embeddings when using ``"weighted_concat"``. |
| projection_dim | int \| None, default=None | Target dimensionality for ``"projection"`` strategy. |

#### `HybridEmbeddingIndex.build_ann_index`

Build an ANN index over the fused embeddings.

```python
from rusket.export.hybrid_embedding import HybridEmbeddingIndex.build_ann_index

HybridEmbeddingIndex.build_ann_index(backend: 'str' = 'native', index_type: 'str' = 'hnsw', **kwargs: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| backend | str, default="native" | ``"native"`` uses the built-in Rust random-projection forest (:class:`~rusket.ApproximateNearestNeighbors`). ``"faiss"`` uses a FAISS index (requires ``faiss-cpu`` or ``faiss-gpu``). |
| index_type | str, default="hnsw" | FAISS index type (only used when ``backend="faiss"``). |
| **kwargs |  | Extra arguments forwarded to the index constructor. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| index |  | A fitted ANN index with a ``query()`` / ``kneighbors()`` method. |

---

#### `HybridEmbeddingIndex.export_vectors`

Export embeddings to a vector database.

```python
from rusket.export.hybrid_embedding import HybridEmbeddingIndex.export_vectors

HybridEmbeddingIndex.export_vectors(client: 'Any', *, mode: "Literal['fused', 'multi']" = 'fused', **kwargs: 'Any') -> 'int'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| client | Any | A vector DB client (Qdrant, pgvector, ChromaDB, Pinecone, …). |
| mode | {"fused", "multi"}, default="fused" | - ``"fused"`` — export the single fused embedding matrix (default, backward-compatible). - ``"multi"`` — export CF and semantic embeddings as **separate named vectors** so the database handles fusion at query time.  Requires a backend that supports multi-vector storage (Qdrant, Meilisearch, Weaviate). |
| **kwargs |  | Extra arguments forwarded to the export function. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| int |  | Number of vectors exported. |

**Examples**

```python
Fused (single vector, any backend)::

    hybrid.export_vectors(qdrant_client, collection_name="items")

Multi-vector (DB-side fusion)::

    hybrid.export_vectors(qdrant_client, mode="multi",
                          collection_name="items")
```

---

#### `HybridEmbeddingIndex.query`

Find the *n* most similar items to ``item_id`` via cosine similarity.

```python
from rusket.export.hybrid_embedding import HybridEmbeddingIndex.query

HybridEmbeddingIndex.query(item_id: 'int', n: 'int' = 10) -> 'tuple[npt.NDArray[np.intp], npt.NDArray[np.float32]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_id | int | Internal item index. |
| n | int, default=10 | Number of similar items to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[ndarray, ndarray] |  | ``(item_ids, cosine_scores)`` sorted by descending similarity. The query item itself is excluded. |

---

#### `HybridEmbeddingIndex.query_vector`

Find the *n* closest items to an arbitrary vector.

```python
from rusket.export.hybrid_embedding import HybridEmbeddingIndex.query_vector

HybridEmbeddingIndex.query_vector(vector: 'npt.NDArray[np.float32]', n: 'int' = 10) -> 'tuple[npt.NDArray[np.intp], npt.NDArray[np.float32]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| vector | ndarray of shape (d_fused,) | A query vector in the fused embedding space. |
| n | int, default=10 | Number of results to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[ndarray, ndarray] |  | ``(item_ids, cosine_scores)`` sorted by descending similarity. |

---

---

### `fuse_embeddings`

Fuse collaborative-filtering and semantic embedding matrices.

```python
from rusket.export.hybrid_embedding import fuse_embeddings

fuse_embeddings(cf_embeddings: 'npt.NDArray[np.float32]', semantic_embeddings: 'npt.NDArray[np.float32]', strategy: 'str' = 'weighted_concat', alpha: 'float' = 0.5, projection_dim: 'int | None' = None) -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| cf_embeddings | ndarray of shape (n_items, d_cf) | Collaborative-filtering item factors (e.g. ``model.item_factors``). |
| semantic_embeddings | ndarray of shape (n_items, d_sem) | Text / content embeddings (e.g. from sentence-transformers). |
| strategy | str, default="weighted_concat" | One of ``"concat"``, ``"weighted_concat"``, ``"projection"``. |
| alpha | float, default=0.5 | Weight for CF embeddings in ``"weighted_concat"`` strategy. ``1.0`` = pure CF, ``0.0`` = pure semantic. |
| projection_dim | int \| None, default=None | Target dimensionality for the ``"projection"`` strategy. Defaults to ``min(d_cf + d_sem, 64)``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ndarray of shape (n_items, d_fused) |  | The fused embedding matrix. |

**Raises**

| Exception | Condition |
| --- | --- |
| ValueError |  | If strategy is unknown or inputs have mismatched row counts. |

---

### `ApproximateNearestNeighbors`

Approximate Nearest Neighbors using Random Projection Forests.

Wraps the native Rust implementation of Random Projection Forests for fast
approximate nearest neighbor search. Builds multiple trees and queries them
in parallel to achieve high recall with low latency.

```python
from rusket.export.ann import ApproximateNearestNeighbors

ApproximateNearestNeighbors(n_trees: 'int' = 10, leaf_size: 'int' = 30, seed: 'int' = 42, metric: 'str' = 'euclidean') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_trees | int, default=10 | Number of random projection trees to build. More trees increase recall at the cost of memory and build time. |
| leaf_size | int, default=30 | Maximum number of points in a leaf node. |
| seed | int, default=42 | Random seed for reproducibility. |
| metric | {"euclidean", "cosine", "inner_product"}, default="euclidean" | Distance or similarity metric used by the underlying Rust index. |

#### `ApproximateNearestNeighbors.fit`

Build the index on the data matrix ``X``.

```python
from rusket.export.ann import ApproximateNearestNeighbors.fit

ApproximateNearestNeighbors.fit(X: 'np.ndarray') -> 'ApproximateNearestNeighbors'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | ndarray of shape (n_samples, n_features) | Training points. Data is not copied if it is already C-contiguous ``float32``; otherwise a copy is made. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self | ApproximateNearestNeighbors | The fitted index instance. |

---

#### `ApproximateNearestNeighbors.kneighbors`

Find the K-nearest neighbors of query points in ``X``.

```python
from rusket.export.ann import ApproximateNearestNeighbors.kneighbors

ApproximateNearestNeighbors.kneighbors(X: 'np.ndarray', n_neighbors: 'int', search_k: 'int | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | ndarray of shape (n_queries, n_features) | Query points. |
| n_neighbors | int | Number of neighbors to return per query point. |
| search_k | int \| None, default=None | Maximum number of nodes to search across all trees. Higher values yield better recall at the cost of search time. If ``None``, defaults to ``n_neighbors * n_trees * 2``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| indices | ndarray of shape (n_queries, n_neighbors) | Indices of the nearest neighbors. |
| distances | ndarray of shape (n_queries, n_neighbors) | Distances to the nearest neighbors under the configured metric. |

---

---

### `FAISSIndex`

Wrapper around a FAISS index for sub-millisecond top-K retrieval.

```python
from rusket.export.faiss_ann import FAISSIndex

FAISSIndex(index_type: 'str' = 'hnsw', hnsw_m: 'int' = 32, hnsw_ef_construction: 'int' = 200, hnsw_ef_search: 'int' = 128, nlist: 'int' = 100, nprobe: 'int' = 10, pq_m: 'int' = 8, normalize: 'bool' = False) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| index_type | str | Index type to build. One of:  - ``"flat"`` — exact brute-force (baseline, no approximation) - ``"hnsw"`` — Hierarchical Navigable Small Worlds (recommended) - ``"ivfflat"`` — Inverted File with flat quantizer - ``"ivfpq"`` — Inverted File with Product Quantization (smallest memory) |
| hnsw_m | int | Number of neighbors per HNSW layer (default 32). Higher = better recall but slower build. |
| hnsw_ef_construction | int | Search depth during construction (default 200). |
| hnsw_ef_search | int | Search depth during query (default 128). Higher = better recall. |
| nlist | int | Number of Voronoi cells for IVF indexes (default 100). |
| nprobe | int | Number of cells to search for IVF indexes (default 10). |
| pq_m | int | Number of sub-quantizers for IVF-PQ (default 8). |

#### `FAISSIndex.build`

Build the FAISS index from a factor matrix.

```python
from rusket.export.faiss_ann import FAISSIndex.build

FAISSIndex.build(factors: 'np.ndarray') -> 'FAISSIndex'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | ndarray of shape (n, d) | The latent factor matrix (e.g. ``model.item_factors``). |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self |  |  |

---

#### `FAISSIndex.query`

Find the top-K nearest items for each query vector.

```python
from rusket.export.faiss_ann import FAISSIndex.query

FAISSIndex.query(vectors: 'np.ndarray', k: 'int' = 10) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| vectors | ndarray of shape (n_queries, d) or (d,) | Query vector(s). For ALS, this is typically ``model.user_factors[uid]``. |
| k | int | Number of nearest neighbors to return. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| ids | ndarray of shape (n_queries, k) | Indices of the nearest items. |
| scores | ndarray of shape (n_queries, k) | Inner-product scores (higher = more similar). |

---

#### `FAISSIndex.save`

Save the index to disk.

```python
from rusket.export.faiss_ann import FAISSIndex.save

FAISSIndex.save(path: 'str') -> 'None'
```

---

---

### `build_faiss_index`

Build a FAISS index from a latent factor matrix.

Convenience function — equivalent to ``FAISSIndex(index_type, **kwargs).build(factors)``.

```python
from rusket.export.faiss_ann import build_faiss_index

build_faiss_index(factors: 'np.ndarray', index_type: 'str' = 'hnsw', **kwargs: 'Any') -> 'FAISSIndex'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| factors | ndarray of shape (n, d) | Latent factor matrix. |
| index_type | str | One of ``"flat"``, ``"hnsw"``, ``"ivfflat"``, ``"ivfpq"``. |
| **kwargs |  | Passed to :class:`FAISSIndex`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| FAISSIndex |  |  |

---

### `PCA`

Principal Component Analysis (PCA).

Linear dimensionality reduction using Singular Value Decomposition
of the centred data, computed entirely in Rust via the ``faer`` crate.

```python
from rusket.viz.pca import PCA

PCA(n_components: 'int' = 2, svd_solver: 'str' = 'auto') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_components | int | Number of principal components to keep. |
| Attributes (available after ``fit()``) |  |  |
| ---------- |  |  |
| components_ | np.ndarray | Principal axes in feature space, shape ``(n_components, n_features)``. |
| explained_variance_ | np.ndarray | Variance explained per component (uses ``n - 1`` degrees of freedom). |
| explained_variance_ratio_ | np.ndarray | Fraction of total variance explained per component. |
| singular_values_ | np.ndarray | Singular values corresponding to each component. |
| mean_ | np.ndarray | Per-feature empirical mean estimated from the training data. |
| n_components_ | int | Number of components that were actually fitted (may be less than requested if ``n_components > min(n_samples, n_features)``). |

**Examples**

```python
>>> import numpy as np
>>> import rusket
>>> X = np.random.default_rng(42).standard_normal((100, 10)).astype(np.float32)
>>> pca = rusket.PCA(n_components=3)
>>> pca.fit(X)
PCA(n_components=3)
>>> pca.transform(X).shape
(100, 3)
>>> pca.explained_variance_ratio_.sum()  # close to fraction of total
0.4...
```

#### `PCA.fit`

Fit PCA on the data matrix ``X``.

```python
from rusket.viz.pca import PCA.fit

PCA.fit(X: 'npt.NDArray[Any]') -> 'PCA'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | Training data. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self |  |  |

---

#### `PCA.fit_transform`

Fit the model with ``X`` and apply dimensionality reduction.

```python
from rusket.viz.pca import PCA.fit_transform

PCA.fit_transform(X: 'npt.NDArray[Any]') -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | ndarray of shape (n_samples, n_components) |  |

---

#### `PCA.transform`

Apply dimensionality reduction to ``X``.

```python
from rusket.viz.pca import PCA.transform

PCA.transform(X: 'npt.NDArray[Any]') -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | ndarray of shape (n_samples, n_components) |  |

---

---

### `IncrementalPCA`

Incremental Principal Component Analysis (IPCA).

Linear dimensionality reduction using Singular Value Decomposition of the
data, keeping only the most significant singular vectors to project the
data to a lower dimensional space. The input data is centered but not scaled
for each feature before applying the SVD.

Depends on a custom fast Rust implementation for online SVD aggregation,
enabling out-of-core scaling for extremely large datasets.

```python
from rusket.viz.incremental_pca import IncrementalPCA

IncrementalPCA(n_components: 'int', batch_size: 'int | None' = None) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_components | int | Number of components to keep. |
| batch_size | int or None, default=None | The number of samples to use for each batch. Only used when calling ``fit``. If ``None``, defaults to ``max(5 * n_features, 1024)``. |

**Attributes**

| Parameter | Type | Description |
| --- | --- | --- |
| components_ | np.ndarray | Principal axes in feature space, shape ``(n_components, n_features)``. |
| singular_values_ | np.ndarray | Singular values corresponding to each of the selected components. |
| mean_ | np.ndarray | Per-feature empirical mean estimated from the training set. |
| explained_variance_ | np.ndarray | The amount of variance explained by each of the selected components. |
| explained_variance_ratio_ | np.ndarray | Percentage of variance explained by each of the selected components. |
| n_samples_seen_ | int | The number of samples processed by the estimator. |

#### `IncrementalPCA.fit`

Fit the model with ``X``, using minibatches of size ``batch_size``.

```python
from rusket.viz.incremental_pca import IncrementalPCA.fit

IncrementalPCA.fit(X: 'npt.NDArray[Any]', y: 'Any' = None) -> 'IncrementalPCA'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | Training data. |
| y | Any, default=None | Ignored. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self | IncrementalPCA | Returns the instance itself. |

---

#### `IncrementalPCA.fit_transform`

Fit the model with ``X`` and apply dimensionality reduction on ``X``.

```python
from rusket.viz.incremental_pca import IncrementalPCA.fit_transform

IncrementalPCA.fit_transform(X: 'npt.NDArray[Any]', y: 'Any' = None) -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | Training data. |
| y | Any, default=None | Ignored. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | np.ndarray of shape (n_samples, n_components) | Projected data. |

---

#### `IncrementalPCA.partial_fit`

Incremental fit with ``X``. All of ``X`` is processed as a single batch.

```python
from rusket.viz.incremental_pca import IncrementalPCA.partial_fit

IncrementalPCA.partial_fit(X: 'npt.NDArray[Any]', y: 'Any' = None) -> 'IncrementalPCA'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | Training data batch. |
| y | Any, default=None | Ignored. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self | IncrementalPCA | Returns the instance itself. |

---

#### `IncrementalPCA.transform`

Apply dimensionality reduction to ``X``.

```python
from rusket.viz.incremental_pca import IncrementalPCA.transform

IncrementalPCA.transform(X: 'npt.NDArray[Any]') -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | New data to project. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | np.ndarray of shape (n_samples, n_components) | Projected data. |

---

---

### `PaCMAP`

Pairwise Controlled Manifold Approximation Projection (PaCMAP).

Non-linear dimensionality reduction that preserves both local and
global structure via a tri-component loss with dynamic phase-based
weighting.  Uses PCA initialisation and Adam optimiser internally.

```python
from rusket.viz.pacmap import PaCMAP

PaCMAP(n_components: 'int' = 2, n_neighbors: 'int' = 10, MN_ratio: 'float' = 0.5, FP_ratio: 'float' = 2.0, num_iters: 'int' = 450, lr: 'float' = 1.0, seed: 'int' = 42, verbose: 'int' = 0) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_components | int, default=2 | Number of output dimensions. |
| n_neighbors | int, default=10 | Number of nearest neighbours used for the near-pair graph. |
| MN_ratio | float, default=0.5 | Ratio of mid-near pairs to the number of data points. |
| FP_ratio | float, default=2.0 | Ratio of further (repulsive) pairs to the number of data points. |
| num_iters | int, default=450 | Total optimisation iterations (3-phase schedule). |
| lr | float, default=1.0 | Adam learning rate. |
| seed | int, default=42 | Seed for reproducibility. |
| verbose | int, default=0 | Verbosity level. |

**Examples**

```python
>>> import numpy as np
>>> import rusket
>>> X = np.random.default_rng(42).standard_normal((200, 50)).astype(np.float32)
>>> embedding = rusket.PaCMAP(n_components=2).fit_transform(X)
>>> embedding.shape
(200, 2)
```

#### `PaCMAP.fit`

Fit PaCMAP on the data matrix *X*.

```python
from rusket.viz.pacmap import PaCMAP.fit

PaCMAP.fit(X: 'npt.NDArray[Any]') -> 'PaCMAP'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) | Training data. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| self |  |  |

---

#### `PaCMAP.fit_transform`

Fit PaCMAP and return the low-dimensional embedding.

```python
from rusket.viz.pacmap import PaCMAP.fit_transform

PaCMAP.fit_transform(X: 'npt.NDArray[Any]') -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | ndarray of shape (n_samples, n_components) |  |

---

#### `PaCMAP.transform`

Return the embedding computed during ``fit()``.

.. note::

    PaCMAP is a transductive method — ``transform`` returns the
    embedding that was computed during ``fit``, similar to t-SNE.
    If *X* differs from the training data, a ``ValueError`` is raised.

```python
from rusket.viz.pacmap import PaCMAP.transform

PaCMAP.transform(X: 'npt.NDArray[Any]') -> 'npt.NDArray[np.float32]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| X | array-like of shape (n_samples, n_features) |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| X_new | ndarray of shape (n_samples, n_components) |  |

---

---

### `OnnxSession`

Thin serving wrapper around ``onnxruntime.InferenceSession`` (lazy optional import).

```python
from rusket.export.onnx import OnnxSession

OnnxSession(path: 'str | Path', *, providers: 'list[str] | None' = None, sess_options: 'Any' = None) -> 'None'
```

#### `OnnxSession.recommend`

Run the ONNX model and return top-``k`` ``(item_ids, scores)`` per row.

```python
from rusket.export.onnx import OnnxSession.recommend

OnnxSession.recommend(feeds: 'dict[str, np.ndarray]', k: 'int' = 10, exclude_seen: 'list[set[int]] | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

---

#### `OnnxSession.run`

Execute the ONNX graph with the supplied input dictionary.

```python
from rusket.export.onnx import OnnxSession.run

OnnxSession.run(feeds: 'dict[str, np.ndarray]') -> 'list[np.ndarray]'
```

---

#### `OnnxSession.score_users`

Score all items for a batch of 0-based ``user_ids`` (MF models).

```python
from rusket.export.onnx import OnnxSession.score_users

OnnxSession.score_users(user_ids: 'np.ndarray | list[int]') -> 'np.ndarray'
```

---

---

### `SemanticIDTokenizer`

Hierarchical Semantic ID tokenizer using pure-Rust **RQ-KMeans** / **PRQ-KMeans**.

Maps dense item/content embeddings (e.g. from ``ALS``, ``LightGCN``, ``ContentBased``,
or external embedding models) into discrete hierarchical code tuples compatible with
generative recommendation architectures (TIGER, OneRec, GRID).

```python
from rusket.export.semantic_ids import SemanticIDTokenizer

SemanticIDTokenizer(n_levels: 'int' = 3, codebook_size: 'int' = 256, max_iter: 'int' = 25, projected: 'bool' = True, deduplicate: 'bool' = False, seed: 'int' = 42) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_levels | int, default=3 | Number of residual quantization levels. |
| codebook_size | int, default=256 | Number of centroids per level. |
| max_iter | int, default=25 | Maximum Lloyd iterations per level. |
| projected | bool, default=True | If ``True``, uses **PRQ-KMeans** (L2-normalization, global mean removal, and orthogonal residual projection). If ``False``, uses classic RQ-KMeans. |
| deduplicate | bool, default=False | If ``True``, ``encode()`` defaults to collision-free tuples via ``encode_unique()``. |
| seed | int, default=42 | Deterministic PRNG seed. |

#### `SemanticIDTokenizer.assign_unique_codes`

Assign persistent, collision-free Semantic IDs ``(len(item_keys), n_levels + 1)``.

Known keys retain their previously assigned codes even if their embeddings
change, duplicate keys within a batch reuse the first assignment, and suffix
counters only increment.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.assign_unique_codes

SemanticIDTokenizer.assign_unique_codes(item_keys: 'Sequence[str]', embeddings: 'np.ndarray') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_keys | Sequence[str] | Non-empty string keys identifying each row. |
| embeddings | array-like of shape (n_samples, dim) | Finite float32 embedding matrix. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Assigned ``int32`` code matrix of shape ``(n_samples, n_levels + 1)``. |

---

#### `SemanticIDTokenizer.decode`

Decode Semantic ID tuples back to dense vectors.

Accepts both ``(n_samples, n_levels)`` and ``(n_samples, n_levels + 1)``
arrays (any trailing collision-disambiguation suffix column is ignored).

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.decode

SemanticIDTokenizer.decode(codes: 'np.ndarray') -> 'np.ndarray'
```

---

#### `SemanticIDTokenizer.encode`

Encode embeddings into integer Semantic ID tuples.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.encode

SemanticIDTokenizer.encode(embeddings: 'np.ndarray', *, unique: 'bool | None' = None) -> 'np.ndarray'
```

---

#### `SemanticIDTokenizer.encode_unique`

Encode embeddings into strictly collision-free tuples ``(n_samples, n_levels + 1)``.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.encode_unique

SemanticIDTokenizer.encode_unique(embeddings: 'np.ndarray') -> 'np.ndarray'
```

---

#### `SemanticIDTokenizer.fit`

Fit residual codebooks on a 2-D float32 embedding matrix ``(n_samples, dim)``.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.fit

SemanticIDTokenizer.fit(embeddings: 'np.ndarray') -> 'SemanticIDTokenizer'
```

---

#### `SemanticIDTokenizer.get_assigned_code`

Return the persistently assigned code (including suffix) for ``item_key``.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.get_assigned_code

SemanticIDTokenizer.get_assigned_code(item_key: 'str') -> 'np.ndarray | None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_key | str | Item key previously passed to :meth:`assign_unique_codes`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray \| None |  | 1-D ``int32`` array of length ``n_levels + 1``, or ``None`` if unassigned. |

---

#### `SemanticIDTokenizer.reconstruction_error`

Return mean squared reconstruction error on ``embeddings``.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.reconstruction_error

SemanticIDTokenizer.reconstruction_error(embeddings: 'np.ndarray') -> 'float'
```

---

#### `SemanticIDTokenizer.to_prefix_tokens`

Convert Semantic ID tuples into cumulative hierarchical prefix tokens.

```python
from rusket.export.semantic_ids import SemanticIDTokenizer.to_prefix_tokens

SemanticIDTokenizer.to_prefix_tokens(codes: 'np.ndarray', *, prefix: 'str' = 'sid', include_suffix: 'bool' = False) -> 'list[list[str]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| codes | array-like of shape (n_samples, n_levels) or (n_samples, n_levels + 1) | Integer Semantic ID matrix. |
| prefix | str, default="sid" | Token namespace prefix. |
| include_suffix | bool, default=False | Whether to append the collision-disambiguation suffix token. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| list[list[str]] |  | Hierarchical token list per row. |

---

---

### `RQKMeans`

Hierarchical Semantic ID tokenizer using pure-Rust **RQ-KMeans** / **PRQ-KMeans**.

Maps dense item/content embeddings (e.g. from ``ALS``, ``LightGCN``, ``ContentBased``,
or external embedding models) into discrete hierarchical code tuples compatible with
generative recommendation architectures (TIGER, OneRec, GRID).

```python
from rusket.export.semantic_ids import RQKMeans

RQKMeans(n_levels: 'int' = 3, codebook_size: 'int' = 256, max_iter: 'int' = 25, projected: 'bool' = True, deduplicate: 'bool' = False, seed: 'int' = 42) -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| n_levels | int, default=3 | Number of residual quantization levels. |
| codebook_size | int, default=256 | Number of centroids per level. |
| max_iter | int, default=25 | Maximum Lloyd iterations per level. |
| projected | bool, default=True | If ``True``, uses **PRQ-KMeans** (L2-normalization, global mean removal, and orthogonal residual projection). If ``False``, uses classic RQ-KMeans. |
| deduplicate | bool, default=False | If ``True``, ``encode()`` defaults to collision-free tuples via ``encode_unique()``. |
| seed | int, default=42 | Deterministic PRNG seed. |

#### `RQKMeans.assign_unique_codes`

Assign persistent, collision-free Semantic IDs ``(len(item_keys), n_levels + 1)``.

Known keys retain their previously assigned codes even if their embeddings
change, duplicate keys within a batch reuse the first assignment, and suffix
counters only increment.

```python
from rusket.export.semantic_ids import RQKMeans.assign_unique_codes

RQKMeans.assign_unique_codes(item_keys: 'Sequence[str]', embeddings: 'np.ndarray') -> 'np.ndarray'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_keys | Sequence[str] | Non-empty string keys identifying each row. |
| embeddings | array-like of shape (n_samples, dim) | Finite float32 embedding matrix. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray |  | Assigned ``int32`` code matrix of shape ``(n_samples, n_levels + 1)``. |

---

#### `RQKMeans.decode`

Decode Semantic ID tuples back to dense vectors.

Accepts both ``(n_samples, n_levels)`` and ``(n_samples, n_levels + 1)``
arrays (any trailing collision-disambiguation suffix column is ignored).

```python
from rusket.export.semantic_ids import RQKMeans.decode

RQKMeans.decode(codes: 'np.ndarray') -> 'np.ndarray'
```

---

#### `RQKMeans.encode`

Encode embeddings into integer Semantic ID tuples.

```python
from rusket.export.semantic_ids import RQKMeans.encode

RQKMeans.encode(embeddings: 'np.ndarray', *, unique: 'bool | None' = None) -> 'np.ndarray'
```

---

#### `RQKMeans.encode_unique`

Encode embeddings into strictly collision-free tuples ``(n_samples, n_levels + 1)``.

```python
from rusket.export.semantic_ids import RQKMeans.encode_unique

RQKMeans.encode_unique(embeddings: 'np.ndarray') -> 'np.ndarray'
```

---

#### `RQKMeans.fit`

Fit residual codebooks on a 2-D float32 embedding matrix ``(n_samples, dim)``.

```python
from rusket.export.semantic_ids import RQKMeans.fit

RQKMeans.fit(embeddings: 'np.ndarray') -> 'SemanticIDTokenizer'
```

---

#### `RQKMeans.get_assigned_code`

Return the persistently assigned code (including suffix) for ``item_key``.

```python
from rusket.export.semantic_ids import RQKMeans.get_assigned_code

RQKMeans.get_assigned_code(item_key: 'str') -> 'np.ndarray | None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| item_key | str | Item key previously passed to :meth:`assign_unique_codes`. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| np.ndarray \| None |  | 1-D ``int32`` array of length ``n_levels + 1``, or ``None`` if unassigned. |

---

#### `RQKMeans.reconstruction_error`

Return mean squared reconstruction error on ``embeddings``.

```python
from rusket.export.semantic_ids import RQKMeans.reconstruction_error

RQKMeans.reconstruction_error(embeddings: 'np.ndarray') -> 'float'
```

---

#### `RQKMeans.to_prefix_tokens`

Convert Semantic ID tuples into cumulative hierarchical prefix tokens.

```python
from rusket.export.semantic_ids import RQKMeans.to_prefix_tokens

RQKMeans.to_prefix_tokens(codes: 'np.ndarray', *, prefix: 'str' = 'sid', include_suffix: 'bool' = False) -> 'list[list[str]]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| codes | array-like of shape (n_samples, n_levels) or (n_samples, n_levels + 1) | Integer Semantic ID matrix. |
| prefix | str, default="sid" | Token namespace prefix. |
| include_suffix | bool, default=False | Whether to append the collision-disambiguation suffix token. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| list[list[str]] |  | Hierarchical token list per row. |

---

---

### `Pipeline`

Multi-stage recommendation pipeline.

Composes multiple recommendation models into a **retrieve → rerank → filter**
funnel, following the architecture used by production recommendation systems
at Twitter/X, YouTube, and Spotify.

```python
from rusket.evaluation.pipeline import Pipeline

Pipeline(retrieve: 'Any | Mapping[str, Any] | Sequence[tuple[str, Any]] | Sequence[Any] | None' = None, rerank: 'Any | None' = None, rules: 'Any | list[Any] | None' = None, filter: 'Callable[[list[Any], list[float]], tuple[list[Any], list[float]]] | None' = None, merge_strategy: "Literal['max', 'mean', 'sum', 'rrf']" = 'max') -> 'None'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| retrieve | model, mapping, sequence of (name, model), or sequence of models | One or more ``ImplicitRecommender`` instances used for candidate generation.  Accepts a single model, a sequence of models, a ``Mapping[str, model]``, or a sequence of ``(name, model)`` pairs. Unique names are stored in ``self.retriever_names``. |
| rerank | model, optional | An ``ImplicitRecommender`` used to re-score the merged candidate set. Typically a heavier model (e.g. BPR or LightGCN) that produces higher-quality rankings on a smaller candidate pool. |
| rules | model or list, optional | One or more ``RuleBasedRecommender`` instances.  Rules are evaluated for the user's history and injected into the candidate set *after* re-ranking, with an artificially boosted score (e.g., +1,000,000) to ensure they always surface at the very top of the final recommendations. |
| filter | callable, optional | A function ``(item_ids, scores) -> (filtered_ids, filtered_scores)`` applied at the very end.  Use for block lists, category restrictions, recency filters, NSFW removal, etc. |
| merge_strategy | {'max', 'mean', 'sum', 'rrf'}, default='max' | How to combine scores when multiple retrievers return the same item. ``'rrf'`` uses Reciprocal Rank Fusion with ``k=60``. |

**Examples**

```python
>>> pipeline = Pipeline(
...     retrieve=[als, item_knn],
...     rerank=bpr,
...     rules=my_curated_rules,
...     filter=lambda ids, sc: (
...         [i for i in ids if i not in blocked_set],
...         [s for i, s in zip(ids, sc) if i not in blocked_set],
...     ),
... )
>>> items, scores = pipeline.recommend(user_id=42, n=10)
```

#### `Pipeline.candidate_features`

Build a per-candidate feature table across all retrievers and optional reranker.

```python
from rusket.evaluation.pipeline import Pipeline.candidate_features

Pipeline.candidate_features(user_id: 'int', *, n_candidates: 'int' = 100, exclude_seen: 'bool' = True, active_items: 'Any | None' = None, candidate_ids: 'Any | None' = None, rrf_k: 'float' = 60.0) -> 'pd.DataFrame'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int | Target user index (or user ID accepted by the component models). |
| n_candidates | int, default=100 | Number of top candidates to retrieve from each retriever. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with during retrieval. |
| active_items | sequence of int, optional | Restrict retrieved candidates to these non-negative item IDs when ``candidate_ids`` is ``None`` (and when computing per-retriever ranks/RRF). |
| candidate_ids | sequence of int, optional | Explicit candidate item IDs to score. When ``None``, uses the sorted unique union of candidates retrieved by all retrievers. |
| rrf_k | float, default=60.0 | Reciprocal Rank Fusion smoothing constant. Must be finite and ``>= 0.0``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pd.DataFrame |  | Columns ``["item_id", *per_retriever_cols, "rrf_score", ...]`` where each named retriever contributes ``"{name}_score"``, ``"{name}_rank"`` (1-based ``float``, ``np.nan`` if not retrieved), and ``"{name}_rrf"`` (``1.0 / (rrf_k + rank)`` if retrieved, else ``0.0``). Includes ``"reranker_score"`` when ``self.reranker is not None``. Sorted by ``reranker_score`` (if present) or ``rrf_score`` descending, breaking ties by ascending ``item_id``. |

**Raises**

| Exception | Condition |
| --- | --- |
| ValueError |  | If ``rrf_k``, ``n_candidates``, ``active_items``, or ``candidate_ids`` are invalid, or if a retriever name collides with reserved columns. |

---

#### `Pipeline.recommend`

Run the full pipeline for a single user.

```python
from rusket.evaluation.pipeline import Pipeline.recommend

Pipeline.recommend(user_id: 'int | Any', n: 'int' = 10, exclude_seen: 'bool' = True, retrieve_k: 'int | None' = None) -> 'tuple[np.ndarray, np.ndarray]'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_id | int or any | The user to generate recommendations for. |
| n | int, default=10 | Number of final items to return. |
| exclude_seen | bool, default=True | Whether to exclude items the user has already interacted with. |
| retrieve_k | int, optional | Number of candidates per retriever.  Defaults to ``n * 10`` to produce a wide candidate pool for re-ranking. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| tuple[np.ndarray, np.ndarray] |  | ``(item_ids, scores)`` arrays, sorted by descending score. |

---

#### `Pipeline.recommend_batch`

Batch recommendations for multiple users.

Uses the **Rust-accelerated** fast path when all models expose
``user_factors`` / ``item_factors`` and share the same user indexing.
Falls back to the Python per-user loop otherwise.

```python
from rusket.evaluation.pipeline import Pipeline.recommend_batch

Pipeline.recommend_batch(user_ids: 'list[int | Any] | np.ndarray | None' = None, n: 'int' = 10, exclude_seen: 'bool' = True, retrieve_k: 'int | None' = None, format: 'str' = 'pandas') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| user_ids | list or array, optional | Users to score.  If None, uses all users from the first retriever. |
| n | int, default=10 | Items per user. |
| exclude_seen | bool, default=True | Whether to exclude items users have already interacted with. |
| retrieve_k | int, optional | Candidates per retriever (default: ``n * 10``). |
| format | str, default='pandas' | Output format: ``'pandas'``, ``'polars'``, or ``'records'``. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| DataFrame or list of dicts |  | Columns: ``user_id``, ``item_ids``, ``scores``. |

---

---

## Submodules & Visualization (`rusket.viz`, `rusket.mlflow`)

Lazy-loaded integration submodules exported at top level: `viz` and `mlflow`. Graph utilities require `networkx` (`pip install networkx`); MLflow tracking requires `mlflow`.

### `rusket.viz.to_networkx`

Convert a Rusket association rules DataFrame into a NetworkX Directed Graph.

Nodes represent individual items. Directed edges represent rules
(antecedent → consequent). Edge weights are set by the ``edge_attr``
parameter (typically lift or confidence).

This is extremely useful for running community detection algorithms
(e.g., Louvain, Girvan-Newman) to automatically discover **product clusters**,
or for visualising cross-selling patterns as a force-directed graph.

```python
from rusket.viz.plots import rusket.viz.to_networkx

rusket.viz.to_networkx(rules_df: 'pd.DataFrame', source_col: 'str' = 'antecedents', target_col: 'str' = 'consequents', edge_attr: 'str' = 'lift') -> 'networkx.DiGraph'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| rules_df | pd.DataFrame | A Pandas DataFrame generated by ``rusket.association_rules()``. |
| source_col | str, default='antecedents' | Column name containing antecedents (graph edge sources). |
| target_col | str, default='consequents' | Column name containing consequents (graph edge targets). |
| edge_attr | str, default='lift' | The metric to use as edge weight/thickness. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| networkx.DiGraph |  | A directed graph of the association rules. If ``rules_df`` is empty, returns an empty ``DiGraph``. |

> **Notes**
> Requires the ``networkx`` package (``pip install networkx``).
When multiple rules produce the same directed edge, only the highest-weight
rule is retained.

**Examples**

```python
>>> import rusket
>>> G = rusket.viz.to_networkx(rules_df, edge_attr="lift")
>>> # Community detection with networkx
>>> import networkx.algorithms.community as nx_comm
>>> communities = nx_comm.greedy_modularity_communities(G.to_undirected())
```

---

### `rusket.viz.to_networkxr`

Convert Rusket association rules into a NetworkXR Directed Graph.

Nodes represent individual items. Directed edges represent rules
(antecedent → consequent). Edge weights are set by the ``edge_attr``
parameter (typically lift or confidence).

This is extremely useful for running algorithms to automatically discover
**product clusters**, or for visualising cross-selling patterns.

```python
from rusket.viz.plots import rusket.viz.to_networkxr

rusket.viz.to_networkxr(rules: 'Any', source_col: 'str' = 'antecedents', target_col: 'str' = 'consequents', edge_attr: 'str' = 'lift') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| rules | Any | A list of dictionaries, a Pandas DataFrame, or a Polars DataFrame generated by ``rusket.association_rules()``. |
| source_col | str, default='antecedents' | Column name containing antecedents (graph edge sources). |
| target_col | str, default='consequents' | Column name containing consequents (graph edge targets). |
| edge_attr | str, default='lift' | The metric to use as edge weight/thickness. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| networkxr.DiGraph |  | A directed graph of the association rules. If ``rules`` is empty, returns an empty ``DiGraph``. |

> **Notes**
> Requires the ``networkxr`` package (``pip install rusket[network]``).
When multiple rules produce the same directed edge, only the highest-weight
rule is retained.

**Examples**

```python
>>> import rusket
>>> G = rusket.viz.to_networkxr(rules, edge_attr="lift")
```

---

## Distributed Spark API (`rusket.spark`)

All functions in `rusket.spark` distribute computation across PySpark partitions using Apache Arrow (zero-copy) for maximum throughput.

### `rusket.spark.mine_grouped`

Distribute Market Basket Analysis across PySpark partitions.

This function groups a PySpark DataFrame by `group_col` and applies
`rusket.mine` to each group concurrently across the cluster.

It assumes the input PySpark DataFrame is formatted like a dense
boolean matrix (One-Hot Encoded) per group, where rows are transactions.

```python
from rusket.integrations.spark import rusket.spark.mine_grouped

rusket.spark.mine_grouped(df: 'Any', group_col: 'str', min_support: 'float' = 0.5, max_len: 'int | None' = None, method: 'str' = 'fpgrowth', use_colnames: 'bool' = True) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | The input `pyspark.sql.DataFrame`. |
| group_col |  | The column to group by (e.g. `store_id`). |
| min_support |  | Minimum support threshold. |
| max_len |  | Maximum itemset length. |
| method |  | Algorithm to use: 'fpgrowth', or 'eclat'. |
| use_colnames |  | If True, returns item names instead of column indices. Must be True for PySpark `applyInArrow` schema consistency. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | A PySpark DataFrame containing: - `group_col` - `support` (float) - `itemsets` (array of strings) |

---

### `rusket.spark.rules_grouped`

Distribute Association Rule Mining across PySpark partitions.

This takes the frequent itemsets DataFrame (output of `mine_grouped`)
and applies `association_rules` uniformly across the groups.

```python
from rusket.integrations.spark import rusket.spark.rules_grouped

rusket.spark.rules_grouped(df: 'Any', group_col: 'str', num_itemsets: 'dict[Any, int] | int', metric: 'str' = 'confidence', min_threshold: 'float' = 0.8) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | The PySpark `DataFrame` containing frequent itemsets. |
| group_col |  | The column to group by. |
| num_itemsets |  | A dictionary mapping group IDs to their total transaction count, or a single integer if all groups have the same number of transactions. |
| metric |  | The metric to filter by (e.g. "confidence", "lift"). |
| min_threshold |  | The minimal threshold for the evaluation metric. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | A DataFrame containing antecedents, consequents, and all rule metrics, prepended with the `group_col`. |

---

### `rusket.spark.prefixspan_grouped`

Distribute Sequential Pattern Mining (PrefixSpan) across PySpark partitions.

This function groups a PySpark DataFrame by `group_col` and applies
`PrefixSpan.from_transactions` to each group concurrently across the cluster.

```python
from rusket.integrations.spark import rusket.spark.prefixspan_grouped

rusket.spark.prefixspan_grouped(df: 'Any', group_col: 'str', user_col: 'str', time_col: 'str', item_col: 'str', min_support: 'int' = 1, max_len: 'int | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | The input `pyspark.sql.DataFrame`. |
| group_col |  | The column to group by (e.g. `store_id`). |
| user_col |  | The column identifying the sequence within each group (e.g., `user_id` or `session_id`). |
| time_col |  | The column used for ordering events within a sequence. |
| item_col |  | The column containing the items. |
| min_support |  | The minimum absolute support (number of sequences a pattern must appear in). |
| max_len |  | Maximum length of the sequential patterns to mine. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | A PySpark DataFrame containing: - `group_col` - `support` (long/int64) - `sequence` (array of strings) |

---

### `rusket.spark.hupm_grouped`

Distribute High-Utility Pattern Mining (HUPM) across PySpark partitions.

This function groups a PySpark DataFrame by `group_col` and applies
`HUPM.from_transactions` to each group concurrently across the cluster.

```python
from rusket.integrations.spark import rusket.spark.hupm_grouped

rusket.spark.hupm_grouped(df: 'Any', group_col: 'str', transaction_col: 'str', item_col: 'str', utility_col: 'str', min_utility: 'float', max_len: 'int | None' = None) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | The input `pyspark.sql.DataFrame`. |
| group_col |  | The column to group by (e.g. `store_id`). |
| transaction_col |  | The column identifying the transaction within each group. |
| item_col |  | The column containing the numeric item IDs. |
| utility_col |  | The column containing the numeric utility (e.g., profit) of the item in the transaction. |
| min_utility |  | The minimum total utility required to consider a pattern "high-utility". |
| max_len |  | Maximum length of the itemsets to mine. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | A PySpark DataFrame containing: - `group_col` - `utility` (double/float64) - `itemset` (array of longs/int64) |

---

### `rusket.spark.recommend_batches`

Distribute Batch Recommendations across PySpark partitions.

This function uses `mapInArrow` to process partitions of users concurrently,
applying a pre-fitted `Recommender` (or `ALS`) to each chunk.

```python
from rusket.integrations.spark import rusket.spark.recommend_batches

rusket.spark.recommend_batches(df: 'Any', model: 'Any', user_col: 'str' = 'user_id', k: 'int' = 5) -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| df |  | The PySpark `DataFrame` containing user histories (must contain `user_col`). |
| model |  | The pre-trained `Recommender` or `ALS` model instance to use for scoring. |
| user_col |  | The column identifying the user. |
| k |  | The number of top recommendations to return per user. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | A DataFrame with two columns: - `user_col` - `recommended_items` (array of longs/int64) |

---

### `rusket.spark.to_spark`

Convert a Pandas or Polars DataFrame into a PySpark DataFrame.

```python
from rusket.integrations.spark import rusket.spark.to_spark

rusket.spark.to_spark(spark_session: 'Any', df: 'Any') -> 'Any'
```

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| spark_session |  | The active PySpark `SparkSession`. |
| df |  | The `pd.DataFrame` or `pl.DataFrame` to convert. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| pyspark.sql.DataFrame |  | The resulting PySpark DataFrame. |

---

