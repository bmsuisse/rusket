from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .. import _rusket as _rust
from .._internal._dependencies import import_optional_dependency

if TYPE_CHECKING:
    import pandas as pd

_ALL_METRICS = [
    "antecedent support",
    "consequent support",
    "support",
    "confidence",
    "lift",
    "representativity",
    "leverage",
    "conviction",
    "zhangs_metric",
    "jaccard",
    "certainty",
    "kulczynski",
]


def _coerce_pandas(df: Any, pd: Any) -> Any:
    if isinstance(df, pd.DataFrame):
        return df
    try:
        mod = getattr(type(df), "__module__", "") or ""
        if type(df).__name__ == "Table" and mod.startswith("pyarrow"):
            return pd.DataFrame(df.to_pydict())
        if hasattr(df, "to_pandas"):
            return df.to_pandas()
        if hasattr(df, "toPandas"):
            return df.toPandas()
        raise TypeError(f"Expected a pandas/polars/spark DataFrame, got {type(df)}")
    except Exception as exc:
        raise TypeError(f"Expected a pandas/polars/spark DataFrame, got {type(df)}: {exc}") from exc


def _infer_num_itemsets(df: Any) -> int:
    if "num_itemsets" in df.attrs:
        return int(df.attrs["num_itemsets"])
    singles = df[df["itemsets"].map(len) == 1]
    source = singles if not singles.empty else df
    max_sup = float(source["support"].astype(float).max())
    if max_sup <= 0.0:
        raise ValueError("Cannot infer `num_itemsets`: maximum support is 0. Pass `num_itemsets` explicitly.")
    return max(1, round(1.0 / max_sup))


def association_rules(
    df: pd.DataFrame | Any,
    num_itemsets: int | None = None,
    df_orig: pd.DataFrame | None = None,
    null_values: bool = False,
    metric: str = "confidence",
    min_threshold: float = 0.8,
    support_only: bool = False,
    return_metrics: list[str] = _ALL_METRICS,
) -> pd.DataFrame:
    del df_orig, null_values
    pd = import_optional_dependency("pandas")
    frame = _coerce_pandas(df, pd)

    if "support" not in frame.columns:
        raise ValueError("The input DataFrame must contain a 'support' column")
    if "itemsets" not in frame.columns:
        raise ValueError("The input DataFrame must contain an 'itemsets' column")
    if frame.empty:
        raise ValueError("The input DataFrame `df` containing the frequent itemsets is empty.")

    n_txns = _infer_num_itemsets(frame) if num_itemsets is None else num_itemsets
    raw_sets = list(frame["itemsets"])
    has_strings = any(isinstance(x, str) for iset in raw_sets for x in iset)

    if has_strings:
        label_to_id: dict[str, int] = {}
        id_to_label: list[str] = []
        encoded: list[list[int]] = []
        for iset in raw_sets:
            ids: list[int] = []
            for x in iset:
                s = str(x)
                idx = label_to_id.get(s)
                if idx is None:
                    idx = len(id_to_label)
                    label_to_id[s] = idx
                    id_to_label.append(s)
                ids.append(idx)
            ids.sort()
            encoded.append(ids)
    else:
        id_to_label = []
        encoded = [sorted(int(x) for x in iset) for iset in raw_sets]

    supports = frame["support"].astype(float).tolist()
    metrics_list = list(return_metrics)
    ants, cons, cols = _rust.association_rules_inner(
        encoded,
        supports,
        n_txns,
        "support" if support_only else metric,
        min_threshold,
        support_only,
        metrics_list,
    )

    if not ants:
        return pd.DataFrame(columns=pd.Index(["antecedents", "consequents", *metrics_list]))

    if has_strings:
        ant_tuples = [tuple(id_to_label[i] for i in a) for a in ants]
        con_tuples = [tuple(id_to_label[i] for i in c) for c in cons]
    else:
        ant_tuples = [tuple(a) for a in ants]
        con_tuples = [tuple(c) for c in cons]

    out_cols: dict[str, Any] = {"antecedents": ant_tuples, "consequents": con_tuples}
    for name, vals in zip(metrics_list, cols, strict=False):
        out_cols[name] = vals
    return pd.DataFrame(out_cols)
