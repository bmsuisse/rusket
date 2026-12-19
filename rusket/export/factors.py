from __future__ import annotations

from typing import Any

from rusket._internal._dependencies import import_optional_dependency

from .._internal.typing import SupportsItemFactors, SupportsUserFactors


def _export_factors(
    factors: Any,
    labels: Any,
    id_col: str,
    label_col: str,
    include_labels: bool,
    normalize: bool,
    format: str,
) -> Any:
    """Build a factor table directly in the requested format."""
    import numpy as np

    if factors is None:
        raise ValueError("Model has not been fitted yet.")

    factors = np.ascontiguousarray(factors, dtype=np.float32)
    n, d = factors.shape

    if normalize:
        norms = np.linalg.norm(factors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        factors = factors / norms

    ids = np.arange(n, dtype=np.int32)
    has_labels = include_labels and labels is not None and len(labels) == n

    if format == "polars":
        pl = import_optional_dependency("polars")
        data: dict[str, Any] = {id_col: ids}
        if has_labels:
            data[label_col] = list(labels)
        data["vector"] = pl.Series("vector", factors, dtype=pl.Array(pl.Float32, d))
        return pl.DataFrame(data)

    if format == "arrow":
        pa = import_optional_dependency("pyarrow")
        arrays: list[Any] = [pa.array(ids, type=pa.int32())]
        names: list[str] = [id_col]
        if has_labels:
            arrays.append(pa.array(list(labels)))
            names.append(label_col)
        vec_arr = pa.FixedSizeListArray.from_arrays(pa.array(factors.ravel(), type=pa.float32()), d)
        arrays.append(vec_arr)
        names.append("vector")
        return pa.table(dict(zip(names, arrays, strict=True)))

    if format == "pandas":
        pd = import_optional_dependency("pandas")
        df_data: dict[str, Any] = {id_col: ids, "vector": list(factors)}
        cols = [id_col]
        if has_labels:
            df_data[label_col] = labels
            cols.append(label_col)
        cols.append("vector")
        return pd.DataFrame(df_data, columns=cols)

    if format == "spark":
        pd = import_optional_dependency("pandas")
        pyspark_sql = import_optional_dependency("pyspark.sql", "pyspark")
        spark = pyspark_sql.SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("No active SparkSession found.")
        df_data = {id_col: ids, "vector": list(factors)}
        cols = [id_col]
        if has_labels:
            df_data[label_col] = labels
            cols.append(label_col)
        cols.append("vector")
        return spark.createDataFrame(pd.DataFrame(df_data, columns=cols))

    raise ValueError(f"Unknown format: {format}")


def export_item_factors(
    model: SupportsItemFactors,
    include_labels: bool = True,
    normalize: bool = False,
    format: str = "pandas",
) -> Any:
    """Exports latent item factors as a DataFrame or Arrow table for Vector DBs.

    This format is ideal for ingesting into FAISS, Pinecone, or Qdrant for
    Retrieval-Augmented Generation (RAG) and semantic search.

    Parameters
    ----------
    model : SupportsItemFactors
        A fitted model instance with an ``item_factors`` property.
    include_labels : bool, default=True
        Whether to include the string item labels (if available from
        the model's fitting method).
    normalize : bool, default=False
        Whether to L2-normalize the factors before export.
    format : str, default="pandas"
        The output format to return. One of ``"pandas"``, ``"polars"``,
        ``"arrow"``, or ``"spark"``.

    Returns
    -------
    Any
        A DataFrame (or ``pyarrow.Table``) where each row is an item with
        columns ``item_id``, optionally ``item_label``, and ``vector``.

    Examples
    --------
    >>> model = rusket.ALS(factors=32).fit(interactions)
    >>> df = rusket.export_item_factors(model)
    >>> # Ingest into FAISS / Pinecone / Qdrant
    >>> vectors = np.stack(df["vector"].values)
    """
    return _export_factors(
        factors=model.item_factors,
        labels=getattr(model, "_item_labels", None),
        id_col="item_id",
        label_col="item_label",
        include_labels=include_labels,
        normalize=normalize,
        format=format,
    )


def export_user_factors(
    model: SupportsUserFactors,
    include_labels: bool = True,
    normalize: bool = False,
    format: str = "pandas",
) -> Any:
    """Exports latent user factors as a DataFrame or Arrow table.

    Parameters
    ----------
    model : SupportsUserFactors
        A fitted model instance with a ``user_factors`` property.
    include_labels : bool, default=True
        Whether to include the string user labels (if available).
    normalize : bool, default=False
        Whether to L2-normalize the factors before export.
    format : str, default="pandas"
        The output format to return. One of ``"pandas"``, ``"polars"``,
        ``"arrow"``, or ``"spark"``.

    Returns
    -------
    Any
        A DataFrame (or ``pyarrow.Table``) where each row is a user with
        columns ``user_id``, optionally ``user_label``, and ``vector``.
    """
    return _export_factors(
        factors=model.user_factors,
        labels=getattr(model, "_user_labels", None),
        id_col="user_id",
        label_col="user_label",
        include_labels=include_labels,
        normalize=normalize,
        format=format,
    )
