from __future__ import annotations

from typing import Any

from .._internal._dependencies import import_optional_dependency
from .._internal.typing import SupportsItemFactors, SupportsUserFactors


def _build_factor_table(
    factors: Any,
    labels: Any,
    id_col: str,
    label_col: str,
    include_labels: bool,
    normalize: bool,
    format: str,
) -> Any:
    import numpy as np

    if factors is None:
        raise ValueError("Model has not been fitted yet.")
    mat = np.ascontiguousarray(factors, dtype=np.float32)
    n_rows, dim = mat.shape
    if normalize:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        mat = mat / norms

    ids = np.arange(n_rows, dtype=np.int32)
    with_labels = include_labels and labels is not None and len(labels) == n_rows

    if format == "polars":
        pl = import_optional_dependency("polars")
        cols: dict[str, Any] = {id_col: ids}
        if with_labels:
            cols[label_col] = list(labels)
        cols["vector"] = pl.Series("vector", mat, dtype=pl.Array(pl.Float32, dim))
        return pl.DataFrame(cols)

    if format == "arrow":
        pa = import_optional_dependency("pyarrow")
        fields: dict[str, Any] = {id_col: pa.array(ids, type=pa.int32())}
        if with_labels:
            fields[label_col] = pa.array(list(labels))
        fields["vector"] = pa.FixedSizeListArray.from_arrays(pa.array(mat.ravel(), type=pa.float32()), dim)
        return pa.table(fields)

    if format in ("pandas", "spark"):
        pd = import_optional_dependency("pandas")
        payload: dict[str, Any] = {id_col: ids}
        if with_labels:
            payload[label_col] = labels
        payload["vector"] = list(mat)
        frame = pd.DataFrame(payload)
        if format == "pandas":
            return frame
        pyspark_sql = import_optional_dependency("pyspark.sql", "pyspark")
        spark = pyspark_sql.SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("No active SparkSession found.")
        return spark.createDataFrame(frame)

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
    return _build_factor_table(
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
    return _build_factor_table(
        factors=model.user_factors,
        labels=getattr(model, "_user_labels", None),
        id_col="user_id",
        label_col="user_label",
        include_labels=include_labels,
        normalize=normalize,
        format=format,
    )
