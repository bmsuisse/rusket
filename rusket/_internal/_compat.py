from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    from pyspark.sql import DataFrame as SparkDataFrame

    DataFrame = pd.DataFrame | pl.DataFrame | np.ndarray | SparkDataFrame | pa.Table


def to_dataframe(data: Any) -> Any:
    """Coerce Spark/PyArrow inputs to a zero-copy Polars DataFrame; return everything else unchanged."""
    cls = type(data)
    mod = getattr(cls, "__module__", "") or ""
    cls_name = cls.__name__

    if cls_name == "Table" and mod.startswith("pyarrow"):
        from ._dependencies import import_optional_dependency

        return import_optional_dependency("polars").from_arrow(data)

    if cls_name == "DataFrame" and mod.startswith("pyspark"):
        from ._dependencies import import_optional_dependency

        pl = import_optional_dependency("polars")
        pa = import_optional_dependency("pyarrow")
        if hasattr(data, "toArrow"):
            try:
                raw = data.toArrow()
                tbl = raw if isinstance(raw, pa.Table) else pa.Table.from_batches(raw)
                return pl.from_arrow(tbl)
            except Exception as exc:
                warnings.warn(
                    f"Failed to extract zero-copy Arrow batches from PySpark, falling back to Pandas. Exception: {exc}",
                    stacklevel=2,
                )
        return data.toPandas()

    if mod.startswith(("_duckdb", "duckdb")):
        from ._dependencies import import_optional_dependency

        try:
            pl = import_optional_dependency("polars")
            out = pl.from_arrow(data)
            if isinstance(out, pl.Series) and isinstance(out.dtype, pl.Struct):
                return out.struct.unnest()
            return out
        except ImportError:
            if hasattr(data, "df"):
                return data.df()
            pa = import_optional_dependency("pyarrow")
            return pa.Table.from_batches(data.fetch_arrow_reader()).to_pandas()

    return data
