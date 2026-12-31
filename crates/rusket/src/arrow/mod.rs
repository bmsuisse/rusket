//! Native Apache Arrow interoperability helpers (behind the `arrow` feature).

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type};
use arrow_array::{Array, Float64Array, ListArray, RecordBatch, UInt32Array};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};

use crate::error::{Error, Result};
use crate::mining::FrequentItemsets;

/// Convert a [`FrequentItemsets`] result into an Arrow [`RecordBatch`] with columns
/// `(support: Float64, itemsets: List<UInt32>)`.
pub fn frequent_itemsets_to_batch(fi: &FrequentItemsets) -> Result<RecordBatch> {
    let supports: Vec<f64> = fi.supports();
    let offsets_i32: Vec<i32> = fi
        .offsets
        .iter()
        .map(|&o| i32::try_from(o).map_err(|_| Error::CapacityExceeded("Arrow ListArray offset overflows i32".into())))
        .collect::<Result<Vec<_>>>()?;
    let offset_buf = OffsetBuffer::new(offsets_i32.into());
    let values = Arc::new(UInt32Array::from(fi.items.clone()));
    let item_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let list_arr = ListArray::new(item_field.clone(), offset_buf, values, None);

    let schema = Arc::new(Schema::new(vec![
        Field::new("support", DataType::Float64, false),
        Field::new("itemsets", DataType::List(item_field), false),
    ]));
    RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(supports)), Arc::new(list_arr)])
        .map_err(|e| Error::InvalidShape(e.to_string()))
}

/// Extract non-null `(row_idx, col_idx, val)` triplets from an Arrow [`RecordBatch`]
/// with integer index columns and optional float value column.
pub fn extract_triplets_from_batch(
    batch: &RecordBatch,
    row_col: &str,
    col_col: &str,
    val_col: Option<&str>,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
    let schema = batch.schema();
    let r_idx = schema
        .index_of(row_col)
        .map_err(|_| Error::InvalidParameter(format!("column '{row_col}' not found")))?;
    let c_idx = schema
        .index_of(col_col)
        .map_err(|_| Error::InvalidParameter(format!("column '{col_col}' not found")))?;
    let v_idx = match val_col {
        Some(name) => Some(
            schema
                .index_of(name)
                .map_err(|_| Error::InvalidParameter(format!("column '{name}' not found")))?,
        ),
        None => None,
    };

    let read_i32 = |arr: &dyn Array, i: usize| -> Result<Option<i32>> {
        if arr.is_null(i) {
            return Ok(None);
        }
        match arr.data_type() {
            DataType::Int32 => Ok(Some(arr.as_primitive::<Int32Type>().value(i))),
            DataType::Int64 => {
                let v = arr.as_primitive::<Int64Type>().value(i);
                let idx =
                    i32::try_from(v).map_err(|_| Error::InvalidIndex(format!("integer index {v} overflows i32")))?;
                Ok(Some(idx))
            }
            other => Err(Error::InvalidParameter(format!("unsupported integer dtype: {other}"))),
        }
    };
    let read_f32 = |arr: &dyn Array, i: usize| -> Result<Option<f32>> {
        if arr.is_null(i) {
            return Ok(None);
        }
        match arr.data_type() {
            DataType::Float32 => Ok(Some(arr.as_primitive::<Float32Type>().value(i))),
            DataType::Float64 => Ok(Some(arr.as_primitive::<Float64Type>().value(i) as f32)),
            other => Err(Error::InvalidParameter(format!("unsupported float dtype: {other}"))),
        }
    };

    let r_arr = batch.column(r_idx).as_ref();
    let c_arr = batch.column(c_idx).as_ref();
    let v_arr = v_idx.map(|vi| batch.column(vi).as_ref());

    let n = batch.num_rows();
    let mut rows = Vec::with_capacity(n);
    let mut cols = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let (Some(r), Some(c)) = (read_i32(r_arr, i)?, read_i32(c_arr, i)?) else {
            continue;
        };
        let v = match v_arr {
            Some(va) => match read_f32(va, i)? {
                Some(x) => x,
                None => continue,
            },
            None => 1.0f32,
        };
        rows.push(r);
        cols.push(c);
        vals.push(v);
    }
    Ok((rows, cols, vals))
}
