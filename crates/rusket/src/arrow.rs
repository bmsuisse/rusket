use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type};
use arrow_array::{Array, Float64Array, ListArray, RecordBatch, UInt32Array};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};

use crate::error::{Error, Result};
use crate::mining::FrequentItemsets;

pub fn frequent_itemsets_to_batch(fi: &FrequentItemsets) -> Result<RecordBatch> {
    let offsets = fi
        .offsets
        .iter()
        .map(|&o| i32::try_from(o).map_err(|_| Error::CapacityExceeded("Arrow ListArray offset overflow".into())))
        .collect::<Result<Vec<i32>>>()?;
    let elem_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let itemsets = ListArray::new(
        elem_field.clone(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(UInt32Array::from(fi.items.clone())),
        None,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("support", DataType::Float64, false),
        Field::new("itemsets", DataType::List(elem_field), false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Float64Array::from(fi.supports())), Arc::new(itemsets)],
    )
    .map_err(|e| Error::InvalidShape(e.to_string()))
}

fn col_index(schema: &Schema, name: &str) -> Result<usize> {
    schema
        .index_of(name)
        .map_err(|_| Error::InvalidParameter(format!("column '{name}' not found")))
}

fn read_index_cell(arr: &(dyn Array + 'static), i: usize) -> Result<Option<i32>> {
    if arr.is_null(i) {
        return Ok(None);
    }
    match arr.data_type() {
        DataType::Int32 => Ok(Some(arr.as_primitive::<Int32Type>().value(i))),
        DataType::Int64 => {
            let v = arr.as_primitive::<Int64Type>().value(i);
            i32::try_from(v)
                .map(Some)
                .map_err(|_| Error::InvalidIndex(format!("index {v} overflows i32")))
        }
        dt => Err(Error::InvalidParameter(format!("unsupported integer dtype: {dt}"))),
    }
}

fn read_float_cell(arr: &(dyn Array + 'static), i: usize) -> Result<Option<f32>> {
    if arr.is_null(i) {
        return Ok(None);
    }
    match arr.data_type() {
        DataType::Float32 => Ok(Some(arr.as_primitive::<Float32Type>().value(i))),
        DataType::Float64 => Ok(Some(arr.as_primitive::<Float64Type>().value(i) as f32)),
        dt => Err(Error::InvalidParameter(format!("unsupported float dtype: {dt}"))),
    }
}

pub fn extract_triplets_from_batch(
    batch: &RecordBatch,
    row_col: &str,
    col_col: &str,
    val_col: Option<&str>,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>)> {
    let schema = batch.schema();
    let r_col = batch.column(col_index(&schema, row_col)?).as_ref();
    let c_col = batch.column(col_index(&schema, col_col)?).as_ref();
    let v_col = match val_col {
        Some(name) => Some(batch.column(col_index(&schema, name)?).as_ref()),
        None => None,
    };

    let n = batch.num_rows();
    let (mut rows, mut cols, mut vals) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (Some(r), Some(c)) = (read_index_cell(r_col, i)?, read_index_cell(c_col, i)?) else {
            continue;
        };
        let v = match v_col {
            Some(col) => match read_float_cell(col, i)? {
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
