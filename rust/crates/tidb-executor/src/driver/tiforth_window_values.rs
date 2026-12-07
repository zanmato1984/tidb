//! Lossless native Chunk carriers for JSON_ARRAYAGG's evaluated input slots.

use super::{admitted, field_type, ArrowError, Chunk, ExecError, FieldType, FieldTypeCode};
use arrow_array::{
    Array, ArrayRef, BinaryArray, Decimal128Array, Decimal256Array, FixedSizeBinaryArray,
};
use arrow_buffer::{i256, NullBuffer};
use arrow_schema::{DataType, Field};
use std::{ops::Range, sync::Arc};
use tidb_datatype::{MyDecimal, TimeType, MYDECIMAL_STRUCT_SIZE};
use tiforth_memory::HostMemory;
use tiforth_types::{
    DecimalIntermediate, DecimalIntermediateLayout, SqlKind, SqlType, TiDbEnumSet,
};

/// The carrier of an evaluated JSON_ARRAYAGG input slot. The declaration
/// first takes the shared wire field rules. The window then encodes BIT, ENUM,
/// SET and VECTOR values from their binary bytes and YEAR as an integer, so
/// this one step changes only the carrier of those kinds.
pub(super) fn bind_type(ty: &FieldType) -> Option<SqlType> {
    let shared = field_type(ty)?;
    let kind = match shared.kind {
        SqlKind::Year { .. } => SqlKind::Signed {
            original_bits: 64,
            display_width: Some(4),
        },
        SqlKind::Enum(field) | SqlKind::Set(field) => SqlKind::Binary(field.label),
        SqlKind::Bit { .. } | SqlKind::VectorFloat32 { .. } => {
            let mut bytes = FieldType::new(FieldTypeCode::VarString);
            bytes.set_collation_name("binary");
            return field_type(&bytes);
        }
        _ => return Some(shared),
    };
    SqlType::new(kind).ok()
}

pub(super) fn civil_kind(ty: &FieldType) -> Option<TimeType> {
    match ty.code() {
        FieldTypeCode::Date => Some(TimeType::Date),
        FieldTypeCode::Datetime => Some(TimeType::DateTime),
        FieldTypeCode::Timestamp => Some(TimeType::Timestamp),
        _ => None,
    }
}

fn invalid_decimal() -> ArrowError {
    ArrowError::ComputeError("native DECIMAL does not fit its bound Arrow scale".into())
}

fn decimal_coefficient(
    decimal: &MyDecimal,
    scale: i8,
    scratch: &mut Vec<u8>,
) -> Result<i256, ArrowError> {
    scratch.clear();
    decimal.append_to_string_bytes(scratch);
    let (negative, digits) = scratch
        .strip_prefix(b"-")
        .map_or((false, scratch.as_slice()), |digits| (true, digits));
    let mut coefficient = i256::ZERO;
    let mut fractional = None;
    let scale = usize::try_from(scale).map_err(|_| invalid_decimal())?;
    for &digit in digits {
        if digit == b'.' {
            fractional = Some(0);
            continue;
        }
        if !digit.is_ascii_digit() {
            return Err(invalid_decimal());
        }
        if let Some(places) = &mut fractional {
            *places += 1;
            if *places > scale {
                if digit != b'0' {
                    return Err(invalid_decimal());
                }
                continue;
            }
        }
        coefficient = coefficient
            .checked_mul(i256::from(10))
            .and_then(|n| n.checked_add(i256::from(i32::from(digit - b'0'))))
            .ok_or_else(invalid_decimal)?;
    }
    for _ in fractional.unwrap_or(0)..scale {
        coefficient = coefficient
            .checked_mul(i256::from(10))
            .ok_or_else(invalid_decimal)?;
    }
    Ok(if negative { -coefficient } else { coefficient })
}

pub(super) fn read_decimal(
    chunk: &Chunk,
    slot: usize,
    data_type: &DataType,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let mut scratch = Vec::with_capacity(68);
    let rows = chunk.num_rows();
    let coefficients = |scale| {
        (0..rows).map(move |index| {
            let row = chunk.get_row(index);
            if row.is_null(slot) {
                return Ok(i256::ZERO);
            }
            decimal_coefficient(&row.get_my_decimal(slot), scale, &mut scratch)
        })
    };
    match *data_type {
        DataType::Decimal128(precision, scale) => {
            let mut values = admitted::<i128>(rows, memory, 0x4904)?;
            for (dest, coefficient) in values
                .as_mut_bytes()
                .chunks_exact_mut(16)
                .zip(coefficients(scale))
            {
                let value = coefficient?.to_i128().ok_or_else(invalid_decimal)?;
                dest.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(Arc::new(
                Decimal128Array::new(values.freeze(), valid)
                    .with_precision_and_scale(precision, scale)?,
            ))
        }
        DataType::Decimal256(precision, scale) => {
            let mut values = admitted::<i256>(rows, memory, 0x4904)?;
            for (dest, coefficient) in values
                .as_mut_bytes()
                .chunks_exact_mut(32)
                .zip(coefficients(scale))
            {
                let (low, high) = coefficient?.to_parts();
                dest[..16].copy_from_slice(&low.to_ne_bytes());
                dest[16..].copy_from_slice(&high.to_ne_bytes());
            }
            Ok(Arc::new(
                Decimal256Array::new(values.freeze(), valid)
                    .with_precision_and_scale(precision, scale)?,
            ))
        }
        _ => Err(invalid_decimal()),
    }
}

fn native_word_decimal(value: DecimalIntermediate) -> Result<MyDecimal, ExecError> {
    let (negative, digits_int, digits_frac, result_frac, words) = value
        .words()
        .ok_or_else(|| ExecError::internal("invalid TiForth SQL DECIMAL word layout"))?;
    let mut bytes = [0; MYDECIMAL_STRUCT_SIZE];
    bytes[..4].copy_from_slice(&[digits_int, digits_frac, result_frac, u8::from(negative)]);
    for (target, word) in bytes[4..].chunks_exact_mut(4).zip(words) {
        target.copy_from_slice(&word.to_ne_bytes());
    }
    MyDecimal::from_raw_bytes(bytes).map_err(ExecError::internal)
}

pub(super) fn write_decimal(
    field: &Field,
    column: &dyn Array,
    rows: Range<usize>,
    slot: usize,
    output: &mut Chunk,
) -> Result<(), ExecError> {
    if let Some(values) = column.as_any().downcast_ref::<FixedSizeBinaryArray>() {
        let (layout, _) = DecimalIntermediateLayout::from_arrow_field(field)
            .map_err(|error| {
                ExecError::internal(format!("invalid TiForth SQL DECIMAL field: {error}"))
            })?
            .ok_or_else(|| ExecError::internal("missing TiForth SQL DECIMAL field metadata"))?;
        if layout != DecimalIntermediateLayout::Words {
            return Err(ExecError::internal(
                "unsupported TiForth SQL DECIMAL layout for native Chunk",
            ));
        }
        for bytes in values.iter().skip(rows.start).take(rows.len()) {
            match bytes {
                Some(bytes) => {
                    let value = DecimalIntermediate::decode(bytes, layout).map_err(|error| {
                        ExecError::internal(format!("invalid TiForth SQL DECIMAL value: {error}"))
                    })?;
                    output.append_my_decimal(slot, &native_word_decimal(value)?);
                }
                None => output.append_null(slot),
            }
        }
        return Ok(());
    }
    let mut scratch = Vec::with_capacity(68);
    let mut append = |coefficient: Option<i256>, scale: i8| {
        if let Some(value) = coefficient {
            let text = value.to_string();
            let digits = text.strip_prefix('-').unwrap_or(&text).as_bytes();
            let scale =
                usize::try_from(scale).map_err(|_| ExecError::internal("invalid DECIMAL scale"))?;
            scratch.clear();
            if value < i256::ZERO {
                scratch.push(b'-');
            }
            if scale == 0 {
                scratch.extend_from_slice(digits);
            } else if digits.len() <= scale {
                scratch.extend_from_slice(b"0.");
                scratch.resize(scratch.len() + scale - digits.len(), b'0');
                scratch.extend_from_slice(digits);
            } else {
                let (integer, fractional) = digits.split_at(digits.len() - scale);
                scratch.extend_from_slice(integer);
                scratch.push(b'.');
                scratch.extend_from_slice(fractional);
            }
            let (decimal, error) = MyDecimal::from_string(&scratch);
            if let Some(error) = error {
                return Err(ExecError::internal(format!(
                    "invalid DECIMAL output: {error:?}"
                )));
            }
            output.append_my_decimal(slot, &decimal);
        } else {
            output.append_null(slot);
        }
        Ok(())
    };
    if let Some(values) = column.as_any().downcast_ref::<Decimal128Array>() {
        for value in values.iter().skip(rows.start).take(rows.len()) {
            append(value.map(i256::from_i128), values.scale())?;
        }
    } else if let Some(values) = column.as_any().downcast_ref::<Decimal256Array>() {
        for value in values.iter().skip(rows.start).take(rows.len()) {
            append(value, values.scale())?;
        }
    } else {
        return Err(ExecError::internal("invalid Arrow DECIMAL column"));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn decimal_words_write_native_negative_wide_value_and_null() {
    use arrow_array::builder::FixedSizeBinaryBuilder;

    let words = [
        123_456_789,
        234_567_891,
        345_678_912,
        456_789_123,
        567_891_234,
        125_000_000,
        0,
        0,
        0,
    ];
    let value = DecimalIntermediate::from_words(true, 45, 3, 5, words).unwrap();
    let field = DecimalIntermediateLayout::Words
        .arrow_field(
            "sum",
            true,
            SqlType::new(SqlKind::Decimal {
                precision: 65,
                scale: 5,
            })
            .unwrap(),
        )
        .unwrap();
    let mut values = FixedSizeBinaryBuilder::with_capacity(3, DecimalIntermediate::WIDTH as i32);
    values.append_null();
    values.append_value(value.encode()).unwrap();
    values.append_null();
    let mut chunk = Chunk::new(&[FieldType::new(FieldTypeCode::NewDecimal)], 2, 2);
    write_decimal(&field, &values.finish(), 1..3, 0, &mut chunk).unwrap();

    let (expected, error) =
        MyDecimal::from_string(b"-123456789234567891345678912456789123567891234.125");
    assert!(error.is_none());
    let mut native_bytes = expected.to_raw_bytes();
    native_bytes[2] = 5;
    assert_eq!(chunk.num_rows(), 2);
    assert_eq!(
        chunk.get_row(0).get_my_decimal(0).to_raw_bytes(),
        native_bytes
    );
    assert!(chunk.get_row(1).is_null(0));
}

#[cfg(test)]
#[test]
fn decimal_packed_is_rejected_before_writing_any_rows() {
    use arrow_array::builder::FixedSizeBinaryBuilder;

    let ty = SqlType::new(SqlKind::Decimal {
        precision: 10,
        scale: 2,
    })
    .unwrap();
    let field = DecimalIntermediateLayout::Packed
        .arrow_field("sum", true, ty)
        .unwrap();
    let value = DecimalIntermediate::from_fitted(
        i256::from_i128(125),
        2,
        DecimalIntermediateLayout::Packed,
    )
    .unwrap();
    let mut builder = FixedSizeBinaryBuilder::with_capacity(2, DecimalIntermediate::WIDTH as i32);
    builder.append_null();
    builder.append_value(value.encode()).unwrap();
    let values = builder.finish();
    let mut chunk = Chunk::new(&[FieldType::new(FieldTypeCode::NewDecimal)], 2, 2);

    for rows in [0..0, 0..1, 0..2] {
        let error = write_decimal(&field, &values, rows, 0, &mut chunk).unwrap_err();
        assert!(
            matches!(&error, ExecError::Internal(reason)
                if reason.as_ref() == "unsupported TiForth SQL DECIMAL layout for native Chunk"),
            "{error:?}"
        );
        assert_eq!(chunk.num_rows(), 0);
    }
}

pub(super) fn describe_enum_or_set(array: &dyn Array, row: usize) -> Result<String, ArrowError> {
    let array = array
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| ArrowError::SchemaError("expected raw ENUM/SET bytes".into()))?;
    let name = TiDbEnumSet::label(array.value(row))
        .map_err(|error| ArrowError::SchemaError(error.to_string()))?;
    Ok(String::from_utf8_lossy(name).into_owned())
}

pub(super) fn describe_vector(array: &dyn Array, row: usize) -> Result<String, ArrowError> {
    let array = array
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| ArrowError::SchemaError("expected raw VECTOR bytes".into()))?;
    let (vector, _) = tidb_datatype::deserialize_vector_float32(array.value(row))
        .map_err(|error| ArrowError::ExternalError(Box::new(error)))?;
    Ok(vector.to_string())
}
