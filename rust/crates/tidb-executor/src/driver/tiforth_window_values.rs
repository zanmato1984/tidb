//! Lossless native Chunk carriers for JSON_ARRAYAGG's evaluated input slots.

use super::{admitted, ArrowError, Chunk, ExecError, FieldType, FieldTypeCode};
use arrow_array::{
    Array, ArrayRef, BinaryArray, Decimal128Array, Decimal256Array, FixedSizeBinaryArray,
    Float32Array, ListArray,
};
use arrow_buffer::{i256, NullBuffer};
use arrow_schema::{DataType, Field};
use std::{ops::Range, sync::Arc};
use tidb_datatype::{Decimal, MyDecimal, TimeType, MYDECIMAL_STRUCT_SIZE};
use tidb_expr::tiforth_binding::time_kind;
use tidb_tiforth_statement::input_sites;
use tiforth_memory::HostMemory;
use tiforth_types::{
    decimal_fits, CheckedCivil, DecimalIntermediate, DecimalIntermediateLayout, DecimalReader,
    DecimalWords, DecimalWriter, SqlKind, SqlType, TiDbEnumSet,
};

pub(super) fn civil_kind(ty: &FieldType) -> Option<TimeType> {
    match ty.code() {
        FieldTypeCode::Date => Some(TimeType::Date),
        FieldTypeCode::Datetime => Some(TimeType::DateTime),
        FieldTypeCode::Timestamp => Some(TimeType::Timestamp),
        _ => None,
    }
}

// A merged window column can contain values from different branches.
// Keep the compact single-kind representation for homogeneous declarations.
fn cell_status(
    value: tidb_datatype::Time,
    packed: u64,
    ty: &FieldType,
    fsp: u8,
) -> Result<u8, ArrowError> {
    if fsp > 6 {
        return Err(ArrowError::SchemaError(
            "invalid declared time precision".into(),
        ));
    }
    if Some(value.kind()) == civil_kind(ty) && value.fsp() == fsp {
        // The single-kind representation stores calendar status alone. As in
        // the row reader, the declared kind is checked when the core
        // validates the array, after the packed fields have been read.
        tiforth_types::DateTimeValue::from_packed(packed, fsp).map(|cell| cell.status_code())
    } else {
        let kind = time_kind(value.kind(), value.fsp());
        tiforth_types::DateTimeValue::from_cell(packed, kind).map(|cell| cell.arrow_status())
    }
    .map_err(|e| ArrowError::ComputeError(format!("{e:?}")))
}

/// The bits a Chunk `types.Time` cell (`CoreTime` | type and fsp) and
/// TiDB's packed civil value (`Time.ToPackedUint`) share in place: day,
/// hour, minute and second at bits 24..46.
const CIVIL_IN_PLACE: u64 = ((1 << 46) - 1) & !((1 << 24) - 1);

/// The type and fsp bits of a Chunk `types.Time` cell.
const CIVIL_TYPE: u64 = 0b1111;

/// `Time.ToPackedUint` of a Chunk time cell (`Time::from_go_raw(raw)
/// .to_packed_uint()`, which ignores the type and fsp bits and never
/// fails): the 14-bit year and 4-bit month become `year * 13 + month` at
/// bit 46, the 20-bit microseconds move from bit 4 to bit 0, and the rest
/// stays.
#[inline]
fn packed_of_cell(raw: u64) -> u64 {
    let year_month = ((raw >> 50) & 0x3fff) * 13 + ((raw >> 46) & 0xf);
    (year_month << 46) | (raw & CIVIL_IN_PLACE) | ((raw >> 4) & 0x0f_ffff)
}

/// The Chunk time cell `Time::from_packed_uint(packed, ..)` builds, before
/// its type and fsp bits, for a packed value it accepts ([`packed_fits`]).
#[inline]
fn cell_of_packed(packed: u64) -> u64 {
    let year_month = packed >> 46;
    ((year_month / 13) << 50)
        | ((year_month % 13) << 46)
        | (packed & CIVIL_IN_PLACE)
        | ((packed & 0x0f_ffff) << 4)
}

/// Whether `Time::from_packed_uint` accepts `packed`: its year (the packed
/// `year * 13 + month` over 13) fits 14 bits and its 24-bit microseconds
/// 20. Every other field fits its `CoreTime` bits by construction.
#[inline]
fn packed_fits(packed: u64) -> bool {
    (packed >> 46) / 13 < 1 << 14 && packed & 0x00ff_ffff < 1 << 20
}

/// The DATE, DATETIME or TIMESTAMP input column `slot` under TiForth's
/// civil carrier: each row's packed value (`Time.ToPackedUint`) and its
/// `DateTimeValue` status, a NULL's both zero. A page without a selection
/// whose cells all have the declared type reads the Chunk's 8-byte cells in
/// one pass over its bytes, and the core writes their statuses. Any other
/// page takes [`read_civil_rows`], the row loop, and so does one with a cell
/// the core refuses: that loop names the error, or leaves it to the core's
/// check of the page. TIMESTAMP takes no time zone conversion here.
pub(super) fn read_civil(
    chunk: &Chunk,
    slot: usize,
    ty: &FieldType,
    fields: &arrow_schema::Fields,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    match read_declared_civil(chunk, slot, ty, valid.as_ref(), memory)? {
        Some(array) if array.data_type() == &DataType::Struct(fields.clone()) => Ok(array),
        _ => read_civil_rows(chunk, slot, ty, fields, valid, memory),
    }
}

/// [`read_civil`] of a page whose cells all have the declared type, and
/// `None` for any other page.
fn read_declared_civil(
    chunk: &Chunk,
    slot: usize,
    ty: &FieldType,
    valid: Option<&NullBuffer>,
    memory: &HostMemory,
) -> Result<Option<ArrayRef>, ArrowError> {
    let column = chunk.column(slot);
    if chunk.sel().is_some() || !column.is_fixed() || column.type_size() != 8 {
        return Ok(None);
    }
    let fsp = ty.decimal().max(0);
    let Some(kind) = civil_kind(ty) else {
        return Ok(None);
    };
    let (Ok(zero), Ok(fsp)) = (
        tidb_datatype::Time::from_packed_uint(0, kind, fsp),
        u8::try_from(fsp),
    ) else {
        return Ok(None);
    };
    if zero.fsp() != fsp {
        return Ok(None);
    }
    let declared = zero.go_raw();
    let rows = chunk.num_rows();
    let mut packed = admitted::<u64>(rows, memory, input_sites::PACKED_CIVIL)?;
    let same_type = column.with_buffers(|data, nulls, _| {
        let cells = data
            .get(..rows * 8)
            .ok_or_else(|| ArrowError::SchemaError("unexpected time Chunk cell width".into()))?;
        let nulls = nulls
            .get(..rows.div_ceil(8))
            .ok_or_else(|| ArrowError::SchemaError("unexpected Chunk NULL bitmap length".into()))?;
        let mut other = 0;
        for ((cells, targets), present) in cells
            .chunks(64)
            .zip(packed.as_mut_bytes().chunks_mut(64))
            .zip(nulls)
        {
            let cells = cells.chunks_exact(8).zip(targets.chunks_exact_mut(8));
            for (bit, (cell, target)) in cells.enumerate() {
                let raw = u64::from_ne_bytes(cell.try_into().expect("an 8-byte cell"));
                // All ones for a value, zero for a NULL.
                let keep = u64::from(present >> bit & 1).wrapping_neg();
                other |= (raw ^ declared) & keep;
                target.copy_from_slice(&(packed_of_cell(raw) & keep).to_ne_bytes());
            }
        }
        Ok::<_, ArrowError>(other & CIVIL_TYPE == 0)
    })?;
    if !same_type {
        return Ok(None);
    }
    let Ok(sql_type) = SqlType::new(time_kind(kind, fsp)) else {
        return Ok(None);
    };
    let status = admitted::<u8>(rows, memory, input_sites::CIVIL_STATUS)?;
    Ok(
        CheckedCivil::try_new(sql_type, packed.freeze(), valid.cloned(), status)
            .ok()
            .map(|column| column.array().clone()),
    )
}

fn civil_array(
    fields: &arrow_schema::Fields,
    packed: tiforth_memory::AdmittedScalars<u64>,
    status: tiforth_memory::AdmittedScalars<u8>,
    valid: Option<NullBuffer>,
) -> Result<ArrayRef, ArrowError> {
    let children: Vec<ArrayRef> = vec![
        Arc::new(arrow_array::UInt64Array::new(packed.freeze(), None)),
        Arc::new(arrow_array::UInt8Array::new(status.freeze(), None)),
    ];
    Ok(Arc::new(arrow_array::StructArray::try_new(
        fields.clone(),
        children,
        valid,
    )?))
}

/// The civil input loop: each row's `Time`, its packed value and status. A
/// page [`read_declared_civil`] leaves reads through it; the tests hold
/// [`read_civil`] to it.
pub(super) fn read_civil_rows(
    chunk: &Chunk,
    slot: usize,
    ty: &FieldType,
    fields: &arrow_schema::Fields,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let rows = chunk.num_rows();
    let fsp = u8::try_from(ty.decimal().max(0))
        .map_err(|_| ArrowError::ArithmeticOverflow("native Arrow input exceeds layout".into()))?;
    let mut packed = admitted::<u64>(rows, memory, input_sites::PACKED_CIVIL)?;
    let mut status = admitted::<u8>(rows, memory, input_sites::CIVIL_STATUS)?;
    for (i, dst) in packed.as_mut_bytes().chunks_exact_mut(8).enumerate() {
        let row = chunk.get_row(i);
        if !row.is_null(slot) {
            let time = row.get_time(slot);
            let n = time
                .to_packed_uint()
                .map_err(|e| ArrowError::ComputeError(format!("{e:?}")))?;
            dst.copy_from_slice(&n.to_ne_bytes());
            status.as_mut_bytes()[i] = cell_status(time, n, ty, fsp)?;
        }
    }
    civil_array(fields, packed, status, valid)
}

/// Writes `rows` of a civil result (`values`, its `packed` child) into the
/// DATE, DATETIME or TIMESTAMP column `slot` of `kind` and declared `fsp`:
/// each cell is `Time::from_packed_uint(packed, kind, fsp).go_raw()`, built
/// with bit operations in one batch append ([`Chunk::append_fixed_cells`]);
/// the type and fsp bits come from that constructor once. The rows before
/// the first value it refuses are appended, and its error returned, as the
/// former row loop ([`write_civil_rows`]) does; a column of another width
/// takes that loop. No time zone conversion happens here.
pub(super) fn write_civil(
    values: &arrow_array::StructArray,
    packed: &arrow_array::UInt64Array,
    rows: Range<usize>,
    kind: TimeType,
    fsp: i64,
    slot: usize,
    output: &mut Chunk,
) -> Result<(), ExecError> {
    let metadata = tidb_datatype::Time::from_packed_uint(0, kind, fsp).map(|zero| zero.go_raw());
    let Ok(metadata) = metadata else {
        return write_civil_rows(values, packed, rows, kind, fsp, slot, output);
    };
    let status = values
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::UInt8Array>()
        .ok_or_else(|| ExecError::internal("invalid civil status"))?;
    if !super::fixed_width(output, slot, 8) || status.values()[rows.clone()].iter().any(|&v| v > 2)
    {
        return write_civil_rows(values, packed, rows, kind, fsp, slot, output);
    }
    let natives = &packed.values()[rows.clone()];
    // The first valid row the constructor refuses, if any.
    let refused = if natives.iter().all(|&value| packed_fits(value)) {
        None
    } else {
        (0..natives.len()).find(|&i| !values.is_null(rows.start + i) && !packed_fits(natives[i]))
    };
    let accepted = refused.unwrap_or(natives.len());
    output.append_fixed_cells(
        slot,
        accepted,
        super::batch_validity(values, rows.start),
        |cells| {
            for (cell, &value) in cells.chunks_exact_mut(8).zip(&natives[..accepted]) {
                cell.copy_from_slice(&(cell_of_packed(value) | metadata).to_ne_bytes());
            }
        },
    );
    match refused {
        None => Ok(()),
        Some(i) => {
            let error = tidb_datatype::Time::from_packed_uint(natives[i], kind, fsp)
                .expect_err("a refused packed value");
            Err(ExecError::internal(format!("{error:?}")))
        }
    }
}

/// The former civil output loop: each row's `Time::from_packed_uint`, then
/// `append_time`. The tests hold [`write_civil`] to it.
pub(super) fn write_civil_rows(
    values: &arrow_array::StructArray,
    packed: &arrow_array::UInt64Array,
    rows: Range<usize>,
    kind: TimeType,
    fsp: i64,
    slot: usize,
    output: &mut Chunk,
) -> Result<(), ExecError> {
    for i in rows {
        if values.is_null(i) {
            output.append_null(slot);
        } else {
            let status = values
                .column(1)
                .as_any()
                .downcast_ref::<arrow_array::UInt8Array>()
                .ok_or_else(|| ExecError::internal("invalid civil status"))?;
            let (kind, fsp) = if status.value(i) > 2 {
                let declared = time_kind(kind, fsp as u8);
                let value = tiforth_types::civil_at(values, i, declared)
                    .map_err(|e| ExecError::internal(format!("{e:?}")))?
                    .ok_or_else(|| ExecError::internal("missing civil cell"))?;
                match value.cell_kind(declared) {
                    SqlKind::Date => (TimeType::Date, 0),
                    SqlKind::DateTime { fsp } => (TimeType::DateTime, i64::from(fsp)),
                    SqlKind::Timestamp { fsp } => (TimeType::Timestamp, i64::from(fsp)),
                    _ => return Err(ExecError::internal("invalid civil cell")),
                }
            } else {
                (kind, fsp)
            };
            let value = tidb_datatype::Time::from_packed_uint(packed.value(i), kind, fsp)
                .map_err(|e| ExecError::internal(format!("{e:?}")))?;
            output.append_time(slot, value);
        }
    }
    Ok(())
}

fn invalid_decimal() -> ArrowError {
    ArrowError::ComputeError("native DECIMAL does not fit its bound Arrow scale".into())
}

/// The former DECIMAL input conversion, kept as the oracle of
/// [`cell_coefficient`]: the coefficient at `scale` read digit by digit from
/// Go's `ToString` text of the value.
#[cfg(test)]
fn text_coefficient(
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

/// `10^n` for `n <= 9`.
const POWERS10: [u32; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

/// `magnitude * 10^digits + add`, `None` on overflow.
fn shift_add(magnitude: i256, digits: usize, add: u32) -> Option<i256> {
    magnitude
        .checked_mul(i256::from_i128(i128::from(POWERS10[digits])))?
        .checked_add(i256::from_i128(i128::from(add)))
}

/// The coefficient of a native DECIMAL cell (its 40 raw
/// `MyDecimal` bytes) at the bound `scale`, from its base-1e9 words: the
/// value Go's `ToString` text spells, read as the former text path
/// ([`text_coefficient`]) reads it. Fraction digits past `scale` must be
/// zeros and are dropped, a shorter fraction is padded, and a magnitude
/// that does not fit is an error; a negative zero is 0.
///
/// The text prints the integer words' digits (the first word's
/// `(digits_int - 1) % 9 + 1` low digits, then each further word's nine;
/// leading zeros do not change the value) and `digits_frac` leading digits
/// of the fraction words. With no digits at all it prints the last digit of
/// the first word, whatever its count says.
///
/// # Panics
/// On a cell that is not a valid `MyDecimal`, as `Column::get_my_decimal`
/// does.
fn cell_coefficient(cell: &[u8], scale: usize) -> Result<i256, ArrowError> {
    let valid = |cell: &[u8]| -> Option<(usize, usize)> {
        if cell.len() != MYDECIMAL_STRUCT_SIZE {
            return None;
        }
        let (digits_int, digits_frac) = (cell[0] as i8, cell[1] as i8);
        if cell[3] > 1 || digits_int < 0 || digits_frac < 0 || (cell[2] as i8) < 0 {
            return None;
        }
        let (digits_int, digits_frac) = (digits_int as usize, digits_frac as usize);
        let used = digits_int.div_ceil(9) + digits_frac.div_ceil(9);
        (used <= 9 && (0..used).all(|index| (0..1_000_000_000).contains(&word(cell, index))))
            .then_some((digits_int, digits_frac))
    };
    let (digits_int, digits_frac) =
        valid(cell).expect("chunk decimal cell holds a valid MyDecimal");
    let negative = cell[3] == 1;
    let overflow = invalid_decimal;
    let mut magnitude = i256::ZERO;
    if digits_int == 0 && digits_frac == 0 {
        // Go's `ToString` prints one integer digit: the first word's last.
        let first = word(cell, 0);
        let digit = first - first / 10 * 10;
        let digit = u32::try_from(digit).map_err(|_| invalid_decimal())?;
        magnitude = i256::from(digit as i32);
    }
    let words_int = digits_int.div_ceil(9);
    for index in 0..words_int {
        let mut value = word(cell, index) as u32;
        let mut digits = 9;
        if index == 0 {
            digits = (digits_int - 1) % 9 + 1;
            value %= POWERS10[digits];
        }
        magnitude = shift_add(magnitude, digits, value).ok_or_else(overflow)?;
    }
    let (mut printed, mut kept) = (digits_frac, scale);
    let mut index = words_int;
    while printed > 0 {
        let digits = printed.min(9);
        // The word's `digits` leading digits of its nine.
        let mut value = word(cell, index) as u32 / POWERS10[9 - digits];
        let take = digits.min(kept);
        if take < digits {
            let dropped = POWERS10[digits - take];
            if value % dropped != 0 {
                return Err(invalid_decimal());
            }
            value /= dropped;
        }
        if take > 0 {
            magnitude = shift_add(magnitude, take, value).ok_or_else(overflow)?;
        }
        kept -= take;
        printed -= digits;
        index += 1;
    }
    while kept > 0 {
        let digits = kept.min(9);
        magnitude = shift_add(magnitude, digits, 0).ok_or_else(overflow)?;
        kept -= digits;
    }
    Ok(if negative { -magnitude } else { magnitude })
}

/// Word `index` of a raw `MyDecimal` cell (native-endian, as Go stores it).
#[inline]
fn word(cell: &[u8], index: usize) -> i32 {
    let at = 4 + index * 4;
    i32::from_ne_bytes(cell[at..at + 4].try_into().expect("a four-byte word"))
}

/// The sign, the digit counts and the words of a DECIMAL cell; `None` for one
/// that is no valid `MyDecimal` by its first four bytes.
#[inline(always)]
fn cell_parts(cell: &[u8]) -> Option<(bool, u8, u8, impl Fn(usize) -> u32 + '_)> {
    let cell = <&[u8; MYDECIMAL_STRUCT_SIZE]>::try_from(cell).ok()?;
    let [integer, fraction, shown, negative, ..] = *cell;
    (shown <= 127 && negative <= 1).then_some((negative == 1, integer, fraction, move |index| {
        word(cell, index) as u32
    }))
}

/// The value of a cell that [`DecimalReader`] leaves to its host.
#[cold]
fn odd_cell(cell: &[u8], precision: u8, scale: i8) -> Result<i256, ArrowError> {
    // The former path failed on a negative scale at its first value.
    let scale = usize::try_from(scale).map_err(|_| invalid_decimal())?;
    let value = cell_coefficient(cell, scale)?;
    if !decimal_fits(value, precision) {
        return Err(invalid_decimal());
    }
    Ok(value)
}

/// A Decimal128 or Decimal256 column of the DECIMAL cells of `slot`. A value
/// with fewer fraction digits than the column's scale gets zeros. One with
/// other digits past the scale, or with more digits than the precision, is an
/// error: no column that TiDB stores holds one.
pub(super) fn read_decimal(
    chunk: &Chunk,
    slot: usize,
    data_type: &DataType,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let rows = chunk.num_rows();
    let column = chunk.column(slot);
    let physical = |index: usize| chunk.sel().map_or(index, |sel| sel[index]);
    // Each row's 40 raw bytes, borrowed once for the page; a column of
    // another width reads each row's decimal instead.
    let fixed = column.is_fixed() && column.type_size() == MYDECIMAL_STRUCT_SIZE as i64;
    let convert = |data: &[u8]| {
        let cells = |index: usize, each: &mut dyn FnMut(&[u8]) -> Result<(), ArrowError>| {
            let row = physical(index);
            if column.is_null(row) {
                return Ok(());
            }
            if fixed {
                each(&data[row * MYDECIMAL_STRUCT_SIZE..(row + 1) * MYDECIMAL_STRUCT_SIZE])
            } else {
                each(&column.get_my_decimal(row).to_raw_bytes())
            }
        };
        let reader = |precision, scale| {
            let scale = u8::try_from(scale).ok();
            scale.and_then(|scale| DecimalReader::new(precision, scale))
        };
        match *data_type {
            DataType::Decimal128(precision, scale) => {
                let mut values = admitted::<i128>(rows, memory, input_sites::VALUES)?;
                let reader = reader(precision, scale);
                for (index, dest) in values.as_mut_bytes().chunks_exact_mut(16).enumerate() {
                    cells(index, &mut |cell| {
                        let stored = reader.as_ref().zip(cell_parts(cell));
                        let value =
                            match stored.and_then(|(reader, (negative, int, frac, word))| {
                                reader.decimal128(negative, int, frac, word)
                            }) {
                                Some(value) => value,
                                None => odd_cell(cell, precision, scale)?
                                    .to_i128()
                                    .ok_or_else(invalid_decimal)?,
                            };
                        dest.copy_from_slice(&value.to_ne_bytes());
                        Ok(())
                    })?;
                }
                Ok(Arc::new(
                    Decimal128Array::new(values.freeze(), valid)
                        .with_precision_and_scale(precision, scale)?,
                ) as ArrayRef)
            }
            DataType::Decimal256(precision, scale) => {
                let mut values = admitted::<i256>(rows, memory, input_sites::VALUES)?;
                let reader = reader(precision, scale);
                for (index, dest) in values.as_mut_bytes().chunks_exact_mut(32).enumerate() {
                    cells(index, &mut |cell| {
                        let stored = reader.as_ref().zip(cell_parts(cell));
                        let value =
                            match stored.and_then(|(reader, (negative, int, frac, word))| {
                                reader.decimal256(negative, int, frac, word)
                            }) {
                                Some(value) => value,
                                None => odd_cell(cell, precision, scale)?,
                            };
                        let (low, high) = value.to_parts();
                        dest[..16].copy_from_slice(&low.to_ne_bytes());
                        dest[16..].copy_from_slice(&high.to_ne_bytes());
                        Ok(())
                    })?;
                }
                Ok(Arc::new(
                    Decimal256Array::new(values.freeze(), valid)
                        .with_precision_and_scale(precision, scale)?,
                ) as ArrayRef)
            }
            _ => Err(invalid_decimal()),
        }
    };
    if fixed {
        column.with_buffers(|data, _, _| convert(data))
    } else {
        convert(&[])
    }
}

/// Lossless inverse of native_word_decimal, including working digits
/// not visible in the displayed result and nonconstant default scales.
pub(super) fn read_words(
    chunk: &Chunk,
    slot: usize,
    valid: Option<NullBuffer>,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let size = chunk
        .num_rows()
        .checked_mul(DecimalIntermediate::WIDTH)
        .ok_or_else(invalid_decimal)?;
    let mut data = admitted::<u8>(size, memory, input_sites::VALUES)?;
    for (index, cell) in data
        .as_mut_bytes()
        .as_chunks_mut::<{ DecimalIntermediate::WIDTH }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let row = chunk.get_row(index);
        if !row.is_null(slot) {
            cell.copy_from_slice(&native_words(&row.get_my_decimal(slot))?.encode());
        }
    }
    Ok(Arc::new(FixedSizeBinaryArray::try_new(
        DecimalIntermediate::WIDTH as i32,
        data.freeze().into_inner(),
        valid,
    )?))
}

fn native_words(value: &MyDecimal) -> Result<DecimalIntermediate, ArrowError> {
    tidb_expr::tiforth_binding::decimal_words(value)
        .map_err(|e| ArrowError::ComputeError(format!("invalid DECIMAL words: {e:?}")))
}

/// The DECIMAL column `column` of `field` as a member over it reads it: the
/// words ([`read_words`]) of the cells [`write_decimal`] writes for it.
pub(super) fn decimal_words(
    field: &Field,
    column: &dyn Array,
    write: super::DecimalWrite,
    memory: &HostMemory,
) -> Result<ArrayRef, ArrowError> {
    let failed = |error: ExecError| ArrowError::ComputeError(format!("{error:?}"));
    let size = column
        .len()
        .checked_mul(DecimalIntermediate::WIDTH)
        .ok_or_else(invalid_decimal)?;
    let words = column.as_any().downcast_ref::<FixedSizeBinaryArray>();
    if words.is_some() {
        words_layout(field).map_err(failed)?;
    }
    let narrow = column.as_any().downcast_ref::<Decimal128Array>();
    let wide = column.as_any().downcast_ref::<Decimal256Array>();
    let mut data = admitted::<u8>(size, memory, input_sites::VALUES)?;
    for (row, cell) in data
        .as_mut_bytes()
        .as_chunks_mut::<{ DecimalIntermediate::WIDTH }>()
        .0
        .iter_mut()
        .enumerate()
    {
        if column.is_null(row) {
            continue;
        }
        let raw = match (words, narrow, wide) {
            (Some(words), ..) => word_decimal(words.value(row)),
            (_, Some(narrow), _) => {
                native_decimal(i256::from_i128(narrow.value(row)), narrow.scale())
            }
            (.., Some(wide)) => native_decimal(wide.value(row), wide.scale()),
            _ => Err(ExecError::internal("invalid Arrow DECIMAL column")),
        }
        .map_err(failed)?;
        cell.copy_from_slice(&native_words(&written_decimal(raw, write))?.encode());
    }
    Ok(Arc::new(FixedSizeBinaryArray::try_new(
        DecimalIntermediate::WIDTH as i32,
        data.freeze().into_inner(),
        column.logical_nulls(),
    )?))
}

/// Checks that the DECIMAL `field` holds the word cells a Chunk takes.
fn words_layout(field: &Field) -> Result<(), ExecError> {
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
    Ok(())
}

fn word_decimal(bytes: &[u8]) -> Result<MyDecimal, ExecError> {
    let value =
        DecimalIntermediate::decode(bytes, DecimalIntermediateLayout::Words).map_err(|error| {
            ExecError::internal(format!("invalid TiForth SQL DECIMAL value: {error}"))
        })?;
    native_word_decimal(value)
}

/// The Chunk cell of the value `raw`, as `write` writes it.
fn written_decimal(raw: MyDecimal, write: super::DecimalWrite) -> MyDecimal {
    match write {
        super::DecimalWrite::Original => raw,
        // The native datum writer preserves hidden fractional words.
        super::DecimalWrite::Computed => Decimal::from_my_decimal(&raw).to_chunk_my_decimal_lossy(),
        // Round the exported copy only. Grouping and accumulation read
        // the original work value, including digits past its display scale.
        super::DecimalWrite::Rounded(scale) => Decimal::from_my_decimal(&raw)
            .round_to_scale(scale)
            .to_chunk_my_decimal_lossy(),
    }
}

fn native_word_decimal(value: DecimalIntermediate) -> Result<MyDecimal, ExecError> {
    tidb_expr::tiforth_binding::my_decimal(value)
        .ok_or_else(|| ExecError::internal("invalid TiForth SQL DECIMAL word layout"))
}

pub(super) fn write_decimal(
    field: &Field,
    column: &dyn Array,
    rows: Range<usize>,
    slot: usize,
    output: &mut Chunk,
    write: super::DecimalWrite,
) -> Result<(), ExecError> {
    let cell = |raw: MyDecimal| written_decimal(raw, write);
    if let Some(values) = column.as_any().downcast_ref::<FixedSizeBinaryArray>() {
        words_layout(field)?;
        for bytes in values.iter().skip(rows.start).take(rows.len()) {
            match bytes {
                Some(bytes) => output.append_my_decimal(slot, &cell(word_decimal(bytes)?)),
                None => output.append_null(slot),
            }
        }
        return Ok(());
    }
    let narrow = column.as_any().downcast_ref::<Decimal128Array>();
    let wide = column.as_any().downcast_ref::<Decimal256Array>();
    let (scale, value): (i8, &dyn Fn(usize) -> i256) = match (&narrow, &wide) {
        (Some(values), _) => (values.scale(), &|row| i256::from_i128(values.value(row))),
        (_, Some(values)) => (values.scale(), &|row| values.value(row)),
        _ => return Err(ExecError::internal("invalid Arrow DECIMAL column")),
    };
    let slow = |row: usize| native_decimal(value(row), scale).map(cell);
    if !super::fixed_width(output, slot, MYDECIMAL_STRUCT_SIZE) {
        for row in rows {
            if column.is_null(row) {
                output.append_null(slot);
            } else {
                output.append_my_decimal(slot, &slow(row)?);
            }
        }
        return Ok(());
    }
    let writer = cell_writer(scale, write);
    let mut failed = None;
    let valid = super::batch_validity(column, rows.start);
    output.append_fixed_cells(slot, rows.len(), valid, |cells| {
        let cells = cells.as_chunks_mut::<MYDECIMAL_STRUCT_SIZE>().0;
        if let (Some(writer), Some(values)) = (&writer, narrow) {
            for (cell, &value) in cells.iter_mut().zip(&values.values()[rows.clone()]) {
                put_words(&writer.decimal128(value), cell);
            }
            return;
        }
        for (cell, row) in cells.iter_mut().zip(rows.clone()) {
            let direct = writer
                .as_ref()
                .and_then(|writer| writer.decimal256(value(row)));
            if let Some(words) = direct {
                put_words(&words, cell);
            } else if column.is_valid(row) {
                match slow(row) {
                    Ok(decimal) => *cell = decimal.to_raw_bytes(),
                    Err(error) => {
                        failed = Some(error);
                        return;
                    }
                }
            }
        }
    });
    failed.map_or(Ok(()), Err)
}

/// Writes a coefficient of `scale` as the cell that [`native_decimal`] and
/// [`written_decimal`] give it. `None` where `write` rounds to another scale.
fn cell_writer(scale: i8, write: super::DecimalWrite) -> Option<DecimalWriter> {
    if matches!(write, super::DecimalWrite::Rounded(to) if to != i32::from(scale)) {
        return None;
    }
    DecimalWriter::new(u8::try_from(scale).ok()?)
}

/// Writes `value`, whose fraction digits are all shown, as a DECIMAL cell.
#[inline(always)]
fn put_words(value: &DecimalWords, cell: &mut [u8; MYDECIMAL_STRUCT_SIZE]) {
    let (head, words) = cell.split_at_mut(4);
    head.copy_from_slice(&[
        value.integer_digits,
        value.fraction_digits,
        value.fraction_digits,
        u8::from(value.negative),
    ]);
    for (bytes, word) in words.as_chunks_mut::<4>().0.iter_mut().zip(value.words) {
        *bytes = word.to_ne_bytes();
    }
}

/// A Decimal128 or Decimal256 value with `scale` fraction digits as a
/// native `MyDecimal`: the words of [`MyDecimal::from_scaled_i128`], which
/// are those Go's `FromString` builds from the value's text, the former
/// path ([`text_decimal`]). A value outside `i128` has integer digits at
/// those scales, so a [`DecimalWriter`] gives it the same words. A scale past
/// 36 (where that constructor's padded fraction can overflow its `u128`) or a
/// value whose words do not fit takes the former path, which also names its
/// error.
fn native_decimal(value: i256, scale: i8) -> Result<MyDecimal, ExecError> {
    if let Ok(digits @ 0..=36) = u8::try_from(scale) {
        let direct = match value.to_i128() {
            Some(value) => MyDecimal::from_scaled_i128(value, digits.into(), digits.into()),
            None => DecimalWriter::new(digits)
                .and_then(|writer| writer.decimal256(value))
                .and_then(|words| {
                    let mut cell = [0; MYDECIMAL_STRUCT_SIZE];
                    put_words(&words, &mut cell);
                    MyDecimal::from_raw_bytes(cell).ok()
                }),
        };
        if let Some(decimal) = direct {
            return Ok(decimal);
        }
    }
    text_decimal(value, scale)
}

/// The former DECIMAL output conversion: Go's `FromString` of the value's
/// text at `scale`.
fn text_decimal(value: i256, scale: i8) -> Result<MyDecimal, ExecError> {
    let text = value.to_string();
    let digits = text.strip_prefix('-').unwrap_or(&text).as_bytes();
    let scale = usize::try_from(scale).map_err(|_| ExecError::internal("invalid DECIMAL scale"))?;
    let mut scratch = Vec::with_capacity(68);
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
    Ok(decimal)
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
    write_decimal(
        &field,
        &values.finish(),
        1..3,
        0,
        &mut chunk,
        super::DecimalWrite::Original,
    )
    .unwrap();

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
        let error = write_decimal(
            &field,
            &values,
            rows,
            0,
            &mut chunk,
            super::DecimalWrite::Original,
        )
        .unwrap_err();
        assert!(
            matches!(&error, ExecError::Internal(reason)
                if reason.as_ref() == "unsupported TiForth SQL DECIMAL layout for native Chunk"),
            "{error:?}"
        );
        assert_eq!(chunk.num_rows(), 0);
    }
}

#[cfg(test)]
mod decimal_oracle_tests {
    use super::*;

    /// A fixed xorshift, so a failure reproduces.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// `len` random digits, the first nonzero unless `len` is 1.
        fn digits(&mut self, len: usize) -> String {
            (0..len)
                .map(|i| {
                    let digit = if i == 0 && len > 1 {
                        1 + self.below(9)
                    } else {
                        self.below(10)
                    };
                    char::from(b'0' + digit as u8)
                })
                .collect()
        }
    }

    fn parsed(text: &str) -> MyDecimal {
        let (decimal, error) = MyDecimal::from_string(text.as_bytes());
        assert!(error.is_none(), "{text}: {error:?}");
        decimal
    }

    /// Native cells: Go `FromString` values of every digit split up to 65
    /// digits (random digits and all nines), signs, zeros, values around
    /// 2^127, rounded values whose `resultFrac` is below `digitsFrac`, and
    /// raw layouts `FromString` never builds: a negative zero, no digits at
    /// all, and a first integer word holding more digits than its count.
    fn cells(rng: &mut Rng) -> Vec<[u8; MYDECIMAL_STRUCT_SIZE]> {
        let mut texts = vec![
            "0".to_owned(),
            "0.0".to_owned(),
            "0.00".to_owned(),
            "-0".to_owned(),
            "1".to_owned(),
            "-1".to_owned(),
            "0.5".to_owned(),
            "-0.000000001".to_owned(),
            "999999999".to_owned(),
            "1000000000".to_owned(),
            "123456789.987654321".to_owned(),
            "170141183460469231731687303715884105727".to_owned(),
            "170141183460469231731687303715884105728".to_owned(),
            "-170141183460469231731687303715884105728".to_owned(),
            "-170141183460469231731687303715884105729".to_owned(),
            "340282366920938463463374607431768211455".to_owned(),
            "340282366920938463463374607431768211456".to_owned(),
            "17014118346046923173168730371588410572.8".to_owned(),
            "-17014118346046923173168730371588410572.8".to_owned(),
            "-1701411834604692317316873037158841057.29".to_owned(),
            "1.7014118346046923173168730371588410572".to_owned(),
        ];
        for total in 1..=65 {
            for frac in [0, 1, 2, 4, 9, 10, 18, 29, 30]
                .into_iter()
                .filter(|frac| *frac <= total)
            {
                for nines in [false, true] {
                    let digits = if nines {
                        "9".repeat(total)
                    } else {
                        rng.digits(total)
                    };
                    let (int, fraction) = digits.split_at(total - frac);
                    let int = if int.is_empty() { "0" } else { int };
                    let sign = if rng.below(2) == 0 { "-" } else { "" };
                    texts.push(if frac == 0 {
                        format!("{sign}{int}")
                    } else {
                        format!("{sign}{int}.{fraction}")
                    });
                }
            }
        }
        for _ in 0..3000 {
            let total = 1 + rng.below(65) as usize;
            let frac = (rng.below(31) as usize).min(total);
            let digits = rng.digits(total);
            let (int, fraction) = digits.split_at(total - frac);
            let int = if int.is_empty() { "0" } else { int };
            // Trailing zeros in the fraction, so a narrower scale fits.
            let zeros = "0".repeat(rng.below(4) as usize);
            let sign = if rng.below(2) == 0 { "-" } else { "" };
            texts.push(if frac == 0 {
                format!("{sign}{int}")
            } else {
                format!("{sign}{int}.{fraction}{zeros}")
            });
        }
        let mut cells: Vec<_> = texts
            .iter()
            .map(|text| parsed(text).to_raw_bytes())
            .collect();
        for text in ["2.675", "-123.456789", "0.000999", "99.995"] {
            let mut rounded = parsed(text);
            assert!(rounded
                .round_in_place(2, tidb_datatype::RoundMode::HalfUp)
                .is_none());
            cells.push(rounded.to_raw_bytes());
        }
        let raw = |head: [u8; 4], words: &[i32]| {
            let mut cell = [0u8; MYDECIMAL_STRUCT_SIZE];
            cell[..4].copy_from_slice(&head);
            for (target, word) in cell[4..].chunks_exact_mut(4).zip(words) {
                target.copy_from_slice(&word.to_ne_bytes());
            }
            cell
        };
        cells.extend([
            raw([1, 2, 2, 1], &[0, 0]),    // -0.00
            raw([0, 0, 0, 1], &[]),        // no digits, negative
            raw([0, 0, 0, 0], &[7]),       // no digits; Go prints the word's last digit
            raw([3, 0, 0, 0], &[123_456]), // three digits counted, six stored
            raw([12, 3, 3, 1], &[0, 5, 120_000_000]),
            raw([10, 0, 0, 0], &[0, 0]), // integer words all zero
        ]);
        cells
    }

    /// The Decimal128 value of the former path: its i256 coefficient,
    /// which then had to fit an `i128`.
    fn former_i128(decimal: &MyDecimal, scale: i8) -> Option<i128> {
        text_coefficient(decimal, scale, &mut Vec::new())
            .ok()?
            .to_i128()
    }

    /// `cell_coefficient` (the direct read of the words) gives each cell the
    /// former text path's coefficient at every bound scale, or fails where
    /// it failed: digits past the scale that are not zeros, a magnitude
    /// past `i128` (Decimal128) or `i256` (Decimal256), a negative scale.
    #[test]
    fn direct_read_matches_the_text_path() {
        let mut rng = Rng(0x5eed_d3c1);
        let (mut compared, mut stored) = (0, 0);
        for cell in cells(&mut rng) {
            let decimal = MyDecimal::from_raw_bytes(cell).unwrap();
            for scale in (-2..=38).chain([45, 60, 76]) {
                let former = text_coefficient(&decimal, scale, &mut Vec::new()).ok();
                let direct = usize::try_from(scale).ok();
                let direct = direct.and_then(|scale| cell_coefficient(&cell, scale).ok());
                assert_eq!(direct, former, "{cell:?} scale {scale}");
                let reader = u8::try_from(scale).ok();
                let (negative, int, frac, word) = cell_parts(&cell).unwrap();
                for precision in [38, 65] {
                    let Some(reader) =
                        reader.and_then(|scale| DecimalReader::new(precision, scale))
                    else {
                        continue;
                    };
                    let narrow = reader.decimal128(negative, int, frac, &word);
                    let wide = reader.decimal256(negative, int, frac, &word);
                    for read in [narrow.map(i256::from_i128), wide].into_iter().flatten() {
                        assert_eq!(Some(read), former, "{cell:?} scale {scale}");
                        stored += 1;
                    }
                }
                compared += 1;
            }
        }
        assert!(compared > 100_000 && stored > 1_000, "{compared} {stored}");
    }

    fn memory() -> (crate::StatementMemory, HostMemory) {
        let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        (statement, memory)
    }

    /// The columns of a page: `read_decimal` over a Chunk of `texts` and NULLs.
    fn read(texts: &[Option<&str>], data_type: DataType) -> Result<ArrayRef, ArrowError> {
        let mut chunk = Chunk::new(&[FieldType::new(FieldTypeCode::NewDecimal)], 8, 8);
        for text in texts {
            match text {
                Some(text) => chunk.append_my_decimal(0, &parsed(text)),
                None => chunk.append_null(0),
            }
        }
        let (_statement, memory) = memory();
        let valid = NullBuffer::from(texts.iter().map(Option::is_some).collect::<Vec<_>>());
        read_decimal(&chunk, 0, &data_type, Some(valid), &memory)
    }

    /// A stored value has the fraction digits its column declares, or fewer
    /// that zeros complete; digits past the scale or the precision are an
    /// error, and a NULL reads nothing.
    #[test]
    fn a_stored_column_holds_what_it_declares() {
        let narrow = DataType::Decimal128(5, 2);
        let column = read(
            &[Some("-1.5"), None, Some("999.99"), Some("0.100")],
            narrow.clone(),
        );
        let column = column.unwrap();
        let column = column.as_any().downcast_ref::<Decimal128Array>().unwrap();
        assert_eq!(
            column.iter().collect::<Vec<_>>(),
            [Some(-150), None, Some(99999), Some(10)]
        );
        for text in [
            "0.001",
            "1000",
            "-1000.00",
            "123456789012345678901234567890",
        ] {
            assert!(read(&[Some(text)], narrow.clone()).is_err(), "{text}");
        }
        let wide = DataType::Decimal256(40, 2);
        let most = format!("{}.99", "9".repeat(38));
        assert!(read(&[Some(&most)], wide.clone()).is_ok());
        assert!(read(&[Some(&format!("1{}", "0".repeat(38)))], wide).is_err());
    }

    /// A stored cell can count leading zeros that a written one does not, and
    /// Go makes a double of up to 12 digits another way than of more.
    #[test]
    fn a_double_of_a_written_cell_is_that_of_the_stored_one() {
        let mut rng = Rng(0x5eed_d3c5);
        let mut other_way = 0;
        for scale in 0..=20 {
            let writer = DecimalWriter::new(scale).unwrap();
            for total in 1..=20 {
                for _ in 0..50 {
                    let value: i128 = rng.digits(total).parse().unwrap();
                    let mut cell = [0; MYDECIMAL_STRUCT_SIZE];
                    put_words(&writer.decimal128(-value), &mut cell);
                    let written = MyDecimal::from_raw_bytes(cell).unwrap().to_float64().0;
                    let counted = cell[0].div_ceil(9) * 9;
                    other_way += u32::from((cell[0] + scale <= 12) != (counted + scale <= 12));
                    cell[0] = counted;
                    let stored = MyDecimal::from_raw_bytes(cell).unwrap().to_float64().0;
                    assert_eq!(written.to_bits(), stored.to_bits(), "{value} {scale}");
                }
            }
        }
        assert!(other_way > 1_000, "{other_way}");
    }

    /// `native_decimal` (`MyDecimal::from_scaled_i128`, the former path
    /// past it) builds the cell the former path built from the value's
    /// text, or fails with its error, for values of every digit count up to
    /// 76, at scales 0 to 76 and negative ones; `i128` edges included.
    #[test]
    fn direct_write_matches_the_text_path() {
        let mut rng = Rng(0xdec1_3a1e);
        let mut values = vec![
            i256::ZERO,
            i256::ONE,
            i256::MINUS_ONE,
            i256::from_i128(i128::MAX),
            i256::from_i128(i128::MIN),
            i256::from_i128(i128::MAX) + i256::ONE,
            i256::from_i128(i128::MIN) - i256::ONE,
            i256::MAX,
            i256::MIN + i256::ONE,
        ];
        for digits in 1..=76 {
            for _ in 0..6 {
                let text = rng.digits(digits);
                let value = i256::from_string(&text).unwrap();
                values.push(if rng.below(2) == 0 { value } else { -value });
            }
            let nines = i256::from_string(&"9".repeat(digits)).unwrap();
            values.extend([nines, -nines, nines + i256::ONE]);
        }
        let (mut compared, mut written) = (0, 0);
        let writes = |scale: i32| {
            use super::super::DecimalWrite::{Computed, Original, Rounded};
            [Original, Computed, Rounded(scale), Rounded(scale + 1)]
        };
        for value in values {
            for scale in (-1..=40).chain([45, 60, 76]) {
                for write in writes(scale.into()) {
                    let Some(writer) = cell_writer(scale, write) else {
                        continue;
                    };
                    let narrow = value.to_i128().map(|value| writer.decimal128(value));
                    for words in [narrow, writer.decimal256(value)].into_iter().flatten() {
                        let mut cell = [0xff; MYDECIMAL_STRUCT_SIZE];
                        put_words(&words, &mut cell);
                        let former = text_decimal(value, scale).unwrap();
                        let mut former = written_decimal(former, write).to_raw_bytes();
                        // The text counts the zero before the point, a stored
                        // value does not.
                        if scale > 0 && former[0] == 1 && former[4..8] == [0; 4] {
                            former[0] = 0;
                            former.copy_within(8.., 4);
                            former[MYDECIMAL_STRUCT_SIZE - 4..].fill(0);
                        }
                        assert_eq!(cell, former, "cell of {value} scale {scale}");
                        written += 1;
                    }
                }
                let direct = native_decimal(value, scale);
                let former = text_decimal(value, scale);
                match (&direct, &former) {
                    (Ok(direct), Ok(former)) => assert_eq!(
                        direct.to_raw_bytes(),
                        former.to_raw_bytes(),
                        "{value} scale {scale}"
                    ),
                    _ => assert_eq!(
                        format!("{direct:?}"),
                        format!("{former:?}"),
                        "{value} scale {scale}"
                    ),
                }
                compared += 1;
            }
        }
        assert!(
            compared > 10_000 && written > 30_000,
            "{compared} {written}"
        );
    }
}

#[cfg(test)]
mod civil_oracle_tests {
    use super::*;
    use arrow_array::{StructArray, UInt64Array, UInt8Array};
    use arrow_schema::Fields;
    use tidb_datatype::{FieldTypeCode, Time};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// DATE, then DATETIME and TIMESTAMP at each fsp 0..=6, then a
    /// declaration past 6 (`Time` caps it; `DateTimeValue` refuses it).
    fn declarations() -> Vec<(FieldType, TimeType, i64)> {
        let mut declared = vec![(FieldTypeCode::Date, TimeType::Date, 0)];
        for fsp in 0..=7 {
            declared.push((FieldTypeCode::Datetime, TimeType::DateTime, fsp));
            declared.push((FieldTypeCode::Timestamp, TimeType::Timestamp, fsp));
        }
        declared
            .into_iter()
            .map(|(code, kind, fsp)| {
                let mut ty = FieldType::new(code);
                ty.set_decimal(fsp);
                (ty, kind, fsp)
            })
            .collect()
    }

    /// A valid civil value of `kind` at `fsp`: random fields, the zero date,
    /// the maximum, zero month or day, and non-calendar days.
    fn civil(rng: &mut Rng, kind: TimeType, fsp: i64) -> Time {
        let fields = match rng.below(8) {
            0 => [0, 0, 0, 0, 0, 0, 0],
            1 => [9999, 12, 31, 23, 59, 59, 999_999],
            2 => [2026, 2, 30, 1, 2, 3, 4],
            3 => [
                rng.below(10_000) as i32,
                0,
                rng.below(32) as i32,
                12,
                0,
                0,
                0,
            ],
            _ => [
                rng.below(10_000) as i32,
                rng.below(13) as i32,
                rng.below(32) as i32,
                rng.below(24) as i32,
                rng.below(60) as i32,
                rng.below(60) as i32,
                rng.below(1_000_000) as i32,
            ],
        };
        let [y, mo, d, h, mi, s, us] = fields;
        Time::from_date_checked(y, mo, d, h, mi, s, us, kind, fsp).unwrap()
    }

    fn fields() -> Fields {
        vec![
            Field::new("packed", DataType::UInt64, false),
            Field::new("status", DataType::UInt8, false),
        ]
        .into()
    }

    fn null(row: usize, seed: usize) -> bool {
        (40..51).contains(&row) || (row * 7 + seed) % 6 == 0
    }

    fn memory() -> (crate::StatementMemory, HostMemory) {
        let statement = crate::StatementMemory::new(1 << 26, tidb_vardef::OomAction::Log, 1);
        let memory = tidb_tiforth_statement::bind_page(&statement).unwrap();
        (statement, memory)
    }

    /// Asserts two civil conversions agree: the same arrays (packed values,
    /// statuses, validity, buffer for buffer) or the same error.
    fn same_arrays(
        direct: Result<ArrayRef, ArrowError>,
        rows: Result<ArrayRef, ArrowError>,
        case: &str,
    ) {
        match (direct, rows) {
            (Ok(direct), Ok(rows)) => {
                let (direct, rows) = (direct.to_data(), rows.to_data());
                assert_eq!(direct, rows, "{case}");
                assert_eq!(direct.nulls(), rows.nulls(), "{case}");
                for (direct, rows) in direct.child_data().iter().zip(rows.child_data()) {
                    assert_eq!(direct.buffers(), rows.buffers(), "{case}");
                }
            }
            (direct, rows) => assert_eq!(format!("{direct:?}"), format!("{rows:?}"), "{case}"),
        }
    }

    /// `read_civil` (one pass over the cells) converts pages of every
    /// declaration as the row loop does, NULL runs and mid-byte page
    /// ends included; and fails where it fails, on cells `DateTimeValue`
    /// refuses (hour, minute, second or year out of range, a month past 12
    /// carrying into the year, any raw bits) and on an fsp past 6.
    #[test]
    fn civil_input_matches_the_row_loop() {
        let mut rng = Rng(0xc1_7e11);
        let (_statement, memory) = memory();
        let mut compared = 0;
        for (ty, kind, fsp) in declarations() {
            for rows in [1, 7, 8, 300, 301] {
                let mut chunk = Chunk::new(std::slice::from_ref(&ty), 32, 1024);
                for row in 0..rows {
                    if null(row, fsp as usize) {
                        chunk.append_null(0);
                    } else {
                        chunk.append_time(0, civil(&mut rng, kind, fsp));
                    }
                }
                let case = format!("{kind:?} fsp {fsp} rows {rows}");
                let valid = Some(NullBuffer::from(
                    (0..rows)
                        .map(|row| !null(row, fsp as usize))
                        .collect::<Vec<_>>(),
                ));
                let direct = read_civil(&chunk, 0, &ty, &fields(), valid.clone(), &memory);
                let by_row = read_civil_rows(&chunk, 0, &ty, &fields(), valid, &memory);
                if fsp <= 6 {
                    assert!(direct.is_ok(), "{case}: {direct:?}");
                }
                same_arrays(direct, by_row, &case);
                compared += 1;
            }
            // A refused or raw cell between two valid ones.
            for index in 0..400 {
                let raw = match index % 6 {
                    0 => civil(&mut rng, kind, fsp).go_raw() | (24 + rng.below(8)) << 36,
                    1 => civil(&mut rng, kind, fsp).go_raw() | (60 + rng.below(4)) << 30,
                    2 => civil(&mut rng, kind, fsp).go_raw() | (60 + rng.below(4)) << 24,
                    3 => (10_000 + rng.below(6384)) << 50,
                    4 => (9999 << 50) | ((13 + rng.below(3)) << 46),
                    _ => rng.next(),
                };
                let mut chunk = Chunk::new(std::slice::from_ref(&ty), 4, 4);
                chunk.append_time(0, civil(&mut rng, kind, fsp));
                chunk.append_time(0, Time::from_go_raw_like_go(raw));
                chunk.append_time(0, civil(&mut rng, kind, fsp));
                let direct = read_civil(&chunk, 0, &ty, &fields(), None, &memory);
                let by_row = read_civil_rows(&chunk, 0, &ty, &fields(), None, &memory);
                same_arrays(direct, by_row, &format!("{kind:?} fsp {fsp} raw {raw:#x}"));
                compared += 1;
            }
        }
        assert!(compared > 6000, "{compared}");
    }

    /// The one pass takes a page of valid cells of the declared type, NULL
    /// or not, and leaves one with a cell of another type.
    #[test]
    fn one_pass_reads_the_cells_of_the_declared_type() {
        let (_statement, memory) = memory();
        let day = |kind, fsp| Time::from_date_checked(2024, 2, 29, 0, 0, 0, 0, kind, fsp).unwrap();
        for (ty, kind, fsp) in declarations() {
            for (other, taken) in [(None, fsp <= 6), (Some((TimeType::DateTime, 3)), false)] {
                if other == Some((kind, fsp)) {
                    continue;
                }
                let mut chunk = Chunk::new(std::slice::from_ref(&ty), 32, 1024);
                for _ in 0..70 {
                    chunk.append_time(0, day(kind, fsp.min(6)));
                }
                chunk.append_null(0);
                if let Some((kind, fsp)) = other {
                    chunk.append_time(0, day(kind, fsp));
                }
                let valid = (0..chunk.num_rows()).map(|row| row != 70);
                let valid = NullBuffer::from(valid.collect::<Vec<_>>());
                let read = read_declared_civil(&chunk, 0, &ty, Some(&valid), &memory).unwrap();
                assert_eq!(read.is_some(), taken, "{kind:?} fsp {fsp} {other:?}");
            }
        }
    }

    /// `write_civil` (bit operations, one batch append per page) leaves the
    /// Chunk column as the former row loop does -- cells, NULL bits, a
    /// NULL's bytes, capacities -- over three pages of a (sliced) struct,
    /// the first two ending mid-byte, for every declaration; and where a
    /// packed value is refused (a year past 14 bits, microseconds past 20)
    /// it appends the same rows before failing with the same error.
    #[test]
    fn civil_output_matches_the_row_loop() {
        let mut rng = Rng(0x0dd_c1e5);
        let mut compared = 0;
        for (ty, kind, fsp) in declarations() {
            for round in 0..40 {
                let rows = 300;
                let packed: Vec<u64> = (0..rows + 5)
                    .map(|row| match (round, row % 97) {
                        // Mostly accepted values; a refused one in some rounds.
                        (0..=29, _) | (_, 0..=95) => {
                            civil(&mut rng, kind, fsp.min(6)).to_packed_uint().unwrap()
                                | if rng.below(4) == 0 {
                                    rng.next() & 0x00ff_ffff & !(0xf << 20)
                                } else {
                                    0
                                }
                        }
                        _ => match rng.below(3) {
                            0 => (16384 * 13 + rng.below(1000)) << 46,
                            1 => civil(&mut rng, kind, 6).to_packed_uint().unwrap() | (1 << 20),
                            _ => rng.next(),
                        },
                    })
                    .collect();
                let valid: Vec<bool> = (0..rows + 5).map(|row| !null(row, round)).collect();
                let status = UInt8Array::from(vec![0u8; rows + 5]);
                let full = StructArray::try_new(
                    fields(),
                    vec![Arc::new(UInt64Array::from(packed)), Arc::new(status)],
                    Some(NullBuffer::from(valid)),
                )
                .unwrap();
                let values = full.slice(5, rows);
                let packed = values
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap();
                let mut direct = Chunk::new(std::slice::from_ref(&ty), 32, 1024);
                let mut by_row = Chunk::new(std::slice::from_ref(&ty), 32, 1024);
                let fsp = fsp.max(0);
                for page in [0..37, 37..203, 203..rows] {
                    let one = write_civil(&values, packed, page.clone(), kind, fsp, 0, &mut direct);
                    let other = write_civil_rows(&values, packed, page, kind, fsp, 0, &mut by_row);
                    assert_eq!(
                        format!("{one:?}"),
                        format!("{other:?}"),
                        "{kind:?} fsp {fsp} round {round}"
                    );
                    if one.is_err() {
                        break;
                    }
                }
                assert_eq!(
                    *direct.column(0),
                    *by_row.column(0),
                    "{kind:?} fsp {fsp} round {round}"
                );
                assert_eq!(
                    direct.column(0).memory_usage(),
                    by_row.column(0).memory_usage()
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 17 * 40);
    }

    /// The bit transforms are `Time`'s: `packed_of_cell` is
    /// `from_go_raw(..).to_packed_uint()` on any cell, and `cell_of_packed`
    /// is `from_packed_uint(..).go_raw()` (before its type and fsp bits)
    /// exactly where `packed_fits` says it accepts the value.
    #[test]
    fn civil_bit_transforms_are_times() {
        let mut rng = Rng(0xb17_5);
        for index in 0..200_000u64 {
            let raw = if index < 64 {
                u64::MAX >> index
            } else {
                rng.next()
            };
            let time = Time::from_go_raw(raw).expect("every cell decodes");
            assert_eq!(
                packed_of_cell(raw),
                time.to_packed_uint().unwrap(),
                "{raw:#x}"
            );
            for kind in [TimeType::Date, TimeType::DateTime, TimeType::Timestamp] {
                let built = Time::from_packed_uint(raw, kind, 3);
                assert_eq!(built.is_ok(), packed_fits(raw), "{raw:#x}");
                if let Ok(built) = built {
                    assert_eq!(cell_of_packed(raw), built.go_raw() & !0xf, "{raw:#x}");
                }
            }
        }
    }
}

pub(in crate::driver::physical_builder) fn describe_enum_or_set(
    array: &dyn Array,
    row: usize,
) -> Result<String, ArrowError> {
    let array = array
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| ArrowError::SchemaError("expected raw ENUM/SET bytes".into()))?;
    let name = TiDbEnumSet::label(array.value(row))
        .map_err(|error| ArrowError::SchemaError(error.to_string()))?;
    Ok(String::from_utf8_lossy(name).into_owned())
}

pub(in crate::driver::physical_builder) fn describe_vector(
    array: &dyn Array,
    row: usize,
) -> Result<String, ArrowError> {
    let array = array
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| ArrowError::SchemaError("expected a VECTOR list".into()))?;
    let lanes = array.value(row);
    let lanes = lanes
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| ArrowError::SchemaError("expected the FLOATs of a VECTOR".into()))?;
    let vector = tidb_datatype::VectorFloat32::create(lanes.values().to_vec())
        .map_err(|error| ArrowError::ExternalError(Box::new(error)))?;
    Ok(vector.to_string())
}
