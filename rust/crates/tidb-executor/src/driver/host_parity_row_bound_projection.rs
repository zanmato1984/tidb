//! Adapter entry for an already-bound protobuf expression in the SQL corpus.
use super::*;
use tidb_datatype::Datum;
use tidb_terror::MysqlError;

pub fn row_bound_projection(
    mut expression: Expression,
    names: &[String],
    types: &[FieldType],
    rows: Vec<Vec<Datum>>,
    chunk_size: usize,
    ctx: &crate::StmtContext,
    mut emit: impl FnMut(Vec<Datum>),
) -> Result<(), MysqlError> {
    let output = expression
        .static_type()
        .expect("decoded result type")
        .clone();
    let columns = names
        .iter()
        .zip(types)
        .enumerate()
        .map(|(i, (name, ty))| {
            let mut column = tidb_expr::column::Column::new(i as i64 + 1, ty.clone());
            column.index = i as i64;
            column.orig_name.clone_from(name);
            column
        })
        .collect();
    let input = ExecutorMeta::new(Schema::new(columns), 1, chunk_size, chunk_size);
    let reader = crate::mem_table::MemTableSourceExec::new(input, rows);
    let expr = std::slice::from_mut(&mut expression);
    check_catalog_calls("Projection", expr).map_err(|error| error.to_mysql_error())?;
    let fields = input_fields(&reader).expect("known typed input");
    let input = LogicalSchema::new(&fields, [0; 32]).expect("ordered input schema");
    let binding = bind_projection(
        expr,
        vec![(String::new(), output.clone())],
        input,
        None,
        ctx,
        &mut false,
    )
    .ok_or_else(|| MysqlError::from("the native adapter declined the decoded projection"))?;
    let output = ExecutorMeta::new(
        Schema::new(vec![tidb_expr::column::Column::new(4, output)]),
        2,
        chunk_size,
        chunk_size,
    );
    let mut executor = binding.executor(Box::new(reader), output, ctx.statement_memory(), 1, 2, 1);
    executor
        .open()
        .map_err(|error| DriverError::from(error).to_mysql_error())?;
    let mut chunk = executor.new_chunk();
    let terminal = loop {
        if let Err(error) = executor.next(&mut chunk) {
            break Err(DriverError::from(error).to_mysql_error());
        }
        if chunk.num_rows() == 0 {
            break Ok(());
        }
        for row in 0..chunk.num_rows() {
            emit(chunk.get_row(row).get_datum_row(executor.ret_field_types()));
        }
    };
    let closed = executor
        .close()
        .map_err(|error| DriverError::from(error).to_mysql_error());
    terminal.and(closed)
}
