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
    check_projection_catalog_calls(expr).map_err(|error| error.to_mysql_error())?;
    let fields = input_fields(&reader).expect("known typed input");
    let input = LogicalSchema::new(&fields).map_err(|e| {
        DriverError::from(diagnostic(&ctx.statement_memory(), format!("{e:?}"))).to_mysql_error()
    })?;
    let binding = bind_projection(
        expr,
        vec![(String::new(), output.clone())],
        input,
        None,
        ctx,
        &mut false,
    )
    .map_err(|error| error.to_mysql_error())?
    .ok_or_else(|| MysqlError::from("the native adapter declined the decoded projection"))?;
    let output = ExecutorMeta::new(
        Schema::new(vec![tidb_expr::column::Column::new(4, output)]),
        2,
        chunk_size,
        chunk_size,
    );
    let memory = ctx.statement_memory();
    let mut checked = checked_executor_with_stats(
        Box::new(reader),
        memory.clone(),
        None,
        tiforth_routes::Opens::decoded(&memory, false),
    );
    checked.host_parity_plan_id = -1;
    let boundary = Arc::<Boundary>::default();
    let executor = binding.executor(checked, output, memory.clone(), 1, 2, 1, &boundary);
    // The Projection is the route's root: it writes its close records.
    let mut executor = super::super::tiforth_route_stats::RouteStats::default()
        .boundary_to(None, tiforth_routes::Closes::decoded(&memory), 2, &boundary)
        .wrap(executor);
    executor
        .open()
        .map_err(|error| DriverError::from(error).to_mysql_error())?;
    if let Err(error) = tiforth_routes::Opens::decoded(&memory, true).record() {
        let _ = executor.close();
        return Err(DriverError::from(error).to_mysql_error());
    }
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
