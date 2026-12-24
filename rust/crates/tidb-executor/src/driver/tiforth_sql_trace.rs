// The proof drivers opt in to per-fragment and per-page diagnostics. Keep the
// query's allocation, RU and cancellation accounting active in both modes.
macro_rules! sql_proof_trace {
    ($($arg:tt)*) => {{
        #[cfg(test)]
        crate::host_parity::trace(format_args!($($arg)*));
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| {
            std::env::var("TIFORTH_EXPERIMENT_SQL_ROUTE_TRACE").as_deref() == Ok("on")
        }) {
            crate::driver::physical_builder::row_executor_trace::log_adapter(format_args!($($arg)*));
        }
    }};
}
