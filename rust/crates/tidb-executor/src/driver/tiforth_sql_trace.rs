// A host parity test records what a route's operators do.
macro_rules! sql_proof_trace {
    ($($arg:tt)*) => {{
        #[cfg(test)]
        crate::host_parity::trace(format_args!($($arg)*));
        #[cfg(not(test))]
        if false {
            _ = format_args!($($arg)*);
        }
    }};
}
