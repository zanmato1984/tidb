//! Disposable test hook at the region-checked coprocessor boundary.
use std::sync::{Arc, Mutex};
use tidb_proto::coprocessor::{Request, Response};
pub use tidb_unistore_dbreader::{DbReader, ScanReq};

type Observer = dyn Fn(&Request, &dyn DbReader) -> Option<Response> + Send + Sync;
static OBSERVER: Mutex<Option<Arc<Observer>>> = Mutex::new(None);

pub struct Registration;

impl Drop for Registration {
    fn drop(&mut self) {
        OBSERVER.lock().unwrap().take();
    }
}

pub fn observe(callback: Arc<Observer>) -> Registration {
    assert!(OBSERVER.lock().unwrap().replace(callback).is_none());
    Registration
}

pub(crate) fn response(request: &Request, reader: &dyn DbReader) -> Option<Response> {
    let callback = OBSERVER.lock().unwrap().clone()?;
    callback(request, reader)
}
