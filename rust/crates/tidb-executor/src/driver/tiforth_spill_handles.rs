//! Bounded reuse of descriptors opened by single-page spill reads.

use std::fs::File;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use super::{Dispose, Sealed};

const LIMIT: usize = 128;
static LIVE: AtomicUsize = AtomicUsize::new(0);

struct Permit<'a>(&'a AtomicUsize);

impl<'a> Permit<'a> {
    fn reserve(live: &'a AtomicUsize) -> Option<Self> {
        live.try_update(Relaxed, Relaxed, |used| (used < LIMIT).then_some(used + 1))
            .ok()?;
        Some(Self(live))
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

pub(super) struct RetainedHandle {
    // Close first, return capacity second, then allow the file to be unlinked.
    pub(super) file: File,
    _permit: Permit<'static>,
    _run: Arc<Dispose<Sealed>>,
}

pub(super) fn retain(file: File, run: &Arc<Dispose<Sealed>>) -> Option<RetainedHandle> {
    Some(RetainedHandle {
        _permit: Permit::reserve(&LIVE)?,
        file,
        _run: Arc::clone(run),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_handle_allowance_is_available_after_close() {
        let live = AtomicUsize::new(0);
        let mut held = (0..LIMIT)
            .map(|_| Permit::reserve(&live).unwrap())
            .collect::<Vec<_>>();
        assert!(Permit::reserve(&live).is_none());

        drop(held.pop().unwrap());
        held.push(Permit::reserve(&live).unwrap());
        assert_eq!(live.load(Relaxed), LIMIT);
        drop(held);
        assert_eq!(live.load(Relaxed), 0);
    }
}
