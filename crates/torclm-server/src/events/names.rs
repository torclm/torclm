//! The public ids of the engine's requests, for the event stream.
//!
//! A request's name is registered before the engine sees the request
//! ([`torclm_engine::EngineHandle::submit_with`]), so no event of it comes first. When its reply
//! ends the name is retired, not forgotten: it stays findable for the next [`RETIRED`]
//! retirements, so a reader a little behind still names the request's last events. A running
//! request's name is never dropped.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use torclm_model::RequestId;

/// Names kept after their request ended.
pub(crate) const RETIRED: usize = torclm_events::RING_CAPACITY;

#[derive(Default)]
struct Inner {
    names: HashMap<u64, Arc<str>>,
    retired: VecDeque<u64>,
}

/// The public id of each live (and recently ended) request.
#[derive(Default)]
pub(crate) struct Names(Mutex<Inner>);

impl Names {
    /// Registers `name` for `id`.
    pub(crate) fn insert(&self, id: RequestId, name: &str) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.names.insert(id.0, Arc::from(name));
    }

    /// The public id of `id`: its name, or `engine-<n>` for one never named (a request submitted
    /// by something else than the HTTP routes).
    pub(crate) fn get(&self, id: RequestId) -> Arc<str> {
        let inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner
            .names
            .get(&id.0)
            .cloned()
            .unwrap_or_else(|| Arc::from(format!("engine-{}", id.0)))
    }

    /// The request ended: its name is kept for [`RETIRED`] more retirements.
    fn retire(&self, id: RequestId) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.retired.push_back(id.0);
        while inner.retired.len() > RETIRED {
            if let Some(old) = inner.retired.pop_front() {
                inner.names.remove(&old);
            }
        }
    }

    /// Names of requests not yet retired.
    pub(crate) fn live(&self) -> usize {
        let inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.names.len().saturating_sub(inner.retired.len())
    }

    /// Names held (live and retired).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .names
            .len()
    }
}

/// Retires a request's name when its reply is done (held with the reply).
pub(crate) struct NameGuard {
    names: Arc<Names>,
    id: RequestId,
}

impl NameGuard {
    /// Registers `name` for `id` and returns the guard that retires it.
    pub(crate) fn register(names: Arc<Names>, id: RequestId, name: &str) -> NameGuard {
        names.insert(id, name);
        NameGuard { names, id }
    }

    #[cfg(test)]
    fn new(names: Arc<Names>, id: RequestId) -> NameGuard {
        NameGuard { names, id }
    }
}

impl Drop for NameGuard {
    fn drop(&mut self) {
        self.names.retire(self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retired_name_stays_for_a_while_then_goes() {
        let names = Arc::new(Names::default());
        names.insert(RequestId(0), "chatcmpl-a");
        drop(NameGuard::new(Arc::clone(&names), RequestId(0)));
        assert_eq!(&*names.get(RequestId(0)), "chatcmpl-a");
        for i in 1..=RETIRED as u64 {
            names.insert(RequestId(i), "x");
            drop(NameGuard::new(Arc::clone(&names), RequestId(i)));
        }
        assert_eq!(&*names.get(RequestId(0)), "engine-0");
        assert_eq!(names.len(), RETIRED);
        // A live request is never dropped, however many end after it.
        names.insert(RequestId(9999), "live");
        for i in 0..2 * RETIRED as u64 {
            drop(NameGuard::new(Arc::clone(&names), RequestId(10_000 + i)));
        }
        assert_eq!(&*names.get(RequestId(9999)), "live");
    }

    /// A name registered for a submission the engine then refuses is retired with the guard,
    /// never left live (the guard is made with the name, and dropped on the error path).
    #[test]
    fn a_refused_submission_retires_its_name() {
        let names = Arc::new(Names::default());
        let refused = || -> Result<NameGuard, ()> {
            let _guard = NameGuard::register(Arc::clone(&names), RequestId(7), "chatcmpl-r");
            Err(())
        };
        assert!(refused().is_err());
        assert_eq!(names.live(), 0);
    }
}
