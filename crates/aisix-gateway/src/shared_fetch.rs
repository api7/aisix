//! A credential fetch several requests wait for together.

use std::future::Future;
use std::sync::{Mutex, PoisonError};

use futures::future::{BoxFuture, FutureExt as _, Shared};
use tracing::Instrument as _;

/// Runs one fetch at a time on a task of its own. A request that stops
/// waiting, because its deadline passed or its client left, does not cancel
/// the fetch for the others.
pub struct SharedFetch<T: Clone> {
    running: Mutex<Option<Shared<BoxFuture<'static, Option<T>>>>>,
}

impl<T: Clone> Default for SharedFetch<T> {
    fn default() -> Self {
        Self {
            running: Mutex::new(None),
        }
    }
}

/// What [`SharedFetch::join`] waited for.
pub struct Joined<T> {
    /// `None` when the fetch's task ended without a result.
    pub result: Option<T>,
    /// Whether this call started the fetch rather than finding it running.
    pub started: bool,
}

impl<T: Clone + Send + Sync + 'static> SharedFetch<T> {
    /// The result of the fetch in progress, or of `fetch` when there is
    /// none. A fetch may have ended between the caller's own look at its
    /// cache and this call, so `fetch` should look again first.
    pub async fn join<F>(&self, fetch: impl FnOnce() -> F) -> Joined<T>
    where
        F: Future<Output = T> + Send + 'static,
    {
        let (fetch, started) = {
            let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
            match running.as_ref().filter(|f| f.peek().is_none()) {
                Some(fetch) => (fetch.clone(), false),
                None => {
                    let task = tokio::spawn(fetch().in_current_span());
                    let fetch = async move { task.await.ok() }.boxed().shared();
                    *running = Some(fetch.clone());
                    (fetch, true)
                }
            }
        };
        Joined {
            result: fetch.await,
            started,
        }
    }
}
