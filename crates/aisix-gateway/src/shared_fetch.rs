//! A credential fetch several requests wait for together.

use std::future::Future;
use std::sync::{Mutex, PoisonError};

use futures::future::{BoxFuture, FutureExt as _, Shared};
use tokio::task::AbortHandle;
use tracing::Instrument as _;

/// Runs one fetch at a time on a task of its own. A request that stops
/// waiting, because its deadline passed or its client left, does not cancel
/// the fetch for the others.
pub struct SharedFetch<T: Clone> {
    running: Mutex<Option<Running<T>>>,
}

struct Running<T: Clone> {
    /// Tells whether the fetch has ended. `result` cannot: it learns of the
    /// end only by being polled, so it still looks pending when everyone who
    /// waited for it left first.
    task: AbortHandle,
    result: Shared<BoxFuture<'static, Option<T>>>,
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
            match running.as_ref().filter(|r| !r.task.is_finished()) {
                Some(running) => (running.result.clone(), false),
                None => {
                    let task = tokio::spawn(fetch().in_current_span());
                    let handle = task.abort_handle();
                    let result = async move { task.await.ok() }.boxed().shared();
                    *running = Some(Running {
                        task: handle,
                        result: result.clone(),
                    });
                    (result, true)
                }
            }
        };
        Joined {
            result: fetch.await,
            started,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A fetch that ended after everyone waiting for it had left is over:
    /// the next caller gets a fetch of its own, not that old result.
    #[tokio::test(start_paused = true)]
    async fn a_fetch_nobody_waited_out_is_not_joined_later() {
        let shared = SharedFetch::default();
        let slow = shared.join(|| async {
            tokio::time::sleep(Duration::from_secs(3)).await;
            "old"
        });
        assert!(tokio::time::timeout(Duration::from_secs(1), slow)
            .await
            .is_err());
        tokio::time::sleep(Duration::from_secs(60)).await;

        let next = shared.join(|| async { "new" }).await;
        assert_eq!(next.result, Some("new"));
        assert!(next.started);
    }
}
