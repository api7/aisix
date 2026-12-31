//! Whether a proxy worker hangs, read from the counters that Tokio keeps of it.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tokio::runtime::RuntimeMetrics;

/// What the names of the proxy workers' runtimes begin with.
pub const WORKER: &str = "tpc-";

/// A worker that has not come to the end of a turn for this long hangs. A turn
/// is 61 polls of tasks at most, so a worker that only has much to do ends
/// many of them a second, however long its queue is. A custom guardrail script
/// that computes for seconds in each of a dozen requests can hold one for as
/// long, and nobody gets an answer from that worker meanwhile.
const HANGS_AFTER: Duration = Duration::from_secs(60);

/// How often a worker has gone to sleep and woken up, and how long it has
/// worked. Tokio moves one of the two at the end of each turn.
type Counters = (u64, Duration);

/// What each worker's counters were, since when, and whether the log says that
/// it hangs.
type Seen = BTreeMap<String, (Counters, Instant, bool)>;

static SEEN: Mutex<Seen> = Mutex::new(BTreeMap::new());

/// Whether a proxy worker hangs: it runs, and has not moved for a minute.
/// Compares with what the last call saw, so it is for health checks, which
/// come again and again.
pub fn is_any() -> bool {
    let seen = &mut *SEEN.lock().unwrap_or_else(|p| p.into_inner());
    let mut is_any = false;
    crate::memory::for_each_runtime(|name, handle| {
        if name.starts_with(WORKER) {
            is_any |= hangs(seen, name, &handle.metrics(), HANGS_AFTER);
        }
    });
    is_any
}

fn hangs(seen: &mut Seen, name: &str, metrics: &RuntimeMetrics, after: Duration) -> bool {
    let counters = (
        metrics.worker_park_unpark_count(0),
        metrics.worker_total_busy_duration(0),
    );
    let is_asleep = counters.0 % 2 == 1;
    match seen.get_mut(name) {
        Some((last, since, is_logged)) if *last == counters && !is_asleep => {
            let hangs = since.elapsed() >= after;
            if hangs && !std::mem::replace(is_logged, true) {
                tracing::error!(
                    worker = name,
                    "a proxy worker hangs: its connections get no answer, and /livez fails"
                );
            }
            hangs
        }
        _ => {
            seen.insert(name.into(), (counters, Instant::now(), false));
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `work` as a worker does, and asks for 400 ms whether it hangs,
    /// with 100 ms as the limit.
    fn ever_hangs(work: impl std::future::Future<Output = ()> + Send + 'static) -> bool {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let metrics = runtime.handle().metrics();
        // It goes on for longer than anybody looks.
        std::thread::spawn(move || {
            runtime.block_on(async {
                let _ = tokio::time::timeout(Duration::from_secs(3), work).await;
            })
        });
        std::thread::sleep(Duration::from_millis(50));
        let mut seen = Seen::new();
        (0..40).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            hangs(&mut seen, "tpc-0", &metrics, Duration::from_millis(100))
        })
    }

    #[test]
    fn a_worker_hangs_when_a_task_does_not_give_it_back() {
        assert!(ever_hangs(async {
            tokio::spawn(async { std::thread::sleep(Duration::from_secs(3)) })
                .await
                .unwrap();
        }));
    }

    #[test]
    fn a_worker_without_work_does_not_hang() {
        assert!(!ever_hangs(std::future::pending()));
    }

    /// Its queue is never empty, so it never sleeps.
    #[test]
    fn a_worker_with_too_much_work_does_not_hang() {
        assert!(!ever_hangs(async {
            for _ in 0..1_000 {
                tokio::spawn(async {
                    loop {
                        std::thread::sleep(Duration::from_micros(200));
                        tokio::task::yield_now().await;
                    }
                });
            }
            std::future::pending().await
        }));
    }
}
