//! Each proxy worker's places, and what its limit
//! (`proxy.max_connections_per_worker`) did once they were all taken.
//!
//! Process-wide like [`crate::memory::register_runtime`]: a worker is built
//! deep inside the listener, far from any handle to the metrics. Only the
//! worker writes its own numbers, so counting makes no two workers share a
//! cache line; everyone else reads them with [`read`].

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// One worker's numbers.
#[derive(Debug)]
#[repr(align(128))]
pub struct WorkerConnections {
    worker: usize,
    limit: u64,
    in_progress: AtomicU64,
    idle: AtomicU64,
    no_request: AtomicU64,
    refused: AtomicU64,
    idle_closed: AtomicU64,
    requests_lost: AtomicU64,
    closed_without_answer: AtomicU64,
}

/// What one worker's numbers are now. The first three add up to the places
/// in use; the last four only grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectionReading {
    pub worker: usize,
    /// The places the worker has.
    pub limit: u64,
    /// Places held by requests, each until the last byte of its answer is
    /// sent, and by WebSocket sessions.
    pub in_progress: u64,
    /// Connections that have answered every request they were sent.
    pub idle: u64,
    /// Connections that have not sent a complete request head yet.
    pub no_request: u64,
    /// Requests answered with 503 because no place was left.
    pub refused: u64,
    /// Connections without a request that were closed to make room.
    pub idle_closed: u64,
    /// Requests that reached a connection after it had been closed to make
    /// room.
    pub requests_lost: u64,
    /// Connections closed without an answer, because the extra places that
    /// answer 503 were all taken too.
    pub closed_without_answer: u64,
}

static WORKERS: Mutex<Vec<Arc<WorkerConnections>>> = Mutex::new(Vec::new());

/// Report the connections of proxy worker `worker`, which may use `limit`
/// places, through the handle returned.
pub fn register(worker: usize, limit: u64) -> Arc<WorkerConnections> {
    let numbers = Arc::new(WorkerConnections::new(worker, limit));
    WORKERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(numbers.clone());
    numbers
}

/// Every worker's numbers, in the order the workers were registered.
pub fn read() -> Vec<ConnectionReading> {
    let workers = WORKERS.lock().unwrap_or_else(|p| p.into_inner());
    workers.iter().map(|worker| worker.read()).collect()
}

impl WorkerConnections {
    /// Numbers that [`read`] does not report.
    pub fn new(worker: usize, limit: u64) -> Self {
        Self {
            worker,
            limit,
            in_progress: AtomicU64::new(0),
            idle: AtomicU64::new(0),
            no_request: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            idle_closed: AtomicU64::new(0),
            requests_lost: AtomicU64::new(0),
            closed_without_answer: AtomicU64::new(0),
        }
    }

    pub fn read(&self) -> ConnectionReading {
        ConnectionReading {
            worker: self.worker,
            limit: self.limit,
            in_progress: self.in_progress.load(Relaxed),
            idle: self.idle.load(Relaxed),
            no_request: self.no_request.load(Relaxed),
            refused: self.refused.load(Relaxed),
            idle_closed: self.idle_closed.load(Relaxed),
            requests_lost: self.requests_lost.load(Relaxed),
            closed_without_answer: self.closed_without_answer.load(Relaxed),
        }
    }

    /// The places in use now.
    pub fn set_places(&self, in_progress: usize, idle: usize, no_request: usize) {
        self.in_progress.store(in_progress as u64, Relaxed);
        self.idle.store(idle as u64, Relaxed);
        self.no_request.store(no_request as u64, Relaxed);
    }

    pub fn count_refused(&self) {
        self.refused.fetch_add(1, Relaxed);
    }

    pub fn count_idle_closed(&self) {
        self.idle_closed.fetch_add(1, Relaxed);
    }

    pub fn count_request_lost(&self) {
        self.requests_lost.fetch_add(1, Relaxed);
    }

    pub fn count_closed_without_answer(&self) {
        self.closed_without_answer.fetch_add(1, Relaxed);
    }
}

impl ConnectionReading {
    /// What happened because no place was left, by the name the metric and
    /// the log use for it.
    pub fn over_limit(&self) -> [(&'static str, u64); 4] {
        [
            ("refused_503", self.refused),
            ("requests_lost", self.requests_lost),
            ("idle_closed", self.idle_closed),
            ("closed_without_answer", self.closed_without_answer),
        ]
    }
}
