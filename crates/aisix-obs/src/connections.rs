//! The client connections of each proxy worker, and what its limit
//! (`proxy.max_connections_per_worker`) did once it was reached.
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
    busy: AtomicU64,
    idle: AtomicU64,
    no_request: AtomicU64,
    refused: AtomicU64,
    idle_closed: AtomicU64,
    closed_without_answer: AtomicU64,
}

/// What one worker's numbers are now. The last three only grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectionReading {
    pub worker: usize,
    /// The connections the worker has places for.
    pub limit: u64,
    /// Connections with a request in progress, and WebSocket sessions.
    pub busy: u64,
    /// Connections that have answered every request they were sent.
    pub idle: u64,
    /// Connections that have not sent a complete request head yet.
    pub no_request: u64,
    /// Requests answered with 503 because their connection had no place.
    pub refused: u64,
    /// Connections without a request in progress that were closed to make
    /// room.
    pub idle_closed: u64,
    /// Connections closed without an answer, because the extra places that
    /// answer 503 were all taken too.
    pub closed_without_answer: u64,
}

static WORKERS: Mutex<Vec<Arc<WorkerConnections>>> = Mutex::new(Vec::new());

/// Report the connections of proxy worker `worker`, which may hold `limit` of
/// them, through the handle returned.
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
            busy: AtomicU64::new(0),
            idle: AtomicU64::new(0),
            no_request: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            idle_closed: AtomicU64::new(0),
            closed_without_answer: AtomicU64::new(0),
        }
    }

    pub fn read(&self) -> ConnectionReading {
        ConnectionReading {
            worker: self.worker,
            limit: self.limit,
            busy: self.busy.load(Relaxed),
            idle: self.idle.load(Relaxed),
            no_request: self.no_request.load(Relaxed),
            refused: self.refused.load(Relaxed),
            idle_closed: self.idle_closed.load(Relaxed),
            closed_without_answer: self.closed_without_answer.load(Relaxed),
        }
    }

    /// The connections open now.
    pub fn set_open(&self, busy: usize, idle: usize, no_request: usize) {
        self.busy.store(busy as u64, Relaxed);
        self.idle.store(idle as u64, Relaxed);
        self.no_request.store(no_request as u64, Relaxed);
    }

    pub fn count_refused(&self) {
        self.refused.fetch_add(1, Relaxed);
    }

    pub fn count_idle_closed(&self) {
        self.idle_closed.fetch_add(1, Relaxed);
    }

    pub fn count_closed_without_answer(&self) {
        self.closed_without_answer.fetch_add(1, Relaxed);
    }
}

impl ConnectionReading {
    /// All connections open.
    pub fn open(&self) -> u64 {
        self.busy + self.idle + self.no_request
    }

    /// What happened because the limit was reached, by the name the metric
    /// and the log use for it.
    pub fn over_limit(&self) -> [(&'static str, u64); 3] {
        [
            ("refused_503", self.refused),
            ("idle_closed", self.idle_closed),
            ("closed_without_answer", self.closed_without_answer),
        ]
    }
}
