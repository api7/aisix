//! The client connections of each proxy worker, and what its limit
//! (`proxy.max_connections_per_worker`) did when it was near or reached.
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
    /// The busy connections in the upper half, the idle ones in the lower, so
    /// that nobody reads the two of different moments.
    open: AtomicU64,
    idle_closed: AtomicU64,
    rejected: AtomicU64,
}

/// What one worker's numbers are now. The last two only grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectionReading {
    pub worker: usize,
    /// The connections the worker has places for.
    pub limit: u64,
    /// Connections with a request in progress or on its way in, and WebSocket
    /// sessions.
    pub busy: u64,
    /// Connections that wait for a request, also those that have not had one
    /// yet.
    pub idle: u64,
    /// Connections closed to make room, while they waited for another
    /// request.
    pub idle_closed: u64,
    /// New connections closed before anything was answered on them: at once,
    /// because no place was free, or for a newer one, because their first
    /// request had not been read yet.
    pub rejected: u64,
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
            open: AtomicU64::new(0),
            idle_closed: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    pub fn read(&self) -> ConnectionReading {
        let open = self.open.load(Relaxed);
        ConnectionReading {
            worker: self.worker,
            limit: self.limit,
            busy: open >> 32,
            idle: open & u64::from(u32::MAX),
            idle_closed: self.idle_closed.load(Relaxed),
            rejected: self.rejected.load(Relaxed),
        }
    }

    /// The connections open now.
    pub fn set_open(&self, busy: usize, idle: usize) {
        self.open.store((busy as u64) << 32 | idle as u64, Relaxed);
    }

    pub fn count_idle_closed(&self) {
        self.idle_closed.fetch_add(1, Relaxed);
    }

    pub fn count_rejected(&self) {
        self.rejected.fetch_add(1, Relaxed);
    }
}

impl ConnectionReading {
    /// All connections open.
    pub fn open(&self) -> u64 {
        self.busy + self.idle
    }

    /// What happened because of the limit, by the name the metric
    /// and the log use for it.
    pub fn over_limit(&self) -> [(&'static str, u64); 2] {
        [
            ("idle_closed", self.idle_closed),
            ("rejected", self.rejected),
        ]
    }
}
