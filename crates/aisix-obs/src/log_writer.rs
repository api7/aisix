//! A bounded, lossy log sink: the request path never blocks on logging.
//!
//! The subscriber used to hand each formatted event straight to
//! `std::io::stderr`, from whatever thread produced it. In a container
//! that descriptor is a 64 KiB pipe to the runtime's log shim, and when
//! the shim stops draining it — kubelet rotating and gzipping the
//! container log is the routine cause, at this gateway's log volume every
//! ~40 seconds — the pipe fills and `write` blocks. With one request
//! worker per core that blocks the worker: measured on the benchmark
//! gateway, the only request thread sat in `pipe_write` for 0.65 s with
//! the process at 0.00 CPU, `/livez` took 663 ms, and every request in
//! flight finished in one burst when the pipe drained.
//!
//! So events go into a fixed-size queue and one dedicated thread drains
//! it. When the queue is full the NEW event is dropped — the alternative,
//! blocking the producer, is the bug. Drops are counted in
//! `aisix_log_lines_dropped_total` and, once the sink catches up, stated
//! once in a warning; a gap in the log that the log itself does not
//! account for would be worse than the gap.
//!
//! Access log lines are buffered, as access logs commonly are: they are
//! written [`FLUSH_INTERVAL`] after the last write, or as soon as
//! [`FLUSH_BYTES`] wait, whichever comes first. Waking the writer for each
//! line cost a request thread a system call per request, and on a busy core
//! a switch to the writer and back. Every other event is written at once,
//! after the lines that were logged before it: what the gateway said last
//! before a crash is what explains the crash.
//!
//! Two things deliberately stay synchronous. A panic still goes straight
//! to stderr, because the default panic hook writes there itself rather
//! than through the subscriber — nothing here may change that, though it
//! is worth knowing that a panic raised while the sink is stuck queues
//! behind the same descriptor lock the writer thread holds, exactly as it
//! did before any of this. And `shutdown` is called on the way out of
//! `main`, so a graceful exit empties the queue before the process goes.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use tracing::{Level, Metadata};
use tracing_subscriber::fmt::MakeWriter;

use crate::access_log;

/// Every event this process has ever dropped.
///
/// Read at scrape time rather than pushed: the writer thread starts in
/// `init_tracing`, long before `Metrics` exists, and this crate keeps no
/// global recorder for it to write to. `Metrics::sync_log_status` turns
/// it into `aisix_log_lines_dropped_total`.
static DROPPED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// How many log events have been dropped since the process started.
pub(crate) fn dropped_total() -> u64 {
    DROPPED_TOTAL.load(Ordering::Relaxed)
}

/// How long an access log line waits for the next write, at most.
const FLUSH_INTERVAL: Duration = Duration::from_secs(1);

/// This many queued bytes are written without waiting any longer.
const FLUSH_BYTES: usize = 4 * 1024 * 1024;

/// Queue depth, in events.
///
/// 32,768 of them are for a stalled sink. At the log volume that provokes
/// this (a few hundred lines a second, ~500 bytes each) that absorbs roughly
/// a minute for about 16 MiB of resident memory — an order of magnitude more
/// than the stalls that were measured, and still bounded. The other 16,384
/// hold [`FLUSH_BYTES`] of access log lines, which are longer than 256 bytes,
/// so a stall that begins just before they are written finds as much room as
/// any other.
pub(crate) const CAPACITY: usize = 32_768 + 16_384;

struct Shared {
    queue: ArrayQueue<Vec<u8>>,
    /// Bytes of the lines in `queue`.
    queued_bytes: AtomicUsize,
    /// Events dropped and not yet named in a warning.
    unwarned: AtomicU64,
    /// Whether the writer is between taking work and finishing it. An
    /// empty queue is NOT an emptied one: the line the writer is parked
    /// inside `write` with has already been popped, so a drain that only
    /// looked at the queue would call a stuck sink drained and then join
    /// a thread that never returns.
    writing: AtomicBool,
    /// Set once, on the way out, to wake and retire the writer thread.
    stopping: AtomicBool,
    /// The writer thread, set by itself before its first look at the queue.
    writer: OnceLock<Thread>,
}

impl Shared {
    /// Queue `line`, and have it written at once unless `may_wait`.
    fn push(&self, line: Vec<u8>, may_wait: bool) {
        // The writer retires as soon as it finds the queue empty with the
        // flag set, so an event enqueued after that point would sit there
        // with no consumer and no accounting. Counting it as dropped is
        // honest and cheap; SEALING the queue would mean the producer
        // taking a lock, which is the one thing this must never do. The
        // window left is between this load and the writer's exit, inside
        // a process that is already on its way out.
        if self.stopping.load(Ordering::Acquire) {
            DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let len = line.len();
        // Counted before the push so the writer, which subtracts on pop,
        // can never take the total below zero.
        let queued = self.queued_bytes.fetch_add(len, Ordering::Relaxed);
        if self.queue.push(line).is_err() {
            self.queued_bytes.fetch_sub(len, Ordering::Relaxed);
            // Counted here rather than by the writer thread, because the
            // writer is parked inside the stuck sink for exactly as long
            // as the drops are happening — folding them in from there
            // would publish zero for the whole window the metric exists
            // to describe.
            DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
            self.unwarned.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // The writer sleeps in `park_timeout`: a wake-up that comes before
        // it goes to sleep makes it look at the queue once more.
        let full = queued < FLUSH_BYTES && queued + len >= FLUSH_BYTES;
        if !may_wait || full {
            self.wake();
        }
    }

    /// Make the writer look at the queue now.
    fn wake(&self) {
        if let Some(writer) = self.writer.get() {
            writer.unpark();
        }
    }

    /// Nothing queued and nothing in flight.
    fn drained(&self) -> bool {
        self.queue.is_empty() && !self.writing.load(Ordering::Acquire)
    }
}

/// A sink that is non-blocking and full (`WouldBlock`) is waited for, as a
/// blocking one is: a second of access log lines in one go is more than the
/// 64 KiB of a pipe, however fast its reader is. When its reader reads
/// nothing for [`Self::patience`], every line that does not fit is refused
/// at once from then on, until the reader goes on.
struct Patient<S> {
    sink: S,
    patience: Duration,
    /// Since when the sink is full, and how many bytes it has to take until
    /// it is clear that somebody reads: as many as did not fit. Shorter lines
    /// may still fit without that. No more than 4096, because a pipe with that
    /// much room takes a part of any longer line.
    full: Option<(Instant, usize)>,
    /// Whether the sink took a line only in part so far.
    mid_line: bool,
}

impl<S: Write> Patient<S> {
    /// A line that was given up in the middle is ended first, so that this
    /// one does not become a part of it.
    fn write_line(&mut self, line: &[u8]) -> std::io::Result<()> {
        if self.mid_line {
            self.write_all(b"\n")?;
        }
        self.write_all(line)
    }
}

impl<S: Write> Write for Patient<S> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        loop {
            match self.sink.write(bytes) {
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    let (since, _) = *self
                        .full
                        .get_or_insert((Instant::now(), bytes.len().min(4096)));
                    if since.elapsed() >= self.patience {
                        return Err(error);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                result => {
                    if let (Ok(taken), Some((_, missing))) = (&result, &mut self.full) {
                        *missing = missing.saturating_sub(*taken);
                    }
                    self.full = self.full.filter(|(_, missing)| *missing > 0);
                    if let Ok(taken @ 1..) = result {
                        self.mid_line = bytes[taken - 1] != b'\n';
                    }
                    return result;
                }
            }
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.sink.flush()
    }
}

/// Handle for `MakeWriter`: cloned per event, holds no lock.
#[derive(Clone)]
pub(crate) struct QueueWriter {
    shared: Arc<Shared>,
    /// See [`Shared::push`].
    may_wait: bool,
    /// One event is one `write_all` from the fmt layer; this collects the
    /// bytes of the event being formatted right now.
    pending: Vec<u8>,
}

/// The event as a single line: a line break inside a value or a message is
/// written as `\n` / `\r`, so text a caller chose cannot read as a log line of
/// its own.
fn one_line(mut event: Vec<u8>) -> Vec<u8> {
    let end = event.len() - usize::from(event.ends_with(b"\n"));
    if !event[..end].iter().any(|b| matches!(b, b'\n' | b'\r')) {
        return event;
    }
    let tail = event.split_off(end);
    let mut line = Vec::with_capacity(event.len() + 16);
    for byte in event {
        match byte {
            b'\n' => line.extend_from_slice(b"\\n"),
            b'\r' => line.extend_from_slice(b"\\r"),
            byte => line.push(byte),
        }
    }
    line.extend(tail);
    line
}

impl Write for QueueWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if !self.pending.is_empty() {
            self.shared
                .push(one_line(std::mem::take(&mut self.pending)), self.may_wait);
        }
        Ok(())
    }
}

impl Drop for QueueWriter {
    fn drop(&mut self) {
        // The fmt layer drops the writer instead of flushing it.
        let _ = self.flush();
    }
}

/// `MakeWriter` handing out [`QueueWriter`]s onto one shared queue.
#[derive(Clone)]
pub(crate) struct LogQueue {
    shared: Arc<Shared>,
}

impl<'a> MakeWriter<'a> for LogQueue {
    type Writer = QueueWriter;

    fn make_writer(&'a self) -> Self::Writer {
        QueueWriter {
            shared: Arc::clone(&self.shared),
            may_wait: false,
            pending: Vec::new(),
        }
    }

    fn make_writer_for(&'a self, meta: &Metadata<'_>) -> Self::Writer {
        let mut writer = self.make_writer();
        writer.may_wait = *meta.level() == Level::INFO && meta.target() == access_log::TARGET;
        writer
    }
}

/// Everything the process keeps after installing the subscriber: the
/// queue to flush and the thread to retire.
pub(crate) struct LogWriter {
    shared: Arc<Shared>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl LogWriter {
    /// Lines waiting to be written, and their bytes.
    pub(crate) fn depth(&self) -> (u64, u64) {
        (
            self.shared.queue.len() as u64,
            self.shared.queued_bytes.load(Ordering::Relaxed) as u64,
        )
    }

    /// Start the writer thread draining into `sink`.
    pub(crate) fn start(
        sink: impl Write + Send + 'static,
        capacity: usize,
    ) -> (LogQueue, LogWriter) {
        Self::start_flushing_every(FLUSH_INTERVAL, sink, capacity)
    }

    fn start_flushing_every(
        interval: Duration,
        sink: impl Write + Send + 'static,
        capacity: usize,
    ) -> (LogQueue, LogWriter) {
        let mut sink = Patient {
            sink,
            patience: interval,
            full: None,
            mid_line: false,
        };
        let shared = Arc::new(Shared {
            queue: ArrayQueue::new(capacity),
            queued_bytes: AtomicUsize::new(0),
            unwarned: AtomicU64::new(0),
            writing: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            writer: OnceLock::new(),
        });
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("log-writer".into())
            .spawn(move || {
                // Deliberately NOT demoted: this thread is the only way a
                // queued line reaches the log, and anything waiting on it
                // is holding memory.
                let _ = worker.writer.set(std::thread::current());
                let mut unreported = 0_u64;
                // Lines the sink refused since it last accepted one.
                let mut failed = 0_u64;
                loop {
                    // Raised before the pop, so the flag is never false
                    // with a line already taken off the queue.
                    worker.writing.store(true, Ordering::Release);
                    let mut wrote = false;
                    while let Some(line) = worker.queue.pop() {
                        worker.queued_bytes.fetch_sub(line.len(), Ordering::Relaxed);
                        match sink.write_line(&line) {
                            // Reported only once lines get through again:
                            // before that the report would be lost too.
                            Ok(()) => unreported += std::mem::take(&mut failed),
                            Err(_) => {
                                failed += 1;
                                DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        wrote = true;
                    }
                    if wrote {
                        let _ = sink.flush();
                    }
                    unreported += worker.unwarned.swap(0, Ordering::Relaxed);
                    // Only once the sink has caught up, so a sustained
                    // stall does not spend the queue on its own report.
                    //
                    // `writing` stays raised across this: an owed summary
                    // is work in flight exactly as a popped line is. Were
                    // it lowered first, a concurrent `shutdown` could see
                    // a drained sink in the gap, set `stopping`, and then
                    // `push` would discard the very line that accounts
                    // for the gap.
                    //
                    // The `continue` below skips the stop check, so this
                    // loop terminates only because `push` never feeds
                    // `unwarned` once `stopping` is set: the counter
                    // freezes there, one more report drains it, and the
                    // pass after that returns. Teaching that branch to
                    // count into `unwarned` would spin here forever.
                    if unreported > 0 && worker.queue.is_empty() {
                        tracing::warn!(
                            dropped = unreported,
                            "log sink fell behind; dropped log events",
                        );
                        unreported = 0;
                        continue;
                    }
                    worker.writing.store(false, Ordering::Release);
                    if !worker.stopping.load(Ordering::Acquire) {
                        std::thread::park_timeout(interval);
                    } else if worker.queue.is_empty() {
                        return;
                    }
                }
            })
            .expect("spawn the log writer thread");
        (
            LogQueue {
                shared: Arc::clone(&shared),
            },
            LogWriter {
                shared,
                thread: Mutex::new(Some(thread)),
            },
        )
    }

    /// Wait until the queue is empty, or `deadline` passes.
    ///
    /// Returns whether it drained. Does not stop the writer, so logging
    /// keeps working afterwards.
    pub(crate) fn flush(&self, deadline: Duration) -> bool {
        let until = Instant::now() + deadline;
        loop {
            if self.shared.drained() {
                return true;
            }
            if Instant::now() >= until {
                return false;
            }
            self.shared.wake();
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Drain and retire the writer thread. Later events are discarded.
    ///
    /// The join is conditional on the drain having finished, and that is
    /// the whole point: the writer only checks the stop flag after
    /// emptying the queue, so a sink that is still refusing to accept
    /// bytes leaves it parked in `write` forever. Joining unconditionally
    /// would hang the process exactly in the scenario this module exists
    /// for, waiting for a consumer that has already stopped consuming.
    /// Abandoning the thread costs the queued lines, which a stuck sink
    /// was never going to take anyway.
    pub(crate) fn shutdown(&self, deadline: Duration) -> bool {
        let drained = self.flush(deadline);
        self.shared.stopping.store(true, Ordering::Release);
        self.shared.wake();
        if !drained {
            return false;
        }
        if let Some(thread) = self.thread.lock().expect("log writer handle").take() {
            let _ = thread.join();
        }
        true
    }

    #[cfg(test)]
    fn dropped(&self) -> u64 {
        self.shared.unwarned.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn queued(&self) -> usize {
        self.shared.queue.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Condvar;

    /// A sink that blocks in `write_all` until it is released, standing in
    /// for a container log pipe nobody is draining.
    #[derive(Clone)]
    struct BlockedSink {
        gate: Arc<(Mutex<bool>, Condvar)>,
        written: Arc<Mutex<Vec<u8>>>,
    }

    impl BlockedSink {
        fn new() -> Self {
            Self {
                gate: Arc::new((Mutex::new(false), Condvar::new())),
                written: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn release(&self) {
            *self.gate.0.lock().expect("gate") = true;
            self.gate.1.notify_all();
        }
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.written.lock().expect("written")).into_owned()
        }
    }

    impl Write for BlockedSink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let mut open = self.gate.0.lock().expect("gate");
            while !*open {
                open = self.gate.1.wait(open).expect("gate");
            }
            drop(open);
            self.written
                .lock()
                .expect("written")
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn line(n: usize) -> Vec<u8> {
        format!("line-{n}\n").into_bytes()
    }

    /// `DROPPED_TOTAL` is process-global — it is read at scrape time, long
    /// after any single writer is gone — so a test that reads it and a test
    /// that drops into it cannot run at the same time: the reader counts
    /// the other one's drops as its own. Every test that touches the
    /// counter takes this first.
    static OWNS_THE_DROP_COUNTER: Mutex<()> = Mutex::new(());

    fn owning_the_drop_counter() -> std::sync::MutexGuard<'static, ()> {
        // A poisoned lock means some earlier test panicked while holding
        // it; the counter is still usable, and hiding that failure behind
        // a second one helps nobody.
        OWNS_THE_DROP_COUNTER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn a_blocked_sink_does_not_block_the_emitting_thread() {
        let sink = BlockedSink::new();
        let (queue, writer) = LogWriter::start(sink.clone(), 64);
        let started = Instant::now();
        for n in 0..32 {
            let mut w = queue.make_writer();
            w.write_all(&line(n)).expect("queued");
        }
        let emitted = started.elapsed();
        assert!(
            emitted < Duration::from_millis(200),
            "emitting must not wait on the sink, took {emitted:?}",
        );
        assert_eq!(writer.dropped(), 0, "nothing was dropped below the bound");
        sink.release();
        assert!(writer.shutdown(Duration::from_secs(5)), "queue drains");
        assert!(sink.text().contains("line-31"), "got: {}", sink.text());
    }

    #[test]
    fn events_past_the_bound_are_dropped_and_counted() {
        let _counter = owning_the_drop_counter();
        let sink = BlockedSink::new();
        let (queue, writer) = LogWriter::start(sink.clone(), 8);
        // Park the writer thread inside the blocked sink first. Were it free
        // to take a line off the queue at any point of the flood below, it
        // would open one slot at a moment the test does not control, and
        // whichever later line landed there would be written.
        queue.make_writer().write_all(&line(0)).expect("accepted");
        let deadline = Instant::now() + Duration::from_secs(5);
        while writer.queued() != 0 {
            assert!(Instant::now() < deadline, "the writer never took line-0");
            std::thread::sleep(Duration::from_millis(1));
        }
        for n in 1..=40 {
            let mut w = queue.make_writer();
            w.write_all(&line(n)).expect("accepted");
        }
        assert_eq!(
            writer.dropped(),
            32,
            "the 40 events minus the bound of 8 are dropped",
        );
        sink.release();
        writer.shutdown(Duration::from_secs(5));
        let text = sink.text();
        assert!(
            text.contains("line-0\n")
                && text.contains("line-8\n")
                && !text.contains("line-9\n")
                && !text.contains("line-40\n"),
            "the NEW event is the one dropped, got: {text}",
        );
    }

    /// A disk that is full for a while, then is not.
    #[test]
    fn lines_the_sink_refuses_are_counted_and_reported_once_it_accepts_again() {
        struct FullDisk {
            full: Arc<AtomicBool>,
            written: Arc<Mutex<Vec<u8>>>,
        }
        impl Write for FullDisk {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if self.full.load(Ordering::SeqCst) {
                    return Err(std::io::ErrorKind::StorageFull.into());
                }
                self.written.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let _counter = owning_the_drop_counter();
        let (full, written) = (Arc::new(AtomicBool::new(true)), Arc::default());
        let sink = FullDisk {
            full: Arc::clone(&full),
            written: Arc::clone(&written),
        };
        let (queue, writer) = LogWriter::start(sink, 64);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(queue.clone())
            .finish();
        let before = dropped_total();
        let _guard = tracing::subscriber::set_default(subscriber);
        for n in 0..5 {
            queue.make_writer().write_all(&line(n)).unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while dropped_total() - before < 5 {
            assert!(
                Instant::now() < deadline,
                "the refused lines were not counted"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        full.store(false, Ordering::SeqCst);
        queue.make_writer().write_all(&line(5)).unwrap();
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert_eq!(dropped_total() - before, 5);
        assert_eq!(*written.lock().unwrap(), line(5));
    }

    #[test]
    fn shutdown_flushes_what_is_queued() {
        let sink = BlockedSink::new();
        let (queue, writer) = LogWriter::start(sink.clone(), 1024);
        for n in 0..500 {
            let mut w = queue.make_writer();
            w.write_all(&line(n)).expect("accepted");
        }
        assert!(writer.queued() > 0, "the sink has not drained anything yet");
        let (lines, bytes) = writer.depth();
        assert_eq!(lines as usize, writer.queued());
        assert!(
            bytes >= lines * line(0).len() as u64,
            "every queued line's bytes are counted: {lines} lines, {bytes} bytes"
        );
        sink.release();
        assert!(
            writer.shutdown(Duration::from_secs(5)),
            "shutdown reports a completed drain",
        );
        assert_eq!(writer.depth(), (0, 0), "a drained queue holds no bytes");
        let text = sink.text();
        for n in [0, 250, 499] {
            assert!(text.contains(&format!("line-{n}\n")), "missing line-{n}");
        }
    }

    /// An event that arrives after the writer has been told to stop has
    /// no consumer left, so it has to be counted rather than queued.
    #[test]
    fn events_arriving_after_shutdown_are_counted_not_silently_queued() {
        let _counter = owning_the_drop_counter();
        let sink = BlockedSink::new();
        sink.release();
        let (queue, writer) = LogWriter::start(sink.clone(), 64);
        assert!(writer.shutdown(Duration::from_secs(5)), "queue drains");
        let before = dropped_total();
        let mut w = queue.make_writer();
        w.write_all(&line(0)).expect("accepted");
        drop(w);
        assert_eq!(
            dropped_total(),
            before + 1,
            "a late event must land in the drop total, not in the queue",
        );
        assert_eq!(writer.queued(), 0, "and not in the queue either");
    }

    /// The scenario this module exists for must not become a process
    /// that will not exit.
    ///
    /// One line into a queue with room for 64 is the case that matters:
    /// the writer pops it and parks inside the sink, so the QUEUE is
    /// empty while the line is still unwritten. A drain that only asked
    /// the queue would call that drained and then join forever.
    #[test]
    fn shutdown_gives_up_on_a_sink_that_never_drains() {
        let sink = BlockedSink::new();
        let (queue, writer) = LogWriter::start(sink.clone(), 64);
        let mut w = queue.make_writer();
        w.write_all(&line(0)).expect("accepted");
        drop(w);
        // Let the writer take it off the queue and park in the sink.
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until && writer.queued() > 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(writer.queued(), 0, "the writer has taken the line");

        let started = Instant::now();
        assert!(
            !writer.shutdown(Duration::from_millis(200)),
            "a line still inside the sink is not a drained queue",
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "shutdown must not wait on a sink that is not consuming, took {:?}",
            started.elapsed(),
        );
        sink.release();
    }

    /// Longer than any test runs, so that what is written before is written
    /// for another reason.
    const NEVER: Duration = Duration::from_secs(3600);

    /// Keeps each `write` apart.
    #[derive(Clone, Default)]
    struct Writes(Arc<Mutex<Vec<Vec<u8>>>>);

    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().push(bytes.to_vec());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Writes {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().concat()).unwrap()
        }
        #[track_caller]
        fn wait_for(&self, text: &str) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !self.text().contains(text) {
                assert!(Instant::now() < deadline, "{text:?} was never written");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn access_line(request_id: &str) {
        crate::AccessLog {
            method: "POST",
            path: "/v1/chat/completions",
            status: 200,
            latency: Duration::ZERO,
            duration: Duration::ZERO,
            provider: None,
            model: None,
            upstream_model: None,
            provider_key_id: None,
            api_key_id: None,
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            request_id,
            provider_request_id: None,
            served_by_model: None,
            routing_attempt_count: None,
            routing_fallback_count: None,
            error_kind: None,
            error: None,
            mcp: None,
            cache: None,
            request_body_bytes: None,
            response_body_bytes: None,
        }
        .emit();
    }

    /// Log access lines until one is still not written 50 ms later. A writer
    /// that was woken just before may take the first ones along.
    fn access_line_that_waits(writes: &Writes) -> String {
        for n in 0..10 {
            let id = format!("waits-{n}");
            access_line(&id);
            std::thread::sleep(Duration::from_millis(50));
            if !writes.text().contains(&id) {
                return id;
            }
        }
        panic!("every access log line was written at once");
    }

    #[test]
    fn an_access_line_waits_and_any_other_event_is_written_at_once_behind_it() {
        let writes = Writes::default();
        let (queue, writer) = LogWriter::start_flushing_every(NEVER, writes.clone(), 1024);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(Level::DEBUG)
            .with_writer(queue)
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        let others: [(&str, fn()); 4] = [
            ("an error", || tracing::error!("an error")),
            ("a warning", || tracing::warn!("a warning")),
            ("some news", || tracing::info!("some news")),
            ("a detail", || tracing::debug!("a detail")),
        ];
        for (text, log) in others {
            let waiting = access_line_that_waits(&writes);
            log();
            writes.wait_for(text);
            let written = writes.text();
            assert!(
                written.find(&waiting) < written.find(text) && written.contains(&waiting),
                "the lines before it go first: {written}"
            );
        }
        let last = access_line_that_waits(&writes);
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert!(writes.text().contains(&last), "a shutdown writes the rest");
    }

    #[test]
    fn an_access_line_is_written_after_the_interval() {
        let writes = Writes::default();
        let interval = Duration::from_millis(300);
        let (queue, _writer) = LogWriter::start_flushing_every(interval, writes.clone(), 1024);
        let _guard =
            tracing::subscriber::set_default(tracing_subscriber::fmt().with_writer(queue).finish());
        let waiting = access_line_that_waits(&writes);
        writes.wait_for(&waiting);
    }

    #[test]
    fn access_lines_that_fill_the_buffer_are_written_whole_and_in_order() {
        let writes = Writes::default();
        let (queue, writer) = LogWriter::start_flushing_every(NEVER, writes.clone(), CAPACITY);
        let mut sent = String::new();
        let mut n = 0;
        while sent.len() < 2 * FLUSH_BYTES {
            let len = 300 + n * 7 % 700;
            let line = format!("{n:0>len$}\n");
            let mut writer = queue.make_writer();
            writer.may_wait = true;
            writer.write_all(line.as_bytes()).unwrap();
            sent.push_str(&line);
            n += 1;
        }
        // Fewer than this many bytes can still be waiting.
        let deadline = Instant::now() + Duration::from_secs(5);
        while writes.text().len() <= sent.len() - FLUSH_BYTES {
            assert!(Instant::now() < deadline, "a full buffer was not written");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert_eq!(writer.depth(), (0, 0));
        assert!(writes.text() == sent, "every line once, in order");
    }

    /// A non-blocking pipe: it holds so many bytes, and is full until its
    /// reader takes them.
    #[derive(Clone, Default)]
    struct Pipe(Arc<Mutex<Vec<u8>>>);

    impl Pipe {
        const HOLDS: usize = 8192;
        fn read(&self) -> Vec<u8> {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }

    impl Write for Pipe {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let mut held = self.0.lock().unwrap();
            let room = Self::HOLDS - held.len();
            if room < bytes.len().min(4096) {
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            let taken = bytes.len().min(room);
            held.extend_from_slice(&bytes[..taken]);
            Ok(taken)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_non_blocking_sink_gets_every_line_that_its_reader_has_time_for() {
        let _owns = owning_the_drop_counter();
        let before = dropped_total();
        let pipe = Pipe::default();
        let (queue, writer) =
            LogWriter::start_flushing_every(Duration::from_secs(5), pipe.clone(), CAPACITY);
        // All at once, and many times what the pipe holds.
        let sent: Vec<u8> = (0..5000).flat_map(line).collect();
        for n in 0..5000 {
            queue.make_writer().write_all(&line(n)).unwrap();
        }
        let mut read = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while read.len() < sent.len() {
            assert!(Instant::now() < deadline, "{} bytes came", read.len());
            read.extend(pipe.read());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(read == sent, "every line once, in order");
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert_eq!(dropped_total(), before);
    }

    #[test]
    fn a_non_blocking_sink_that_nobody_reads_is_not_waited_for_again_and_again() {
        let _owns = owning_the_drop_counter();
        let before = dropped_total();
        let pipe = Pipe::default();
        let patience = Duration::from_millis(100);
        let (queue, writer) = LogWriter::start_flushing_every(patience, pipe.clone(), CAPACITY);
        let from = Instant::now();
        for n in 0..5000 {
            queue.make_writer().write_all(&line(n)).unwrap();
        }
        assert!(writer.flush(Duration::from_secs(5)));
        assert!(from.elapsed() < Duration::from_secs(2), "one wait for all");
        let read = pipe.read();
        let whole = read.iter().filter(|b| **b == b'\n').count() as u64;
        assert!(whole > 0 && read.ends_with(b"\n"));
        assert_eq!(dropped_total() - before, 5000 - whole);
        // It takes lines again once there is room.
        queue.make_writer().write_all(b"later\n").unwrap();
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert!(pipe.read().starts_with(b"later\n"));
    }

    #[test]
    fn short_lines_that_still_fit_do_not_make_the_writer_wait_again() {
        let _owns = owning_the_drop_counter();
        let before = dropped_total();
        // Room for the short lines and for none of the long ones.
        let pipe = Pipe::default();
        let held = Pipe::HOLDS - 8 * 430;
        pipe.0.lock().unwrap().resize(held, b'.');
        let patience = Duration::from_millis(300);
        let (queue, writer) = LogWriter::start_flushing_every(patience, pipe.clone(), CAPACITY);
        for n in 0..8 {
            for len in [3600, 430] {
                let line = format!("{n:0>width$}\n", width = len - 1);
                queue.make_writer().write_all(line.as_bytes()).unwrap();
            }
        }
        assert!(writer.shutdown(4 * patience), "one wait for all");
        assert_eq!(dropped_total() - before, 8);
        let lines = String::from_utf8(pipe.read().split_off(held)).unwrap();
        let expected: String = (0..8).map(|n| format!("{n:0>429}\n")).collect();
        assert_eq!(lines, expected, "what fits arrives");
    }

    #[test]
    fn a_long_line_is_waited_for_as_long_as_somebody_reads() {
        let _owns = owning_the_drop_counter();
        let before = dropped_total();
        let pipe = Pipe::default();
        let patience = Duration::from_millis(500);
        let (queue, writer) = LogWriter::start_flushing_every(patience, pipe.clone(), CAPACITY);
        let sent = "x".repeat(8 * Pipe::HOLDS) + "\n";
        queue.make_writer().write_all(sent.as_bytes()).unwrap();
        // The whole line takes the reader more than twice the patience.
        let mut read = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while read.len() < sent.len() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            let mut held = pipe.0.lock().unwrap();
            let some = held.len().min(2 * 1024);
            read.extend(held.drain(..some));
        }
        assert!(read == sent.as_bytes(), "{} bytes came", read.len());
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert_eq!(dropped_total(), before);
    }

    #[test]
    fn a_line_that_is_cut_off_does_not_take_the_next_one_with_it() {
        let _owns = owning_the_drop_counter();
        let before = dropped_total();
        // Room for a part of the long line, and nobody reads.
        let pipe = Pipe::default();
        let held = 3000;
        pipe.0.lock().unwrap().resize(held, b'.');
        let patience = Duration::from_millis(100);
        let (queue, writer) = LogWriter::start_flushing_every(patience, pipe.clone(), CAPACITY);
        let long = "a".repeat(5999) + "\n";
        queue.make_writer().write_all(long.as_bytes()).unwrap();
        assert!(writer.flush(Duration::from_secs(5)));
        let cut = pipe.read().split_off(held);
        assert!(long.as_bytes().starts_with(&cut) && cut.len() < long.len());
        // The reader goes on.
        for line in [b"next\n", b"last\n"] {
            queue.make_writer().write_all(line).unwrap();
        }
        assert!(writer.shutdown(Duration::from_secs(5)));
        let rest = String::from_utf8(pipe.read()).unwrap();
        assert_eq!(rest, "\nnext\nlast\n");
        assert_eq!(dropped_total() - before, 1);
    }

    #[test]
    fn what_still_fits_in_a_blocking_sink_is_written_when_its_reader_stops() {
        /// Waits until the bytes fit.
        struct Blocking(Pipe);
        impl Write for Blocking {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                loop {
                    match self.0.write(bytes) {
                        Err(_) => std::thread::sleep(Duration::from_millis(1)),
                        taken => return taken,
                    }
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // Room for four of six lines.
        let pipe = Pipe::default();
        let held = Pipe::HOLDS - 4 * 512;
        pipe.0.lock().unwrap().resize(held, b'.');
        let (queue, writer) =
            LogWriter::start_flushing_every(NEVER, Blocking(pipe.clone()), CAPACITY);
        for n in 0..6 {
            let mut writer = queue.make_writer();
            writer.may_wait = true;
            writer.write_all(format!("{n:0>511}\n").as_bytes()).unwrap();
        }
        assert!(!writer.shutdown(Duration::from_millis(200)));
        let lines = String::from_utf8(pipe.0.lock().unwrap()[held..].to_vec()).unwrap();
        let expected: String = (0..4).map(|n| format!("{n:0>511}\n")).collect();
        assert_eq!(lines, expected);
    }

    #[test]
    fn one_event_is_one_queue_entry_even_when_written_in_pieces() {
        let sink = BlockedSink::new();
        sink.release();
        let (queue, writer) = LogWriter::start(sink.clone(), 4);
        let mut w = queue.make_writer();
        w.write_all(b"half ").expect("accepted");
        w.write_all(b"an event\n").expect("accepted");
        drop(w);
        writer.shutdown(Duration::from_secs(5));
        assert_eq!(sink.text(), "half an event\n");
    }

    /// A value logged through its `Display` form is written unquoted, so a line
    /// break in it would otherwise start a second, caller-written line.
    #[test]
    fn a_line_break_inside_an_event_does_not_start_another_line() {
        use tracing_subscriber::layer::SubscriberExt;

        let sink = BlockedSink::new();
        sink.release();
        let (queue, writer) = LogWriter::start(sink.clone(), 4);
        let subscriber = tracing_subscriber::registry().with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .without_time()
                .with_target(false)
                .with_writer(queue),
        );
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(model = %"gpt-4o\r\n INFO forged", "refused");
            tracing::info!(model = %"gpt-4o", "served");
        });
        writer.shutdown(Duration::from_secs(5));
        assert_eq!(
            sink.text(),
            " INFO refused model=gpt-4o\\r\\n INFO forged\n INFO served model=gpt-4o\n"
        );
    }
}
