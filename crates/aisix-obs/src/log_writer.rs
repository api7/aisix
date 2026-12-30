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
//! While lines keep coming, the writer looks for them every few
//! milliseconds and writes what has gathered in one `write`. Waking it for
//! each line would cost the request thread a syscall per request.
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
use tracing_subscriber::fmt::MakeWriter;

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

/// Queue depth, in events.
///
/// At the log volume that provokes this (a few hundred lines a second,
/// ~500 bytes each) it absorbs roughly a minute of a stalled sink for
/// about 16 MiB of resident memory — an order of magnitude more than the
/// stalls that were measured, and still bounded.
pub(crate) const CAPACITY: usize = 32_768;

/// How long the writer thread waits for work before looking again at the
/// drop counter and the shutdown flag.
const IDLE_POLL: Duration = Duration::from_millis(100);

/// How long lines gather before the writer thread writes them together.
const GATHER: Duration = Duration::from_millis(5);

/// After this many looks in a row that found nothing, the writer thread
/// parks for [`IDLE_POLL`] and the next line has to wake it.
const QUIET_LOOKS: u32 = 20;

/// Size of one `write`. The line that reaches it still goes along whole.
const BATCH_BYTES: usize = 64 * 1024;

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
    /// Whether the writer is parked after a quiet time, so that a line has
    /// to wake it.
    parked: AtomicBool,
    /// The writer thread, set by itself before it first parks.
    writer: OnceLock<Thread>,
}

impl Shared {
    fn push(&self, line: Vec<u8>) {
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
        self.queued_bytes.fetch_add(len, Ordering::Relaxed);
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
        // Only a load while lines keep coming, since the writer then looks
        // by itself. No wake-up is lost: the writer raises the flag before
        // it checks the queue one last time, and an `unpark` that comes
        // before the park makes the park return at once.
        if self.parked.load(Ordering::SeqCst) && self.parked.swap(false, Ordering::SeqCst) {
            self.wake();
        }
    }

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

/// Lines taken off the queue together, to go out in one `write`.
#[derive(Default)]
struct Batch {
    bytes: Vec<u8>,
    /// Where each line in `bytes` ends.
    ends: Vec<usize>,
}

impl Batch {
    /// Replace the content with the next lines of the queue, `most` at the
    /// most, and return how many there are.
    fn take(&mut self, shared: &Shared, most: usize) -> usize {
        self.bytes.clear();
        // Does nothing unless a very long line has grown it.
        self.bytes.shrink_to(2 * BATCH_BYTES);
        self.ends.clear();
        while self.ends.len() < most && self.bytes.len() < BATCH_BYTES {
            let Some(line) = shared.queue.pop() else {
                break;
            };
            self.bytes.extend_from_slice(&line);
            self.ends.push(self.bytes.len());
        }
        shared
            .queued_bytes
            .fetch_sub(self.bytes.len(), Ordering::Relaxed);
        self.ends.len()
    }

    /// Write the lines. One that the sink refuses is dropped and counted in
    /// `failed`, and the next one gets its own try. Once a line gets through,
    /// `failed` moves to `unreported`: before that the report would be lost
    /// too.
    fn write_to(&self, sink: &mut impl Write, failed: &mut u64, unreported: &mut u64) {
        let (mut at, mut line) = (0, 0);
        while line < self.ends.len() {
            match sink.write(&self.bytes[at..]) {
                Ok(n) if n > 0 => {
                    at += n;
                    let first = line;
                    while self.ends.get(line).is_some_and(|end| *end <= at) {
                        line += 1;
                    }
                    if line > first {
                        *unreported += std::mem::take(failed);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                _ => {
                    *failed += 1;
                    DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
                    at = self.ends[line];
                    line += 1;
                }
            }
        }
    }
}

/// Handle for `MakeWriter`: cloned per event, holds no lock.
#[derive(Clone)]
pub(crate) struct QueueWriter {
    shared: Arc<Shared>,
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
                .push(one_line(std::mem::take(&mut self.pending)));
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
            pending: Vec::new(),
        }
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
        mut sink: impl Write + Send + 'static,
        capacity: usize,
    ) -> (LogQueue, LogWriter) {
        let shared = Arc::new(Shared {
            queue: ArrayQueue::new(capacity),
            queued_bytes: AtomicUsize::new(0),
            unwarned: AtomicU64::new(0),
            writing: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            parked: AtomicBool::new(false),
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
                let mut batch = Batch::default();
                // Looks in a row that found nothing.
                let mut quiet = QUIET_LOOKS;
                loop {
                    // Raised before the pop, so the flag is never false
                    // with a line already taken off the queue.
                    worker.writing.store(true, Ordering::Release);
                    // The line that ends a quiet time goes out by itself, at
                    // once. Otherwise all lines that are there now: those
                    // that come while they are written gather for the next
                    // look, or each would get a `write` of its own.
                    let mut left = if quiet < QUIET_LOOKS {
                        worker.queue.len()
                    } else {
                        1
                    };
                    quiet = (quiet + 1).min(QUIET_LOOKS);
                    while let lines @ 1.. = batch.take(&worker, left) {
                        batch.write_to(&mut sink, &mut failed, &mut unreported);
                        left -= lines;
                        quiet = 0;
                    }
                    if quiet == 0 {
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
                    // Until the sink has caught up there is no wait either.
                    //
                    // The `continue` below skips the stop check, so this
                    // loop terminates only because `push` never feeds
                    // `unwarned` once `stopping` is set: the counter
                    // freezes there, one more report drains it, and the
                    // pass after that returns. Teaching that branch to
                    // count into `unwarned` would spin here forever.
                    if unreported > 0 {
                        if worker.queue.is_empty() {
                            tracing::warn!(
                                dropped = unreported,
                                "log sink fell behind; dropped log events",
                            );
                            unreported = 0;
                        }
                        continue;
                    }
                    worker.writing.store(false, Ordering::Release);
                    if worker.stopping.load(Ordering::Acquire) {
                        if worker.queue.is_empty() {
                            return;
                        }
                        continue;
                    }
                    if quiet < QUIET_LOOKS {
                        std::thread::park_timeout(GATHER);
                        continue;
                    }
                    worker.parked.store(true, Ordering::SeqCst);
                    if worker.queue.is_empty() {
                        std::thread::park_timeout(IDLE_POLL);
                    }
                    worker.parked.store(false, Ordering::SeqCst);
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

    #[test]
    fn lines_that_gathered_go_out_together_whole_and_in_order() {
        #[derive(Clone)]
        struct Writes {
            sink: BlockedSink,
            sizes: Arc<Mutex<Vec<usize>>>,
        }
        impl Write for Writes {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert!(bytes.ends_with(b"\n"), "a line was split");
                self.sizes.lock().unwrap().push(bytes.len());
                self.sink.write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let sink = BlockedSink::new();
        let sizes = Arc::<Mutex<Vec<usize>>>::default();
        let writes = Writes {
            sink: sink.clone(),
            sizes: Arc::clone(&sizes),
        };
        let (queue, writer) = LogWriter::start(writes, 1024);
        let mut sent = String::new();
        for n in 0..1000 {
            let line = format!("{n:0>1023}\n");
            queue.make_writer().write_all(line.as_bytes()).unwrap();
            sent.push_str(&line);
        }
        sink.release();
        assert!(writer.shutdown(Duration::from_secs(5)));
        assert!(sink.text() == sent, "every line once, in order");
        let sizes = sizes.lock().unwrap();
        assert!(sizes.len() <= 20, "1000 lines took {} writes", sizes.len());
        assert!(
            sizes.iter().all(|size| *size <= BATCH_BYTES + 1024),
            "{sizes:?}"
        );
    }

    #[test]
    fn a_refused_line_costs_only_itself_in_a_batch() {
        /// Takes six bytes, then refuses one `write`, then takes all.
        struct Hiccup(Vec<u8>, u32);
        impl Write for Hiccup {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.1 += 1;
                let n = match self.1 {
                    1 => 6,
                    2 => return Err(std::io::ErrorKind::StorageFull.into()),
                    _ => bytes.len(),
                };
                self.0.extend_from_slice(&bytes[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let _counter = owning_the_drop_counter();
        let before = dropped_total();
        let batch = Batch {
            bytes: b"aaa\nbbb\nccc\n".to_vec(),
            ends: vec![4, 8, 12],
        };
        let (mut sink, mut failed, mut unreported) = (Hiccup(Vec::new(), 0), 0, 0);
        batch.write_to(&mut sink, &mut failed, &mut unreported);
        assert_eq!(sink.0, b"aaa\nbbccc\n");
        assert_eq!((failed, unreported, dropped_total() - before), (0, 1, 1));
    }

    #[test]
    fn a_line_after_a_quiet_time_does_not_wait_for_the_idle_poll() {
        let sink = BlockedSink::new();
        sink.release();
        let (queue, writer) = LogWriter::start(sink.clone(), 64);
        // The fastest of a few, since a busy machine can delay any of them.
        let fastest = (0..5)
            .map(|n| {
                while !writer.shared.parked.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
                let sent = Instant::now();
                queue.make_writer().write_all(&line(n)).unwrap();
                while !sink.text().contains(&format!("line-{n}\n")) {
                    std::thread::yield_now();
                }
                sent.elapsed()
            })
            .min();
        assert!(fastest < Some(IDLE_POLL / 4), "took {fastest:?}");
        assert!(writer.shutdown(Duration::from_secs(5)));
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
