//! Integration test: `EtcdConfigProvider` + `Supervisor::run` over real HTTP/2
//! gRPC applies jittered reconnect windows on graceful stream close and read/watch
//! failures, reloads configuration across reconnects, and exits promptly when
//! cancelled during a backoff sleep.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aisix_etcd::{EtcdConfigProvider, Supervisor, BASE_MS, GRACEFUL_MAX_MS, GRACEFUL_MIN_MS};

#[derive(Clone)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for SharedBuf {
    type Writer = Self;
    fn make_writer(&self) -> Self {
        self.clone()
    }
}

fn varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn range_response_frame(revision: u64) -> Vec<u8> {
    let mut header = vec![0x18];
    varint(&mut header, revision);
    let mut msg = vec![0x0a];
    varint(&mut msg, header.len() as u64);
    msg.extend(header);

    let mut frame = vec![0];
    frame.extend((msg.len() as u32).to_be_bytes());
    frame.extend(msg);
    frame
}

fn watch_created_frame(revision: u64, watch_id: u64) -> Vec<u8> {
    let mut header = vec![0x18];
    varint(&mut header, revision);
    let mut msg = vec![0x0a];
    varint(&mut msg, header.len() as u64);
    msg.extend(header);
    msg.push(0x10);
    varint(&mut msg, watch_id);
    msg.extend([0x18, 1]);

    let mut frame = vec![0];
    frame.extend((msg.len() as u32).to_be_bytes());
    frame.extend(msg);
    frame
}

#[derive(Default)]
struct ReconnectTimings {
    /// `(watch_closed_at, next_range_received_at)` for each completed reconnect.
    gaps: Vec<(Instant, Instant)>,
    pending_close_at: Option<Instant>,
}

/// Spawns a scripted HTTP/2 gRPC etcd server exercising three reconnect modes:
/// 1. Watch #1 (after Range rev=1): confirmed, then closed cleanly (`grpc-status: 0`)
///    to trigger the graceful reconnect delay (`[100ms, 1500ms]`).
/// 2. Watch #2 (after Range rev=2): confirmed, then closed with gRPC `Unavailable`
///    (`grpc-status: 14`) to trigger step-1 exponential backoff (`[500ms, 1000ms]`).
/// 3. Watch #3 (after Range rev=3): immediately closed with gRPC `Unavailable`, and
///    subsequent Ranges fail so the supervisor sleeps in escalated backoff (`[2000ms, 4000ms]`)
///    while the test verifies prompt shutdown cancellation.
async fn spawn_scripted_reconnect_etcd() -> (String, Arc<Mutex<ReconnectTimings>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let range_seq = Arc::new(AtomicUsize::new(0));
    let watch_seq = Arc::new(AtomicUsize::new(0));
    let timings = Arc::new(Mutex::new(ReconnectTimings::default()));

    let range_seq_bg = Arc::clone(&range_seq);
    let watch_seq_bg = Arc::clone(&watch_seq);
    let timings_bg = Arc::clone(&timings);

    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let range_seq = Arc::clone(&range_seq_bg);
            let watch_seq = Arc::clone(&watch_seq_bg);
            let timings = Arc::clone(&timings_bg);
            tokio::spawn(async move {
                let Ok(mut conn) = h2::server::handshake(socket).await else {
                    return;
                };
                while let Some(Ok((request, mut respond))) = conn.accept().await {
                    let path = request.uri().path().to_string();
                    if path == "/etcdserverpb.KV/Range" {
                        let now = Instant::now();
                        let n = range_seq.fetch_add(1, Ordering::SeqCst) + 1;
                        {
                            let mut t = timings.lock().unwrap();
                            if let Some(closed_at) = t.pending_close_at.take() {
                                t.gaps.push((closed_at, now));
                            }
                        }
                        if n >= 7 {
                            // Fail Range #7+ (after Cycle 3's probe + load_all at rev=3
                            // and Watch #3's failure) so the supervisor enters escalated
                            // backoff ([2000ms, 4000ms]), giving cancellation plenty of room.
                            let unavailable = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .header("grpc-status", "14")
                                .header("grpc-message", "upstream unavailable")
                                .body(())
                                .unwrap();
                            let _ = respond.send_response(unavailable, true);
                            continue;
                        }
                        let rev = match n {
                            // Each healthy `load_all()` with `request_timeout: None` runs
                            // `probe()` followed by prefix `get()` (two Range RPCs per cycle).
                            1..=2 => 1,
                            3..=4 => 2,
                            _ => 3,
                        };
                        let ok = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .unwrap();
                        let mut body = respond.send_response(ok, false).unwrap();
                        body.send_data(range_response_frame(rev).into(), false)
                            .unwrap();
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        let _ = body.send_trailers(trailers);
                        continue;
                    }

                    assert_eq!(path, "/etcdserverpb.Watch/Watch");
                    let w = watch_seq.fetch_add(1, Ordering::SeqCst) + 1;
                    let ok = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .unwrap();
                    let mut body = respond.send_response(ok, false).unwrap();
                    body.send_data(watch_created_frame(w as u64, 0).into(), false)
                        .unwrap();
                    let timings = Arc::clone(&timings);
                    tokio::spawn(async move {
                        let _hold_req = request;
                        if w <= 2 {
                            tokio::time::sleep(Duration::from_millis(60)).await;
                        }
                        let mut trailers = http::HeaderMap::new();
                        if w == 1 {
                            // Clean server-initiated stream EOF -> graceful_delay ([100ms, 1500ms]).
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        } else {
                            // Transport / server error -> ExpBackoff step 1 ([500ms, 1000ms]).
                            trailers.insert("grpc-status", http::HeaderValue::from_static("14"));
                            trailers.insert(
                                "grpc-message",
                                http::HeaderValue::from_static("stream reset"),
                            );
                        }
                        if w <= 2 {
                            timings.lock().unwrap().pending_close_at = Some(Instant::now());
                        }
                        let _ = body.send_trailers(trailers);
                    });
                }
            });
        }
    });

    (format!("http://{addr}"), timings)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn supervisor_applies_jittered_graceful_and_failure_reconnects_over_grpc() {
    let logs = Arc::new(Mutex::new(Vec::new()));
    let _ = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(SharedBuf(logs.clone()))
        .try_init();
    let backoff_warns = || -> usize {
        String::from_utf8_lossy(&logs.lock().unwrap())
            .lines()
            .filter(|l| l.contains("etcd watch failed; backing off before reconnect"))
            .count()
    };

    let (endpoint, timings) = spawn_scripted_reconnect_etcd().await;
    let provider = Arc::new(
        EtcdConfigProvider::connect(&[endpoint], "/aisix", None, None, None)
            .await
            .expect("connect"),
    );
    let supervisor = Arc::new(Supervisor::new(provider, "/aisix"));
    let status = supervisor.watch_status();
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let run = tokio::spawn(supervisor.run(cancel_rx));

    // Wait until the supervisor itself logs its 3rd failure backoff entry
    // (1: Watch #2 failure -> [500ms, 1000ms]; 2: Watch #3 failure -> [1000ms, 2000ms];
    // 3: Range #7 failure -> [2000ms, 4000ms]), emitted immediately before entering
    // the `tokio::select!` backoff sleep.
    tokio::time::timeout(Duration::from_secs(12), async {
        loop {
            let gaps_ready = timings.lock().unwrap().gaps.len() >= 2;
            if gaps_ready && status.snapshot().revision == 3 && backoff_warns() >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("supervisor did not reach step-3 backoff sleep after graceful + failure reconnects");

    // Cancel while the supervisor is sleeping inside step-3 backoff ([2000ms, 4000ms]);
    // cancellation must wake `tokio::select!` immediately rather than waiting out the sleep.
    let cancel_sent = Instant::now();
    cancel_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_millis(400), run)
        .await
        .expect("supervisor did not exit promptly during backoff sleep")
        .unwrap();
    assert!(
        cancel_sent.elapsed() < Duration::from_millis(400),
        "cancellation took {:?}",
        cancel_sent.elapsed()
    );

    let gaps: Vec<Duration> = timings
        .lock()
        .unwrap()
        .gaps
        .iter()
        .map(|(closed, next_range)| *next_range - *closed)
        .collect();
    assert!(
        gaps.len() >= 2,
        "expected >= 2 reconnect gaps, got {gaps:?}"
    );

    // Gap 0: graceful stream close -> [100ms, 1500ms] (+ CI scheduler slack on upper bound).
    let graceful_gap = gaps[0];
    assert!(
        graceful_gap >= Duration::from_millis(GRACEFUL_MIN_MS.saturating_sub(20))
            && graceful_gap <= Duration::from_millis(GRACEFUL_MAX_MS + 1_000),
        "graceful reconnect gap {graceful_gap:?} outside expected [{GRACEFUL_MIN_MS}ms, {GRACEFUL_MAX_MS}ms (+slack)]"
    );

    // Gap 1: failure stream close -> step-1 backoff [ceil(BASE_MS / 2) = 500ms, BASE_MS = 1000ms] (+ scheduler slack).
    let failure_gap = gaps[1];
    let step1_floor = BASE_MS.div_ceil(2);
    assert!(
        failure_gap >= Duration::from_millis(step1_floor.saturating_sub(30))
            && failure_gap <= Duration::from_millis(BASE_MS + 1_000),
        "step-1 failure reconnect gap {failure_gap:?} outside expected [{step1_floor}ms, {BASE_MS}ms (+slack)]"
    );
}
