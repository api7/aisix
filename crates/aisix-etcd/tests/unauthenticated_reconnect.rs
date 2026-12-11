//! A gateway whose client certificate the control plane stops accepting.
//!
//! Once a managed gateway's certificate is revoked, the control plane's
//! etcd endpoint ends the gateway's watch stream and answers every
//! reconnect with gRPC `Unauthenticated`. The gateway connects with a
//! client certificate and no etcd username, so there is no auth token in
//! play: the line it logs must point at the certificate, not tell the
//! operator the credentials are fine.
//!
//! A test binary of its own: the assertion installs a GLOBAL subscriber,
//! because a scoped one loses events to tracing's per-callsite interest
//! cache when another test in the same binary reaches the same callsite
//! with no subscriber first.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisix_etcd::{EtcdConfigProvider, Supervisor};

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

/// What the control plane ends an open watch with, and what it answers a
/// reconnect with.
const STREAM_CUT: &str = "certificate revoked or expired";
const REFUSAL: &str = "certificate revoked";

fn unauthenticated() -> http::Response<()> {
    http::Response::builder()
        .status(200)
        .header("content-type", "application/grpc")
        .header("grpc-status", "16")
        .header("grpc-message", REFUSAL)
        .body(())
        .unwrap()
}

/// An etcd over real HTTP/2 that serves the first read and confirms the
/// first watch, then ends that watch with `Unauthenticated` and answers
/// every later call the same way.
async fn spawn_revoking_etcd() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let revoked = Arc::new(AtomicBool::new(false));
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let revoked = revoked.clone();
            tokio::spawn(async move {
                let Ok(mut conn) = h2::server::handshake(socket).await else {
                    return;
                };
                while let Some(Ok((request, mut respond))) = conn.accept().await {
                    if revoked.load(Ordering::SeqCst) {
                        let _ = respond.send_response(unauthenticated(), true);
                        continue;
                    }
                    let ok = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .unwrap();
                    let mut body = respond.send_response(ok, false).unwrap();
                    if request.uri().path() == "/etcdserverpb.KV/Range" {
                        // A `RangeResponse` with header `{revision: 1}`.
                        body.send_data(vec![0, 0, 0, 0, 4, 0x0a, 2, 0x18, 1].into(), false)
                            .unwrap();
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        body.send_trailers(trailers).unwrap();
                        continue;
                    }
                    assert_eq!(request.uri().path(), "/etcdserverpb.Watch/Watch");
                    // A `WatchResponse` with header `{revision: 1}`,
                    // `created: true`.
                    body.send_data(vec![0, 0, 0, 0, 6, 0x0a, 2, 0x18, 1, 0x18, 1].into(), false)
                        .unwrap();
                    let revoked = revoked.clone();
                    tokio::spawn(async move {
                        let _request = request;
                        tokio::time::sleep(Duration::from_millis(200)).await;
                        revoked.store(true, Ordering::SeqCst);
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("16"));
                        trailers.insert("grpc-message", http::HeaderValue::from_static(STREAM_CUT));
                        let _ = body.send_trailers(trailers);
                    });
                }
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_certificate_refused_on_reconnect_is_reported_as_the_certificate() {
    let logs = Arc::new(Mutex::new(Vec::new()));
    tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(SharedBuf(logs.clone()))
        .init();

    let endpoint = spawn_revoking_etcd().await;
    // No username: how a managed gateway connects to the control plane.
    let provider = Arc::new(
        EtcdConfigProvider::connect(&[endpoint], "/aisix", None, None, None)
            .await
            .unwrap(),
    );
    let supervisor = Arc::new(Supervisor::new(provider, "/aisix"));
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let run = tokio::spawn(supervisor.run(cancel_rx));

    let captured = || String::from_utf8(logs.lock().unwrap().clone()).unwrap();
    let is_report = |l: &&str| l.contains("ERROR") && l.contains("unauthenticated");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !captured().lines().any(|l| is_report(&l)) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the refused reconnect is reported at ERROR:\n{}",
            captured(),
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    cancel_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .unwrap()
        .unwrap();

    let logs = captured();
    let report = logs.lines().find(is_report).unwrap();
    for wording in [
        "etcd refused this gateway as unauthenticated even on a fresh connection, so no \
         configuration can be read.",
        "If the gateway connects with a client certificate and no etcd username (as a managed \
         gateway does), the control plane no longer accepts that certificate, which is what \
         happens once it is revoked: issue a new gateway certificate and restart the gateway \
         with it.",
        "If it authenticates with an etcd username and password, etcd accepted them moments \
         ago: check whether etcd's auth store is being changed continuously, and whether this \
         host's clock agrees with etcd's.",
        "If it has neither, etcd requires authentication: set etcd.user and etcd.password_env. \
         Still retrying",
        REFUSAL,
    ] {
        assert!(
            report.contains(wording),
            "missing {wording:?} in:\n{report}"
        );
    }
    assert!(
        !logs.contains("credentials are fine"),
        "a certificate refusal must not be reported as a token refusal:\n{logs}",
    );
}
