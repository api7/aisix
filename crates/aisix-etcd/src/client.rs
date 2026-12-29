//! etcd sub-clients configured with this gateway's gRPC decode limit.
//!
//! `Client::get` / `Client::watch` delegate to sub-clients the `Client`
//! keeps private, and `Client::kv_client()` / `watch_client()` hand back
//! clones — so the decode limit can only be raised on the sub-client that
//! actually issues the call. Every etcd read the gateway itself makes is
//! built here so no call site can drift back onto tonic's default; test
//! fixtures that talk to etcd directly are their own business.

use etcd_client::{Client, ConnectOptions, Error as EtcdError, GetOptions, KvClient, WatchClient};
use std::error::Error as StdError;
use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Maximum size, in bytes, of a gRPC message decoded from etcd.
///
/// The gateway reads its whole configuration set in a single range
/// response and keeps it resident in memory, so tonic's 4 MiB default is
/// really a cap on how much configuration a deployment may hold — and
/// crossing it is unrecoverable on its own: the supervisor backs off and
/// re-issues the identical oversized range forever. Any finite ceiling
/// would only move that failure to a larger config set, so the limit goes
/// to `i32::MAX`, the conventional ceiling for a gRPC message size.
///
/// The trade-off that buys: an oversized length prefix is no longer
/// rejected before the buffer for it is reserved. The peer is the etcd
/// the operator configured, whose entire contents this process already
/// trusts and holds resident, so the ceiling was never what stood between
/// it and this gateway's memory.
pub const MAX_DECODING_MESSAGE_SIZE: usize = i32::MAX as usize;

/// KV client for reads under [`MAX_DECODING_MESSAGE_SIZE`].
pub fn kv_client(client: &Client) -> KvClient {
    client
        .kv_client()
        .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
}

/// Watch client for streams under [`MAX_DECODING_MESSAGE_SIZE`].
pub fn watch_client(client: &Client) -> WatchClient {
    client
        .watch_client()
        .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
}

/// Flatten an error and its source chain into a single readable line.
/// Without this, tonic surfaces opaque strings like "dns error" while
/// the real cause (`getaddrinfo: Name or service not known`, TLS
/// handshake reason, …) hides in `.source()`. The supervisor logs
/// the returned string, so CI triage gets the full picture.
/// The readable cause of one `etcd-client` failure.
///
/// `etcd_client::Error` implements `Error` without `source()`, so
/// [`format_error_chain`] alone stops at its own `Display` and the cause
/// that matters — the transport error under a tonic `Status`, and the
/// `getaddrinfo` / TLS reason under that — never appears. Reach into the
/// payload to get there.
pub(crate) fn format_etcd_error(err: &EtcdError) -> String {
    let mut out = format_error_chain(err);
    let source = match err {
        EtcdError::GRpcStatus(status) => StdError::source(status),
        EtcdError::TransportError(transport) => StdError::source(transport),
        _ => None,
    };
    if let Some(source) = source {
        let chain = format_error_chain(source);
        if !chain.is_empty() && !out.ends_with(&chain) {
            out.push_str(": ");
            out.push_str(&chain);
        }
    }
    out
}

pub(crate) fn format_error_chain(err: &(dyn StdError + 'static)) -> String {
    let mut out = err.to_string();
    let mut cur = err.source();
    while let Some(next) = cur {
        let s = next.to_string();
        if !s.is_empty() && !out.ends_with(&s) {
            out.push_str(": ");
            out.push_str(&s);
        }
        cur = next.source();
    }
    out
}

/// Why a dial failed, split by the only distinction that changes what the
/// gateway should do about it.
///
/// The two are not interchangeable. An etcd that cannot be reached comes
/// back on its own and the gateway must wait for it; credentials etcd has
/// refused never start working, and waiting on them turns a configuration
/// mistake into a gateway that is up and permanently empty.
#[derive(Debug, thiserror::Error)]
pub enum ConnectError {
    /// No server answered: TCP refused, DNS failure, TLS handshake
    /// failure, an expired `etcd.dial_timeout_ms`, or an etcd that is up
    /// but cannot serve (no leader, shutting down) — or etcd answered
    /// with anything that is not a verdict on the credentials (see
    /// [`classify`]). Retryable.
    #[error("etcd did not answer: {0}")]
    Unreachable(String),
    /// etcd answered and refused — a wrong user or password, a user
    /// without the required permission, credentials sent to a cluster
    /// with authentication disabled — or the endpoints are not usable at
    /// all (unparseable URI, empty list). Retrying cannot change any of
    /// these, so they are fatal at boot.
    #[error("etcd refused the connection: {0}")]
    Rejected(String),
    /// The client certificate, private key or CA read from disk cannot be
    /// used: truncated, not PEM, or not a pair. Nothing was dialled. Fatal at
    /// boot like [`Self::Rejected`]; on a running gateway it is what reading
    /// a renewal halfway through looks like, so there it is retried and never
    /// taken for etcd's answer.
    #[error("the etcd TLS files cannot be used: {0}")]
    Unusable(String),
    /// etcd answered and refused *the token this connection is using*,
    /// not the configured credentials: the gateway authenticated once
    /// and etcd has since forgotten that token. Either the token's
    /// `--auth-token-ttl` elapsed — it is refreshed by use, so only an
    /// idle connection reaches it — or etcd's token store was cleared:
    /// authentication re-enabled on the cluster, a JWT signing key
    /// regenerated at startup, a member brought up on an empty data
    /// directory.
    ///
    /// A connection with no username carries no token, and there this is
    /// a refusal of the client certificate instead: the control plane
    /// answers a managed gateway's revoked certificate with
    /// `Unauthenticated`. Reconnecting cannot cure that one; it is
    /// reported as [`crate::ProviderError::Unauthenticated`] after the
    /// one retry, like a token that stays refused.
    ///
    /// Kept apart from [`Self::Rejected`] because the two need opposite
    /// handling. A refused credential never becomes a good one, so
    /// waiting on it is what turns a typo into a permanently empty
    /// gateway. A forgotten token is cured by the one thing the gateway
    /// has not done since it started: authenticate again. See
    /// [`LazyEtcdClient::call`].
    #[error("etcd refused the connection as unauthenticated: {0}")]
    Unauthenticated(String),
}

/// Canonical gRPC status codes, as sent on the wire
/// (<https://grpc.io/docs/guides/status-codes/>). Compared numerically so
/// this crate does not have to depend on — and keep in step with — the
/// exact `tonic` release `etcd-client` builds against.
const GRPC_INVALID_ARGUMENT: i32 = 3;
const GRPC_PERMISSION_DENIED: i32 = 7;
const GRPC_FAILED_PRECONDITION: i32 = 9;
const GRPC_UNIMPLEMENTED: i32 = 12;
const GRPC_UNAUTHENTICATED: i32 = 16;

/// etcd's answers that are a verdict on the configured credentials but
/// share a status code with answers that are not: `InvalidArgument` also
/// carries malformed-request answers, `FailedPrecondition` also carries
/// `not leader`, `not capable` and the learner refusals, which a cluster
/// electing or catching up sends and then stops sending, and
/// `Unimplemented` is any service or method the server lacks. Matched
/// by message for the same reason as [`STALE_TOKEN_MESSAGES`].
const CREDENTIAL_REFUSAL_MESSAGES: [(i32, &str); 3] = [
    // In full: `etcdserver: authentication failed, invalid user ID or
    // password`.
    (GRPC_INVALID_ARGUMENT, "etcdserver: authentication failed"),
    (
        GRPC_FAILED_PRECONDITION,
        "etcdserver: authentication is not enabled",
    ),
    // Credentials sent to a server with no Auth service at all — kine,
    // and the control plane's DPM, which embeds it.
    (GRPC_UNIMPLEMENTED, "unknown service etcdserverpb.Auth"),
];

fn is_credential_refusal(code: i32, message: &str) -> bool {
    CREDENTIAL_REFUSAL_MESSAGES
        .iter()
        .any(|(c, m)| *c == code && message.contains(m))
}

/// etcd's own error strings for the two answers that mean "the token you
/// sent is stale" but arrive as `InvalidArgument`, sharing a status code
/// with "your password is wrong".
///
/// **Do not replace these with a status-code check, and do not delete
/// them as a fragile string match.** The text *is* the signal here.
/// etcd's own reference client recovers these errors the same way: its
/// `rpctypes.Error()` maps a gRPC error back to a typed one through a
/// table keyed on the error string, and `shouldRefreshToken` in the v3
/// client's retry interceptor then treats exactly these two, plus
/// `Unauthenticated`, as "re-authenticate and retry" — while
/// deliberately leaving `authentication failed, invalid user ID or
/// password` out. This match is that list, matched the way the
/// reference implementation matches it.
///
/// - `revision of auth store is old` — the deployment-facing one, and
///   the reason this matters. Under `--auth-token jwt` (what a
///   multi-member cluster runs) **any** change to the auth store bumps
///   its revision, and every token issued before it is refused from that
///   moment: one `etcdctl user add` on the cluster and a gateway can no
///   longer read its configuration until it authenticates again.
///   Verified against etcd 3.5.18.
/// - `user name is empty` — carried for parity with the reference
///   client, which refreshes on it too. No reachable scenario was
///   constructed for it here; it is included because it fails in the
///   safe direction (one extra re-authentication) and because a list
///   that silently drops one of upstream's three arms is the kind of
///   difference nobody finds later.
const STALE_TOKEN_MESSAGES: [&str; 2] = [
    "etcdserver: revision of auth store is old",
    "etcdserver: user name is empty",
];

fn is_stale_token(message: &str) -> bool {
    STALE_TOKEN_MESSAGES.iter().any(|m| message.contains(m))
}

impl ConnectError {
    /// The flattened cause, without this type's own framing — so a
    /// caller that re-reports it under its own wording does not stack
    /// two prefixes in front of what etcd actually said.
    pub fn detail(&self) -> &str {
        match self {
            Self::Unreachable(detail)
            | Self::Rejected(detail)
            | Self::Unusable(detail)
            | Self::Unauthenticated(detail) => detail,
        }
    }
}

/// Sort one `etcd-client` failure into [`ConnectError`].
///
/// [`ConnectError::Rejected`] is reserved for etcd's verdicts on the
/// credentials and their permissions; every other answer is retried. A
/// status outside that set — `OutOfRange` for a revision the server has
/// not caught up to or has compacted, `NotFound`, `Unimplemented`,
/// `DataLoss`, a code this list has never heard of — says nothing an
/// operator can fix, and treating it as a refusal would either end the
/// boot or, on the shared catalog, stop watching it until the cycle next
/// restarts.
///
/// The split is on the gRPC status code, and on the message only where
/// etcd puts a refusal and a passing condition under one code (see
/// [`CREDENTIAL_REFUSAL_MESSAGES`] and [`STALE_TOKEN_MESSAGES`]).
/// Verified against etcd 3.5 and etcd-client 0.15: a refused TCP
/// connect, a DNS failure and a failed TLS handshake all arrive as
/// `GRpcStatus` with code `Unavailable` (tonic manufactures the status
/// locally; the message is "tcp connect error" / "dns error" / "tls
/// handshake eof"), while a wrong password arrives as
/// `InvalidArgument` carrying etcd's own "authentication failed, invalid
/// user ID or password".
///
/// Used on the reads too, not only on the dial. Which failures etcd
/// answers *where* is not something a caller can assume: a user whose
/// password is wrong is refused by `Authenticate`, but a user who
/// authenticates and lacks the permission is refused by the range read
/// (`PermissionDenied`), and a token etcd has stopped holding is refused
/// by every later call (`Unauthenticated`). Classifying only the dial
/// would report those as ordinary transport trouble.
///
/// This is what the safety condition behind re-authenticating rests on.
/// A wrong user or password is answered on `Authenticate` with
/// `InvalidArgument` carrying `etcdserver: authentication failed, invalid
/// user ID or password`, and a user without the rights with
/// `PermissionDenied`; neither can reach the retry path however many
/// times it is presented.
///
/// `InvalidArgument` is not only that, though, which is why its members
/// are named by message below.
pub(crate) fn classify(err: &EtcdError) -> ConnectError {
    let detail = format_etcd_error(err);
    match err {
        // Building the channel is all that returns this, and with a URI that
        // parsed only the TLS material can fail it.
        EtcdError::TransportError(_) => ConnectError::Unusable(detail),
        // The call never reached a server.
        EtcdError::IoError(_) => ConnectError::Unreachable(detail),
        EtcdError::GRpcStatus(status) => match status.code() as i32 {
            // etcd knows the call arrived with a token it no longer
            // holds — the TTL elapsed, or its token store was cleared.
            // The configured credentials are not what it is complaining
            // about, so this one heals by authenticating again. On a
            // connection with no username there is no token, and the
            // refusal is of the client certificate, which does not heal;
            // it gets the same one retry and is then reported.
            GRPC_UNAUTHENTICATED => ConnectError::Unauthenticated(detail),
            // The two `InvalidArgument` answers that mean the same
            // thing. See [`STALE_TOKEN_MESSAGES`] for why they are
            // matched by message and why that is not a workaround.
            GRPC_INVALID_ARGUMENT if is_stale_token(status.message()) => {
                ConnectError::Unauthenticated(detail)
            }
            // etcd's verdicts on the credentials: a user without the
            // rights, a wrong user or password, credentials sent to a
            // cluster that has authentication disabled or to a server
            // with no Auth service.
            GRPC_PERMISSION_DENIED => ConnectError::Rejected(detail),
            code if is_credential_refusal(code, status.message()) => ConnectError::Rejected(detail),
            // Everything else heals without anyone editing a config.
            // `Unavailable` is both what tonic synthesises for every
            // failure to reach a server and what etcd itself answers
            // while it has no leader or is stopping. `DeadlineExceeded`
            // is a call that ran out of time. `Unknown` and `Internal`
            // are what a connection broken mid-call surfaces as.
            // `Cancelled` and `Aborted` are what a peer or an
            // intermediary resetting the stream produces — an ingress in
            // front of etcd restarting looks like this — and
            // `ResourceExhausted` is an etcd throttling a fleet of
            // gateways that all restarted at once. `OutOfRange` is a
            // revision the server has not caught up to yet, or has
            // compacted.
            _ => ConnectError::Unreachable(detail),
        },
        // The stream closed before etcd confirmed the watch: a
        // connection problem, not an answer.
        EtcdError::WatchError(_) => ConnectError::Unreachable(detail),
        // Unparseable endpoints, an empty endpoint list, a bad header
        // value: configuration, not reachability.
        _ => ConnectError::Rejected(detail),
    }
}

/// Whether `err` came from the connection rather than from etcd: tonic
/// attaches the transport or HTTP/2 cause as the status source, while a
/// status etcd sent itself has none.
pub(crate) fn failed_on_transport(err: &EtcdError) -> bool {
    match err {
        EtcdError::TransportError(_) | EtcdError::IoError(_) => true,
        EtcdError::GRpcStatus(status) => StdError::source(status).is_some(),
        _ => false,
    }
}

/// Why one [`LazyEtcdClient::call`] attempt failed.
///
/// Split by step so a caller can attribute it in its own error type: the
/// connect and the call it carries are separate lines in an operator's
/// log, and each carries a different one of the two `etcd.*_timeout_ms`
/// keys.
#[derive(Debug, thiserror::Error)]
pub enum CallError {
    /// The connection could not be established.
    #[error(transparent)]
    Connect(ConnectError),
    /// Establishing the connection outran the caller's bound.
    #[error("etcd connect exceeded its bound ({} ms)", .0.as_millis())]
    ConnectTimeout(Duration),
    /// The connection was there and etcd failed the call.
    #[error("{0}")]
    Call(EtcdError),
    /// The call outran the caller's bound.
    #[error("the etcd call exceeded its bound ({} ms)", .0.as_millis())]
    CallTimeout(Duration),
}

/// How often a dial that has not finished says so.
///
/// Mirrors `FIRST_CONFIG_WAIT_LOG_INTERVAL` in `aisix-server`, which
/// reports the other half of the same wait: that gate explains why the
/// proxy listener is still closed, this one explains why no configuration
/// has arrived to open it.
pub(crate) const DIAL_WAIT_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Run `fut`, saying every `interval` that it has not finished yet.
///
/// What this closes is a silence, not a hang. `Client::connect` waits for
/// the `Authenticate` round trip, and against an endpoint that accepts the
/// TCP connection and then answers nothing it waits for as long as
/// `etcd.dial_timeout_ms` allows — which an explicit `0` makes forever.
/// The gateway is then stuck before any listener binds and, until this,
/// wrote not one line about it: an operator saw a process with no port
/// and no explanation. This only makes the wait visible; what bounds it
/// is the key's default, now finite.
///
/// First tick one interval in, not immediately, so a healthy dial — which
/// finishes in milliseconds — logs nothing at all.
pub(crate) async fn announce_while_pending<T>(
    interval: Duration,
    fut: impl Future<Output = T>,
    on_tick: impl Fn(Duration),
) -> T {
    tokio::pin!(fut);
    let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + interval, interval);
    // A runtime stalled past several ticks — a suspended host, a starved
    // scheduler — would otherwise wake to a burst of identical lines
    // under the default `Burst` behaviour. One line per interval that
    // actually elapsed is the whole point; the count of ticks missed
    // while nobody was running is not information.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let started = tokio::time::Instant::now();
    loop {
        tokio::select! {
            // `biased` so a dial that completes in the same wakeup as a
            // tick reports success rather than one last complaint.
            biased;
            outcome = &mut fut => return outcome,
            _ = ticker.tick() => on_tick(started.elapsed()),
        }
    }
}

/// The options an etcd endpoint is dialled with, produced afresh for every
/// dial: the server name to verify belongs to the endpoint, and a client
/// certificate may have been renewed on disk since the last dial.
#[derive(Clone)]
pub struct DialOptions(Arc<dyn Fn(&str) -> ConnectOptions + Send + Sync>);

impl DialOptions {
    /// `options` is called with the endpoint about to be dialled.
    pub fn per_dial(options: impl Fn(&str) -> ConnectOptions + Send + Sync + 'static) -> Self {
        Self(Arc::new(options))
    }
}

/// The same options for every dial.
impl From<Option<ConnectOptions>> for DialOptions {
    fn from(options: Option<ConnectOptions>) -> Self {
        let options = options.unwrap_or_default();
        Self::per_dial(move |_| options.clone())
    }
}

/// An etcd connection established on demand, and kept once it is.
///
/// One connection is to ONE endpoint, and each dial takes the endpoint
/// after the last one dialled, starting from the first. Handing
/// `Client::connect` the whole list instead gives one balanced channel
/// over it, on which a member that cannot be reached keeps being picked
/// and fails the calls that land on it while the others are healthy.
///
/// `Client::connect` only performs I/O when credentials are configured —
/// it issues the `Authenticate` RPC — so without them a client is handed
/// back before anything has been dialled and every failure surfaces later,
/// on the read, where the watch supervisor retries it. Connecting through
/// this type gives the authenticated deployment the same shape: a dial
/// that could not reach etcd leaves the connection pending instead of
/// failing the caller, so the gateway boots, waits for its first
/// configuration and picks etcd up when it comes back.
pub struct LazyEtcdClient {
    endpoints: Vec<String>,
    options: DialOptions,
    /// How many dials were started; picks the endpoint of the next one.
    dials: AtomicUsize,
    /// `etcd.dial_timeout_ms`, the bound on dialling one endpoint. Wraps
    /// the whole of `Client::connect`, not just the TCP connect that
    /// `ConnectOptions::with_connect_timeout` bounds: the TLS handshake
    /// and the `Authenticate` round trip sit outside that option, so an
    /// endpoint that completes TCP and then goes silent would otherwise
    /// hang the dial with no bound at all. `None` leaves it unbounded,
    /// which is what an explicit `dial_timeout_ms: 0` asks for; omitting
    /// the key gets `aisix_core::DEFAULT_ETCD_DIAL_TIMEOUT_MS`.
    dial_timeout: Option<Duration>,
    connected: std::sync::Mutex<Option<Connected>>,
    /// Serializes dials, so concurrent first calls wait for one dial
    /// rather than opening a connection each. Kept apart from `connected`
    /// so retiring a connection never waits behind a dial.
    dialing: tokio::sync::Mutex<()>,
    /// Handed to the next connection [`LazyEtcdClient::dial`] establishes.
    /// See [`Connected::generation`].
    next_generation: AtomicU64,
}

/// One established connection, tagged so a caller whose call etcd refused
/// can ask for *that* connection to be replaced.
struct Connected {
    client: Client,
    /// Which dial produced this connection. A burst of calls that all
    /// failed on the same invalidated token quote the same generation, so
    /// the first to arrive replaces it and the rest see a connection that
    /// is already newer than the one they failed on and reuse it — one
    /// re-authentication for the burst, not one per call.
    generation: u64,
}

impl std::fmt::Debug for LazyEtcdClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyEtcdClient")
            .field("endpoints", &self.endpoints)
            .finish_non_exhaustive()
    }
}

/// HTTP/2 PING cadence on an etcd connection that carries a stream, and how
/// long a PING may go unanswered before the connection is dropped and
/// dialled again.
///
/// An established watch sends nothing upstream, so a peer that vanishes
/// without a FIN or RST (a dropped NAT entry, a black-holed route) is
/// otherwise never noticed: TCP has nothing to retransmit, and the watch
/// waits forever while the configuration it should be delivering changes.
/// The interval stays above the 5 s minimum both etcd and the control
/// plane's etcd endpoint enforce; pings are only sent while a stream is
/// open, which those servers also require.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// SO_KEEPALIVE idle time on etcd sockets, for a connection that carries
/// no stream and so gets no HTTP/2 PING.
const TCP_KEEPALIVE: Duration = Duration::from_secs(30);

/// How many dial timeouts a [`LazyEtcdClient::probe`] may take on one
/// endpoint. The probe carries channel establishment (TCP, TLS,
/// `Authenticate`), which the dial timeout is sized for, plus one tiny
/// read; the rest is headroom for a server queueing reads behind a fleet
/// that reconnected at once.
const PROBE_BOUND_DIAL_TIMEOUTS: u32 = 4;

/// Floor under [`LazyEtcdClient::probe_bound`], so a dial timeout tuned
/// short for fast failover does not also cut a read the server queued.
const PROBE_BOUND_FLOOR: Duration = Duration::from_secs(30);

impl LazyEtcdClient {
    pub fn new(
        endpoints: Vec<String>,
        options: impl Into<DialOptions>,
        dial_timeout: Option<Duration>,
    ) -> Self {
        Self {
            endpoints,
            options: options.into(),
            dials: AtomicUsize::new(0),
            dial_timeout,
            connected: std::sync::Mutex::new(None),
            dialing: tokio::sync::Mutex::new(()),
            next_generation: AtomicU64::new(0),
        }
    }

    fn connect_options(&self, endpoint: &str) -> ConnectOptions {
        (self.options.0)(endpoint)
            .with_keep_alive(KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT)
            // `ConnectOptions::new()` turns idle pings on, and a server that
            // does not permit them sends GOAWAY `too_many_pings` to a
            // connection with no stream.
            .with_keep_alive_while_idle(false)
            .with_tcp_keepalive(TCP_KEEPALIVE)
            // A member cut off from its cluster otherwise keeps an
            // established watch open and silent for as long as it is
            // isolated. With this it answers `no leader` instead.
            .with_require_leader(true)
    }

    /// Dial now, trying each endpoint once, so a caller that wants to
    /// classify the failure itself — the boot path, which exits on
    /// [`ConnectError::Rejected`] — can do it before anything else is
    /// started. A successful dial is cached like any other.
    pub async fn connect_now(&self) -> Result<(), ConnectError> {
        // An endpoint is otherwise only parsed when its turn comes, which
        // may be long after the boot that should have refused it.
        for endpoint in &self.endpoints {
            let uri = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
                endpoint.parse::<http::Uri>()
            } else {
                format!("http://{endpoint}").parse()
            };
            if let Err(err) = uri {
                return Err(ConnectError::Rejected(format!(
                    "invalid etcd endpoint {endpoint:?}: {err}"
                )));
            }
        }
        let mut untried = self.endpoints.len();
        loop {
            untried = untried.saturating_sub(1);
            match self.connection().await {
                Ok(_) => return Ok(()),
                Err(err @ (ConnectError::Rejected(_) | ConnectError::Unusable(_))) => {
                    return Err(err)
                }
                Err(err) if untried == 0 => return Err(err),
                Err(_) => {}
            }
        }
    }

    /// The connection, dialling if this is the first call to get there,
    /// and the generation it belongs to — what [`Self::invalidate`] needs
    /// to replace exactly this connection.
    async fn connection(&self) -> Result<(Client, u64), ConnectError> {
        if let Some(found) = self.cached() {
            return Ok(found);
        }
        let _dialing = self.dialing.lock().await;
        if let Some(found) = self.cached() {
            return Ok(found);
        }
        let client = self.dial().await?;
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        *self.connected.lock().unwrap() = Some(Connected {
            client: client.clone(),
            generation,
        });
        Ok((client, generation))
    }

    fn cached(&self) -> Option<(Client, u64)> {
        self.connected
            .lock()
            .unwrap()
            .as_ref()
            .map(|c| (c.client.clone(), c.generation))
    }

    /// Discard the connection `stale` names so the next call dials a new
    /// one, which authenticates on the way in.
    ///
    /// A no-op once someone else has already replaced that generation —
    /// see [`Connected::generation`].
    pub(crate) fn invalidate(&self, stale: u64) {
        let mut slot = self.connected.lock().unwrap();
        if slot.as_ref().is_some_and(|c| c.generation == stale) {
            *slot = None;
        }
    }

    /// Run one etcd call on the shared connection, authenticating again
    /// and retrying it **once** if etcd answers `Unauthenticated` — a
    /// rejected auth token, or, on a connection with no username, a
    /// refused client certificate, which the retry cannot cure.
    ///
    /// This is how a gateway survives an elapsed `--auth-token-ttl`, or
    /// an etcd that has stopped holding its token at all:
    /// `etcd-client` authenticates inside
    /// `Client::connect` and never again, so the token this connection
    /// carries is the only one it will ever have, and once etcd forgets
    /// it every later call is refused until the process is restarted.
    /// Rebuilding the client is what re-runs `Authenticate`.
    ///
    /// The retry is bounded at one attempt, and reached only from
    /// [`ConnectError::Unauthenticated`] — never from
    /// [`ConnectError::Rejected`]. Credentials etcd has refused
    /// therefore fail on the first answer, exactly as they did before:
    /// a wrong password cannot spin here, and neither can a token etcd
    /// keeps refusing, which surfaces after the second attempt.
    ///
    /// An endpoint that did not answer, or answered that it cannot serve
    /// (no leader, a learner), is given up for the next one, each being
    /// tried at most once per call. So `op` may run several times, and
    /// must be a read.
    ///
    /// `timeout` bounds each attempt — the dial and the call separately,
    /// as [`CallError`]'s two timeout variants say — rather than all of
    /// them together, so a retry gets the same window the original call
    /// had instead of whatever was left of it.
    pub async fn call<T, F, Fut>(&self, timeout: Option<Duration>, op: F) -> Result<T, CallError>
    where
        F: FnMut(Client) -> Fut,
        Fut: Future<Output = Result<T, EtcdError>>,
    {
        self.call_tagged(timeout, op).await.map(|(value, _)| value)
    }

    /// [`Self::call`], also returning the generation of the connection
    /// the call succeeded on — for a stream that outlives the call and
    /// must be able to retire that connection when it breaks.
    pub async fn call_tagged<T, F, Fut>(
        &self,
        timeout: Option<Duration>,
        mut op: F,
    ) -> Result<(T, u64), CallError>
    where
        F: FnMut(Client) -> Fut,
        Fut: Future<Output = Result<T, EtcdError>>,
    {
        let mut reauthenticated = false;
        let mut untried = self.endpoints.len();
        loop {
            let (err, generation) = match self.attempt(timeout, &mut op).await {
                Ok(done) => return Ok(done),
                Err(failed) => failed,
            };
            let try_next = match &err {
                CallError::ConnectTimeout(_) | CallError::CallTimeout(_) => true,
                CallError::Connect(err) => !matches!(err, ConnectError::Rejected(_)),
                CallError::Call(err) => match classify(err) {
                    ConnectError::Unauthenticated(detail) if !reauthenticated => {
                        tracing::info!(
                            error = %detail,
                            "etcd refused this connection as unauthenticated — reconnecting \
                             (authenticating again if a username is configured) and retrying once",
                        );
                        if let Some(generation) = generation {
                            self.invalidate(generation);
                        }
                        reauthenticated = true;
                        continue;
                    }
                    ConnectError::Unreachable(_) | ConnectError::Unusable(_) => true,
                    ConnectError::Unauthenticated(_) | ConnectError::Rejected(_) => false,
                },
            };
            // On a timeout or a transport failure the channel may be wedged
            // rather than merely failed: tonic reconnects inside the same
            // channel, and a reconnect whose TLS handshake never completes
            // holds every later call on it forever. Only a new channel is
            // certain to dial again. An answer from etcd itself (no leader)
            // keeps the connection when there is no other endpoint to use.
            let broken = match &err {
                CallError::Call(err) => failed_on_transport(err),
                _ => true,
            };
            if let Some(generation) = generation {
                if broken || (try_next && self.endpoints.len() > 1) {
                    self.invalidate(generation);
                }
            }
            untried = untried.saturating_sub(1);
            // An unbounded call is only made on a connection its caller has
            // just probed. The next endpoint has not been: it may accept TCP
            // and never answer, so the caller starts over from its probe.
            if !try_next || untried == 0 || timeout.is_none() {
                return Err(err);
            }
        }
    }

    /// One dial-if-needed and one call. A failed call carries the
    /// generation of the connection it was made on.
    async fn attempt<T, F, Fut>(
        &self,
        timeout: Option<Duration>,
        op: &mut F,
    ) -> Result<(T, u64), (CallError, Option<u64>)>
    where
        F: FnMut(Client) -> Fut,
        Fut: Future<Output = Result<T, EtcdError>>,
    {
        let (client, generation) = match timeout {
            None => self.connection().await,
            Some(d) => tokio::time::timeout(d, self.connection())
                .await
                .map_err(|_| (CallError::ConnectTimeout(d), None))?,
        }
        .map_err(|err| (CallError::Connect(err), None))?;

        let call = op(client);
        let outcome = match timeout {
            None => call.await,
            Some(d) => tokio::time::timeout(d, call)
                .await
                .map_err(|_| (CallError::CallTimeout(d), Some(generation)))?,
        };
        match outcome {
            Ok(value) => Ok((value, generation)),
            Err(err) => Err((CallError::Call(err), Some(generation))),
        }
    }

    /// The bound on one endpoint's [`Self::probe`]:
    /// [`PROBE_BOUND_DIAL_TIMEOUTS`] dial timeouts, at least
    /// [`PROBE_BOUND_FLOOR`]. `None` only when
    /// `etcd.dial_timeout_ms` is an explicit `0`.
    pub fn probe_bound(&self) -> Option<Duration> {
        self.dial_timeout.map(|d| {
            d.saturating_mul(PROBE_BOUND_DIAL_TIMEOUTS)
                .max(PROBE_BOUND_FLOOR)
        })
    }

    /// A count-only read under [`Self::probe_bound`], run before a call
    /// that is deliberately unbounded (the full configuration read) so
    /// that a connection that cannot answer at all is found, and
    /// replaced, in bounded time. `key` is read as a prefix when
    /// `whole_prefix` is set — the caller picks a range its own reads are
    /// already authorized for — and as one key otherwise.
    pub async fn probe(&self, key: &[u8], whole_prefix: bool) -> Result<(), CallError> {
        self.call(self.probe_bound(), |client| {
            let key = key.to_vec();
            let mut options = GetOptions::new().with_count_only();
            if whole_prefix {
                options = options.with_prefix();
            }
            async move { kv_client(&client).get(key, Some(options)).await.map(|_| ()) }
        })
        .await
    }

    async fn dial(&self) -> Result<Client, ConnectError> {
        // Counted before the dial, so one that fails, or is abandoned by a
        // caller's timeout, still leaves the next dial on another endpoint.
        let endpoint = match self.endpoints.len() {
            0 => &self.endpoints[..],
            len => {
                let at = self.dials.fetch_add(1, Ordering::Relaxed) % len;
                &self.endpoints[at..=at]
            }
        };
        let options = endpoint.first().map(|e| self.connect_options(e));
        let connect = announce_while_pending(
            DIAL_WAIT_LOG_INTERVAL,
            Client::connect(endpoint, options),
            |waited| {
                tracing::warn!(
                    endpoint = ?endpoint,
                    waited_secs = waited.as_secs(),
                    "still connecting to etcd — nothing waiting on this connection can \
                     proceed until it answers",
                )
            },
        );
        let outcome = match self.dial_timeout {
            None => connect.await,
            Some(d) => match tokio::time::timeout(d, connect).await {
                Ok(outcome) => outcome,
                // An endpoint that accepts the TCP connection and then
                // answers nothing is unreachable in every sense that
                // matters here, so this joins the retry path rather than
                // ending the boot.
                Err(_) => {
                    return Err(ConnectError::Unreachable(format!(
                        "connect exceeded etcd.dial_timeout_ms ({} ms)",
                        d.as_millis(),
                    )));
                }
            },
        };
        outcome.map_err(|err| classify(&err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keepalive_pings_only_while_a_stream_is_open() {
        // `ConnectOptions::new()` is what the boot path hands in, and it
        // enables idle pings on its own.
        let client = LazyEtcdClient::new(vec![], Some(ConnectOptions::new()), None);
        let options = format!("{:?}", client.connect_options("http://etcd:2379"));
        assert!(
            options.contains("keep_alive: Some((10s, 10s))"),
            "{options}"
        );
        assert!(
            options.contains("keep_alive_while_idle: false"),
            "{options}"
        );
    }

    #[test]
    fn format_error_chain_joins_sources_without_duplicating() {
        #[derive(Debug)]
        struct Inner;
        impl std::fmt::Display for Inner {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("Name or service not known")
            }
        }
        impl StdError for Inner {}

        #[derive(Debug)]
        struct Outer {
            inner: Inner,
        }
        impl std::fmt::Display for Outer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("dns error")
            }
        }
        impl StdError for Outer {
            fn source(&self) -> Option<&(dyn StdError + 'static)> {
                Some(&self.inner)
            }
        }

        let joined = format_error_chain(&Outer { inner: Inner });
        assert_eq!(joined, "dns error: Name or service not known");
    }

    #[test]
    fn format_error_chain_handles_empty_source() {
        let err = std::io::Error::other("bare");
        assert_eq!(format_error_chain(&err), "bare");
    }

    #[test]
    fn unusable_endpoints_are_rejected_not_retried() {
        // No server was ever involved, and no retry ladder can make an
        // empty endpoint list dialable — so it is fatal, not a wait.
        let err = EtcdError::InvalidArgs("empty endpoints".to_string());
        assert!(matches!(classify(&err), ConnectError::Rejected(_)));
    }

    #[test]
    fn a_watch_closed_before_its_create_answer_is_retried() {
        // etcd-client's own error for a watch stream that ended before the
        // server confirmed the create: the connection went, nobody refused.
        let err = EtcdError::WatchError("failed to create watch".to_string());
        assert!(matches!(classify(&err), ConnectError::Unreachable(_)));
    }

    #[tokio::test]
    async fn the_cause_under_a_status_reaches_the_message() {
        // `etcd_client::Error` has no `source()`, so walking the chain
        // from it alone stops at its own `Display` and the reason the
        // dial failed — which lives under the tonic `Status` — never
        // reaches the log line the supervisor prints.
        let err = match Client::connect(
            ["http://127.0.0.1:1"],
            Some(ConnectOptions::new().with_user("u", "p")),
        )
        .await
        {
            Err(err) => err,
            Ok(_) => panic!("nothing listens on port 1"),
        };

        let shallow = format_error_chain(&err);
        let deep = format_etcd_error(&err);
        assert!(
            deep.len() > shallow.len() && deep.starts_with(&shallow),
            "the payload's own cause chain must be appended: {deep:?} vs {shallow:?}",
        );
    }

    #[test]
    fn a_local_io_failure_is_reachability_not_refusal() {
        let err = EtcdError::IoError(std::io::Error::other("connection reset by peer"));
        assert!(matches!(classify(&err), ConnectError::Unreachable(_)));
    }
}

#[cfg(test)]
mod reauth_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex as StdMutex};

    /// A server that answers each call with the next gRPC status in its
    /// script — trailers-only, which is how a real server reports a
    /// refusal — and counts both the calls it was asked and the TCP
    /// connections it was asked them on.
    ///
    /// The connection count is what separates "the call was retried" from
    /// "the client was rebuilt": re-authenticating means a new
    /// `Client::connect`, and a new `Client::connect` means a second
    /// connection here. A retry on the same channel would carry the same
    /// token and change nothing.
    struct ScriptedEtcd {
        endpoint: String,
        connections: Arc<AtomicUsize>,
        calls: Arc<AtomicUsize>,
    }

    async fn spawn_scripted_etcd(script: &[(u16, &'static str)]) -> ScriptedEtcd {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let remaining = Arc::new(StdMutex::new(script.to_vec()));
        let (conns, reqs) = (connections.clone(), calls.clone());
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                conns.fetch_add(1, Ordering::Relaxed);
                let (reqs, remaining) = (reqs.clone(), remaining.clone());
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(socket).await else {
                        return;
                    };
                    while let Some(Ok((_req, mut respond))) = conn.accept().await {
                        reqs.fetch_add(1, Ordering::Relaxed);
                        let mut script = remaining.lock().unwrap();
                        // Past the end of the script the server keeps
                        // answering, so an unexpected extra call shows up
                        // as a count rather than as a hang.
                        let (code, message) = if script.is_empty() {
                            (14, "off the end of the script")
                        } else {
                            script.remove(0)
                        };
                        drop(script);
                        let response = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", code.to_string())
                            .header("grpc-message", message)
                            .body(())
                            .unwrap();
                        let _ = respond.send_response(response, true);
                    }
                });
            }
        });
        ScriptedEtcd {
            endpoint: format!("http://{addr}"),
            connections,
            calls,
        }
    }

    /// One range read through [`LazyEtcdClient::call`], unbounded.
    ///
    /// No credentials, so `Client::connect` performs no I/O and every
    /// answer in the script lands on the read — the shape a token that
    /// went stale after the dial has.
    async fn read_once(endpoint: &str) -> Result<(), CallError> {
        let client = LazyEtcdClient::new(vec![endpoint.to_string()], None, None);
        client
            .call(None, |c| async move {
                kv_client(&c).get("/aisix", None).await.map(|_| ())
            })
            .await
    }

    #[tokio::test]
    async fn an_unbounded_call_does_not_move_to_an_endpoint_nobody_probed() {
        let failing = spawn_scripted_etcd(&[(14, "etcdserver: no leader")]).await;
        // Accepts TCP and never answers.
        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = LazyEtcdClient::new(
            vec![
                failing.endpoint.clone(),
                format!("http://{}", silent.local_addr().unwrap()),
            ],
            None,
            None,
        );
        let call = client.call(None, |c| async move {
            kv_client(&c).get("/aisix", None).await.map(|_| ())
        });
        tokio::time::timeout(Duration::from_secs(5), call)
            .await
            .expect("the failure is returned")
            .expect_err("no leader");
    }

    #[tokio::test]
    async fn a_stale_token_is_retried_on_a_freshly_authenticated_connection() {
        // etcd forgot the token this connection authenticated with — it
        // restarted, or `--auth-token-ttl` elapsed. Nothing about the
        // configured credentials changed, and `etcd-client` never
        // authenticates again on its own, so without rebuilding the
        // client every later call is refused until the gateway is
        // restarted. The second answer is `Unavailable` only so the
        // retry is distinguishable from the first attempt.
        let etcd = spawn_scripted_etcd(&[
            (16, "etcdserver: invalid auth token"),
            (14, "etcdserver: no leader"),
        ])
        .await;

        let err = read_once(&etcd.endpoint)
            .await
            .expect_err("both scripted answers are failures");
        let CallError::Call(err) = err else {
            panic!("the server answered, so this is a call failure: {err:?}");
        };
        assert!(
            matches!(classify(&err), ConnectError::Unreachable(_)),
            "the retry's own answer is what surfaces, not the stale token: {err:?}",
        );
        assert_eq!(
            etcd.calls.load(Ordering::Relaxed),
            2,
            "a stale token must be retried exactly once",
        );
        assert_eq!(
            etcd.connections.load(Ordering::Relaxed),
            2,
            "the retry must run on a new connection — that is what re-authenticates",
        );
    }

    #[tokio::test]
    async fn a_token_etcd_keeps_refusing_stops_after_one_retry() {
        // The safety condition, at the mechanism: however etcd came to
        // refuse the token, one re-authentication is all it gets. A
        // second refusal ends the call instead of dialling again.
        let etcd = spawn_scripted_etcd(&[
            (16, "etcdserver: invalid auth token"),
            (16, "etcdserver: invalid auth token"),
        ])
        .await;

        let err = read_once(&etcd.endpoint).await.expect_err("both refuse");
        let CallError::Call(err) = err else {
            panic!("the server answered, so this is a call failure: {err:?}");
        };
        assert!(matches!(classify(&err), ConnectError::Unauthenticated(_)));
        assert_eq!(
            etcd.calls.load(Ordering::Relaxed),
            2,
            "re-authenticating must not become a loop",
        );
    }

    #[tokio::test]
    async fn a_stale_auth_store_revision_is_retried_like_an_invalid_token() {
        // `revision of auth store is old` is `InvalidArgument`, the same
        // code as a wrong password, and it is the one a deployment
        // actually meets: under `--auth-token jwt` any change to the
        // auth store — one `etcdctl user add` — bumps the revision and
        // every token issued before it is refused from that moment. Only
        // etcd's message separates the two, which is why the message is
        // matched. Second answer is `Unavailable` so the retry is
        // distinguishable from the first attempt.
        let etcd = spawn_scripted_etcd(&[
            (3, "etcdserver: revision of auth store is old"),
            (14, "etcdserver: no leader"),
        ])
        .await;

        let err = read_once(&etcd.endpoint).await.expect_err("both fail");
        let CallError::Call(err) = err else {
            panic!("the server answered, so this is a call failure: {err:?}");
        };
        assert!(
            matches!(classify(&err), ConnectError::Unreachable(_)),
            "the retry's own answer is what surfaces: {err:?}",
        );
        assert_eq!(
            etcd.calls.load(Ordering::Relaxed),
            2,
            "an auth-store revision change must be re-authenticated, not reported as a \
             wrong password",
        );
        assert_eq!(
            etcd.connections.load(Ordering::Relaxed),
            2,
            "the retry must run on a new connection — that is what re-authenticates",
        );
    }

    #[tokio::test]
    async fn an_empty_user_name_is_retried_like_an_invalid_token() {
        // Carried for parity with etcd's own reference client, which
        // refreshes its token on this too. No reachable scenario was
        // constructed for it — this pins the wiring, not a reproduction.
        let etcd = spawn_scripted_etcd(&[
            (3, "etcdserver: user name is empty"),
            (14, "etcdserver: no leader"),
        ])
        .await;

        read_once(&etcd.endpoint).await.expect_err("both fail");
        assert_eq!(etcd.calls.load(Ordering::Relaxed), 2);
        assert_eq!(etcd.connections.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn a_refused_credential_is_answered_once_and_never_retried() {
        // The safety condition, and the one line in this file that must
        // never move: a wrong user or password shares `InvalidArgument`
        // with the two stale-token answers above, and is told apart from
        // them by etcd's own message. It must fail on the first answer,
        // as it did before any of this — no re-authentication, no second
        // connection, nothing for an operator's typo to spin on.
        let etcd = spawn_scripted_etcd(&[(
            3,
            "etcdserver: authentication failed, invalid user ID or password",
        )])
        .await;

        let err = read_once(&etcd.endpoint).await.expect_err("refused");
        let CallError::Call(err) = err else {
            panic!("the server answered, so this is a call failure: {err:?}");
        };
        assert!(
            matches!(classify(&err), ConnectError::Rejected(_)),
            "a refused credential must stay refused: {err:?}",
        );
        assert_eq!(
            etcd.calls.load(Ordering::Relaxed),
            1,
            "a refused credential must not be presented a second time",
        );
        assert_eq!(
            etcd.connections.load(Ordering::Relaxed),
            1,
            "a refused credential must not cause a re-dial",
        );
    }

    /// Answers every call on every connection with `Unavailable`, except
    /// that the first `silent` connections are accepted and never spoken
    /// to — the shape of a reconnect stuck in a handshake.
    async fn spawn_partly_silent_etcd(silent: usize) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let conns = connections.clone();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                if conns.fetch_add(1, Ordering::Relaxed) < silent {
                    held.push(socket);
                    continue;
                }
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(socket).await else {
                        return;
                    };
                    while let Some(Ok((_req, mut respond))) = conn.accept().await {
                        let response = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "14")
                            .header("grpc-message", "etcdserver: no leader")
                            .body(())
                            .unwrap();
                        let _ = respond.send_response(response, true);
                    }
                });
            }
        });
        (format!("http://{addr}"), connections)
    }

    async fn read_on(client: &LazyEtcdClient, timeout: Option<Duration>) -> Result<(), CallError> {
        client
            .call(timeout, |c| async move {
                kv_client(&c).get("/aisix", None).await.map(|_| ())
            })
            .await
    }

    #[tokio::test]
    async fn a_call_that_outruns_its_bound_retires_the_connection() {
        // A channel whose connect never completes holds every later call
        // on it. Retiring it on the timeout is what lets the next call
        // reach a server that answers.
        let (endpoint, connections) = spawn_partly_silent_etcd(1).await;
        let client = LazyEtcdClient::new(vec![endpoint], None, None);

        let err = read_on(&client, Some(Duration::from_millis(300)))
            .await
            .expect_err("the first connection never answers");
        assert!(matches!(err, CallError::CallTimeout(_)), "{err:?}");
        assert!(
            client.cached().is_none(),
            "the timed-out connection must be retired"
        );

        let err = read_on(&client, Some(Duration::from_secs(5)))
            .await
            .expect_err("the server answers Unavailable");
        assert!(
            matches!(err, CallError::Call(_)),
            "a new connection must answer: {err:?}"
        );
        assert_eq!(connections.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn an_answer_from_etcd_keeps_the_connection() {
        // `no leader` is etcd speaking over a working connection; dialling
        // again (and re-authenticating) would only add load to a cluster
        // that is already struggling.
        let (endpoint, connections) = spawn_partly_silent_etcd(0).await;
        let client = LazyEtcdClient::new(vec![endpoint], None, None);
        for _ in 0..2 {
            read_on(&client, None).await.expect_err("Unavailable");
            assert!(
                client.cached().is_some(),
                "an answer from etcd keeps the connection"
            );
        }
        assert_eq!(connections.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn an_endpoint_that_never_answers_is_given_up_for_the_next() {
        // Accepted and then silent, unlike a refused connect, which fails
        // on its own: only the caller's bound ends it.
        let (silent, _) = spawn_partly_silent_etcd(usize::MAX).await;
        let (answering, connections) = spawn_partly_silent_etcd(0).await;
        let client = LazyEtcdClient::new(vec![silent, answering], None, None);

        let err = read_on(&client, Some(Duration::from_millis(300)))
            .await
            .expect_err("the second endpoint answers Unavailable");
        assert!(matches!(err, CallError::Call(_)), "{err:?}");
        assert_eq!(connections.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn an_authenticated_boot_dial_gets_past_an_unreachable_endpoint() {
        // With a user configured the dial itself does I/O. The refusal can
        // only have come from the second endpoint.
        let etcd = spawn_scripted_etcd(&[(3, "etcdserver: authentication failed")]).await;
        let client = LazyEtcdClient::new(
            vec!["http://127.0.0.1:1".into(), etcd.endpoint],
            Some(ConnectOptions::new().with_user("root", "wrong")),
            None,
        );
        let err = client.connect_now().await.expect_err("refused");
        assert!(matches!(err, ConnectError::Rejected(_)), "{err:?}");
    }

    #[tokio::test]
    async fn an_unparseable_endpoint_is_refused_wherever_it_is_listed() {
        let client = LazyEtcdClient::new(vec!["etcd-1:2379".into(), " ".into()], None, None);
        let err = client.connect_now().await.expect_err("unusable endpoint");
        assert!(matches!(err, ConnectError::Rejected(_)), "{err:?}");
    }

    #[tokio::test]
    async fn a_connection_lost_mid_call_is_retired() {
        // The server drops the first TCP connection as soon as a request
        // arrives on it: a transport failure, not an answer.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let conns = connections.clone();
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let first = conns.fetch_add(1, Ordering::Relaxed) == 0;
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(socket).await else {
                        return;
                    };
                    if first {
                        let _ = conn.accept().await;
                        return;
                    }
                    while let Some(Ok((_req, mut respond))) = conn.accept().await {
                        let response = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "14")
                            .body(())
                            .unwrap();
                        let _ = respond.send_response(response, true);
                    }
                });
            }
        });
        let client = LazyEtcdClient::new(vec![format!("http://{addr}")], None, None);
        let first = read_on(&client, Some(Duration::from_secs(5)))
            .await
            .expect_err("the connection is dropped");
        let CallError::Call(err) = &first else {
            panic!("{first:?}");
        };
        assert!(failed_on_transport(err), "{err:?}");
        assert!(
            client.cached().is_none(),
            "the broken connection must be retired"
        );
        read_on(&client, Some(Duration::from_secs(5)))
            .await
            .expect_err("Unavailable");
        assert_eq!(connections.load(Ordering::Relaxed), 2);
    }

    /// A writer every clone of which appends to the same buffer, so a
    /// test can read back what was logged.
    #[derive(Clone)]
    struct SharedBuf(Arc<StdMutex<Vec<u8>>>);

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

    #[tokio::test]
    async fn a_dial_that_never_finishes_says_so_while_it_waits() {
        // No dial timeout — what an explicit `dial_timeout_ms: 0` asks
        // for — against an endpoint that accepts the TCP connection and
        // then answers nothing. `Client::connect` waits for the
        // `Authenticate` round trip forever, so the gateway is stuck
        // before any listener binds; until this line it wrote nothing at
        // all, and an operator saw a process with no port and no
        // explanation. Omitting the key no longer lands here, but asking
        // for it explicitly still does, so the wait still has to be
        // audible — which is what is asserted, not that it ends.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                // Held, never spoken to: closing the socket would be an
                // answer, and the dial would end.
                held.push(socket);
            }
        });

        let logs = Arc::new(StdMutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_writer(SharedBuf(logs.clone()))
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);

        let client = LazyEtcdClient::new(
            vec![format!("http://{addr}")],
            Some(ConnectOptions::new().with_user("root", "rootpw")),
            None,
        );
        let dial = client.connect_now();
        tokio::pin!(dial);

        tokio::time::pause();
        assert!(
            futures::poll!(&mut dial).is_pending(),
            "a silent endpoint cannot complete a dial",
        );
        assert!(
            logs.lock().unwrap().is_empty(),
            "a dial that has only just started says nothing — a line on every \
             healthy boot is one operators learn to filter out",
        );

        tokio::time::advance(DIAL_WAIT_LOG_INTERVAL + Duration::from_secs(1)).await;
        assert!(
            futures::poll!(&mut dial).is_pending(),
            "the endpoint is still silent",
        );

        let logged = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
        assert!(
            logged.contains("still connecting to etcd"),
            "an outstanding dial must report itself: {logged:?}",
        );
        assert!(
            logged.contains(&addr.to_string()),
            "the line must name the endpoint it is waiting on: {logged:?}",
        );
    }
}
