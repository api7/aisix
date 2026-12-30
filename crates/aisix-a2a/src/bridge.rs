//! The upstream A2A client, behind the [`A2aBridge`] trait.
//!
//! A bridge targets one upstream agent and exposes just the two operations the
//! gateway needs in this first cut: fetch the agent's card, and forward a
//! JSON-RPC request to it. Aggregating bridges behind the downstream-facing
//! `/a2a/<agent>` endpoint, agent-card URL rewriting, and wiring into the
//! shared guardrail/quota pipeline come in later steps — this layer only proves
//! a governed tunnel to one real upstream.
//!
//! The upstream credential is held here on the gateway side and is never
//! exposed to the calling client, which presents only its AISIX key.
//!
//! Wire references (verified against the A2A specification):
//! - Agent card discovery: the RFC 8615 well-known URI
//!   `https://{domain}/.well-known/agent-card.json`. The spec resolves it at the
//!   origin, but real deployments also publish it under the agent's own path
//!   prefix, so both bases are tried — see [`HttpBridge::agent_card_urls`].
//!   <https://a2a-protocol.org/latest/topics/agent-discovery/>
//! - Every request announces the wire version it speaks in the `A2A-Version`
//!   header; an agent that receives none must assume `0.3`. The version is
//!   pinned per agent on the `A2aAgent` resource.
//! - `message/send` is a JSON-RPC 2.0 method whose envelope differs between the
//!   A2A 0.3 and 1.0 wire formats. This bridge forwards the caller's request
//!   verbatim and does not translate between versions, so the method name and
//!   body shape are the caller's concern, not this layer's.
//!   <https://a2a-protocol.org/latest/topics/life-of-a-task/>

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use aisix_core::{error_redaction::redact_url_query, A2aAgent, A2aAuthType, A2aProtocolVersion};
use async_trait::async_trait;
use futures::StreamExt;
use http::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};

use crate::error::{A2aError, A2aErrorDetail};

/// Default deadline for a single upstream operation (card fetch or send).
/// reqwest has no default request timeout, so without this a hung or slow
/// upstream pins the gateway request task indefinitely. Overridable per
/// upstream via the `A2aAgent.timeout_ms` field.
pub const DEFAULT_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// Header carrying the gateway-held key for `api_key` upstream auth.
const API_KEY_HEADER: &str = "x-api-key";

/// Header naming the A2A wire version the client speaks. The spec requires a
/// client to send it on every request and requires an agent to read an absent
/// value as `0.3`, so an unlabelled call to a 1.0 agent is not merely untidy —
/// the agent answers `VersionNotSupportedError` and the call never lands.
const VERSION_HEADER: &str = "A2A-Version";

/// Well-known agent-card paths, current spec first. RFC 8615 resolves a
/// well-known URI at the origin, but platforms that multiplex tenants under a
/// path prefix publish the card relative to the agent's own path instead, so
/// each of these is tried against both bases — see [`HttpBridge::agent_card_urls`].
const AGENT_CARD_PATHS: [&str; 2] = ["/.well-known/agent-card.json", "/.well-known/agent.json"];

/// Content type of an A2A streaming response, asked for on every streaming call.
const SSE_CONTENT_TYPE: &str = "text/event-stream";

/// Hard cap on a SINGLE buffered SSE event. A stream has no total size — a task
/// may push updates for hours — so the cap is per event: it bounds how much an
/// upstream can accumulate without ever emitting the blank line that ends an
/// event, which is the only way a streaming reader can be made to grow without
/// limit.
const MAX_SSE_EVENT_BYTES: usize = aisix_gateway::sse::MAX_SSE_FRAME_BYTES;

/// Hard cap on an upstream response body the gateway will buffer. A registered
/// agent is semi-trusted, but a compromised or misbehaving one must not be able
/// to OOM the gateway with a multi-gigabyte (or unbounded streaming) response.
/// Generous for a JSON-RPC task result; a per-agent override can be added later.
const MAX_UPSTREAM_BODY_BYTES: usize = 16 * 1024 * 1024;

/// The shared outbound HTTP client. Built once (a `reqwest::Client` is a
/// connection-pool handle — cloning is cheap and shares the pool) so every
/// upstream call reuses connections instead of standing up a fresh pool + TLS
/// handshake per request.
///
/// Redirects are refused: the data plane runs inside the customer's VPC, and a
/// compromised or MITM'd upstream returning `302 Location: http://169.254.169.254/…`
/// (or a loopback address) would otherwise turn the gateway into an SSRF pivot.
/// A legitimate A2A agent does not redirect its JSON-RPC endpoint or card. This
/// mirrors the MCP OAuth client, which refuses redirects for the same reason.
fn shared_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            aisix_gateway::client_builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("reqwest client (redirect-disabled) builds")
        })
        .clone()
}

/// Hand a refused call's body to the request's full-content exports. The
/// caller is sent the status only, so nothing else needs it read.
async fn read_error_body_for_export(resp: reqwest::Response) {
    if aisix_gateway::wants_upstream_error_body() {
        aisix_gateway::read_body_capped(resp, aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES).await;
    }
}

fn transport_detail(err: &reqwest::Error, phase: &str) -> A2aErrorDetail {
    let message = if err.is_timeout() {
        format!("{phase}: timed out")
    } else if err.is_builder() {
        "upstream A2A request could not be built".to_string()
    } else if let Some(cause) = aisix_gateway::upstream_http::transport_diagnostic(err) {
        format!("{phase}: {cause}")
    } else {
        phase.to_string()
    };
    let diagnostic = format!("{message}: {}", aisix_gateway::transport_error_message(err));
    A2aErrorDetail::with_diagnostic(message, diagnostic)
}

fn connect_error(err: reqwest::Error) -> A2aError {
    let phase = if err.is_connect() {
        "failed to connect to upstream A2A agent"
    } else {
        "failed to send request to upstream A2A agent"
    };
    A2aError::Connect(transport_detail(&err, phase).never_connected(err.is_connect()))
}

fn read_error(err: reqwest::Error) -> A2aError {
    A2aError::Request(transport_detail(
        &err,
        "failed to read upstream A2A response",
    ))
}

fn decode_error(reason: &str, err: serde_json::Error) -> A2aError {
    // Serde's text can quote the response. The category and position are
    // enough to diagnose where decoding failed without logging the payload.
    let message = format!("upstream A2A request failed: {reason}");
    let diagnostic = format!(
        "{message}: {:?} at line {} column {}",
        err.classify(),
        err.line(),
        err.column()
    );
    A2aError::Request(A2aErrorDetail::with_diagnostic(message, diagnostic))
}

/// Read an upstream response body, refusing anything larger than
/// [`MAX_UPSTREAM_BODY_BYTES`]. An honestly-declared oversized `Content-Length`
/// is rejected up front; a lying or absent length (including a never-ending
/// stream) is caught as chunks accumulate, so the buffer can never exceed the
/// cap regardless of what the upstream claims.
async fn read_capped(resp: reqwest::Response) -> Result<Vec<u8>, A2aError> {
    if let Some(len) = resp.content_length() {
        if len > MAX_UPSTREAM_BODY_BYTES as u64 {
            return Err(A2aError::Request(
                format!("upstream A2A request failed: upstream response too large: {len} bytes")
                    .into(),
            ));
        }
    }
    let mut stream = aisix_gateway::upstream_body_stream(resp);
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(read_error)?;
        if buf.len() + chunk.len() > MAX_UPSTREAM_BODY_BYTES {
            return Err(A2aError::Request(
                "upstream A2A request failed: upstream response exceeded size cap".into(),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// How the gateway authenticates to an upstream A2A agent. The credential is
/// held here on the gateway side and is never exposed to the calling client —
/// the client presents only its AISIX key.
#[derive(Clone)]
pub enum A2aAuth {
    /// No upstream auth — the agent is reachable as-is.
    None,
    /// Send `Authorization: Bearer <token>` on every upstream request. The
    /// token is the raw value, without the `Bearer ` prefix.
    Bearer(String),
    /// Send `x-api-key: <key>` on every upstream request.
    ApiKey(String),
    /// The credential could not be read from its secret store, for this
    /// reason.
    Unresolved(String),
}

// Hand-written so the gateway-held credential never lands in logs via `{:?}`.
// This crate is the credential holder; a derived `Debug` would print the token
// in plaintext the moment any caller logs an upstream.
impl std::fmt::Debug for A2aAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            A2aAuth::None => f.write_str("None"),
            A2aAuth::Bearer(_) => f.write_str("Bearer(***redacted***)"),
            A2aAuth::ApiKey(_) => f.write_str("ApiKey(***redacted***)"),
            A2aAuth::Unresolved(reason) => f.debug_tuple("Unresolved").field(reason).finish(),
        }
    }
}

/// Connection parameters for a single upstream A2A agent.
#[derive(Clone)]
pub struct A2aUpstream {
    /// The agent's A2A service endpoint, where JSON-RPC requests are sent, e.g.
    /// `https://agents.example.com/a2a`. The agent card is discovered at the
    /// well-known paths relative to this URL, then to its origin.
    pub url: String,
    /// Upstream authentication, held gateway-side.
    pub auth: A2aAuth,
    /// The wire version this agent speaks, announced to it on every request in
    /// the `A2A-Version` header.
    pub protocol_version: A2aProtocolVersion,
    /// Per-operation deadline. Defaults to [`DEFAULT_UPSTREAM_TIMEOUT`].
    pub timeout: Duration,
}

// Manual so a `Bearer` token cannot leak through `A2aUpstream`'s `Debug`
// (delegates to the redacting `A2aAuth` impl above).
impl std::fmt::Debug for A2aUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("A2aUpstream")
            .field("url", &redact_url_query(&self.url))
            .field("auth", &self.auth)
            .field("protocol_version", &self.protocol_version)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Warn — once per (agent, url) per process — when a credentialed agent is
/// reached over cleartext HTTP: the gateway-held secret travels unencrypted
/// on every call. Same posture as the MCP registry's warning (#879): a
/// warning, never a rejection, and no request-behavior change. Deduped
/// because the upstream is rebuilt per request. The scheme check mirrors
/// the URL parser (lowercased scheme, leading whitespace stripped).
fn warn_cleartext_credential(agent: &A2aAgent) {
    use std::sync::{Mutex, OnceLock};
    static WARNED: OnceLock<Mutex<std::collections::HashSet<(String, String)>>> = OnceLock::new();
    if agent.auth_type == A2aAuthType::None {
        return;
    }
    let cleartext = agent
        .url
        .trim_start()
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"));
    if !cleartext {
        return;
    }
    let mut warned = WARNED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if warned.insert((agent.name.clone(), agent.url.clone())) {
        tracing::warn!(
            agent = %agent.name,
            url = %redact_url_query(&agent.url),
            "the gateway-held A2A agent credential is sent over cleartext http; anyone \
             on the network path can read it — serve this agent over https"
        );
    }
}

/// Header slots the A2A protocol itself owns on this hop.
///
/// `a2a-version` is the gateway's OWN announcement of the wire version the
/// agent is pinned to in `protocol_version`, and the agent reads it to pick
/// the envelope shape it answers in. A caller's copy relayed alongside would
/// let the caller override that pin — the agent would answer in a format the
/// operator did not configure, or refuse the call outright — so it is refused
/// however broad the pattern is.
pub const A2A_PROTOCOL_HEADERS: &[&str] = &["a2a-version"];

/// The inbound client headers `agent` forwards out of `client_headers`.
///
/// `None` — a gateway operation with no calling request behind it — forwards
/// nothing.
pub fn forwarded_client_headers(
    agent: &A2aAgent,
    client_headers: Option<&http::HeaderMap>,
) -> Vec<(HeaderName, HeaderValue)> {
    let Some(client) = client_headers else {
        return Vec::new();
    };
    aisix_core::resolve_forwarded_client_headers(
        &agent.forward_client_headers,
        client,
        A2A_PROTOCOL_HEADERS,
    )
}

/// Build an [`A2aUpstream`] from a registered [`A2aAgent`] resource.
pub fn upstream_from_a2a_agent(agent: &A2aAgent) -> A2aUpstream {
    warn_cleartext_credential(agent);
    let secret = agent.secret.clone().unwrap_or_default();
    let auth = match agent.auth_type {
        A2aAuthType::None => A2aAuth::None,
        _ if agent.unresolved_secret.is_some() => A2aAuth::Unresolved(
            (agent.unresolved_secret.iter())
                .map(|unresolved| format!("A2A agent {unresolved}"))
                .collect(),
        ),
        A2aAuthType::Bearer => A2aAuth::Bearer(secret),
        A2aAuthType::ApiKey => A2aAuth::ApiKey(secret),
    };
    let timeout = agent
        .timeout_ms
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_UPSTREAM_TIMEOUT);
    A2aUpstream {
        url: agent.url.clone(),
        auth,
        protocol_version: agent.protocol_version,
        timeout,
    }
}

/// An upstream agent's card, as fetched from its well-known URI.
///
/// Only the fields the gateway acts on are named; every other field (skills,
/// capabilities, version, security schemes, …) is preserved in [`Self::rest`]
/// so the card can be re-serialized losslessly when the `/a2a` endpoint rewrites
/// the `url` to point at the gateway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentCard {
    /// The agent's advertised name.
    pub name: String,
    /// The A2A service endpoint the agent advertises for itself.
    pub url: String,
    /// Every other agent-card field, preserved verbatim for lossless round-trip.
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// One event read off an upstream A2A stream: the JSON-RPC envelope carried in
/// a single SSE `data:` field, verbatim.
pub type A2aEvent = Result<serde_json::Value, A2aError>;

/// A stream of upstream A2A events.
pub type A2aEventStream = futures::stream::BoxStream<'static, A2aEvent>;

/// A governed client tunnel to a single upstream A2A agent.
#[async_trait]
pub trait A2aBridge: Send + Sync {
    /// Fetch and parse the upstream agent's card from its well-known URI.
    async fn fetch_agent_card(&self) -> Result<AgentCard, A2aError>;

    /// Forward a JSON-RPC 2.0 request (such as `message/send`) to the upstream
    /// service endpoint and return its JSON-RPC response verbatim. The request
    /// is its JSON text: parsed, a large one takes many times the room for as
    /// long as the agent works on it.
    async fn send(&self, request: String) -> Result<serde_json::Value, A2aError>;

    /// Open a streaming JSON-RPC call (`message/stream`, `tasks/resubscribe`)
    /// and yield each event the upstream pushes, as it arrives. The request is
    /// its JSON text, as for [`Self::send`].
    ///
    /// The returned stream resolves only once the upstream has accepted the
    /// call, so a refusal surfaces as an error here rather than as a stream
    /// that opens and immediately dies.
    async fn send_stream(&self, request: String) -> Result<A2aEventStream, A2aError>;
}

/// The default [`A2aBridge`], built on the workspace HTTP client.
pub struct HttpBridge {
    upstream: A2aUpstream,
    /// The agent's JSON-RPC endpoint, parsed once process-wide instead of
    /// by reqwest on every call. A bridge is built per request, so this
    /// is one cache lookup per request in place of one `Url` parse.
    endpoint: aisix_gateway::url_cache::EndpointUrl,
    client: reqwest::Client,
    /// Inbound client headers this agent's `forward_client_headers` admits,
    /// resolved per request against the calling client's own request. Empty
    /// when the agent configures none, or when nothing the caller sent
    /// matched.
    ///
    /// Independent of the upstream's `auth`, which stays the gateway's own
    /// credential — except when both name the same header, where the
    /// forwarded value wins and the gateway's is not sent at all.
    forwarded_client_headers: Vec<(HeaderName, HeaderValue)>,
}

// Manual so a forwarded value — which may be the caller's own credential —
// cannot leak through `Debug`, and so the gateway-held credential keeps the
// redaction `A2aUpstream`'s own impl gives it.
impl std::fmt::Debug for HttpBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpBridge")
            .field("upstream", &self.upstream)
            .field(
                // Names only: the slot stays diagnosable, the value never
                // prints.
                "forwarded_client_headers",
                &self
                    .forwarded_client_headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl HttpBridge {
    /// Build a bridge for one upstream agent. Reuses the shared, redirect-free
    /// HTTP client (see [`shared_client`]); the per-agent timeout is applied
    /// per-request, so a shared client does not lose the per-agent deadline.
    pub fn new(upstream: A2aUpstream) -> Self {
        Self {
            endpoint: aisix_gateway::url_cache::cached_url(&upstream.url),
            upstream,
            client: shared_client(),
            forwarded_client_headers: Vec::new(),
        }
    }

    /// Deliver the client headers this agent forwards, as already resolved
    /// against the inbound request by [`forwarded_client_headers`].
    pub fn with_forwarded_client_headers(
        mut self,
        forwarded: Vec<(HeaderName, HeaderValue)>,
    ) -> Self {
        self.forwarded_client_headers = forwarded;
        self
    }

    /// Apply the gateway-held upstream credential, announce the wire version
    /// this agent is pinned to, and deliver the forwarded client headers. All
    /// three belong on every outgoing request: the credential because the
    /// gateway is the one holding it, the version because an agent that
    /// receives no `A2A-Version` must assume `0.3`, and the forward because it
    /// is configured per agent rather than per operation.
    ///
    /// The gateway credential and the forward can name the same slot: an
    /// operator who lists `authorization` in `forward_client_headers` is
    /// choosing the caller's own credential over the gateway's, and the agent
    /// must receive exactly one of them, whichever slot either is in.
    /// `reqwest`'s `header` APPENDS, so the gateway's is not added rather than
    /// replaced.
    fn prepare(&self, req: reqwest::RequestBuilder) -> Result<reqwest::RequestBuilder, A2aError> {
        use aisix_gateway::response_tap::{
            note_sse_credential, note_sse_credential_headers, SseCredential,
        };

        note_sse_credential(SseCredential::Url(&self.upstream.url));
        let forwarded = &self.forwarded_client_headers;
        let replaced = aisix_core::brings_api_credential(forwarded);
        let req = req.header(VERSION_HEADER, self.upstream.protocol_version.as_wire_str());
        let req = match &self.upstream.auth {
            A2aAuth::None => req,
            A2aAuth::Bearer(token) if !replaced => {
                note_sse_credential(SseCredential::Secret(token));
                req.bearer_auth(token)
            }
            A2aAuth::ApiKey(key) if !replaced => {
                note_sse_credential(SseCredential::Secret(key));
                req.header(API_KEY_HEADER, key)
            }
            A2aAuth::Unresolved(reason) if !replaced => {
                return Err(A2aError::UnresolvedSecret(reason.clone()));
            }
            A2aAuth::Bearer(_) | A2aAuth::ApiKey(_) | A2aAuth::Unresolved(_) => req,
        };
        note_sse_credential_headers(forwarded.iter().map(|(name, value)| (name, value)));
        Ok(forwarded.iter().fold(req, |req, (name, value)| {
            req.header(name.clone(), value.clone())
        }))
    }

    /// Candidate agent-card URIs, most specific first: each well-known path
    /// resolved against the registered URL's own path, then against its origin.
    ///
    /// Both bases are real deployments. An agent that owns its domain publishes
    /// at the RFC 8615 origin URI — the only shape this bridge used to try, and
    /// what every agent registered before now still serves. A platform that
    /// multiplexes tenants under a path prefix (or a self-hosted agent behind an
    /// ingress path) publishes relative to its own path instead — the origin
    /// there belongs to the platform, not to any one agent. Resolving only one
    /// of the two locks out the other, so both are tried, specific first.
    ///
    /// A registered URL that is already at the origin yields the origin
    /// candidates alone — the two bases coincide and probing twice is waste.
    fn agent_card_urls(&self) -> Result<Vec<reqwest::Url>, A2aError> {
        // The same parse the POST path uses, so card discovery and the
        // JSON-RPC call can never disagree about the agent's endpoint.
        let base = match &self.endpoint {
            aisix_gateway::url_cache::EndpointUrl::Parsed(url) => url.clone(),
            aisix_gateway::url_cache::EndpointUrl::Unparsed(raw) => {
                // `Unparsed` means the parse already failed; re-run it
                // only to render the same message this returned before.
                let cause = reqwest::Url::parse(raw)
                    .err()
                    .map_or_else(|| "not a valid URL".to_string(), |e| e.to_string());
                return Err(A2aError::Connect(
                    format!("failed to reach upstream A2A agent: invalid upstream url: {cause}")
                        .into(),
                ));
            }
        };
        let prefix = base.path().trim_end_matches('/').to_string();
        let mut urls = Vec::with_capacity(AGENT_CARD_PATHS.len() * 2);
        for path in AGENT_CARD_PATHS {
            if !prefix.is_empty() {
                let mut relative = base.clone();
                relative.set_path(&format!("{prefix}{path}"));
                relative.set_query(None);
                urls.push(relative);
            }
            let mut origin = base.clone();
            origin.set_path(path);
            origin.set_query(None);
            urls.push(origin);
        }
        Ok(urls)
    }

    /// Fetch and parse the card at exactly one candidate URI, within whatever
    /// is left of the fetch's overall budget.
    async fn fetch_card_at(
        &self,
        url: reqwest::Url,
        budget: Duration,
    ) -> Result<AgentCard, (CardMiss, A2aError)> {
        let resp = self
            .prepare(self.client.get(url).timeout(budget))
            .map_err(|e| (CardMiss::Refused, e))?
            .send()
            .await
            .map_err(|e| (CardMiss::Refused, connect_error(e)))?;
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            let miss = match status {
                404 | 405 => CardMiss::NotHere,
                _ => CardMiss::Refused,
            };
            let message = format!(
                "failed to reach upstream A2A agent: agent card fetch returned HTTP {status}"
            );
            return Err((miss, A2aError::Connect(message.into())));
        }
        let bytes = read_capped(resp)
            .await
            .map_err(|e| (CardMiss::Refused, e))?;
        serde_json::from_slice::<AgentCard>(&bytes).map_err(|e| {
            let miss = if e.is_data() {
                CardMiss::Unusable
            } else {
                CardMiss::NotHere
            };
            (miss, decode_error("malformed agent card", e))
        })
    }
}

/// How much a failed card candidate says about why there is no card, least
/// first. Most agents serve one candidate, so the others answer `404` whatever
/// is wrong with that one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CardMiss {
    /// Nothing at this address, or a page that is not JSON at all.
    NotHere,
    /// The agent refused, failed or could not be reached.
    Refused,
    /// JSON that is not a card this gateway can serve.
    Unusable,
}

#[async_trait]
impl A2aBridge for HttpBridge {
    async fn fetch_agent_card(&self) -> Result<AgentCard, A2aError> {
        // Any failure moves to the next candidate, not just a 404: an upstream
        // that does not route the URI answers with whatever its catch-all
        // returns (the 405 in #913), and a prefix that happens to resolve can
        // still hand back something that is not a card.
        //
        // `timeout_ms` bounds the card fetch as ONE upstream operation, so the
        // whole walk shares a single deadline instead of handing each candidate
        // a fresh one. Otherwise a slow or hung upstream stretches the fetch to
        // `candidates × timeout_ms` — four times what the operator configured —
        // and pins a gateway request for the duration.
        let deadline = Instant::now() + self.upstream.timeout;
        let mut telling: Option<(CardMiss, A2aError)> = None;
        for url in self.agent_card_urls()? {
            let budget = deadline.saturating_duration_since(Instant::now());
            if budget.is_zero() {
                tracing::debug!(
                    agent_url = %redact_url_query(&self.upstream.url),
                    "A2A agent card fetch exhausted its deadline before trying every candidate"
                );
                break;
            }
            match self.fetch_card_at(url.clone(), budget).await {
                Ok(card) => return Ok(card),
                Err((miss, err)) => {
                    tracing::debug!(
                        url = %aisix_gateway::redact_url(&url),
                        error = %err.diagnostic_message(),
                        "A2A agent card candidate did not answer"
                    );
                    if telling.as_ref().is_none_or(|(seen, _)| miss > *seen) {
                        telling = Some((miss, err));
                    }
                }
            }
        }
        Err(telling.map_or_else(
            || {
                A2aError::Connect(
                    "failed to reach upstream A2A agent: agent card fetch exceeded its timeout"
                        .into(),
                )
            },
            |(_, err)| err,
        ))
    }

    async fn send(&self, request: String) -> Result<serde_json::Value, A2aError> {
        let resp = self
            .prepare(
                self.endpoint
                    .clone()
                    .post_on(&self.client)
                    .timeout(self.upstream.timeout)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(request),
            )?
            .send()
            .await
            .map_err(connect_error)?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        if !resp.status().is_success() {
            // Surface the upstream STATUS only — never proxy the upstream error
            // body verbatim to the caller, which could leak upstream internals.
            let status = resp.status().as_u16();
            read_error_body_for_export(resp).await;
            return Err(A2aError::UpstreamStatus(status));
        }
        let bytes = read_capped(resp).await?;
        serde_json::from_slice::<serde_json::Value>(&bytes)
            .map_err(|e| decode_error("malformed JSON-RPC response", e))
    }

    async fn send_stream(&self, request: String) -> Result<A2aEventStream, A2aError> {
        // `timeout_ms` bounds OPENING the stream, and nothing after that.
        //
        // The two halves need different treatment. Reading the stream must not
        // be bounded: an A2A task legitimately runs for minutes or hours,
        // pushing status updates the whole time, and the unary deadline would
        // cut every such task off at 30s. But opening it must be, because until
        // the response headers arrive there is no stream and no keep-alive —
        // an upstream that accepts the connection and then says nothing would
        // otherwise pin this request, and the quota slot it holds, forever.
        // `reqwest`'s own `.timeout()` cannot express that: it covers reading
        // the body too, so it would cap the stream's whole life.
        let deadline = tokio::time::Instant::now() + self.upstream.timeout;
        let timed_out = |_| {
            A2aError::Connect(
                "failed to reach upstream A2A agent: timed out opening the upstream stream".into(),
            )
        };
        let resp = tokio::time::timeout_at(
            deadline,
            self.prepare(
                self.endpoint
                    .clone()
                    .post_on(&self.client)
                    .header(reqwest::header::ACCEPT, SSE_CONTENT_TYPE)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(request),
            )?
            .send(),
        )
        .await
        .map_err(timed_out)?
        .map_err(connect_error)?;
        let resp = aisix_gateway::tap_upstream_response(resp);

        if !resp.status().is_success() {
            // Status only — never proxy the upstream's error body, same as
            // `send`. Bounded here: `send`'s request timeout has no twin on a
            // stream, and a stalled error body must not hold the caller's answer.
            let status = resp.status().as_u16();
            let _ =
                tokio::time::timeout(self.upstream.timeout, read_error_body_for_export(resp)).await;
            return Err(A2aError::UpstreamStatus(status));
        }

        // A JSON-RPC error is delivered at HTTP 200 with an `error` member, so
        // an agent that refuses a streaming call answers 200 + JSON, not SSE.
        // Handing that body to the SSE reader would find no `data:` line and
        // yield nothing: the caller would see an empty, apparently successful
        // stream and the refusal would vanish. Relay it as the single event it
        // is instead — the envelope still carries `error`, so nothing reads as
        // a completed task.
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| {
                v.trim_start()
                    .to_ascii_lowercase()
                    .starts_with(SSE_CONTENT_TYPE)
            });
        if !is_sse {
            let bytes = tokio::time::timeout_at(deadline, read_capped(resp))
                .await
                .map_err(timed_out)??;
            let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
                decode_error(
                    "upstream answered a streaming call with neither SSE nor JSON",
                    e,
                )
            })?;
            return Ok(Box::pin(futures::stream::once(async move { Ok(value) })));
        }
        Ok(Box::pin(sse_events(resp)))
    }
}

/// Parse an upstream SSE body into one JSON-RPC envelope per event.
///
/// Join an event's `data:` fields with newlines before parsing, as specified by
/// https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation.
/// Metadata and comments are ignored. Malformed JSON fails the stream once the
/// event ends, rather than silently reporting a truncated task as complete.
fn sse_events(resp: reqwest::Response) -> impl futures::Stream<Item = A2aEvent> + Send {
    async_stream::stream! {
        let mut bytes = aisix_gateway::upstream_body_stream(resp);
        // Bound the whole event, including multiple data lines, rather than a
        // network chunk that may contain many small events.
        let mut frames = aisix_gateway::sse::SseFrameSplitter::new(MAX_SSE_EVENT_BYTES);
        loop {
            let chunk = match bytes.next().await {
                Some(Ok(chunk)) => chunk,
                Some(Err(e)) => {
                    yield Err(read_error(e));
                    return;
                }
                None => break,
            };
            frames.push(&chunk);
            loop {
                let frame = match frames.next_frame() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break,
                    Err(_) => {
                        yield Err(A2aError::Request(
                            "upstream A2A request failed: upstream SSE event exceeded size cap".into(),
                        ));
                        return;
                    }
                };
                match parse_sse_frame(&frame) {
                    Ok(Some(event)) => yield Ok(event),
                    Ok(None) => {}
                    Err(e) => {
                        yield Err(e);
                        return;
                    }
                }
            }
        }
        // A body that ends without its final newline still carries an event —
        // preserve that compatibility, but parse all of its data fields together.
        // A malformed trailing event must still fail rather than end quietly.
        match parse_sse_frame(&frames.take_rest()) {
            Ok(Some(event)) => yield Ok(event),
            Ok(None) => {}
            Err(e) => yield Err(e),
        }
    }
}

/// Extract the JSON-RPC envelope from an SSE event's joined data fields.
fn parse_sse_frame(frame: &[u8]) -> Result<Option<serde_json::Value>, A2aError> {
    let invalid_utf8 = |_| {
        A2aError::Request(
            "upstream A2A request failed: upstream SSE event was not valid UTF-8".into(),
        )
    };
    // Strict: an event that is not valid UTF-8 fails the stream rather than
    // being read around.
    std::str::from_utf8(frame).map_err(invalid_utf8)?;
    let Some(data) = aisix_gateway::sse::parse_frame(frame).data else {
        return Ok(None);
    };
    let payload = std::str::from_utf8(&data).map_err(invalid_utf8)?.trim();
    if payload.is_empty() {
        return Ok(None);
    }
    serde_json::from_str(payload)
        .map(Some)
        .map_err(|e| decode_error("malformed JSON-RPC event", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(auth_type: &str) -> A2aAgent {
        serde_json::from_str(&format!(
            r#"{{"name":"a","url":"https://x/a2a","auth_type":"{auth_type}","secret":"s"}}"#
        ))
        .unwrap()
    }

    #[test]
    fn upstream_maps_none_bearer_api_key() {
        let mut none = agent("none");
        none.secret = None;
        assert!(matches!(upstream_from_a2a_agent(&none).auth, A2aAuth::None));
        assert!(matches!(
            upstream_from_a2a_agent(&agent("bearer")).auth,
            A2aAuth::Bearer(_)
        ));
        assert!(matches!(
            upstream_from_a2a_agent(&agent("api_key")).auth,
            A2aAuth::ApiKey(_)
        ));
    }

    #[test]
    fn upstream_honours_timeout_ms() {
        let mut a = agent("none");
        a.timeout_ms = Some(1234);
        assert_eq!(
            upstream_from_a2a_agent(&a).timeout,
            Duration::from_millis(1234)
        );
        assert_eq!(
            upstream_from_a2a_agent(&agent("none")).timeout,
            DEFAULT_UPSTREAM_TIMEOUT
        );
    }

    #[test]
    fn auth_debug_redacts_credentials() {
        assert_eq!(
            format!("{:?}", A2aAuth::Bearer("tok".into())),
            "Bearer(***redacted***)"
        );
        assert_eq!(
            format!("{:?}", A2aAuth::ApiKey("k".into())),
            "ApiKey(***redacted***)"
        );
        // A bearer token must not leak through the upstream's Debug either.
        let up = A2aUpstream {
            url: "https://x/a2a".into(),
            auth: A2aAuth::Bearer("super-secret".into()),
            protocol_version: A2aProtocolVersion::V1_0,
            timeout: DEFAULT_UPSTREAM_TIMEOUT,
        };
        assert!(!format!("{up:?}").contains("super-secret"));
        // A configured URL renders as configured, userinfo included.
        let up = A2aUpstream {
            url: "https://agent:pw@x/a2a".into(),
            auth: A2aAuth::None,
            protocol_version: A2aProtocolVersion::V1_0,
            timeout: DEFAULT_UPSTREAM_TIMEOUT,
        };
        assert!(format!("{up:?}").contains("https://agent:pw@x/a2a"));
    }

    fn bridge_at(url: &str) -> HttpBridge {
        HttpBridge::new(A2aUpstream {
            url: url.into(),
            auth: A2aAuth::None,
            protocol_version: A2aProtocolVersion::V1_0,
            timeout: DEFAULT_UPSTREAM_TIMEOUT,
        })
    }

    fn card_candidates(url: &str) -> Vec<String> {
        bridge_at(url)
            .agent_card_urls()
            .unwrap()
            .iter()
            .map(|u| u.as_str().to_string())
            .collect()
    }

    #[test]
    fn card_candidates_try_the_registered_path_before_the_origin() {
        // #913: `set_path` used to replace the path outright, so a path-hosted
        // agent was asked for a card URI it never publishes. The prefix now
        // survives, and the origin URI stays as the fallback so agents
        // registered under the old behaviour keep resolving.
        assert_eq!(
            card_candidates("https://agents.example.com/v3/a2a/serve/abc"),
            vec![
                "https://agents.example.com/v3/a2a/serve/abc/.well-known/agent-card.json",
                "https://agents.example.com/.well-known/agent-card.json",
                "https://agents.example.com/v3/a2a/serve/abc/.well-known/agent.json",
                "https://agents.example.com/.well-known/agent.json",
            ]
        );
    }

    #[test]
    fn card_candidates_collapse_when_the_agent_owns_the_origin() {
        // The two bases coincide here, so the relative candidate would be a
        // byte-identical second request. A trailing slash is the same case.
        let expected = vec![
            "https://agents.example.com/.well-known/agent-card.json",
            "https://agents.example.com/.well-known/agent.json",
        ];
        assert_eq!(card_candidates("https://agents.example.com"), expected);
        assert_eq!(card_candidates("https://agents.example.com/"), expected);
    }

    #[test]
    fn card_candidates_drop_the_query_and_keep_the_port() {
        assert_eq!(
            card_candidates("http://127.0.0.1:8080/a2a?tenant=acme"),
            vec![
                "http://127.0.0.1:8080/a2a/.well-known/agent-card.json",
                "http://127.0.0.1:8080/.well-known/agent-card.json",
                "http://127.0.0.1:8080/a2a/.well-known/agent.json",
                "http://127.0.0.1:8080/.well-known/agent.json",
            ]
        );
    }

    #[test]
    fn sse_lines_yield_only_data_payloads() {
        let event = |line: &str| parse_sse_frame(line.as_bytes()).unwrap();

        assert_eq!(
            event("data: {\"jsonrpc\":\"2.0\",\"id\":1}\n").unwrap()["id"],
            1
        );
        // No space after the colon is equally valid SSE.
        assert_eq!(event("data:{\"id\":2}\n").unwrap()["id"], 2);
        assert_eq!(event("data: {\"id\":3}\r\n").unwrap()["id"], 3);

        // Framing the gateway has no use for.
        assert!(event("event: task-update\n").is_none());
        assert!(event(": keep-alive comment\n").is_none());
        assert!(event("id: 42\n").is_none());
        assert!(event("retry: 1000\n").is_none());
        assert!(event("\n").is_none());
        assert!(event("data:\n").is_none());
    }

    #[test]
    fn sse_frame_joins_data_fields_before_parsing() {
        for newline in ["\n", "\r\n", "\r"] {
            let frame = [
                "data: {\"jsonrpc\":\"2.0\",",
                ": keep-alive",
                "event: status-update",
                "data",
                "data:\"result\":{\"final\":true}}",
                "",
                "",
            ]
            .join(newline);
            assert_eq!(
                parse_sse_frame(frame.as_bytes()).unwrap().unwrap(),
                serde_json::json!({"jsonrpc": "2.0", "result": {"final": true}})
            );
        }
        // Joining without the required newline would silently turn invalid
        // JSON into a different, valid string.
        assert!(parse_sse_frame(b"data: {\"text\":\"hel\ndata: lo\"}\n\n").is_err());
    }

    #[test]
    fn a_data_line_that_is_not_json_is_an_error_not_a_skip() {
        // Silently dropping it would let a truncated task read as a complete
        // one, which is worse than failing the stream.
        let err = parse_sse_frame(b"data: not-json\n").unwrap_err();
        assert!(
            matches!(err, A2aError::Request(ref m) if m.to_string().contains("malformed JSON-RPC event")),
            "got {err:?}"
        );
        assert!(parse_sse_frame(b"data: \xff\xfe\n").is_err());
    }

    #[test]
    fn upstream_carries_the_pinned_protocol_version() {
        let mut pinned_03 = agent("none");
        pinned_03.protocol_version = A2aProtocolVersion::V0_3;
        assert_eq!(
            upstream_from_a2a_agent(&pinned_03).protocol_version,
            A2aProtocolVersion::V0_3
        );
        assert_eq!(A2aProtocolVersion::V1_0.as_wire_str(), "1.0");
        assert_eq!(A2aProtocolVersion::V0_3.as_wire_str(), "0.3");
    }

    #[test]
    fn agent_card_round_trips_unknown_fields() {
        let card: AgentCard = serde_json::from_str(
            r#"{"name":"Contract Reviewer","url":"https://x/a2a","version":"2.1.0","skills":[{"id":"s1"}]}"#,
        )
        .unwrap();
        assert_eq!(card.name, "Contract Reviewer");
        let back = serde_json::to_value(&card).unwrap();
        assert_eq!(back["version"], "2.1.0");
        assert_eq!(back["skills"][0]["id"], "s1");
    }

    #[test]
    fn a_cleartext_warning_keeps_the_endpoint_with_query_credentials_masked() {
        let mut upstream = agent("bearer");
        upstream.url = "http://example.invalid/a2a?access_token=dummy-secret&revision=1".into();
        #[derive(Clone, Default)]
        struct Buf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let writer = buf.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || warn_cleartext_credential(&upstream));
        let logged = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(
            logged.contains("http://example.invalid/a2a?access_token=REDACTED&revision=1"),
            "{logged}"
        );
        assert!(!logged.contains("dummy-secret"), "{logged}");
    }

    #[test]
    fn a_transport_diagnostic_retains_the_redacted_endpoint_and_cause() {
        let error = reqwest::Client::new()
            .get("invalid-url")
            .build()
            .unwrap_err()
            .with_url(
                reqwest::Url::parse("https://example.invalid/agent?key=dummy-secret&revision=1")
                    .unwrap(),
            );
        let error = connect_error(error);
        let public = error.client_message();
        assert_eq!(public, "upstream A2A request could not be built");
        assert_eq!(error.to_string(), public);
        let detail = error.diagnostic_message();
        assert!(detail.starts_with(public.as_ref()), "{detail}");
        assert!(
            detail.contains("https://example.invalid/agent?key=REDACTED&revision=1"),
            "{detail}"
        );
        assert!(detail.contains("relative URL without a base"), "{detail}");
        assert!(!detail.contains("dummy-secret"), "{detail}");
    }

    #[test]
    fn malformed_agent_data_keeps_the_decode_reason_without_the_value() {
        let serde_error =
            serde_json::from_str::<AgentCard>(r#"{"name":314159265358979}"#).unwrap_err();
        assert!(serde_error.to_string().contains("314159265358979"));
        let error = decode_error("malformed agent card", serde_error);
        assert_eq!(
            error.client_message(),
            "upstream A2A request failed: malformed agent card"
        );
        let detail = error.diagnostic_message();
        assert!(
            detail.starts_with(
                "upstream A2A request failed: malformed agent card: Data at line 1 column "
            ),
            "{detail}"
        );
        assert!(!detail.contains("314159265358979"), "{detail}");
    }

    #[tokio::test]
    async fn a_transport_failure_carries_a_safe_cause_and_a_detailed_diagnostic() {
        let bridge = bridge_at("http://127.0.0.1:1/a2a");
        let err = bridge
            .send("{}".to_string())
            .await
            .expect_err("nothing listens");
        assert_eq!(
            err.to_string(),
            "failed to connect to upstream A2A agent: connection refused"
        );
        assert!(
            err.diagnostic_message().contains("error sending request"),
            "{err:?}"
        );
        assert!(
            err.diagnostic_message()
                .to_lowercase()
                .contains("connection refused"),
            "{err:?}"
        );
    }

    /// Answers one request with a `200` whose body stops short of its length.
    async fn cut_short_url(path: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = sock.read(&mut request).await;
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\nshort")
                .await
                .unwrap();
        });
        format!("http://{addr}{path}")
    }

    #[tokio::test]
    async fn a_failed_body_read_carries_a_safe_cause_and_a_detailed_diagnostic() {
        let bridge = bridge_at(&cut_short_url("/a2a").await);
        let err = bridge
            .send("{}".to_string())
            .await
            .expect_err("the body is cut short");
        assert!(
            err.to_string()
                .starts_with("failed to read upstream A2A response"),
            "{err}"
        );
        assert!(err.diagnostic_message().contains("end of file"), "{err:?}");
    }
}
