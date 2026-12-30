//! Downstream client attribution for usage logs (#492).
//!
//! Resolves the real client IP and exposes it with the inbound `User-Agent`
//! attribution via the [`ClientContext`] extractor.
//!
//! IP resolution mirrors nginx `set_real_ip_from` + `real_ip_recursive`:
//! the immediate TCP peer is the client unless it's a configured trusted
//! proxy, in which case the configured forwarded header (default
//! `x-forwarded-for`) is walked from the right to find the originating
//! address. With no
//! trusted proxies configured (the default) the peer is always logged.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use aisix_core::config::RealIpConfig;
use axum::extract::{ConnectInfo, FromRef, FromRequestParts};
use axum::http::request::Parts;
use axum::http::HeaderMap;
use ipnet::IpNet;

use crate::state::ProxyState;

/// Pre-parsed `proxy.real_ip` config carried on [`ProxyState`] so the
/// per-request extractor doesn't re-parse CIDRs on the hot path.
#[derive(Debug, Clone, Default)]
pub struct ResolvedRealIp {
    pub trusted: Vec<IpNet>,
    pub recursive: bool,
    pub header: String,
}

impl ResolvedRealIp {
    /// Build from validated config. CIDRs are already validated at config
    /// load (`Config::validate`); a malformed entry here degrades to
    /// "trust nothing" rather than panicking on the request path.
    pub fn from_config(cfg: &RealIpConfig) -> Self {
        Self {
            trusted: cfg.parse_trusted().unwrap_or_default(),
            recursive: cfg.recursive,
            header: cfg.header.clone(),
        }
    }
}

/// nginx `set_real_ip_from` + `real_ip_recursive` equivalent.
///
/// - `peer`      – TCP peer address (from `ConnectInfo`).
/// - `forwarded` – the forwarded header's hops, left-to-right as received
///   ([`forwarded_hops`]); `None` for one that is not an address.
/// - `trusted`   – pre-parsed trusted-proxy CIDRs.
/// - `recursive` – nginx `real_ip_recursive` on/off.
///
/// The walk goes from the right and ends at the first hop that is not an
/// address: whatever is left of it was not written by a proxy this gateway
/// can vouch for, so the last address accepted before it stands (the peer
/// when there is none).
///
/// The address returned is canonical: an IPv4 address in its IPv4-mapped
/// IPv6 form is the IPv4 address, so an IPv4 CIDR matches it.
pub fn resolve_client_ip(
    peer: IpAddr,
    forwarded: &[Option<IpAddr>],
    trusted: &[IpNet],
    recursive: bool,
) -> IpAddr {
    let is_trusted = |ip: &IpAddr| trusted.iter().any(|n| n.contains(ip));
    let mut client = peer.to_canonical();
    // nginx only rewrites $remote_addr when the connection itself comes
    // from a trusted proxy. An untrusted peer IS the client.
    for hop in forwarded.iter().rev() {
        if !is_trusted(&client) {
            break;
        }
        let Some(ip) = hop else { break };
        client = ip.to_canonical();
        if !recursive {
            break;
        }
    }
    client
}

/// The configured forwarded header as a left-to-right list of hops.
/// Concatenates every header field instance (a client may send several)
/// in received order, splits the raw bytes on `,`, trims whitespace, strips
/// an optional `:port` (or `[v6]:port`) suffix, and skips empty tokens. A
/// token that is not an address is `None`. Using `get_all` (not `get`) so a
/// spoofed extra `x-forwarded-for` field can't hide entries from the
/// trusted-proxy walk, and bytes (not `to_str`) so a byte outside ASCII
/// spoils only its own token.
fn forwarded_hops(headers: &axum::http::HeaderMap, header: &str) -> Vec<Option<IpAddr>> {
    headers
        .get_all(header)
        .iter()
        .flat_map(|raw| raw.as_bytes().split(|b| *b == b','))
        .map(<[u8]>::trim_ascii)
        .filter(|tok| !tok.is_empty())
        .map(|tok| {
            std::str::from_utf8(tok)
                .ok()
                .and_then(parse_forwarded_token)
        })
        .collect()
}

fn parse_forwarded_token(tok: &str) -> Option<IpAddr> {
    // Bracketed IPv6, optionally with a port: `[::1]` or `[::1]:443`.
    if let Some(rest) = tok.strip_prefix('[') {
        let inner = rest.split(']').next().unwrap_or("");
        return inner.parse().ok();
    }
    // Bare address first; fall back to stripping a single `:port` (IPv4
    // or hostname:port form). A bare IPv6 contains multiple colons and
    // parses directly, so only strip when there's exactly one colon.
    if let Ok(ip) = tok.parse::<IpAddr>() {
        return Some(ip);
    }
    if tok.matches(':').count() == 1 {
        if let Some((host, _port)) = tok.rsplit_once(':') {
            return host.parse().ok();
        }
    }
    None
}

/// Header carrying request-scoped routing tags for tag/metadata-conditional
/// routing (comma-separated). Read out-of-band from the request headers so the
/// tags never reach the upstream request body.
pub const ROUTING_TAGS_HEADER: &str = "x-aisix-routing-tags";

/// The sanitised inbound header and its classification, shared by the request
/// scope and any handler that carries the values beyond that scope.
#[derive(Debug)]
pub(crate) struct InboundUserAgent {
    pub(crate) value: String,
    pub(crate) client_type: String,
}

impl InboundUserAgent {
    pub(crate) fn from_headers(
        headers: &HeaderMap,
        classifier: &aisix_obs::ClientTypeClassifier,
    ) -> Self {
        let value = headers
            .get(axum::http::header::USER_AGENT)
            .map(|v| String::from_utf8_lossy(v.as_bytes()))
            .map(|s| crate::chat::sanitize_tag(s.into_owned()))
            .unwrap_or_default();
        let client_type = classifier.classify(&value).to_owned();
        Self { value, client_type }
    }
}

impl Default for InboundUserAgent {
    fn default() -> Self {
        Self {
            value: String::new(),
            client_type: "unknown".into(),
        }
    }
}

/// Per-request client attribution. Resolved once via the extractor and
/// threaded into the usage event by each handler's emit fn.
#[derive(Debug, Clone, Default)]
pub struct ClientContext {
    pub(crate) endpoint: &'static str,
    pub source_ip: String,
    pub(crate) user_agent: Arc<InboundUserAgent>,
    /// Routing tags from [`ROUTING_TAGS_HEADER`], used to select among a
    /// routing model's tagged targets. Empty when the header is absent.
    pub routing_tags: Vec<String>,
    /// Per-request correlation id, resolved from the [`RequestId`] the
    /// `ensure_request_id` middleware stamped into the request extensions.
    /// Handlers use it for both the usage event and the response header, so
    /// the two always match. Falls back to a fresh id when the middleware
    /// isn't in the chain (e.g. a handler unit test with a bare router).
    pub request_id: String,
    /// The request's inbound headers, kept so dispatch can honour a
    /// ProviderKey's `request.forward_client_headers` allowlist
    /// (AISIX-Cloud#1167). Held behind an `Arc` because every dispatch
    /// path clones the context; nothing here is forwarded unless an
    /// operator names the header.
    pub headers: Arc<HeaderMap>,
    /// The authenticated caller, for `${request.api_key.*}` header
    /// templates (AISIX-Cloud#1112). Read from the request extension the
    /// [`crate::auth::AuthenticatedKey`] extractor publishes, so it is
    /// filled only when that extractor ran first — which every handler
    /// arranges by declaring `auth` before `client`. Default (empty) on
    /// the unauthenticated paths; those resolve no `api_key` variable.
    pub caller: aisix_gateway::CallerIdentity,
    /// The verified JWT identity behind the request, for usage
    /// attribution (AISIX-Cloud#564). Published by the same auth
    /// extractor; `None` when the request authenticated with the key's
    /// plaintext.
    pub jwt: Option<Arc<crate::auth::JwtIdentity>>,
    /// The request's trace identity (AISIX-Cloud#1279), minted by
    /// `ensure_request_id` beside the [`RequestId`]. Handlers thread it
    /// into their attempt telemetry and usage-event emission so every
    /// exported span of the request shares one trace. `None` only when
    /// the middleware isn't in the chain (a handler unit test with a
    /// bare router) — emission then falls back to the legacy flat span.
    pub trace: Option<Arc<aisix_obs::RequestTraceBundle>>,
    /// The operator-selected request headers every usage event of this
    /// request records ([`capture_request_headers`]).
    pub request_headers: BTreeMap<String, String>,
    /// The inbound body's byte count, read at dispatch time (the handler
    /// has the whole body by then). `None` outside the body-limit layer.
    pub(crate) inbound_body: Option<crate::request_body_account::InboundBody>,
    /// The bytes of the request, when nothing needs its content. What the
    /// handlers have of it is only an outline then.
    pub(crate) raw: Option<Arc<aisix_gateway::raw_request::RawRequest>>,
}

impl ClientContext {
    pub(crate) fn client_type(&self) -> &str {
        &self.user_agent.client_type
    }
}

/// The values of the request headers any enabled exporter of this snapshot
/// lists in its `request_headers`, for `UsageEvent::request_headers`.
///
/// Every emitter takes the map from here — through [`ClientContext`], or
/// directly on `/mcp` and `/a2a`, which build none — so all events of one
/// request carry the same values; each exporter then keeps only its own
/// names (`OtlpHttpFanOut::fan_out`). Value rules:
/// [`aisix_gateway::capture_header_values`]. Reading a header here never
/// changes what is forwarded upstream.
pub(crate) fn capture_request_headers(
    headers: &HeaderMap,
    snap: &aisix_core::AisixSnapshot,
) -> BTreeMap<String, String> {
    let names = exported_header_names(snap, false);
    if names.is_empty() {
        return BTreeMap::new();
    }
    aisix_gateway::capture_header_values(headers, &names)
}

/// The union of one header list across the snapshot's enabled exporters
/// (`response` picks `upstream_response_headers`), keeping only names the
/// write path admits: a lowercase token, never a credential slot, and never
/// `set-cookie` on the response side. A stored row may predate a tightening
/// of those rules, and it still loads (the read schema leaves them out), so
/// this is where they hold.
///
/// `sec-websocket-protocol` is left out here alone: the write path admits it,
/// but a browser opening `/v1/realtime` sends its API key in it.
pub(crate) fn exported_header_names(
    snap: &aisix_core::AisixSnapshot,
    response: bool,
) -> Vec<String> {
    let admitted = |name: &&String| {
        !name.is_empty()
            && name.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b"!#$%&'*+.^_`|~-".contains(&b)
            })
            && !aisix_core::forwarded_headers::CREDENTIAL_SLOT_HEADERS.contains(&name.as_str())
            && name.as_str() != aisix_core::forwarded_headers::GATEWAY_CREDENTIAL_HEADER
            && name.as_str() != "sec-websocket-protocol"
            && (!response || name.as_str() != "set-cookie")
    };
    let mut names: Vec<String> = snap
        .observability_exporters
        .rows()
        .iter()
        .filter(|e| e.value.enabled)
        .flat_map(|e| {
            if response {
                e.value.upstream_response_headers.iter()
            } else {
                e.value.request_headers.iter()
            }
        })
        .filter(admitted)
        .cloned()
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Resolve the caller's address from the peer plus the trusted-proxy
/// configuration. Shared with the auth extractor, which needs it before
/// `ClientContext` runs so a rejected credential can still name its source.
/// Empty when the request carries no `ConnectInfo` (oneshot tests).
pub(crate) fn source_ip_from_parts(parts: &Parts, cfg: &ResolvedRealIp) -> String {
    parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .map(|peer| {
            let forwarded = forwarded_hops(&parts.headers, &cfg.header);
            resolve_client_ip(peer, &forwarded, &cfg.trusted, cfg.recursive).to_string()
        })
        .unwrap_or_default()
}

/// Where a request came from, as its usage event records it, for the routes
/// that build no [`ClientContext`] (`/mcp`, `/a2a`).
#[derive(Debug, Clone, Default)]
pub(crate) struct ClientOrigin {
    pub(crate) source_ip: String,
    pub(crate) user_agent: String,
    /// See [`capture_request_headers`].
    pub(crate) request_headers: BTreeMap<String, String>,
}

impl ClientOrigin {
    pub(crate) fn of(
        parts: &Parts,
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
    ) -> Self {
        Self {
            source_ip: source_ip_from_parts(parts, &state.real_ip),
            user_agent: crate::attribution::user_agent()
                .map(|ua| ua.value.clone())
                .unwrap_or_default(),
            request_headers: capture_request_headers(&parts.headers, snapshot),
        }
    }
}

#[axum::async_trait]
impl<S> FromRequestParts<S> for ClientContext
where
    S: Send + Sync,
    ProxyState: FromRef<S>,
{
    // Never reject: a missing peer / User-Agent degrades to empty rather
    // than failing the request (matches the wire's omit-when-empty
    // semantics and keeps oneshot tests without ConnectInfo green).
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        let proxy_state = ProxyState::from_ref(state);
        let cfg = &proxy_state.real_ip;

        let source_ip = source_ip_from_parts(parts, cfg);

        let user_agent = crate::attribution::user_agent().unwrap_or_else(|| {
            Arc::new(InboundUserAgent::from_headers(
                &parts.headers,
                &proxy_state.client_classifier,
            ))
        });

        let routing_tags = parts
            .headers
            .get_all(ROUTING_TAGS_HEADER)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(parse_routing_tags)
            .collect();

        let request_id = parts
            .extensions
            .get::<crate::request_id::RequestId>()
            .map(|r| r.0.clone())
            .unwrap_or_else(crate::request_id::new_request_id);

        let api_key = parts
            .extensions
            .get::<Arc<aisix_core::ResourceEntry<aisix_core::ApiKey>>>();

        let ctx = ClientContext {
            endpoint: crate::normalize_endpoint_label(parts.uri.path()),
            source_ip,
            user_agent,
            routing_tags,
            request_id,
            headers: Arc::new(parts.headers.clone()),
            caller: api_key
                .map(|e| {
                    let owner = parts.extensions.get::<aisix_core::KeyOwnerNames>();
                    let tags = parts
                        .extensions
                        .get::<crate::auth::EffectiveTags>()
                        .map(|t| std::sync::Arc::clone(&t.0))
                        .unwrap_or_default();
                    aisix_gateway::CallerIdentity::from_entry(
                        e,
                        owner.unwrap_or(&Default::default()),
                        tags,
                    )
                })
                .unwrap_or_default(),
            jwt: parts
                .extensions
                .get::<Arc<crate::auth::JwtIdentity>>()
                .cloned(),
            trace: parts
                .extensions
                .get::<Arc<aisix_obs::RequestTraceBundle>>()
                .cloned(),
            request_headers: capture_request_headers(&parts.headers, &proxy_state.snapshot.load()),
            raw: None,
            inbound_body: parts
                .extensions
                .get::<crate::request_body_account::InboundBody>()
                .cloned(),
        };
        // Hand the caller to the request's attribution cell as well
        // (AISIX-Cloud#1571). This extractor is the one place every
        // client-facing handler resolves who is calling, so it is also the
        // one place that can hand it to the cancel guard — which emits the
        // request's usage events when the handler future is dropped before
        // it can. The api_key id comes from the same extension the `caller`
        // above does, so the two cannot disagree.
        crate::attribution::note_client(&ctx, api_key.map(|e| e.id.as_str()).unwrap_or_default());
        Ok(ctx)
    }
}

/// Split a comma-separated routing-tags header into trimmed, non-empty tags.
fn parse_routing_tags(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Whether `source_ip` — as resolved by the real-ip chain above, never a
/// raw caller-supplied header — falls inside one of `cidrs`.
///
/// An unparseable source IP is OUT: callers gate access on this, so a
/// peer address the proxy could not resolve must not pass an allowlist.
/// An unparseable CIDR entry is skipped rather than opening the list.
/// An EMPTY list is also out — "allowlist everything" has to be spelled
/// by the caller (passthrough routes treat an unset list as
/// unrestricted; the MCP anonymous block requires a non-empty one), so
/// this primitive never has to guess which of the two an empty list means.
pub(crate) fn ip_in_cidrs(source_ip: &str, cidrs: &[String]) -> bool {
    let Ok(ip) = source_ip.parse::<std::net::IpAddr>() else {
        return false;
    };
    cidrs
        .iter()
        .filter_map(|range| aisix_core::models::parse_ip_range(range))
        .any(|net| net.contains(&ip))
}

#[cfg(test)]
mod tests {
    /// A stored exporter may name a header the write path refuses: a
    /// credential is never captured, an uppercase name is the header it names.
    #[test]
    fn exported_header_names_drop_credentials_and_ignore_case() {
        let snap = aisix_core::AisixSnapshot::new();
        let exporter: aisix_core::ObservabilityExporter =
            serde_json::from_value(serde_json::json!({
                "name": "x", "kind": "otlp_http", "endpoint": "https://x",
                "request_headers": ["x-sub-user", "authorization", "x-aisix-api-key", "X-Upper", "x-sub-user", "sec-websocket-protocol"],
                "upstream_response_headers": ["x-region", "set-cookie", "x-api-key"],
            }))
            .unwrap();
        snap.observability_exporters
            .insert(aisix_core::ResourceEntry::new("e1", exporter, 1));
        assert_eq!(
            exported_header_names(&snap, false),
            vec!["x-sub-user".to_string(), "x-upper".to_string()]
        );
        assert_eq!(
            exported_header_names(&snap, true),
            vec!["x-region".to_string()]
        );
    }

    #[test]
    fn cidr_match_is_closed_on_bad_input() {
        let cidrs = vec!["10.0.0.0/8".to_string(), "2001:db8::/32".to_string()];
        assert!(super::ip_in_cidrs("10.1.2.3", &cidrs));
        assert!(super::ip_in_cidrs("2001:db8::5", &cidrs));
        assert!(!super::ip_in_cidrs("192.0.2.1", &cidrs));
        // Unresolvable source, empty list, and a malformed entry all
        // fail closed rather than passing the allowlist.
        assert!(!super::ip_in_cidrs("", &cidrs));
        assert!(!super::ip_in_cidrs("not-an-ip", &cidrs));
        assert!(!super::ip_in_cidrs("10.1.2.3", &[]));
        assert!(!super::ip_in_cidrs("10.1.2.3", &["nonsense".to_string()]));
    }

    use super::*;

    fn nets(cidrs: &[&str]) -> Vec<IpNet> {
        cidrs.iter().map(|s| s.parse().unwrap()).collect()
    }
    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn parse_routing_tags_splits_trims_and_drops_empties() {
        assert_eq!(
            parse_routing_tags("eu, premium ,,us"),
            vec!["eu", "premium", "us"]
        );
        assert!(parse_routing_tags("").is_empty());
        assert!(parse_routing_tags("  ,  ").is_empty());
    }

    /// The client a request from `peer` with these `x-forwarded-for` lines
    /// resolves to, behind proxies in 10.0.0.0/8.
    fn client(peer: &str, lines: &[&[u8]], recursive: bool) -> String {
        let mut headers = HeaderMap::new();
        for line in lines {
            headers.append(
                "x-forwarded-for",
                axum::http::HeaderValue::from_bytes(line).unwrap(),
            );
        }
        let hops = forwarded_hops(&headers, "x-forwarded-for");
        resolve_client_ip(
            ip(peer),
            &hops,
            &nets(&["10.0.0.0/8", "::1/128"]),
            recursive,
        )
        .to_string()
    }

    #[test]
    fn the_walk_finds_the_client_behind_trusted_proxies() {
        // (peer, header lines, recursive answer, non-recursive answer)
        let cases: &[(&str, &[&[u8]], &str, &str)] = &[
            // An untrusted peer is the client whatever it sends.
            ("203.0.113.9", &[b"1.2.3.4"], "203.0.113.9", "203.0.113.9"),
            // No hops: the peer.
            ("10.0.0.1", &[], "10.0.0.1", "10.0.0.1"),
            ("10.0.0.1", &[b" , ,"], "10.0.0.1", "10.0.0.1"),
            (
                "10.0.0.1",
                &[b"203.0.113.7, 10.0.0.2, 10.0.0.3"],
                "203.0.113.7",
                "10.0.0.3",
            ),
            // Every hop trusted: the leftmost.
            ("10.0.0.1", &[b"10.0.0.9, 10.0.0.8"], "10.0.0.9", "10.0.0.8"),
            // Several header lines are one list, in received order.
            (
                "10.0.0.1",
                &[b"198.51.100.1", b"203.0.113.7, 10.0.0.2"],
                "203.0.113.7",
                "10.0.0.2",
            ),
            // Empty tokens are skipped.
            (
                "10.0.0.1",
                &[b"203.0.113.7,, 10.0.0.2 , "],
                "203.0.113.7",
                "10.0.0.2",
            ),
            // Ports and brackets.
            (
                "::1",
                &[b"[2001:db8::1]:443, 10.0.0.2:1234"],
                "2001:db8::1",
                "10.0.0.2",
            ),
        ];
        for (peer, lines, recursive, single) in cases {
            assert_eq!(client(peer, lines, true), *recursive, "{lines:?}");
            assert_eq!(client(peer, lines, false), *single, "{lines:?}");
        }
    }

    #[test]
    fn the_walk_stops_at_a_hop_that_is_not_an_address() {
        // What is left of it is never read.
        let line: &[u8] = b"198.51.100.1, unknown, 10.0.0.2";
        assert_eq!(client("10.0.0.1", &[line], true), "10.0.0.2");
        assert_eq!(client("10.0.0.1", &[line], false), "10.0.0.2");
        // Rightmost: the peer stands.
        let line: &[u8] = b"198.51.100.1, unknown";
        assert_eq!(client("10.0.0.1", &[line], true), "10.0.0.1");
        assert_eq!(client("10.0.0.1", &[line], false), "10.0.0.1");
    }

    #[test]
    fn a_non_ascii_byte_spoils_only_its_own_hop() {
        let line: &[u8] = b"caf\xe9, 203.0.113.7, 10.0.0.2";
        assert_eq!(client("10.0.0.1", &[line], true), "203.0.113.7");
        assert_eq!(client("10.0.0.1", &[line], false), "10.0.0.2");
    }

    #[test]
    fn a_mapped_ipv4_address_is_the_ipv4_address() {
        let line: &[u8] = b"::ffff:203.0.113.7, ::ffff:10.0.0.2";
        assert_eq!(client("::ffff:10.0.0.1", &[line], true), "203.0.113.7");
        assert_eq!(client("::ffff:10.0.0.1", &[line], false), "10.0.0.2");
        assert_eq!(client("::ffff:192.0.2.1", &[line], true), "192.0.2.1");
    }
}
