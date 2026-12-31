//! Entry-level URL rewriting (`proxy.url_rewrites`).
//!
//! Applied to every proxy-listener request **before** route matching (the
//! admin and metrics listeners never see this layer): the first rule whose
//! host condition and `match` regex match rewrites it — once, no cascading —
//! and the request then flows through the normal endpoint (auth, ACL, quota,
//! metrics labelling) as if the client had sent the rewritten path. A miss
//! leaves the request untouched.
//!
//! Replacement substitutes the **matched portion** of the path, with
//! `$1`/`${name}` expanding capture groups; the query string is preserved as
//! sent. Patterns are matched against the **raw, percent-encoded** request
//! path — no decoding, no normalization — unlike gateways that match a
//! decoded `$uri`. Rules were validated at config load (`Config::validate`:
//! regex syntax, template group references, forbidden template characters),
//! so compiling them here cannot fail on operator input.

use std::borrow::Cow;
use std::sync::Arc;

use axum::extract::Request;
use axum::http;
use regex::Regex;

use aisix_core::UrlRewriteRule;

use crate::state::ProxyState;

/// One boot-compiled rewrite rule.
pub struct CompiledRewrite {
    name: Option<String>,
    hosts: Option<Vec<String>>,
    pattern: Regex,
    replacement: String,
}

impl CompiledRewrite {
    /// The rewritten path, or `None` when the rule does not match.
    fn apply(&self, path: &str) -> Option<String> {
        match self.pattern.replace(path, self.replacement.as_str()) {
            // `replace` hands the haystack back untouched on a miss.
            Cow::Borrowed(_) => None,
            Cow::Owned(rewritten) => Some(rewritten),
        }
    }

    fn label(&self) -> &str {
        self.name.as_deref().unwrap_or("<unnamed>")
    }
}

/// Compile the configured rules in declaration order.
///
/// Invariant: every pattern was syntax-checked by `Config::validate` at
/// load, so a panic here means a caller constructed a `ProxyConfig` with an
/// unvalidated pattern.
pub fn compile(rules: &[UrlRewriteRule]) -> Arc<[CompiledRewrite]> {
    rules
        .iter()
        .map(|rule| CompiledRewrite {
            name: rule.name.clone(),
            hosts: rule.hosts.clone(),
            pattern: Regex::new(&rule.pattern)
                .expect("proxy.url_rewrites pattern is validated at config load"),
            replacement: rule.replacement.clone(),
        })
        .collect()
}

/// Apply the first matching rewrite rule to the request path.
pub fn rewrite_request_uri(state: &ProxyState, request: &mut Request) {
    let host = crate::host::inbound_host(request);
    let fired = state.url_rewrites.iter().find_map(|rule| {
        if let Some(hosts) = &rule.hosts {
            if !host
                .as_deref()
                .is_some_and(|host| aisix_core::host::matches(hosts, host))
            {
                return None;
            }
        }
        let path = request.uri().path();
        rule.apply(path).map(|to| (rule, path.to_owned(), to))
    });
    if let Some((rule, from, to)) = fired {
        match with_path(request.uri(), &to) {
            Ok(uri) => {
                tracing::debug!(rule = rule.label(), %from, %to, "url rewrite applied");
                *request.uri_mut() = uri;
            }
            Err(error) => {
                // A template can assemble an invalid path out of matched
                // input (e.g. an empty string). Serving the original path is
                // the conservative outcome: the request 404s the same way it
                // would have without the layer, and the warn names the rule.
                tracing::warn!(
                    rule = rule.label(),
                    %from,
                    rewritten = %to,
                    %error,
                    "url rewrite produced an invalid path; leaving the request unrewritten"
                );
            }
        }
    }
}

/// `uri` with its path replaced by `new_path`, query preserved. A rule that
/// strips a prefix up to its slash (`^/gw/` to nothing) leaves a path without
/// the leading one, which no route would match.
fn with_path(uri: &http::Uri, new_path: &str) -> Result<http::Uri, http::Error> {
    let slash = if new_path.starts_with('/') { "" } else { "/" };
    let path_and_query = match uri.query() {
        Some(query) => format!("{slash}{new_path}?{query}"),
        None => format!("{slash}{new_path}"),
    };
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = Some(path_and_query.parse()?);
    Ok(http::Uri::from_parts(parts)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(pattern: &str, replacement: &str) -> UrlRewriteRule {
        UrlRewriteRule {
            name: None,
            hosts: None,
            pattern: pattern.to_string(),
            replacement: replacement.to_string(),
        }
    }

    #[test]
    fn apply_substitutes_capture_groups() {
        let compiled = compile(&[rule("^/mcp-servers/([^/]+)/mcp$", "/mcp/$1")]);
        assert_eq!(
            compiled[0].apply("/mcp-servers/github/mcp").as_deref(),
            Some("/mcp/github")
        );
        assert_eq!(compiled[0].apply("/mcp-servers/github/sse"), None);
        assert_eq!(compiled[0].apply("/v1/chat/completions"), None);
    }

    #[test]
    fn apply_replaces_only_the_matched_portion() {
        // Unanchored pattern: the unmatched prefix survives, mirroring the
        // replace-matched-portion semantics of mainstream gateways.
        let compiled = compile(&[rule("/legacy$", "/current")]);
        assert_eq!(
            compiled[0].apply("/api/legacy").as_deref(),
            Some("/api/current")
        );
    }

    #[test]
    fn apply_supports_named_groups_and_braced_references() {
        let compiled = compile(&[rule(
            "^/gw/(?P<server>[^/]+)/v(\\d+)$",
            "/mcp/${server}-v${2}",
        )]);
        assert_eq!(
            compiled[0].apply("/gw/github/v2").as_deref(),
            Some("/mcp/github-v2")
        );
    }

    #[test]
    fn with_path_preserves_the_query_string() {
        let uri: http::Uri = "http://gw.example/mcp-servers/github/mcp?probe=1"
            .parse()
            .unwrap();
        let rewritten = with_path(&uri, "/mcp/github").unwrap();
        assert_eq!(rewritten.path(), "/mcp/github");
        assert_eq!(rewritten.query(), Some("probe=1"));
        assert_eq!(rewritten.host(), Some("gw.example"));
    }

    #[tokio::test]
    async fn a_rule_that_strips_a_prefix_with_its_slash_still_routes() {
        let router = router_with_rules(vec![rule("^/gw/", "")]);
        assert_eq!(get(router, "/gw/livez").await, 200);
    }

    #[test]
    fn with_path_rejects_an_invalid_path() {
        let uri: http::Uri = "/x".parse().unwrap();
        // A template can assemble characters that are invalid in a request
        // path; the middleware then keeps the original URI (warn + no-op).
        assert!(with_path(&uri, "/a b").is_err());
    }

    fn router_with_rules(rules: Vec<UrlRewriteRule>) -> axum::Router {
        use aisix_core::snapshot::SnapshotHandle;
        let cfg = aisix_core::ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 0,
            tls: None,
            listeners: Vec::new(),
            real_ip: Default::default(),
            request_id: Default::default(),
            workers: None,
            max_connections_per_worker: 2048,
            url_rewrites: rules,
            expose_debug_headers: false,
        };
        let state = ProxyState::new(
            SnapshotHandle::new(aisix_core::AisixSnapshot::new()),
            Arc::new(aisix_gateway::Hub::new()),
            &cfg,
        )
        .without_cache();
        crate::build_router(state)
    }

    async fn get(router: axum::Router, path: &str) -> axum::http::StatusCode {
        use tower::ServiceExt;
        let request = axum::http::Request::get(path)
            .body(axum::body::Body::empty())
            .unwrap();
        router.oneshot(request).await.unwrap().status()
    }

    #[tokio::test]
    async fn router_serves_a_rewritten_legacy_path_and_first_rule_wins() {
        // Two rules match the legacy path; the first rewrites onto a real
        // endpoint, the second onto a 404. Declaration order must win.
        let router = router_with_rules(vec![
            rule("^/legacy/health$", "/livez"),
            rule("^/legacy/health$", "/nonexistent"),
        ]);
        assert_eq!(get(router.clone(), "/legacy/health").await, 200);
        // A miss flows through unrewritten.
        assert_eq!(get(router.clone(), "/legacy/other").await, 404);
        // The canonical path keeps working alongside the legacy one.
        assert_eq!(get(router, "/livez").await, 200);
    }

    /// Every answer passes the layers around the router and around its routes,
    /// one that no handler gave included, and with the path rewritten first.
    #[tokio::test]
    async fn every_answer_carries_the_headers_of_every_layer() {
        use tower::ServiceExt;

        let router = router_with_rules(vec![rule("^/old/(.*)$", "/$1")]);
        for prefix in ["", "/old"] {
            for (method, path, expected, allow) in [
                ("GET", "/livez", 200, None),
                ("GET", "/no/such/path", 404, None),
                ("GET", "/v1/chat/completions", 405, Some("POST")),
                ("POST", "/v1/chat/completions", 401, None),
            ] {
                let request = Request::builder()
                    .method(method)
                    .uri(format!("{prefix}{path}"))
                    .body(axum::body::Body::empty())
                    .unwrap();
                let response = router.clone().oneshot(request).await.unwrap();
                let header = |name| response.headers().get(name).map(|v| v.to_str().unwrap());
                let case = format!("{method} {prefix}{path}");
                assert_eq!(response.status(), expected, "{case}");
                assert_eq!(header("allow"), allow, "{case}");
                assert_eq!(
                    header("x-aisix-request-id").map(str::len),
                    Some(36),
                    "{case}"
                );
                assert!(
                    header("server").is_some_and(|v| v.starts_with("AISIX/")),
                    "{case}"
                );
            }
        }
    }

    /// The answer to HEAD has its `content-length` in front of the request id
    /// with rewrites and behind it without them, as it always had.
    #[tokio::test]
    async fn an_answer_to_head_keeps_the_order_of_its_headers() {
        use tower::ServiceExt;

        let (length, id) = ("content-length", "x-aisix-request-id");
        for (rules, expected) in [
            (vec![], [id, length]),
            (vec![rule("^/old/", "/")], [length, id]),
        ] {
            let request = Request::head("/livez")
                .body(axum::body::Body::empty())
                .unwrap();
            let response = router_with_rules(rules).oneshot(request).await.unwrap();
            let names: Vec<_> = response
                .headers()
                .keys()
                .map(|name| name.as_str())
                .filter(|name| [length, id].contains(name))
                .collect();
            assert_eq!(names, expected);
        }
    }

    #[tokio::test]
    async fn host_scoping_uses_inbound_authority_and_first_complete_match_once() {
        use tower::ServiceExt;

        let mut scoped = rule("^/legacy/health$", "/livez");
        scoped.hosts = Some(vec!["GW.Example.com".into(), "*.tenant.example.com".into()]);
        let router = router_with_rules(vec![
            scoped,
            rule("^/legacy/health$", "/nonexistent"),
            rule("^/livez$", "/must-not-cascade"),
        ]);
        for (uri, host, forwarded, expected) in [
            ("/legacy/health", Some("gW.example.COM:8443"), None, 200),
            ("/legacy/health", Some("one.tenant.example.com"), None, 200),
            ("/legacy/health", Some("tenant.example.com"), None, 404),
            (
                "/legacy/health",
                Some("two.one.tenant.example.com"),
                None,
                404,
            ),
            (
                "/legacy/health",
                Some("other.example.com"),
                Some("gw.example.com"),
                404,
            ),
            ("/legacy/health", None, Some("gw.example.com"), 404),
            ("http://gw.example.com:8080/legacy/health", None, None, 200),
            (
                "http://gw.example.com/legacy/health",
                Some("other.example.com"),
                None,
                200,
            ),
            (
                "http://other.example.com/legacy/health",
                Some("gw.example.com"),
                None,
                404,
            ),
            ("/legacy/other", Some("gw.example.com"), None, 404),
        ] {
            let mut req = http::Request::get(uri);
            if let Some(host) = host {
                req = req.header(http::header::HOST, host);
            }
            if let Some(forwarded) = forwarded {
                req = req.header("x-forwarded-host", forwarded);
            }
            let response = router
                .clone()
                .oneshot(req.body(axum::body::Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "uri={uri} host={host:?}");
        }
    }

    #[tokio::test]
    async fn router_without_rules_is_untouched() {
        let router = router_with_rules(Vec::new());
        assert_eq!(get(router.clone(), "/livez").await, 200);
        assert_eq!(get(router, "/legacy/health").await, 404);
    }

    #[tokio::test]
    async fn runtime_invalid_rewrite_leaves_the_request_unrewritten() {
        // Bypasses Config::validate on purpose (ProxyState::new takes the
        // config directly): a template that assembles an invalid path must
        // warn and serve the ORIGINAL path — here /livez still routes.
        let router = router_with_rules(vec![rule("^/livez$", "/livez x")]);
        assert_eq!(get(router, "/livez").await, 200);
    }

    #[tokio::test]
    async fn router_matches_the_raw_percent_encoded_path() {
        // No decoding, no normalization: an encoded variant of a matching
        // path does not match and passes through to a 404.
        let router = router_with_rules(vec![rule("^/legacy/health$", "/livez")]);
        assert_eq!(get(router.clone(), "/legacy/health").await, 200);
        assert_eq!(get(router.clone(), "/legacy%2Fhealth").await, 404);
        assert_eq!(get(router, "/legac%79/health").await, 404);
    }

    #[test]
    fn apply_replaces_only_the_first_occurrence() {
        let compiled = compile(&[rule("/legacy", "/cur")]);
        assert_eq!(
            compiled[0].apply("/legacy/legacy").as_deref(),
            Some("/cur/legacy")
        );
    }
}
