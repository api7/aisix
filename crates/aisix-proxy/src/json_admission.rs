//! Admission of JSON request bodies by the memory they take.
//!
//! What a JSON body takes once parsed depends on what it holds and not only on
//! its length: a list of small values takes many times what a text as long
//! does. So a route that parses one has it admitted first, through
//! [`AdmittedJson`] in place of `axum::Json`, or through [`admit`] where it
//! reads the body itself.
//!
//! One rule goes for every route and format: the memory is estimated from the
//! bytes alone ([`estimate`]) and taken out of what all requests together may
//! use ([`JsonMemory`]) until the request is over.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

use aisix_obs::memory;
use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request};
use axum::http::header::CONTENT_TYPE;
use axum::Json;
use serde::de::{DeserializeOwned, IgnoredAny};

use crate::error::{proxy_error_from_bytes_rejection, proxy_error_from_json_rejection, ProxyError};
use crate::state::ProxyState;

/// All requests together may use one part in this many of the memory limit.
/// The rest is for the responses, the gateway itself and what an estimate
/// misses.
const MEMORY_SHARE: u64 = 2;

/// A request estimated at no more than this, or than one part in
/// [`SMALL_SHARE`] of the memory limit where that is more, is small: it is
/// always admitted, and not counted. A coding agent's session that fills a
/// 200k-token context is estimated at about this much.
const SMALL_BYTES: u64 = 16 * 1024 * 1024;
const SMALL_SHARE: u64 = 64;

/// What a request that finds no room is told to wait. Nothing says when the
/// requests in its way will end, so it is short enough for a client's own
/// retries to look again a few times.
pub(crate) const RETRY_AFTER_SECS: u64 = 5;

/// The memory a request takes while it is parsed, converted and sent on: six
/// times its length, and a fixed amount for each object, array, item and
/// member. A string counts by its length alone, whatever is in it.
///
/// The amounts cover the copies a route holds at once, as measured by
/// `tests/request_body_memory.rs`. They depend on neither the route nor what
/// a field means. This is an estimate, no guarantee for every request.
pub fn estimate(body: &[u8]) -> u64 {
    let mut bytes = 6 * body.len() as u64;
    let mut rest = body;
    while let [byte, tail @ ..] = rest {
        rest = tail;
        bytes += match byte {
            b'{' => 3072,
            b'[' => 768,
            b',' => 384,
            b':' => 256,
            b'"' => {
                rest = after_string(tail);
                0
            }
            _ => 0,
        };
    }
    bytes
}

/// What follows the string that `rest` starts inside of.
fn after_string(mut rest: &[u8]) -> &[u8] {
    while let Some(at) = memchr::memchr2(b'"', b'\\', rest) {
        let ends = rest[at] == b'"';
        // A backslash goes together with what it escapes.
        rest = rest
            .get(at + if ends { 1 } else { 2 }..)
            .unwrap_or_default();
        if ends {
            return rest;
        }
    }
    &[]
}

/// The memory that the requests of this process use, by estimate: all but the
/// small ones, over all of its listeners and workers.
#[derive(Debug, Default)]
pub struct JsonMemory {
    used: AtomicU64,
    memory_limit: Option<u64>,
}

impl JsonMemory {
    /// For a process with this memory limit, whatever the one it runs under.
    pub fn of(memory_limit: u64) -> Self {
        Self {
            memory_limit: Some(memory_limit),
            ..Self::default()
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used.load(Relaxed)
    }

    /// Read when it is needed rather than kept: a limit can be changed in
    /// place. `None` when nothing tells it.
    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
            .or_else(memory::memory_limit_bytes)
            .or_else(memory::host_memory_bytes)
    }

    /// Take `needed_bytes` for a request, `None` when it need not be counted.
    pub(crate) fn take(
        self: &Arc<Self>,
        needed_bytes: u64,
    ) -> Result<Option<JsonCharge>, ProxyError> {
        if needed_bytes <= SMALL_BYTES {
            return Ok(None);
        }
        let Some(memory) = self.memory_limit() else {
            return Ok(None);
        };
        if needed_bytes <= memory / SMALL_SHARE {
            return Ok(None);
        }
        let limit_bytes = memory / MEMORY_SHARE;
        if needed_bytes > limit_bytes {
            return Err(ProxyError::RequestMemoryExceeded {
                needed_bytes,
                limit_bytes,
            });
        }
        self.used
            .fetch_update(Relaxed, Relaxed, |used| {
                Some(used + needed_bytes).filter(|used| *used <= limit_bytes)
            })
            .map_err(|used_bytes| ProxyError::RequestMemoryUnavailable {
                needed_bytes,
                used_bytes,
                limit_bytes,
            })?;
        Ok(Some(JsonCharge {
            memory: Arc::clone(self),
            bytes: needed_bytes,
        }))
    }
}

/// What one request takes of the [`JsonMemory`], until this is dropped.
#[derive(Debug)]
pub(crate) struct JsonCharge {
    memory: Arc<JsonMemory>,
    bytes: u64,
}

impl Drop for JsonCharge {
    fn drop(&mut self) {
        // The allocator would keep what the request freed for some seconds,
        // where the next request cannot count on it.
        memory::release_freed();
        self.memory.used.fetch_sub(self.bytes, Relaxed);
    }
}

/// Take the memory a request with this body needs until the request is over,
/// or refuse it: for good when it alone needs more than all may use, for now
/// when that much is not free.
///
/// Call it once the caller is authenticated, and before anything parses the
/// body. A body that another one is made from is admitted in its place.
pub(crate) fn admit(state: &ProxyState, body: &[u8]) -> Result<(), ProxyError> {
    crate::attribution::hold_json_charge(None);
    let charge = state.json_memory.take(estimate(body))?;
    crate::attribution::hold_json_charge(charge);
    Ok(())
}

/// `Bytes` for a route that parses its body itself. Goes after `auth` in a
/// handler's parameters, as extractors run in order.
pub(crate) struct AdmittedBytes(pub(crate) Bytes);

#[axum::async_trait]
impl FromRequest<ProxyState> for AdmittedBytes {
    type Rejection = ProxyError;

    async fn from_request(request: Request, state: &ProxyState) -> Result<Self, ProxyError> {
        match Bytes::from_request(request, state).await {
            Ok(body) => admit(state, &body).map(|()| Self(body)),
            Err(rej) => Err(proxy_error_from_bytes_rejection(
                rej,
                state.request_body_limit_bytes,
            )),
        }
    }
}

/// `axum::Json` for a body that is admitted before it is parsed. A failure is
/// the error the handler answers with (issue #324: an SDK expects a 400 for a
/// body of the wrong shape, where axum answers 422).
pub(crate) struct AdmittedJson<T>(pub(crate) T);

#[axum::async_trait]
impl<T: DeserializeOwned> FromRequest<ProxyState> for AdmittedJson<T> {
    type Rejection = ProxyError;

    async fn from_request(request: Request, state: &ProxyState) -> Result<Self, ProxyError> {
        // `axum::Json` refuses another content type before it reads the body.
        let mut typed = Request::new(Body::from("null"));
        if let Some(content_type) = request.headers().get(CONTENT_TYPE) {
            typed
                .headers_mut()
                .insert(CONTENT_TYPE, content_type.clone());
        }
        let Json(IgnoredAny) = Json::from_request(typed, state)
            .await
            .map_err(proxy_error_from_json_rejection)?;

        let AdmittedBytes(body) = AdmittedBytes::from_request(request, state).await?;
        let Json(value) = Json::from_bytes(&body).map_err(proxy_error_from_json_rejection)?;
        Ok(Self(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::http::{HeaderMap, StatusCode};
    use tower::ServiceExt;

    use crate::guardrail_coverage as census;

    const MIB: u64 = 1024 * 1024;

    fn memory(limit_mib: u64) -> Arc<JsonMemory> {
        Arc::new(JsonMemory::of(limit_mib * MIB))
    }

    #[test]
    fn a_string_counts_by_its_length_and_the_values_around_it_for_themselves() {
        let beyond_length = |body: &str| estimate(body.as_bytes()) - 6 * body.len() as u64;
        assert_eq!(
            beyond_length(r#"{"a":[1,{}],"b":"c"}"#),
            2 * 3072 + 768 + 2 * 384 + 2 * 256
        );
        for text in ["{[,:]}", r#"\"{[,:]}\""#, r"\\", r#"\\\"{[,:]}"#] {
            assert_eq!(beyond_length(&format!(r#"["{text}"]"#)), 768, "{text}");
        }
        for unfinished in [r#""{,"#, r#""{,\"#, r#""{,\""#] {
            assert_eq!(beyond_length(unfinished), 0, "{unfinished}");
        }
    }

    #[test]
    fn a_request_is_refused_for_good_over_the_limit_and_for_now_beside_others() {
        let memory = memory(100);
        assert!(matches!(
            memory.take(50 * MIB + 1),
            Err(ProxyError::RequestMemoryExceeded { .. })
        ));
        let first = memory.take(30 * MIB).unwrap();
        assert!(matches!(
            memory.take(20 * MIB + 1),
            Err(ProxyError::RequestMemoryUnavailable { .. })
        ));
        let second = memory.take(20 * MIB).unwrap();
        assert!(memory.take(16 * MIB).unwrap().is_none(), "a small one");
        assert_eq!(memory.used_bytes(), 50 * MIB);
        drop((first, second));
        assert_eq!(memory.used_bytes(), 0);
    }

    #[test]
    fn more_requests_are_small_where_there_is_more_memory() {
        for (limit_mib, small) in [(512, 16 * MIB), (1024, 16 * MIB), (4096, 64 * MIB)] {
            let memory = memory(limit_mib);
            assert!(memory.take(small).unwrap().is_none());
            assert!(memory.take(small + 1).unwrap().is_some());
        }
    }

    /// A coding agent's session of 250 tool calls, with 60 tools to call.
    #[test]
    fn a_session_of_200k_tokens_is_small() {
        let (text, result) = ("a".repeat(120), "a".repeat(2_600));
        let turn = format!(
            r#"{{"role":"assistant","content":[{{"type":"text","text":"{text}"}},{{"type":"tool_use","id":"t","name":"edit","input":{{"path":"{text}","old":"{text}","new":"{text}"}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t","content":"{result}"}}]}}"#
        );
        let property = format!(r#""a":{{"type":"string","description":"{text}"}}"#);
        let tool = format!(
            r#"{{"name":"edit","description":"{text}","input_schema":{{"type":"object","properties":{{{}}}}}}}"#,
            vec![property; 10].join(",")
        );
        let session = format!(
            r#"{{"model":"m","messages":[{}],"tools":[{}]}}"#,
            vec![turn; 250].join(","),
            vec![tool; 60].join(",")
        );
        assert!(estimate(session.as_bytes()) <= SMALL_BYTES);
    }

    /// A router whose requests share 32 MiB, and its state.
    fn census_app() -> (axum::Router, ProxyState) {
        let snapshot = census::census_snapshot();
        let route: aisix_core::PassthroughRoute = serde_json::from_value(serde_json::json!({
            "name": "census", "path_prefix": "/census-route", "target_url": "http://127.0.0.1:1",
            "auth_mode": "gateway_key", "credential_mode": "forward_client",
        }))
        .unwrap();
        snapshot
            .passthrough_routes
            .insert(aisix_core::ResourceEntry::new("route-census", route, 1));
        let handle = aisix_core::snapshot::SnapshotHandle::new(snapshot);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let mut state = ProxyState::new(handle, census::census_hub(), &census::cfg())
            .without_cache()
            .with_guardrail_index(index);
        state.json_memory = memory(64);
        (crate::build_router(state.clone()), state)
    }

    /// A list of small records estimated at about `mib`.
    fn records(mib: u64) -> String {
        let record = r#"{"id":1},"#;
        let count = mib * MIB / estimate(record.as_bytes());
        format!(r#"{{"x":[{}0]}}"#, record.repeat(count as usize))
    }

    async fn send(
        app: &axum::Router,
        path: &str,
        content_type: &str,
        body: String,
    ) -> axum::response::Response {
        let request = Request::post(path)
            .header("authorization", format!("Bearer {}", census::CALLER))
            .header("content-type", content_type)
            .header("accept", "application/json, text/event-stream")
            .header("host", "localhost")
            .body(Body::from(body))
            .unwrap();
        app.clone().oneshot(request).await.unwrap()
    }

    async fn post(
        app: &axum::Router,
        path: &str,
        content_type: &str,
        body: String,
    ) -> (StatusCode, HeaderMap, String) {
        let (parts, body) = send(app, path, content_type, body).await.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let body = String::from_utf8_lossy(&body).into_owned();
        (parts.status, parts.headers, body)
    }

    /// Routes that take a POST and parse no JSON body of the caller's.
    const NOT_ADMITTED: &[&str] = &[
        // Multipart uploads and forms.
        "/v1/files",
        "/v1/images/edits",
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        // Read no body, or one of 64 KiB at most.
        "/v1/batches/:id/cancel",
        "/v1/fine_tuning/jobs/:id/cancel",
        "/mcp/:server/oauth/register",
        "/mcp/:server/oauth/token",
        "/mcp-oauth/consent",
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
    ];

    /// Read off the router itself, so a route mounted later has to admit its
    /// body too, or be listed in [`NOT_ADMITTED`].
    #[tokio::test]
    async fn every_route_admits_a_json_body_before_it_parses_it() {
        let (app, state) = census_app();
        for surface in census::mounted_surfaces() {
            let relayed = surface == census::FALLBACK_SURFACE;
            let path = match relayed {
                true => "/census-route/any".into(),
                false => surface
                    .replace(":agent", "census")
                    .replace(":server", "census")
                    .replace(":project", "p")
                    .replace(":location", "l")
                    .replace("*model_action", "census-openai:generateContent")
                    .replace(":id", "x"),
            };
            let json = "application/json";

            // Cut short: a route that parses it first finds that out. The one
            // that relays requests takes it for no JSON then.
            let mut too_much = records(40);
            if !relayed {
                too_much.pop();
            }
            let (status, _, body) = post(&app, &path, json, too_much).await;
            let exempt = NOT_ADMITTED.contains(&surface.as_str())
                || status == StatusCode::METHOD_NOT_ALLOWED;
            let refused = status == StatusCode::PAYLOAD_TOO_LARGE;
            assert_eq!(refused, !exempt, "{surface}: {status} {body}");
            if exempt {
                continue;
            }

            let other = state.json_memory.take(20 * MIB).unwrap();
            let (status, headers, body) = post(&app, &path, json, records(20)).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{surface}: {body}");
            assert_eq!(headers["retry-after"], "5", "{surface}");
            assert!(!body.contains("MiB"), "{surface}: {body}");
            let error = serde_json::from_str::<serde_json::Value>(&body).unwrap()["error"].take();
            match crate::inbound_protocol_for_endpoint(crate::normalize_endpoint_label(&path)) {
                "anthropic" => assert_eq!(error["type"], "overloaded_error", "{surface}"),
                "gemini" => assert_eq!(error["status"], "UNAVAILABLE", "{surface}"),
                _ => assert_eq!(error["code"], "request_memory_unavailable", "{surface}"),
            }
            drop(other);

            let response = send(&app, &path, json, records(20)).await;
            let status = response.status();
            assert_ne!(status, StatusCode::SERVICE_UNAVAILABLE, "{surface}");
            assert_ne!(state.json_memory.used_bytes(), 0, "{surface}: held");
            drop(response);
            // `/mcp` runs its request on a task of its own, which can end a
            // moment after the response.
            for _ in 0..200 {
                if state.json_memory.used_bytes() == 0 {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            assert_eq!(state.json_memory.used_bytes(), 0, "{surface}: given back");
        }
    }

    /// The document of a form is admitted as it was sent, and again with the
    /// files in it, in place of the first and not beside it.
    #[tokio::test]
    async fn the_json_document_of_a_form_is_admitted() {
        let (app, _) = census_app();
        let submit = |parts: &[(&str, &str)]| {
            let part = |(name, data): &(&str, &str)| {
                format!("--b\r\ncontent-disposition: form-data; name=\"{name}\"\r\n\r\n{data}\r\n")
            };
            let form = parts.iter().map(part).collect::<String>() + "--b--\r\n";
            post(
                &app,
                "/v1/systemone",
                "multipart/form-data; boundary=b",
                form,
            )
        };
        let too_much = records(40);
        let cut_short = &too_much[..too_much.len() - 1];
        let (status, _, body) = submit(&[("request", cut_short)]).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");

        let document = records(28);
        let as_json = post(&app, "/v1/systemone", "application/json", document.clone()).await;
        let (status, _, body) = submit(&[("request", &document)]).await;
        assert_eq!((status, body), (as_json.0, as_json.2));

        let asset = r#"{"assets":{"a":{"part":"file","format":"png"}},"x""#;
        let document = document.replace(r#"{"x""#, asset);
        let file = "a".repeat(600_000);
        let (status, _, body) = submit(&[("request", &document), ("file", &file)]).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    }

    #[tokio::test]
    async fn a_body_of_another_type_is_refused_for_that() {
        let (app, _) = census_app();
        let (status, _, body) = post(&app, "/v1/embeddings", "text/plain", records(40)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }

    #[tokio::test]
    async fn a_body_that_is_no_json_is_relayed() {
        let (app, _) = census_app();
        for opaque in ["[,,", "x,{[:"] {
            let body = opaque.repeat(100_000);
            let relayed = post(&app, "/census-route/any", "application/octet-stream", body);
            let (status, _, body) = relayed.await;
            assert_ne!(status, StatusCode::PAYLOAD_TOO_LARGE, "{opaque}: {body}");
        }
    }

    /// The operator finds a refusal in the access log, with what the request
    /// needed, also where the response is rendered before the line is written.
    #[tokio::test]
    async fn a_refusal_is_logged_with_its_reason() {
        let (app, state) = census_app();
        let _other = state.json_memory.take(20 * MIB).unwrap();
        for path in ["/v1/chat/completions", "/mcp", "/a2a/census"] {
            for (mib, status, class, reason) in [
                (40, 413, "invalid_request_error", "allows 32 MiB"),
                (20, 503, "request_memory_unavailable", "use 20 of 32 MiB"),
            ] {
                let log = crate::test_log::Capture::install();
                post(&app, path, "application/json", records(mib)).await;
                let line = log.only("a refused body");
                assert_eq!(line.status(), status, "{path}");
                assert_eq!(line.field("error_class").as_deref(), Some(class), "{path}");
                let error = line.field("error").unwrap();
                assert!(error.contains(reason), "{path}: {error}");
            }
        }
    }
}
