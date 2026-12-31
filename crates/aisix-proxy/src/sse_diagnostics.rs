use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aisix_core::error_redaction::ErrorRedactor;
use aisix_core::forwarded_headers::{CREDENTIAL_SLOT_HEADERS, GATEWAY_CREDENTIAL_HEADER};
use aisix_core::{AisixSnapshot, ObservabilityExporter, ProviderKey, Rows};
use aisix_gateway::response_tap::{
    has_content_encoding, is_sse, SseCredential, SseHttpTap, SseModelScope,
};
use aisix_gateway::sse_observe::{SseEnd, SseMode, SseRecorder, SseSide, SseTarget};
use aisix_obs::sse_diagnostics::SseExport;
use axum::http::HeaderMap;
use axum::response::Response;
use base64::{engine::general_purpose::STANDARD, Engine};
use percent_encoding::percent_decode_str;

use crate::ProxyState;

type Deliver = Box<dyn FnOnce(&SseRequest, Option<SseSide>) + Send>;

/// The most cookie and query values one request may register for redaction.
/// Registering one compares it with all before it, so 40,000 take two seconds;
/// browsers keep at most 180 cookies per domain.
/// A request over it exports the stream summary and no raw frames, so a value
/// that was not registered cannot go out in one.
const MAX_REQUEST_SECRETS: usize = 256;

fn cookie_values(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    headers
        .get_all("cookie")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(';'))
        .filter_map(|part| part.split_once('='))
        .map(|(_, token)| token.trim())
}

/// Whether the values `headers` and `uri` bring fit [`MAX_REQUEST_SECRETS`].
fn secrets_fit(headers: &HeaderMap, uri: &axum::http::Uri) -> bool {
    let query = uri.query().into_iter().flat_map(|query| query.split('&'));
    cookie_values(headers)
        .chain(query)
        .nth(MAX_REQUEST_SECRETS)
        .is_none()
}

fn redact_upstream_url(redactor: ErrorRedactor, url: &str) -> ErrorRedactor {
    let redactor = redactor.url_query(url);
    let Ok(url) = url::Url::parse(url) else {
        return redactor;
    };
    if url.username().is_empty() && url.password().is_none() {
        return redactor;
    }
    let Ok(user) = percent_decode_str(url.username()).decode_utf8() else {
        return redactor;
    };
    let encoded_password = url.password().unwrap_or_default();
    let password = percent_decode_str(encoded_password)
        .decode_utf8()
        .unwrap_or_default();
    let basic = STANDARD.encode(format!("{user}:{password}"));
    redactor
        .secret(encoded_password)
        .secret(&password)
        .secret(&basic)
}

fn redact_provider_key(redactor: ErrorRedactor, key: &ProviderKey) -> ErrorRedactor {
    let mut updated = redactor.secret(&key.api_key);
    if let Ok(serde_json::Value::Object(credentials)) = serde_json::from_str(&key.api_key) {
        for (name, value) in credentials {
            if name.contains("secret") || name.contains("token") || name == "private_key" {
                if let Some(secret) = value.as_str() {
                    updated = updated.secret(secret);
                }
            }
        }
    }
    let surface_bases = key.apis.iter().flat_map(|apis| {
        [&apis.responses, &apis.messages, &apis.gemini]
            .into_iter()
            .flatten()
            .map(|surface| &surface.base)
            .chain(apis.chat_completions.iter().map(|surface| &surface.base))
            .flatten()
    });
    for base in key.api_base.iter().chain(surface_bases) {
        updated = redact_upstream_url(updated, base);
    }
    updated
}

#[derive(Default)]
struct Output {
    recorder: Option<Arc<SseHttpTap>>,
    ended: bool,
    delivery: Option<Deliver>,
}

pub(crate) struct SseRequest {
    snapshot: aisix_core::snapshot::SnapshotHandle<AisixSnapshot>,
    fan_out: aisix_obs::OtlpHttpFanOut,
    exporters: Rows<ObservabilityExporter>,
    sampling: Arc<aisix_obs::RequestSampling>,
    raw_enabled: bool,
    started: Instant,
    operation: &'static str,
    request_id: String,
    grants: Mutex<HashMap<String, bool>>,
    redactor: Mutex<ErrorRedactor>,
    output: Mutex<Output>,
}

impl SseRequest {
    pub(crate) fn new(
        state: &ProxyState,
        snapshot: &AisixSnapshot,
        sampling: Option<&Arc<aisix_obs::RequestSampling>>,
        surface: Option<crate::operation::Surface>,
        request_id: &str,
        headers: &HeaderMap,
        uri: &axum::http::Uri,
        started: Instant,
    ) -> Option<Arc<Self>> {
        let surface = surface?;
        let sampling = Arc::clone(sampling?);
        let exporters = snapshot.observability_exporters.rows();
        let mut recording = exporters
            .iter()
            .filter(|e| e.value.enabled && sampling.records(e))
            .peekable();
        recording.peek()?;
        let raw_enabled = recording.any(|e| e.sse_tail.is_some() || e.sse_debug.is_some())
            && secrets_fit(headers, uri);
        let mut redactor = ErrorRedactor::default();
        if raw_enabled {
            redactor = redactor.url_query(&uri.to_string());
            for name in CREDENTIAL_SLOT_HEADERS
                .iter()
                .copied()
                .chain([GATEWAY_CREDENTIAL_HEADER])
            {
                for value in headers.get_all(name) {
                    if let Ok(value) = value.to_str() {
                        redactor = redactor.header_value(value);
                    }
                }
            }
            for token in cookie_values(headers) {
                redactor = redactor.cookie_value(token);
            }
        }
        Some(Arc::new(Self {
            snapshot: state.snapshot.clone(),
            fan_out: state.otlp_fan_out.clone(),
            exporters,
            sampling,
            raw_enabled,
            started,
            operation: surface.operation,
            request_id: request_id.to_owned(),
            grants: Mutex::default(),
            redactor: Mutex::new(redactor),
            output: Mutex::default(),
        }))
    }

    pub(crate) fn observes_credentials(&self) -> bool {
        self.raw_enabled
    }

    pub(crate) fn note_credential(&self, credential: SseCredential<'_>) {
        let mut redactor = self.redactor.lock().unwrap();
        let updated = std::mem::take(&mut *redactor);
        *redactor = match credential {
            SseCredential::Header(value) => updated.header_value(value),
            SseCredential::Secret(value) => updated.secret(value),
            SseCredential::Cookie(value) => updated.cookie_value(value),
            SseCredential::Url(url) => redact_upstream_url(updated, url),
        };
    }

    pub(crate) fn note_provider_key(&self, key: &ProviderKey) {
        if !self.raw_enabled {
            return;
        }
        let mut redactor = self.redactor.lock().unwrap();
        *redactor = redact_provider_key(std::mem::take(&mut *redactor), key);
    }

    pub(crate) fn note_route_credentials(&self, url: &str, headers: &HeaderMap, slots: &[&str]) {
        if !self.raw_enabled {
            return;
        }
        let mut redactor = self.redactor.lock().unwrap();
        let mut updated = redact_upstream_url(std::mem::take(&mut *redactor), url);
        for slot in slots {
            for value in headers.get_all(*slot) {
                if let Ok(value) = value.to_str() {
                    updated = updated.header_value(value);
                }
            }
        }
        *redactor = updated;
    }

    pub(crate) fn start(
        &self,
        status: u16,
        encoded: bool,
        protected: bool,
        scope: &SseModelScope,
    ) -> Arc<SseHttpTap> {
        let mut targets = Vec::new();
        if self.raw_enabled {
            let now = chrono::Utc::now();
            let live = self.snapshot.load();
            let condition = scope.condition_input();
            for exporter in self
                .exporters
                .iter()
                .filter(|e| e.value.enabled && self.sampling.records(e))
            {
                if !live
                    .observability_exporters
                    .get_by_id(&exporter.id)
                    .is_some_and(|current| {
                        current.revision == exporter.revision && current.value.enabled
                    })
                {
                    continue;
                }
                let mut add = |mode, expires_at| {
                    targets.push(SseTarget {
                        id: exporter.id.clone(),
                        revision: exporter.revision,
                        mode,
                        expires_at,
                    })
                };
                if let Some(tail) = exporter.sse_tail {
                    add(
                        SseMode::Tail {
                            max_events: tail.max_events,
                            max_bytes: tail.max_bytes,
                        },
                        None,
                    );
                }
                if let Some(debug) = exporter.sse_debug.as_ref() {
                    if debug.expires_at > now
                        && debug.matches(&condition, self.operation, &self.request_id)
                    {
                        let admitted = *self
                            .grants
                            .lock()
                            .unwrap()
                            .entry(exporter.id.clone())
                            .or_insert_with(|| {
                                self.fan_out.reserve_sse_debug(exporter, &self.request_id)
                            });
                        if admitted {
                            add(
                                SseMode::Full {
                                    max_bytes: debug.max_bytes,
                                },
                                Some(debug.expires_at.into()),
                            );
                        }
                    }
                }
            }
        }
        SseHttpTap::new(
            SseRecorder::new(self.started, status, encoded, protected, targets),
            self.snapshot.clone(),
        )
    }

    pub(crate) fn response_head(&self, response: &Response, scope: &SseModelScope) {
        if is_sse(response.headers()) {
            let recorder = self.start(
                response.status().as_u16(),
                has_content_encoding(response.headers()),
                false,
                scope,
            );
            self.output.lock().unwrap().recorder = Some(recorder);
        } else {
            self.end(SseEnd::Unavailable);
        }
    }

    pub(crate) fn response_bytes(&self, bytes: &[u8]) {
        if let Some(recorder) = self.output.lock().unwrap().recorder.as_mut() {
            recorder.feed(bytes);
        }
    }

    pub(crate) fn end(&self, end: SseEnd) {
        let ready = {
            let mut output = self.output.lock().unwrap();
            if output.ended {
                return;
            }
            output.ended = true;
            if let Some(recorder) = output.recorder.as_mut() {
                recorder.finish(end);
            }
            output
                .delivery
                .take()
                .map(|deliver| (deliver, output.recorder.take()))
        };
        if let Some((deliver, recorder)) = ready {
            deliver(self, recorder.and_then(|tap| tap.take()));
        }
    }

    pub(crate) fn deliver_at_end(&self, deliver: Deliver) {
        let recorder = {
            let mut output = self.output.lock().unwrap();
            if !output.ended {
                output.delivery = Some(deliver);
                return;
            }
            output.recorder.take()
        };
        deliver(self, recorder.and_then(|tap| tap.take()));
    }

    pub(crate) fn export(
        &self,
        upstream: Option<&SseHttpTap>,
        downstream: Option<SseSide>,
        blocked: bool,
        protected_upstream: bool,
    ) -> Option<SseExport> {
        let upstream = upstream.and_then(SseHttpTap::take);
        if upstream.is_none() && downstream.is_none() {
            return None;
        }
        Some(SseExport {
            upstream,
            downstream,
            snapshot: self.snapshot.clone(),
            redactor: self.redactor.lock().unwrap().clone(),
            blocked,
            protected_upstream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw frames are captured only while every value the request brings is
    /// registered for redaction; past the cap the request keeps its summary.
    #[test]
    fn raw_capture_needs_every_request_value_registered() {
        let fits = |cookies: usize, query: usize| {
            let mut headers = HeaderMap::new();
            // Split over two header lines, which count together.
            for line in [cookies / 2, cookies - cookies / 2] {
                let line: Vec<String> = (0..line).map(|i| format!("c{i}=v{i}")).collect();
                headers.append("cookie", line.join("; ").parse().unwrap());
            }
            let query: Vec<String> = (0..query).map(|i| format!("k{i}=v")).collect();
            let uri = match query.is_empty() {
                true => "/v1/chat/completions".to_owned(),
                false => format!("/v1/chat/completions?{}", query.join("&")),
            };
            secrets_fit(&headers, &uri.parse().unwrap())
        };
        assert!(fits(0, 0));
        assert!(fits(MAX_REQUEST_SECRETS, 0));
        assert!(!fits(MAX_REQUEST_SECRETS + 1, 0));
        assert!(fits(MAX_REQUEST_SECRETS - 1, 1));
        assert!(!fits(MAX_REQUEST_SECRETS, 1));
    }

    #[test]
    fn cookie_values_reads_every_pair_of_every_line() {
        let mut headers = HeaderMap::new();
        headers.append(
            "cookie",
            "sid=session-value; theme = dark ;flag".parse().unwrap(),
        );
        headers.append("cookie", "other=second-line".parse().unwrap());
        assert_eq!(
            cookie_values(&headers).collect::<Vec<_>>(),
            ["session-value", "dark", "second-line"]
        );
    }

    #[test]
    fn every_configured_upstream_base_query_is_redacted() {
        let key: ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "pk",
            "api_key": "sk-test",
            "api_base": "https://default.example/v1?token=base-secret",
            "provider": "openai",
            "apis": {
                "responses": { "base": "https://responses.example/v1?token=responses-secret" },
                "messages": { "base": "https://messages.example?token=messages-secret" },
                "chat_completions": { "base": "https://chat.example/v1?token=chat-secret" },
                "gemini": { "base": "https://gemini.example/v1beta?key=gemini-secret" },
            },
        }))
        .unwrap();
        let redactor = redact_provider_key(ErrorRedactor::default(), &key);
        for secret in [
            "base-secret",
            "responses-secret",
            "messages-secret",
            "chat-secret",
            "gemini-secret",
        ] {
            let echoed = format!("upstream echoed {secret} back");
            assert!(
                !redactor.redact(&echoed).contains(secret),
                "{secret} survived redaction"
            );
        }
    }
}
