use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aisix_core::error_redaction::ErrorRedactor;
use aisix_core::forwarded_headers::{CREDENTIAL_SLOT_HEADERS, GATEWAY_CREDENTIAL_HEADER};
use aisix_core::{AisixSnapshot, ObservabilityExporter, ProviderKey, ResourceEntry};
use aisix_gateway::response_tap::{has_content_encoding, is_sse, SseHttpTap, SseModelScope};
use aisix_gateway::sse_observe::{SseEnd, SseMode, SseRecorder, SseSide, SseTarget};
use aisix_obs::sse_diagnostics::SseExport;
use axum::http::HeaderMap;
use axum::response::Response;

use crate::ProxyState;

type Deliver = Box<dyn FnOnce(&SseRequest, Option<SseSide>) + Send>;

#[derive(Default)]
struct Output {
    recorder: Option<SseRecorder>,
    ended: bool,
    delivery: Option<Deliver>,
}

pub(crate) struct SseRequest {
    snapshot: aisix_core::snapshot::SnapshotHandle<AisixSnapshot>,
    fan_out: aisix_obs::OtlpHttpFanOut,
    exporters: Vec<Arc<ResourceEntry<ObservabilityExporter>>>,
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
        endpoint: &str,
        request_id: &str,
        headers: &HeaderMap,
        uri: &axum::http::Uri,
        started: Instant,
    ) -> Option<Arc<Self>> {
        let surface = crate::operation::surface_for_endpoint(endpoint)?;
        let exporters = snapshot
            .observability_exporters
            .matching_entries(|e| e.value.enabled);
        if exporters.is_empty() {
            return None;
        }
        let raw_enabled = exporters
            .iter()
            .any(|e| e.sse_tail.is_some() || e.sse_debug.is_some());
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
            for value in headers.get_all("cookie") {
                if let Ok(value) = value.to_str() {
                    for (_, token) in value.split(';').filter_map(|part| part.split_once('=')) {
                        redactor = redactor.secret(token.trim());
                    }
                }
            }
        }
        Some(Arc::new(Self {
            snapshot: state.snapshot.clone(),
            fan_out: state.otlp_fan_out.clone(),
            exporters,
            raw_enabled,
            started,
            operation: surface.operation,
            request_id: request_id.to_owned(),
            grants: Mutex::default(),
            redactor: Mutex::new(redactor),
            output: Mutex::default(),
        }))
    }

    pub(crate) fn note_provider_key(&self, key: &ProviderKey) {
        if !self.raw_enabled {
            return;
        }
        let mut redactor = self.redactor.lock().unwrap();
        let mut updated = std::mem::take(&mut *redactor).secret(&key.api_key);
        if let Ok(serde_json::Value::Object(credentials)) = serde_json::from_str(&key.api_key) {
            for (name, value) in credentials {
                if name.contains("secret") || name.contains("token") || name == "private_key" {
                    if let Some(secret) = value.as_str() {
                        updated = updated.secret(secret);
                    }
                }
            }
        }
        if let Some(base) = &key.api_base {
            updated = updated.url_query(base);
        }
        if let Some(apis) = &key.apis {
            for surface in [&apis.responses, &apis.messages, &apis.gemini]
                .into_iter()
                .flatten()
            {
                if let Some(base) = &surface.base {
                    updated = updated.url_query(base);
                }
            }
        }
        *redactor = updated;
    }

    pub(crate) fn note_route_credentials(&self, url: &str, headers: &HeaderMap, slots: &[&str]) {
        if !self.raw_enabled {
            return;
        }
        let mut redactor = self.redactor.lock().unwrap();
        let mut updated = std::mem::take(&mut *redactor).url_query(url);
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
    ) -> SseRecorder {
        let mut targets = Vec::new();
        if self.raw_enabled {
            let now = chrono::Utc::now();
            let live = self.snapshot.load();
            let condition = scope.condition_input();
            for exporter in &self.exporters {
                if !live
                    .observability_exporters
                    .get_by_id(&exporter.id)
                    .is_some_and(|current| {
                        current.revision == exporter.revision && current.value.enabled
                    })
                {
                    continue;
                }
                let mut add = |mode| {
                    targets.push(SseTarget {
                        id: exporter.id.clone(),
                        revision: exporter.revision,
                        mode,
                    })
                };
                if let Some(tail) = exporter.sse_tail {
                    add(SseMode::Tail {
                        max_events: tail.max_events,
                        max_bytes: tail.max_bytes,
                    });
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
                            add(SseMode::Full {
                                max_bytes: debug.max_bytes,
                            });
                        }
                    }
                }
            }
        }
        SseRecorder::new(self.started, status, encoded, protected, targets)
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
            deliver(self, recorder.map(SseRecorder::into_side));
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
        deliver(self, recorder.map(SseRecorder::into_side));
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
