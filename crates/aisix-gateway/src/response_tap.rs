//! Upstream response headers and bodies for observability exports.
//!
//! An exporter may list `upstream_response_headers`; the values come off the
//! upstream's HTTP response, which only the code that sent the request ever
//! sees — a provider bridge, or a proxy route that talks to its upstream
//! itself. [`tap_upstream_response`] records the head and taps bytes as the
//! route reads them. The proxy drains the tap per attempt, moving the body
//! capture with the headers even if the stream has only just started.
//!
//! The provider's own request id is read off the same head whether or not
//! an exporter asked for any header: it is what a provider's support asks
//! for about a failed call, and an error response carries no body id.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use aisix_core::{snapshot::SnapshotHandle, AisixSnapshot};

use bytes::{Buf, Bytes, BytesMut};
use futures::{Stream, StreamExt};
use http::header;

use crate::sse_observe::{SseEnd, SseRecorder, SseSide};
use aisix_core::models::ConditionInput;

/// The longest value recorded per header, in characters.
const MAX_VALUE_CHARS: usize = 256;

/// The most of a 2xx SSE body kept for a failure row, as its latest frames.
const SUCCESS_SSE_TAP_BYTES: usize = 64 * 1024;

/// The values of `names` on `headers`, keyed by name: repeated occurrences
/// joined with `", "` in arrival order, bytes decoded lossily as UTF-8,
/// control characters stripped and the result capped at 256 characters. A
/// header that is absent, or whose value strips to nothing, has no key.
/// Shared by the request-header and response-header captures so both follow
/// one rule.
pub fn capture_header_values(
    headers: &http::HeaderMap,
    names: &[String],
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for name in names {
        let joined = headers
            .get_all(name.as_str())
            .iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes()))
            .collect::<Vec<_>>()
            .join(", ");
        let value: String = joined
            .chars()
            .filter(|c| !c.is_control())
            .take(MAX_VALUE_CHARS)
            .collect();
        if !value.is_empty() {
            out.insert(name.clone(), value);
        }
    }
    out
}

/// The headers a provider names its own request id in, in the order they
/// are preferred when a response carries more than one (Azure sends both
/// `x-request-id` and `apim-request-id`).
pub const PROVIDER_REQUEST_ID_HEADERS: &[&str] = &[
    "x-amzn-requestid",
    "x-request-id",
    "request-id",
    "x-ms-request-id",
    "apim-request-id",
    "x-goog-request-id",
    "cf-ray",
];

/// The provider's request id on `headers`, under the value rules of
/// [`capture_header_values`]; empty when none of
/// [`PROVIDER_REQUEST_ID_HEADERS`] carries one.
pub fn provider_request_id(headers: &http::HeaderMap) -> String {
    PROVIDER_REQUEST_ID_HEADERS
        .iter()
        .find_map(|name| {
            // ASCII, as `to_str` passes nothing else.
            let value = headers.get(*name)?.to_str().ok()?;
            let kept: String;
            let value =
                if value.len() <= MAX_VALUE_CHARS && !value.bytes().any(|b| b.is_ascii_control()) {
                    value.trim()
                } else {
                    kept = value
                        .chars()
                        .filter(|c| !c.is_control())
                        .take(MAX_VALUE_CHARS)
                        .collect();
                    kept.trim()
                };
            (!value.is_empty()).then(|| value.to_string())
        })
        .unwrap_or_default()
}

/// What one upstream response left for the request's telemetry.
#[derive(Debug, Default)]
pub struct UpstreamResponseCapture {
    pub received: bool,
    pub caller_credential: bool,
    /// The headers the request's exporters asked for.
    pub headers: BTreeMap<String, String>,
    /// See [`provider_request_id`].
    pub request_id: String,
    /// See [`note_billed_prompt_tokens`].
    pub billed_prompt_tokens: u32,
    /// What a failed attempt had reported by [`note_started_usage`].
    pub started_usage: Option<crate::UsageStats>,
    body: Option<Arc<UpstreamBodyTap>>,
    pub sse: Option<Arc<SseHttpTap>>,
}

impl UpstreamResponseCapture {
    pub fn is_empty(&self) -> bool {
        !self.received
            && !self.caller_credential
            && self.headers.is_empty()
            && self.request_id.is_empty()
            && self.billed_prompt_tokens == 0
            && self.started_usage.is_none()
            && self.body.is_none()
            && self.sse.is_none()
    }

    pub fn take_body(&mut self) -> Option<CapturedUpstreamBody> {
        let body = self.body.take()?;
        let mut prefix = std::mem::take(&mut *body.prefix.lock().unwrap());
        prefix.finish(body.cap);
        (!prefix.bytes.is_empty() || prefix.truncated).then(|| CapturedUpstreamBody {
            bytes: prefix.bytes.freeze(),
            truncated: prefix.truncated,
            format: body.format,
        })
    }

    pub fn discard_success_body(&mut self) {
        if self.body.as_ref().is_some_and(|body| body.success) {
            self.body = None;
        }
    }
}

pub struct CapturedUpstreamBody {
    pub bytes: Bytes,
    pub truncated: bool,
    pub format: UpstreamBodyFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamBodyFormat {
    Text,
    Sse,
    JsonLines,
}

#[derive(Debug, Default)]
struct BodyPrefix {
    bytes: BytesMut,
    truncated: bool,
    sse: Option<SsePrefix>,
}

impl BodyPrefix {
    fn push(&mut self, cap: usize, bytes: &[u8]) {
        if let Some(sse) = &mut self.sse {
            sse.push(cap, bytes, &mut self.bytes, &mut self.truncated);
            return;
        }
        let kept = bytes.len().min(cap - self.bytes.len());
        self.bytes.extend_from_slice(&bytes[..kept]);
        self.truncated |= kept < bytes.len();
    }

    fn finish(&mut self, cap: usize) {
        if let Some(sse) = &mut self.sse {
            if sse.boundary.ends_with_blank_cr() {
                sse.finish_frame(cap, &mut self.bytes, &mut self.truncated);
            }
            self.truncated |= sse.oversized || !sse.frame.is_empty();
        }
    }
}

#[derive(Debug, Default)]
struct SsePrefix {
    frame: BytesMut,
    /// The largest single frame kept, which may exceed the frame ring's cap.
    frame_cap: usize,
    oversized: bool,
    boundary: crate::sse::FrameBoundary,
}

impl SsePrefix {
    fn push(&mut self, cap: usize, mut bytes: &[u8], kept: &mut BytesMut, truncated: &mut bool) {
        while !bytes.is_empty() {
            let end = self.boundary.next_end(bytes);
            let (part, rest) = bytes.split_at(end.unwrap_or(bytes.len()));
            if !self.oversized {
                if part.len() <= self.frame_cap.max(cap) - self.frame.len() {
                    self.frame.extend_from_slice(part);
                } else {
                    self.frame.clear();
                    self.oversized = true;
                }
            }
            if end.is_some() {
                self.finish_frame(cap, kept, truncated);
            }
            bytes = rest;
        }
    }

    fn finish_frame(&mut self, cap: usize, kept: &mut BytesMut, truncated: &mut bool) {
        if self.oversized
            || std::str::from_utf8(&self.frame).is_err()
            || self
                .frame
                .iter()
                .any(|b| b.is_ascii_control() && !b"\t\r\n".contains(b))
        {
            *truncated = true;
        } else if self.frame.len() > cap {
            // A frame larger than the ring replaces it whole, so a large
            // terminal frame survives; the next frame drops it again.
            *truncated |= !kept.is_empty();
            *kept = std::mem::take(&mut self.frame);
        } else {
            // Keep the most recent complete frames when the total reaches
            // the cap, so a long stream can still retain its terminal error.
            if kept.len() > cap {
                // Only a large frame kept alone exceeds the ring; drop its
                // allocation with it rather than advancing past it.
                *kept = BytesMut::new();
                *truncated = true;
            }
            let mut dropped = false;
            while kept.len() + self.frame.len() > cap {
                let end = crate::sse::find_frame_end(kept).expect("captured complete SSE frame");
                kept.advance(end);
                *truncated = true;
                dropped = true;
            }
            // The advanced-past front is not reused by a growing buffer, so
            // move the kept frames to an allocation of twice the cap: that
            // bounds the memory and copies each byte about once. A large
            // frame that just left the ring gives its allocation back here.
            if dropped
                && (kept.capacity() - kept.len() < self.frame.len() || kept.capacity() > 2 * cap)
            {
                let mut moved = BytesMut::with_capacity(2 * cap);
                moved.extend_from_slice(kept);
                *kept = moved;
            }
            kept.extend_from_slice(&self.frame);
        }
        self.frame.clear();
        if self.frame.capacity() > cap {
            self.frame = BytesMut::new();
        }
        self.oversized = false;
    }
}

/// A body poll owns this handle even after routing settles its attempt and the
/// request tap starts tracking another one.
#[derive(Debug)]
pub struct UpstreamBodyTap {
    cap: usize,
    success: bool,
    format: UpstreamBodyFormat,
    prefix: Mutex<BodyPrefix>,
}

impl UpstreamBodyTap {
    pub fn push(&self, bytes: &[u8]) {
        self.prefix.lock().unwrap().push(self.cap, bytes);
    }

    pub fn push_json_frame(&self, bytes: &[u8]) {
        let mut prefix = self.prefix.lock().unwrap();
        if !prefix.bytes.is_empty() {
            prefix.push(self.cap, b"\n");
        }
        prefix.push(self.cap, bytes);
    }
}

/// One request's response-header capture: the names its exporters asked
/// for, and what the latest upstream response carried.
#[derive(Default)]
pub struct ResponseHeaderTap {
    names: Vec<String>,
    /// Whether an exporter of this request runs at `content_mode: full`.
    body_cap: Option<u32>,
    /// Generated output protected by a guardrail uses its post-policy capture.
    protects_output: AtomicBool,
    request_id: String,
    latest: Mutex<UpstreamResponseCapture>,
    /// The `request-id` header of the latest attempt's response.
    request_id_header: Mutex<Option<http::HeaderValue>>,
    sse: Option<SseObserver>,
    sse_credential: Option<SseCredentialObserver>,
    sse_model: Mutex<SseModelScope>,
    /// See [`note_started_usage`].
    started_usage: Mutex<Option<crate::UsageStats>>,
}

impl ResponseHeaderTap {
    pub fn new(names: Vec<String>, body_cap: Option<u32>, request_id: String) -> Self {
        Self {
            names,
            body_cap,
            request_id,
            ..Self::default()
        }
    }

    pub fn set_sse_observer(
        &mut self,
        observer: SseObserver,
        credential: Option<SseCredentialObserver>,
    ) {
        self.sse = Some(observer);
        self.sse_credential = credential;
    }

    pub fn sse_model_scope(&self) -> SseModelScope {
        self.sse_model.lock().unwrap().clone()
    }

    pub fn protects_output(&self) -> bool {
        self.protects_output.load(Ordering::Relaxed)
    }

    /// Concurrent sub-calls own separate body captures, with the same
    /// output policy and content limit as the parent request.
    pub fn for_subcall(&self) -> Arc<Self> {
        Arc::new(Self {
            body_cap: self.body_cap,
            protects_output: AtomicBool::new(self.protects_output()),
            request_id: self.request_id.clone(),
            sse: self.sse.clone(),
            sse_credential: self.sse_credential.clone(),
            sse_model: Mutex::new(self.sse_model.lock().unwrap().clone()),
            ..Self::default()
        })
    }

    fn new_body(&self, success: bool, format: UpstreamBodyFormat) -> Option<Arc<UpstreamBodyTap>> {
        let cap = self.body_cap? as usize;
        if success && self.protects_output() {
            return None;
        }
        let frame_cap = cap;
        let cap = match (success, format) {
            // Keep the complete ordinary error body up to the parser's existing
            // bound so an exporter with a lower cap can still shrink valid JSON.
            (false, UpstreamBodyFormat::Text) => cap.max(crate::MAX_UPSTREAM_ERROR_BODY_BYTES),
            // A successful stream is read back only if it fails mid-way, and
            // then its most recent frames are what the failure row needs.
            (true, UpstreamBodyFormat::Sse) => cap.min(SUCCESS_SSE_TAP_BYTES),
            _ => cap,
        };
        Some(Arc::new(UpstreamBodyTap {
            cap,
            success,
            format,
            prefix: Mutex::new(BodyPrefix {
                sse: (format == UpstreamBodyFormat::Sse).then(|| SsePrefix {
                    frame_cap,
                    ..SsePrefix::default()
                }),
                ..BodyPrefix::default()
            }),
        }))
    }

    fn started_usage(&self) -> std::sync::MutexGuard<'_, Option<crate::UsageStats>> {
        self.started_usage
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn record(&self, headers: &http::HeaderMap, body: Option<Arc<UpstreamBodyTap>>) {
        *self.started_usage() = None;
        *self.request_id_header() = headers.get("request-id").cloned();
        let mut current = self.lock();
        *current = UpstreamResponseCapture {
            received: true,
            caller_credential: current.caller_credential,
            headers: capture_header_values(headers, &self.names),
            request_id: provider_request_id(headers),
            billed_prompt_tokens: current.billed_prompt_tokens,
            started_usage: None,
            body,
            sse: None,
        };
    }

    /// Whether an upstream answered since the last reset, even if it sent
    /// no request ID and there were no headers configured for capture.
    pub fn has_response(&self) -> bool {
        self.lock().received
    }

    pub fn has_caller_credential(&self) -> bool {
        self.lock().caller_credential
    }

    /// Forget the previous attempt's response.
    pub fn begin_attempt(&self) {
        self.take();
        *self.request_id_header() = None;
    }

    /// The `request-id` header, Anthropic's own name for it, that the latest
    /// attempt's response carried.
    pub fn request_id_header(&self) -> std::sync::MutexGuard<'_, Option<http::HeaderValue>> {
        self.request_id_header
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Move the latest capture out, leaving nothing behind.
    pub fn take(&self) -> UpstreamResponseCapture {
        std::mem::take(&mut *self.lock())
    }

    /// [`Self::take`] for an attempt that failed: nothing after it carries
    /// the usage its stream had started to report, so the capture does.
    pub fn take_failed(&self) -> UpstreamResponseCapture {
        UpstreamResponseCapture {
            started_usage: self.started_usage().take(),
            ..self.take()
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, UpstreamResponseCapture> {
        self.latest
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

tokio::task_local! {
    static TAP: Arc<ResponseHeaderTap>;
}

/// Install `tap` for everything `fut` does.
pub fn scope<F: std::future::Future>(
    tap: Arc<ResponseHeaderTap>,
    fut: F,
) -> impl std::future::Future<Output = F::Output> {
    TAP.scope(tap, fut)
}

/// Install `tap` for one synchronous call (a polled response body).
pub fn sync_scope<T>(tap: &Arc<ResponseHeaderTap>, f: impl FnOnce() -> T) -> T {
    TAP.sync_scope(tap.clone(), f)
}

/// Record an upstream response head for the current request's exporters.
/// Call it once per upstream HTTP response that answers a dispatched
/// attempt, as soon as the head is in hand — success or failure.
pub fn note_upstream_response(headers: &http::HeaderMap) {
    let _ = TAP.try_with(|tap| tap.record(headers, None));
}

/// Record the prompt tokens the upstream charged in an attempt that made
/// several calls and then failed: it has no answer to read them from, and is
/// still accounted for them.
pub fn note_billed_prompt_tokens(tokens: u32) {
    let _ = TAP.try_with(|tap| tap.lock().billed_prompt_tokens = tokens);
}

pub fn billed_prompt_tokens() -> u32 {
    TAP.try_with(|tap| tap.lock().billed_prompt_tokens)
        .unwrap_or(0)
}

/// Record the usage a streaming upstream reported before anything a chunk
/// could carry (Claude's `message_start`, ahead of thinking it streams none
/// of), and `None` once a chunk carries it. A caller that leaves in between,
/// or an attempt that fails there, is accounted from here.
pub fn note_started_usage(usage: Option<crate::UsageStats>) {
    let _ = TAP.try_with(|tap| *tap.started_usage() = usage);
}

/// What [`note_started_usage`] last recorded, left in place.
pub fn started_usage() -> Option<crate::UsageStats> {
    TAP.try_with(|tap| tap.started_usage().clone())
        .ok()
        .flatten()
}

/// Take what [`note_started_usage`] last recorded.
pub fn take_started_usage() -> Option<crate::UsageStats> {
    TAP.try_with(|tap| tap.started_usage().take())
        .ok()
        .flatten()
}

/// Record the source of the credential in the upstream's own auth slot.
pub fn note_upstream_credential(caller_credential: bool) {
    if caller_credential {
        let _ = TAP.try_with(|tap| tap.lock().caller_credential = true);
    }
}

pub fn upstream_used_caller_credential() -> bool {
    TAP.try_with(|tap| tap.has_caller_credential())
        .unwrap_or(false)
}

/// Whether the current attempt received a response without a caller credential override.
pub fn upstream_responded_without_caller_credential() -> bool {
    TAP.try_with(|tap| {
        let capture = tap.lock();
        capture.received && !capture.caller_credential
    })
    .unwrap_or(false)
}

/// Reset response evidence before an internal retry that shares a usage row.
pub fn clear_upstream_body() {
    let _ = TAP.try_with(|tap| {
        let mut capture = tap.lock();
        capture.body = None;
        capture.sse = None;
        capture.received = false;
        capture.caller_credential = false;
    });
}

/// Keep the body of the current response out of the telemetry, what is still
/// to be read included: one the gateway reads for itself is no answer.
pub fn discard_upstream_body() {
    let _ = TAP.try_with(|tap| tap.lock().body = None);
}

/// Move the current response evidence out, leaving none, so a fallback
/// call can record its own and the caller can put this back with
/// [`restore_upstream_response`] when it reports this response instead.
pub fn take_upstream_response() -> Option<UpstreamResponseCapture> {
    TAP.try_with(|tap| tap.take()).ok()
}

pub fn restore_upstream_response(capture: UpstreamResponseCapture) {
    let _ = TAP.try_with(|tap| *tap.lock() = capture);
}

/// Use the post-policy output of this request's resolved guardrail chain.
pub fn protect_upstream_output() {
    let _ = TAP.try_with(|tap| {
        tap.protects_output.store(true, Ordering::Relaxed);
    });
}

pub fn upstream_output_is_protected() -> bool {
    TAP.try_with(|tap| tap.protects_output()).unwrap_or(false)
}

/// SDKs that consume a response themselves can attach its text payload to the
/// last noted response. Hold the returned handle when reading it later.
pub fn tap_upstream_body(
    success: bool,
    format: UpstreamBodyFormat,
) -> Option<Arc<UpstreamBodyTap>> {
    TAP.try_with(|tap| {
        let body = tap.new_body(success, format)?;
        tap.lock().body = Some(body.clone());
        Some(body)
    })
    .ok()
    .flatten()
}

pub fn note_upstream_error_body(bytes: &[u8]) {
    if !bytes.is_empty() {
        if let Some(body) = tap_upstream_body(false, UpstreamBodyFormat::Text) {
            body.push(bytes);
        }
    }
}

/// Register an HTTP error body a route already buffered and approved.
pub fn note_checked_http_error_body(headers: &http::HeaderMap, bytes: &[u8]) {
    if let Some(body) =
        text_content_type(headers).and_then(|format| tap_upstream_body(false, format))
    {
        body.push(bytes);
    }
}

pub(crate) fn note_partial_success_body(headers: &http::HeaderMap, prefix: &[u8]) {
    if let Some(body) =
        text_content_type(headers).and_then(|format| tap_upstream_body(true, format))
    {
        body.push(prefix);
    }
}

/// Record the response at its head. For a full-content request, observe its
/// text bytes exactly where reqwest delivers them. In particular, a body read
/// that gets dropped on timeout leaves the prefix it already consumed.
pub fn tap_upstream_response(response: reqwest::Response) -> reqwest::Response {
    tap_http_response(response, text_content_type)
}

fn tap_http_response(
    mut response: reqwest::Response,
    format: impl FnOnce(&http::HeaderMap) -> Option<UpstreamBodyFormat>,
) -> reqwest::Response {
    let capture = TAP
        .try_with(|tap| {
            let capture = tap
                .body_cap
                .and_then(|_| format(response.headers()))
                .and_then(|format| tap.new_body(response.status().is_success(), format));
            tap.record(response.headers(), capture.clone());
            capture
        })
        .ok()
        .flatten();
    if let Some(capture) = capture {
        response.extensions_mut().insert(capture);
    }
    tap_sse(response, false)
}

pub fn has_content_encoding(headers: &http::HeaderMap) -> bool {
    headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|value| {
            value.to_str().map_or(true, |value| {
                value
                    .split(',')
                    .any(|coding| !coding.trim().eq_ignore_ascii_case("identity"))
            })
        })
}

fn text_content_type(headers: &http::HeaderMap) -> Option<UpstreamBodyFormat> {
    if has_content_encoding(headers) {
        return None;
    }
    let Some(content_type) = headers.get(header::CONTENT_TYPE) else {
        return Some(UpstreamBodyFormat::Text);
    };
    let mime = content_type
        .to_str()
        .ok()?
        .split(';')
        .next()?
        .trim()
        .to_ascii_lowercase();
    match mime.as_str() {
        "text/event-stream" => Some(UpstreamBodyFormat::Sse),
        "application/jsonl"
        | "application/x-jsonl"
        | "application/ndjson"
        | "application/x-ndjson"
        | "text/jsonl"
        | "text/x-jsonl"
        | "text/ndjson"
        | "text/x-ndjson" => Some(UpstreamBodyFormat::JsonLines),
        "application/json" | "application/json-rpc" | "application/xml" => {
            Some(UpstreamBodyFormat::Text)
        }
        mime if mime.starts_with("text/")
            || mime.starts_with("application/x-amz-json-")
            || mime.ends_with("+json")
            || mime.ends_with("+xml") =>
        {
            Some(UpstreamBodyFormat::Text)
        }
        _ => None,
    }
}

/// Called when an HTTP response enters an SSE reader, before it consumes bytes.
pub type SseObserver =
    Arc<dyn Fn(u16, bool, bool, &SseModelScope) -> Arc<SseHttpTap> + Send + Sync>;

pub enum SseCredential<'a> {
    Header(&'a str),
    Secret(&'a str),
    Cookie(&'a str),
    Url(&'a str),
}

pub type SseCredentialObserver = Arc<dyn Fn(SseCredential<'_>) + Send + Sync>;

pub fn note_sse_credential(credential: SseCredential<'_>) {
    let _ = TAP.try_with(|tap| {
        if let Some(observe) = &tap.sse_credential {
            observe(credential);
        }
    });
}

pub fn note_sse_credential_headers<'a>(
    headers: impl IntoIterator<Item = (&'a http::HeaderName, &'a http::HeaderValue)>,
) {
    let _ = TAP.try_with(|tap| {
        let Some(observe) = &tap.sse_credential else {
            return;
        };
        for (name, value) in headers {
            if value.is_sensitive()
                || aisix_core::forwarded_headers::CREDENTIAL_SLOT_HEADERS.contains(&name.as_str())
            {
                if let Ok(value) = std::str::from_utf8(value.as_bytes()) {
                    observe(SseCredential::Header(value));
                    if name == header::COOKIE {
                        for (_, token) in value.split(';').filter_map(|pair| pair.split_once('=')) {
                            observe(SseCredential::Cookie(token.trim()));
                        }
                    }
                }
            }
        }
    });
}

#[derive(Clone, Default)]
pub struct SseModelScope {
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub model_name: Option<String>,
    pub provider: Option<String>,
    pub parent: Option<String>,
    pub parent_name: Option<String>,
    pub group: Option<String>,
    pub group_name: Option<String>,
}

impl SseModelScope {
    pub fn condition_input(&self) -> ConditionInput<'_> {
        ConditionInput {
            api_key: self.api_key.as_deref(),
            model: self.model.as_deref(),
            model_name: self.model_name.as_deref(),
            provider: self.provider.as_deref(),
            routing_parent_model: self.parent.as_deref(),
            routing_parent_model_name: self.parent_name.as_deref(),
            routing_group_model: self.group.as_deref(),
            routing_group_model_name: self.group_name.as_deref(),
            ..Default::default()
        }
    }
}

/// Set the same model scope that the target policy gate evaluated for this attempt.
pub fn note_sse_model_scope(input: impl FnOnce() -> SseModelScope) {
    let _ = TAP.try_with(|tap| {
        if tap.sse.is_some() {
            *tap.sse_model.lock().unwrap() = input();
        }
    });
}

pub fn note_sse_provider(provider: &str) {
    let _ = TAP.try_with(|tap| {
        if tap.sse.is_some() && !provider.is_empty() {
            let mut scope = tap.sse_model.lock().unwrap();
            if scope.provider.is_none() {
                scope.provider = Some(provider.to_owned());
            }
        }
    });
}

pub fn observes_sse() -> bool {
    TAP.try_with(|tap| tap.sse.is_some()).unwrap_or(false)
}

#[derive(Debug)]
pub struct SseHttpTap {
    observed: Mutex<SseObservation>,
    stop_watch: OnceLock<tokio::task::AbortHandle>,
}

#[derive(Debug)]
struct SseObservation {
    recorder: Option<SseRecorder>,
    live: Option<LiveCapture>,
}

struct LiveCapture {
    snapshot: SnapshotHandle<AisixSnapshot>,
    version: Option<u64>,
    deadline: Option<SystemTime>,
}

impl std::fmt::Debug for LiveCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveCapture")
            .field("version", &self.version)
            .field("deadline", &self.deadline)
            .finish_non_exhaustive()
    }
}

impl SseObservation {
    fn refresh(&mut self) -> Option<Option<SystemTime>> {
        let live = self.live.as_mut()?;
        let recorder = self.recorder.as_mut()?;
        let version = live.snapshot.version();
        let now = SystemTime::now();
        if live.version != Some(version) || live.deadline.is_some_and(|at| at <= now) {
            recorder.prune_capture(&live.snapshot.load(), now);
            if !recorder.retains_raw() {
                self.live = None;
                return None;
            }
            live.version = Some(version);
            live.deadline = recorder.capture_deadline();
        }
        Some(live.deadline)
    }
}

impl SseHttpTap {
    pub fn new(recorder: SseRecorder, snapshot: SnapshotHandle<AisixSnapshot>) -> Arc<Self> {
        let watch = recorder.retains_raw();
        let live = watch.then(|| LiveCapture {
            snapshot: snapshot.clone(),
            version: None,
            deadline: recorder.capture_deadline(),
        });
        let tap = Arc::new(Self {
            observed: Mutex::new(SseObservation {
                recorder: Some(recorder),
                live,
            }),
            stop_watch: OnceLock::new(),
        });
        if watch {
            let weak = Arc::downgrade(&tap);
            let mut changes = snapshot.subscribe();
            let task = tokio::spawn(async move {
                loop {
                    let Some(deadline) = weak
                        .upgrade()
                        .and_then(|tap| tap.observed.lock().unwrap().refresh())
                    else {
                        return;
                    };
                    if let Some(deadline) = deadline {
                        // Recheck wall time even if it changes while this stream is idle.
                        let wait = deadline
                            .duration_since(SystemTime::now())
                            .unwrap_or_default()
                            .min(Duration::from_secs(1));
                        tokio::select! {
                            _ = tokio::time::sleep(wait) => {},
                            change = changes.changed() => if change.is_err() { return },
                        }
                    } else if changes.changed().await.is_err() {
                        return;
                    }
                }
            });
            let _ = tap.stop_watch.set(task.abort_handle());
        }
        tap
    }

    pub fn take(&self) -> Option<SseSide> {
        let mut observation = self.observed.lock().unwrap();
        observation.refresh();
        let side = observation.recorder.take().map(SseRecorder::into_side);
        if let Some(watch) = self.stop_watch.get() {
            watch.abort();
        }
        side
    }

    pub fn feed(&self, bytes: &[u8]) {
        self.observe(|recorder| recorder.feed(bytes));
    }

    pub fn finish(&self, end: SseEnd) {
        self.observe(|recorder| recorder.finish(end));
    }

    fn observe(&self, f: impl FnOnce(&mut SseRecorder)) {
        let mut observation = self.observed.lock().unwrap();
        observation.refresh();
        if let Some(recorder) = observation.recorder.as_mut() {
            f(recorder);
        }
    }
}

impl Drop for SseHttpTap {
    fn drop(&mut self) {
        if let Some(watch) = self.stop_watch.get() {
            watch.abort();
        }
    }
}

impl std::fmt::Debug for ResponseHeaderTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponseHeaderTap").finish_non_exhaustive()
    }
}

pub fn is_sse(headers: &http::HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("text/event-stream"))
}

fn tap_sse(mut response: reqwest::Response, inferred: bool) -> reqwest::Response {
    let _ = TAP.try_with(|tap| {
        let existing = response.extensions().get::<Arc<SseHttpTap>>().cloned();
        if let Some(existing) = existing {
            tap.lock().sse = Some(existing);
        } else if let Some(observe) = &tap.sse {
            if inferred || is_sse(response.headers()) {
                let observed = observe(
                    response.status().as_u16(),
                    has_content_encoding(response.headers()),
                    tap.protects_output(),
                    &tap.sse_model.lock().unwrap(),
                );
                tap.lock().sse = Some(observed.clone());
                response.extensions_mut().insert(observed);
            }
        }
    });
    response
}

struct SseRead(Option<Arc<SseHttpTap>>);

impl SseRead {
    fn observe(&self, f: impl FnOnce(&mut SseRecorder)) {
        if let Some(tap) = &self.0 {
            tap.observe(f);
        }
    }
}

impl Drop for SseRead {
    fn drop(&mut self) {
        self.observe(SseRecorder::stop_reading);
    }
}

/// Read a response that the caller has selected for its SSE parser. Some
/// providers deliver valid frames without a matching text content type.
/// Construct this while the response still belongs to the current attempt.
pub fn upstream_sse_stream(
    mut response: reqwest::Response,
) -> impl Stream<Item = reqwest::Result<Bytes>> {
    if wants_upstream_error_body()
        && !has_content_encoding(response.headers())
        && !crate::response_is_json(&response)
        && !response
            .extensions()
            .get::<Arc<UpstreamBodyTap>>()
            .is_some_and(|body| body.format != UpstreamBodyFormat::Text)
    {
        response = tap_http_response(response, |_| Some(UpstreamBodyFormat::Sse));
    }
    let inferred = !has_content_encoding(response.headers()) && !crate::response_is_json(&response);
    upstream_body_stream(tap_sse(response, inferred))
}

/// Longest [`read_out`] waits for a body's end.
const READ_OUT_TIMEOUT: Duration = Duration::from_secs(1);

/// Read what is left of a stream whose terminal event has arrived, without
/// making the caller wait for it. An HTTP/1.1 connection goes back to the
/// pool only once the body has been read to its end, and the last chunk of a
/// chunked body often arrives a moment after the event that ends the stream.
pub fn read_out(mut stream: impl Stream + Unpin + Send + 'static) {
    tokio::spawn(async move {
        let _ = tokio::time::timeout(READ_OUT_TIMEOUT, async {
            while stream.next().await.is_some() {}
        })
        .await;
    });
}

tokio::task_local! {
    static READS: Arc<AtomicBool>;
}

/// Poll a stream built on an upstream response and set `read` if that took in
/// anything from the upstream, whether or not the stream had an item to give.
pub fn noting_reads<T>(read: &Arc<AtomicBool>, poll: impl FnOnce() -> T) -> T {
    READS.sync_scope(Arc::clone(read), poll)
}

/// Something of the upstream's answer arrived; see [`noting_reads`].
pub fn note_upstream_read() {
    let _ = READS.try_with(|read| read.store(true, std::sync::atomic::Ordering::Relaxed));
}

/// Read the response stream and keep the prefix actually consumed by this
/// attempt, or the latest complete SSE frames. Responses that were never
/// registered have no capture to update.
pub fn upstream_body_stream(
    response: reqwest::Response,
) -> impl Stream<Item = reqwest::Result<Bytes>> {
    let capture = response.extensions().get::<Arc<UpstreamBodyTap>>().cloned();
    let read = SseRead(response.extensions().get::<Arc<SseHttpTap>>().cloned());
    let mut stream = response.bytes_stream();
    futures::stream::poll_fn(move |cx| {
        use std::task::Poll;
        let polled = stream.poll_next_unpin(cx);
        match &polled {
            Poll::Ready(Some(Ok(bytes))) => {
                note_upstream_read();
                if let Some(capture) = &capture {
                    capture.push(bytes);
                }
                read.observe(|recorder| recorder.feed(bytes));
            }
            Poll::Ready(Some(Err(_))) => {
                read.observe(|recorder| recorder.finish(SseEnd::BodyError))
            }
            Poll::Ready(None) => read.observe(|recorder| recorder.finish(SseEnd::Eof)),
            Poll::Pending => {}
        }
        polled
    })
}

pub fn upstream_body(
    response: reqwest::Response,
) -> impl std::future::Future<Output = reqwest::Result<Bytes>> {
    use futures::future::Either;
    if response
        .extensions()
        .get::<Arc<UpstreamBodyTap>>()
        .is_none()
        && response.extensions().get::<Arc<SseHttpTap>>().is_none()
    {
        return Either::Left(response.bytes());
    }
    Either::Right(Box::pin(tapped_upstream_body(response)))
}

async fn tapped_upstream_body(response: reqwest::Response) -> reqwest::Result<Bytes> {
    let mut stream = std::pin::pin!(upstream_body_stream(response));
    let Some(first) = stream.next().await.transpose()? else {
        return Ok(Bytes::new());
    };
    let Some(second) = stream.next().await.transpose()? else {
        return Ok(first);
    };
    let mut body = BytesMut::with_capacity(first.len() + second.len());
    body.extend_from_slice(&first);
    body.extend_from_slice(&second);
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk?);
    }
    Ok(body.freeze())
}

/// Decode just as reqwest's `Response::json` does, with the same error shown
/// to the caller. A serde error may quote response content, so log only the
/// causes of real read errors.
pub fn upstream_json<T: serde::de::DeserializeOwned>(
    response: reqwest::Response,
    started: std::time::Instant,
) -> impl std::future::Future<Output = Result<T, crate::BridgeError>> {
    let body = upstream_body(response);
    async move {
        let body = body
            .await
            .map_err(|e| crate::upstream_body_read_error(&e, started))?;
        crate::json::from_slice(&body).map_err(|_| {
            crate::BridgeError::UpstreamDecode("error decoding response body".to_string())
        })
    }
}

/// Log an error response whose body could not be read. Names the request
/// itself rather than relying on the request span being attached here.
pub fn warn_error_body_unread(status: u16, reason: &str) {
    let request_id = TAP
        .try_with(|tap| tap.request_id.clone())
        .unwrap_or_default();
    tracing::warn!(
        status,
        %request_id,
        %reason,
        "failed to read upstream error response body"
    );
}

/// Whether a route that does not otherwise need a non-2xx body should read it.
pub fn wants_upstream_error_body() -> bool {
    TAP.try_with(|tap| tap.body_cap.is_some()).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_paused_sse_observer_releases_expired_and_revoked_frames() {
        use crate::sse_observe::{SseMode, SseTarget};
        use aisix_core::{ObservabilityExporter, ResourceEntry};
        use std::time::Instant;

        let snapshot = AisixSnapshot::new();
        let exporter: ObservabilityExporter = serde_json::from_value(serde_json::json!({
            "name": "test", "kind": "otlp_http", "endpoint": "http://example.invalid/v1/traces",
        }))
        .unwrap();
        snapshot
            .observability_exporters
            .insert(ResourceEntry::new("id", exporter, 1));
        let live = SnapshotHandle::new(snapshot);
        let full = SseMode::Full { max_bytes: 65_536 };
        let tail = SseMode::Tail {
            max_events: 1,
            max_bytes: 256,
        };
        let expires = SystemTime::now() + Duration::from_millis(80);
        let tap = SseHttpTap::new(
            SseRecorder::new(
                Instant::now(),
                200,
                false,
                false,
                vec![
                    SseTarget {
                        id: "id".into(),
                        revision: 1,
                        mode: full,
                        expires_at: Some(expires),
                    },
                    SseTarget {
                        id: "id".into(),
                        revision: 1,
                        mode: tail,
                        expires_at: None,
                    },
                ],
            ),
            live.clone(),
        );
        tap.feed(b"data: one\n\n");
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                // Read the watcher's state without polling or pruning the recorder.
                if tap
                    .observed
                    .lock()
                    .unwrap()
                    .live
                    .as_ref()
                    .is_some_and(|state| state.deadline.is_none())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the idle observer discarded its expired full capture");
        assert!(tap
            .observed
            .lock()
            .unwrap()
            .recorder
            .as_ref()
            .unwrap()
            .retains_raw());

        live.store(AisixSnapshot::new());
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if tap.observed.lock().unwrap().live.is_none() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the idle observer discarded the revoked tail");
        assert!(!tap
            .observed
            .lock()
            .unwrap()
            .recorder
            .as_ref()
            .unwrap()
            .retains_raw());
        assert!(tap.take().unwrap().frames.is_empty());
    }

    /// The value rules the e2e cannot drive through a real HTTP client:
    /// non-UTF-8 bytes, a value that sanitises to nothing, and the cap.
    #[test]
    fn captured_header_values_follow_the_value_rules() {
        let names: Vec<String> = ["x-a", "x-b", "x-c", "x-d", "x-absent"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut h = http::HeaderMap::new();
        h.append("x-a", "one".parse().unwrap());
        h.append("x-a", "two".parse().unwrap());
        h.append(
            "x-b",
            http::HeaderValue::from_bytes(b"caf\xe9\tbar").unwrap(),
        );
        h.append("x-c", http::HeaderValue::from_bytes(b"\t").unwrap());
        h.append("x-d", "y".repeat(300).parse().unwrap());
        h.append("x-other", "not listed".parse().unwrap());
        let got = capture_header_values(&h, &names);
        assert_eq!(got.get("x-a").map(String::as_str), Some("one, two"));
        assert_eq!(got.get("x-b").map(String::as_str), Some("caf\u{fffd}bar"));
        assert!(
            !got.contains_key("x-c"),
            "a value sanitised to nothing has no key"
        );
        assert_eq!(got["x-d"].chars().count(), 256);
        assert!(!got.contains_key("x-absent"));
        assert!(!got.contains_key("x-other"));
        assert_eq!(got.len(), 3);
    }

    #[tokio::test]
    async fn a_response_is_recorded_only_inside_a_scope() {
        let mut h = http::HeaderMap::new();
        h.insert("x-upstream-id", "u-1".parse().unwrap());
        h.insert("request-id", "req_1".parse().unwrap());
        note_upstream_response(&h);

        let tap = Arc::new(ResponseHeaderTap::new(
            vec!["x-upstream-id".into()],
            None,
            String::new(),
        ));
        scope(tap.clone(), async { note_upstream_response(&h) }).await;
        let got = tap.take();
        assert_eq!(
            got.headers.get("x-upstream-id").map(String::as_str),
            Some("u-1")
        );
        assert_eq!(got.request_id, "req_1");
        assert!(tap.take().is_empty(), "take leaves nothing behind");

        // No exporter asked for a header: the request id is still read.
        let idle = Arc::new(ResponseHeaderTap::new(Vec::new(), None, String::new()));
        scope(idle.clone(), async { note_upstream_response(&h) }).await;
        let got = idle.take();
        assert!(got.headers.is_empty());
        assert_eq!(got.request_id, "req_1");
    }

    #[test]
    fn the_request_id_follows_the_header_preference_order() {
        let mut h = http::HeaderMap::new();
        h.insert("apim-request-id", "apim-1".parse().unwrap());
        assert_eq!(provider_request_id(&h), "apim-1");
        h.insert("x-request-id", "xr-1".parse().unwrap());
        assert_eq!(provider_request_id(&h), "xr-1");
        h.insert("x-request-id", http::HeaderValue::from_static(" "));
        assert_eq!(
            provider_request_id(&h),
            "apim-1",
            "a blank value is skipped"
        );
        assert_eq!(provider_request_id(&http::HeaderMap::new()), "");
    }

    fn take_tapped(body: Arc<UpstreamBodyTap>) -> CapturedUpstreamBody {
        let mut capture = UpstreamResponseCapture {
            body: Some(body),
            ..Default::default()
        };
        capture.take_body().expect("a captured body")
    }

    #[test]
    fn a_successful_stream_keeps_only_its_latest_64_kib_of_frames() {
        let tap = ResponseHeaderTap::new(Vec::new(), Some(1024 * 1024), String::new());
        let body = tap.new_body(true, UpstreamBodyFormat::Sse).unwrap();
        let delta = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            "x".repeat(900)
        );
        for _ in 0..400 {
            body.push(delta.as_bytes());
            let prefix = body.prefix.lock().unwrap();
            assert!(prefix.bytes.len() <= SUCCESS_SSE_TAP_BYTES);
            assert!(prefix.bytes.capacity() <= 2 * SUCCESS_SSE_TAP_BYTES);
        }
        let error = "data: {\"error\":{\"message\":\"upstream failed mid-stream\"}}\n\n";
        body.push(error.as_bytes());
        let captured = take_tapped(body);
        assert!(captured.truncated);
        let deltas = (SUCCESS_SSE_TAP_BYTES - error.len()) / delta.len();
        assert_eq!(captured.bytes, delta.repeat(deltas) + error);
    }

    #[test]
    fn a_terminal_frame_larger_than_the_ring_is_kept_whole_up_to_the_exporter_cap() {
        let cap = 1024 * 1024;
        let tap = ResponseHeaderTap::new(Vec::new(), Some(cap as u32), String::new());
        let body = tap.new_body(true, UpstreamBodyFormat::Sse).unwrap();
        let frame = |text: &str| {
            format!("data: {{\"type\":\"response.output_text.delta\",\"delta\":\"{text}\"}}\n\n")
        };
        let delta = frame(&"x".repeat(900));
        let big = frame(&"y".repeat(200 * 1024));
        for _ in 0..200 {
            body.push(delta.as_bytes());
        }
        // A large frame that is not the last one leaves the ring again, with
        // the allocation it grew while arriving in pieces.
        let (first, rest) = big.as_bytes().split_at(60 * 1024);
        let (second, third) = rest.split_at(55 * 1024);
        for piece in [first, second, third] {
            body.push(piece);
        }
        body.push(delta.as_bytes());
        assert!(body.prefix.lock().unwrap().bytes.capacity() <= SUCCESS_SSE_TAP_BYTES);
        for _ in 0..200 {
            body.push(delta.as_bytes());
            let prefix = body.prefix.lock().unwrap();
            assert!(prefix.bytes.len() <= SUCCESS_SSE_TAP_BYTES);
            assert!(prefix.bytes.capacity() <= 2 * SUCCESS_SSE_TAP_BYTES);
            assert!(prefix.sse.as_ref().unwrap().frame.capacity() <= SUCCESS_SSE_TAP_BYTES);
        }
        let failed = format!(
            "event: response.failed\ndata: {{\"type\":\"response.failed\",\"response\":{{\"output\":\"{}\"}}}}\n\n",
            "z".repeat(300 * 1024)
        );
        body.push(failed.as_bytes());
        let captured = take_tapped(body);
        assert!(captured.truncated);
        assert_eq!(&captured.bytes[..], failed.as_bytes());

        let over = tap.new_body(true, UpstreamBodyFormat::Sse).unwrap();
        over.push(delta.as_bytes());
        over.push(frame(&"w".repeat(cap)).as_bytes());
        let captured = take_tapped(over);
        assert!(captured.truncated);
        assert_eq!(&captured.bytes[..], delta.as_bytes());
    }

    #[test]
    fn other_bodies_keep_the_exporter_cap() {
        let cap = 1024 * 1024;
        let tap = ResponseHeaderTap::new(Vec::new(), Some(cap as u32), String::new());
        let long = "x".repeat(200 * 1024);
        for (success, format) in [
            (true, UpstreamBodyFormat::Text),
            (false, UpstreamBodyFormat::Sse),
        ] {
            let body = tap.new_body(success, format).unwrap();
            assert_eq!(body.cap, cap);
            if format == UpstreamBodyFormat::Text {
                body.push(long.as_bytes());
                assert_eq!(take_tapped(body).bytes.len(), long.len());
            }
        }
    }

    /// How many connections four streamed responses take when the last chunk
    /// of each body arrives after its terminal event.
    async fn connections_for_four_streams(read_the_rest: bool) -> usize {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = accepted.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while socket.read(&mut buf).await.is_ok_and(|n| n > 0) {
                        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\ne\r\ndata: [DONE]\n\n\r\n";
                        let _ = socket.write_all(head.as_bytes()).await;
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        let _ = socket.write_all(b"0\r\n\r\n").await;
                    }
                });
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for _ in 0..4 {
            let response = client.get(&url).send().await.unwrap();
            let mut stream = Box::pin(upstream_sse_stream(response));
            stream.next().await.unwrap().unwrap();
            if read_the_rest {
                read_out(stream);
            } else {
                drop(stream);
            }
            tokio::time::sleep(Duration::from_millis(60)).await;
        }
        accepted.load(std::sync::atomic::Ordering::SeqCst)
    }

    #[tokio::test]
    async fn a_stream_read_out_gives_its_connection_back() {
        assert_eq!(connections_for_four_streams(false).await, 4);
        assert_eq!(connections_for_four_streams(true).await, 1);
    }
}
