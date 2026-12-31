//! aisix-gateway — the Hub-and-Bridge core.
//!
//! This crate holds the provider-agnostic primitives shared by every
//! `aisix-provider-*` crate and by the proxy router:
//!
//! - [`chat`] — normalised `ChatFormat`, `ChatMessage`, `ChatResponse`,
//!   streaming `ChatChunk`, and the usage/finish-reason taxonomy.
//! - [`bridge`] — the `Bridge` trait every provider implements, plus
//!   `BridgeContext` and typed `BridgeError` with stable HTTP status
//!   mapping.
//! - [`hub`] — a small registry keyed on [`aisix_core::models::Provider`]
//!   that dispatches `ChatFormat` to the right `Bridge`.
//! - [`sse`] — a provider-agnostic SSE line decoder. Bridges that stream
//!   over SSE feed it raw bytes and pull typed events back out.
//! - [`structured_output`] — the `response_format` translation pieces
//!   every bridge shares: the schema extraction, the two schema
//!   normalisations and the schema limits.
//! - [`credential`] — cache keys for credential-derived upstream tokens.
//! - [`upstream_http`] — connection-layer settings every provider client
//!   shares (connect timeout, TCP keepalive, pool expiry) plus the
//!   cause-chain rendering for transport errors.
//!
//! Request/response translation lives in the provider crates; this crate
//! owns only what all of them must agree on.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

#[cfg(feature = "aws")]
pub mod aws_auth;
pub mod body_overrides;
pub mod bridge;
pub mod chat;
pub mod content_part;
pub mod conversation_fields;
pub mod credential;
pub mod dns_cache;
pub mod gemini;
pub mod headroom;
pub mod hub;
pub mod instructions;
pub mod json;
pub mod json_keep;
pub mod media_fetch;
pub mod reasoning_envelope;
pub mod reasoning_state;
pub mod response_tap;
pub mod shared_fetch;
#[cfg(feature = "sigv4")]
pub mod sigv4;
pub mod sse;
pub mod sse_observe;
pub mod ssrf;
pub mod structured_output;
pub mod tls_policy;
pub mod token_cache;
pub mod tool_calls;
pub mod upstream_dial;
pub mod upstream_headers;
pub mod upstream_http;
pub mod upstream_tls;
pub mod url_cache;

pub use bridge::{
    capture_in_band_error, capture_in_band_error_value, capture_upstream_error_http,
    content_type_is_json, decode_success_body, error_document, in_band_error_body,
    in_band_error_in_body, in_band_error_reported, parse_retry_after, read_body_capped,
    response_is_json, truncate_lossy, upstream_error_message, upstream_error_within,
    upstream_status_of_body, upstream_status_parsed_from_response, Bridge, BridgeCapability,
    BridgeContext, BridgeError, ChatChunkStream, ChatText, ChatTextNeeds, GeminiAction,
    NativeMessages, UpstreamErrorBody, UpstreamErrorView, UpstreamWire,
    MAX_UPSTREAM_ERROR_BODY_BYTES, MAX_UPSTREAM_ERROR_MESSAGE_BYTES,
};
pub use chat::{
    broken_off_error, choice_failure, CacheCreationTtl, ChatChunk, ChatDelta, ChatFormat,
    ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Logprobs, ModalityTokens,
    OpenAiUsageDetails, ReportedCounts, Role, ServiceTier, TokenInput, UsageStats,
};
pub use credential::credential_fingerprint;
pub use hub::{upstream_protocol, Hub, UPSTREAM_PROTOCOL_UNKNOWN};
pub use response_tap::{
    capture_header_values, note_upstream_error_body, note_upstream_response,
    protect_upstream_output, provider_request_id, read_out, tap_upstream_body,
    tap_upstream_response, upstream_body, upstream_body_stream, upstream_json, upstream_sse_stream,
    wants_upstream_error_body, warn_error_body_unread, CapturedUpstreamBody, ResponseHeaderTap,
    UpstreamBodyFormat, UpstreamBodyTap, UpstreamResponseCapture, PROVIDER_REQUEST_ID_HEADERS,
};
pub use sse::{SseDecoder, SseEvent, SseFrameTooLarge};
pub use structured_output::{
    apply_schema_limits, close_object_schemas, json_schema_from_response_format,
    seal_object_schemas, SchemaLimits, ANTHROPIC_SCHEMA_LIMITS,
};
pub use upstream_headers::{
    apply_request_headers, client_header_forwardable, header_forward_blocked,
    resolve_default_headers, resolve_extra_headers, CallerIdentity, ForwardedClientHeaders,
    UpstreamHeaderContext,
};
pub use upstream_http::{
    classify_send_error, client_builder, error_with_causes, json_body, log_body_read_causes,
    redact_url, send_error, transport_error_message, upstream_body_lost, upstream_body_read_error,
    UpstreamHttpConfig,
};
pub use upstream_tls::TlsSettings;
