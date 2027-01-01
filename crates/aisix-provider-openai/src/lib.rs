//! aisix-provider-openai — OpenAI provider [`OpenAiBridge`] impl.
//!
//! This crate is also the transport used by other OpenAI-compatible
//! upstreams (DeepSeek today, Gemini's OpenAI-compat endpoint later).
//! Those provider crates can wrap [`OpenAiBridge`] with their own
//! `api_base` and metrics label rather than duplicating the transport.
//!
//! See the `Bridge` trait in `aisix-gateway` for the contract this crate
//! implements against.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

mod bridge;
pub mod cohere;
pub mod overrides;
pub mod reasoning;
pub mod relay;
pub mod remote_media;
pub mod wire;

pub use bridge::{
    close_strict_response_format_schema, held_route_http_error, parse_openai_error_envelope,
    request_bytes, unrewritten_chat_body, OpenAiBridge, WithModel, OPENAI_DEFAULT_BASE,
};
