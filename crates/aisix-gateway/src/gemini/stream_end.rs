//! When a close-delimited Gemini stream may end without TLS `close_notify`.
//!
//! Some HTTPS peers answer `streamGenerateContent?alt=sse` as an HTTP/1.1
//! body delimited by connection close, then close TCP without the TLS
//! `close_notify` alert. The body then reads as an unexpected EOF. Every
//! route that reads a Gemini stream treats that EOF as the normal end once
//! the stream is complete: each requested candidate finished, or the
//! provider blocked the prompt, with the full usage reported. Before that
//! point, the EOF stays a transport error.

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use aisix_core::models::provider_key::UpstreamConnection;
use http::{header, HeaderMap, HeaderValue, Version};
use serde::Deserialize;
use serde_json::Value;

use crate::url_cache::EndpointUrl;
use crate::SseDecoder;

use super::GeminiUsageMetadata;

/// The client retained the upstream HTTP framing headers for this request.
#[derive(Clone, Copy)]
pub struct PreservedHttpFraming {
    expected_candidates: NonZeroU32,
}

/// Prepare a streaming Gemini request so its response framing stays
/// readable. Returns the client to send it on and the marker to put on the
/// successful response's extensions; `None` leaves the request as it was.
///
/// `body` is the final upstream body, after the provider key's overrides.
pub fn preserve_stream_framing(
    url: &EndpointUrl,
    headers: &mut HeaderMap,
    body: &Value,
    conn: Option<&UpstreamConnection>,
) -> Option<(reqwest::Client, PreservedHttpFraming)> {
    let https = matches!(url, EndpointUrl::Parsed(url) if url.scheme() == "https");
    let identity = headers.get(header::ACCEPT_ENCODING).is_none_or(|value| {
        value
            .as_bytes()
            .trim_ascii()
            .eq_ignore_ascii_case(b"identity")
    });
    if !https || !identity {
        return None;
    }
    let expected_candidates = expected_candidates(body)?;
    // Automatic decompression removes the original Content-Length.
    headers
        .entry(header::ACCEPT_ENCODING)
        .or_insert(HeaderValue::from_static("identity"));
    Some((
        crate::upstream_tls::uncompressed_stream_client_for_provider_key(conn),
        PreservedHttpFraming {
            expected_candidates,
        },
    ))
}

fn expected_candidates(body: &Value) -> Option<NonZeroU32> {
    // ProtoJSON parsers accept the proto field name as well as its lowerCamelCase name.
    fn field<'a>(object: &'a Value, camel: &str, snake: &str) -> Option<&'a Value> {
        object.get(camel).or_else(|| object.get(snake))
    }
    if body.get("generationConfig").is_some() && body.get("generation_config").is_some() {
        return None;
    }
    let Some(config) =
        field(body, "generationConfig", "generation_config").filter(|config| !config.is_null())
    else {
        return Some(NonZeroU32::MIN);
    };
    if !config.is_object()
        || (config.get("candidateCount").is_some() && config.get("candidate_count").is_some())
    {
        return None;
    }
    let Some(count) = field(config, "candidateCount", "candidate_count").filter(|n| !n.is_null())
    else {
        return Some(NonZeroU32::MIN);
    };
    let count = count.as_f64().or_else(|| count.as_str()?.parse().ok())?;
    let integer = count as u32;
    if count == f64::from(integer) {
        NonZeroU32::new(integer)
    } else {
        None
    }
}

/// Tracks whether a Gemini stream is complete, for a response sent with
/// [`preserve_stream_framing`] that turned out close-delimited. For any
/// other response it never tolerates an error.
#[derive(Default)]
pub struct StreamEnd {
    expected: Option<NonZeroU32>,
    finished: BTreeMap<u32, bool>,
    saw_candidate: bool,
    saw_prompt_block: bool,
    complete: bool,
}

impl StreamEnd {
    pub fn for_response(response: &reqwest::Response) -> Self {
        let expected = response
            .extensions()
            .get::<PreservedHttpFraming>()
            .filter(|_| {
                response.url().scheme() == "https"
                    && is_close_delimited(response.version(), response.headers())
            })
            .map(|framing| framing.expected_candidates);
        Self {
            expected,
            finished: BTreeMap::new(),
            saw_candidate: false,
            saw_prompt_block: false,
            complete: false,
        }
    }

    /// Observe one SSE `data` payload, in stream order.
    pub fn observe(&mut self, data: &str) {
        let Some(expected) = self.expected else {
            return;
        };
        let Ok(frame) = serde_json::from_str::<Frame>(data) else {
            self.complete = false;
            return;
        };
        let reports_full_usage = frame.usage_metadata.as_ref().is_some_and(|usage| {
            usage.prompt_token_count.is_some()
                && usage.candidates_token_count.is_some()
                && usage.total_token_count > 0
        });
        self.saw_candidate |= !frame.candidates.is_empty();
        self.saw_prompt_block |= frame
            .prompt_feedback
            .as_ref()
            .is_some_and(|f| f.block_reason.is_some());
        // Proto3 JSON omits a zero `index`, so where any candidate names
        // one, an unnamed candidate is choice 0.
        let indexed = frame.candidates.iter().any(|c| c.index.is_some());
        for (position, candidate) in frame.candidates.iter().enumerate() {
            let fallback = if indexed { 0 } else { position as u32 };
            let finished = candidate
                .finish_reason
                .as_deref()
                .is_some_and(|reason| !reason.is_empty() && reason != "FINISH_REASON_UNSPECIFIED");
            *self
                .finished
                .entry(candidate.index.unwrap_or(fallback))
                .or_default() |= finished;
        }
        // A blocked prompt is answered in full by its feedback, with no
        // candidate count to report.
        self.complete = if self.saw_prompt_block {
            !self.saw_candidate
        } else {
            reports_full_usage && self.finished_candidates(expected)
        };
    }

    fn finished_candidates(&self, expected: NonZeroU32) -> bool {
        let count = expected.get();
        self.finished.len() == count as usize
            && self
                .finished
                .last_key_value()
                .is_some_and(|(&index, _)| index == count - 1)
            && self.finished.values().all(|finished| *finished)
    }

    /// Whether `err`, read from the body after the frames observed so far,
    /// is the normal end of the stream.
    pub fn tolerates(&self, err: &reqwest::Error, decoder: &SseDecoder) -> bool {
        self.tolerates_at(err, decoder.at_frame_boundary())
    }

    /// [`Self::tolerates`] for a reader that splits the frames itself;
    /// `at_frame_boundary` says nothing of a frame is buffered.
    pub fn tolerates_at(&self, err: &reqwest::Error, at_frame_boundary: bool) -> bool {
        self.complete
            && at_frame_boundary
            && crate::upstream_http::transport_has_io_kind(err, std::io::ErrorKind::UnexpectedEof)
    }
}

fn is_close_delimited(version: Version, headers: &HeaderMap) -> bool {
    version == Version::HTTP_11
        && !headers.contains_key(header::CONTENT_LENGTH)
        && !headers.contains_key(header::TRANSFER_ENCODING)
        && !crate::response_tap::has_content_encoding(headers)
        && headers.get_all(header::CONNECTION).iter().any(|value| {
            value.to_str().is_ok_and(|tokens| {
                tokens
                    .split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("close"))
            })
        })
}

#[derive(Deserialize)]
struct Frame {
    #[serde(default)]
    candidates: Vec<Candidate>,
    #[serde(default, rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(default, rename = "promptFeedback")]
    prompt_feedback: Option<PromptFeedback>,
}

#[derive(Deserialize)]
struct Candidate {
    #[serde(default)]
    index: Option<u32>,
    #[serde(default, rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct PromptFeedback {
    #[serde(default, rename = "blockReason")]
    block_reason: Option<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclean_close_requires_unencoded_close_delimited_http_11() {
        let mut headers = HeaderMap::new();
        assert!(!is_close_delimited(Version::HTTP_11, &headers));
        headers.insert(header::CONNECTION, "keep-alive, Close".parse().unwrap());
        assert!(is_close_delimited(Version::HTTP_11, &headers));
        assert!(!is_close_delimited(Version::HTTP_2, &headers));
        headers.insert(header::CONTENT_ENCODING, "identity".parse().unwrap());
        assert!(is_close_delimited(Version::HTTP_11, &headers));
        headers.insert(header::CONTENT_ENCODING, "gzip".parse().unwrap());
        assert!(!is_close_delimited(Version::HTTP_11, &headers));
    }
}
