//! Restamp the client-facing `model` field onto a native passthrough response.
//!
//! The wire contract is stated once, in [`crate::render`]: `response.model`
//! carries the model name the CALLER addressed — the alias they put on the
//! request — never the upstream provider's own id. That is what makes an
//! alias an alias: the caller names one thing, and every answer they get back
//! names the same thing, whichever provider or routing target actually served
//! it.
//!
//! The bridged dispatch paths satisfy that by construction: they build the
//! client-facing body themselves and stamp the caller's name into it. The
//! NATIVE passthrough paths do not — they forward the upstream's own document,
//! which carries the upstream's own id. This module is where that difference
//! is repaired, so the paths that use it cannot drift apart again.
//!
//! `/v1/fine_tuning/jobs` is deliberately outside the family: its request
//! half forwards the caller's `model` to the provider verbatim, so naming the
//! upstream base model on both halves is the symmetric answer there (#1089).
//!
//! Three shapes, because a native path answers in three:
//!
//! - [`restamp_body`] for a parsed JSON response.
//! - [`restamp_json_bytes`] for a response the path relays as raw bytes
//!   rather than re-serialising (`/v1/rerank`), and for one WebSocket text
//!   frame (`/v1/realtime`).
//! - [`restamp_sse_frame`] for one frame of a streamed response.
//!
//! The last two splice the value through [`crate::json_splice`] rather than
//! re-serialising the document, so every byte the gateway is not deliberately
//! changing — key order, whitespace, number spellings, escape choices —
//! reaches the client exactly as the provider wrote it.
//!
//! All three are deliberately no-ops when the document carries no `model` at
//! the selected path. A response that never had the field does not acquire
//! one.

use std::sync::LazyLock;

use memchr::memmem::Finder;
use serde_json::Value;

use crate::json_splice::{self, PathSeg};

static MODEL_KEY: LazyLock<Finder<'static>> = LazyLock::new(|| Finder::new("\"model\""));
static ESCAPED_KEY: LazyLock<Finder<'static>> = LazyLock::new(|| Finder::new("\\u00"));

/// Whether the JSON in `frame` may have one of `keys`, each given with its
/// quotes and made of ASCII letters, so `\u00..` is the only other way to
/// spell it. Most frames of a stream have none, and finding that out here
/// costs far less than reading the document does.
pub(crate) fn may_have_key(frame: &[u8], keys: &[&Finder<'_>]) -> bool {
    keys.iter()
        .chain([&&*ESCAPED_KEY])
        .any(|key| key.find(frame).is_some())
}

/// Restamp the top-level `model` of a parsed response body.
///
/// Unconditional: whatever the upstream reported is replaced. It must NOT be
/// conditioned on the upstream having echoed the configured `model_name` —
/// that guard is what let the alias leak whenever a provider answered with a
/// different id than the one it was asked for, which is the common case
/// (a dated snapshot id, or a name the provider remaps server-side).
pub(crate) fn restamp_body(body: &mut Value, client_facing_model: &str) {
    if let Some(m) = body.get_mut("model") {
        *m = Value::String(client_facing_model.to_string());
    }
}

/// Restamp the `model` value inside a raw JSON document, byte-preserving.
///
/// For the paths that relay the provider's own bytes instead of
/// re-serialising a parsed body — `/v1/rerank`, and one `/v1/realtime`
/// WebSocket text frame. Returns `None` when the document carries no value
/// at the selected path, or when the scanner refuses it; a `None` caller
/// forwards the original bytes.
pub(crate) fn restamp_json_bytes(
    doc: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Option<Vec<u8>> {
    splice_model_value(doc, selects_model, |_| {
        Some(client_facing_model.to_string())
    })
}

/// Splice new text into the `model` values `selects_model` picks out.
///
/// The one failure policy every caller shares: the scanner fails whole
/// rather than half-rewriting, and a document it cannot read is forwarded
/// verbatim — leaking the upstream id on one frame is a smaller harm than
/// corrupting the stream.
///
/// `rewrite` sees the value as the document wrote it, so a caller that only
/// wants to translate ONE name back (the realtime relay's client-to-upstream
/// direction) answers `None` for every other and leaves those bytes alone.
pub(crate) fn splice_model_value(
    doc: &[u8],
    selects_model: fn(&[PathSeg]) -> bool,
    rewrite: impl FnMut(&str) -> Option<String>,
) -> Option<Vec<u8>> {
    match json_splice::rewrite_string_values(doc, selects_model, rewrite) {
        Ok(Some(bytes)) => Some(bytes),
        Ok(None) => None,
        Err(error) => {
            tracing::debug!(%error, "model restamp skipped; forwarding verbatim");
            None
        }
    }
}

/// Restamp the `model` value inside one SSE frame's `data:` payload.
///
/// `selects_model` selects a value whose key is `model`. Returns the
/// rewritten frame, or `None` when the frame carries no value at the
/// selected path (the common case — most frames in a stream have no
/// `model` at all) or when its payload is not splice-able JSON. A `None`
/// caller forwards the original bytes.
///
/// A frame may spell its payload over SEVERAL `data:` lines, which the
/// event-stream spec joins with `\n` into one document. The splice reads the
/// joined payload — the same one every other consumer reads, via
/// [`crate::redact::data_line_ranges`] — and writes each rewritten line back
/// into the line it came from, so the framing around it survives byte for
/// byte. Reading only the first line left such a frame un-restamped, and the
/// client saw the upstream's own model id (#1105).
pub(crate) fn restamp_sse_frame(
    frame: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Option<Vec<u8>> {
    // At debug level every frame is read, for the line about one that is no
    // valid JSON.
    if !tracing::enabled!(tracing::Level::DEBUG) && !may_have_key(frame, &[&*MODEL_KEY]) {
        return None;
    }
    splice_sse_frame(frame, |payload| {
        restamp_json_bytes(payload, client_facing_model, selects_model)
    })
}

/// Rewrite one SSE frame's joined `data:` payload with `splice`, writing the
/// result back line by line (see [`restamp_sse_frame`]). `None` from
/// `splice`, a `[DONE]` sentinel, or a rewrite that changed the line count
/// forwards the frame unchanged.
pub(crate) fn splice_sse_frame(
    frame: &[u8],
    splice: impl FnOnce(&[u8]) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let ranges = crate::redact::data_line_ranges(frame);
    if ranges.is_empty() {
        return None;
    }
    let mut payload: Vec<u8> = Vec::new();
    for (i, r) in ranges.iter().enumerate() {
        // Separated by POSITION, not by whether anything has been written
        // yet: a frame whose first `data:` line is empty contributes a
        // leading newline, and skipping it would join one line fewer than
        // there are ranges — which the line-count guard below then turns
        // back into the un-restamped frame this fix exists to remove.
        if i > 0 {
            payload.push(b'\n');
        }
        payload.extend_from_slice(&frame[r.clone()]);
    }
    // The terminal `[DONE]` sentinel is not JSON.
    if payload == b"[DONE]" {
        return None;
    }
    let spliced = splice(&payload)?;
    let lines: Vec<&[u8]> = spliced.split(|&b| b == b'\n').collect();
    if lines.len() != ranges.len() {
        // The splice joined lines (a removed member, a value re-encoded on
        // one line): the payload goes out as data lines of its own where the
        // first one stood, never as the frame it replaced. Other lines stay.
        let crlf = frame[ranges[0].end..].starts_with(b"\r\n");
        let sep: &[u8] = if crlf { b"\r\ndata: " } else { b"\ndata: " };
        let mut out = frame[..ranges[0].start].to_vec();
        out.extend_from_slice(&lines.join(sep));
        for pair in ranges.windows(2) {
            // What sits between two data lines, less the second's own prefix.
            let between = &frame[pair[0].end..pair[1].start];
            let mut kept = between.iter().rposition(|&b| b == b'\n').unwrap_or(0);
            if kept > 0 && between[kept - 1] == b'\r' {
                kept -= 1;
            }
            out.extend_from_slice(&between[..kept]);
        }
        out.extend_from_slice(&frame[ranges[ranges.len() - 1].end..]);
        return Some(out);
    }
    let mut out = Vec::with_capacity(frame.len() - payload.len() + spliced.len());
    let mut cursor = 0usize;
    for (r, line) in ranges.iter().zip(lines) {
        out.extend_from_slice(&frame[cursor..r.start]);
        out.extend_from_slice(line);
        cursor = r.end;
    }
    out.extend_from_slice(&frame[cursor..]);
    Some(out)
}

/// Restamp every frame of a COMPLETE, already-buffered SSE document.
///
/// The streaming relays splice frame-by-frame as they drain, but a
/// `buffer_full` output guardrail buffers the whole response and returns it
/// as one body without ever reaching the relay — so that branch needs the
/// same pass applied in one go, or the identical request answers with the
/// upstream id whenever such a guardrail is attached.
pub(crate) fn restamp_sse_buffer(
    buf: &[u8],
    client_facing_model: &str,
    selects_model: fn(&[PathSeg]) -> bool,
) -> Vec<u8> {
    splice_sse_buffer(buf, |payload| {
        restamp_json_bytes(payload, client_facing_model, selects_model)
    })
}

/// [`splice_sse_frame`] over every frame of a COMPLETE SSE document,
/// including a final frame the upstream never terminated.
pub(crate) fn splice_sse_buffer(
    buf: &[u8],
    mut splice: impl FnMut(&[u8]) -> Option<Vec<u8>>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len());
    let mut rest = buf;
    while let Some(end) = aisix_gateway::sse::find_frame_end(rest) {
        let (frame, tail) = rest.split_at(end);
        match splice_sse_frame(frame, &mut splice) {
            Some(rewritten) => out.extend_from_slice(&rewritten),
            None => out.extend_from_slice(frame),
        }
        rest = tail;
    }
    // The document is COMPLETE, so a trailing fragment is not a frame still
    // arriving — it is a final frame the upstream never terminated, and it is
    // the one carrying `response.completed` when a provider omits the last
    // blank line. Splice it too. (The streaming relays are the opposite case
    // and must keep holding their tail: more bytes may still come.) The other
    // readers of this same buffer parse it line-by-line, so they already see
    // this frame; skipping it here would make the echo the only thing that
    // misses it.
    match splice_sse_frame(rest, &mut splice) {
        Some(rewritten) => out.extend_from_slice(&rewritten),
        None => out.extend_from_slice(rest),
    }
    out
}

/// A `model` at the document's TOP level.
///
/// The shape `/v1/rerank` answers in: among the supported rerank backends
/// only Jina's response names a model, and it names it here. The Cohere and
/// OpenAI-compatible shapes carry none, so the splice is a no-op on them
/// rather than inventing the field.
///
/// Depth-exact, so a `model` nested inside a result or a `meta` block — not
/// the caller-facing field — is left alone.
pub(crate) fn top_level_model(path: &[PathSeg]) -> bool {
    path.len() == 1 && path[0].is_key("model")
}

/// `session.model` on a Realtime `session.created` / `session.updated` frame.
///
/// Those two are the only Realtime server events that name a model: the
/// Response object a `response.created` / `response.done` frame carries has
/// no `model` field at all.
///
/// Depth-exact for a second reason here. A session's audio config can name a
/// SEPARATE transcription model at
/// `session.audio.input.transcription.model`, which the client chose itself
/// and the gateway never aliased — restamping that one would rename a model
/// the caller is entitled to see.
pub(crate) fn realtime_session_model(path: &[PathSeg]) -> bool {
    path.len() == 2 && path[0].is_key("session") && path[1].is_key("model")
}

/// The transcription model a Realtime session names, in the GA and in the beta
/// spelling. In a transcription session it is the session's one model.
pub(crate) fn realtime_transcription_model(path: &[PathSeg]) -> bool {
    let is = |keys: &[&str]| {
        path.len() == keys.len() && path.iter().zip(keys).all(|(seg, key)| seg.is_key(key))
    };
    is(&["session", "audio", "input", "transcription", "model"])
        || is(&["session", "input_audio_transcription", "model"])
}

/// `message.model` on an Anthropic `message_start` frame.
///
/// The path alone identifies the frame: `message_start` is the only Anthropic
/// event whose payload nests a `message` object, so no type check is needed.
pub(crate) fn anthropic_message_model(path: &[PathSeg]) -> bool {
    path.len() == 2 && path[0].is_key("message") && path[1].is_key("model")
}

/// `response.model` on a Responses-API snapshot frame.
///
/// Exact-depth, so it selects the six events that carry a whole `response`
/// object — `response.created` / `.in_progress` / `.completed` /
/// `.incomplete` / `.failed` / `.queued` — and nothing nested deeper inside
/// one (an output item, a tool definition).
pub(crate) fn responses_snapshot_model(path: &[PathSeg]) -> bool {
    path.len() == 2 && path[0].is_key("response") && path[1].is_key("model")
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_splice_that_joins_lines_is_laid_over_data_lines_of_its_own() {
        for (frame, want) in [
            (
                &b"id: 7\ndata: {\"a\":1,\ndata: \"b\":2}\n\n"[..],
                &b"id: 7\ndata: {\"a\":1}\n\n"[..],
            ),
            (
                &b"data: {\"a\":1,\r\n: c\r\ndata: \"b\":2}\r\n\r\n"[..],
                &b"data: {\"a\":1}\r\n: c\r\n\r\n"[..],
            ),
            (
                &b"data: {\"a\":\ndata: 1,\ndata: \"b\":2}\n\n"[..],
                &b"data: {\"a\":\ndata: 1}\n\n"[..],
            ),
        ] {
            let out = super::splice_sse_frame(frame, |p| {
                let s = String::from_utf8_lossy(p);
                Some(s.replace(",\n\"b\":2", "").into_bytes())
            })
            .expect("spliced");
            assert_eq!(String::from_utf8_lossy(&out), String::from_utf8_lossy(want));
        }
    }

    use super::*;
    use crate::test_log::logs_at;

    #[test]
    fn may_have_key_sees_every_spelling_of_a_key_and_no_text() {
        let has = |frame: &[u8]| may_have_key(frame, &[&*MODEL_KEY]);
        for frame in [
            &br#"data: {"message":{"model":"m"}}"#[..],
            br#"data: {"message" : { "model" : "m"}}"#,
            br#"data: {"message":{"\u006dodel":"m"}}"#,
            br#"data: {"message":{"mode\u006C":"m"}}"#,
        ] {
            assert!(has(frame), "{}", String::from_utf8_lossy(frame));
        }
        for frame in [
            &br#"data: {"type":"content_block_delta","delta":{"text":"the \"model\" is"}}"#[..],
            br#"data: {"models":["a"],"my_model":1,"text":"\u4f60 model"}"#,
            b"event: ping",
        ] {
            assert!(!has(frame), "{}", String::from_utf8_lossy(frame));
        }
    }

    #[test]
    fn restamp_sse_frame_finds_an_escaped_key() {
        let frame = b"data: {\"message\":{\"\\u006dodel\":\"up\",\"a\\nb\":1}}\n\n";
        // At debug level the search does not decide.
        let (out, _) = logs_at(tracing::Level::INFO, || {
            restamp_sse_frame(frame, "alias", anthropic_message_model)
        });
        assert_eq!(
            out.as_deref(),
            Some(&b"data: {\"message\":{\"\\u006dodel\":\"alias\",\"a\\nb\":1}}\n\n"[..]),
        );
    }

    #[test]
    fn restamp_sse_frame_names_an_unreadable_frame_at_debug_level_only() {
        let unreadable = b"data: {\"type\":\"content_block_delta\",\n\n";
        for (level, lines) in [(tracing::Level::DEBUG, 1), (tracing::Level::INFO, 0)] {
            let (out, logs) = logs_at(level, || {
                restamp_sse_frame(unreadable, "alias", anthropic_message_model)
            });
            assert!(out.is_none());
            assert_eq!(
                logs.matches("model restamp skipped").count(),
                lines,
                "{logs}"
            );
        }
    }

    #[test]
    fn restamp_body_replaces_whatever_the_upstream_reported() {
        // The upstream answered with a dated snapshot id, not the name it was
        // asked for. The caller still addressed `ds-native`.
        let mut body = serde_json::json!({"id": "msg_1", "model": "deepseek-v4-flash"});
        restamp_body(&mut body, "ds-native");
        assert_eq!(body["model"], "ds-native");
    }

    #[test]
    fn restamp_body_does_not_invent_the_field() {
        let mut body = serde_json::json!({"input_tokens": 7});
        restamp_body(&mut body, "ds-native");
        assert!(body.get("model").is_none());
    }

    #[test]
    fn restamp_sse_frame_rewrites_message_start_and_leaves_the_rest_byte_identical() {
        let frame = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-x-20250101\",\"usage\":{\"input_tokens\":1e2}}}\n\n";
        let out = restamp_sse_frame(frame, "my-claude", anthropic_message_model)
            .expect("message_start carries message.model");
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("\"model\":\"my-claude\""));
        // Everything outside the spliced value survives as written — the
        // event line, the key order, and the number spelling a
        // `serde_json` round-trip would have canonicalised to `100.0`.
        assert!(out.starts_with("event: message_start\ndata: {\"type\":\"message_start\""));
        assert!(out.contains("\"input_tokens\":1e2"));
        assert!(out.ends_with("}}}\n\n"));
    }

    /// #1105: one JSON document written over several `data:` lines is
    /// still one payload — the spec joins them with `\n`. Reading only the
    /// first line left the frame un-parseable, so it forwarded verbatim and
    /// the client saw the upstream's own model id instead of the alias it
    /// addressed.
    #[test]
    fn restamp_sse_frame_rewrites_a_payload_split_over_several_data_lines() {
        let frame = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\n\
                      data: \"model\":\"claude-x-20250101\",\"usage\":{\"input_tokens\":1e2}}}\n\n";
        let out = restamp_sse_frame(frame, "my-claude", anthropic_message_model)
            .expect("a multi-line message_start still carries message.model");
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("\"model\":\"my-claude\""), "{out}");
        assert!(!out.contains("claude-x-20250101"), "{out}");
        // The framing survives: both `data:` lines stay lines, and every
        // byte the splice did not replace is as the provider wrote it.
        assert_eq!(out.matches("\ndata: ").count(), 2, "{out}");
        assert!(out.starts_with("event: message_start\ndata: {\"type\":\"message_start\""));
        assert!(out.contains("\"input_tokens\":1e2"));
        assert!(out.ends_with("}}}\n\n"));
    }

    /// A frame that opens with an EMPTY `data:` line still joins to the
    /// payload every other reader sees, so it restamps like any other.
    #[test]
    fn restamp_sse_frame_rewrites_a_payload_whose_first_data_line_is_empty() {
        let frame = b"event: message_start\ndata:\n\
                      data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-x\"}}\n\n";
        let out = restamp_sse_frame(frame, "my-claude", anthropic_message_model)
            .expect("the empty first line is part of the payload, not a reason to skip it");
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("\"model\":\"my-claude\""), "{out}");
        assert!(
            out.starts_with("event: message_start\ndata:\ndata: "),
            "{out}"
        );
        // And the joined payload is exactly what every other consumer reads.
        assert_eq!(
            crate::redact::frame_payload(frame).as_deref(),
            Some("\n{\"type\":\"message_start\",\"message\":{\"model\":\"claude-x\"}}"),
        );
    }

    /// The same frame, restamped from the buffered pass rather than the
    /// streaming relay — a block-capable output guardrail takes that branch.
    #[test]
    fn restamp_sse_buffer_rewrites_a_payload_split_over_several_data_lines() {
        let buf = b"event: response.created\ndata: {\"type\":\"response.created\",\n\
                    data: \"response\":{\"model\":\"up-1\"}}\n\n\
                    data: [DONE]\n\n";
        let out = String::from_utf8(restamp_sse_buffer(
            buf,
            "my-alias",
            responses_snapshot_model,
        ))
        .unwrap();
        assert!(out.contains("\"model\":\"my-alias\""), "{out}");
        assert!(!out.contains("up-1"), "{out}");
        assert!(out.ends_with("data: [DONE]\n\n"), "{out}");
    }

    #[test]
    fn restamp_sse_frame_skips_frames_without_the_path() {
        // `message_delta` has no `message` object; `content_block_delta` has
        // no model anywhere. Both forward verbatim.
        for frame in [
            &b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":9}}\n\n"[..],
            &b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\n"[..],
            &b"data: [DONE]\n\n"[..],
        ] {
            assert!(restamp_sse_frame(frame, "my-claude", anthropic_message_model).is_none());
        }
    }

    #[test]
    fn restamp_sse_buffer_rewrites_every_snapshot_frame_and_preserves_the_rest() {
        let buf = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"model\":\"up-1\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"model\":\"up-1\",\"usage\":{\"input_tokens\":1}}}\n\n",
            "data: [DONE]\n\n",
        )
        .as_bytes();
        let out =
            String::from_utf8(restamp_sse_buffer(buf, "alias", responses_snapshot_model)).unwrap();
        assert_eq!(out.matches("\"model\":\"alias\"").count(), 2);
        assert!(!out.contains("up-1"));
        // Untouched frames survive byte-for-byte, terminator included.
        assert!(
            out.contains("data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n")
        );
        assert!(out.ends_with("data: [DONE]\n\n"));
    }

    /// The no-match path must be an identity function on bytes: this runs
    /// over a whole buffered response, so anything it perturbs reaches the
    /// client. Includes shapes the frame walk could mishandle — an empty
    /// buffer, a lone unterminated fragment, and a final frame whose
    /// terminator is missing.
    #[test]
    fn restamp_sse_buffer_is_byte_identity_when_nothing_matches() {
        for buf in [
            &b""[..],
            &b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n"[..],
            &b"event: ping\ndata: {}\n\ndata: [DONE]\n\n"[..],
            // No terminator at all, and nothing to match inside it.
            &b"data: {\"type\":\"response.created\""[..],
            // A complete frame followed by an unterminated remainder.
            &b"data: {\"a\":1}\n\ndata: {\"b\":2"[..],
            // CRLF framing.
            &b"event: x\r\ndata: {\"a\":1}\r\n\r\n"[..],
        ] {
            assert_eq!(
                restamp_sse_buffer(buf, "alias", responses_snapshot_model),
                buf.to_vec(),
                "no match must not perturb a byte: {:?}",
                String::from_utf8_lossy(buf),
            );
        }
    }

    /// A provider that omits the final blank line still gets its last frame
    /// restamped. That frame is `response.completed` — the one an SDK builds
    /// its final Response object from — so skipping it would leak the
    /// upstream id on exactly the event that matters most, and only when a
    /// buffering guardrail is attached.
    #[test]
    fn restamp_sse_buffer_splices_a_final_frame_that_was_never_terminated() {
        let buf = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"model\":\"up-1\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"model\":\"up-1\"}}",
        )
        .as_bytes();
        let out =
            String::from_utf8(restamp_sse_buffer(buf, "alias", responses_snapshot_model)).unwrap();
        assert_eq!(out.matches("\"model\":\"alias\"").count(), 2);
        assert!(
            !out.contains("up-1"),
            "the unterminated final frame too: {out}"
        );
        // Still no terminator invented for it.
        assert!(out.ends_with("}}"));
    }

    /// The first depth-1 predicate in production code (`/v1/rerank`). The
    /// depth-2 ones above cannot exercise a top-level match, so this pins it
    /// directly rather than assuming the walker offers a root-level value
    /// the same way it offers a nested one.
    #[test]
    fn top_level_predicate_selects_the_root_model_only() {
        // A Jina rerank response: the model is named at the root.
        let body = br#"{"model":"jina-reranker-v2-base-multilingual","results":[{"index":0,"relevance_score":0.9}],"usage":{"total_tokens":11}}"#;
        let out = restamp_json_bytes(body, "my-reranker", top_level_model)
            .expect("a top-level `model` is selected");
        let out = String::from_utf8(out).unwrap();
        assert!(out.starts_with(r#"{"model":"my-reranker","results":"#));
        // Everything outside the replaced value is byte-identical, the
        // score's spelling included.
        assert!(out.contains(r#""relevance_score":0.9"#));
        assert!(out.ends_with(r#""usage":{"total_tokens":11}}"#));

        // A Cohere-shape response names no model — nothing to rewrite, and
        // the field is not invented.
        assert!(restamp_json_bytes(
            br#"{"id":"rr-1","results":[{"index":0}]}"#,
            "my-reranker",
            top_level_model,
        )
        .is_none());

        // A `model` nested anywhere deeper is NOT the caller-facing field.
        assert!(restamp_json_bytes(
            br#"{"results":[{"model":"aux"}],"meta":{"model":"aux"}}"#,
            "my-reranker",
            top_level_model,
        )
        .is_none());
    }

    #[test]
    fn realtime_predicate_selects_the_session_model_only() {
        let frame = br#"{"type":"session.created","event_id":"e1","session":{"id":"sess_1","model":"gpt-realtime-2026-01-01","output_modalities":["audio"]}}"#;
        let out = restamp_json_bytes(frame, "my-realtime", realtime_session_model)
            .expect("session.created carries session.model");
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains(r#""model":"my-realtime""#));
        assert!(out.starts_with(r#"{"type":"session.created","event_id":"e1""#));
        assert!(out.ends_with(r#""output_modalities":["audio"]}}"#));

        // The transcription model the CLIENT configured sits deeper and is
        // not an alias the gateway handed out — leave it as written.
        assert!(restamp_json_bytes(
            br#"{"type":"session.updated","session":{"audio":{"input":{"transcription":{"model":"gpt-4o-transcribe"}}}}}"#,
            "my-realtime",
            realtime_session_model,
        )
        .is_none());

        // A `response.done` frame names no model at all.
        assert!(restamp_json_bytes(
            br#"{"type":"response.done","response":{"id":"resp_1","usage":{"input_tokens":9}}}"#,
            "my-realtime",
            realtime_session_model,
        )
        .is_none());
    }

    /// The reverse direction the realtime relay uses on its way UP: only the
    /// alias the gateway handed out is translated back, so a client naming
    /// anything else still reaches the upstream with its own words.
    #[test]
    fn splice_model_value_rewrites_only_what_the_closure_answers_for() {
        let update = |model: &str| {
            format!(
                r#"{{"type":"session.update","session":{{"model":"{model}","voice":"alloy"}}}}"#
            )
        };
        let translate = |v: &str| (v == "my-realtime").then(|| "gpt-realtime".to_string());

        let out = splice_model_value(
            update("my-realtime").as_bytes(),
            realtime_session_model,
            translate,
        )
        .expect("the alias is translated back");
        assert!(String::from_utf8(out)
            .unwrap()
            .contains(r#""model":"gpt-realtime""#));

        assert!(splice_model_value(
            update("some-other-model").as_bytes(),
            realtime_session_model,
            translate,
        )
        .is_none());
    }

    #[test]
    fn responses_predicate_selects_the_snapshot_frames_only() {
        let snapshot = b"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o-mini-2024-07-18\"}}\n\n";
        let out = restamp_sse_frame(snapshot, "gpt4o-mini", responses_snapshot_model)
            .expect("response.completed carries response.model");
        assert!(String::from_utf8(out)
            .unwrap()
            .contains("\"model\":\"gpt4o-mini\""));

        // A model named deeper inside the response object is NOT the
        // caller-facing field and must not be touched.
        let nested = b"data: {\"type\":\"response.output_item.done\",\"item\":{\"model\":\"whisper-1\"}}\n\n";
        assert!(restamp_sse_frame(nested, "gpt4o-mini", responses_snapshot_model).is_none());
        let deep = b"data: {\"type\":\"response.completed\",\"response\":{\"tools\":[{\"model\":\"aux\"}]}}\n\n";
        assert!(restamp_sse_frame(deep, "gpt4o-mini", responses_snapshot_model).is_none());
    }

    /// A bare `\r` ends a line too: a CR-framed document is framed and
    /// restamped, and its bytes around the spliced value survive.
    #[test]
    fn restamp_sse_buffer_reads_a_cr_framed_document() {
        let buf = b"event: response.created\rdata: {\"type\":\"response.created\",\"response\":{\"model\":\"up-1\"}}\r\rdata: [DONE]\r\r";
        let out = restamp_sse_buffer(buf, "alias", responses_snapshot_model);
        assert_eq!(
            out,
            b"event: response.created\rdata: {\"type\":\"response.created\",\"response\":{\"model\":\"alias\"}}\r\rdata: [DONE]\r\r"
        );
    }
}
