//! Admission of JSON request bodies by the memory they take once parsed.
//!
//! What a JSON body costs has little to do with its length: a long text
//! parses to about its own size, a list of small values to many times its
//! own. The byte limit (`request_body_limit_bytes`) cannot tell the two
//! apart, so every route that parses a JSON request body passes it through
//! [`admit`] first, itself or through the [`AdmittedBytes`] and
//! [`AdmittedJson`] extractors. One scan of the raw bytes estimates what the
//! parsed request takes beyond its text ([`estimate`]). A request that is not
//! small is charged that much of the process's [`JsonMemory`] until its
//! response starts, and what a streamed response still needs until it ends.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{FromRequest, Request};
use axum::http::{header, HeaderMap};
use axum::Json;
use serde::de::DeserializeOwned;

use crate::error::ProxyError;
use crate::state::ProxyState;

/// All requests together may be charged one part in this many of the
/// process's memory limit. The rest is for what the estimate leaves out: the
/// text of the bodies and of its copies, the responses, the gateway itself.
const MEMORY_SHARE: u64 = 2;

/// A request estimated at no more than this is small: it is always admitted,
/// and takes no room from the others. A coding agent's session filling a
/// 200k-token context, 60 tool definitions included, is estimated at about
/// this much.
const SMALL_BYTES: u64 = 16 * 1024 * 1024;

/// So is one estimated at no more than one part in this many of the memory
/// limit, however large that is: small requests alone fill the memory only
/// when that many are in progress at once.
const SMALL_SHARE: u64 = 64;

/// What a request that finds no room is told to wait. Nothing says when the
/// requests in its way will end, so it is short enough for a client's own
/// retries to look again a few times.
pub(crate) const RETRY_AFTER_SECS: u64 = 5;

/// What each token of a JSON document outside its strings costs in one
/// parsed copy, as `serde_json` allocates it. An object is a B-tree node of
/// 632 bytes, which holds 11 members; the nodes for any further members may
/// be half empty. An array starts with four 32-byte slots, doubles as it
/// fills, and holds the old buffer beside the new one while it moves. A
/// string has an allocation of its own, of 16 bytes when it is short.
const OBJECT_BYTES: u64 = 640;
const ARRAY_BYTES: u64 = 128;
const COMMA_BYTES: u64 = 112;
const COLON_BYTES: u64 = 48;

/// Copies of the document a string holds, where a conversion parses it.
const TEXT_COPIES: u64 = 3;

/// Copies more that a request needs which a guardrail has compressed elsewhere
/// ([`admit_compression`]): the outbound request is parsed, what is sent built
/// from that, and what comes back parsed again.
const COMPRESSION_COPIES: u64 = 4;

/// Strings of a list no deeper than this may be items of the request, like
/// the parts of a message: `{"input": [{"content": ["text"]}]}`. Those of a
/// tool's schema lie deeper.
const ITEM_DEPTH: usize = 4;

/// `serde_json` refuses a document nested any deeper.
const MAX_DEPTH: usize = 128;

/// What an endpoint holds of a request at once, at most: the request, what
/// its conversions build from it, and what a guardrail, a token count or
/// content capture parses again. `tests/request_body_memory.rs` measures
/// every endpoint against its numbers, so a conversion that needs more fails
/// there.
struct Holds {
    /// Parsed copies of the request, until its response starts.
    copies: u64,
    /// And while a streamed response lasts: the copy kept to count the tokens
    /// of a request whose upstream does not, and what that count builds.
    streaming_copies: u64,
    /// Whether a conversion builds objects the request does not have.
    adds_objects: bool,
}

fn holds(endpoint: &str) -> Holds {
    let (copies, streaming_copies, adds_objects) = match endpoint {
        // Relayed, or converted once.
        "/v1/audio/speech"
        | "/v1/videos"
        | "/v1/decisions"
        | "/v1/batches"
        | "/v1/fine_tuning/jobs"
        | "/a2a" => (3, 3, false),
        "/passthrough_route" => (3, 2, false),
        "/v1/completions" | "/v1/embeddings" | "/v1/rerank" => (3, 3, true),
        // Relayed too, but read more than once.
        "/v1/images/generations" | "/mcp" | "/mcp/{server}" => (6, 6, false),
        // Each choice of a question becomes an object.
        "/v1/systemone" => (8, 8, true),
        // Converted for its target.
        "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" => (6, 3, true),
        // Converted to Chat Completions, and from there to the target's own
        // protocol.
        crate::gemini::ENDPOINT
        | crate::gemini::STREAM_ENDPOINT
        | crate::gemini::COUNT_ENDPOINT => (7, 4, true),
        "/v1/responses" | "/v1/responses/input_tokens" => (7, 5, true),
        // Not measured: the most of any.
        _ => (8, 8, true),
    };
    Holds {
        copies,
        streaming_copies,
        adds_objects,
    }
}

/// What a request takes once parsed and converted, beyond its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Needs {
    /// Until its response starts.
    pub bytes: u64,
    /// And this much more when a guardrail has it compressed.
    pub compression_bytes: u64,
    /// While a streamed response lasts.
    pub streaming_bytes: u64,
}

/// What a request to `endpoint`, a route's label in the metrics, needs.
pub fn estimate(endpoint: &str, body: &[u8]) -> Needs {
    let holds = holds(endpoint);
    let found = scan(body);
    let mut copy = found.document;
    if holds.adds_objects {
        // One around an item, and those of a schema for a custom tool's text.
        copy.objects += found.items + 4 * found.custom_tools;
    }
    let copy = copy.bytes();
    let repeated = found.repeated_text();
    let bytes = copy * holds.copies + found.texts.bytes() * TEXT_COPIES;
    Needs {
        bytes: bytes.saturating_add(repeated),
        compression_bytes: copy * COMPRESSION_COPIES,
        streaming_bytes: (copy * holds.streaming_copies).saturating_add(repeated / 2),
    }
}

/// The tokens of a JSON document that cost memory once parsed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Tokens {
    objects: u64,
    arrays: u64,
    commas: u64,
    colons: u64,
}

impl Tokens {
    fn count(&mut self, byte: u8) {
        match byte {
            b'{' => self.objects += 1,
            b'[' => self.arrays += 1,
            b',' => self.commas += 1,
            b':' => self.colons += 1,
            _ => {}
        }
    }

    /// Bytes one parsed copy takes.
    fn bytes(self) -> u64 {
        self.objects * OBJECT_BYTES
            + self.arrays * ARRAY_BYTES
            + self.commas * COMMA_BYTES
            + self.colons * COLON_BYTES
    }
}

impl std::ops::AddAssign for Tokens {
    fn add_assign(&mut self, other: Self) {
        self.objects += other.objects;
        self.arrays += other.arrays;
        self.commas += other.commas;
        self.colons += other.colons;
    }
}

/// What [`scan`] finds in a body.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Found {
    /// Outside its strings.
    document: Tokens,
    /// In the strings a conversion parses.
    texts: Tokens,
    /// Items of its lists that some conversion builds an object around: the
    /// strings that may be items of the request (see [`ITEM_DEPTH`]), and
    /// what a [`Member::Tools`] holds that is no object.
    items: u64,
    custom_tools: u64,
    /// The longest name of a `namespace`, its longest description, and the
    /// tools in all of them.
    namespace_name: u64,
    namespace_description: u64,
    namespace_tools: u64,
    /// The longest name of any, and the results of tool calls.
    longest_name: u64,
    tool_results: u64,
}

impl Found {
    /// What the texts take that some conversion writes out for each of
    /// several items. The factors are the most copies there are of each at
    /// once before the response starts; no more than half of them are left
    /// while a streamed one lasts.
    ///
    /// A namespace gives its name and its description to each of its tools.
    /// They may be declared in more than one place, so any of the texts can
    /// go to any of the tools. The name of a tool, with the one of its
    /// namespace before it, goes into each result of a call to it.
    fn repeated_text(&self) -> u64 {
        let of_namespace = 18 * self.namespace_name + 7 * self.namespace_description;
        let of_tool = 4 * 2 * self.longest_name;
        of_namespace
            .saturating_mul(self.namespace_tools)
            .saturating_add(of_tool.saturating_mul(self.tool_results))
    }
}

/// The members of an object that [`scan`] looks at, by name.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Member {
    Name,
    Namespace,
    Description,
    Type,
    Role,
    Text,
    /// A text that some conversion parses: a tool call's arguments, the
    /// session id some clients put in `user_id`, and the body argument of an
    /// MCP server's REST tool.
    Document,
    /// A list each item of which some conversion makes a tool, or a part of
    /// a tool's result, whatever it is.
    Tools,
    /// The result of a tool call in a Gemini request.
    Result,
    /// Spelled with an escape in it, so that it may be any of them.
    Any,
    #[default]
    Other,
}

impl Member {
    fn named(name: &[u8]) -> Self {
        match name {
            b"name" => Self::Name,
            b"namespace" => Self::Namespace,
            b"description" => Self::Description,
            b"type" => Self::Type,
            b"role" => Self::Role,
            b"text" => Self::Text,
            b"arguments" | b"user_id" | b"body" => Self::Document,
            b"functions" | b"output" | b"allowedFunctionNames" | b"allowed_function_names" => {
                Self::Tools
            }
            b"functionResponse" | b"function_response" => Self::Result,
            _ if is_escaped(name) => Self::Any,
            _ => Self::Other,
        }
    }

    fn may_be(self, other: Self) -> bool {
        self == other || self == Self::Any
    }
}

/// What [`scan`] notes of an object or array while it is inside of it.
#[derive(Default, Clone, Copy)]
struct Open {
    /// The member it is the value of.
    member: Member,
    /// The items of an array, but the last, and which of them are strings
    /// or objects.
    commas: u64,
    strings: u64,
    objects: u64,
    /// For an object: whether it is a `namespace`, the lengths of its name
    /// and description, and the items of its arrays.
    is_namespace: bool,
    name: u64,
    description: u64,
    items: u64,
    /// Whether it is the result of a tool call, and the documents its texts
    /// would be, should it or an object around it be one.
    is_result: bool,
    documents: Tokens,
}

/// Count what is in `body` as far as a parser would read it: to the end of
/// the root value, the first byte that cannot be JSON, or [`MAX_DEPTH`].
///
/// A string is text and counts for nothing, unless a conversion parses it (a
/// tool call's `arguments`, and a text in a tool's result that starts like a
/// JSON document) or writes it out more than once ([`Found::repeated_text`]).
fn scan(body: &[u8]) -> Found {
    let mut found = Found::default();
    let mut depth = 0;
    let mut open = [Open::default(); MAX_DEPTH + 1];
    // A result's text parts are joined, so once one starts like a document,
    // any string at this depth or deeper may go on with it.
    let mut joined_parts = usize::MAX;
    // The member whose value comes next, until something else does.
    let mut member = Member::Other;
    let mut at = 0;
    while let Some(&byte) = body.get(at) {
        at += 1;
        match byte {
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            b'{' | b'[' if depth < MAX_DEPTH => {
                found.document.count(byte);
                open[depth].objects += u64::from(byte == b'{');
                depth += 1;
                open[depth] = Open {
                    member,
                    ..Open::default()
                };
            }
            // Outside a container there is only a scalar, which is its text.
            _ if depth == 0 => break,
            b'}' | b']' => {
                let closed = open[depth];
                depth -= 1;
                if closed.is_result {
                    found.texts += closed.documents;
                } else {
                    open[depth].documents += closed.documents;
                }
                if byte == b']' {
                    let items = closed.commas + 1;
                    open[depth].items += items;
                    if closed.member.may_be(Member::Tools) {
                        found.items += items.saturating_sub(closed.objects);
                    } else if depth < ITEM_DEPTH {
                        found.items += closed.strings;
                    }
                } else if closed.is_namespace {
                    found.namespace_name = found.namespace_name.max(closed.name);
                    found.namespace_description =
                        found.namespace_description.max(closed.description);
                    found.namespace_tools += closed.items;
                }
                if depth == 0 {
                    break;
                }
                if depth < joined_parts {
                    joined_parts = usize::MAX;
                }
            }
            b',' => {
                found.document.count(byte);
                open[depth].commas += 1;
            }
            b':' => {
                found.document.count(byte);
                // Its member is not over.
                continue;
            }
            b'"' => {
                let text = string_text(&body[at..]);
                at += text.len() + 1;
                if next_token(body, at) == Some(b':') {
                    member = Member::named(text);
                    found.tool_results += u64::from(member.may_be(Member::Result));
                    continue;
                }
                let within = &mut open[depth];
                within.strings += 1;
                let length = text.len() as u64;
                if member.may_be(Member::Name) {
                    within.name += length;
                }
                if member.may_be(Member::Description) {
                    within.description += length;
                }
                if member.may_be(Member::Name) || member.may_be(Member::Namespace) {
                    found.longest_name = found.longest_name.max(length);
                }
                if member.may_be(Member::Type) {
                    let is = |tool_type| text == tool_type || is_escaped(text);
                    within.is_namespace |= is(b"namespace".as_slice());
                    found.custom_tools += u64::from(is(b"custom"));
                }
                if marks_tool_result(member, text) {
                    within.is_result = true;
                    found.tool_results += 1;
                }
                if starts_like_json(text) || depth >= joined_parts {
                    if member.may_be(Member::Document) {
                        found.texts += tokens_in_text(text);
                    } else {
                        within.documents += tokens_in_text(text);
                    }
                    if member.may_be(Member::Text) {
                        joined_parts = joined_parts.min(depth - 1);
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                while matches!(
                    body.get(at),
                    Some(b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E')
                ) {
                    at += 1;
                }
            }
            b't' if body[at..].starts_with(b"rue") => at += 3,
            b'f' if body[at..].starts_with(b"alse") => at += 4,
            b'n' if body[at..].starts_with(b"ull") => at += 3,
            _ => break,
        }
        member = Member::Other;
    }
    found
}

/// The raw text of a string, from after its opening quote to its closing one.
fn string_text(rest: &[u8]) -> &[u8] {
    let mut at = 0;
    while let Some(found) = rest.get(at..).and_then(|r| memchr::memchr2(b'"', b'\\', r)) {
        at += found;
        if rest[at] == b'"' {
            return &rest[..at];
        }
        // The backslash and what it escapes.
        at += 2;
    }
    rest
}

fn next_token(body: &[u8], at: usize) -> Option<u8> {
    body.get(at..)?
        .iter()
        .copied()
        .find(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
}

/// Whether the raw text of a name spells some of it as an escape, so that it
/// may stand for any other.
fn is_escaped(name: &[u8]) -> bool {
    name.contains(&b'\\')
}

/// Whether a member says its object is the result of a tool call. That is an
/// object to some targets, so a text holding one is parsed for them.
fn marks_tool_result(member: Member, value: &[u8]) -> bool {
    match member {
        Member::Role => matches!(value, b"tool" | b"function") || is_escaped(value),
        Member::Type => {
            value.ends_with(b"tool_result") || value.ends_with(b"_output") || is_escaped(value)
        }
        _ => member == Member::Any,
    }
}

/// Whether a string's text may start a JSON object or array.
fn starts_like_json(raw: &[u8]) -> bool {
    let mut rest = raw;
    loop {
        rest = match rest {
            [b' ', tail @ ..] | [b'\\', b'n' | b'r' | b't', tail @ ..] => tail,
            [b'{' | b'[', ..] | [b'\\', b'u', ..] => return true,
            _ => return false,
        }
    }
}

/// The tokens of a JSON document written inside a string. Those in its own
/// strings count too, which errs on the side of a higher estimate.
fn tokens_in_text(raw: &[u8]) -> Tokens {
    let mut found = Tokens::default();
    let mut bytes = raw.iter().copied();
    while let Some(byte) = bytes.next() {
        if byte != b'\\' {
            found.count(byte);
        } else if bytes.next() == Some(b'u') {
            let code = bytes.by_ref().take(4).fold(0, |code, digit| {
                code << 4 | (digit as char).to_digit(16).unwrap_or(0)
            });
            found.count(u8::try_from(code).unwrap_or(0));
        }
    }
    found
}

/// The memory the parsed requests of this process are charged, all of its
/// listeners and workers together.
#[derive(Debug, Default)]
pub struct JsonMemory {
    charged: AtomicU64,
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

    /// Bytes the requests in flight are charged. Small ones are not.
    pub fn charged_bytes(&self) -> u64 {
        self.charged.load(Ordering::Relaxed)
    }

    /// The memory the process has, `None` when it cannot be read. Read when it
    /// is needed rather than kept: a pod's limit can be resized in place.
    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
            .or_else(aisix_obs::memory::memory_limit_bytes)
            .or_else(aisix_obs::memory::host_memory_bytes)
    }

    /// Charge a request, which is nothing for a small one.
    fn charge(self: &Arc<Self>, needs: Needs) -> Result<JsonCharge, ProxyError> {
        let charge = JsonCharge {
            memory: Arc::clone(self),
            needs,
            bytes: AtomicU64::new(0),
        };
        charge.raise_to(needs.bytes)?;
        Ok(charge)
    }
}

/// What all requests together may be charged on a process with `memory`, for
/// one estimated at `bytes` to find its room in. `None` when it needs none:
/// it is small, or the memory is unknown.
fn limit_for(bytes: u64, memory: Option<u64>) -> Option<u64> {
    let memory = memory?;
    let small = SMALL_BYTES.max(memory / SMALL_SHARE);
    (bytes > small).then_some(memory / MEMORY_SHARE)
}

/// What one request is charged, given back when the last holder of its
/// parsed body lets go of it.
#[derive(Debug)]
pub(crate) struct JsonCharge {
    memory: Arc<JsonMemory>,
    needs: Needs,
    bytes: AtomicU64,
}

impl JsonCharge {
    /// Charge the request `needed_bytes` in all, where that is more than it
    /// is charged, or refuse it.
    fn raise_to(&self, needed_bytes: u64) -> Result<(), ProxyError> {
        let memory = if needed_bytes > SMALL_BYTES {
            self.memory.memory_limit()
        } else {
            None
        };
        let Some(limit_bytes) = limit_for(needed_bytes, memory) else {
            return Ok(());
        };
        if needed_bytes > limit_bytes {
            return Err(ProxyError::RequestMemoryExceeded {
                needed_bytes,
                limit_bytes,
            });
        }
        let own = self.bytes.load(Ordering::Relaxed);
        let more = needed_bytes.saturating_sub(own);
        self.memory
            .charged
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |charged| {
                charged
                    .checked_add(more)
                    .filter(|total| *total <= limit_bytes)
            })
            .map_err(|charged| ProxyError::RequestMemoryUnavailable {
                needed_bytes,
                charged_bytes: charged.saturating_sub(own),
                limit_bytes,
            })?;
        self.bytes.fetch_add(more, Ordering::Relaxed);
        Ok(())
    }

    /// The response starts: the request is converted, and only what a
    /// streamed response needs of it is left to charge.
    pub(crate) fn response_started(&self) {
        let left = self.needs.streaming_bytes;
        let before = self.bytes.fetch_min(left, Ordering::Relaxed);
        self.give_back(before.saturating_sub(left));
    }

    /// Room for the next request is memory it can have. The allocator would
    /// keep what this one freed for some seconds, and for this worker alone.
    fn give_back(&self, bytes: u64) {
        if bytes > 0 {
            aisix_obs::memory::release_freed();
            self.memory.charged.fetch_sub(bytes, Ordering::Relaxed);
        }
    }
}

impl Drop for JsonCharge {
    fn drop(&mut self) {
        self.give_back(self.bytes.load(Ordering::Relaxed));
    }
}

/// Charge the request for `body` until the request is over, or refuse it:
/// for good when it alone is estimated over the limit, for now when it does
/// not fit beside the requests in flight.
///
/// Call it once the caller is authenticated and before anything parses the
/// body, content capture included.
pub(crate) fn admit(state: &ProxyState, endpoint: &str, body: &[u8]) -> Result<(), ProxyError> {
    let charge = state.json_memory.charge(estimate(endpoint, body))?;
    crate::attribution::hold_json_charge(charge);
    Ok(())
}

/// Charge the current request for being compressed as well, or refuse it.
/// Its attempts follow one another, so once is enough for all of them.
pub(crate) fn admit_compression() -> Result<(), ProxyError> {
    let Some(charge) = crate::attribution::json_charge() else {
        return Ok(());
    };
    let needs = charge.needs;
    charge.raise_to(needs.bytes.saturating_add(needs.compression_bytes))
}

/// The body of a route that parses it itself, read and admitted. Goes after
/// `auth` in a handler's parameters, as extractors run in order.
pub(crate) struct AdmittedBytes(pub(crate) Bytes);

#[axum::async_trait]
impl FromRequest<ProxyState> for AdmittedBytes {
    type Rejection = ProxyError;

    async fn from_request(request: Request, state: &ProxyState) -> Result<Self, ProxyError> {
        let endpoint = crate::normalize_endpoint_label(request.uri().path());
        let body = Bytes::from_request(request, state).await.map_err(|rej| {
            crate::error::proxy_error_from_bytes_rejection(rej, state.request_body_limit_bytes)
        })?;
        admit(state, endpoint, &body)?;
        Ok(Self(body))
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
        if !has_json_content_type(request.headers()) {
            return Err(ProxyError::InvalidRequest(
                "invalid JSON request body".into(),
            ));
        }
        let AdmittedBytes(body) = AdmittedBytes::from_request(request, state).await?;
        match Json::from_bytes(&body) {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rej) => Err(crate::error::proxy_error_from_json_rejection(rej)),
        }
    }
}

/// The check `axum::Json` makes before it reads a body.
fn has_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok()?.parse::<mime::Mime>().ok())
        .is_some_and(|mime| {
            mime.type_() == mime::APPLICATION
                && (mime.subtype() == mime::JSON || mime.suffix() == Some(mime::JSON))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::body::Body;
    use axum::http::{Method, StatusCode};
    use tower::ServiceExt;

    use crate::guardrail_coverage as census;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn tokens(objects: u64, arrays: u64, commas: u64, colons: u64) -> Tokens {
        Tokens {
            objects,
            arrays,
            commas,
            colons,
        }
    }

    #[test]
    fn the_text_of_a_string_costs_nothing() {
        let expected = Found {
            document: tokens(1, 0, 1, 2),
            ..Found::default()
        };
        for body in [
            r#"{"a":"","b":""}"#,
            r#" { "a" : "x, {y: [z]} \"q\", \\" , "b" : "[1,2,{},{}" } "#,
            r#"{"content":"{\"a\":[1,2,3]}","url":"data:image/png;base64,iVBORw0KGgo="}"#,
        ] {
            assert_eq!(scan(body.as_bytes()), expected, "{body}");
        }
    }

    #[test]
    fn every_value_outside_a_string_is_counted() {
        let body = r#"{"a":[1,-2.5e+3,true,null,false,"s","t"],"b":{"c":{}},"d":[[],[0]]}"#;
        let expected = Found {
            document: tokens(3, 4, 9, 4),
            items: 2,
            ..Found::default()
        };
        assert_eq!(scan(body.as_bytes()), expected);
    }

    #[test]
    fn what_a_conversion_builds_an_object_around_is_an_item() {
        for (body, items) in [
            // Strings, unless their list lies deep.
            (r#"{"input":["a",{"content":["b"]}]}"#, 2),
            (r#"{"tools":[{"parameters":{"required":["c"]}}]}"#, 0),
            // Token ids are no items.
            (r#"{"input":[1,2,3]}"#, 0),
            (r#"{"input":[[1,2],[3]]}"#, 0),
            // A list of tools, or of the parts of a result, may hold anything.
            (r#"{"functions":[{},"a",0,[1,2]]}"#, 3),
            (r#"{"input":[{"output":["a",null,{}]}]}"#, 2),
            (
                r#"{"toolConfig":{"functionCallingConfig":{"allowedFunctionNames":["a",0]}}}"#,
                2,
            ),
            (
                r#"{"r":{"tool_config":{"c":{"allowed_function_names":["a",0]}}}}"#,
                2,
            ),
            (r#"{"f\u0075nctions":[1,2]}"#, 2),
        ] {
            assert_eq!(scan(body.as_bytes()).items, items, "{body}");
        }
    }

    #[test]
    fn a_text_that_goes_to_each_of_several_items_counts_for_each() {
        let repeated = |body: &str| scan(body.as_bytes()).repeated_text();

        // What a namespace is called and described as goes to all its tools.
        let namespace =
            r#"{"type":"namespace","name":"abc","description":"de","tools":[{"name":"f"},0,{}]}"#;
        assert_eq!(repeated(namespace), (18 * 3 + 7 * 2) * 3);
        let escaped = r#"{"tools":[0,0],"n\u0061me":"abc","type":"n\u0061mespace"}"#;
        assert!(repeated(escaped) >= 18 * 3 * 2);
        // It may be declared in parts: each text can go to the tools of any.
        let parts = r#"{"tools":[{"type":"namespace","name":"a","tools":[0,0,0]}],"input":[{"tools":[{"type":"namespace","name":"a","description":"bcd","tools":[0]}]}]}"#;
        assert_eq!(repeated(parts), (18 + 7 * 3) * 4);

        // The name of a tool goes to every result of a call to it, with the
        // namespace the tool is in before it.
        let call = r#"{"type":"function_call","namespace":"abc","name":"de","call_id":"i"}"#;
        for result in [
            r#"{"type":"function_call_output","call_id":"i","output":""}"#,
            r#"{"type":"tool_result","tool_use_id":"i","content":""}"#,
            r#"{"role":"tool","tool_call_id":"i","content":""}"#,
            r#"{"functionResponse":{"id":"i","response":{}}}"#,
        ] {
            let body = format!("[{call},{result},{result}]");
            assert_eq!(repeated(&body), 4 * (3 + 3) * 2, "{body}");
        }

        // Nothing else is written out more than once.
        for body in [
            r#"{"type":"function","name":"abc","description":"de","parameters":{"enum":[1,2,3]}}"#,
            r#"{"role":"user","name":"abc","content":["de","f"]}"#,
        ] {
            assert_eq!(repeated(body), 0, "{body}");
        }
    }

    /// A passthrough route takes any body. What a parser gives up on takes no
    /// memory past that point, whatever the rest of it looks like.
    #[test]
    fn only_what_a_parser_would_read_is_counted() {
        let list = "{},".repeat(1_000);
        for body in [
            format!("--boundary\r\ncontent-type: application/json\r\n\r\n[{list}"),
            "1,2,3\n".repeat(1_000),
            format!("\"a string, {{}}\" {list}"),
            "\u{0}\u{1}{},[],{}".to_string(),
        ] {
            assert_eq!(scan(body.as_bytes()), Found::default(), "{body:.40}");
        }
        let document = |body: &str| scan(body.as_bytes()).document;
        let one = document(r#"{"a":[1]}"#);
        assert_eq!(document(r#"{"a":[1]}{"b":[1,2,3]}"#), one, "a second value");
        assert_eq!(document("[INFO] {}, {}, {}").objects, 0, "not JSON at all");
        assert_eq!(document(&"[".repeat(10_000)).arrays, 128, "depth");
    }

    #[test]
    fn a_text_some_conversion_parses_counts_as_the_document_it_holds() {
        let plain = r#"{\"a\":[1,2,{}]}"#;
        let escaped = r#"\n\u007b\"a\"\u003a\u005b1\u002c2,{}]}"#;
        for text in [plain, escaped] {
            for body in [
                format!(r#"{{"function":{{"arguments":"{text}"}}}}"#),
                format!(r#"{{"role":"tool","content":"{text}"}}"#),
                format!(r#"{{"content":"{text}","role":"tool"}}"#),
                format!(r#"{{"type":"tool_result","content":"{text}"}}"#),
                format!(r#"{{"type":"function_call_output","output":"{text}"}}"#),
                format!(r#"{{"r\u006fle":"tool","content":"{text}"}}"#),
            ] {
                assert_eq!(scan(body.as_bytes()).texts, tokens(2, 1, 2, 1), "{body}");
            }
            // Nothing parses what a user or a model wrote, whatever tools
            // were called before or after.
            let user = [
                format!(r#"{{"role":"user","content":"{text}"}}"#),
                format!(r#"{{"content":[{{"text":"{text}","type":"text"}}],"role":"user"}}"#),
            ]
            .join(",");
            assert_eq!(scan(user.as_bytes()).texts, Tokens::default());
            for result in [
                format!(r#"{{"role":"tool","content":"{text}"}}"#),
                format!(r#"{{"content":[{{"text":"{text}","type":"text"}}],"role":"tool"}}"#),
                format!(
                    r#"{{"role":"user","content":[{{"type":"tool_result","content":"{text}"}},{{"type":"text","text":"{text}"}}]}}"#
                ),
            ] {
                let history = format!(r#"{{"messages":[{user},{result},{user}]}}"#);
                let texts = scan(history.as_bytes()).texts;
                assert_eq!(texts, tokens(2, 1, 2, 1), "{history}");
            }
        }

        // The text parts of one result are joined before they are parsed.
        let parts = r#"[{"role":"tool","content":[{"type":"text","text":"["},{"type":"text","text":"{},{},{}]"}]},{"role":"user","content":[{"type":"text","text":"so {},{}"}]}]"#;
        assert_eq!(scan(parts.as_bytes()).texts, tokens(3, 1, 2, 0));
    }

    fn ledger(memory_limit: u64) -> Arc<JsonMemory> {
        Arc::new(JsonMemory::of(memory_limit))
    }

    /// A request that needs as much for as long as it lasts.
    fn needs(bytes: u64) -> Needs {
        Needs {
            bytes,
            compression_bytes: 0,
            streaming_bytes: bytes,
        }
    }

    #[test]
    fn a_request_over_the_limit_alone_is_refused_for_good_and_a_crowded_one_for_now() {
        let memory = ledger(100 * MIB);
        assert!(matches!(
            memory.charge(needs(50 * MIB + 1)),
            Err(ProxyError::RequestMemoryExceeded { .. })
        ));
        let first = memory.charge(needs(30 * MIB)).expect("fits");
        assert!(matches!(
            memory.charge(needs(20 * MIB + 1)),
            Err(ProxyError::RequestMemoryUnavailable { .. })
        ));
        let second = memory.charge(needs(20 * MIB)).expect("fills it");
        assert_eq!(memory.charged_bytes(), 50 * MIB);
        // A small request is served however full it is, and takes no room.
        let _small = memory.charge(needs(SMALL_BYTES)).expect("small");
        assert_eq!(memory.charged_bytes(), 50 * MIB);
        drop((first, second));
        assert_eq!(memory.charged_bytes(), 0);
        memory
            .charge(needs(50 * MIB))
            .expect("all of it is free again");
    }

    #[test]
    fn what_is_small_and_what_is_too_much_grow_with_the_memory() {
        for (memory, small, limit) in [
            (Some(GIB / 2), 16 * MIB, 256 * MIB),
            (Some(GIB), 16 * MIB, 512 * MIB),
            (Some(4 * GIB), 64 * MIB, 2 * GIB),
        ] {
            assert_eq!(limit_for(small, memory), None);
            assert_eq!(limit_for(small + 1, memory), Some(limit));
        }
        // Nothing is refused for want of memory nobody can tell.
        assert_eq!(limit_for(u64::MAX, None), None);
    }

    #[test]
    fn a_streamed_response_keeps_only_what_it_needs() {
        let memory = ledger(GIB);
        let request = Needs {
            streaming_bytes: 20 * MIB,
            ..needs(60 * MIB)
        };
        let charge = memory.charge(request).unwrap();
        assert_eq!(memory.charged_bytes(), 60 * MIB);
        for _ in 0..2 {
            charge.response_started();
            assert_eq!(memory.charged_bytes(), 20 * MIB);
        }
        drop(charge);
        assert_eq!(memory.charged_bytes(), 0);
    }

    #[test]
    fn a_request_that_is_compressed_as_well_is_charged_for_it_once() {
        let memory = ledger(100 * MIB);
        // Small by itself, and not with what its compression needs.
        let charge = memory.charge(needs(10 * MIB)).unwrap();
        assert_eq!(memory.charged_bytes(), 0);
        for _attempt in 0..3 {
            charge.raise_to(30 * MIB).unwrap();
            assert_eq!(memory.charged_bytes(), 30 * MIB);
        }

        // One that finds no room for it keeps what it has until it is over.
        let other = memory.charge(needs(20 * MIB)).unwrap();
        for (bytes, others) in [(20 * MIB + 1, Some(30 * MIB)), (50 * MIB + 1, None)] {
            match other.raise_to(bytes).unwrap_err() {
                ProxyError::RequestMemoryUnavailable { charged_bytes, .. } => {
                    assert_eq!(Some(charged_bytes), others);
                }
                err => assert!(others.is_none(), "{err}"),
            }
            assert_eq!(memory.charged_bytes(), 50 * MIB);
        }
        drop((charge, other));
        assert_eq!(memory.charged_bytes(), 0);
    }

    /// Whatever threads admit and give back at once, the requests that had to
    /// find room never hold more than the limit between them.
    #[test]
    fn concurrent_admissions_never_exceed_the_limit() {
        const LIMIT: u64 = 100 * MIB;
        let memory = ledger(2 * LIMIT);
        let held = AtomicU64::new(0);
        let refused = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for thread in 0..8u64 {
                let (memory, held, refused) = (&memory, &held, &refused);
                scope.spawn(move || {
                    let mut charges = Vec::new();
                    let mut seed = thread + 1;
                    for _ in 0..5_000 {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let bytes = SMALL_BYTES + 1 + (seed >> 33) % (40 * MIB);
                        // `held` is raised after the charge and lowered before
                        // it is given back, so it never exceeds what is charged.
                        match memory.charge(needs(bytes)) {
                            Ok(charge) => {
                                let now = held.fetch_add(bytes, Ordering::SeqCst) + bytes;
                                assert!(now <= LIMIT, "{now} bytes admitted at once");
                                charges.push(charge);
                            }
                            Err(_) => {
                                refused.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if charges.len() > (seed >> 60) as usize % 3 {
                            let charge = charges.swap_remove(0);
                            held.fetch_sub(charge.needs.bytes, Ordering::SeqCst);
                        }
                    }
                    for charge in charges {
                        held.fetch_sub(charge.needs.bytes, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!(refused.into_inner() > 0, "premise: they had to compete");
        assert_eq!(memory.charged_bytes(), 0);
    }

    /// The requests a gateway with 1 GiB has to keep serving.
    #[test]
    fn ordinary_large_requests_fit_a_gateway_of_1_gib() {
        let join = |items: Vec<String>| items.join(",");
        let prose = "The quick brown fox, having read {the} [manual], jumps. ".repeat(20);
        let text = prose.repeat(40 * MIB as usize / prose.len());
        let image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ".repeat(MIB as usize);
        let schema = {
            let property = |i: usize| {
                format!(
                    r#""field_{i}":{{"type":"object","description":"{prose:.80}","properties":{{"id":{{"type":"string","enum":["a","b","c"]}},"tags":{{"type":"array","items":{{"type":"string"}}}}}},"required":["id"]}}"#
                )
            };
            format!(
                r#"{{"type":"object","additionalProperties":false,"properties":{{{}}}}}"#,
                join((0..40).map(property).collect())
            )
        };
        let messages = join(
            (0..5_000)
                .map(|i| {
                    let role = if i % 2 == 0 { "user" } else { "assistant" };
                    format!(r#"{{"role":"{role}","content":"{prose:.200}"}}"#)
                })
                .collect(),
        );
        let token_ids = join((0..300_000).map(|i| (i % 100_000).to_string()).collect());
        let inputs = join(vec![format!("\"{prose}\""); 2_048]);

        for (endpoint, what, body) in [
            (
                "/v1/chat/completions",
                "40 MB of text",
                format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{text}"}}]}}"#),
            ),
            (
                "/v1/messages",
                "40 MB of images",
                format!(
                    r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{image}"}}}}]}}]}}"#
                ),
            ),
            (
                "/v1/chat/completions",
                "128 tools",
                format!(
                    r#"{{"model":"m","messages":[],"tools":[{}]}}"#,
                    join(vec![
                        format!(
                            r#"{{"type":"function","function":{{"name":"f","parameters":{schema}}}}}"#
                        );
                        128
                    ])
                ),
            ),
            (
                "/v1/responses",
                "128 tools",
                format!(
                    r#"{{"model":"m","input":"hi","tools":[{}]}}"#,
                    join(vec![
                        format!(
                            r#"{{"type":"function","name":"f","parameters":{schema}}}"#
                        );
                        128
                    ])
                ),
            ),
            (
                "/v1/messages",
                "5000 messages",
                format!(r#"{{"model":"m","messages":[{messages}]}}"#),
            ),
            (
                "/v1/responses",
                "5000 messages",
                format!(r#"{{"model":"m","input":[{messages}]}}"#),
            ),
            (
                "/v1/embeddings",
                "2048 inputs",
                format!(r#"{{"model":"m","input":[{inputs}]}}"#),
            ),
            (
                "/v1/embeddings",
                "300k token ids",
                format!(r#"{{"model":"m","input":[{token_ids}]}}"#),
            ),
            (
                "/v1/completions",
                "300k token ids",
                format!(r#"{{"model":"m","prompt":[{token_ids}]}}"#),
            ),
        ] {
            let needs = estimate(endpoint, body.as_bytes());
            assert!(
                ledger(GIB).charge(needs).is_ok(),
                "{endpoint}, {what}: estimated at {} MiB for {} MiB of JSON",
                needs.bytes / MIB,
                body.len() as u64 / MIB,
            );
        }
    }

    /// A coding agent's session: `turns` tool calls with their results of about
    /// 650 tokens each, and the definitions of `tools`.
    fn agent_session(turns: usize, tools: usize) -> String {
        let join = |items: Vec<String>| items.join(",");
        let text = |length: usize| "the parser reads a file, then ".repeat(length / 30);
        let (short, description, result) = (text(120), text(90), text(2_600));
        let turn = format!(
            r#"{{"role":"assistant","content":[{{"type":"text","text":"{short}"}},{{"type":"tool_use","id":"toolu_0","name":"edit","input":{{"path":"{short}","old":"{short}","new":"{short}"}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_0","content":"{result}"}}]}}"#
        );
        let property =
            |i: usize| format!(r#""field_{i}":{{"type":"string","description":"{description}"}}"#);
        let tool = format!(
            r#"{{"name":"edit","description":"{description}","input_schema":{{"type":"object","properties":{{{}}},"required":["field_0","field_1","field_2"]}}}}"#,
            join((0..10).map(property).collect())
        );
        format!(
            r#"{{"model":"m","messages":[{}],"tools":[{}]}}"#,
            join(vec![turn; turns]),
            join(vec![tool; tools])
        )
    }

    /// Sessions of ordinary length are small, so they leave the room to the
    /// long ones.
    #[test]
    fn a_long_session_fits_beside_a_hundred_ordinary_ones() {
        let needs = |body: String| estimate("/v1/messages", body.as_bytes());
        // 200k tokens of context, and a million.
        let ordinary = needs(agent_session(250, 60));
        let long = needs(agent_session(1_500, 150));
        assert!(
            100 * ordinary.bytes + long.bytes > GIB,
            "premise: together they are over half of 2 GiB"
        );
        let memory = ledger(2 * GIB);
        let in_progress: Vec<_> = (0..100)
            .map(|_| memory.charge(ordinary).expect("an ordinary session"))
            .collect();
        let _long = memory.charge(long).expect("a long one");
        assert_eq!(memory.charged_bytes(), long.bytes);
        drop(in_progress);
    }

    /// Surfaces that take a POST and hand no JSON body of the caller's to a
    /// parser, and why each is left out. Every other one has to be admitted.
    const NOT_ADMITTED: &[(&str, &str)] = &[
        ("/v1/files", "a multipart upload, relayed unread"),
        ("/v1/images/edits", "a multipart form of texts and files"),
        (
            "/v1/audio/transcriptions",
            "a multipart form of texts and a file",
        ),
        (
            "/v1/audio/translations",
            "a multipart form of texts and a file",
        ),
        ("/v1/batches/:id/cancel", "reads no body"),
        ("/v1/fine_tuning/jobs/:id/cancel", "reads no body"),
        ("/mcp/:server/oauth/register", "reads 64 KiB at most"),
        ("/mcp/:server/oauth/token", "a form of 64 KiB at most"),
        ("/mcp-oauth/consent", "a form of 64 KiB at most"),
        ("/.well-known/oauth-protected-resource", "reads no body"),
        ("/.well-known/oauth-protected-resource/mcp", "reads no body"),
    ];

    /// A router whose requests share `memory_limit`, and its state.
    fn census_app(memory_limit: u64) -> (axum::Router, ProxyState) {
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
        state.json_memory = ledger(memory_limit);
        (crate::build_router(state.clone()), state)
    }

    fn census_path(surface: &str) -> String {
        if surface == census::FALLBACK_SURFACE {
            return "/census-route/any".into();
        }
        surface
            .replace(":agent", "census")
            .replace(":server", "census")
            .replace(":project", "p")
            .replace(":location", "l")
            .replace("*model_action", "census-openai:generateContent")
            .replace(":id", "x")
    }

    fn post(path: &str, content_type: &str, body: String) -> Request {
        Request::builder()
            .method(Method::POST)
            .uri(path)
            .header("authorization", format!("Bearer {}", census::CALLER))
            .header("content-type", content_type)
            .header("accept", "application/json, text/event-stream")
            .header("host", "localhost")
            .body(Body::from(body))
            .unwrap()
    }

    /// A document that lists `count` small records.
    fn records(count: u64) -> String {
        format!(r#"{{"x":[{}0]}}"#, r#"{"id":1},"#.repeat(count as usize))
    }

    /// One estimated at about `bytes` on `endpoint`.
    fn estimated_at(endpoint: &str, bytes: u64) -> String {
        let each = estimate(endpoint, records(1_000).as_bytes()).bytes / 1_000;
        records(bytes / each)
    }

    async fn answer(app: &axum::Router, request: Request) -> (StatusCode, HeaderMap, String) {
        let response = app.clone().oneshot(request).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        (
            parts.status,
            parts.headers,
            String::from_utf8_lossy(&body).into_owned(),
        )
    }

    /// Read off the router itself, so a route mounted later has to be admitted
    /// too, or say in [`NOT_ADMITTED`] why it need not be.
    #[tokio::test]
    async fn every_surface_that_parses_a_json_body_admits_it_first() {
        let (app, state) = census_app(64 * MIB);
        let mut admitted = 0;
        for surface in census::mounted_surfaces() {
            let path = census_path(&surface);
            let endpoint = if surface == census::FALLBACK_SURFACE {
                "/passthrough_route"
            } else {
                crate::normalize_endpoint_label(&path)
            };
            let heavy = estimated_at(endpoint, 40 * MIB);
            let (status, _, body) = answer(&app, post(&path, "application/json", heavy)).await;
            let exempt = NOT_ADMITTED.iter().any(|(s, _)| *s == surface)
                || status == StatusCode::METHOD_NOT_ALLOWED;
            assert_eq!(
                status == StatusCode::PAYLOAD_TOO_LARGE,
                !exempt,
                "{surface} answered {status} to a body estimated over the limit: {body}"
            );
            assert_eq!(state.json_memory.charged_bytes(), 0, "{surface}");
            if exempt {
                continue;
            }
            admitted += 1;

            // The same request finds no room beside another, and enough once
            // that one is over. A small one is served either way.
            let fitting = estimated_at(endpoint, 20 * MIB);
            let other = state.json_memory.charge(needs(20 * MIB)).unwrap();
            let crowded = post(&path, "application/json", fitting.clone());
            let (status, headers, body) = answer(&app, crowded).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{surface}: {body}");
            assert_eq!(headers["retry-after"], "5", "{surface}");
            let error = serde_json::from_str::<serde_json::Value>(&body).unwrap()["error"].take();
            match crate::inbound_protocol_for_endpoint(endpoint) {
                "anthropic" => assert_eq!(error["type"], "overloaded_error", "{surface}"),
                "gemini" => assert_eq!(error["status"], "UNAVAILABLE", "{surface}"),
                _ => assert_eq!(error["code"], "request_memory_unavailable", "{surface}"),
            }
            let small = post(&path, "application/json", records(10));
            let (status, _, body) = answer(&app, small).await;
            assert!(!is_refusal(status, &body), "{surface}: {status} {body}");
            drop(other);
            let (status, _, body) = answer(&app, post(&path, "application/json", fitting)).await;
            assert!(!is_refusal(status, &body), "{surface}: {status} {body}");
            given_back(&state, &surface).await;
        }
        assert!(admitted > 15, "only {admitted} surfaces were driven");
    }

    /// Whether an answer is one of this module's two refusals.
    fn is_refusal(status: StatusCode, body: &str) -> bool {
        status == StatusCode::PAYLOAD_TOO_LARGE || body.contains("no memory free")
    }

    /// Every charge comes back. `/mcp` runs its request on a task of its own,
    /// which can end a moment after the response.
    async fn given_back(state: &ProxyState, what: &str) {
        for _ in 0..200 {
            if state.json_memory.charged_bytes() == 0 {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!(
            "{what}: {} bytes were never given back",
            state.json_memory.charged_bytes()
        );
    }

    /// [`AdmittedJson`] takes the bodies `axum::Json` takes, and no others.
    #[tokio::test]
    async fn a_body_is_taken_as_json_when_axum_would() {
        let (_, state) = census_app(GIB);
        for content_type in [
            None,
            Some("application/json"),
            Some("Application/JSON; charset=utf-8"),
            Some("application/problem+json"),
            Some("application/json;"),
            Some("text/json"),
            Some("text/plain"),
            Some("json"),
        ] {
            for body in [r#"{"a":1}"#, r#"{"a":"#, "1 2", ""] {
                let request = || {
                    let mut request = post("/v1/embeddings", "", body.into());
                    let headers = request.headers_mut();
                    headers.remove(header::CONTENT_TYPE);
                    if let Some(value) = content_type {
                        headers.insert(header::CONTENT_TYPE, value.parse().unwrap());
                    }
                    request
                };
                let case = format!("{content_type:?}, {body:?}");
                let ours = AdmittedJson::<serde_json::Value>::from_request(request(), &state).await;
                let axum = Json::<serde_json::Value>::from_request(request(), &state).await;
                match (ours, axum) {
                    (Ok(AdmittedJson(ours)), Ok(Json(axum))) => assert_eq!(ours, axum, "{case}"),
                    (Err(err), Err(_)) => assert_eq!(err.status(), 400, "{case}"),
                    (ours, _) => panic!("{case}: only one took it, ours {}", ours.is_ok()),
                }
            }
        }
    }

    #[tokio::test]
    async fn an_unauthenticated_body_is_not_judged() {
        let (app, _) = census_app(64 * MIB);
        let path = "/v1/chat/completions";
        let mut request = post(path, "application/json", estimated_at(path, 40 * MIB));
        request.headers_mut().remove("authorization");
        let (status, _, body) = answer(&app, request).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    }

    #[tokio::test]
    async fn the_json_part_of_a_systemone_form_is_admitted() {
        let (app, state) = census_app(64 * MIB);
        let form = format!(
            "--b\r\ncontent-disposition: form-data; name=\"request\"\r\n\r\n{}\r\n--b--\r\n",
            estimated_at("/v1/systemone", 40 * MIB)
        );
        let request = post("/v1/systemone", "multipart/form-data; boundary=b", form);
        let (status, _, body) = answer(&app, request).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(state.json_memory.charged_bytes(), 0);
    }

    /// A refusal is a request the operator can find: in the access log with
    /// what it needed and what was left, and in the request counters.
    #[tokio::test]
    async fn a_refusal_is_logged_and_counted() {
        for path in ["/v1/chat/completions", "/mcp", "/mcp/census", "/a2a/census"] {
            for (needed, status, class, detail) in [
                (40, 413, "invalid_request_error", "needs about 40 MiB"),
                (
                    20,
                    503,
                    "request_memory_unavailable",
                    "charged 20 of 32 MiB",
                ),
            ] {
                let (app, state) = census_app(64 * MIB);
                let _other = state.json_memory.charge(needs(20 * MIB)).unwrap();
                let log = crate::test_log::Capture::install();
                let endpoint = crate::normalize_endpoint_label(path);
                let body = estimated_at(endpoint, needed * MIB);
                let (answered, ..) = answer(&app, post(path, "application/json", body)).await;
                assert_eq!(answered.as_u16(), status, "{path}");
                let line = log.only("a refused body");
                assert_eq!(line.status(), u64::from(status), "{path}");
                assert_eq!(line.field("error_class").as_deref(), Some(class), "{path}");
                let error = line.field("error").unwrap();
                assert!(error.contains(detail), "{path}: {error}");
                let scrape = state.metrics.render();
                assert!(
                    scrape.lines().any(|l| l.starts_with("aisix_requests_total")
                        && l.contains(&format!(r#"status="{status}""#))),
                    "{path}: {scrape}"
                );
            }
        }
    }
}
