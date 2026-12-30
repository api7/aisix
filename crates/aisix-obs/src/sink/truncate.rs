//! Structure-preserving truncation for captured prompt/response content.
//!
//! Captured content is frequently serialized JSON (the chat prompt is the
//! serialized request; image/embedding responses are serialized JSON too).
//! A blunt byte cut at `content_max_bytes` breaks the JSON mid-value, so a
//! log console can no longer render the field hierarchy of a large payload
//! (AISIX-Cloud#1014). When oversized content parses as JSON it is instead
//! reduced *structurally*, so the logged field stays valid JSON:
//!
//! - the longest string values are cut to one common length, no shorter than
//!   the excess requires, and keep that prefix plus an inline
//!   `...[aisix: truncated, N bytes total]` marker inside the string;
//! - base64 data URIs collapse to a compact placeholder (base64 media in a
//!   captured prompt already did, whatever its size: [`omit_base64_media`]);
//! - long arrays keep head+tail samples around an
//!   `{"_aisix_truncated": true, "omitted_items": N}` placeholder element;
//! - objects keep every key so the shape stays navigable.
//!
//! Reduction walks [`LADDER`] until the serialized result fits the cap.
//! Non-JSON content — and pathological JSON that cannot fit even at the
//! tightest rung — falls back to the historical UTF-8-safe byte cut, so
//! the byte cap is always honored.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::VecDeque;

use serde::de::{DeserializeSeed, Deserializer, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// Reduction rungs, tried in order: (the shortest prefix a cut string may be
/// left with, array head keep, array tail keep). Arrays stay whole on the
/// first. Ends tight enough that anything structurally reducible fits well
/// below the smallest real-world cap.
const LADDER: &[(usize, usize, usize)] = &[
    (512, usize::MAX, 0),
    (8192, 64, 16),
    (2048, 24, 8),
    (512, 10, 4),
    (128, 5, 2),
    (32, 2, 1),
];

/// Truncate `s` to at most `max_bytes`. Oversized valid JSON is reduced
/// structurally (stays valid JSON); anything else falls back to a
/// UTF-8-boundary byte cut. Returns the content and whether it was cut.
///
/// The content is parsed once per rung tried, keeping only what that rung
/// keeps, so the memory it takes follows the cap and the longest strings
/// rather than how many elements the content has.
pub(crate) fn truncate_content(s: &str, max_bytes: usize) -> (Cow<'_, str>, bool) {
    if s.len() <= max_bytes {
        return (Cow::Borrowed(s), false);
    }
    if let Ok(Some((out, _))) = reduce(s, max_bytes, false) {
        return (Cow::Owned(out), true);
    }
    let (cut, _) = truncate_on_char_boundary(s, max_bytes);
    (Cow::Borrowed(cut), true)
}

/// [`omit_base64_media_in_json`], then [`truncate_content`]. The omission runs
/// on what each rung keeps, never on the whole of an oversized prompt.
pub(crate) fn truncate_without_media(s: &str, max_bytes: usize) -> (Cow<'_, str>, bool) {
    if s.len() > max_bytes && contains_media_marker(s, false) {
        let omitted = match reduce(s, max_bytes, true) {
            Ok(Some((out, cut))) => return (Cow::Owned(out), cut),
            Ok(None) => omit_base64_media_in_json(s),
            Err(_) => cut_at_media_marker(s, false),
        };
        let (out, cut) = truncate_on_char_boundary(&omitted, max_bytes);
        return (Cow::Owned(out.to_owned()), cut);
    }
    match omit_base64_media_in_json(s) {
        Cow::Borrowed(s) => truncate_content(s, max_bytes),
        Cow::Owned(s) => {
            let (out, cut) = truncate_content(&s, max_bytes);
            (Cow::Owned(out.into_owned()), cut)
        }
    }
}

/// The first rung of the ladder that brings JSON `s` within `max_bytes`, as
/// text, and whether it dropped anything beyond the media `omit_media` names.
/// `None` when no rung fits, an error when `s` is not JSON.
fn reduce(
    s: &str,
    max_bytes: usize,
    omit_media: bool,
) -> serde_json::Result<Option<(String, bool)>> {
    for &(shortest, head, tail) in LADDER {
        let outgrown = Cell::new(false);
        let mut de = serde_json::Deserializer::from_str(s);
        let sampled = Sampled {
            head,
            tail,
            left: max_bytes,
            may_be_dropped: false,
            outgrown: &outgrown,
        }
        .deserialize(&mut de)
        .and_then(|root| de.end().map(|()| root));
        let mut root = match sampled {
            Ok(Some((root, _))) => root,
            Ok(None) => continue,
            Err(_) if outgrown.get() => continue,
            Err(err) => return Err(err),
        };
        let omitted = omit_media && omit_base64_media(&mut root);
        // Nothing dropped yet: whitespace-heavy (pretty-printed) input may
        // already fit once compacted.
        if json_len(&root) <= max_bytes {
            return Ok(Some((root.to_string(), head != usize::MAX || !omitted)));
        }
        if cut_longest_strings(&mut root, shortest, max_bytes) {
            return Ok(Some((root.to_string(), true)));
        }
    }
    Ok(None)
}

/// Cut the longest strings under `root`, which is over `max_bytes`, to the
/// greatest common length that brings it within. `false`, with `root`
/// untouched, when that takes cutting them below `shortest`.
fn cut_longest_strings(root: &mut Value, shortest: usize, max_bytes: usize) -> bool {
    let mut long = Vec::new();
    strings_over(root, shortest, &mut long);
    let rest = json_len(root) - long.iter().map(|s| json_len(*s)).sum::<usize>();
    let fits = |cap: usize| {
        long.iter()
            .try_fold(max_bytes.checked_sub(rest)?, |left, s| {
                left.checked_sub(json_len(&shrink_string(s, cap)))
            })
    };
    if fits(shortest).is_none() {
        return false;
    }
    let (mut cap, mut too_long) = (shortest, max_bytes);
    // Close enough: each step serializes up to `max_bytes`.
    while too_long.saturating_sub(cap) > cap / 128 {
        let middle = cap + (too_long - cap) / 2;
        if middle == cap {
            break;
        }
        match fits(middle) {
            Some(_) => cap = middle,
            None => too_long = middle,
        }
    }
    shrink_strings(root, cap);
    true
}

fn strings_over<'v>(v: &'v Value, len: usize, out: &mut Vec<&'v str>) {
    match v {
        Value::String(s) if s.len() > len => out.push(s),
        Value::Array(items) => items.iter().for_each(|item| strings_over(item, len, out)),
        Value::Object(map) => map.values().for_each(|item| strings_over(item, len, out)),
        _ => {}
    }
}

fn json_len<T: serde::Serialize + ?Sized>(v: &T) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, v).map_or(usize::MAX, |()| count.0)
}

/// Reads one JSON value with every array already sampled to `head` + `tail`
/// items around the placeholder, and gives up once what it holds cannot come out within `left` bytes. Strings are kept whole:
/// whether one is media depends on fields that may follow it.
///
/// Yields the value beside the fewest bytes it can serialize to. An array's
/// later items may still be dropped, so one that outgrows `left` yields `None`
/// and fails the array only if it is kept; anywhere else, outgrowing `left`
/// ends the parse.
#[derive(Clone, Copy)]
struct Sampled<'c> {
    head: usize,
    tail: usize,
    left: usize,
    may_be_dropped: bool,
    outgrown: &'c Cell<bool>,
}

type SampledValue = Option<(Value, usize)>;

impl Sampled<'_> {
    fn scalar<E: Error>(self, value: Value, least: usize) -> Result<SampledValue, E> {
        if least > self.left {
            return self.give_up();
        }
        Ok(Some((value, least)))
    }

    fn give_up<E: Error>(self) -> Result<SampledValue, E> {
        if self.may_be_dropped {
            return Ok(None);
        }
        self.outgrown.set(true);
        Err(E::custom("outgrown"))
    }

    fn child(self, used: usize, may_be_dropped: bool) -> Self {
        Self {
            left: self.left.saturating_sub(used),
            may_be_dropped: self.may_be_dropped || may_be_dropped,
            ..self
        }
    }
}

/// The fewest bytes a string comes out as, quotes included: however long, it
/// may still be shortened to a marker or a placeholder.
fn least_string(len: usize) -> usize {
    const SHORTEST_MARKED: usize = 29;
    2 + len.min(SHORTEST_MARKED)
}

impl<'de> DeserializeSeed<'de> for Sampled<'_> {
    type Value = SampledValue;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Sampled<'_> {
    type Value = SampledValue;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_unit<E: Error>(self) -> Result<Self::Value, E> {
        self.scalar(Value::Null, 4)
    }

    fn visit_bool<E: Error>(self, v: bool) -> Result<Self::Value, E> {
        self.scalar(Value::Bool(v), 4)
    }

    fn visit_u64<E: Error>(self, v: u64) -> Result<Self::Value, E> {
        self.scalar(Value::from(v), 1)
    }

    fn visit_i64<E: Error>(self, v: i64) -> Result<Self::Value, E> {
        self.scalar(Value::from(v), 1)
    }

    fn visit_f64<E: Error>(self, v: f64) -> Result<Self::Value, E> {
        self.scalar(Number::from_f64(v).map_or(Value::Null, Value::Number), 1)
    }

    fn visit_str<E: Error>(self, v: &str) -> Result<Self::Value, E> {
        let least = least_string(v.len());
        if least > self.left {
            return self.give_up();
        }
        Ok(Some((Value::String(v.to_owned()), least)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut size = 2;
        let mut head = Vec::new();
        while head.len() < self.head {
            // The comma before every item but the first.
            let comma = usize::from(!head.is_empty());
            match seq.next_element_seed(self.child(size + comma, false))? {
                None => return self.scalar(Value::Array(head), size),
                Some(Some((item, least))) => {
                    size += comma + least;
                    head.push(item);
                }
                Some(None) => {
                    while seq.next_element::<IgnoredAny>()?.is_some() {}
                    return self.give_up();
                }
            }
        }
        // One more than the tail: an array of `head + tail + 1` is kept whole.
        let mut last: VecDeque<SampledValue> = VecDeque::with_capacity(self.tail + 2);
        let mut omitted = 0;
        let count = |item: &SampledValue| {
            item.as_ref()
                .and_then(|(item, _)| placeholder_omitted(item))
                .unwrap_or(1)
        };
        while let Some(item) = seq.next_element_seed(self.child(size, true))? {
            last.push_back(item);
            if last.len() > self.tail + 1 {
                omitted += last.pop_front().as_ref().map_or(0, count);
            }
        }
        if omitted > 0 {
            omitted += last.pop_front().as_ref().map_or(0, count);
            head.push(placeholder(omitted));
        }
        for item in last {
            let Some((item, least)) = item else {
                return self.give_up();
            };
            size += 1 + least;
            head.push(item);
        }
        self.scalar(Value::Array(head), size)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut size = 2;
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            // The key, its quotes and colon, and the comma before it.
            let around = key.len() + 3 + usize::from(!out.is_empty());
            match map.next_value_seed(self.child(size + around, false))? {
                Some((value, least)) => {
                    size += around + least;
                    out.insert(key, value);
                }
                None => {
                    while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                    return self.give_up();
                }
            }
        }
        self.scalar(Value::Object(out), size)
    }
}

/// Keep the latest complete SSE frames within the cap, skipping a frame
/// that cannot fit on its own. Preserve the bytes and order of frames kept.
pub(super) fn truncate_sse(s: &str, max_bytes: usize) -> (Cow<'_, str>, bool) {
    use aisix_gateway::sse::find_frame_end;

    if s.len() <= max_bytes {
        return (Cow::Borrowed(s), false);
    }
    let mut rest = s;
    let mut oldest = s;
    let mut kept_bytes = 0;
    while let Some(end) = find_frame_end(rest.as_bytes()) {
        if end <= max_bytes {
            while kept_bytes > max_bytes - end {
                let evicted = find_frame_end(oldest.as_bytes()).expect("retained complete frame");
                oldest = &oldest[evicted..];
                if evicted <= max_bytes {
                    kept_bytes -= evicted;
                }
            }
            kept_bytes += end;
        }
        rest = &rest[end..];
    }

    let mut kept = &oldest[..oldest.len() - rest.len()];
    if kept.len() == kept_bytes {
        return (Cow::Borrowed(kept), true);
    }
    // The retained window can span oversize frames that were skipped.
    let mut out = String::with_capacity(kept_bytes);
    while let Some(end) = find_frame_end(kept.as_bytes()) {
        if end <= max_bytes {
            out.push_str(&kept[..end]);
        }
        kept = &kept[end..];
    }
    (Cow::Owned(out), true)
}

/// Truncate `s` to at most `max_bytes`, backing up to the previous UTF-8 char
/// boundary so the slice stays valid. Returns the slice and whether it was cut.
pub(crate) fn truncate_on_char_boundary(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}

/// Cap every string under `v` at `cap` bytes.
fn shrink_strings(v: &mut Value, cap: usize) {
    match v {
        Value::String(s) if s.len() > cap => *s = shrink_string(s, cap),
        Value::Array(items) => items.iter_mut().for_each(|item| shrink_strings(item, cap)),
        Value::Object(map) => map.values_mut().for_each(|item| shrink_strings(item, cap)),
        _ => {}
    }
}

/// The element standing for `omitted` items an array lost.
fn placeholder(omitted: u64) -> Value {
    serde_json::json!({
        "_aisix_truncated": true,
        "omitted_items": omitted,
    })
}

/// `Some(count)` when `v` is an array-sampling placeholder produced by
/// [`Sampled`]; the count it stands for (1 if the field is malformed).
fn placeholder_omitted(v: &Value) -> Option<u64> {
    (v.get("_aisix_truncated") == Some(&Value::Bool(true)))
        .then(|| v.get("omitted_items").and_then(|n| n.as_u64()).unwrap_or(1))
}

const BASE64_OMITTED_PREFIX: &str = "[aisix: base64 data uri omitted,";

fn base64_omitted(original_bytes: usize) -> String {
    format!("{BASE64_OMITTED_PREFIX} {original_bytes} bytes]")
}

/// Replace every base64 media payload under `v` with the omitted-payload
/// placeholder, whatever its type and size; returns whether anything changed.
/// A data URI keeps its head (`data:image/png;base64,`), and a bare payload's
/// siblings stay, so the mime type survives beside the placeholder. Running
/// this twice keeps the original count.
///
/// Recognised by exact form or by the part that declares the field, never by
/// what a string looks like, so a tool argument that happens to be called
/// `file_data` stays: a base64 data URI anywhere; `source.data` of a `type: base64`
/// source on an `image` / `document` block; `input_audio.data` of an `input_audio`
/// part; `file_data` of an `input_file` part or a `file` object; `inlineData.data`
/// beside a mime type; `source.bytes` of an `image` / `document` / `video` / `audio`
/// object;
/// a replayed `image_generation_call`'s `result`; and the image APIs' `b64_json`,
/// `partial_image_b64` and `bytesBase64Encoded`; and an MCP content block's
/// `data` on an `image` / `audio` block beside its `mimeType`, or `resource.blob`
/// on an embedded `resource`.
pub fn omit_base64_media(v: &mut Value) -> bool {
    omit_media(v, false)
}

fn omit_media(v: &mut Value, response: bool) -> bool {
    match v {
        Value::String(s) => omit_data_uri(s),
        Value::Array(items) => items
            .iter_mut()
            .fold(false, |changed, item| omit_media(item, response) | changed),
        Value::Object(map) => {
            let mut changed = match map.get("type").and_then(Value::as_str) {
                Some("image" | "audio")
                    if map.contains_key("mimeType") && map.contains_key("data") =>
                {
                    map.get_mut("data").is_some_and(omit_bare_base64)
                }
                Some("resource") => map
                    .get_mut("resource")
                    .and_then(|resource| resource.get_mut("blob"))
                    .is_some_and(omit_bare_base64),
                Some("image" | "document") => {
                    let base64 = map
                        .get("source")
                        .and_then(|source| source.get("type"))
                        .and_then(Value::as_str)
                        == Some("base64");
                    base64
                        && map
                            .get_mut("source")
                            .and_then(|source| source.get_mut("data"))
                            .is_some_and(omit_bare_base64)
                }
                Some("input_audio") => {
                    let nested = map
                        .get_mut("input_audio")
                        .and_then(|audio| audio.get_mut("data"))
                        .is_some_and(omit_bare_base64);
                    let realtime = response && map.get_mut("audio").is_some_and(omit_bare_base64);
                    nested || realtime
                }
                Some("audio" | "output_audio") if response => {
                    map.get_mut("audio").is_some_and(omit_bare_base64)
                }
                Some("input_file") => map.get_mut("file_data").is_some_and(omit_bare_base64),
                Some("image_generation_call") => {
                    map.get_mut("result").is_some_and(omit_bare_base64)
                }
                Some("response.audio.delta" | "response.output_audio.delta") if response => {
                    map.get_mut("delta").is_some_and(omit_bare_base64)
                }
                Some("redacted_thinking") if response => {
                    map.get_mut("data").is_some_and(omit_bare_base64)
                }
                Some("reasoning" | "compaction") if response => {
                    map.shift_remove("encrypted_content").is_some()
                }
                _ => false,
            };
            for (key, child) in map.iter_mut() {
                changed |= match key.as_str() {
                    "b64_json" | "partial_image_b64" | "bytesBase64Encoded" => {
                        omit_bare_base64(child)
                    }
                    "file" => child.get_mut("file_data").is_some_and(omit_bare_base64),
                    "choices" if response => omit_response_audio(child),
                    "reasoningContent" if response => child
                        .get_mut("redactedContent")
                        .is_some_and(omit_bare_base64),
                    "inlineData" | "inline_data"
                        if child.get("mimeType").is_some() || child.get("mime_type").is_some() =>
                    {
                        child.get_mut("data").is_some_and(omit_bare_base64)
                    }
                    "image" | "document" | "video" | "audio" => child
                        .get_mut("source")
                        .and_then(|source| source.get_mut("bytes"))
                        .is_some_and(omit_bare_base64),
                    _ => false,
                };
                changed |= omit_media(child, response);
            }
            changed
        }
        _ => false,
    }
}

fn omit_data_uri(s: &mut String) -> bool {
    if !is_base64_data_uri(s) {
        return false;
    }
    let Some((head, payload)) = s.split_once(',') else {
        return false;
    };
    if payload.starts_with(BASE64_OMITTED_PREFIX) {
        return false;
    }
    *s = format!("{head},{}", base64_omitted(s.len()));
    true
}

fn omit_bare_base64(v: &mut Value) -> bool {
    let Value::String(s) = v else {
        return false;
    };
    if is_base64_data_uri(s) {
        return omit_data_uri(s);
    }
    if s.is_empty() || s.starts_with(BASE64_OMITTED_PREFIX) {
        return false;
    }
    *s = base64_omitted(s.len());
    true
}

/// Text serialized content must contain, in any case, for [`omit_base64_media`]
/// to find anything, so content with no media is not parsed on the request path.
const MEDIA_NEEDLES: [&str; 12] = [
    // Any JSON escape can spell the rest, so that text has to be parsed.
    "\\u",
    "base64",
    "b64",
    "\"bytes\"",
    "input_audio",
    "input_file",
    "file_data",
    "inlineData",
    "inline_data",
    "image_generation_call",
    "\"mimeType\"",
    "\"blob\"",
];

/// What marks media in JSON that does not parse, such as a stream frame cut
/// partway through a payload or a body nested past the parser's depth limit:
/// everything from the first of these on is dropped.
const CUT_MEDIA_MARKERS: [&str; 11] = [
    ";base64,",
    "\"base64\"",
    "\"bytes\"",
    "\"b64_json\"",
    "\"partial_image_b64\"",
    "\"bytesBase64Encoded\"",
    "\"input_audio\"",
    "\"file_data\"",
    "\"inlineData\"",
    "\"inline_data\"",
    "\"image_generation_call\"",
];

const RESPONSE_MEDIA_MARKERS: [&str; 6] = [
    "\"audio\"",
    "\"response.audio.delta\"",
    "\"response.output_audio.delta\"",
    "\"redacted_thinking\"",
    "\"redactedContent\"",
    "\"encrypted_content\"",
];

// An unfinished object can hide its media kind after a payload or spell a
// field name using escapes. Preserve the preceding diagnostic text.
const UNPARSED_RESPONSE_MEDIA_MARKERS: [&str; 4] = ["\\u", "\"result\"", "\"delta\"", "\"data\""];

/// Where ASCII `needle` first occurs in `s`, in any case. An ASCII match always
/// starts on a character boundary.
fn find_ignore_ascii_case(s: &str, needle: &str) -> Option<usize> {
    s.as_bytes()
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
}

/// [`omit_base64_media`] over serialized content. Content that holds no base64
/// media comes back untouched, byte for byte. Text that does not parse has no
/// fields to walk, so it is cut at the first media marker it shows.
pub fn omit_base64_media_in_json(s: &str) -> Cow<'_, str> {
    omit_base64_media_in_serialized(s, false)
}

/// Omit media and opaque fields from upstream responses before export.
pub fn omit_base64_media_in_response_json(s: &str) -> Cow<'_, str> {
    omit_base64_media_in_serialized(s, true)
}

/// Whether two neighbouring bytes are one of the pairs that
/// [`contains_media_marker`] looks for. Every marker holds one, whatever its
/// case, and they are rare in prompts. Without a branch, so that a block of
/// bytes is tested at once.
const fn is_marker_pair(a: u8, b: u8) -> bool {
    let (letter, next) = (a | 0x20, b | 0x20);
    ((a == b'_') & (next >= b'a') & (next <= b'g'))
        | ((a == b'"') & ((next == b'b') | (next == b'm')))
        | ((a == b'\\') & (next == b'u'))
        | ((a == b'6') & (b == b'4'))
        | ((letter == b'n') & (next == b'l'))
        | ((letter == b'u') & (next == b'd'))
        | ((letter == b'd') & ((next == b'c') | (b == b'_')))
}

/// Each marker beside where its pair is. A marker without one does not compile.
const fn with_pairs<const N: usize>(markers: [&'static str; N]) -> [(&'static str, usize); N] {
    let mut out = [("", 0); N];
    let mut i = 0;
    while i < N {
        let marker = markers[i].as_bytes();
        let mut at = 0;
        while !is_marker_pair(marker[at], marker[at + 1]) {
            at += 1;
        }
        out[i] = (markers[i], at);
        i += 1;
    }
    out
}

fn contains_media_marker(s: &str, response: bool) -> bool {
    const REQUEST: [(&str, usize); 12] = with_pairs(MEDIA_NEEDLES);
    const RESPONSE: [(&str, usize); 6] = with_pairs(RESPONSE_MEDIA_MARKERS);
    const BLOCK: usize = 32;

    let bytes = s.as_bytes();
    let response_markers = if response { RESPONSE.as_slice() } else { &[] };
    // `at` is where a pair was found.
    let marker_around = |at: usize| {
        REQUEST
            .iter()
            .chain(response_markers)
            .any(|(marker, pair)| {
                let marker = marker.as_bytes();
                marker[pair + 1].eq_ignore_ascii_case(&bytes[at + 1])
                    && at
                        .checked_sub(*pair)
                        .and_then(|start| bytes.get(start..start + marker.len()))
                        .is_some_and(|text| text.eq_ignore_ascii_case(marker))
            })
    };
    let mut start = 0;
    while let Some(block) = bytes[start..].first_chunk::<{ BLOCK + 1 }>() {
        let mut found = [false; BLOCK];
        for i in 0..BLOCK {
            found[i] = is_marker_pair(block[i], block[i + 1]);
        }
        if found != [false; BLOCK] && (0..BLOCK).any(|i| found[i] && marker_around(start + i)) {
            return true;
        }
        start += BLOCK;
    }
    bytes[start..]
        .windows(2)
        .enumerate()
        .any(|(i, pair)| is_marker_pair(pair[0], pair[1]) && marker_around(start + i))
}

/// Where text that does not parse as a response's JSON may already be inside a
/// payload.
fn ambiguous_offset(s: &str, response: bool) -> Option<usize> {
    (response && s.trim_start().starts_with(['{', '[']))
        .then_some(UNPARSED_RESPONSE_MEDIA_MARKERS)
        .into_iter()
        .flatten()
        .filter_map(|marker| find_ignore_ascii_case(s, marker))
        .min()
}

/// `s`, which has no fields to walk, up to the first media marker it shows.
fn cut_at_media_marker(s: &str, response: bool) -> Cow<'_, str> {
    let response_markers = if response {
        RESPONSE_MEDIA_MARKERS.as_slice()
    } else {
        &[]
    };
    match CUT_MEDIA_MARKERS
        .iter()
        .chain(response_markers)
        .filter_map(|marker| find_ignore_ascii_case(s, marker))
        .chain(ambiguous_offset(s, response))
        .min()
    {
        Some(at) => Cow::Owned(format!("{}{}", &s[..at], base64_omitted(s.len() - at))),
        None => Cow::Borrowed(s),
    }
}

fn omit_base64_media_in_serialized(s: &str, response: bool) -> Cow<'_, str> {
    if !contains_media_marker(s, response) && ambiguous_offset(s, response).is_none() {
        return Cow::Borrowed(s);
    }
    let Ok(mut root) = serde_json::from_str::<Value>(s) else {
        return cut_at_media_marker(s, response);
    };
    if !omit_media(&mut root, response) {
        return Cow::Borrowed(s);
    }
    Cow::Owned(root.to_string())
}

fn omit_response_audio(choices: &mut Value) -> bool {
    let mut changed = false;
    if let Some(choices) = choices.as_array_mut() {
        for choice in choices {
            for field in ["message", "delta"] {
                changed |= choice
                    .get_mut(field)
                    .and_then(|message| message.pointer_mut("/audio/data"))
                    .is_some_and(omit_bare_base64);
            }
        }
    }
    changed
}

pub fn omit_base64_media_in_json_lines(s: &str) -> Cow<'_, str> {
    if !contains_media_marker(s, true) {
        return Cow::Borrowed(s);
    }
    let mut out = String::new();
    for line in s.split_inclusive('\n') {
        let payload = line.strip_suffix('\n').unwrap_or(line);
        out.push_str(&omit_base64_media_in_response_json(payload));
        if payload.len() < line.len() {
            out.push('\n');
        }
    }
    Cow::Owned(out)
}

/// Keep the original SSE frames unless a data payload carries media. Omit
/// that media without dropping the rest of the response's events.
pub fn omit_base64_media_in_sse(s: &str) -> Cow<'_, str> {
    if !contains_media_marker(s, true) {
        return Cow::Borrowed(s);
    }
    let mut rest = s;
    let mut out = String::new();
    let mut changed = false;
    while !rest.is_empty() {
        let end = aisix_gateway::sse::find_frame_end(rest.as_bytes()).unwrap_or(rest.len());
        let (frame, tail) = rest.split_at(end);
        rest = tail;
        let fields = aisix_gateway::sse::parse_frame(frame.as_bytes());
        if let Some(payload) = fields.data.as_deref() {
            let payload = std::str::from_utf8(payload).expect("SSE payload from UTF-8 input");
            if let Cow::Owned(replacement) = omit_base64_media_in_response_json(payload) {
                let mut from = 0;
                let mut written = false;
                for range in aisix_gateway::sse::data_ranges(frame.as_bytes()) {
                    out.push_str(&frame[from..range.start]);
                    if !written && !range.is_empty() {
                        out.push_str(&replacement);
                        written = true;
                    }
                    from = range.end;
                }
                out.push_str(&frame[from..]);
                changed = true;
                continue;
            }
        }
        out.push_str(frame);
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(s)
    }
}

/// Cap one string value. Base64 data URIs carry no information a log
/// reader can use, so they collapse to a placeholder (detection is exact
/// — bare base64 is left alone rather than guessed at); text keeps a
/// prefix plus an inline marker naming the original size.
fn shrink_string(s: &str, cap: usize) -> String {
    if s.len() <= cap {
        return s.to_owned();
    }
    if is_base64_data_uri(s) {
        return match s.split_once(',') {
            // Omitted at capture: the count there is the original's.
            Some((_, payload)) if payload.starts_with(BASE64_OMITTED_PREFIX) => payload.to_owned(),
            _ => base64_omitted(s.len()),
        };
    }
    let (prefix, _) = truncate_on_char_boundary(s, cap);
    let marked = format!("{prefix}...[aisix: truncated, {} bytes total]", s.len());
    // A string barely over the cap can come out LONGER with the marker
    // appended; keeping the original is then strictly better.
    if marked.len() >= s.len() {
        return s.to_owned();
    }
    marked
}

/// True for `data:<mime>;base64,...` payloads (inline images/audio).
fn is_base64_data_uri(s: &str) -> bool {
    if !s
        .get(..5)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"))
    {
        return false;
    }
    let (head, _) = truncate_on_char_boundary(s, 256);
    head.to_ascii_lowercase().contains(";base64,")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assert_valid_json_within(out: &str, cap: usize) -> Value {
        assert!(
            out.len() <= cap,
            "output must honor the byte cap: {} > {cap}",
            out.len()
        );
        serde_json::from_str(out).expect("truncated JSON content must stay valid JSON")
    }

    /// The search finds what one case-insensitive expression of all markers
    /// finds, wherever a marker, or a text one byte short of it, lies in the
    /// blocks that it reads.
    #[test]
    fn media_marker_search_agrees_with_a_regex() {
        let regex_of = |markers: &[&str]| {
            let any: Vec<String> = markers.iter().map(|m| regex::escape(m)).collect();
            regex::RegexBuilder::new(&any.join("|"))
                .case_insensitive(true)
                .unicode(false)
                .build()
                .unwrap()
        };
        let all = [MEDIA_NEEDLES.as_slice(), &RESPONSE_MEDIA_MARKERS].concat();
        let (request, response) = (regex_of(&MEDIA_NEEDLES), regex_of(&all));
        let agree = |text: &str| {
            for (is_response, regex) in [(false, &request), (true, &response)] {
                let found = contains_media_marker(text, is_response);
                assert_eq!(found, regex.is_match(text), "{is_response} {text:?}");
            }
        };
        for marker in &all {
            for form in [
                (*marker).to_owned(),
                marker.to_ascii_uppercase(),
                marker.to_ascii_lowercase(),
                marker[1..].to_owned(),
                marker[..marker.len() - 1].to_owned(),
                format!("{}~{}", &marker[..1], &marker[1..]),
                marker.replace('_', "-"),
            ] {
                assert!(contains_media_marker(marker, true), "{marker}");
                for before in 0..70 {
                    for after in [0, 1, 40] {
                        // Neighbours that are pairs themselves, or not ASCII.
                        for fill in [" ", "_", "n", "\"", "\u{fc}"] {
                            let (before, after) = (fill.repeat(before), fill.repeat(after));
                            agree(&format!("{before}{form}{after}"));
                        }
                    }
                }
            }
        }
        // Every pair of bytes a pair could be confused with.
        for a in 0..128u8 {
            for b in 0..128u8 {
                agree(&format!("in{}{}ineData", char::from(a), char::from(b)));
                agree(&format!("b{}{}", char::from(a), char::from(b)));
                agree(&format!("{}{}", char::from(a), char::from(b)));
            }
        }
        agree("");
    }

    #[test]
    fn under_cap_content_is_untouched() {
        let (out, cut) = truncate_content("{\"a\":1}", 128);
        assert_eq!(out, "{\"a\":1}");
        assert!(!cut);
    }

    #[test]
    fn large_array_is_sampled_head_and_tail_with_placeholder() {
        let messages: Vec<Value> = (0..200)
            .map(|i| json!({"role": "user", "content": format!("message number {i} padded {}", "x".repeat(40))}))
            .collect();
        let s = serde_json::to_string(&json!({ "messages": messages })).unwrap();
        assert!(s.len() > 4096);

        let (out, cut) = truncate_content(&s, 4096);
        assert!(cut);
        let v = assert_valid_json_within(&out, 4096);

        let arr = v["messages"].as_array().unwrap();
        // Head kept, tail kept, one placeholder in between.
        assert!(arr.first().unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("message number 0"));
        assert!(arr.last().unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("message number 199"));
        let placeholder = arr
            .iter()
            .find(|e| e["_aisix_truncated"] == json!(true))
            .expect("array sampling must leave an explicit placeholder");
        let omitted = placeholder["omitted_items"].as_u64().unwrap();
        assert!(omitted > 0);
        // kept + omitted accounts for every original element.
        assert_eq!(arr.len() as u64 - 1 + omitted, 200);
    }

    #[test]
    fn long_string_field_keeps_prefix_and_names_original_size() {
        let s = serde_json::to_string(
            &json!({ "content": format!("The quick brown fox. {}", "words and more words ".repeat(600)) }),
        )
        .unwrap();
        let orig_content_len = s.len();
        let (out, cut) = truncate_content(&s, 2048);
        assert!(cut);
        let v = assert_valid_json_within(&out, 2048);
        let content = v["content"].as_str().unwrap();
        assert!(
            content.starts_with("The quick brown fox."),
            "prefix must survive"
        );
        assert!(
            content.contains("[aisix: truncated,"),
            "inline marker must say the field was cut: {content}"
        );
        assert!(content.contains("bytes total]"));
        assert!(orig_content_len > 2048);
    }

    #[test]
    fn nested_object_keeps_keys_and_hierarchy() {
        let s = serde_json::to_string(&json!({
            "model": "m1",
            "options": {
                "system": "s".repeat(3000),
                "temperature": 0.5,
                "nested": { "deep": { "text": "t".repeat(3000), "keep": 42 } }
            }
        }))
        .unwrap();
        let (out, cut) = truncate_content(&s, 1024);
        assert!(cut);
        let v = assert_valid_json_within(&out, 1024);
        // Every level of the hierarchy is still addressable.
        assert_eq!(v["model"], "m1");
        assert_eq!(v["options"]["temperature"], 0.5);
        assert_eq!(v["options"]["nested"]["deep"]["keep"], 42);
        assert!(v["options"]["nested"]["deep"]["text"]
            .as_str()
            .unwrap()
            .contains("[aisix: truncated,"));
    }

    #[test]
    fn base64_media_is_omitted_whatever_its_type_and_size_and_only_once() {
        let uri = format!("data:image/png;base64,{}", "A".repeat(8));
        let pdf = format!("data:application/pdf;base64,{}", "A".repeat(8));
        let omitted = |n: usize| format!("[aisix: base64 data uri omitted, {n} bytes]");
        let mut v = json!({"messages": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "image_url", "image_url": {"url": "data:;base64,QUJD"}},
            {"type": "input_image", "image_url": uri},
            {"images": [{"type": "image_url", "image_url": {"url": uri}}]},
            {"type": "tool_result", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
            ]},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "QUJD"}},
            {"type": "image_generation_call", "result": "QUJD"},
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
            {"type": "file", "file": {"file_data": pdf, "filename": "a.pdf"}},
            {"type": "input_file", "file_data": "QUJD"},
            {"inlineData": {"mimeType": "image/png", "data": "QUJD"}},
            {"image": {"format": "png", "source": {"bytes": "QUJD"}}},
            {"b64_json": "QUJD", "revised_prompt": "a cat"},
            {"url": "data:image/png;BASE64,QUJD"},
            {"type": "image", "data": "QUJD", "mimeType": "image/png"},
            {"type": "audio", "data": "QUJD", "mimeType": "audio/wav"},
            {"type": "resource", "resource": {"uri": "file:///a", "blob": "QUJD"}},
        ]});
        assert!(omit_base64_media(&mut v));
        let once = v.clone();
        assert!(!omit_base64_media(&mut v), "a second pass finds nothing");
        assert_eq!(v, once);

        let m = &v["messages"];
        let kept = format!("data:image/png;base64,{}", omitted(uri.len()));
        assert_eq!(m[0]["image_url"]["url"], kept);
        assert_eq!(
            m[1]["image_url"]["url"],
            format!("data:;base64,{}", omitted(17))
        );
        assert_eq!(m[2]["image_url"], kept);
        assert_eq!(m[3]["images"][0]["image_url"]["url"], kept);
        let source = &m[4]["content"][0]["source"];
        assert_eq!(source["media_type"], "image/png");
        assert_eq!(source["data"], omitted(4));
        assert_eq!(m[5]["source"]["media_type"], "application/pdf");
        assert_eq!(m[5]["source"]["data"], omitted(4));
        assert_eq!(m[6]["result"], omitted(4));
        assert_eq!(m[7]["input_audio"]["data"], omitted(4));
        assert_eq!(m[7]["input_audio"]["format"], "wav");
        assert_eq!(
            m[8]["file"]["file_data"],
            format!("data:application/pdf;base64,{}", omitted(pdf.len()))
        );
        assert_eq!(m[8]["file"]["filename"], "a.pdf");
        assert_eq!(m[9]["file_data"], omitted(4));
        assert_eq!(m[10]["inlineData"]["data"], omitted(4));
        assert_eq!(m[11]["image"]["source"]["bytes"], omitted(4));
        assert_eq!(m[12]["b64_json"], omitted(4));
        assert_eq!(m[12]["revised_prompt"], "a cat");
        assert_eq!(
            m[13]["url"],
            format!("data:image/png;BASE64,{}", omitted(26))
        );
    }

    #[test]
    fn urls_and_ordinary_fields_are_not_base64_media() {
        let mut v = json!({
            "a": {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            "b": {"type": "image_url", "image_url": {"url": "data:image/svg+xml,<svg/>"}},
            "c": {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
            "d": {"type": "text", "text": "QUJDQUJDQUJDQUJDQUJD"},
            "e": {"data": "QUJDQUJDQUJDQUJDQUJD", "result": "QUJD"},
            "f": {"type": "tool_use", "input": {"file_data": "col1,col2", "source": {"bytes": "hi"}}},
            "g": {"args": {"source": {"type": "base64", "data": "plain text"}, "inlineData": {"data": "x"}}},
            "h": {"type": "image", "data": "QUJD"},
            "i": {"type": "text", "data": "QUJD", "mimeType": "text/plain"},
            "j": {"type": "resource", "resource": {"uri": "file:///a", "text": "QUJD"}},
            "k": {"blob": "QUJD"},
        });
        let before = v.clone();
        assert!(!omit_base64_media(&mut v));
        assert_eq!(v, before);
    }

    #[test]
    fn serialized_content_without_base64_media_comes_back_byte_identical() {
        for s in [
            r#"{ "z": 1, "a": "no media" }"#,
            r#"{ "z": 1, "a": "mentions base64" }"#,
            r#"{ "note": "the b64_json field", "n": 1.0 }"#,
            "not json, mentions base64",
        ] {
            assert!(matches!(omit_base64_media_in_json(s), Cow::Borrowed(b) if b == s));
        }
    }

    #[test]
    fn json_cut_partway_through_a_payload_is_cut_at_the_media_marker() {
        for (cut, kept) in [
            (r#"{"type":"x","b64_json":"QUJDQUJD"#, r#"{"type":"x","#),
            (
                r#"{"url":"data:image/png;base64,QUJDQUJD"#,
                r#"{"url":"data:image/png"#,
            ),
            (r#"{"inlineData":{"data":"QUJD"#, "{"),
            (
                r#"{"url":"data:image/png;BASE64,QUJDQUJD"#,
                r#"{"url":"data:image/png"#,
            ),
            (
                r#"{"source":{"type":"base64","data":"QUJD"#,
                r#"{"source":{"type":"#,
            ),
        ] {
            let out = omit_base64_media_in_json(cut);
            assert!(out.starts_with(kept), "{out}");
            assert!(out.contains(BASE64_OMITTED_PREFIX), "{out}");
            assert!(!out.contains("QUJD"), "{out}");
        }
    }

    #[test]
    fn response_cut_before_the_item_type_omits_ciphertext() {
        let cut = r#"{"summary":[{"text":"readable"}],"encrypted_content":"ciphertext-prefix"#;
        let out = omit_base64_media_in_response_json(cut);
        assert!(out.starts_with(r#"{"summary":[{"text":"readable"}],"#));
        assert!(!out.contains("ciphertext-prefix"));
    }

    #[test]
    fn a_body_nested_past_the_parser_limit_still_loses_its_payload() {
        let depth = 300;
        let body = format!(
            "{}\"data:image/png;base64,QUJD\"{}",
            "[".repeat(depth),
            "]".repeat(depth)
        );
        assert!(serde_json::from_str::<Value>(&body).is_err());
        let out = omit_base64_media_in_json(&body);
        assert!(!out.contains("QUJD"), "{out}");
    }

    #[test]
    fn every_recognised_field_passes_the_needle_scan() {
        for s in [
            r#"{"image": {"source": {"bytes": "QUJD"}}}"#,
            r#"{"type": "input_audio", "input_audio": {"data": "QUJD"}}"#,
            r#"{"type": "input_file", "file_data": "QUJD"}"#,
            r#"{"file": {"file_data": "QUJD"}}"#,
            r#"{"inlineData": {"mimeType": "image/png", "data": "QUJD"}}"#,
            r#"{"inline_data": {"mime_type": "image/png", "data": "QUJD"}}"#,
            r#"{"type": "image_generation_call", "result": "QUJD"}"#,
            r#"{"type": "image", "source": {"type": "base64", "data": "QUJD"}}"#,
            r#"{"b64_json": "QUJD"}"#,
            r#"{"partial_image_b64": "QUJD"}"#,
            r#"{"bytesBase64Encoded": "QUJD"}"#,
            r#"{"u": "data:image/png;base64,QUJD"}"#,
            r#"{"u": "data:image/png;BASE64,QUJD"}"#,
            r#"{"u": "data:image/png;ba\u0073e64,QUJD"}"#,
            r#"{"\u0062\u0036\u0034_json": "QUJD"}"#,
            r#"{"type": "image", "data": "QUJD", "mimeType": "image/png"}"#,
            r#"{"type": "resource", "resource": {"blob": "QUJD"}}"#,
        ] {
            assert!(
                omit_base64_media_in_json(s).contains("[aisix: base64 data uri omitted, "),
                "{s}"
            );
        }
    }

    #[test]
    fn the_tightest_rung_keeps_the_original_count_of_an_omitted_image() {
        let scrubbed = "data:image/png;base64,[aisix: base64 data uri omitted, 123456 bytes]";
        assert_eq!(
            shrink_string(scrubbed, 32),
            "[aisix: base64 data uri omitted, 123456 bytes]"
        );
    }

    #[test]
    fn data_uri_collapses_to_placeholder() {
        let blob = format!("data:image/png;base64,{}", "AAAA".repeat(2000));
        let s = serde_json::to_string(&json!({ "image_url": { "url": blob } })).unwrap();
        let (out, cut) = truncate_content(&s, 1024);
        assert!(cut);
        let v = assert_valid_json_within(&out, 1024);
        let url = v["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("[aisix: base64 data uri omitted,"), "{url}");
    }

    #[test]
    fn bare_base64_gets_prefix_marker_not_placeholder() {
        // Bare base64 (no data-URI wrapper) is indistinguishable from a
        // long opaque token, so it takes the generic prefix+marker path —
        // detection stays exact rather than heuristic.
        let blob = "QUJDREVGR0g=".repeat(500);
        let s = serde_json::to_string(&json!({ "audio": blob })).unwrap();
        let (out, _) = truncate_content(&s, 1024);
        let v = assert_valid_json_within(&out, 1024);
        assert!(v["audio"].as_str().unwrap().contains("[aisix: truncated,"));
    }

    #[test]
    fn multibyte_utf8_stays_valid_through_string_truncation() {
        let s =
            serde_json::to_string(&json!({ "content": "非常长的中文内容".repeat(800) })).unwrap();
        let (out, cut) = truncate_content(&s, 2048);
        assert!(cut);
        let v = assert_valid_json_within(&out, 2048);
        // Parsing back proves both valid JSON and valid UTF-8 inside the value.
        assert!(v["content"]
            .as_str()
            .unwrap()
            .contains("[aisix: truncated,"));
    }

    #[test]
    fn non_json_text_keeps_the_byte_cut_behavior() {
        let text = "plain log line ".repeat(200);
        let (out, cut) = truncate_content(&text, 100);
        assert!(cut);
        assert_eq!(out.len(), 100);
        assert!(text.starts_with(&*out));
    }

    #[test]
    fn barely_over_cap_json_still_comes_back_valid() {
        // A payload a few bytes over the cap must not come back as broken
        // JSON — the old behavior would slice mid-token.
        let s = serde_json::to_string(&json!({
            "messages": [{ "role": "user", "content": "c".repeat(600) }]
        }))
        .unwrap();
        let cap = s.len() - 3;
        let (out, cut) = truncate_content(&s, cap);
        assert!(cut);
        assert_valid_json_within(&out, cap);
    }

    #[test]
    fn only_the_longest_strings_lose_what_is_over_the_cap() {
        let turn = |c: &str, n: usize| json!({"role": "user", "content": c.repeat(n)});
        let mut messages: Vec<Value> = (0..200).map(|_| turn("s", 1_000)).collect();
        messages.push(turn("a", 60_000));
        messages.push(turn("\"", 40_000));
        messages.push(turn("m", 20_000));
        let s = json!({ "messages": messages }).to_string();
        for over in [100, 10_000, 100_000] {
            let cap = s.len() - over;
            let (out, cut) = truncate_content(&s, cap);
            assert!(cut);
            let v = assert_valid_json_within(&out, cap);
            assert!(out.len() > cap - cap / 50, "{} of {cap} used", out.len());
            assert_eq!(v["messages"].as_array().unwrap().len(), 203);
            assert_eq!(v["messages"][7], messages[7]);
            assert_eq!(v["messages"][202] == messages[202], over < 100_000);
        }
    }

    #[test]
    fn impossible_cap_falls_back_to_byte_cut() {
        // Even the tightest rung can't fit a JSON document into 8 bytes;
        // the byte cap still wins via the fallback cut.
        let s = serde_json::to_string(&json!({ "a": "b".repeat(100) })).unwrap();
        let (out, cut) = truncate_content(&s, 8);
        assert!(cut);
        assert_eq!(out.len(), 8);
    }

    #[test]
    fn structured_truncation_composes_across_two_caps() {
        // Handler-side capture runs at the largest exporter cap; each
        // exporter then re-truncates to its own smaller cap. The second
        // pass sees the first pass's (valid JSON) output and must keep it
        // valid JSON — AND keep the omitted-items accounting true to the
        // ORIGINAL element count (a dropped stage-1 placeholder folds its
        // count into the stage-2 placeholder instead of counting as 1).
        let messages: Vec<Value> = (0..300)
            .map(|i| json!({"role": "user", "content": format!("msg {i} {}", "y".repeat(100))}))
            .collect();
        let s = serde_json::to_string(&json!({ "messages": messages })).unwrap();
        let (first, _) = truncate_content(&s, 8192);
        assert_valid_json_within(&first, 8192);
        let (second, cut) = truncate_content(&first, 2048);
        assert!(cut);
        let v = assert_valid_json_within(&second, 2048);

        let arr = v["messages"].as_array().unwrap();
        assert!(arr.len() >= 3);
        let (mut kept, mut omitted) = (0u64, 0u64);
        for item in arr {
            match placeholder_omitted(item) {
                Some(n) => omitted += n,
                None => kept += 1,
            }
        }
        assert_eq!(
            kept + omitted,
            300,
            "kept + omitted must account for every original element \
             across both truncation stages (got kept={kept}, omitted={omitted})",
        );
    }

    /// Any JSON shape, sized by `next`: scalars, long strings, base64 media,
    /// earlier placeholders, and arrays past the sampling thresholds.
    fn generated(next: &mut dyn FnMut(u64) -> u64, depth: u32) -> Value {
        match next(if depth == 0 { 5 } else { 10 }) {
            0 => Value::Null,
            1 => json!(next(100_000)),
            2 => json!(next(100_000) as f64 / 7.0),
            3 => json!("ab \"é中\n".repeat(next(300) as usize)),
            4 => {
                let payload = "QUJD".repeat(next(300) as usize);
                match next(3) {
                    0 => {
                        json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}})
                    }
                    1 => json!({"b64_json": payload}),
                    _ => json!(format!("data:image/png;base64,{payload}")),
                }
            }
            5 => json!({"_aisix_truncated": true, "omitted_items": next(50) + 1}),
            6 | 7 => (0..next(30) * next(5))
                .map(|_| generated(next, depth - 1))
                .collect(),
            _ => Value::Object(
                (0..next(6))
                    .map(|i| (format!("key_{i}"), generated(next, depth - 1)))
                    .collect(),
            ),
        }
    }

    /// Sampling while parsing gives, byte for byte, what sampling the whole
    /// parsed document gives.
    #[test]
    fn content_comes_out_as_if_the_whole_document_had_been_parsed_first() {
        fn sample(v: &Value, head: usize, tail: usize) -> Value {
            match v {
                Value::Array(items) => {
                    let mut out: Vec<Value> = items.iter().map(|i| sample(i, head, tail)).collect();
                    if out.len() > head.saturating_add(tail + 1) {
                        // A dropped placeholder from an earlier pass stands
                        // for the items it replaced.
                        let dropped = head..out.len() - tail;
                        let omitted = out[dropped.clone()]
                            .iter()
                            .map(|i| placeholder_omitted(i).unwrap_or(1))
                            .sum();
                        out.splice(dropped, [placeholder(omitted)]);
                    }
                    Value::Array(out)
                }
                Value::Object(map) => map
                    .iter()
                    .map(|(k, val)| (k.clone(), sample(val, head, tail)))
                    .collect(),
                other => other.clone(),
            }
        }

        fn from_whole_tree(s: &str, cap: usize) -> (String, bool) {
            if s.len() <= cap {
                return (s.to_owned(), false);
            }
            if let Ok(root) = serde_json::from_str::<Value>(s) {
                for &(shortest, head, tail) in LADDER {
                    let mut v = sample(&root, head, tail);
                    if json_len(&v) <= cap || cut_longest_strings(&mut v, shortest, cap) {
                        return (v.to_string(), true);
                    }
                }
            }
            (truncate_on_char_boundary(s, cap).0.to_owned(), true)
        }

        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        let mut sampled = 0;
        for i in 0..300 {
            let doc = generated(&mut next, 2);
            let mut text = if i % 5 == 0 {
                serde_json::to_string_pretty(&doc).unwrap()
            } else {
                doc.to_string()
            };
            if i % 17 == 0 {
                let cut = truncate_on_char_boundary(&text, text.len() * 2 / 3).0.len();
                text.truncate(cut);
            }
            let cap = match i % 3 {
                0 => next(200),
                1 => next(3000),
                _ => next(text.len() as u64 + 2),
            } as usize;

            let expected = from_whole_tree(&text, cap);
            let (out, cut) = truncate_content(&text, cap);
            assert_eq!((out.into_owned(), cut), expected, "cap {cap}: {text}");
            sampled += usize::from(cut && serde_json::from_str::<Value>(&expected.0).is_ok());

            let expected = from_whole_tree(&omit_base64_media_in_json(&text), cap);
            let (out, cut) = truncate_without_media(&text, cap);
            assert_eq!((out.into_owned(), cut), expected, "cap {cap}: {text}");
        }
        assert!(sampled > 50, "only {sampled} documents were sampled");
    }
}
