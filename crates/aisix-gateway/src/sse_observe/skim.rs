//! A conservative read of one SSE `data` payload, for deciding whether the
//! full parse in [`super::frame`] could change the summary at all.
//!
//! The read walks the JSON grammar without building anything and gives up
//! (`None`) on whatever it cannot vouch for, so that a payload it accepts is
//! one the full parse also accepts:
//!
//! - it is stricter than the full parse everywhere: no surrogate `\u`
//!   escape, no exponent, no number longer than 32 bytes, no key with an
//!   escape, at most 64 levels of nesting (the caller checks UTF-8 first);
//! - it reports every key, at any depth, whose value the full parse would
//!   count as a fact, so a payload carrying one is parsed unless that fact
//!   is already settled;
//! - it gives up on a value that ends the stream's classification outright
//!   (a top-level non-null `error`, a non-empty finish or stop reason), and
//!   on a top-level `type`, `object`, `choices` or `candidates` of a shape it
//!   does not decide on.

use std::ops::Range;

use super::{may_run_by_caller, part_kind, PartKind};

const MAX_DEPTH: usize = 64;
const MAX_NUMBER: usize = 32;

/// What a payload's full parse could read, as far as the summary goes.
#[derive(Debug, Default)]
pub(super) struct Skim<'a> {
    /// The top-level `type`, empty when absent.
    pub(super) kind: &'a str,
    /// The top-level `object`, empty when absent.
    pub(super) object: &'a str,
    /// The top-level `choices` is an array.
    pub(super) choices: bool,
    /// The top-level `candidates` is an array.
    pub(super) candidates: bool,
    /// Facts the payload could set.
    pub(super) text: bool,
    pub(super) reasoning: bool,
    pub(super) tool: bool,
    /// A call the caller may have to run.
    pub(super) calls: bool,
}

enum Value {
    Null,
    True,
    Str { range: Range<usize>, escaped: bool },
    Array { empty: bool },
    Object,
    Other,
}

impl Value {
    /// A string the full parse reads as non-empty: an escape never decodes
    /// to nothing.
    fn filled(&self) -> bool {
        matches!(self, Self::Str { range, .. } if !range.is_empty())
    }
}

pub(super) fn skim(payload: &str) -> Option<Skim<'_>> {
    let mut reader = Reader {
        text: payload,
        bytes: payload.as_bytes(),
        at: 0,
        out: Skim::default(),
    };
    reader.ws();
    if reader.peek()? != b'{' {
        return None;
    }
    reader.object(1)?;
    reader.ws();
    (reader.at == reader.bytes.len()).then_some(reader.out)
}

/// How many bytes of a string come before its first quote, backslash or control
/// character, eight at a time; `None` when there is no such byte.
fn plain_len(bytes: &[u8]) -> Option<usize> {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    // The high bit of every byte below `n`, for `n` up to 0x80. A borrow can
    // also mark a byte above one that is, so only the lowest mark counts.
    let below = |word: u64, n: u8| word.wrapping_sub(ONES * u64::from(n)) & !word & HIGH;
    let mut at = 0;
    while let Some(chunk) = bytes[at..].first_chunk() {
        let word = u64::from_le_bytes(*chunk);
        let found = below(word, 0x20)
            | below(word ^ (ONES * u64::from(b'"')), 1)
            | below(word ^ (ONES * u64::from(b'\\')), 1);
        if found != 0 {
            return Some(at + found.trailing_zeros() as usize / 8);
        }
        at += 8;
    }
    bytes[at..]
        .iter()
        .position(|&b| b == b'"' || b == b'\\' || b < 0x20)
        .map(|end| at + end)
}

struct Reader<'a> {
    text: &'a str,
    bytes: &'a [u8],
    at: usize,
    out: Skim<'a>,
}

impl<'a> Reader<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        self.at += usize::from(found);
        found
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    /// `depth` is this object's nesting level; the payload itself is 1.
    fn object(&mut self, depth: usize) -> Option<()> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.at += 1;
        self.ws();
        if self.eat(b'}') {
            return Some(());
        }
        loop {
            if self.peek()? != b'"' {
                return None;
            }
            let (key, escaped) = self.string()?;
            if escaped {
                return None;
            }
            self.ws();
            if !self.eat(b':') {
                return None;
            }
            self.ws();
            let value = self.value(depth)?;
            let text = self.text;
            self.key(&text[key], value, depth == 1)?;
            self.ws();
            if self.eat(b'}') {
                return Some(());
            }
            if !self.eat(b',') {
                return None;
            }
            self.ws();
        }
    }

    /// Whether the array is empty.
    fn array(&mut self, depth: usize) -> Option<bool> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.at += 1;
        self.ws();
        if self.eat(b']') {
            return Some(true);
        }
        loop {
            self.value(depth)?;
            self.ws();
            if self.eat(b']') {
                return Some(false);
            }
            if !self.eat(b',') {
                return None;
            }
            self.ws();
        }
    }

    /// A value inside a container at `depth`.
    fn value(&mut self, depth: usize) -> Option<Value> {
        Some(match self.peek()? {
            b'{' => {
                self.object(depth + 1)?;
                Value::Object
            }
            b'[' => Value::Array {
                empty: self.array(depth + 1)?,
            },
            b'"' => {
                let (range, escaped) = self.string()?;
                Value::Str { range, escaped }
            }
            b'n' => {
                self.literal(b"null")?;
                Value::Null
            }
            b't' => {
                self.literal(b"true")?;
                Value::True
            }
            b'f' => {
                self.literal(b"false")?;
                Value::Other
            }
            _ => {
                self.number()?;
                Value::Other
            }
        })
    }

    fn literal(&mut self, word: &[u8]) -> Option<()> {
        let end = self.at + word.len();
        (self.bytes.get(self.at..end)? == word).then(|| self.at = end)
    }

    fn number(&mut self) -> Option<()> {
        let start = self.at;
        self.eat(b'-');
        match self.peek()? {
            b'0' => self.at += 1,
            b'1'..=b'9' => self.digits(),
            _ => return None,
        }
        if self.eat(b'.') {
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            self.digits();
        }
        // An exponent or a long literal is where the full parse can find a
        // number out of range; leave both to it.
        (!matches!(self.peek(), Some(b'e' | b'E')) && self.at - start <= MAX_NUMBER).then_some(())
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
    }

    /// A string's content range, and whether it holds an escape.
    fn string(&mut self) -> Option<(Range<usize>, bool)> {
        self.at += 1;
        let start = self.at;
        let mut escaped = false;
        loop {
            let end = self.at + plain_len(&self.bytes[self.at..])?;
            self.at = end + 1;
            match self.bytes[end] {
                b'"' => return Some((start..end, escaped)),
                b'\\' => {}
                _ => return None,
            }
            escaped = true;
            match self.peek()? {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.at += 1,
                b'u' => {
                    let hex = self.bytes.get(self.at + 1..self.at + 5)?;
                    // A surrogate parses only when paired; leave it to the
                    // full parse.
                    let surrogate = matches!(hex[0], b'd' | b'D')
                        && matches!(hex[1], b'8'..=b'9' | b'a'..=b'f' | b'A'..=b'F');
                    if surrogate || !hex.iter().all(u8::is_ascii_hexdigit) {
                        return None;
                    }
                    self.at += 5;
                }
                _ => return None,
            }
        }
    }

    fn key(&mut self, name: &str, value: Value, top: bool) -> Option<()> {
        let text = self.text;
        let out = &mut self.out;
        // Each key as the slots that read it under this name count it.
        match name {
            "finish_reason" | "finishReason" | "stop_reason" if value.filled() => return None,
            "text" | "content" | "delta" | "refusal" => out.text |= value.filled(),
            "reasoning_content" | "reasoning" => out.reasoning |= value.filled(),
            "thought" => out.reasoning |= matches!(value, Value::True),
            "tool_calls" => out.tool |= matches!(value, Value::Array { empty: false }),
            "function_call" | "functionCall" => out.tool |= matches!(value, Value::Object),
            _ => {}
        }
        if !top {
            if let ("type", Value::Str { range, escaped }) = (name, value) {
                if escaped {
                    return None;
                }
                let kind = &text[range];
                out.calls |= may_run_by_caller(kind);
                match part_kind(kind) {
                    PartKind::Text => out.text = true,
                    PartKind::Reasoning => out.reasoning = true,
                    PartKind::Tool => out.tool = true,
                    PartKind::Message | PartKind::Other => {}
                }
            }
            return Some(());
        }
        // A repeated key overwrites, as the full parse's last value wins.
        match (name, value) {
            (
                "type",
                Value::Str {
                    range,
                    escaped: false,
                },
            ) => out.kind = &text[range],
            (
                "object",
                Value::Str {
                    range,
                    escaped: false,
                },
            ) => out.object = &text[range],
            ("error", Value::Null) => {}
            ("choices", Value::Array { .. }) => out.choices = true,
            ("candidates", Value::Array { .. }) => out.candidates = true,
            ("error" | "type" | "object" | "choices" | "candidates", _) => return None,
            _ => {}
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::plain_len;

    /// Against the byte-by-byte search, for every byte at every place of a
    /// word, in front of every byte that could be mistaken for an end.
    #[test]
    fn plain_len_stops_at_the_first_byte_that_ends_a_run() {
        let ends = |b: u8| b == b'"' || b == b'\\' || b < 0x20;
        for len in 0..20 {
            for at in 0..len {
                for byte in 0..=u8::MAX {
                    for around in [b'a', b'!', b'#', b' ', b']', 0x7f, 0x80, 0xff, b'"', 0] {
                        let mut bytes = vec![b'a'; len];
                        bytes[at..].fill(around);
                        bytes[at] = byte;
                        assert_eq!(
                            plain_len(&bytes),
                            bytes.iter().position(|&b| ends(b)),
                            "{bytes:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(plain_len(b""), None);
    }
}
