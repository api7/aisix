//! JSON read and written with fewer instructions than plain `serde_json`
//! calls take, and with the same result: the same values, the same bytes and
//! the same errors.
//!
//! `serde_json` looks at a string one byte at a time to find what needs a
//! backslash. A request of an agent is mostly long strings, so the search
//! here takes eight bytes at once. Numbers are still `serde_json`'s own, and
//! so is every value this writer does not take.

use std::cell::Cell;

use bytes::Bytes;
use serde::de::DeserializeOwned;
use serde::ser::{self, Error as _, Impossible, Serialize};
use serde_json::{Error, Result};

/// How much buffer a worker keeps for the next body.
const KEPT_BUFFER: usize = 256 * 1024;

thread_local! {
    static BUFFER: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

/// `serde_json::from_slice`, which checks each string of the body for UTF-8
/// by itself. Here the body is checked once.
pub fn from_slice<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    match std::str::from_utf8(bytes) {
        Ok(text) => serde_json::from_str(text),
        Err(_) => serde_json::from_slice(bytes),
    }
}

/// `value.to_string()`, which writes through `core::fmt`.
pub fn to_string(value: &serde_json::Value) -> String {
    let mut buf = Vec::new();
    let written = value.serialize(Writer(&mut buf));
    let text = written.ok().and_then(|()| String::from_utf8(buf).ok());
    text.unwrap_or_else(|| value.to_string())
}

/// The bytes of `serde_json::to_vec(value)`, in a buffer of exactly their
/// size.
pub(crate) fn to_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Bytes> {
    // Growing a new buffer would copy the text again at each doubling.
    let mut buf = BUFFER.take();
    buf.clear();
    if value.serialize(Writer(&mut buf)).is_err() {
        // A value that cannot be written gets `serde_json`'s error.
        buf.clear();
        serde_json::to_writer(&mut buf, value)?;
    }
    if buf.capacity() > KEPT_BUFFER {
        buf.shrink_to_fit();
        return Ok(Bytes::from(buf));
    }
    let bytes = Bytes::copy_from_slice(&buf);
    BUFFER.set(buf);
    Ok(bytes)
}

/// Compact JSON at the end of a buffer. A map key that is no string, an enum
/// variant with data and the types private to `serde_json` are an error here:
/// the caller lets `serde_json` write the whole value then.
struct Writer<'a>(&'a mut Vec<u8>);

/// The rest of an array or an object.
struct Items<'a> {
    out: &'a mut Vec<u8>,
    first: bool,
    close: u8,
}

fn not_taken<T>() -> Result<T> {
    Err(Error::custom("left to serde_json"))
}

macro_rules! scalars {
    ($($method:ident: $type:ty),* $(,)?) => {
        $(
            fn $method(self, value: $type) -> Result<()> {
                serde_json::to_writer(self.0, &value)
            }
        )*
    };
}

impl<'a> ser::Serializer for Writer<'a> {
    type Ok = ();
    type Error = Error;
    type SerializeSeq = Items<'a>;
    type SerializeTuple = Items<'a>;
    type SerializeTupleStruct = Items<'a>;
    type SerializeTupleVariant = Impossible<(), Error>;
    type SerializeMap = Items<'a>;
    type SerializeStruct = Items<'a>;
    type SerializeStructVariant = Impossible<(), Error>;

    scalars! {
        serialize_bool: bool,
        serialize_i8: i8,
        serialize_i16: i16,
        serialize_i32: i32,
        serialize_i64: i64,
        serialize_i128: i128,
        serialize_u8: u8,
        serialize_u16: u16,
        serialize_u32: u32,
        serialize_u64: u64,
        serialize_u128: u128,
        serialize_f32: f32,
        serialize_f64: f64,
        serialize_char: char,
    }

    fn serialize_str(self, value: &str) -> Result<()> {
        write_str(self.0, value);
        Ok(())
    }

    fn serialize_bytes(self, _: &[u8]) -> Result<()> {
        not_taken()
    }

    fn serialize_none(self) -> Result<()> {
        self.serialize_unit()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<()> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<()> {
        self.0.extend_from_slice(b"null");
        Ok(())
    }

    fn serialize_unit_struct(self, _: &'static str) -> Result<()> {
        self.serialize_unit()
    }

    fn serialize_unit_variant(self, _: &'static str, _: u32, variant: &'static str) -> Result<()> {
        self.serialize_str(variant)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<()> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<()> {
        not_taken()
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<Items<'a>> {
        Ok(self.items(b'[', b']'))
    }

    fn serialize_tuple(self, _: usize) -> Result<Items<'a>> {
        Ok(self.items(b'[', b']'))
    }

    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Items<'a>> {
        Ok(self.items(b'[', b']'))
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant> {
        not_taken()
    }

    fn serialize_map(self, _: Option<usize>) -> Result<Items<'a>> {
        Ok(self.items(b'{', b'}'))
    }

    fn serialize_struct(self, name: &'static str, _: usize) -> Result<Items<'a>> {
        // `RawValue`, and `Number` under `arbitrary_precision`.
        if name.starts_with("$serde_json::private::") {
            return not_taken();
        }
        Ok(self.items(b'{', b'}'))
    }

    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant> {
        not_taken()
    }
}

impl<'a> Writer<'a> {
    fn items(self, open: u8, close: u8) -> Items<'a> {
        self.0.push(open);
        Items {
            out: self.0,
            first: true,
            close,
        }
    }
}

impl Items<'_> {
    fn separate(&mut self) {
        if !std::mem::take(&mut self.first) {
            self.out.push(b',');
        }
    }

    fn close(self) -> Result<()> {
        self.out.push(self.close);
        Ok(())
    }
}

impl ser::SerializeSeq for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        self.separate();
        value.serialize(Writer(self.out))
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

impl ser::SerializeTuple for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        ser::SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

impl ser::SerializeTupleStruct for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        ser::SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

impl ser::SerializeMap for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<()> {
        self.separate();
        let start = self.out.len();
        key.serialize(Writer(self.out))?;
        if self.out.get(start) != Some(&b'"') {
            return not_taken();
        }
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        self.out.push(b':');
        value.serialize(Writer(self.out))
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

impl ser::SerializeStruct for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<()> {
        self.separate();
        write_str(self.out, key);
        ser::SerializeMap::serialize_value(self, value)
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

/// `text` as a JSON string, with `serde_json`'s choice of escapes.
fn write_str(out: &mut Vec<u8>, text: &str) {
    let mut bytes = text.as_bytes();
    out.reserve(bytes.len() + 10);
    out.push(b'"');
    loop {
        // Eight bytes are copied before they are looked at, and what must
        // not stay is cut off again: a call to copy each run between two
        // escapes would cost more than all the rest.
        let word = bytes.first_chunk().copied();
        let word = word.unwrap_or_else(|| short_word(bytes));
        out.extend_from_slice(&word);
        let Some(plain) = first_escape(word) else {
            bytes = &bytes[8..];
            continue;
        };
        out.truncate(out.len() - 8 + plain);
        let Some((&byte, rest)) = bytes[plain..].split_first() else {
            break;
        };
        write_escape(out, byte);
        bytes = rest;
    }
    out.push(b'"');
}

/// Fewer than eight bytes, and zeros behind them. A zero is a control
/// character, so the end of a string is found like an escape.
#[inline]
fn short_word(bytes: &[u8]) -> [u8; 8] {
    let word = match (bytes.first_chunk(), bytes.last_chunk()) {
        (Some(first), Some(last)) => {
            u64::from(u32::from_le_bytes(*first))
                | u64::from(u32::from_le_bytes(*last)) << (8 * (bytes.len() - 4))
        }
        _ => (bytes.iter().rev()).fold(0, |word, &byte| word << 8 | u64::from(byte)),
    };
    word.to_le_bytes()
}

/// Where the first byte is that needs a backslash. Each test subtracts from
/// all eight bytes at once and looks at their high bits, as `serde_json`
/// reads strings. A borrow can only mark bytes after a real match.
#[inline]
fn first_escape(word: [u8; 8]) -> Option<usize> {
    const ONES: u64 = u64::MAX / 255;
    let word = u64::from_le_bytes(word);
    let below = |word: u64, limit: u8| word.wrapping_sub(ONES * u64::from(limit)) & !word;
    let found = below(word, 0x20)
        | below(word ^ (ONES * u64::from(b'"')), 1)
        | below(word ^ (ONES * u64::from(b'\\')), 1);
    match found & (ONES << 7) {
        0 => None,
        found => Some(found.trailing_zeros() as usize / 8),
    }
}

fn write_escape(out: &mut Vec<u8>, byte: u8) {
    let short = match byte {
        b'"' | b'\\' => byte,
        b'\n' => b'n',
        b'\r' => b'r',
        b'\t' => b't',
        0x08 => b'b',
        0x0c => b'f',
        _ => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.extend_from_slice(b"\\u00");
            out.push(HEX[usize::from(byte >> 4)]);
            out.push(HEX[usize::from(byte & 15)]);
            return;
        }
    };
    out.extend_from_slice(&[b'\\', short]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;
    use serde_json::{json, Value};
    use std::collections::BTreeMap;

    #[track_caller]
    fn same<T: Serialize + ?Sized>(value: &T) {
        let ours = to_bytes(value).map(|b| b.to_vec());
        let theirs = serde_json::to_vec(value);
        match (ours, theirs) {
            (Ok(ours), Ok(theirs)) => assert_eq!(
                String::from_utf8(ours).unwrap(),
                String::from_utf8(theirs).unwrap()
            ),
            (Err(ours), Err(theirs)) => assert_eq!(ours.to_string(), theirs.to_string()),
            (ours, theirs) => panic!("{ours:?} but {theirs:?}"),
        }
    }

    /// Whether the writer here takes the value, and serde_json was not asked.
    fn taken<T: Serialize + ?Sized>(value: &T) -> bool {
        value.serialize(Writer(&mut Vec::new())).is_ok()
    }

    #[test]
    fn escapes_every_character_at_every_place() {
        for c in (0..0x250).chain([0x2028, 0xfeff, 0xffff, 0x1f642]) {
            let c = char::from_u32(c).unwrap();
            for before in 0..18 {
                for after in [0, 1, 5, 8, 17] {
                    let text = format!("{}{c}{}", "x".repeat(before), "y".repeat(after));
                    same(&text);
                }
            }
            same(&String::from_iter([c; 9]));
            same(&json!({ c.to_string(): c }));
        }
        assert!(taken("\u{0}"));
    }

    #[test]
    fn a_match_never_marks_the_bytes_after_it() {
        // A borrow of the subtraction runs into the bytes behind a match.
        let odd = ["\"", "\\", "\n", "#", "]", " ", "!", "\u{7f}", "é", "模"];
        for a in odd {
            for b in odd {
                for c in odd {
                    same(&format!("{a}{b}{c}{a}{a}{b}{c}{c}{b}{a}"));
                }
            }
        }
    }

    #[test]
    fn writes_values_as_serde_json_does() {
        let value = json!({
            "numbers": [0, -1, i64::MIN, u64::MAX, 0.1, -0.0, 1e300, 1.5e-9, 100000000000000000000.0],
            "nested": {"b": {}, "a": [], "": [[], [{}], null, true, false]},
            "text": "a\tb\r\n\u{8}\u{c}\u{1f}/\u{7f} \"模型\" 🙂",
        });
        same(&value);
        assert!(taken(&value));
        assert_eq!(to_string(&value), value.to_string());
        for float in [f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
            same(&float);
        }
        same(&(1u8, 'q', "s", 2.5f32, i128::MAX, ()));
    }

    #[test]
    fn writes_types_as_serde_json_does() {
        #[derive(Serialize)]
        #[serde(rename_all = "snake_case")]
        enum Kind {
            Unit,
            Newtype(u8),
            Tuple(u8, u8),
            Struct { a: u8 },
        }
        #[derive(Serialize)]
        struct Newtype<'a>(&'a str);
        #[derive(Serialize)]
        struct Outer<'a> {
            #[serde(rename = "a \"quoted\" name")]
            newtype: Newtype<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            left_out: Option<u8>,
            none: Option<u8>,
            some: Option<&'a str>,
            kind: Kind,
            #[serde(flatten)]
            more: serde_json::Map<String, Value>,
        }
        let outer = |kind| Outer {
            newtype: Newtype("n"),
            left_out: None,
            none: None,
            some: Some("s"),
            kind,
            more: json!({"z": 1, "b": [2]}).as_object().unwrap().clone(),
        };
        same(&outer(Kind::Unit));
        assert!(taken(&outer(Kind::Unit)));
        // Left to serde_json, as are keys that are no strings.
        for kind in [Kind::Newtype(1), Kind::Tuple(1, 2), Kind::Struct { a: 1 }] {
            let outer = outer(kind);
            assert!(!taken(&outer));
            same(&outer);
        }
        same(&BTreeMap::from([(1, "a"), (2, "b")]));
        same(&BTreeMap::from([('c', 1)]));
        same(&BTreeMap::from([(vec!["no key"], 1)]));
        assert!(to_bytes(&BTreeMap::from([(vec!["no key"], 1)])).is_err());
    }

    #[test]
    fn a_large_body_does_not_stay_with_the_worker() {
        for size in [KEPT_BUFFER / 2, KEPT_BUFFER * 5, 3] {
            same(&"x\n".repeat(size / 2));
            let kept = BUFFER.take();
            assert!(kept.capacity() <= KEPT_BUFFER, "{}", kept.capacity());
            BUFFER.set(kept);
        }
    }

    #[test]
    fn reads_and_refuses_what_serde_json_does() {
        for bytes in [
            &br#"{"a": "b\u00e9 \"", "c": [1.0]}"#[..],
            b"{\"a\": \"\xff\"}",
            b"{} trailing",
            b"{\"a\"",
            b"",
        ] {
            let ours = from_slice::<Value>(bytes).map_err(|e| e.to_string());
            let theirs = serde_json::from_slice::<Value>(bytes).map_err(|e| e.to_string());
            assert_eq!(ours, theirs);
        }
    }
}
