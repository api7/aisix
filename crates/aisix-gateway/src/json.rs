//! JSON read and written with fewer instructions than plain `serde_json`
//! calls take, and with the same result: the same values, the same bytes and
//! the same errors.
//!
//! `serde_json` looks at a string one byte at a time to find what needs a
//! backslash. A request of an agent is mostly long strings, so the search
//! here takes eight bytes at once. Numbers are still `serde_json`'s own.

use serde::de::DeserializeOwned;
use serde::ser::{self, Error as _, Serialize, SerializeMap as _, SerializeStruct as _};
use serde::Serializer as _;
use serde_json::{Error, Result};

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
    let mut buf = to_vec(value).expect("a serde_json::Value always serializes");
    // The text is held as long as the request is.
    buf.shrink_to_fit();
    String::from_utf8(buf).expect("JSON is UTF-8")
}

/// `serde_json::to_vec(value)`. The value is asked for its content once, as
/// there: one that hands it out by iterating may have none left after that.
pub(crate) fn to_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(128);
    value.serialize(Writer::<VALUE>(&mut buf))?;
    Ok(buf)
}

/// Compact JSON at the end of a buffer. `AS` is the place it is written to.
struct Writer<'a, const AS: u8>(&'a mut Vec<u8>);

/// [`to_vec`] at the end of `buf`.
pub(crate) fn append<T: Serialize + ?Sized>(buf: &mut Vec<u8>, value: &T) -> Result<()> {
    value.serialize(Writer::<VALUE>(buf))
}

const VALUE: u8 = 0;
/// The key of an object, always a string.
const KEY: u8 = 1;
/// A string that is JSON already.
const RAW: u8 = 2;

/// The rest of an array or an object.
struct Items<'a> {
    out: &'a mut Vec<u8>,
    first: bool,
    close: u8,
    /// It is the content of an enum variant, inside an object of its own.
    variant: bool,
    /// It is `serde_json`'s `RawValue`: no object, but the text in its field.
    raw: bool,
}

/// A key that is no string, as `serde_json` writes or refuses it.
fn write_key<T: Serialize>(out: &mut Vec<u8>, key: &T) -> Result<()> {
    let start = out.len();
    let mut writer = serde_json::Serializer::new(&mut *out);
    writer.serialize_map(None)?.serialize_key(key)?;
    // The `{` of the map.
    out.remove(start);
    Ok(())
}

macro_rules! scalars {
    ($($method:ident: $type:ty),* $(,)?) => {
        $(
            fn $method(self, value: $type) -> Result<()> {
                match AS {
                    VALUE => serde_json::to_writer(self.0, &value),
                    KEY => write_key(self.0, &value),
                    _ => self.only_value().map(drop),
                }
            }
        )*
    };
}

impl<'a, const AS: u8> ser::Serializer for Writer<'a, AS> {
    type Ok = ();
    type Error = Error;
    type SerializeSeq = Items<'a>;
    type SerializeTuple = Items<'a>;
    type SerializeTupleStruct = Items<'a>;
    type SerializeTupleVariant = Items<'a>;
    type SerializeMap = Items<'a>;
    type SerializeStruct = Items<'a>;
    type SerializeStructVariant = Items<'a>;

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
        match AS {
            RAW => self.0.extend_from_slice(value.as_bytes()),
            _ => write_str(self.0, value),
        }
        Ok(())
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<()> {
        serde_json::to_writer(self.only_value()?.0, value)
    }

    fn serialize_none(self) -> Result<()> {
        self.serialize_unit()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<()> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<()> {
        self.only_value()?.0.extend_from_slice(b"null");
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
        variant: &'static str,
        value: &T,
    ) -> Result<()> {
        let mut object = self.items(b'{', b'}')?;
        object.serialize_field(variant, value)?;
        object.close()
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<Items<'a>> {
        self.items(b'[', b']')
    }

    fn serialize_tuple(self, _: usize) -> Result<Items<'a>> {
        self.items(b'[', b']')
    }

    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Items<'a>> {
        self.items(b'[', b']')
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Items<'a>> {
        self.variant(variant, b'[', b']')
    }

    fn serialize_map(self, _: Option<usize>) -> Result<Items<'a>> {
        self.items(b'{', b'}')
    }

    fn serialize_struct(self, name: &'static str, _: usize) -> Result<Items<'a>> {
        // `RawValue`, and `Number` under `arbitrary_precision`.
        if name.starts_with("$serde_json::private::") {
            return Ok(Items {
                out: self.only_value()?.0,
                first: true,
                close: 0,
                variant: false,
                raw: true,
            });
        }
        self.items(b'{', b'}')
    }

    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Items<'a>> {
        self.variant(variant, b'{', b'}')
    }
}

impl<'a, const AS: u8> Writer<'a, AS> {
    /// The buffer for what can be neither a key nor `RAW`, and `serde_json`'s
    /// error in those places.
    fn only_value(self) -> Result<Writer<'a, VALUE>> {
        match AS {
            VALUE => Ok(Writer(self.0)),
            KEY => write_key(self.0, &()).and(Err(Error::custom("not a key"))),
            _ => Err(Error::custom("expected RawValue")),
        }
    }

    fn items(self, open: u8, close: u8) -> Result<Items<'a>> {
        let out = self.only_value()?.0;
        out.push(open);
        Ok(Items {
            out,
            first: true,
            close,
            variant: false,
            raw: false,
        })
    }

    fn variant(self, name: &str, open: u8, close: u8) -> Result<Items<'a>> {
        let mut items = self.items(b'{', close)?;
        write_str(items.out, name);
        items.out.extend_from_slice(&[b':', open]);
        items.variant = true;
        Ok(items)
    }
}

impl Items<'_> {
    fn separate(&mut self) {
        if !std::mem::take(&mut self.first) {
            self.out.push(b',');
        }
    }

    fn close(self) -> Result<()> {
        if self.raw {
            return Ok(());
        }
        self.out.push(self.close);
        if self.variant {
            self.out.push(b'}');
        }
        Ok(())
    }
}

impl ser::SerializeSeq for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        self.separate();
        value.serialize(Writer::<VALUE>(self.out))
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

impl ser::SerializeTupleVariant for Items<'_> {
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
        key.serialize(Writer::<KEY>(self.out))
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<()> {
        self.out.push(b':');
        value.serialize(Writer::<VALUE>(self.out))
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
        if self.raw {
            return value.serialize(Writer::<RAW>(self.out));
        }
        self.separate();
        write_str(self.out, key);
        ser::SerializeMap::serialize_value(self, value)
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

impl ser::SerializeStructVariant for Items<'_> {
    type Ok = ();
    type Error = Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<()> {
        ser::SerializeStruct::serialize_field(self, key, value)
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
    use serde_json::value::RawValue;
    use serde_json::{json, Value};
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    #[derive(Clone, Serialize, PartialEq, Eq, PartialOrd, Ord)]
    #[serde(rename_all = "snake_case")]
    enum Kind {
        Unit,
        Newtype(u8),
        Tuple(u8, u8),
        Struct { a: u8, b: &'static str },
    }

    struct Bytes(&'static [u8]);
    impl Serialize for Bytes {
        fn serialize<S: ser::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
            s.serialize_bytes(self.0)
        }
    }

    /// A map with keys of any type.
    struct Pairs<K>(Vec<(K, u8)>);
    impl<K: Serialize> Serialize for Pairs<K> {
        fn serialize<S: ser::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
            s.collect_map(self.0.iter().map(|(key, value)| (key, value)))
        }
    }

    #[track_caller]
    fn same<T: Serialize + ?Sized>(value: &T) {
        let ours = to_vec(value);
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
        assert_eq!(to_string(&value), value.to_string());
        let text = to_string(&json!({"path": "src/main.rs"}));
        assert_eq!(text.capacity(), text.len());
        for float in [f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
            same(&float);
        }
        same(&(1u8, 'q', "s", 2.5f32, i128::MAX, ()));
    }

    #[test]
    fn writes_types_as_serde_json_does() {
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
        for kind in [
            Kind::Unit,
            Kind::Newtype(1),
            Kind::Tuple(1, 2),
            Kind::Struct { a: 1, b: "\n" },
        ] {
            same(&[outer(kind.clone()), outer(kind)]);
        }
        same(&Bytes(b"\x00\xff"));
        same(&Bytes(b""));
    }

    #[test]
    fn writes_and_refuses_keys_as_serde_json_does() {
        same(&BTreeMap::from([(1, "a"), (-2, "b")]));
        same(&BTreeMap::from([(u128::MAX, "a")]));
        same(&BTreeMap::from([('"', 1), ('c', 2)]));
        same(&BTreeMap::from([(true, 1), (false, 2)]));
        same(&BTreeMap::from([(Some("some \"key\""), 1)]));
        same(&BTreeMap::from([(Kind::Unit, 1)]));
        same(&Pairs(vec![(1.5, 1), (-0.0, 2)]));
        fn refused<K: Serialize>(key: K) {
            let map = Pairs(vec![(key, 1)]);
            same(&map);
            assert!(to_vec(&map).is_err());
        }
        refused(f64::NAN);
        refused(());
        refused(None::<&str>);
        refused(vec!["a"]);
        refused(("a", 1));
        refused(json!({}));
        refused(Bytes(b"a"));
        refused(RawValue::from_string("1".into()).unwrap());
        refused(Kind::Newtype(1));
        refused(Kind::Tuple(1, 2));
        refused(Kind::Struct { a: 1, b: "" });
    }

    /// A value may hand out its content only once, so none is written twice,
    /// whatever comes with it.
    #[test]
    fn asks_a_value_for_its_content_once() {
        struct Once(RefCell<std::vec::IntoIter<u32>>);
        impl Serialize for Once {
            fn serialize<S: ser::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
                s.collect_seq(self.0.borrow_mut().by_ref())
            }
        }
        fn with<T: Serialize>(other: T) -> String {
            let once = || Once(RefCell::new(vec![3, 4].into_iter()));
            let ours = to_vec(&(once(), &other)).unwrap();
            assert_eq!(ours, serde_json::to_vec(&(once(), &other)).unwrap());
            String::from_utf8(ours).unwrap()
        }
        let raw = RawValue::from_string("{ \"kept\" : 1.0e1 }".into()).unwrap();
        assert_eq!(with(&raw), r#"[[3,4],{ "kept" : 1.0e1 }]"#);
        assert_eq!(with(json!({"a": [1]})), r#"[[3,4],{"a":[1]}]"#);
        assert_eq!(
            with([Some(&raw), None]),
            r#"[[3,4],[{ "kept" : 1.0e1 },null]]"#
        );
        assert_eq!(with(Bytes(b"a")), "[[3,4],[97]]");
        assert_eq!(with(BTreeMap::from([(1, 2)])), r#"[[3,4],{"1":2}]"#);
        assert_eq!(with(Kind::Newtype(1)), r#"[[3,4],{"newtype":1}]"#);
        assert_eq!(with(Kind::Tuple(1, 2)), r#"[[3,4],{"tuple":[1,2]}]"#);
        assert_eq!(
            with(Kind::Struct { a: 1, b: "" }),
            r#"[[3,4],{"struct":{"a":1,"b":""}}]"#
        );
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
