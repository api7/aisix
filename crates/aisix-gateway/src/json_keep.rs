//! Reading a JSON document without building the parts nobody looks at.
//!
//! A response's terminal events repeat its whole answer, and as a tree
//! `logprobs` takes over thirty times its size on the wire. A reader that
//! wants a status and a few counts names them here and reads the same
//! [`Value`] it would have, less the rest.

use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize as _;
use serde_json::value::RawValue;
use serde_json::Value;

/// What to keep of a JSON value. A value of another type than the one
/// described is kept as an empty one of its own type, or whole when it is a
/// scalar.
#[derive(Clone, Copy)]
pub enum Keep {
    /// All of it.
    All,
    /// All of it, as a string holding its JSON text; `null` stays `null`.
    Text,
    /// The named members of an object.
    Only(&'static [(&'static str, Keep)]),
    /// Every member of an object, those named here read as told.
    Except(&'static [(&'static str, Keep)]),
    /// Every item of an array, each read as told.
    Each(&'static Keep),
}

/// Parse `json`, keeping what `keep` describes.
pub fn parse(json: &str, keep: Keep) -> serde_json::Result<Value> {
    let mut de = serde_json::Deserializer::from_str(json);
    let value = keep.deserialize(&mut de)?;
    de.end()?;
    Ok(value)
}

impl<'de> DeserializeSeed<'de> for Keep {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
        match self {
            Keep::All => Value::deserialize(de),
            Keep::Text => {
                let text = Option::<Box<RawValue>>::deserialize(de)?;
                Ok(text.map_or(Value::Null, |t| Value::String(Box::<str>::from(t).into())))
            }
            _ => de.deserialize_any(self),
        }
    }
}

impl<'de> Visitor<'de> for Keep {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(v.into())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        if let Keep::Each(keep) = self {
            while let Some(item) = seq.next_element_seed(*keep)? {
                items.push(item);
            }
        } else {
            while seq.next_element::<IgnoredAny>()?.is_some() {}
        }
        Ok(items.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let keep = match self {
                Keep::Only(named) | Keep::Except(named) => named
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, keep)| *keep),
                _ => None,
            };
            match (keep, self) {
                (Some(keep), _) => {
                    let value = map.next_value_seed(keep)?;
                    fields.insert(key, value);
                }
                (None, Keep::Except(_)) => {
                    let value = map.next_value()?;
                    fields.insert(key, value);
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(fields.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const DOC: &str = r#"{"type":"t","n":1.50,"skip":[1,{"a":2}],
        "items":[{"kind":"a","big":[1, 2]},{"kind":"b","big":null},"x",[3]],"items2":{"q":1}}"#;

    #[test]
    fn only_the_named_members_are_kept() {
        const ITEM: Keep = Keep::Only(&[("kind", Keep::All)]);
        let keep = Keep::Only(&[
            ("type", Keep::All),
            ("items", Keep::Each(&ITEM)),
            // An object where an array is expected holds no items.
            ("items2", Keep::Each(&ITEM)),
        ]);
        assert_eq!(
            parse(DOC, keep).unwrap(),
            json!({"type": "t", "items": [{"kind": "a"}, {"kind": "b"}, "x", []], "items2": {}})
        );
        assert!(parse("{\"type\":", keep).is_err());
        assert!(parse("{} {}", keep).is_err());
    }

    #[test]
    fn a_member_can_be_kept_as_text_and_the_rest_whole() {
        const ITEM: Keep = Keep::Except(&[("big", Keep::Text)]);
        let keep = Keep::Except(&[("items", Keep::Each(&ITEM))]);
        assert_eq!(
            parse(DOC, keep).unwrap(),
            json!({
                "type": "t", "n": 1.5, "skip": [1, {"a": 2}],
                "items": [{"kind": "a", "big": "[1, 2]"}, {"kind": "b", "big": null}, "x", []],
                "items2": {"q": 1},
            })
        );
    }
}
