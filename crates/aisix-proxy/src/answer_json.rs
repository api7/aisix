//! Reading a buffered answer without the numbers nothing here looks at.

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

/// Fields that are mostly numbers and can be most of an answer. As a tree,
/// `logprobs` takes over thirty times its size on the wire.
const NUMBERS: [&str; 3] = ["logprobs", "top_logprobs", "embedding"];

/// `body` as a JSON tree, with `null` for each of [`NUMBERS`]. For reading an
/// answer the upstream's own bytes are relayed of, never for rewriting one.
pub(crate) fn from_slice(body: &[u8]) -> serde_json::Result<Value> {
    let mut de = serde_json::Deserializer::from_slice(body);
    let value = Answer { omit: true }.deserialize(&mut de)?;
    de.end()?;
    Ok(value)
}

#[derive(Clone, Copy)]
struct Answer {
    /// Off below a tool call's `input`, whose fields the model named.
    omit: bool,
}

impl<'de> DeserializeSeed<'de> for Answer {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
        de.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Answer {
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
        while let Some(item) = seq.next_element_seed(self)? {
            items.push(item);
        }
        Ok(items.into())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let value = if self.omit && NUMBERS.contains(&key.as_str()) {
                map.next_value::<IgnoredAny>()?;
                Value::Null
            } else {
                map.next_value_seed(Answer {
                    omit: self.omit && key != "input",
                })?
            };
            fields.insert(key, value);
        }
        Ok(fields.into())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn an_answer_reads_the_same_but_for_its_numbers() {
        let answer = json!({
            "id": "c", "n": -1, "u": 2, "f": 0.1, "ok": true, "none": null,
            "choices": [{
                "message": {"content": "a\u{1F600}\n"},
                "logprobs": {"content": [{"token": "a", "top_logprobs": [{"logprob": -0.1}]}]},
            }],
            "content": [{"type": "tool_use", "input": {"embedding": [1], "logprobs": {"a": 1}}}],
            "data": [{"object": "embedding", "embedding": [0.1, 0.2]}],
        });
        let mut want = answer.clone();
        want["choices"][0]["logprobs"] = json!(null);
        want["data"][0]["embedding"] = json!(null);
        assert_eq!(
            super::from_slice(answer.to_string().as_bytes()).unwrap(),
            want
        );
        for broken in [&b""[..], b"{", br#"{"logprobs":[1,}"#, b"{} {}"] {
            assert!(super::from_slice(broken).is_err());
        }
    }
}
