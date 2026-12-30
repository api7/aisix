//! A JSON request of which only the top level is read. The upstream gets the
//! bytes that the client has sent, with a few places changed.

use std::ops::Range;

use bytes::Bytes;
use serde::de::{Deserializer as _, MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

/// More top-level fields than this are read the usual way.
const FIELDS: usize = 64;

#[derive(Debug)]
struct Field {
    /// Between the quotes.
    key: Range<usize>,
    value: Range<usize>,
}

/// The bytes of a request, and where its fields are.
#[derive(Debug)]
pub struct RawRequest {
    body: Bytes,
    fields: Vec<Field>,
}

/// One place of a [`RawRequest`] to change.
pub enum Edit<'a> {
    Value(&'a str, String),
    Key(&'a str, &'a str),
    /// A field that is not there yet, with its value.
    Add(&'a str, String),
}

struct Read<'a>(&'a str);

impl<'de> Visitor<'de> for Read<'de> {
    type Value = Vec<Field>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a request")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Vec<Field>, A::Error> {
        let refuse = || serde::de::Error::custom("not a usual request");
        let place = |text: &str| {
            let start = text.as_ptr().addr() - self.0.as_ptr().addr();
            start..start + text.len()
        };
        let mut fields: Vec<Field> = Vec::with_capacity(16);
        // A key with an escape in it is not borrowed, and refused by that.
        while let Some(key) = map.next_key::<&'de str>()? {
            let value: &'de RawValue = map.next_value()?;
            let known = |field: &Field| self.0[field.key.clone()] == *key;
            // Of a field that is there twice, the upstream could go by the other one.
            if fields.len() == FIELDS || fields.iter().any(known) || value.get() == "null" {
                return Err(refuse());
            }
            fields.push(Field {
                key: place(key),
                value: place(value.get()),
            });
        }
        Ok(fields)
    }
}

impl RawRequest {
    /// `None` for whatever is not a usual request. What is wrong with it is
    /// told by those who read it as a whole.
    pub fn read(body: &Bytes) -> Option<Self> {
        let text = std::str::from_utf8(body).ok()?;
        let mut json = serde_json::Deserializer::from_str(text);
        let fields = json.deserialize_map(Read(text)).ok()?;
        // What follows the request is not part of it.
        let last = fields.last()?.value.end;
        let end = last + text[last..].find('}')? + 1;
        Some(Self {
            body: body.slice(..end),
            fields,
        })
    }

    pub fn body(&self) -> &Bytes {
        &self.body
    }

    fn text(&self, place: &Range<usize>) -> &str {
        // The places are those of whole texts.
        std::str::from_utf8(&self.body[place.clone()]).unwrap_or_default()
    }

    fn field(&self, key: &str) -> Option<&Field> {
        self.fields
            .iter()
            .find(|field| self.body[field.key.clone()] == *key.as_bytes())
    }

    /// The value of a field as it was sent.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.field(key).map(|field| self.text(&field.value))
    }

    pub fn fields(&self) -> impl Iterator<Item = (&str, &str)> {
        let fields = self.fields.iter();
        fields.map(|field| (self.text(&field.key), self.text(&field.value)))
    }

    /// The request without the content of the fields in `large`.
    pub fn outline(&self, large: &[&str]) -> Option<Map<String, Value>> {
        let mut outline = Map::with_capacity(self.fields.len());
        for (key, value) in self.fields() {
            let value = if !large.contains(&key) {
                serde_json::from_str(value).ok()?
            } else {
                match value.as_bytes()[0] {
                    b'[' => Value::Array(Vec::new()),
                    b'{' => Value::Object(Map::new()),
                    b'"' => Value::String(String::new()),
                    _ => return None,
                }
            };
            outline.insert(key.to_owned(), value);
        }
        Some(outline)
    }

    /// The bytes with these places changed.
    pub fn with(&self, edits: &[Edit<'_>]) -> Bytes {
        let quoted = |text: &str| Value::from(text).to_string();
        let mut places: Vec<(Range<usize>, String)> = Vec::with_capacity(edits.len());
        for edit in edits {
            match edit {
                Edit::Value(key, value) => {
                    if let Some(field) = self.field(key) {
                        if self.body[field.value.clone()] != *value.as_bytes() {
                            places.push((field.value.clone(), value.clone()));
                        }
                    }
                }
                Edit::Key(key, name) => {
                    if let Some(field) = self.field(key) {
                        places.push((field.key.clone(), (*name).to_owned()));
                    }
                }
                Edit::Add(key, value) => {
                    let end = self.body.len() - 1;
                    places.push((end..end, format!(",{}:{value}", quoted(key))));
                }
            }
        }
        if places.is_empty() {
            return self.body.clone();
        }
        places.sort_by_key(|(place, _)| place.start);
        let more: usize = places.iter().map(|(_, text)| text.len()).sum();
        let mut out = Vec::with_capacity(self.body.len() + more);
        let mut from = 0;
        for (place, text) in places {
            out.extend_from_slice(&self.body[from..place.start]);
            out.extend_from_slice(text.as_bytes());
            from = place.end;
        }
        out.extend_from_slice(&self.body[from..]);
        out.into()
    }

    /// With the name that the upstream knows the model by.
    pub fn with_model(&self, model: &str) -> Bytes {
        self.with(&[Edit::Value("model", Value::from(model).to_string())])
    }
}

impl crate::ChatFormat {
    /// A chat request without its messages and tools, which only `raw` has.
    pub fn outline(raw: std::sync::Arc<RawRequest>) -> Option<Self> {
        let mut rest = raw.outline(&["messages", "tools"])?;
        rest.shift_remove("messages")?;
        let mut read = |key: &str| rest.shift_remove(key);
        let model = match read("model")? {
            Value::String(model) => model,
            _ => return None,
        };
        fn typed<T: serde::de::DeserializeOwned>(value: Option<Value>) -> Option<Option<T>> {
            value.map(serde_json::from_value).transpose().ok()
        }
        let mut req = Self::new(model, vec![crate::ChatMessage::user("")]);
        req.temperature = typed(read("temperature"))?;
        req.top_p = typed(read("top_p"))?;
        req.max_tokens = typed(read("max_tokens"))?;
        req.stream = typed(read("stream"))?;
        req.extra = rest;
        req.raw = Some(raw);
        Some(req)
    }
}
