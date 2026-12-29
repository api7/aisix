//! The fields of one SSE `data` payload the summary classifies on.
//!
//! Every slot reads any JSON value: one of an unexpected type reads as empty,
//! the way indexing a `serde_json::Value` would, and a repeated key keeps its
//! last value. Fields nothing reads are skipped without being built, and
//! strings are borrowed from the payload unless they carry escapes.

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;

use serde::de::{DeserializeSeed, Deserializer, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

/// How each JSON type reads into a slot; anything not overridden is empty.
trait Lenient<'de>: Default {
    fn from_str(_: &str) -> Self {
        Self::default()
    }

    fn from_borrowed_str(value: &'de str) -> Self {
        Self::from_str(value)
    }

    fn from_bool(_: bool) -> Self {
        Self::default()
    }

    fn from_number() -> Self {
        Self::default()
    }

    fn from_null() -> Self {
        Self::default()
    }

    fn from_seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Self::default())
    }

    fn from_map<A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Self::default())
    }
}

struct LenientVisitor<T>(PhantomData<T>);

impl<'de, T: Lenient<'de>> Visitor<'de> for LenientVisitor<T> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E: Error>(self, value: bool) -> Result<T, E> {
        Ok(T::from_bool(value))
    }

    fn visit_i64<E: Error>(self, _: i64) -> Result<T, E> {
        Ok(T::from_number())
    }

    fn visit_u64<E: Error>(self, _: u64) -> Result<T, E> {
        Ok(T::from_number())
    }

    fn visit_f64<E: Error>(self, _: f64) -> Result<T, E> {
        Ok(T::from_number())
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<T, E> {
        Ok(T::from_str(value))
    }

    fn visit_borrowed_str<E: Error>(self, value: &'de str) -> Result<T, E> {
        Ok(T::from_borrowed_str(value))
    }

    fn visit_unit<E: Error>(self) -> Result<T, E> {
        Ok(T::from_null())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
        T::from_seq(seq)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::from_map(map)
    }
}

macro_rules! deserialize_leniently {
    ($($name:ident),*) => {$(
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                d.deserialize_any(LenientVisitor(PhantomData))
            }
        }
    )*};
    ($($name:ident<'de>),*) => {$(
        impl<'de> Deserialize<'de> for $name<'de> {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                d.deserialize_any(LenientVisitor(PhantomData))
            }
        }
    )*};
}

/// Read a JSON object's listed keys into fields; any other value is empty.
macro_rules! object {
    ($name:ident $(<$lt:lifetime>)? { $($key:literal => $($field:ident).+),* $(,)? } $($extra:tt)*) => {
        impl<'de> Lenient<'de> for $name $(<$lt>)? {
            fn from_map<A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
                let mut out = Self::default();
                while let Some(key) = map.next_key_seed(Key(&[$($key),*]))? {
                    match key {
                        $(Some($key) => out.$($field).+ = map.next_value()?,)*
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
            $($extra)*
        }
    };
}

/// An object key, as the listed name it matches.
struct Key(&'static [&'static str]);

impl<'de> DeserializeSeed<'de> for Key {
    type Value = Option<&'static str>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Key {
    type Value = Option<&'static str>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object key")
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(self.0.iter().copied().find(|key| *key == value))
    }
}

/// A string value; empty for any other type.
#[derive(Debug, Default)]
pub(super) struct Text<'a>(Cow<'a, str>);

impl Text<'_> {
    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Lenient<'de> for Text<'de> {
    fn from_str(value: &str) -> Self {
        Self(Cow::Owned(value.to_owned()))
    }

    fn from_borrowed_str(value: &'de str) -> Self {
        Self(Cow::Borrowed(value))
    }
}

/// A non-empty string.
#[derive(Debug, Default)]
pub(super) struct Filled(pub(super) bool);

impl Lenient<'_> for Filled {
    fn from_str(value: &str) -> Self {
        Self(!value.is_empty())
    }
}

/// The literal `true`.
#[derive(Debug, Default)]
pub(super) struct IsTrue(pub(super) bool);

impl Lenient<'_> for IsTrue {
    fn from_bool(value: bool) -> Self {
        Self(value)
    }
}

/// Any object.
#[derive(Debug, Default)]
pub(super) struct IsObject(pub(super) bool);

impl<'de> Lenient<'de> for IsObject {
    fn from_map<A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Self(true))
    }
}

/// Any value but `null`.
#[derive(Debug, Default)]
pub(super) struct NotNull(pub(super) bool);

impl<'de> Lenient<'de> for NotNull {
    fn from_str(_: &str) -> Self {
        Self(true)
    }

    fn from_bool(_: bool) -> Self {
        Self(true)
    }

    fn from_number() -> Self {
        Self(true)
    }

    fn from_seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Self(true))
    }

    fn from_map<A: MapAccess<'de>>(mut map: A) -> Result<Self, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Self(true))
    }
}

/// An array with at least one element.
#[derive(Debug, Default)]
pub(super) struct NonEmptyList(pub(super) bool);

impl<'de> Lenient<'de> for NonEmptyList {
    fn from_seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Self, A::Error> {
        let any = seq.next_element::<IgnoredAny>()?.is_some();
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Self(any))
    }
}

deserialize_leniently!(Filled, IsTrue, IsObject, NotNull, NonEmptyList);

/// An array; `None` for any other type.
#[derive(Debug)]
pub(super) struct List<T>(pub(super) Option<Vec<T>>);

impl<T> Default for List<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> List<T> {
    pub(super) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.0.as_deref().unwrap_or_default().iter()
    }
}

impl<'de, T: Deserialize<'de>> Lenient<'de> for List<T> {
    fn from_seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Self, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Self(Some(items)))
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for List<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(LenientVisitor(PhantomData))
    }
}

/// A key that is present, whatever its value, `null` included.
#[derive(Debug)]
pub(super) struct Present<T>(pub(super) Option<T>);

impl<T> Default for Present<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Present<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        T::deserialize(d).map(|value| Self(Some(value)))
    }
}

/// A top-level payload.
#[derive(Debug, Default)]
pub(super) struct Frame<'a> {
    pub(super) error: NotNull,
    kind: Text<'a>,
    pub(super) object: Text<'a>,
    pub(super) choices: List<Choice<'a>>,
    pub(super) candidates: List<Candidate<'a>>,
    pub(super) response: Present<Response<'a>>,
    pub(super) output: List<Part<'a>>,
    pub(super) incomplete_details: Incomplete<'a>,
    pub(super) item: Part<'a>,
    pub(super) part: Part<'a>,
    pub(super) delta: Delta<'a>,
    pub(super) text: Filled,
    pub(super) refusal: Filled,
    pub(super) content_block: Part<'a>,
    pub(super) message: Message<'a>,
}

impl Frame<'_> {
    pub(super) fn kind(&self) -> &str {
        self.kind.as_str()
    }
}

object!(Frame<'de> {
    "error" => error,
    "type" => kind,
    "object" => object,
    "choices" => choices,
    "candidates" => candidates,
    "response" => response,
    "output" => output,
    "incomplete_details" => incomplete_details,
    "item" => item,
    "part" => part,
    "delta" => delta,
    "text" => text,
    "refusal" => refusal,
    "content_block" => content_block,
    "message" => message,
});

/// A Chat Completions choice.
#[derive(Debug, Default)]
pub(super) struct Choice<'a> {
    pub(super) text: Filled,
    pub(super) delta: ChatMessage<'a>,
    pub(super) message: ChatMessage<'a>,
    pub(super) finish_reason: Text<'a>,
}

object!(Choice<'de> {
    "text" => text,
    "delta" => delta,
    "message" => message,
    "finish_reason" => finish_reason,
});

/// A choice's `delta` or `message`.
#[derive(Debug, Default)]
pub(super) struct ChatMessage<'a> {
    pub(super) content: Content<'a>,
    pub(super) refusal: Filled,
    pub(super) reasoning_content: Filled,
    pub(super) reasoning: Filled,
    pub(super) tool_calls: NonEmptyList,
    pub(super) function_call: IsObject,
}

object!(ChatMessage<'de> {
    "content" => content,
    "refusal" => refusal,
    "reasoning_content" => reasoning_content,
    "reasoning" => reasoning,
    "tool_calls" => tool_calls,
    "function_call" => function_call,
});

/// A message `content`, either a string or an array of parts.
#[derive(Debug, Default)]
pub(super) struct Content<'a> {
    pub(super) filled: bool,
    pub(super) parts: List<Part<'a>>,
}

impl<'de> Lenient<'de> for Content<'de> {
    fn from_str(value: &str) -> Self {
        Self {
            filled: !value.is_empty(),
            ..Self::default()
        }
    }

    fn from_seq<A: SeqAccess<'de>>(seq: A) -> Result<Self, A::Error> {
        Ok(Self {
            parts: List::from_seq(seq)?,
            ..Self::default()
        })
    }
}

/// A Gemini candidate.
#[derive(Debug, Default)]
pub(super) struct Candidate<'a> {
    pub(super) content: CandidateContent,
    pub(super) finish_reason: Text<'a>,
}

object!(Candidate<'de> {
    "content" => content,
    "finishReason" => finish_reason,
});

#[derive(Debug, Default)]
pub(super) struct CandidateContent {
    pub(super) parts: List<GeminiPart>,
}

object!(CandidateContent {
    "parts" => parts,
});

#[derive(Debug, Default)]
pub(super) struct GeminiPart {
    pub(super) text: Filled,
    pub(super) thought: IsTrue,
    pub(super) function_call: IsObject,
}

object!(GeminiPart {
    "text" => text,
    "thought" => thought,
    "functionCall" => function_call,
});

/// A Responses API `response` object.
#[derive(Debug, Default)]
pub(super) struct Response<'a> {
    pub(super) output: List<Part<'a>>,
    pub(super) incomplete_details: Incomplete<'a>,
}

object!(Response<'de> {
    "output" => output,
    "incomplete_details" => incomplete_details,
});

#[derive(Debug, Default)]
pub(super) struct Incomplete<'a> {
    pub(super) reason: Text<'a>,
}

object!(Incomplete<'de> {
    "reason" => reason,
});

/// A top-level `delta`: a Responses text delta is a string, an Anthropic
/// delta an object.
#[derive(Debug, Default)]
pub(super) struct Delta<'a> {
    pub(super) filled: bool,
    pub(super) part: Part<'a>,
    pub(super) stop_reason: Text<'a>,
}

object!(Delta<'de> {
    "type" => part.kind,
    "text" => part.text,
    "content" => part.content,
    "stop_reason" => stop_reason,
}
    fn from_str(value: &str) -> Self {
        Self {
            filled: !value.is_empty(),
            ..Self::default()
        }
    }
);

/// An Anthropic `message`.
#[derive(Debug, Default)]
pub(super) struct Message<'a> {
    pub(super) content: List<Part<'a>>,
}

object!(Message<'de> {
    "content" => content,
});

/// A typed content part or output item.
#[derive(Debug, Default)]
pub(super) struct Part<'a> {
    pub(super) kind: Text<'a>,
    pub(super) text: Filled,
    pub(super) refusal: Filled,
    pub(super) content: List<Part<'a>>,
    pub(super) execution: Text<'a>,
    pub(super) environment: Environment<'a>,
}

object!(Part<'de> {
    "type" => kind,
    "text" => text,
    "refusal" => refusal,
    "content" => content,
    "execution" => execution,
    "environment" => environment,
});

/// Where a `shell_call` runs.
#[derive(Debug, Default)]
pub(super) struct Environment<'a> {
    pub(super) kind: Text<'a>,
}

object!(Environment<'de> {
    "type" => kind,
});

deserialize_leniently!(
    Text<'de>,
    Frame<'de>,
    Choice<'de>,
    ChatMessage<'de>,
    Content<'de>,
    Candidate<'de>,
    Response<'de>,
    Incomplete<'de>,
    Delta<'de>,
    Message<'de>,
    Part<'de>,
    Environment<'de>
);
deserialize_leniently!(CandidateContent, GeminiPart);
