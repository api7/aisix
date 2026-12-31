//! Plain text deltas from an OpenAI Chat Completions stream. Both the
//! bridge and the same-protocol relay use the same strict decode.

use std::borrow::Cow;

use aisix_gateway::bridge::TextFrame;
use aisix_gateway::{ChatChunk, ChatDelta};
use serde::{Deserialize, Deserializer};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame<'a> {
    #[serde(borrow)]
    id: Cow<'a, str>,
    #[serde(default, borrow)]
    model: Cow<'a, str>,
    #[serde(default, borrow, deserialize_with = "present")]
    object: Option<&'a str>,
    #[serde(default, deserialize_with = "present")]
    created: Option<u64>,
    #[serde(borrow)]
    choices: [Choice<'a>; 1],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice<'a> {
    #[serde(default, deserialize_with = "present")]
    index: Option<u32>,
    #[serde(borrow)]
    delta: Delta<'a>,
    #[serde(default, deserialize_with = "present")]
    finish_reason: Option<()>,
    #[serde(default, deserialize_with = "present")]
    logprobs: Option<()>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Delta<'a> {
    #[serde(borrow)]
    content: Cow<'a, str>,
}

// Only an absent field gets None. In particular the two unit fields accept
// only null, and the client renderer omits both when the provider sent null.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

pub struct PlainText<'a> {
    payload: &'a str,
    id: Cow<'a, str>,
    model: Cow<'a, str>,
    content: Cow<'a, str>,
    complete: bool,
    finish_reason: bool,
    logprobs: bool,
}

/// None leaves the original decoder in charge of the frame and its errors.
pub fn parse_text(payload: &str) -> Option<PlainText<'_>> {
    // Unlike the full decoder's flattened structs, serde also accepts
    // positional arrays here. Only choices may be an array. A literal '['
    // inside a string can safely take the full path as well.
    if payload.split_once('[')?.1.contains('[') {
        return None;
    }
    let frame: Frame<'_> = serde_json::from_str(payload).ok()?;
    let [choice] = frame.choices;
    if choice.index.unwrap_or_default() != 0
        || !matches!(frame.object, None | Some("chat.completion.chunk"))
    {
        return None;
    }
    Some(PlainText {
        payload,
        id: frame.id,
        model: frame.model,
        content: choice.delta.content,
        complete: frame.object.is_some() && frame.created.is_some() && choice.index.is_some(),
        finish_reason: choice.finish_reason.is_some(),
        logprobs: choice.logprobs.is_some(),
    })
}

impl PlainText<'_> {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn into_chunk(self) -> ChatChunk {
        ChatChunk {
            id: self.id.into_owned(),
            model: self.model.into_owned(),
            choice_index: 0,
            delta: ChatDelta {
                content: Some(self.content.into_owned()),
                ..Default::default()
            },
            finish_reason: None,
            logprobs: None,
            usage: None,
            provider_fields: Default::default(),
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// Reuse the original JSON with the caller's already JSON-encoded model
    /// and the gateway's decimal timestamp. On a miss the caller still has
    /// the decoded fields for the ordinary renderer.
    pub fn relay(self, model_json: &str, created: &str) -> Result<TextFrame, Self> {
        let Some(data) = self.rewrite(model_json, created) else {
            return Err(self);
        };
        Ok(TextFrame {
            data,
            id: self.id.into_owned(),
            model: self.model.into_owned(),
            content: self.content.into_owned(),
        })
    }

    fn rewrite(&self, model_json: &str, created: &str) -> Option<String> {
        let raw = self.payload;
        if !self.complete
            || self.id.is_empty()
            || self.model.is_empty()
            || matches!(self.id, Cow::Owned(_))
            || matches!(self.model, Cow::Owned(_))
            || matches!(self.content, Cow::Owned(_))
            || raw.contains(['\r', '\n'])
        {
            return None;
        }
        let (_, model) = member(raw, r#""model""#)?;
        let (_, time) = member(raw, r#""created""#)?;
        let digits = raw[time..].bytes().take_while(u8::is_ascii_digit).count();
        let mut edits = [
            (model, model + self.model.len() + 2, Some(model_json)),
            (time, time + digits, Some(created)),
            (0, 0, None),
            (0, 0, None),
        ];
        let mut count = 2;
        for (remove, key) in [
            (self.finish_reason, r#""finish_reason""#),
            (self.logprobs, r#""logprobs""#),
        ] {
            if remove {
                let (start, value) = member(raw, key)?;
                edits[count] = (start, value + "null".len(), None);
                count += 1;
            }
        }
        let edits = &mut edits[..count];
        edits.sort_unstable_by_key(|edit| edit.0);
        let mut data = String::with_capacity(raw.len() + model_json.len() + created.len());
        let mut offset = 0;
        for &(start, end, replacement) in edits.iter() {
            let before = raw.get(offset..start)?;
            offset = end;
            if let Some(value) = replacement {
                data.push_str(before);
                data.push_str(value);
            } else if let Some(prefix) = before.trim_end().strip_suffix(',') {
                data.push_str(prefix);
            } else {
                // The first member has only a following comma. This also
                // handles two adjacent nulls at the start of the choice.
                data.push_str(before);
                offset = raw.len() - raw.get(end..)?.trim_start().strip_prefix(',')?.len();
            }
        }
        data.push_str(raw.get(offset..)?);
        Some(data)
    }
}

// The schema permits each of these names in exactly one place. If the
// quoted name appears as a string value first, the missing colon makes
// the relay fall back. Escaped keys can fall back too.
fn member(raw: &str, key: &str) -> Option<(usize, usize)> {
    let start = raw.find(key)?;
    let value = raw[start + key.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    Some((start, raw.len() - value.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{stream_chunk_into_chat_chunks, ToolCallIndexer};
    use serde_json::json;

    const FRAME: &str = r#"{"id":"c","object":"chat.completion.chunk","created":17,"model":"upstream","choices":[{"index":0,"delta":{"content":" hello"},"finish_reason":null}]}"#;

    fn check_chunk(raw: &str, chunk: ChatChunk) {
        let [full]: [ChatChunk; 1] = stream_chunk_into_chat_chunks(
            serde_json::from_str(raw).unwrap(),
            &mut ToolCallIndexer::for_provider_key("pk"),
        )
        .try_into()
        .unwrap();
        assert_eq!(
            serde_json::to_value(&chunk).unwrap(),
            serde_json::to_value(&full).unwrap()
        );
        assert_eq!(chunk.service_tier, full.service_tier);
        assert_eq!(chunk.accounting_usage, full.accounting_usage);
        assert_eq!(chunk.delta.reasoning_blocks, full.delta.reasoning_blocks);
    }

    #[test]
    fn relay_changes_only_the_model_time_and_null_members() {
        let parsed = parse_text(FRAME).unwrap();
        assert_eq!(parsed.id(), "c");
        check_chunk(FRAME, parsed.into_chunk());
        let frame = parse_text(FRAME)
            .unwrap()
            .relay(r#""alias\"\\\n""#, "9001")
            .ok()
            .unwrap();
        assert_eq!(frame.id, "c");
        assert_eq!(frame.model, "upstream");
        assert_eq!(frame.content, " hello");
        assert_eq!(
            frame.data,
            r#"{"id":"c","object":"chat.completion.chunk","created":9001,"model":"alias\"\\\n","choices":[{"index":0,"delta":{"content":" hello"}}]}"#
        );
    }

    #[test]
    fn null_members_in_any_position_leave_valid_json() {
        for choice in [
            ["\"index\" : 0", r#""delta": { "content" : "🦀" }"#],
            [r#""delta": { "content" : "🦀" }"#, "\"index\" : 0"],
        ] {
            for finish in 0..3 {
                for logprobs in 0..4 {
                    let mut fields = choice.to_vec();
                    fields.insert(finish, r#""finish_reason" : null"#);
                    fields.insert(logprobs, r#""logprobs": null"#);
                    let fields = fields.join(" , ");
                    let raw = format!(
                        r#"{{ "choices" : [{{ {fields} }}], "model" : "old", "id":"abc", "created" : 18446744073709551615, "object":"chat.completion.chunk" }}"#
                    );
                    let text = parse_text(&raw).unwrap();
                    let frame = text.relay(r#""new""#, "0").ok().expect(&raw);
                    assert!(frame.data.contains(r#""delta": { "content" : "🦀" }"#));
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&frame.data).unwrap(),
                        json!({"id":"abc","model":"new","object":"chat.completion.chunk",
                            "created":0,"choices":[{"index":0,"delta":{"content":"🦀"}}]})
                    );
                }
            }
        }
    }

    #[test]
    fn relay_misses_keep_the_decoded_chunk() {
        for raw in [
            r#"{"id":"c","choices":[{"delta":{"content":""}}]}"#.to_owned(),
            FRAME.replace(r#""id":"c""#, r#""id":"""#),
            FRAME.replace("upstream", ""),
            FRAME.replace("upstream", r#"a\u0062"#),
            FRAME.replace(" hello", r#"\n\"\\\uD83D\uDE80"#),
            FRAME.replace(r#""id":"c""#, r#""id":"model""#),
            FRAME.replace(r#""created""#, r#""creat\u0065d""#),
            FRAME.replace(r#""index":0,"#, ""),
            FRAME.replace(',', ",\r\n"),
        ] {
            let text = parse_text(&raw).expect(&raw);
            let Err(fallback) = text.relay(r#""alias""#, "0") else {
                panic!("unexpected relay of {raw}");
            };
            check_chunk(&raw, fallback.into_chunk());
        }
    }

    #[test]
    fn only_single_choice_text_is_eligible() {
        for (from, to) in [
            (r#""id":"c""#, r#""id":"c","id":"b""#),
            ("chat.completion.chunk", "other"),
            ("17", "1e400"),
            ("17", "-1"),
            (r#""model":"upstream""#, r#""model":null"#),
            (r#""model":"upstream""#, r#""usage":null"#),
            (r#""model":"upstream""#, r#""error":{"message":"bad"}"#),
            (r#""model":"upstream""#, r#""service_tier":"flex""#),
            (r#""model":"upstream""#, r#""unknown":true"#),
            (r#""index":0"#, r#""index":1"#),
            (r#""index":0"#, r#""index":4294967296"#),
            (r#""index":0"#, r#""index":0,"index":0"#),
            (r#""index":0"#, r#""extra":1"#),
            ("null", r#""stop""#),
            ("null", r#"null,"logprobs":{}"#),
            ("null", r#"null,"finish_reason":null"#),
            (r#"" hello""#, r#""x","reasoning_content":"y""#),
            (r#"" hello""#, r#""x","role":"assistant""#),
            (r#"" hello""#, r#""x","tool_calls":[]"#),
            (r#"" hello""#, r#""x","refusal":null"#),
            (r#"" hello""#, r#""x","\u0063ontent":"duplicate""#),
            (" hello", r#"\ud800"#),
            (r#"" hello""#, "null"),
            (r#"{"content":" hello"}"#, r#"["content"]"#),
            ("]", r#",{"index":1,"delta":{"content":"y"}}]"#),
        ] {
            let raw = FRAME.replace(from, to);
            assert!(parse_text(&raw).is_none(), "{raw}");
        }
        assert!(parse_text(&format!("{FRAME} trailing")).is_none());
    }
}
