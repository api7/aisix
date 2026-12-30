//! Tool names Converse is too narrow for.
//!
//! Converse takes at most 64 characters in a tool name, in `toolSpec`,
//! `toolChoice` and a replayed `toolUse` alike, while the other protocols a
//! request arrives in take 128. A longer name travels as its first 55
//! characters, `_` and eight digits of its digest, everywhere the request
//! names the tool, and a call the model answers with is given the caller's
//! name back.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use aisix_gateway::{ChatChunkStream, ChatFormat, ChatResponse};
use futures::StreamExt as _;
use serde_json::Value;
use sha2::Digest as _;

const MAX_CHARS: usize = 64;
const DIGEST_CHARS: usize = 8;

/// The caller's name of each tool sent under a short one.
#[derive(Default)]
pub(crate) struct ShortNames(HashMap<String, String>);

fn too_long(name: &str) -> bool {
    name.chars().count() > MAX_CHARS
}

/// Every place a chat request names a tool.
fn names_in(req: &ChatFormat) -> impl Iterator<Item = &str> {
    let declared = req.extra.get("tools").and_then(Value::as_array);
    let choice = req.extra.get("tool_choice");
    let allowed = choice
        .and_then(|c| c.pointer("/allowed_tools/tools"))
        .and_then(Value::as_array);
    let called = req
        .messages
        .iter()
        .filter_map(|m| m.extra.get("tool_calls").and_then(Value::as_array))
        .flatten();
    declared
        .into_iter()
        .flatten()
        .chain(choice)
        .chain(allowed.into_iter().flatten())
        .chain(called)
        .filter_map(|entry| entry.pointer("/function/name").and_then(Value::as_str))
}

/// `req` with each tool name Converse would refuse replaced by a short one.
pub(crate) fn shorten(req: Cow<'_, ChatFormat>) -> (Cow<'_, ChatFormat>, ShortNames) {
    let long: HashSet<&str> = names_in(&req).filter(|name| too_long(name)).collect();
    if long.is_empty() {
        return (req, ShortNames::default());
    }
    let mut taken: HashSet<String> = names_in(&req).map(str::to_owned).collect();
    let mut long: Vec<String> = long.into_iter().map(str::to_owned).collect();
    long.sort_unstable();
    let mut short_of = HashMap::new();
    for name in long {
        let prefix: String = name.chars().take(MAX_CHARS - DIGEST_CHARS - 1).collect();
        let mut digest = sha2::Sha256::digest(name.as_bytes());
        let short = loop {
            let short = format!("{prefix}_{}", &format!("{digest:x}")[..DIGEST_CHARS]);
            if taken.insert(short.clone()) {
                break short;
            }
            // The caller has a tool of that very name.
            digest = sha2::Sha256::digest(digest);
        };
        short_of.insert(name, short);
    }

    let mut req = req.into_owned();
    let rename = |entry: &mut Value| {
        if let Some(name) = entry.pointer_mut("/function/name") {
            if let Some(short) = name.as_str().and_then(|n| short_of.get(n)) {
                *name = short.as_str().into();
            }
        }
    };
    if let Some(Value::Array(tools)) = req.extra.get_mut("tools") {
        tools.iter_mut().for_each(rename);
    }
    if let Some(choice) = req.extra.get_mut("tool_choice") {
        rename(choice);
        if let Some(Value::Array(tools)) = choice.pointer_mut("/allowed_tools/tools") {
            tools.iter_mut().for_each(rename);
        }
    }
    for message in &mut req.messages {
        if let Some(Value::Array(calls)) = message.extra.get_mut("tool_calls") {
            calls.iter_mut().for_each(rename);
        }
    }
    let names = short_of.into_iter().map(|(name, short)| (short, name));
    (Cow::Owned(req), ShortNames(names.collect()))
}

impl ShortNames {
    fn restore<'a>(&self, calls: impl IntoIterator<Item = &'a mut Value>) {
        for call in calls {
            if let Some(name) = call.pointer_mut("/function/name") {
                if let Some(original) = name.as_str().and_then(|n| self.0.get(n)) {
                    *name = original.as_str().into();
                }
            }
        }
    }

    pub(crate) fn reply(self, mut resp: ChatResponse) -> ChatResponse {
        if let Some(Value::Array(calls)) = resp.message.extra.get_mut("tool_calls") {
            self.restore(calls);
        }
        resp
    }

    pub(crate) fn reply_stream(self, stream: ChatChunkStream) -> ChatChunkStream {
        if self.0.is_empty() {
            return stream;
        }
        Box::pin(stream.map(move |chunk| {
            chunk.map(|mut chunk| {
                self.restore(chunk.delta.tool_calls.iter_mut().flatten());
                chunk
            })
        }))
    }
}
