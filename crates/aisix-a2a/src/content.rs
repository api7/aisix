//! Where a guardrail finds the content of an A2A call in its JSON-RPC
//! envelopes.
//!
//! Kept apart from the token estimate in [`crate::telemetry`], which counts
//! language only: a guardrail also reads the values of a data part, and reads
//! every place an agent repeats a text (an artifact, the status message, the
//! task's history). Neither reads a file part.
//!
//! A piece of content is named by its JSON pointer from the envelope's root,
//! so the caller can rewrite it in place.

use serde_json::Value;

/// One piece of content, by the JSON pointer(s) that reach it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    /// The text parts of one message part or artifact, in order. More than one
    /// pointer is one text an agent delivered in pieces: an agent that streams
    /// an artifact appends parts to it, and the finished artifact carries them
    /// all.
    Text(Vec<String>),
    /// The `data` of a data part: any JSON value.
    Data(String),
}

/// What a response envelope, or one streamed event, carries.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ResultContent {
    /// Content that is whole in this envelope.
    pub whole: Vec<Content>,
    /// The text of an artifact a later event may append to.
    pub chunk: Option<ArtifactChunk>,
    /// The artifacts of a task, by id with their text parts' pointers. Their
    /// content is in `whole`; a later event may still append to them.
    pub artifacts: Vec<(String, Vec<String>)>,
}

/// An artifact update event's text.
#[derive(Debug, PartialEq, Eq)]
pub struct ArtifactChunk {
    pub artifact_id: String,
    /// The text continues what the artifact already carried, rather than
    /// replacing it.
    pub append: bool,
    /// The artifact is complete: marked as the last chunk, or sent with
    /// neither `append` nor `lastChunk`, the form of an artifact delivered in
    /// one update. A later update may append to it all the same.
    pub last: bool,
    /// The artifact's text parts, by pointer. May be empty.
    pub texts: Vec<String>,
}

/// The content a caller sends: `params.message.parts`. Each text part is a
/// text of its own.
pub fn request_content(request: &Value) -> Vec<Content> {
    let mut out = Vec::new();
    push_message(request, "/params/message", &mut out);
    out
}

/// The content an agent answers with, in either wire version: a reply
/// message, a task's status message, its artifacts and the agent's own
/// messages in its history. An artifact's name, any metadata and a JSON-RPC
/// error are not content.
pub fn result_content(response: &Value) -> ResultContent {
    let mut out = ResultContent::default();
    // 0.3 answers with the object itself and 1.0 wraps it in the name of its
    // kind (some operations of both answer bare), so every one is read.
    for wrapper in ["", "/task", "/message", "/statusUpdate", "/artifactUpdate"] {
        read_payload(response, &format!("/result{wrapper}"), &mut out);
    }
    for (i, _) in items(response, "/result/tasks") {
        read_payload(response, &format!("/result/tasks/{i}"), &mut out);
    }
    out
}

fn items<'a>(root: &'a Value, at: &str) -> impl Iterator<Item = (usize, &'a Value)> {
    let items = root.pointer(at).and_then(Value::as_array);
    items.into_iter().flatten().enumerate()
}

fn read_payload(root: &Value, at: &str, out: &mut ResultContent) {
    let Some(payload) = root.pointer(at) else {
        return;
    };
    push_message(root, at, &mut out.whole);
    push_message(root, &format!("{at}/status/message"), &mut out.whole);
    for (i, artifact) in items(root, &format!("{at}/artifacts")) {
        let at = format!("{at}/artifacts/{i}");
        push_artifact(root, &at, &mut out.whole);
        let texts = parts(root, &at).into_iter().filter(|(_, text)| *text);
        out.artifacts
            .push((artifact_id(artifact), texts.map(|(p, _)| p).collect()));
    }
    for (i, message) in items(root, &format!("{at}/history")) {
        // The user's messages repeat the caller's own input: an output rule
        // reading them would refuse an answer for what was asked.
        let role = message.get("role").and_then(Value::as_str);
        if !matches!(role, Some("user" | "ROLE_USER")) {
            push_message(root, &format!("{at}/history/{i}"), &mut out.whole);
        }
    }
    let Some(artifact) = payload.get("artifact") else {
        return;
    };
    let mut parts = Vec::new();
    push_artifact(root, &format!("{at}/artifact"), &mut parts);
    if out.chunk.is_some() {
        out.whole.append(&mut parts);
        return;
    }
    let mut texts = Vec::new();
    for part in parts {
        match part {
            Content::Text(pieces) => texts.extend(pieces),
            data => out.whole.push(data),
        }
    }
    let flag = |key| payload.get(key).and_then(Value::as_bool);
    out.chunk = Some(ArtifactChunk {
        artifact_id: artifact_id(artifact),
        append: flag("append") == Some(true),
        last: flag("lastChunk").unwrap_or_else(|| flag("append").is_none()),
        texts,
    });
}

fn artifact_id(artifact: &Value) -> String {
    let id = artifact.get("artifactId").and_then(Value::as_str);
    id.unwrap_or_default().to_owned()
}

/// The parts of the object at `at`: `(pointer, is_text)` for each text or
/// data part.
fn parts(root: &Value, at: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for (i, part) in items(root, &format!("{at}/parts")) {
        if part.get("text").is_some_and(Value::is_string) {
            out.push((format!("{at}/parts/{i}/text"), true));
        }
        if part.get("data").is_some_and(|d| !d.is_null()) {
            out.push((format!("{at}/parts/{i}/data"), false));
        }
    }
    out
}

fn push_message(root: &Value, at: &str, out: &mut Vec<Content>) {
    for (pointer, is_text) in parts(root, at) {
        out.push(if is_text {
            Content::Text(vec![pointer])
        } else {
            Content::Data(pointer)
        });
    }
}

/// Adjacent text parts of an artifact are one text; a data part between them
/// divides it.
fn push_artifact(root: &Value, at: &str, out: &mut Vec<Content>) {
    let mut run = Vec::new();
    for (pointer, is_text) in parts(root, at) {
        if is_text {
            run.push(pointer);
            continue;
        }
        if !run.is_empty() {
            out.push(Content::Text(std::mem::take(&mut run)));
        }
        out.push(Content::Data(pointer));
    }
    if !run.is_empty() {
        out.push(Content::Text(run));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn text(pointer: &str) -> Content {
        Content::Text(vec![pointer.to_owned()])
    }

    #[test]
    fn a_request_is_read_by_its_text_and_data_parts() {
        let request = json!({"params": {"message": {"parts": [
            {"kind": "text", "text": "hi"},
            {"kind": "file", "file": {"bytes": "QUJD"}},
            {"raw": "QUJD", "filename": "a.bin"},
            {"kind": "data", "data": {"q": 1}},
        ]}}});
        assert_eq!(
            request_content(&request),
            [
                text("/params/message/parts/0/text"),
                Content::Data("/params/message/parts/3/data".into()),
            ]
        );
    }

    #[test]
    fn both_versions_of_a_task_are_read_alike() {
        let task = json!({
            "id": "t", "metadata": {"text": "no"},
            "status": {"state": "completed", "message": {"parts": [{"text": "done"}]}},
            "artifacts": [{"name": "no", "parts": [
                {"text": "a"}, {"text": "b"}, {"data": [1]}, {"text": "c"},
            ]}],
            "history": [
                {"role": "user", "parts": [{"text": "mine"}]},
                {"role": "ROLE_USER", "parts": [{"text": "mine"}]},
                {"role": "agent", "parts": [{"text": "h"}]},
                {"role": "ROLE_AGENT", "parts": [{"text": "h"}]},
            ],
        });
        let expected = |at: &str| {
            vec![
                text(&format!("{at}/status/message/parts/0/text")),
                Content::Text(vec![
                    format!("{at}/artifacts/0/parts/0/text"),
                    format!("{at}/artifacts/0/parts/1/text"),
                ]),
                Content::Data(format!("{at}/artifacts/0/parts/2/data")),
                text(&format!("{at}/artifacts/0/parts/3/text")),
                text(&format!("{at}/history/2/parts/0/text")),
                text(&format!("{at}/history/3/parts/0/text")),
            ]
        };
        assert_eq!(
            result_content(&json!({"result": task})).whole,
            expected("/result")
        );
        assert_eq!(
            result_content(&json!({"result": {"task": task}})).whole,
            expected("/result/task")
        );
        assert_eq!(
            result_content(&json!({"result": {"tasks": [task]}})).whole,
            expected("/result/tasks/0")
        );
    }

    #[test]
    fn an_artifact_update_is_a_chunk() {
        let update = json!({"artifact": {"artifactId": "a", "parts": [
            {"text": "x"}, {"data": {"k": "v"}}, {"text": "y"},
        ]}, "append": true, "lastChunk": false});
        for (envelope, at) in [
            (json!({"result": update}), "/result"),
            (
                json!({"result": {"artifactUpdate": update}}),
                "/result/artifactUpdate",
            ),
        ] {
            let content = result_content(&envelope);
            assert_eq!(
                content.whole,
                [Content::Data(format!("{at}/artifact/parts/1/data"))]
            );
            assert_eq!(
                content.chunk,
                Some(ArtifactChunk {
                    artifact_id: "a".into(),
                    append: true,
                    last: false,
                    texts: vec![
                        format!("{at}/artifact/parts/0/text"),
                        format!("{at}/artifact/parts/2/text"),
                    ],
                })
            );
        }
    }

    #[test]
    fn a_reply_message_is_read_and_an_error_is_not() {
        assert_eq!(
            result_content(
                &json!({"result": {"message": {"role": "ROLE_AGENT", "parts": [{"text": "hi"}]}}})
            )
            .whole,
            [text("/result/message/parts/0/text")]
        );
        assert_eq!(
            result_content(
                &json!({"error": {"code": 1, "message": "no", "data": {"parts": [{"text": "no"}]}}})
            ),
            ResultContent::default()
        );
    }
}
