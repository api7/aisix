//! The JSONL files of the Batch API, read one line at a time: a batch's input
//! file names the models it runs, its output file the usage they reported.

use std::collections::HashMap;
use std::ops::ControlFlow;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use crate::error::ProxyError;
use crate::job_ids::IdOpener;
use crate::json_splice::PathSeg;

const BOM: &[u8] = b"\xef\xbb\xbf";

/// How much of a file is rewritten before other tasks get a turn.
const YIELD_EVERY_BYTES: usize = 256 * 1024;

/// Hand every line of `body` to `on_line`, without its newline, holding only
/// the line being read. Stops at `on_line`'s break or the stream's error.
pub(crate) async fn for_each_line<S, E, B>(
    body: S,
    mut on_line: impl FnMut(&[u8]) -> ControlFlow<B>,
) -> Result<Option<B>, E>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    let mut body = std::pin::pin!(body);
    // The start of a line whose end is still to come.
    let mut held: Vec<u8> = Vec::new();
    while let Some(chunk) = body.next().await.transpose()? {
        let mut rest = &chunk[..];
        while let Some(end) = rest.iter().position(|b| *b == b'\n') {
            let (line, after) = (&rest[..end], &rest[end + 1..]);
            let flow = if held.is_empty() {
                on_line(line)
            } else {
                held.extend_from_slice(line);
                let flow = on_line(&held);
                held.clear();
                flow
            };
            if let ControlFlow::Break(found) = flow {
                return Ok(Some(found));
            }
            rest = after;
        }
        held.extend_from_slice(rest);
    }
    if held.is_empty() {
        return Ok(None);
    }
    Ok(on_line(&held).break_value())
}

/// Every `body.model` an input line names. More than one when the line
/// repeats a key or holds several documents: which of them a provider reads
/// is its own choice, so each counts. An error when the line cannot be read
/// to its end: a more lenient reader could find a model there.
pub(crate) fn line_models(line: &[u8]) -> serde_json::Result<Vec<String>> {
    let line = line.strip_prefix(BOM).unwrap_or(line);
    let mut models = Vec::new();
    read_models(line, &mut models)?;
    Ok(models)
}

fn read_models(text: &[u8], models: &mut Vec<String>) -> serde_json::Result<()> {
    let mut de = serde_json::Deserializer::from_slice(text);
    while de.end().is_err() {
        Models {
            path: &["body", "model"],
            found: models,
        }
        .deserialize(&mut de)?;
    }
    Ok(())
}

/// Collects the strings at `path`, skipping everything else.
struct Models<'a> {
    path: &'a [&'static str],
    found: &'a mut Vec<String>,
}

impl<'de> DeserializeSeed<'de> for Models<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<(), D::Error> {
        de.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Models<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            match self.path.split_first() {
                Some((name, path)) if key == *name => map.next_value_seed(Models {
                    path,
                    found: &mut *self.found,
                })?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }

    fn visit_str<E>(self, text: &str) -> Result<(), E> {
        if self.path.is_empty() {
            self.found.push(text.to_string());
        }
        Ok(())
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
}

/// The input file with `upstream` for `alias` in every line whose
/// `body.model` is exactly that, every other byte as uploaded. `None` when no
/// line names the alias.
pub(crate) async fn rename_model(file: &[u8], alias: &str, upstream: &str) -> Option<Vec<u8>> {
    let names_model =
        |path: &[PathSeg]| matches!(path, [b, m] if b.is_key("body") && m.is_key("model"));
    let renamed = rewrite_lines(file, |_, line| {
        let line = crate::json_splice::rewrite_string_values(line, names_model, |model| {
            (model == alias).then(|| upstream.to_string())
        });
        Ok::<_, std::convert::Infallible>(line.unwrap_or_default())
    })
    .await;
    match renamed {
        Ok(renamed) => renamed,
        Err(never) => match never {},
    }
}

/// The input file with the sealed ids its lines' bodies name opened, as a
/// direct request's are, every other byte as uploaded. `None` when no line
/// names one; an id the caller may not use refuses the file.
pub(crate) async fn open_ids(
    file: &[u8],
    ids: &IdOpener<'_>,
) -> Result<Option<Vec<u8>>, ProxyError> {
    rewrite_lines(file, |number, line| {
        if !crate::job_ids::mentions_sealed_id(line) {
            return Ok(None);
        }
        // A line that does not parse is the provider's to report.
        let Ok(sent) = serde_json::from_slice::<Value>(line) else {
            return Ok(None);
        };
        let mut opened = sent.clone();
        if let Some(body) = opened.get_mut("body") {
            crate::responses_affinity::open_stored_body(body, ids).map_err(|error| {
                ProxyError::BatchLineRefused {
                    line: number,
                    error: Box::new(error),
                }
            })?;
        }
        let mut changes = HashMap::new();
        changed_strings(&sent, &opened, &mut Vec::new(), &mut changes);
        let at = std::cell::Cell::new(None);
        let spliced = crate::json_splice::rewrite_string_values(
            line,
            |path| {
                at.set(changes.get(path));
                at.get().is_some()
            },
            |text| {
                let (old, new) = at.get()?;
                (text == *old).then(|| new.to_string())
            },
        );
        Ok(spliced.unwrap_or_default())
    })
    .await
}

/// Where the strings of `old` differ in `new`, a copy of it with some strings
/// replaced: the path, the old text and the new.
fn changed_strings<'a>(
    old: &'a Value,
    new: &'a Value,
    path: &mut Vec<PathSeg>,
    changes: &mut HashMap<Vec<PathSeg>, (&'a str, &'a str)>,
) {
    match (old, new) {
        (Value::String(old), Value::String(new)) if old != new => {
            changes.insert(path.clone(), (old, new));
        }
        (Value::Array(old), Value::Array(new)) => {
            for (i, (old, new)) in old.iter().zip(new).enumerate() {
                path.push(PathSeg::Index(i));
                changed_strings(old, new, path, changes);
                path.pop();
            }
        }
        (Value::Object(old), Value::Object(new)) => {
            for (key, old) in old {
                if let Some(new) = new.get(key) {
                    path.push(PathSeg::Key(key.clone()));
                    changed_strings(old, new, path, changes);
                    path.pop();
                }
            }
        }
        _ => {}
    }
}

/// `file` with each line `rewrite` answers for replaced by its answer, every
/// other byte kept. It is given the line's number and the line with its
/// newline. `None` when no line changed. Lets other tasks run between lines:
/// a file can be hundreds of megabytes.
async fn rewrite_lines<E>(
    file: &[u8],
    mut rewrite: impl FnMut(u64, &[u8]) -> Result<Option<Vec<u8>>, E>,
) -> Result<Option<Vec<u8>>, E> {
    let mut out: Option<Vec<u8>> = None;
    let mut unyielded = 0;
    let mut at = file.len() - file.strip_prefix(BOM).unwrap_or(file).len();
    for (number, line) in (1..).zip(file[at..].split_inclusive(|b| *b == b'\n')) {
        match (rewrite(number, line)?, &mut out) {
            (Some(new), Some(out)) => out.extend(new),
            (Some(new), None) => {
                let mut start = Vec::with_capacity(file.len());
                start.extend_from_slice(&file[..at]);
                start.extend(new);
                out = Some(start);
            }
            (None, Some(out)) => out.extend_from_slice(line),
            (None, None) => {}
        }
        at += line.len();
        unyielded += line.len();
        if unyielded >= YIELD_EVERY_BYTES {
            unyielded = 0;
            tokio::task::yield_now().await;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lines_are_the_same_however_the_body_is_cut() {
        let body = b"one\n\ntwo\r\nlast";
        for size in 1..=body.len() {
            let chunks: Vec<Result<Bytes, ()>> = body
                .chunks(size)
                .map(|c| Ok(Bytes::copy_from_slice(c)))
                .collect();
            let mut lines = Vec::new();
            for_each_line(futures::stream::iter(chunks), |line| {
                lines.push(String::from_utf8_lossy(line).into_owned());
                ControlFlow::<()>::Continue(())
            })
            .await
            .unwrap();
            assert_eq!(lines, ["one", "", "two\r", "last"], "chunks of {size}");
        }
    }

    #[test]
    fn every_model_a_line_could_be_read_as_naming_is_found() {
        let deep = format!(
            r#"{{"body":{{"messages":{}1{},"model":"m"}}}}"#,
            "[".repeat(500),
            "]".repeat(500)
        );
        for (line, models) in [
            (
                r#"{"custom_id":"1","body":{"model":"m","n":1.5}}"#,
                &["m"][..],
            ),
            (r#"{"body":{"model":"a","model":"b"}}"#, &["a", "b"]),
            (
                r#"{"body":{"model":"a"},"body":{"model":"b"}}"#,
                &["a", "b"],
            ),
            (
                r#"{"body":{"model":"a"}} {"body":{"model":"b"}}"#,
                &["a", "b"],
            ),
            (
                "{\"body\":{\"model\":\"a\"}}\r{\"body\":{\"model\":\"b\"}}\r",
                &["a", "b"],
            ),
            (r#"{"body":{"\u006dodel":"m"}}"#, &["m"]),
            ("\u{feff}{\"body\":{\"model\":\"m\"}}", &["m"]),
            (&deep, &["m"]),
            (r#"{"model":"m","body":{"metadata":{"model":"m"}}}"#, &[]),
            (r#"{"body":{"model":null}}"#, &[]),
            (r#"{"body":["model","m"]}"#, &[]),
            ("", &[]),
            (" \r", &[]),
        ] {
            assert_eq!(line_models(line.as_bytes()).unwrap(), models, "{line}");
        }
        for line in [
            "not json",
            r#"{"n":NaN,"body":{"model":"m"}}"#,
            r#"{"\ud800":1,"body":{"model":"m"}}"#,
            r#"{"body":{"model":"m"}} x"#,
            "x\r{\"body\":{\"model\":\"m\"}}",
        ] {
            assert!(line_models(line.as_bytes()).is_err(), "{line}");
        }
    }

    #[tokio::test]
    async fn only_lines_naming_the_alias_change() {
        let file = "\u{feff}{ \"body\" : {\"model\": \"al\", \"x\":1.0} }\r\n\n{\"body\":{\"model\":\"other\"}}\nal\n{\"body\":{\"model\":\"al\"}}";
        let renamed = rename_model(file.as_bytes(), "al", "up").await.unwrap();
        assert_eq!(
            String::from_utf8(renamed).unwrap(),
            file.replace("\"model\": \"al\"", "\"model\": \"up\"")
                .replace("\"model\":\"al\"", "\"model\":\"up\"")
        );
        assert_eq!(rename_model(file.as_bytes(), "absent", "up").await, None);
    }
}
