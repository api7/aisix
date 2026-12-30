//! Media a Chat Completions upstream takes only as bytes.
//!
//! Chat's `file` part carries its content in `file.file_data`; it has no
//! form that references a URL. A translated request can still name one (an
//! Anthropic `document` with a URL source arrives as a `file` part whose
//! `file_id` is the URL), so the gateway downloads it under the media fetch
//! rules and budget and sends the bytes, in a user turn and in a tool
//! result alike; one it does not download is refused with a 400. A request
//! that was not translated is the caller's own Chat body and keeps its parts
//! as sent.

use std::borrow::Cow;

use aisix_gateway::content_part::{
    display_uri, input_audio_format, parse_part, ContentPart, Media, MediaKind, MediaSource,
};
use aisix_gateway::media_fetch::{fetch_media_urls, Encoding};
use aisix_gateway::{BridgeContext, BridgeError, ChatFormat, Role};
use serde_json::{json, Value};

const PDF: &str = "application/pdf";

/// Download the request's URL-referenced media this upstream cannot read
/// and write each into its part: a `file` part — and, with `images`, a
/// downloaded PDF that arrived as an `image_url` — becomes a `file` part
/// with `file_data`, or an `input_audio` part when it is audio Chat takes
/// there; with `images`, any other image becomes a `data:` URL.
/// Returns the context with the download time charged to its end-to-end
/// budget.
pub async fn inline_remote_media<'a, 'c>(
    req: Cow<'a, ChatFormat>,
    ctx: &'c BridgeContext,
    images: bool,
) -> Result<(Cow<'a, ChatFormat>, Cow<'c, BridgeContext>), BridgeError> {
    let translated = req.translated_from_other_api;
    let wanted = |m: &Media<'_>| match m.kind {
        MediaKind::File => translated,
        MediaKind::Image => images,
        MediaKind::Audio => false,
    };
    // Chat carries media in system and developer turns too.
    let inlines = |role: Role| {
        matches!(role, Role::User | Role::System | Role::Developer)
            || (translated && matches!(role, Role::Tool | Role::Function))
    };
    let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, inlines, wanted).await?;
    // A streaming context with no end-to-end budget carries only the
    // chunk-gap budget, which the downloads do not spend.
    let ctx = if req.stream == Some(true) && ctx.non_streaming_deadline.is_none() {
        Cow::Borrowed(ctx)
    } else {
        fetched.charge(ctx)
    };
    let rewrites: Vec<(usize, usize, MediaKind, String)> = req
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| inlines(m.role))
        .flat_map(|(mi, m)| {
            m.content_blocks
                .iter()
                .flatten()
                .enumerate()
                .filter_map(move |(pi, block)| match parse_part(block) {
                    Ok(ContentPart::Media(Media {
                        source: MediaSource::Uri { uri, .. },
                        kind,
                    })) => Some((mi, pi, kind, uri.to_string())),
                    _ => None,
                })
        })
        .collect();
    let mut req = req;
    for (mi, pi, kind, uri) in rewrites {
        let Some(download) = fetched.take(&uri) else {
            if translated && kind == MediaKind::File {
                return Err(BridgeError::InvalidRequest(format!(
                    "messages[{mi}].content[{pi}]: a Chat Completions file part cannot \
                     reference a URL, and the gateway did not download {} \
                     (upstream.media_fetch is off, or the URL is not http(s)); send the \
                     document inline as base64",
                    display_uri(&uri)
                )));
            }
            continue;
        };
        let Some(block) = req.to_mut().messages[mi]
            .content_blocks
            .as_mut()
            .and_then(|b| b.get_mut(pi))
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        let is_file = block.get("type").and_then(Value::as_str) == Some("file");
        if let Some(format) = input_audio_format(&download.mime_type).filter(|_| is_file) {
            block.shift_remove("file");
            block.insert("type".into(), "input_audio".into());
            block.insert(
                "input_audio".into(),
                json!({"data": download.data.into_base64(), "format": format}),
            );
            continue;
        }
        let data_url = format!(
            "data:{};base64,{}",
            download.mime_type,
            download.data.into_base64()
        );
        if is_file || download.mime_type == PDF {
            let filename = block
                .get("file")
                .and_then(|f| f.get("filename"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| file_name(&uri));
            block.shift_remove("image_url");
            block.insert("type".into(), "file".into());
            block.insert(
                "file".into(),
                json!({"file_data": data_url, "filename": filename}),
            );
        } else {
            match block.get_mut("image_url") {
                Some(Value::Object(image_url)) => {
                    image_url.insert("url".into(), Value::String(data_url));
                }
                Some(slot) => *slot = Value::String(data_url),
                None => {}
            }
        }
    }
    Ok((req, ctx))
}

/// The last path segment of `uri`, or `document.pdf` when it has none.
fn file_name(uri: &str) -> String {
    uri.split(['?', '#'])
        .next()
        .and_then(|path| path.rsplit('/').next())
        .filter(|name| !name.is_empty() && name.contains('.'))
        .unwrap_or("document.pdf")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::file_name;

    #[test]
    fn a_file_is_named_after_its_url() {
        assert_eq!(file_name("https://x.example/r/q3.pdf?sig=1"), "q3.pdf");
        assert_eq!(file_name("https://x.example/report"), "document.pdf");
        assert_eq!(file_name("https://x.example/"), "document.pdf");
    }
}
