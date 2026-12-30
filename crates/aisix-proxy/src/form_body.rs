//! The `multipart/form-data` body of a request rebuilt from an upload.
//!
//! `reqwest::multipart::Form` wraps the stream of the parts before it in one
//! more layer per part, so sending a form takes time quadratic in its part
//! count. This one is a flat list of segments; every byte is what
//! `reqwest` writes for the same parts.

use axum::http::{header, HeaderMap, HeaderValue};
use bytes::Bytes;
use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};

/// What `reqwest` escapes in a part's name.
const NAME_ENCODE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'<')
    .add(b'>')
    .add(b'`')
    .add(b'#')
    .add(b'?')
    .add(b'{')
    .add(b'}')
    .add(b'/')
    .add(b'%');

pub(crate) struct FormBody {
    boundary: String,
    /// Framing and part data in turn. The data is the upload's own buffer.
    segments: Vec<Bytes>,
}

impl FormBody {
    pub(crate) fn new() -> Self {
        let [a, b, c, d]: [u64; 4] = rand::random();
        Self::with_boundary(format!("{a:016x}-{b:016x}-{c:016x}-{d:016x}"))
    }

    fn with_boundary(boundary: String) -> Self {
        Self {
            boundary,
            segments: Vec::new(),
        }
    }

    /// Append one part. A `content_type` that is not a media type is the
    /// caller's to refuse or drop first, see [`check_media_type`].
    pub(crate) fn part(
        &mut self,
        name: &str,
        file_name: Option<&str>,
        content_type: Option<&str>,
        data: Bytes,
    ) {
        use std::borrow::Cow;
        let mut head = if self.segments.is_empty() { "" } else { "\r\n" }.to_owned();
        head.push_str("--");
        head.push_str(&self.boundary);
        head.push_str("\r\nContent-Disposition: form-data; ");
        match Cow::from(utf8_percent_encode(name, NAME_ENCODE_SET)) {
            Cow::Borrowed(name) => {
                head.push_str("name=\"");
                head.push_str(name);
                head.push('"');
            }
            Cow::Owned(name) => {
                head.push_str("name*=utf-8''");
                head.push_str(&name);
            }
        }
        if let Some(file_name) = file_name {
            head.push_str("; filename=\"");
            for c in file_name.chars() {
                if matches!(c, '\\' | '"' | '\r' | '\n') {
                    head.push('\\');
                }
                head.push(c);
            }
            head.push('"');
        }
        if let Some(content_type) = content_type {
            head.push_str("\r\nContent-Type: ");
            head.push_str(content_type);
        }
        head.push_str("\r\n\r\n");
        self.segments.push(Bytes::from(head));
        self.segments.push(data);
    }

    fn end(&self) -> Bytes {
        let line_end = if self.segments.is_empty() { "" } else { "\r\n" };
        Bytes::from(format!("{line_end}--{}--\r\n", self.boundary))
    }

    /// Set the form's `Content-Type` and `Content-Length`. Goes before the
    /// configured headers are merged in, so that one of theirs with the same
    /// name does not go out beside it.
    pub(crate) fn insert_headers(&self, headers: &mut HeaderMap) {
        let length = self.segments.iter().map(Bytes::len).sum::<usize>() + self.end().len();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from(length));
        let content_type = format!("multipart/form-data; boundary={}", self.boundary);
        if let Ok(content_type) = HeaderValue::from_str(&content_type) {
            headers.insert(header::CONTENT_TYPE, content_type);
        }
    }

    pub(crate) fn into_body(mut self) -> reqwest::Body {
        let end = self.end();
        self.segments.push(end);
        reqwest::Body::wrap_stream(futures::stream::iter(
            self.segments.into_iter().map(Ok::<_, std::io::Error>),
        ))
    }
}

pub(crate) fn check_media_type(content_type: &str) -> reqwest::Result<()> {
    reqwest::multipart::Part::text("")
        .mime_str(content_type)
        .map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::TryStreamExt as _;
    use reqwest::multipart::{Form, Part};

    /// The body and its declared length are what `reqwest` sends for the
    /// same parts.
    #[tokio::test]
    async fn a_form_is_written_byte_for_byte_as_reqwest_writes_it() {
        let parts: &[(&str, Option<&str>, Option<&str>, &str)] = &[
            ("model", None, None, "gpt-image-2"),
            ("include[]", None, None, "logprobs"),
            ("include[]", None, None, ""),
            ("odd name%/\u{e9}", None, Some("text/plain"), "x"),
            (
                "image",
                Some("a\"b\\c\r\n\u{56fe}.png"),
                Some("image/png"),
                "PNG",
            ),
            (
                "file",
                Some("a.jsonl"),
                Some("text/plain; charset=utf-8"),
                "{}\n",
            ),
        ];
        for parts in [parts, &[]] {
            let mut theirs = Form::new();
            let mut ours = FormBody::with_boundary(theirs.boundary().to_owned());
            for &(name, file_name, content_type, data) in parts {
                let mut part = Part::text(data);
                if let Some(file_name) = file_name {
                    part = part.file_name(file_name);
                }
                if let Some(content_type) = content_type {
                    part = part.mime_str(content_type).unwrap();
                }
                theirs = theirs.part(name, part);
                ours.part(name, file_name, content_type, Bytes::from(data));
            }
            let theirs: Vec<Bytes> = theirs.into_stream().try_collect().await.unwrap();
            let theirs = theirs.concat();

            let mut headers = HeaderMap::new();
            ours.insert_headers(&mut headers);
            if !parts.is_empty() {
                assert_eq!(headers[header::CONTENT_LENGTH], theirs.len().to_string());
                ours.segments.push(ours.end());
                assert_eq!(ours.segments.concat(), theirs);
            }
        }
    }
}
