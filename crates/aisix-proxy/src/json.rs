//! [`Json`], axum's extractor and response of that name with fewer
//! instructions for each request.

use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

/// Takes and answers what [`axum::Json`] does. axum notes the path to every
/// field while it reads a body, for the message of an error, and checks each
/// string for UTF-8 by itself. A body that can be read needs neither, so
/// only one that cannot goes to axum, whose rejection is the answer then.
pub(crate) struct Json<T>(pub T);

/// A request body [`Json`] reads.
pub(crate) trait JsonRequest: DeserializeOwned {
    /// The value `text` begins with. As in axum, what follows it is not
    /// looked at.
    fn read(text: &str) -> Option<Self> {
        Self::deserialize(&mut serde_json::Deserializer::from_str(text)).ok()
    }
}

impl JsonRequest for Value {}
impl JsonRequest for crate::embeddings::EmbeddingRequestBody {}
impl JsonRequest for crate::videos::VideoCreateBody {}
impl JsonRequest for aisix_gateway::ChatFormat {
    fn read(text: &str) -> Option<Self> {
        aisix_gateway::ChatFormat::read(text)
    }
}

#[axum::async_trait]
impl<T: JsonRequest, S: Send + Sync> FromRequest<S> for Json<T> {
    type Rejection = JsonRejection;

    async fn from_request(req: Request, state: &S) -> Result<Self, JsonRejection> {
        Ok(Self(Unread::from_request(req, state).await?.read()?))
    }
}

/// A request body that [`Json`] takes, before it is parsed.
pub(crate) enum Unread<T> {
    Bytes(Bytes),
    /// axum has parsed it.
    Value(T),
}

impl<T: JsonRequest> Unread<T> {
    pub(crate) fn read(self) -> Result<T, JsonRejection> {
        let body = match self {
            Self::Bytes(body) => body,
            Self::Value(value) => return Ok(value),
        };
        if let Some(value) = std::str::from_utf8(&body).ok().and_then(T::read) {
            return Ok(value);
        }
        let axum::Json(value) = axum::Json::from_bytes(&body)?;
        Ok(value)
    }
}

/// Whether `content_type` is JSON, written as clients usually do.
fn is_json(content_type: &HeaderValue) -> bool {
    content_type == "application/json"
        || [
            "application/json; charset=utf-8",
            "application/json;charset=utf-8",
        ]
        .iter()
        .any(|usual| {
            usual
                .as_bytes()
                .eq_ignore_ascii_case(content_type.as_bytes())
        })
}

#[axum::async_trait]
impl<T: JsonRequest, S: Send + Sync> FromRequest<S> for Unread<T> {
    type Rejection = JsonRejection;

    async fn from_request(req: Request, state: &S) -> Result<Self, JsonRejection> {
        let content_type = req.headers().get(header::CONTENT_TYPE);
        if !content_type.is_some_and(is_json) {
            // Another spelling, or none: axum's to judge.
            let axum::Json(value) = axum::Json::from_request(req, state).await?;
            return Ok(Self::Value(value));
        }
        Ok(Self::Bytes(Bytes::from_request(req, state).await?))
    }
}

impl<T: Serialize> IntoResponse for Json<T> {
    fn into_response(self) -> Response {
        match aisix_gateway::json_body(&self.0) {
            Ok(body) => {
                let content_type = HeaderValue::from_static("application/json");
                ([(header::CONTENT_TYPE, content_type)], body).into_response()
            }
            Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use serde_json::value::RawValue;

    async fn answer(response: Response) -> (axum::http::StatusCode, axum::http::HeaderMap, Bytes) {
        let (parts, body) = response.into_parts();
        let body = to_bytes(body, usize::MAX).await.unwrap();
        (parts.status, parts.headers, body)
    }

    /// What the caller gets for a request: the value, or the rejection.
    async fn both<T: JsonRequest + std::fmt::Debug>(
        content_type: Option<&str>,
        body: &[u8],
    ) -> [Result<String, (axum::http::StatusCode, axum::http::HeaderMap, Bytes)>; 2] {
        let request = || {
            let mut request = Request::new(Body::from(body.to_vec()));
            if let Some(value) = content_type {
                let value = HeaderValue::from_str(value).unwrap();
                request.headers_mut().insert(header::CONTENT_TYPE, value);
            }
            request
        };
        let ours = match Json::<T>::from_request(request(), &()).await {
            Ok(Json(value)) => Ok(format!("{value:?}")),
            Err(rejection) => Err(answer(rejection.into_response()).await),
        };
        let axums = match axum::Json::<T>::from_request(request(), &()).await {
            Ok(axum::Json(value)) => Ok(format!("{value:?}")),
            Err(rejection) => Err(answer(rejection.into_response()).await),
        };
        [ours, axums]
    }

    #[tokio::test]
    async fn reads_and_refuses_what_axum_does() {
        let chat =
            r#"{"model":"m","messages":[{"role":"user","content":"h\u00e9 模型"}],"tools":[1]}"#;
        let bodies: &[(&[u8], bool)] = &[
            (chat.as_bytes(), true),
            (&[chat.as_bytes(), b" trailing \xff"].concat(), true),
            (b"{\"model\":\"\xff\",\"messages\":[]}", false),
            (b"{\"model\":\"m\"}", false),
            (
                b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":7}]}",
                false,
            ),
            (
                b"{\"model\":\"m\",\"messages\":[],\"max_tokens\":-1}",
                false,
            ),
            (b"{\"model\":\"m\",", false),
            (b"[]", false),
            (b"", false),
        ];
        for (body, read) in bodies {
            for json in ["application/json", "application/json; charset=utf-8"] {
                let [ours, axums] = both::<aisix_gateway::ChatFormat>(Some(json), body).await;
                assert_eq!(ours, axums);
                assert_eq!(ours.is_ok(), *read, "{}", String::from_utf8_lossy(body));
                let [ours, axums] = both::<Value>(Some(json), body).await;
                assert_eq!(ours, axums);
            }
        }
        for (content_type, read) in [
            (Some("application/json"), true),
            (Some("Application/JSON; charset=utf-8"), true),
            (Some("application/json;charset=UTF-8"), true),
            (Some("application/json; charset=latin1"), true),
            (Some("application/vnd.x+json"), true),
            (Some("application/json; charset"), false),
            (Some("text/plain"), false),
            (Some("application/jsonl"), false),
            (None, false),
        ] {
            let [ours, axums] = both::<Value>(content_type, chat.as_bytes()).await;
            assert_eq!(ours, axums);
            assert_eq!(ours.is_ok(), read, "{content_type:?}");
        }
    }

    #[tokio::test]
    async fn answers_what_axum_does() {
        async fn check<T: Serialize + Clone>(value: T) -> axum::http::StatusCode {
            let ours = answer(Json(value.clone()).into_response()).await;
            assert_eq!(ours, answer(axum::Json(value).into_response()).await);
            ours.0
        }
        let value = serde_json::json!({"z": "\u{1}\"\\ 模型\n", "a": [1, -2.5, null, true]});
        assert_eq!(check(value).await, 200);
        let raw: Box<RawValue> = serde_json::from_str("{ \"kept\" : 1.0e1 }").unwrap();
        assert_eq!(check(vec![raw]).await, 200);
        // A map whose key cannot be a string.
        let refused = std::collections::BTreeMap::from([(vec![1], 1)]);
        assert_eq!(check(refused).await, 500);
    }
}
