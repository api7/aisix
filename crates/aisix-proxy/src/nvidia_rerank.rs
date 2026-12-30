//! `/v1/rerank` on NVIDIA's ranking API: the hosted
//! `/v1/retrieval/{model}/reranking` and a NeMo Retriever Reranking NIM's
//! `/v1/ranking`, which share one request and answer. The API takes only
//! `model`, `query`, `passages` and `truncate`, so `top_n` and
//! `return_documents` are applied here, on the answer.
//!
//! <https://docs.nvidia.com/nim/nemo-retriever/reranking/latest/reference.html>,
//! <https://build.nvidia.com/nvidia/nemotron-3_5-rerank-8b.md>

use std::borrow::Cow;
use std::collections::BTreeMap;

use aisix_core::RequestOverrides;
use aisix_gateway::BridgeError;
use serde::{Deserialize, Serialize};
use serde_json::value::{to_raw_value, RawValue};
use serde_json::Value;

use crate::error::ProxyError;
use crate::rerank::{document_text, has_document_fields};

/// Hosts of NVIDIA's API catalog. The first is the catalog's
/// OpenAI-compatible host, which serves no reranking.
const HOSTED: [&str; 2] = ["integrate.api.nvidia.com", "ai.api.nvidia.com"];

/// Where a rerank goes for a Provider Key's `api_base`: a full ranking URL as
/// written, the hosted API's per-model URL when the base is empty or names
/// one of its hosts, and `/v1/ranking` on any other base, which is a
/// self-hosted NIM. The model is only ever a path segment of the hosted URL,
/// never what the choice is made on.
pub(crate) fn endpoint_url(api_base: &str, upstream_model: &str) -> String {
    let base = api_base.trim().trim_end_matches('/');
    let parsed = url::Url::parse(base).ok();
    let path = parsed.as_ref().map_or("", |url| url.path());
    if path.contains("/retrieval/") || path.ends_with("/ranking") {
        return base.to_owned();
    }
    let hosted = parsed
        .as_ref()
        .and_then(|url| url.host_str())
        .is_some_and(|host| HOSTED.contains(&host));
    if base.is_empty() || hosted {
        let mut url = url::Url::parse("https://ai.api.nvidia.com/v1/retrieval")
            .expect("a literal URL parses");
        // A wildcard model's upstream name comes from the caller: pushing
        // segments keeps it from leaving the path (`..`, `?`, `#`). The URL
        // parser drops tabs and newlines after it has looked for `..`.
        let model = upstream_model.replace(['\t', '\n', '\r'], "");
        url.path_segments_mut()
            .expect("an https URL has a path")
            .extend(model.split('/'))
            .push("reranking");
        return url.into();
    }
    let root = base.strip_suffix("/v1").unwrap_or(base);
    format!("{}/v1/ranking", root.trim_end_matches('/'))
}

/// The caller's parameters beside the content, after the Provider Key's
/// request overrides.
pub(crate) struct Options {
    truncate: Option<Value>,
    top_n: Option<usize>,
    return_documents: bool,
}

impl Options {
    pub(crate) fn new(
        request: &Value,
        overrides: Option<&RequestOverrides>,
    ) -> Result<Self, ProxyError> {
        // The content is read from the request itself, which the guardrails
        // have screened, so an override cannot put another field in its place.
        let mut params = Value::Object(
            request
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(field, _)| !matches!(field.as_str(), "model" | "query" | "documents"))
                .map(|(field, value)| (field.clone(), value.clone()))
                .collect(),
        );
        if let Some(overrides) = overrides {
            aisix_provider_openai::overrides::apply_request_body_overrides(&mut params, overrides);
        }
        let top_n = match params.get("top_n") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .filter(|n| *n > 0)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        ProxyError::InvalidRequest("`top_n` must be a positive integer".into())
                    })?,
            ),
        };
        Ok(Self {
            truncate: params.get("truncate").cloned(),
            top_n,
            return_documents: params.get("return_documents") != Some(&Value::Bool(false)),
        })
    }
}

#[derive(Serialize)]
pub(crate) struct RankRequest<'a> {
    model: &'a str,
    query: Cow<'a, Value>,
    passages: Vec<Passage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncate: Option<&'a Value>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Passage<'a> {
    Text {
        text: Cow<'a, str>,
    },
    Fields {
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<&'a Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        image: Option<&'a Value>,
    },
}

/// The ranking request for a `/v1/rerank` one. A `query` or `documents` of a
/// type the slot cannot be built from is refused, naming the field.
pub(crate) fn request<'a>(
    request: &'a Value,
    upstream_model: &'a str,
    options: &'a Options,
) -> Result<RankRequest<'a>, ProxyError> {
    let query = match request.get("query") {
        Some(Value::String(text)) => Cow::Owned(serde_json::json!({ "text": text })),
        Some(query @ Value::Object(_)) => Cow::Borrowed(query),
        _ => {
            return Err(ProxyError::InvalidRequest(
                "`query` must be a string or an object".into(),
            ))
        }
    };
    let documents = request
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| ProxyError::InvalidRequest("`documents` must be an array".into()))?;
    let passages = documents
        .iter()
        .map(|document| match document_text(document) {
            Some(text) if !has_document_fields(document) => Passage::Text { text },
            _ => Passage::Fields {
                text: document.get("text"),
                image: document.get("image"),
            },
        })
        .collect();
    Ok(RankRequest {
        model: upstream_model,
        query,
        passages,
        truncate: options.truncate.as_ref(),
    })
}

#[derive(Deserialize)]
struct Ranking<'a> {
    index: u64,
    #[serde(borrow)]
    logit: &'a RawValue,
}

#[derive(Serialize)]
struct RankedDocument<'a> {
    text: Cow<'a, str>,
}

#[derive(Serialize)]
struct RankedResult<'a> {
    index: u64,
    relevance_score: &'a RawValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<RankedDocument<'a>>,
}

/// The `/v1/rerank` answer for a ranking one: `rankings` becomes `results`,
/// best first and cut to `top_n`; every other field, and each score, keeps
/// the bytes the upstream sent.
pub(crate) fn response(
    body: &[u8],
    request: &Value,
    options: &Options,
) -> Result<bytes::Bytes, BridgeError> {
    let unusable = || {
        BridgeError::UpstreamDecodeWithPublicMessage(
            "the rerank upstream answered without a usable `rankings` array".into(),
        )
    };
    let mut fields: BTreeMap<String, &RawValue> =
        serde_json::from_slice(body).map_err(|_| unusable())?;
    let rankings: Vec<Ranking<'_>> = fields
        .remove("rankings")
        .and_then(|raw| serde_json::from_str(raw.get()).ok())
        .ok_or_else(unusable)?;
    let mut scored = rankings
        .into_iter()
        .map(|r| Ok((serde_json::from_str::<f64>(r.logit.get())?, r)))
        .collect::<Result<Vec<_>, serde_json::Error>>()
        .map_err(|_| unusable())?;
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(options.top_n.unwrap_or(usize::MAX));

    let documents = request
        .get("documents")
        .filter(|_| options.return_documents);
    let results: Vec<RankedResult<'_>> = scored
        .into_iter()
        .map(|(_, r)| RankedResult {
            index: r.index,
            relevance_score: r.logit,
            document: documents
                .and_then(|d| d.get(usize::try_from(r.index).ok()?))
                .and_then(document_text)
                .map(|text| RankedDocument { text }),
        })
        .collect();
    let encode =
        |e: serde_json::Error| BridgeError::Config(format!("serialize rerank answer: {e}"));
    let results = to_raw_value(&results).map_err(encode)?;
    fields.insert("results".into(), &results);
    aisix_gateway::json_body(&fields).map_err(encode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_api_base_alone_picks_the_endpoint() {
        let model = "nvidia/nemotron-3.5-rerank-8b";
        let hosted =
            "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking";
        for (base, expected) in [
            ("", hosted),
            ("https://integrate.api.nvidia.com/v1", hosted),
            ("https://ai.api.nvidia.com/", hosted),
            (hosted, hosted),
            (
                "https://proxy.example/v1/retrieval/other/model/reranking",
                "https://proxy.example/v1/retrieval/other/model/reranking",
            ),
            (" http://nim:8000/v1/ranking ", "http://nim:8000/v1/ranking"),
            ("http://nim:8000", "http://nim:8000/v1/ranking"),
            ("http://nim:8000/v1/", "http://nim:8000/v1/ranking"),
            ("http://u:p@gw/nim/v1", "http://u:p@gw/nim/v1/ranking"),
            // The host decides, not a look-alike elsewhere in the URL.
            (
                "http://nim/ai.api.nvidia.com",
                "http://nim/ai.api.nvidia.com/v1/ranking",
            ),
        ] {
            assert_eq!(endpoint_url(base, model), expected, "{base:?}");
        }
    }

    #[test]
    fn an_upstream_model_cannot_leave_the_hosted_path() {
        assert_eq!(
            endpoint_url("", "../../x?a=b#c"),
            "https://ai.api.nvidia.com/v1/retrieval/x%3Fa=b%23c/reranking"
        );
        assert_eq!(
            endpoint_url("", ".\t./.\n./v9/x"),
            "https://ai.api.nvidia.com/v1/retrieval/v9/x/reranking"
        );
    }

    fn convert(body: &Value, overrides: Option<&RequestOverrides>) -> Result<Value, ProxyError> {
        let options = Options::new(body, overrides)?;
        Ok(serde_json::to_value(request(body, "up", &options)?).unwrap())
    }

    #[test]
    fn a_request_carries_only_what_the_protocol_defines() {
        let sent = convert(
            &json!({
                "model": "alias", "query": "q", "truncate": "END", "top_n": 1,
                "return_documents": true, "user": "u",
                "documents": [
                    "plain",
                    {"text": "t", "image": "data:image/png;base64,AA==", "id": 7},
                    {"image": "data:image/png;base64,AA=="},
                    {"title": "untyped"},
                ],
            }),
            None,
        )
        .unwrap();
        assert_eq!(
            sent,
            json!({
                "model": "up", "query": {"text": "q"}, "truncate": "END",
                "passages": [
                    {"text": "plain"},
                    {"text": "t", "image": "data:image/png;base64,AA=="},
                    {"image": "data:image/png;base64,AA=="},
                    {"text": r#"{"title":"untyped"}"#},
                ],
            })
        );
        let object = convert(&json!({"query": {"text": "q"}, "documents": []}), None).unwrap();
        assert_eq!(
            object,
            json!({"model": "up", "query": {"text": "q"}, "passages": []})
        );
    }

    #[test]
    fn provider_key_overrides_reach_the_parameters_but_not_the_content() {
        let overrides: RequestOverrides = serde_json::from_value(json!({
            "param_renames": {"hidden": "documents"},
            "default_body_fields": {"truncate": "END", "top_n": 1, "extra": 1},
        }))
        .unwrap();
        let body = json!({"query": "q", "documents": ["seen"], "hidden": ["unscreened"]});
        assert_eq!(
            convert(&body, Some(&overrides)).unwrap(),
            json!({"model": "up", "query": {"text": "q"}, "passages": [{"text": "seen"}], "truncate": "END"})
        );
        assert_eq!(
            Options::new(&body, Some(&overrides)).unwrap().top_n,
            Some(1)
        );
    }

    #[test]
    fn values_the_conversion_cannot_use_are_refused_by_name() {
        let ok = json!({"query": "q", "documents": ["a"]});
        for (field, value) in [
            ("top_n", json!(0)),
            ("top_n", json!(-1)),
            ("top_n", json!(1.5)),
            ("top_n", json!("2")),
            ("query", json!(3)),
            ("documents", json!("a")),
        ] {
            let mut body = ok.clone();
            body[field] = value;
            match convert(&body, None) {
                Err(ProxyError::InvalidRequest(message)) => {
                    assert!(message.contains(field), "{message}")
                }
                other => panic!("{body}: {other:?}"),
            }
        }
        let mut unset = ok;
        unset["top_n"] = Value::Null;
        assert!(convert(&unset, None).is_ok());
    }

    fn answer(upstream: &str, request: Value) -> Result<String, BridgeError> {
        let options = Options::new(&request, None).unwrap();
        response(upstream.as_bytes(), &request, &options)
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
    }

    #[test]
    fn an_answer_is_sorted_cut_and_otherwise_kept_byte_for_byte() {
        let documents = json!(["a", {"image": "data:image/png;base64,AA=="}, {"title": "c"}]);
        let upstream = r#"{"rankings":[{"index":0,"logit":-2.783203125000000001},{"index":2,"logit":1e1},{"index":1,"logit":3}],"model":"up","usage":{"prompt_tokens":9, "total_tokens":9},"x":1.50}"#;
        assert_eq!(
            answer(upstream, json!({"documents": documents})).unwrap(),
            r#"{"model":"up","results":[{"index":2,"relevance_score":1e1,"document":{"text":"{\"title\":\"c\"}"}},{"index":1,"relevance_score":3},{"index":0,"relevance_score":-2.783203125000000001,"document":{"text":"a"}}],"usage":{"prompt_tokens":9, "total_tokens":9},"x":1.50}"#
        );
        assert_eq!(
            answer(
                r#"{"rankings":[{"index":0,"logit":1},{"index":2,"logit":2},{"index":9,"logit":0}]}"#,
                json!({"documents": documents, "return_documents": false, "top_n": 1})
            )
            .unwrap(),
            r#"{"results":[{"index":2,"relevance_score":2}]}"#
        );
        // An index the request never sent has no document to return.
        assert_eq!(
            answer(
                r#"{"rankings":[{"index":9,"logit":0}]}"#,
                json!({"documents": documents})
            )
            .unwrap(),
            r#"{"results":[{"index":9,"relevance_score":0}]}"#
        );
    }

    #[test]
    fn an_answer_without_usable_rankings_is_an_undecodable_one() {
        for upstream in [
            "not json",
            "[]",
            r#"{"results":[]}"#,
            r#"{"rankings":{}}"#,
            r#"{"rankings":[{"index":0}]}"#,
            r#"{"rankings":[{"index":0,"logit":"1"}]}"#,
        ] {
            assert!(
                matches!(
                    answer(upstream, json!({"documents": ["a"]})),
                    Err(BridgeError::UpstreamDecodeWithPublicMessage(_))
                ),
                "{upstream}"
            );
        }
    }
}
