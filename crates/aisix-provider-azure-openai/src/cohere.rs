//! Text embeddings on Foundry's native Cohere v2 API.
//! <https://docs.cohere.com/v2/reference/embed>

use aisix_gateway::{
    BridgeError, EmbeddingObject, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage,
    EmbeddingUsageSource, EmbeddingVector,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encoding {
    Float,
    Base64,
}

impl Encoding {
    fn parse(format: &str) -> Option<Self> {
        match format {
            "float" => Some(Self::Float),
            "base64" => Some(Self::Base64),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Base64 => "base64",
        }
    }
}

#[derive(Serialize)]
pub(crate) struct EmbedRequest<'a> {
    model: &'a str,
    texts: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    input_type: Option<&'a str>,
    embedding_types: [&'static str; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncate: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    priority: Option<&'a Value>,
}

pub(crate) fn embed_body<'a>(
    req: &'a EmbeddingRequest,
    deployment: &'a str,
) -> Result<(EmbedRequest<'a>, Encoding), BridgeError> {
    req.require_text_input()?;
    if req.input_type.as_deref() == Some("image")
        || ["texts", "images", "inputs"]
            .iter()
            .any(|field| req.extra.contains_key(*field))
    {
        return Err(BridgeError::InvalidRequest(
            "Azure Cohere embeddings accept text in `input` only. \
             Remove `texts`, `images`, and `inputs` and use a text `input_type`."
                .into(),
        ));
    }
    let format = req
        .encoding_format
        .as_deref()
        .map(|format| {
            Encoding::parse(format).ok_or_else(|| {
                BridgeError::InvalidRequest("`encoding_format` must be float or base64".into())
            })
        })
        .transpose()?;
    let explicit = req
        .embedding_types
        .as_ref()
        .map(|types| {
            let encoding = match types.as_array().map(Vec::as_slice) {
                Some([item]) => item.as_str().and_then(Encoding::parse),
                _ => None,
            };
            encoding.ok_or_else(|| {
                BridgeError::InvalidRequest(
                    "`embedding_types` must contain exactly one of float or base64".into(),
                )
            })
        })
        .transpose()?;
    if let (Some(format), Some(explicit)) = (format, explicit) {
        if format != explicit {
            return Err(BridgeError::InvalidRequest(
                "`encoding_format` and `embedding_types` must specify the same encoding".into(),
            ));
        }
    }
    let encoding = explicit.or(format).unwrap_or(Encoding::Float);
    Ok((
        EmbedRequest {
            model: deployment,
            texts: &req.input,
            input_type: req.input_type.as_deref(),
            embedding_types: [encoding.as_str()],
            output_dimension: req
                .dimensions
                .map(Value::from)
                .or_else(|| req.extra.get("output_dimension").cloned()),
            truncate: req.extra.get("truncate"),
            max_tokens: req.extra.get("max_tokens"),
            priority: req.extra.get("priority"),
        },
        encoding,
    ))
}

#[derive(Deserialize)]
pub(crate) struct EmbedResponse {
    embeddings: Embeddings,
    meta: Option<Meta>,
}

#[derive(Deserialize)]
struct Embeddings {
    float: Option<Vec<Vec<f32>>>,
    base64: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Meta {
    billed_units: Option<BilledUnits>,
}

#[derive(Deserialize)]
struct BilledUnits {
    input_tokens: Option<u32>,
}

impl EmbedResponse {
    pub(crate) fn into_openai(
        self,
        deployment: &str,
        encoding: Encoding,
    ) -> Result<EmbeddingResponse, BridgeError> {
        let vectors: Option<Vec<_>> = match encoding {
            Encoding::Float => self
                .embeddings
                .float
                .map(|v| v.into_iter().map(EmbeddingVector::Float).collect()),
            Encoding::Base64 => self
                .embeddings
                .base64
                .map(|v| v.into_iter().map(EmbeddingVector::Base64).collect()),
        };
        let vectors = vectors.ok_or_else(|| {
            BridgeError::UpstreamDecode(format!(
                "Cohere embeddings response is missing its {} vectors",
                encoding.as_str()
            ))
        })?;
        let reported = self
            .meta
            .and_then(|meta| meta.billed_units)
            .and_then(|units| units.input_tokens);
        let tokens = reported.unwrap_or_default();
        Ok(EmbeddingResponse {
            object: "list".into(),
            model: deployment.into(),
            data: vectors
                .into_iter()
                .zip(0u32..)
                .map(|(embedding, index)| EmbeddingObject {
                    index,
                    object: "embedding".into(),
                    embedding,
                })
                .collect(),
            usage: EmbeddingUsage {
                prompt_tokens: tokens,
                total_tokens: tokens,
                prompt_reported: reported.is_some(),
                source: if reported.is_some() {
                    EmbeddingUsageSource::Reported
                } else {
                    EmbeddingUsageSource::Unavailable
                },
                ..EmbeddingUsage::default()
            },
        })
    }
}
