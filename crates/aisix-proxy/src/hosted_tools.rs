//! What OpenAI's hosted image generation tool spent inside a Responses
//! answer. The images are made by another model than the one that answered,
//! billed at that model's own rates and left out of the answer's `usage`, so
//! each is recorded as a usage event of its own beside the request's.

use aisix_gateway::ModalityTokens;
use serde_json::Value;

use crate::attribution::InternalCall;

const IMAGE_TOOL: &str = "image_generation";

/// One model's spend inside an answer.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ToolUsage {
    /// Empty when neither the answer nor the request names the model.
    model: String,
    input: u32,
    output: u32,
    total: u32,
    modality: ModalityTokens,
}

impl ToolUsage {
    fn read(usage: &Value, model: Option<&str>) -> Option<Self> {
        let count = |key| {
            usage
                .get(key)
                .and_then(Value::as_u64)
                .map_or(0, |n| n.min(u64::from(u32::MAX)) as u32)
        };
        let (input, output) = (count("input_tokens"), count("output_tokens"));
        (input > 0 || output > 0).then(|| Self {
            model: model.unwrap_or_default().to_owned(),
            input,
            output,
            total: count("total_tokens"),
            modality: ModalityTokens::from_openai_details(
                usage.get("input_tokens_details"),
                usage.get("output_tokens_details"),
            ),
        })
    }

    /// The child event's source, on the answer's own provider key.
    pub(crate) fn into_call(
        self,
        provider_key_id: &str,
        caller_credential: bool,
        provider_key_tags: aisix_core::Tags,
    ) -> InternalCall {
        InternalCall {
            purpose: Some(aisix_obs::InternalCallPurpose::ImageGenerationTool),
            operation: crate::operation::IMAGE_GENERATION.operation,
            model_name: crate::chat::sanitize_tag(self.model),
            provider_key_id: provider_key_id.to_owned(),
            provider_key_tags,
            dispatched: true,
            caller_credential,
            completed_at: aisix_obs::UsageEvent::occurred_at_now(),
            settled_at: Some(std::time::Instant::now()),
            status_code: 200,
            prompt_tokens: self.input,
            completion_tokens: self.output,
            total_tokens: self.total,
            modality: self.modality,
            ..Default::default()
        }
    }
}

/// The model a request or an answer says its image tool uses.
pub(crate) fn image_tool_model(body: &Value) -> Option<&str> {
    body.get("tools")?
        .as_array()?
        .iter()
        .filter(|tool| tool.get("type").and_then(Value::as_str) == Some(IMAGE_TOOL))
        .find_map(|tool| tool.get("model").and_then(Value::as_str))
        .filter(|model| !model.is_empty())
}

/// What the image tool spent on `answer`, a Response object: the images, and
/// the SVG authoring model of each call that reports one. `requested` is the
/// model the request named, for an answer that does not repeat its tools.
pub(crate) fn image_tool_usage(answer: &Value, requested: Option<&str>) -> Vec<ToolUsage> {
    let images = answer
        .pointer("/tool_usage/image_gen")
        .and_then(|usage| ToolUsage::read(usage, image_tool_model(answer).or(requested)));
    let drawings = answer
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.get("svg_usage"))
        .filter_map(|usage| ToolUsage::read(usage, usage.get("model").and_then(Value::as_str)));
    images.into_iter().chain(drawings).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spent(answer: Value, requested: Option<&str>) -> Vec<(String, u32, u32)> {
        image_tool_usage(&answer, requested)
            .into_iter()
            .map(|u| (u.model, u.input, u.output))
            .collect()
    }

    #[test]
    fn the_answer_names_the_model_before_the_request_does() {
        let used = json!({"image_gen": {"input_tokens": 41, "output_tokens": 824}});
        let echoed = json!({
            "tools": [{"type": "web_search"}, {"type": IMAGE_TOOL, "model": "echoed"}],
            "tool_usage": used,
        });
        let silent = json!({"tools": [{"type": IMAGE_TOOL}], "tool_usage": used});
        assert_eq!(
            spent(echoed, Some("asked")),
            [("echoed".to_owned(), 41, 824)]
        );
        assert_eq!(
            spent(silent.clone(), Some("asked")),
            [("asked".to_owned(), 41, 824)]
        );
        assert_eq!(spent(silent, None), [(String::new(), 41, 824)]);
    }

    #[test]
    fn an_unused_tool_records_nothing_and_each_drawing_records_its_own_model() {
        assert_eq!(spent(json!({}), None), []);
        assert_eq!(
            spent(
                json!({
                    "tool_usage": {"image_gen": {"input_tokens": 0, "output_tokens": 0}},
                    "output": [
                        {"type": "image_generation_call"},
                        {"type": "image_generation_call", "svg_usage": {
                            "model": "svg-author", "input_tokens": 5, "output_tokens": 9
                        }},
                    ],
                }),
                None
            ),
            [("svg-author".to_owned(), 5, 9)]
        );
    }
}
