//! A guardrail whose credential could not be read from its secret store.
//!
//! It stands where the row's own guardrail would and answers as that one
//! does when its call fails, so the row's failure policy decides. Skipping
//! the row instead would let through what it exists to stop.

use aisix_core::models::{Guardrail as DomainGuardrail, GuardrailHookPoint, GuardrailKind};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;

use crate::build::BuildError;
use crate::custom::Hooks;
use crate::{Guardrail, GuardrailVerdict, StreamOutputPolicy, DEFAULT_STREAM_OUTPUT_BUFFER_BYTES};

const TAG: &str = "secret_unresolved";

pub(crate) struct UnresolvedGuardrail {
    kind: &'static str,
    on_input: bool,
    on_output: bool,
    fail_open: bool,
    output_fail_open: bool,
    /// A script's verdict can be about something other than text.
    judges_without_text: bool,
}

impl UnresolvedGuardrail {
    pub(crate) fn new(row: &DomainGuardrail) -> Result<Self, BuildError> {
        // A script checks only what it exports, and one that does not compile
        // is that problem whatever its secrets are.
        let hooks = match &row.config {
            GuardrailKind::Custom(cfg) => {
                crate::custom::validate(&cfg.script).map_err(BuildError::ScriptCompile)?
            }
            _ => Hooks {
                input: true,
                output: true,
            },
        };
        Ok(Self {
            kind: row.config.kind_str(),
            on_input: hooks.input && row.hook_point != GuardrailHookPoint::Output,
            on_output: hooks.output && row.hook_point != GuardrailHookPoint::Input,
            fail_open: row.fail_open,
            output_fail_open: match &row.config {
                GuardrailKind::Bedrock(cfg) => cfg.output_fail_open,
                GuardrailKind::AzureContentSafetyTextModeration(cfg) => cfg.output_fail_open,
                GuardrailKind::AliyunTextModeration(cfg) => cfg.output_fail_open,
                GuardrailKind::AliyunAiGuardrail(cfg) => cfg.output_fail_open,
                GuardrailKind::Lakera(cfg) => cfg.output_fail_open,
                GuardrailKind::OpenaiModeration(cfg) => cfg.output_fail_open,
                GuardrailKind::Custom(cfg) => cfg.output_fail_open,
                GuardrailKind::AzureContentSafety(cfg) => cfg.output_fail_open,
                // Without a credential to miss, or one policy for both.
                GuardrailKind::Presidio(_)
                | GuardrailKind::Semantic(_)
                | GuardrailKind::Keyword(_)
                | GuardrailKind::Pii(_)
                | GuardrailKind::Headroom(_) => row.fail_open,
            },
            judges_without_text: matches!(row.config, GuardrailKind::Custom(_)),
        })
    }

    fn verdict(&self, runs: bool, text: bool, fail_open: bool) -> GuardrailVerdict {
        if !runs || !(text || self.judges_without_text) {
            GuardrailVerdict::Allow
        } else if fail_open {
            GuardrailVerdict::Bypass { reason: TAG.into() }
        } else {
            GuardrailVerdict::block_unavailable(format!("{} unavailable ({TAG})", self.kind), TAG)
        }
    }
}

#[async_trait]
impl Guardrail for UnresolvedGuardrail {
    fn name(&self) -> &'static str {
        self.kind
    }

    fn runs_on_input(&self) -> bool {
        self.on_input
    }

    fn runs_on_output(&self) -> bool {
        self.on_output
    }

    fn fails_closed_on_input(&self) -> bool {
        !self.fail_open
    }

    fn fails_closed_on_output(&self) -> bool {
        !self.output_fail_open
    }

    fn stream_output_policy(&self) -> StreamOutputPolicy {
        if self.output_fail_open {
            return StreamOutputPolicy::EndOfStreamCheck;
        }
        StreamOutputPolicy::BufferFull {
            max_buffer_bytes: DEFAULT_STREAM_OUTPUT_BUFFER_BYTES,
            on_exceeded_fail_open: false,
        }
    }

    fn refuses_output_without_text(&self) -> bool {
        self.judges_without_text && self.runs_on_output()
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        let text = req
            .messages
            .iter()
            .any(|message| !crate::chunk::is_blank(&crate::message_scan_text(message)));
        self.verdict(self.runs_on_input(), text, self.fail_open)
    }

    async fn check_output(&self, resp: &ChatResponse) -> GuardrailVerdict {
        let text = !crate::chunk::is_blank(&resp.guardrail_output_text());
        self.verdict(self.runs_on_output(), text, self.output_fail_open)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aisix_core::models::{SecretErrorClass, UnresolvedSecret};
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};
    use serde_json::{json, Value};

    use super::*;
    use crate::{build::build_one, GuardrailEmbedderSlot};

    /// Every kind that holds a credential, as its row looks while the
    /// credential is missing.
    fn kinds() -> Vec<Value> {
        vec![
            json!({"kind": "bedrock", "guardrail_id": "g", "guardrail_version": "1",
                   "region": "us-east-1", "latency_mode": {"kind": "serial"},
                   "aws_credentials": {"kind": "static", "access_key_id": "",
                                       "secret_access_key": ""}}),
            json!({"kind": "azure_content_safety", "endpoint": "http://127.0.0.1:1",
                   "api_key": ""}),
            json!({"kind": "azure_content_safety_text_moderation",
                   "endpoint": "http://127.0.0.1:1", "api_key": ""}),
            json!({"kind": "aliyun_text_moderation", "region": "cn-shanghai",
                   "access_key_id": "", "access_key_secret": ""}),
            json!({"kind": "aliyun_ai_guardrail", "region": "cn-shanghai",
                   "access_key_id": "", "access_key_secret": ""}),
            json!({"kind": "lakera", "api_key": ""}),
            json!({"kind": "openai_moderation", "api_key": ""}),
            json!({"kind": "custom", "secrets": {"TOKEN": ""}, "script":
                   "export async function checkInput() { return { action: 'allow' }; }\n\
                    export async function checkOutput() { return { action: 'allow' }; }"}),
        ]
    }

    fn build(config: &Value, policy: Value) -> Arc<dyn Guardrail> {
        let mut row = json!({"name": "g", "hook_point": "both"});
        for part in [config, &policy] {
            let part = part.as_object().unwrap().clone();
            row.as_object_mut().unwrap().extend(part);
        }
        let mut row: DomainGuardrail = serde_json::from_value(row).unwrap();
        row.unresolved_secret = Some(UnresolvedSecret {
            store: "vault".into(),
            field: "api_key".into(),
            class: Some(SecretErrorClass::Unreachable),
        });
        build_one(&row, None, &GuardrailEmbedderSlot::none())
            .unwrap()
            .expect("the guardrail is not left out")
    }

    fn request(text: &str) -> ChatFormat {
        ChatFormat::new("m", vec![ChatMessage::user(text)])
    }

    fn response(text: &str) -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "r".into(),
            model: "m".into(),
            message: ChatMessage::assistant(text),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::default(),
            service_tier: None,
        }
    }

    #[tokio::test]
    async fn every_kind_fails_as_its_own_policy_says() {
        let bypass = GuardrailVerdict::Bypass { reason: TAG.into() };
        for config in kinds() {
            let closed = build(&config, json!({"fail_open": false}));
            for verdict in [
                closed.check_input(&request("hi")).await,
                closed.check_output(&response("hi")).await,
            ] {
                let GuardrailVerdict::Block { reason, .. } = &verdict else {
                    panic!("{config}: {verdict:?}");
                };
                assert!(reason.contains(TAG), "{reason}");
            }
            assert!(matches!(
                closed.stream_output_policy(),
                StreamOutputPolicy::BufferFull { .. }
            ));

            // Letting requests through says nothing about responses.
            let open = build(&config, json!({"fail_open": true}));
            assert_eq!(open.check_input(&request("hi")).await, bypass, "{config}");
            assert!(
                matches!(
                    open.check_output(&response("hi")).await,
                    GuardrailVerdict::Block { .. }
                ),
                "{config}"
            );
            let open = build(&config, json!({"output_fail_open": true}));
            assert_eq!(open.check_output(&response("hi")).await, bypass, "{config}");
        }
    }

    #[tokio::test]
    async fn a_script_is_missed_only_where_it_checks_something() {
        let config = json!({"kind": "custom", "secrets": {"TOKEN": ""}, "script":
            "export function checkInput() { return { action: 'allow' }; }"});
        let input = build(&config, json!({"fail_open": false}));
        assert!(input.check_input(&request("hi")).await.is_block());
        assert!(!input.runs_on_output());
        assert_eq!(
            input.check_output(&response("hi")).await,
            GuardrailVerdict::Allow
        );
    }

    #[tokio::test]
    async fn monitor_mode_and_the_hook_point_still_apply() {
        for config in kinds() {
            let monitor = build(&config, json!({"enforcement_mode": "monitor"}));
            assert_eq!(
                monitor.check_input(&request("hi")).await,
                GuardrailVerdict::Allow,
                "{config}"
            );
            let output = build(&config, json!({"hook_point": "output"}));
            assert!(!output.runs_on_input() && output.runs_on_output());
            assert_eq!(
                output.check_input(&request("hi")).await,
                GuardrailVerdict::Allow
            );
        }
    }
}
