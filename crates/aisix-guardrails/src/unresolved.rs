//! A guardrail whose credential could not be read from its secret store.
//!
//! It stands where the row's own guardrail would and answers as that one
//! does when its call fails, so the row's failure policy decides. Skipping
//! the row instead would let through what it exists to stop.

use aisix_core::models::{Guardrail as DomainGuardrail, GuardrailHookPoint, GuardrailKind};
use aisix_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;

use crate::{Guardrail, GuardrailVerdict, StreamOutputPolicy, DEFAULT_STREAM_OUTPUT_BUFFER_BYTES};

const TAG: &str = "secret_unresolved";

pub(crate) struct UnresolvedGuardrail {
    kind: &'static str,
    hook_point: GuardrailHookPoint,
    fail_open: bool,
    output_fail_open: bool,
    /// A script's verdict can be about something other than text.
    judges_without_text: bool,
}

impl UnresolvedGuardrail {
    pub(crate) fn new(row: &DomainGuardrail) -> Self {
        Self {
            kind: row.config.kind_str(),
            hook_point: row.hook_point,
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
        }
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
        self.hook_point != GuardrailHookPoint::Output
    }

    fn runs_on_output(&self) -> bool {
        self.hook_point != GuardrailHookPoint::Input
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
