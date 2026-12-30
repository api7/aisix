//! End-of-stream output-guardrail observation for the live-forward
//! streaming paths (AISIX-Cloud#1010).
//!
//! A live-forwarded stream has already put its bytes on the wire, so an
//! output-hook chain can no longer block it — which is exactly why only
//! the chains that *can't* block reach here: a block-capable chain
//! resolves to a hold-back [`aisix_guardrails::StreamOutputPolicy`] and
//! takes its endpoint's buffered branch instead. What remains is the
//! monitor-only chain, whose whole purpose is to observe without changing
//! delivery — so it must still get its scan, and must never hold the
//! stream back to get it.
//!
//! Shared by `/v1/responses` (#808) and the streamed audio transcription
//! relay (#998); both assemble the response text as it streams and hand
//! it here once the upstream ends.

use std::sync::Arc;

use aisix_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};

/// Build the minimal internal `ChatResponse` an output guardrail needs to
/// scan: the assistant text in `message.content`. Only the text is read by
/// `check_output` (via `guardrail_output_text`); the other fields are
/// placeholders and never reach the client.
pub(crate) fn synth_chat_response(model: &str, text: String) -> ChatResponse {
    ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: model.to_string(),
        message: ChatMessage::assistant(text),
        finish_reason: FinishReason::Stop,
        usage: UsageStats::default(),
        service_tier: None,
    }
}

/// The messages of a [`ChatResponse`] whose choices say `texts`, one each: the
/// first, and those of the further choices. The kinds that read a response as
/// one text join them again; `semantic` judges each.
pub(crate) fn choice_messages(
    texts: Vec<String>,
) -> (ChatMessage, Vec<aisix_gateway::chat::ChatChoice>) {
    let mut texts = texts.into_iter();
    let first = ChatMessage::assistant(texts.next().unwrap_or_default());
    let more = (1..)
        .zip(texts)
        .map(|(index, text)| aisix_gateway::chat::ChatChoice {
            provider_fields: Default::default(),
            index,
            message: ChatMessage::assistant(text),
            finish_reason: FinishReason::Stop,
            logprobs: None,
        })
        .collect();
    (first, more)
}

/// End-of-stream output observation for a live-forward path. Reachable
/// only when the output-hook chain's resolved streaming policy is
/// `EndOfStreamCheck` — today that is exactly the monitor-only chains,
/// which can never block. Runs the same two-phase scan as the buffered
/// branch (blob check + segment pass) so would-block / would-mask hits
/// reach telemetry; the bytes are already on the wire, so a `Block`
/// verdict (unreachable for monitor members) is logged, not enforced.
pub(crate) struct EosOutputScan {
    chain: Arc<aisix_guardrails::GuardrailChain>,
    upstream_model: String,
}

impl EosOutputScan {
    pub(crate) fn new(
        chain: Arc<aisix_guardrails::GuardrailChain>,
        upstream_model: String,
    ) -> Self {
        Self {
            chain,
            upstream_model,
        }
    }

    /// `segments` are the slots the buffered branch's mask walker would
    /// rewrite, when the caller can rebuild them; the segment passes judge
    /// those instead of the flattened text (#1027).
    pub(crate) async fn observe(
        self,
        text: &str,
        segments: Option<Vec<aisix_guardrails::ScanSegment>>,
    ) -> Vec<aisix_core::GuardrailMonitorHit> {
        // The whole generated text, as chat and `/v1/messages` scan it: a
        // monitor-only chain holds nothing back, so no hold cap applies.
        let synth = synth_chat_response(&self.upstream_model, text.to_string());
        let (verdict, mut hits) = aisix_guardrails::Guardrail::check_output_non_segment_observed(
            self.chain.as_ref(),
            &synth,
        )
        .await;
        // Segment pass, so monitor-mode segment members record their
        // observations too: the flattened text is one segment when the caller
        // gave none. Masks are suppressed in monitor mode, and nothing
        // could be rewritten anyway — the counts are discarded.
        let mut seg_counts = crate::redact::RedactionCounts::new();
        let verdict = crate::redact::moderate_body_local_given(
            self.chain.as_ref(),
            crate::redact::Direction::Output,
            None,
            verdict,
            &mut seg_counts,
            &mut hits,
            segments,
            |g| {
                let _ = g.redact_output_text(text);
                crate::redact::RedactionCounts::new()
            },
        )
        .await;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            ..
        } = verdict
        {
            tracing::warn!(
                guardrail_name = guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %self.upstream_model,
                reason = %reason,
                "output guardrail returned a block after live forward; \
                 response already sent (EndOfStreamCheck policy)",
            );
        }
        hits
    }
}

/// Release held-back output unscanned because it outgrew the chain's
/// `max_buffer_bytes` under `on_buffer_exceeded: fail_open`: records the
/// bypass and logs which row's cap was exceeded. Every relay's fail-open
/// branch goes through here; a fail-closed branch logs
/// [`output_buffer_owner`] itself.
pub(crate) fn release_output_buffer_unscanned(chain: &dyn aisix_guardrails::Guardrail) {
    tracing::warn!(
        guardrail_name = output_buffer_owner(chain),
        guardrail_hook = "output",
        max_buffer_bytes = chain.stream_output_policy().hold_cap().map(|(cap, _)| cap),
        fail_open = true,
        "streamed output exceeded the guardrail buffer cap; releasing it without an output scan",
    );
    chain.record_output_bypass(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED);
}

/// The row whose `max_buffer_bytes` held-back output outgrew, as a log
/// field value.
pub(crate) fn output_buffer_owner(
    chain: &dyn aisix_guardrails::Guardrail,
) -> Option<tracing::field::DisplayValue<&str>> {
    guardrail_name_field(chain.output_buffer_owner())
}

/// A guardrail's configured name as the `guardrail_name` log field,
/// rendered like every guardrail log line renders it (unquoted), and
/// omitted when no single guardrail is named.
pub(crate) fn guardrail_name_field(
    name: Option<&str>,
) -> Option<tracing::field::DisplayValue<&str>> {
    name.map(tracing::field::display)
}
