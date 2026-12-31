//! When a stream's answer is complete, so that a failure of the upstream
//! after it is no longer a failure of the request.
//!
//! An upstream still owes a little after its finish signal: a usage frame,
//! `[DONE]`, the end of the body. If the connection drops, a read times out,
//! a frame does not decode or the provider reports an error while the gateway
//! waits for those, the caller already has everything it asked for. Every
//! streaming entry then ends the response as its protocol ends a complete
//! one and records a `200`.

use std::collections::BTreeMap;

use aisix_gateway::{BridgeError, ChatChunk, ChatChunkStream, FinishReason};
use futures::StreamExt as _;

use crate::gemini::native::FrameStream;

/// Tracks which choices of one stream have finished.
#[derive(Clone)]
pub(crate) struct AnswerFinish {
    model: String,
    /// `None` where the response holds one answer: only choice 0 counts.
    wanted: Option<u32>,
    /// Every choice seen so far, and whether it has finished.
    choices: BTreeMap<u32, bool>,
}

impl AnswerFinish {
    /// For a protocol with one answer per response.
    pub(crate) fn single(model: &str) -> Self {
        Self::of(model, None)
    }

    /// For the choices a request asks for (`n`, Gemini's `candidateCount`).
    pub(crate) fn for_request(model: &str, n: Option<&serde_json::Value>) -> Self {
        let n = n.and_then(serde_json::Value::as_u64);
        let n = n.map_or(1, |n| u32::try_from(n).unwrap_or(u32::MAX));
        Self::for_choices(model, n)
    }

    /// For `n` choices.
    pub(crate) fn for_choices(model: &str, n: u32) -> Self {
        Self::of(model, Some(n.max(1)))
    }

    fn of(model: &str, wanted: Option<u32>) -> Self {
        Self {
            model: model.to_owned(),
            wanted,
            choices: BTreeMap::new(),
        }
    }

    /// Record the finish reason `choice` ended on. `error` names a failed
    /// answer. An empty string is no reason at all, and neither is the text
    /// `null`, which some servers send on every chunk before the last.
    pub(crate) fn finished_with(&mut self, choice: u32, reason: &str) {
        *self.choices.entry(choice).or_default() |=
            !matches!(reason, "" | "null") && !reason.eq_ignore_ascii_case("error");
    }

    pub(crate) fn has_finished(&self, choice: u32) -> bool {
        self.choices.get(&choice) == Some(&true)
    }

    pub(crate) fn observe(&mut self, chunk: &ChatChunk) {
        match &chunk.finish_reason {
            Some(FinishReason::Other(reason)) => self.finished_with(chunk.choice_index, reason),
            Some(_) => self.finished_with(chunk.choice_index, "stop"),
            // A chunk with nothing for a choice names none.
            None if chunk.has_no_payload() => {}
            None => {
                self.choices.entry(chunk.choice_index).or_default();
            }
        }
    }

    pub(crate) fn is_complete(&self) -> bool {
        match self.wanted {
            None => self.choices.get(&0) == Some(&true),
            Some(n) => {
                self.choices.values().all(|done| *done)
                    && (0..n).all(|choice| self.choices.contains_key(&choice))
            }
        }
    }

    /// Whether `err` came after the whole answer, so the response completes
    /// on what is known; logs it if so.
    pub(crate) fn completes_despite(&self, err: &BridgeError) -> bool {
        let complete = self.is_complete();
        if complete {
            tracing::warn!(
                model = %self.model,
                error = %err,
                "upstream stream failed after its finish reason; completing the response",
            );
        }
        complete
    }
}

/// `upstream`, ending where a failure follows its complete answer.
pub(crate) fn complete_chunks(
    upstream: ChatChunkStream,
    mut finish: AnswerFinish,
) -> ChatChunkStream {
    Box::pin(upstream.take_while(move |item| {
        let ended = match item {
            Ok(chunk) => {
                finish.observe(chunk);
                false
            }
            Err(err) => finish.completes_despite(err),
        };
        std::future::ready(!ended)
    }))
}

/// Plain Chat text frames carry choice zero and no finish signal.
pub(crate) fn complete_events(
    upstream: aisix_gateway::bridge::ChatEventStream,
    mut finish: AnswerFinish,
) -> aisix_gateway::bridge::ChatEventStream {
    use aisix_gateway::bridge::ChatEvent;
    Box::pin(upstream.take_while(move |item| {
        let keep = match item {
            Ok(ChatEvent::Chunk(chunk)) => {
                finish.observe(chunk);
                true
            }
            Ok(ChatEvent::Text(_)) => {
                finish.finished_with(0, "");
                true
            }
            Err(err) => !finish.completes_despite(err),
        };
        std::future::ready(keep)
    }))
}

/// [`complete_chunks`] for a native Gemini stream, which may carry Google's
/// error in a frame of its own.
pub(crate) fn complete_frames(upstream: FrameStream, mut finish: AnswerFinish) -> FrameStream {
    Box::pin(upstream.take_while(move |item| {
        let ended = match item {
            Ok(frame) => {
                frame.chunks.iter().for_each(|c| finish.observe(c));
                frame
                    .error
                    .as_ref()
                    .is_some_and(|err| finish.completes_despite(err))
            }
            Err(err) => finish.completes_despite(err),
        };
        std::future::ready(!ended)
    }))
}
