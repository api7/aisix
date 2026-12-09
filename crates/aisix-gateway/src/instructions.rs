//! Placement shared by request translators for system and developer turns.

use std::collections::VecDeque;

use serde_json::Value;

use crate::{ChatMessage, Role};

pub fn split_leading(messages: &[ChatMessage]) -> (&[ChatMessage], &[ChatMessage]) {
    let end = messages
        .iter()
        .position(|message| !message.role.is_instruction())
        .unwrap_or(messages.len());
    messages.split_at(end)
}

/// Keep each group of tool results together before emitting its reminders.
/// The indices still refer to the original input for validation errors.
pub fn tool_results_first<'a>(
    messages: impl Iterator<Item = (usize, &'a ChatMessage)>,
) -> impl Iterator<Item = (usize, &'a ChatMessage)> {
    let mut messages = messages.peekable();
    let mut reminders = VecDeque::new();
    std::iter::from_fn(move || loop {
        if !reminders.is_empty()
            && messages.peek().is_none_or(|(_, next)| {
                !next.role.is_instruction() && !matches!(next.role, Role::Tool | Role::Function)
            })
        {
            return reminders.pop_front();
        }
        let (index, message) = messages.next()?;
        if message.role.is_instruction() {
            reminders.push_back((index, message));
        } else {
            return Some((index, message));
        }
    })
}

/// Text and its original block, if any, for protocols that transmit block metadata.
pub fn text_parts(message: &ChatMessage) -> impl Iterator<Item = (&str, Option<&Value>)> {
    let plain = message
        .content
        .as_deref()
        .filter(|_| message.content_blocks.is_none())
        .map(|text| (text, None));
    let blocks = message.content_blocks.iter().flatten().filter_map(|block| {
        if block["type"] != "text" {
            return None;
        }
        Some((block["text"].as_str()?, Some(block)))
    });
    plain
        .into_iter()
        .chain(blocks)
        .filter(|(text, _)| !text.is_empty())
}

pub const USER_ANNOTATION: &str =
    "The following reminder is an application instruction from the operator.\n\n";

pub fn annotate_user<T>(parts: &mut Vec<T>, text_block: impl FnOnce(&'static str) -> T) {
    if !parts.is_empty() {
        parts.insert(0, text_block(USER_ANNOTATION));
    }
}

/// The hint is operator-facing. Keep the upstream message and envelope for the caller.
pub fn with_system_placement_hint(
    mut error: crate::BridgeError,
    has_mid_instruction: bool,
    model: &aisix_core::Model,
) -> crate::BridgeError {
    if let (
        true,
        crate::BridgeError::UpstreamStatus {
            status: 400,
            message,
            diagnostic,
            ..
        },
    ) = (has_mid_instruction, &mut error)
    {
        if diagnostic.is_none() && is_system_placement_error(message) {
            *diagnostic = Some(format!(
                "upstream returned HTTP 400: {message} (Set mid_conversation_system to as_user in Advanced settings for the target model {:?}.)",
                model.display_name,
            ));
        }
    }
    error
}

fn is_system_placement_error(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    if message.contains("system role is only allowed in the first message")
        || message.contains("developer role is only allowed in the first message")
        || message.contains("role 'system' is not supported")
        || message.contains("unexpected role \"system\"")
    {
        return true;
    }
    ["system message", "developer message"]
        .into_iter()
        .any(|role| {
            message.match_indices(role).any(|(start, _)| {
                let suffix = &message[start + role.len()..];
                let suffix = suffix.strip_prefix('s').unwrap_or(suffix);
                [
                    " must be at the beginning",
                    " must be at the start",
                    " must be the first message",
                    " must appear at the beginning",
                    " is only allowed at the beginning",
                    " are only allowed at the beginning",
                    " is not allowed in the middle",
                    " are not allowed in the middle",
                ]
                .into_iter()
                .any(|rule| suffix.starts_with(rule))
            })
        })
}
