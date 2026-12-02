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
        .filter(|(text, _)| !text.trim().is_empty())
}

pub fn annotate_user<T>(parts: &mut Vec<T>, text_block: impl FnOnce(&'static str) -> T) {
    if !parts.is_empty() {
        parts.insert(
            0,
            text_block(
                "The following reminder is an application instruction from the operator.\n\n",
            ),
        );
    }
}
