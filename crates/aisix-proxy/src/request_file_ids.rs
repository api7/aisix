//! Files API ids inside a model request.
//!
//! `/v1/files` hands out ids sealed for the uploading key ([`crate::job_ids`]),
//! which no upstream knows. Where a chat or Responses request references an
//! uploaded file, the sealed id is checked against the caller and replaced
//! with the provider's own before anything else reads the request, so every
//! attempt sends an id the provider can resolve. Only an id the gateway
//! issued is touched; whether the target's account holds the file is the
//! upstream's to answer.

use aisix_gateway::ChatFormat;
use serde_json::Value;

use crate::error::ProxyError;
use crate::job_ids::IdOpener;

/// `messages[].content[].file.file_id` of a chat request.
pub(crate) fn open_chat(req: &mut ChatFormat, ids: &IdOpener<'_>) -> Result<(), ProxyError> {
    for part in req
        .messages
        .iter_mut()
        .filter_map(|m| m.content_blocks.as_mut())
        .flatten()
    {
        open_chat_part(part, ids)?;
    }
    Ok(())
}

/// [`open_chat`] for a request body in its wire form.
pub(crate) fn open_chat_body(body: &mut Value, ids: &IdOpener<'_>) -> Result<(), ProxyError> {
    let messages = body.get_mut("messages").and_then(Value::as_array_mut);
    for part in messages
        .into_iter()
        .flatten()
        .filter_map(|m| m.get_mut("content")?.as_array_mut())
        .flatten()
    {
        open_chat_part(part, ids)?;
    }
    Ok(())
}

fn open_chat_part(part: &mut Value, ids: &IdOpener<'_>) -> Result<(), ProxyError> {
    match part.pointer_mut("/file/file_id") {
        Some(id) => ids.open_file_id(id),
        None => Ok(()),
    }
}

/// The file references of a Responses request: the file and image items at
/// any depth of `input` (a message's content, a tool call's output), and the
/// files a tool is given.
pub(crate) fn open_responses(body: &mut Value, ids: &IdOpener<'_>) -> Result<(), ProxyError> {
    if let Some(input) = body.get_mut("input") {
        open_items(input, ids)?;
    }
    let tools = body.get_mut("tools").and_then(Value::as_array_mut);
    for tool in tools.into_iter().flatten() {
        if let Some(Value::Array(files)) = tool.pointer_mut("/container/file_ids") {
            for id in files {
                ids.open_file_id(id)?;
            }
        }
        if let Some(id) = tool.pointer_mut("/input_image_mask/file_id") {
            ids.open_file_id(id)?;
        }
    }
    Ok(())
}

fn open_items(value: &mut Value, ids: &IdOpener<'_>) -> Result<(), ProxyError> {
    match value {
        Value::Array(items) => items.iter_mut().try_for_each(|v| open_items(v, ids)),
        Value::Object(map) => {
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("input_file" | "input_image" | "computer_screenshot")
            ) {
                if let Some(id) = map.get_mut("file_id") {
                    ids.open_file_id(id)?;
                }
            }
            map.values_mut().try_for_each(|v| open_items(v, ids))
        }
        _ => Ok(()),
    }
}
