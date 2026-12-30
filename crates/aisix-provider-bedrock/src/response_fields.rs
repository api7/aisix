//! The parts of a Bedrock answer that only a request asking for them gets
//! back: the guardrail `trace` and `additionalModelResponseFields`. They are
//! read from the response's own JSON, so the caller gets every member
//! Bedrock sent, including any the SDK's types do not know.

use std::sync::{Arc, Mutex, PoisonError};

use aws_sdk_bedrockruntime::config::interceptors::{
    AfterDeserializationInterceptorContextRef, BeforeDeserializationInterceptorContextMut,
};
use aws_sdk_bedrockruntime::config::{ConfigBag, Intercept, RuntimeComponents};
use aws_sdk_bedrockruntime::error::BoxError;
use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use aws_smithy_types::body::SdkBody;
use bytes::BytesMut;
use http_body_util::BodyExt;
use serde_json::{Map, Value};

use crate::converse_req::NativeBlocks;

/// Collects the requested fields off one Converse or ConverseStream response.
#[derive(Debug, Clone)]
pub(crate) struct ResponseFields {
    names: Arc<[&'static str]>,
    found: Arc<Mutex<Map<String, Value>>>,
}

impl ResponseFields {
    /// `None` when the request asked for neither.
    pub(crate) fn requested(native: &NativeBlocks) -> Option<Self> {
        let mut names = Vec::new();
        if native.traces_guardrail() {
            names.push("trace");
        }
        if native
            .response_field_paths
            .as_ref()
            .is_some_and(|paths| !paths.is_empty())
        {
            names.push("additionalModelResponseFields");
        }
        (!names.is_empty()).then(|| Self {
            names: names.into(),
            found: Arc::default(),
        })
    }

    pub(crate) fn take(&self) -> Map<String, Value> {
        std::mem::take(&mut *self.found.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn read(&self, json: &[u8]) {
        let Ok(Value::Object(mut body)) = serde_json::from_slice(json) else {
            return;
        };
        let mut found = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        for name in self.names.iter() {
            if let Some(value) = body.shift_remove(*name).filter(|v| !v.is_null()) {
                found.insert((*name).to_string(), value);
            }
        }
    }

    /// `body`, with each `messageStop` and `metadata` event read as the SDK
    /// pulls it.
    fn tap(&self, body: SdkBody) -> SdkBody {
        let fields = self.clone();
        let mut decoder = MessageFrameDecoder::new();
        let mut buffered = BytesMut::new();
        SdkBody::from_body_1_x(body.map_frame(move |frame| {
            if let Some(data) = frame.data_ref() {
                buffered.extend_from_slice(data);
                while let Ok(DecodedFrame::Complete(message)) = decoder.decode_frame(&mut buffered)
                {
                    let event = message
                        .headers()
                        .iter()
                        .find(|h| h.name().as_str() == ":event-type")
                        .and_then(|h| h.value().as_string().ok());
                    if event.is_some_and(|e| matches!(e.as_str(), "messageStop" | "metadata")) {
                        fields.read(message.payload());
                    }
                }
            }
            frame
        }))
    }
}

impl Intercept for ResponseFields {
    fn name(&self) -> &'static str {
        "AisixBedrockResponseFields"
    }

    fn modify_before_deserialization(
        &self,
        context: &mut BeforeDeserializationInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let response = context.response_mut();
        let streams = response
            .headers()
            .get("content-type")
            .is_some_and(|v| v.starts_with("application/vnd.amazon.eventstream"));
        if response.status().is_success() && streams {
            let body = std::mem::replace(response.body_mut(), SdkBody::taken());
            *response.body_mut() = self.tap(body);
        }
        Ok(())
    }

    fn read_after_deserialization(
        &self,
        context: &AfterDeserializationInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let response = context.response();
        if let Some(bytes) = response
            .body()
            .bytes()
            .filter(|_| response.status().is_success())
        {
            self.read(bytes);
        }
        Ok(())
    }
}
