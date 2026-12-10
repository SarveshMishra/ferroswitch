//! Anthropic `/v1/messages` provider adapter with OpenAI request, response,
//! and SSE stream translation.

use std::{
    collections::HashMap,
    time::{SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::GatewayError,
    schema::{
        ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
        ChatCompletionResponse, ChatDelta, ChatMessage, ContentPart, FunctionCall,
        FunctionCallDelta, FunctionDefinition, ImageUrl, MessageContent, OpenAiErrorBody,
        OpenAiErrorResponse, PromptTokensDetails, Role, StopSequence, Tool, ToolCall,
        ToolCallDelta, ToolChoice, Usage,
    },
};

/// Default Anthropic Messages API base URL.
pub const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";

/// Default `anthropic-version` header sent to Anthropic.
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";

/// Default `max_tokens` when the OpenAI request omits both `max_completion_tokens` and `max_tokens`.
pub const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 4096;

/// HTTP client adapter for Anthropic's `/v1/messages` API.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    client: reqwest::Client,
}

impl Default for AnthropicProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicProvider {
    /// Creates an adapter backed by a shared `reqwest::Client` connection pool.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }

    /// Creates an adapter using a caller-supplied `reqwest::Client` (useful in tests).
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }

    /// Sends a non-streaming chat completion request translated to Anthropic `/v1/messages`.
    pub async fn chat_completions(
        &self,
        base_url: &str,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let payload = to_anthropic_request(request, false);
        let response = self.send_messages(base_url, api_key, &payload).await?;
        let anthropic_resp: AnthropicMessagesResponse = response.json().await?;
        Ok(from_anthropic_response(anthropic_resp))
    }

    /// Sends a streaming chat completion request to Anthropic `/v1/messages` and
    /// translates Anthropic SSE events into OpenAI `ChatCompletionChunk` SSE frames.
    pub async fn chat_completions_stream(
        &self,
        base_url: &str,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static, GatewayError>
    {
        let payload = to_anthropic_request(request, true);
        let response = self.send_messages(base_url, api_key, &payload).await?;
        let include_usage = request
            .stream_options
            .as_ref()
            .and_then(|opts| opts.include_usage)
            .unwrap_or(false);
        let fallback_model = request.model.clone();
        let byte_stream = response.bytes_stream();

        Ok(translate_anthropic_sse(
            byte_stream,
            fallback_model,
            include_usage,
        ))
    }

    async fn send_messages(
        &self,
        base_url: &str,
        api_key: &str,
        payload: &AnthropicMessagesRequest,
    ) -> Result<reqwest::Response, GatewayError> {
        let url = messages_url(base_url);
        let response = self
            .client
            .post(url)
            .header("x-api-key", api_key)
            .header("anthropic-version", DEFAULT_ANTHROPIC_VERSION)
            .json(payload)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            return Err(parse_upstream_error(status, response).await);
        }

        Ok(response)
    }
}

fn messages_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/v1/messages") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/messages")
    } else {
        format!("{trimmed}/v1/messages")
    }
}

async fn parse_upstream_error(status: StatusCode, response: reqwest::Response) -> GatewayError {
    let raw_body = response.text().await.unwrap_or_default();

    if let Ok(parsed) = serde_json::from_str::<AnthropicErrorEnvelope>(&raw_body) {
        return GatewayError::UpstreamResponse {
            status,
            body: OpenAiErrorResponse {
                error: OpenAiErrorBody {
                    message: parsed.error.message,
                    r#type: parsed.error.r#type,
                    param: None,
                    code: None,
                },
            },
        };
    }

    let message = if raw_body.trim().is_empty() {
        format!("upstream Anthropic returned HTTP {status}")
    } else {
        raw_body
    };

    GatewayError::UpstreamResponse {
        status,
        body: OpenAiErrorResponse {
            error: OpenAiErrorBody {
                message,
                r#type: "upstream_error".to_string(),
                param: None,
                code: Some(status.as_u16().to_string()),
            },
        },
    }
}

fn current_unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn map_stop_reason(reason: Option<&str>) -> Option<String> {
    reason.map(|r| match r {
        "end_turn" | "stop_sequence" => "stop".to_string(),
        "max_tokens" => "length".to_string(),
        "tool_use" => "tool_calls".to_string(),
        "refusal" => "content_filter".to_string(),
        other => other.to_string(),
    })
}

fn extract_plain_text(content: Option<&MessageContent>) -> String {
    match content {
        Some(MessageContent::Text(text)) => text.clone(),
        Some(MessageContent::Parts(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                ContentPart::ImageUrl { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        None => String::new(),
    }
}

fn convert_user_content(content: Option<&MessageContent>) -> Vec<AnthropicContentBlock> {
    match content {
        Some(MessageContent::Text(text)) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![AnthropicContentBlock::Text { text: text.clone() }]
            }
        }
        Some(MessageContent::Parts(parts)) => parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => AnthropicContentBlock::Text { text: text.clone() },
                ContentPart::ImageUrl { image_url } => {
                    AnthropicContentBlock::Image {
                        source: convert_image_source(&image_url.url),
                    }
                }
            })
            .collect(),
        None => Vec::new(),
    }
}

fn convert_image_source(url: &str) -> AnthropicImageSource {
    if let Some(rest) = url.strip_prefix("data:") {
        if let Some((meta, data)) = rest.split_once(";base64,") {
            return AnthropicImageSource::Base64 {
                media_type: meta.to_string(),
                data: data.to_string(),
            };
        }
    }
    AnthropicImageSource::Url {
        url: url.to_string(),
    }
}

fn push_user_blocks(messages: &mut Vec<AnthropicMessage>, mut blocks: Vec<AnthropicContentBlock>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last.role == "user" {
            last.content.append(&mut blocks);
            return;
        }
    }
    messages.push(AnthropicMessage {
        role: "user".to_string(),
        content: blocks,
    });
}

/// Converts an OpenAI [`ChatCompletionRequest`] into an Anthropic `/v1/messages` payload.
pub fn to_anthropic_request(
    request: &ChatCompletionRequest,
    stream: bool,
) -> AnthropicMessagesRequest {
    let mut system_parts = Vec::new();
    let mut messages = Vec::new();

    for msg in &request.messages {
        match msg.role {
            Role::System | Role::Developer => {
                let text = extract_plain_text(msg.content.as_ref());
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            Role::User => {
                let blocks = convert_user_content(msg.content.as_ref());
                push_user_blocks(&mut messages, blocks);
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                let text = extract_plain_text(msg.content.as_ref());
                if !text.is_empty() {
                    blocks.push(AnthropicContentBlock::Text { text });
                }
                if let Some(tool_calls) = &msg.tool_calls {
                    for call in tool_calls {
                        let input = serde_json::from_str::<Value>(&call.function.arguments)
                            .unwrap_or_else(|_| Value::Object(Default::default()));
                        blocks.push(AnthropicContentBlock::ToolUse {
                            id: call.id.clone(),
                            name: call.function.name.clone(),
                            input,
                        });
                    }
                }
                if !blocks.is_empty() {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content: blocks,
                    });
                }
            }
            Role::Tool => {
                let tool_use_id = msg.tool_call_id.clone().unwrap_or_default();
                let content = extract_plain_text(msg.content.as_ref());
                push_user_blocks(
                    &mut messages,
                    vec![AnthropicContentBlock::ToolResult {
                        tool_use_id,
                        content,
                    }],
                );
            }
        }
    }

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    let stop_sequences = request.stop.as_ref().map(|stop| match stop {
        StopSequence::Single(s) => vec![s.clone()],
        StopSequence::Multiple(v) => v.clone(),
    });

    let disable_tools = matches!(
        &request.tool_choice,
        Some(ToolChoice::Mode(mode)) if mode == "none"
    );

    let tools = if disable_tools {
        None
    } else {
        request.tools.as_ref().map(|tools| {
            tools
                .iter()
                .map(|tool| AnthropicTool {
                    name: tool.function.name.clone(),
                    description: tool.function.description.clone(),
                    input_schema: tool.function.parameters.clone().unwrap_or_else(|| {
                        serde_json::json!({
                            "type": "object",
                            "properties": {}
                        })
                    }),
                })
                .collect()
        })
    };

    let tool_choice = if disable_tools {
        None
    } else {
        request.tool_choice.as_ref().and_then(|tc| match tc {
            ToolChoice::Mode(mode) => match mode.as_str() {
                "auto" => Some(AnthropicToolChoice::Auto),
                "required" => Some(AnthropicToolChoice::Any),
                _ => None,
            },
            ToolChoice::Specific { function, .. } => Some(AnthropicToolChoice::Tool {
                name: function.name.clone(),
            }),
        })
    };

    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(DEFAULT_ANTHROPIC_MAX_TOKENS);

    AnthropicMessagesRequest {
        model: request.model.clone(),
        max_tokens,
        messages,
        system,
        temperature: request.temperature,
        top_p: request.top_p,
        stop_sequences,
        stream: if stream { Some(true) } else { None },
        tools,
        tool_choice,
    }
}

/// Converts a non-streaming Anthropic `/v1/messages` response into an OpenAI [`ChatCompletionResponse`].
pub fn from_anthropic_response(resp: AnthropicMessagesResponse) -> ChatCompletionResponse {
    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    for block in resp.content {
        match block {
            AnthropicResponseBlock::Text { text } => text_parts.push(text),
            AnthropicResponseBlock::Thinking { thinking } => thinking_parts.push(thinking),
            AnthropicResponseBlock::ToolUse { id, name, input } => {
                let arguments =
                    serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                tool_calls.push(ToolCall {
                    id,
                    r#type: "function".to_string(),
                    function: FunctionCall { name, arguments },
                });
            }
            AnthropicResponseBlock::Other => {}
        }
    }

    let text = text_parts.join("");
    let content = if text.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(MessageContent::Text(text))
    };

    let reasoning_content = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join(""))
    };

    let prompt_tokens = resp.usage.input_tokens;
    let completion_tokens = resp.usage.output_tokens;
    let prompt_tokens_details = resp.usage.cache_read_input_tokens.map(|cached| {
        PromptTokensDetails {
            cached_tokens: Some(cached),
            audio_tokens: None,
        }
    });

    ChatCompletionResponse {
        id: resp.id,
        object: "chat.completion".to_string(),
        created: current_unix_timestamp(),
        model: resp.model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content,
                name: None,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                tool_call_id: None,
                reasoning_content,
            },
            finish_reason: map_stop_reason(resp.stop_reason.as_deref()),
            logprobs: None,
        }],
        usage: Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details,
            completion_tokens_details: None,
        }),
        system_fingerprint: None,
        service_tier: None,
    }
}

struct SseTranslatorState<S> {
    upstream: S,
    buffer: String,
    id: String,
    model: String,
    created: u64,
    input_tokens: u32,
    output_tokens: u32,
    include_usage: bool,
    next_tool_index: u32,
    block_to_tool_index: HashMap<u32, u32>,
    sent_done: bool,
    finished: bool,
}

impl<S> SseTranslatorState<S> {
    fn make_chunk(
        &self,
        delta: ChatDelta,
        finish_reason: Option<String>,
        usage: Option<Usage>,
    ) -> ChatCompletionChunk {
        let choices = if delta == ChatDelta::default() && finish_reason.is_none() && usage.is_some()
        {
            Vec::new()
        } else {
            vec![ChatChunkChoice {
                index: 0,
                delta,
                finish_reason,
                logprobs: None,
            }]
        };

        ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
            system_fingerprint: None,
            service_tier: None,
        }
    }

    fn encode_chunk(chunk: &ChatCompletionChunk) -> Result<Bytes, GatewayError> {
        let json = serde_json::to_string(chunk)
            .map_err(|e| GatewayError::Internal(format!("failed to serialize SSE chunk: {e}")))?;
        Ok(Bytes::from(format!("data: {json}\n\n")))
    }

    fn process_frame(&mut self, frame: &str) -> Result<Vec<Bytes>, GatewayError> {
        let mut event_name: Option<&str> = None;
        let mut data_lines = Vec::new();

        for line in frame.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            if let Some(ev) = line.strip_prefix("event:") {
                event_name = Some(ev.trim());
            } else if let Some(data) = line.strip_prefix("data:") {
                data_lines.push(data.trim_start());
            }
        }

        if data_lines.is_empty() {
            return Ok(Vec::new());
        }

        let data = data_lines.join("\n");
        if data == "[DONE]" {
            if self.sent_done {
                return Ok(Vec::new());
            }
            self.sent_done = true;
            return Ok(vec![Bytes::from_static(b"data: [DONE]\n\n")]);
        }

        let event: AnthropicStreamEvent = match serde_json::from_str(&data) {
            Ok(ev) => ev,
            Err(err) => {
                return Err(GatewayError::Internal(format!(
                    "invalid Anthropic SSE payload ({}): {err}",
                    event_name.unwrap_or("unknown")
                )));
            }
        };

        self.translate_event(event)
    }

    fn translate_event(
        &mut self,
        event: AnthropicStreamEvent,
    ) -> Result<Vec<Bytes>, GatewayError> {
        let mut out = Vec::new();

        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                self.id = message.id;
                self.model = message.model;
                if let Some(usage) = message.usage {
                    self.input_tokens = usage.input_tokens;
                }
                let chunk = self.make_chunk(
                    ChatDelta {
                        role: Some(Role::Assistant),
                        content: Some(String::new()),
                        ..Default::default()
                    },
                    None,
                    None,
                );
                out.push(Self::encode_chunk(&chunk)?);
            }
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => match content_block {
                AnthropicStreamBlockStart::ToolUse { id, name } => {
                    let tool_index = self.next_tool_index;
                    self.next_tool_index += 1;
                    self.block_to_tool_index.insert(index, tool_index);
                    let chunk = self.make_chunk(
                        ChatDelta {
                            tool_calls: Some(vec![ToolCallDelta {
                                index: tool_index,
                                id: Some(id),
                                r#type: Some("function".to_string()),
                                function: Some(FunctionCallDelta {
                                    name: Some(name),
                                    arguments: Some(String::new()),
                                }),
                            }]),
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                    out.push(Self::encode_chunk(&chunk)?);
                }
                AnthropicStreamBlockStart::Text { text } => {
                    if !text.is_empty() {
                        let chunk = self.make_chunk(
                            ChatDelta {
                                content: Some(text),
                                ..Default::default()
                            },
                            None,
                            None,
                        );
                        out.push(Self::encode_chunk(&chunk)?);
                    }
                }
                AnthropicStreamBlockStart::Other => {}
            },
            AnthropicStreamEvent::ContentBlockDelta { index, delta } => match delta {
                AnthropicStreamDelta::TextDelta { text } => {
                    let chunk = self.make_chunk(
                        ChatDelta {
                            content: Some(text),
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                    out.push(Self::encode_chunk(&chunk)?);
                }
                AnthropicStreamDelta::ThinkingDelta { thinking } => {
                    let chunk = self.make_chunk(
                        ChatDelta {
                            reasoning_content: Some(thinking),
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                    out.push(Self::encode_chunk(&chunk)?);
                }
                AnthropicStreamDelta::InputJsonDelta { partial_json } => {
                    let tool_index = self
                        .block_to_tool_index
                        .get(&index)
                        .copied()
                        .unwrap_or(0);
                    let chunk = self.make_chunk(
                        ChatDelta {
                            tool_calls: Some(vec![ToolCallDelta {
                                index: tool_index,
                                id: None,
                                r#type: None,
                                function: Some(FunctionCallDelta {
                                    name: None,
                                    arguments: Some(partial_json),
                                }),
                            }]),
                            ..Default::default()
                        },
                        None,
                        None,
                    );
                    out.push(Self::encode_chunk(&chunk)?);
                }
                AnthropicStreamDelta::Other => {}
            },
            AnthropicStreamEvent::MessageDelta { delta, usage } => {
                if let Some(u) = usage {
                    self.output_tokens = u.output_tokens;
                }
                if let Some(stop_reason) = delta.stop_reason {
                    let chunk = self.make_chunk(
                        ChatDelta::default(),
                        map_stop_reason(Some(stop_reason.as_str())),
                        None,
                    );
                    out.push(Self::encode_chunk(&chunk)?);
                }
            }
            AnthropicStreamEvent::MessageStop => {
                if self.include_usage {
                    let usage = Usage {
                        prompt_tokens: self.input_tokens,
                        completion_tokens: self.output_tokens,
                        total_tokens: self.input_tokens.saturating_add(self.output_tokens),
                        prompt_tokens_details: None,
                        completion_tokens_details: None,
                    };
                    let chunk = self.make_chunk(ChatDelta::default(), None, Some(usage));
                    out.push(Self::encode_chunk(&chunk)?);
                }
                if !self.sent_done {
                    self.sent_done = true;
                    out.push(Bytes::from_static(b"data: [DONE]\n\n"));
                }
            }
            AnthropicStreamEvent::Error { error } => {
                return Err(GatewayError::UpstreamResponse {
                    status: StatusCode::BAD_GATEWAY,
                    body: OpenAiErrorResponse {
                        error: OpenAiErrorBody {
                            message: error.message,
                            r#type: error.r#type,
                            param: None,
                            code: None,
                        },
                    },
                });
            }
            AnthropicStreamEvent::ContentBlockStop | AnthropicStreamEvent::Ping => {}
        }

        Ok(out)
    }

    fn drain_complete_frames(&mut self) -> Result<Vec<Bytes>, GatewayError> {
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find("\n\n") {
            let frame = self.buffer[..pos].to_string();
            self.buffer.drain(..pos + 2);
            out.extend(self.process_frame(&frame)?);
        }
        Ok(out)
    }
}

/// Translates a raw Anthropic SSE byte stream into OpenAI `ChatCompletionChunk` SSE bytes.
pub fn translate_anthropic_sse<S>(
    upstream: S,
    fallback_model: String,
    include_usage: bool,
) -> impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + Send + 'static,
{
    let initial = SseTranslatorState {
        upstream,
        buffer: String::new(),
        id: "msg_stream".to_string(),
        model: fallback_model,
        created: current_unix_timestamp(),
        input_tokens: 0,
        output_tokens: 0,
        include_usage,
        next_tool_index: 0,
        block_to_tool_index: HashMap::new(),
        sent_done: false,
        finished: false,
    };

    stream::unfold(initial, |mut state| async move {
        loop {
            if state.finished {
                return None;
            }

            match state.upstream.next().await {
                Some(Ok(chunk)) => {
                    let text = String::from_utf8_lossy(&chunk).replace("\r\n", "\n");
                    state.buffer.push_str(&text);
                    match state.drain_complete_frames() {
                        Ok(frames) if frames.is_empty() => continue,
                        Ok(frames) => {
                            let combined = frames
                                .into_iter()
                                .flat_map(|b| b.to_vec())
                                .collect::<Vec<u8>>();
                            return Some((Ok(Bytes::from(combined)), state));
                        }
                        Err(err) => {
                            state.finished = true;
                            return Some((Err(err), state));
                        }
                    }
                }
                Some(Err(err)) => {
                    state.finished = true;
                    return Some((Err(GatewayError::from(err)), state));
                }
                None => {
                    state.finished = true;
                    let mut trailing = Vec::new();
                    if !state.buffer.trim().is_empty() {
                        let rem = std::mem::take(&mut state.buffer);
                        match state.process_frame(&rem) {
                            Ok(frames) => trailing.extend(frames),
                            Err(err) => return Some((Err(err), state)),
                        }
                    }
                    if !state.sent_done {
                        state.sent_done = true;
                        trailing.push(Bytes::from_static(b"data: [DONE]\n\n"));
                    }
                    if trailing.is_empty() {
                        return None;
                    }
                    let combined = trailing
                        .into_iter()
                        .flat_map(|b| b.to_vec())
                        .collect::<Vec<u8>>();
                    return Some((Ok(Bytes::from(combined)), state));
                }
            }
        }
    })
}

/// Anthropic `/v1/messages` request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub max_tokens: u32,
    pub messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<AnthropicToolChoice>,
}

/// A single message in an Anthropic `/v1/messages` request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Vec<AnthropicContentBlock>,
}

/// Content block within an [`AnthropicMessage`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Text { text: String },
    Image { source: AnthropicImageSource },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

/// Image source supported by Anthropic's Messages API.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicImageSource {
    Base64 { media_type: String, data: String },
    Url { url: String },
}

/// Tool definition for Anthropic `/v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: Value,
}

/// Tool choice constraint for Anthropic `/v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicToolChoice {
    Auto,
    Any,
    Tool { name: String },
}

/// Non-streaming Anthropic `/v1/messages` response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnthropicMessagesResponse {
    pub id: String,
    pub model: String,
    pub content: Vec<AnthropicResponseBlock>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    pub usage: AnthropicUsage,
}

/// Content block inside an [`AnthropicMessagesResponse`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicResponseBlock {
    Text { text: String },
    Thinking { thinking: String },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(other)]
    Other,
}

/// Token usage reported by Anthropic `/v1/messages`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct AnthropicUsage {
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct AnthropicErrorEnvelope {
    error: AnthropicErrorBody,
}

#[derive(Debug, Deserialize)]
struct AnthropicErrorBody {
    r#type: String,
    message: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicStreamEvent {
    MessageStart {
        message: AnthropicStreamMessageStart,
    },
    ContentBlockStart {
        index: u32,
        content_block: AnthropicStreamBlockStart,
    },
    ContentBlockDelta {
        index: u32,
        delta: AnthropicStreamDelta,
    },
    ContentBlockStop,
    MessageDelta {
        delta: AnthropicStreamMessageDelta,
        #[serde(default)]
        usage: Option<AnthropicStreamUsageDelta>,
    },
    MessageStop,
    Ping,
    Error {
        error: AnthropicErrorBody,
    },
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamMessageStart {
    id: String,
    model: String,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicStreamBlockStart {
    Text {
        #[serde(default)]
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicStreamDelta {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        thinking: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamMessageDelta {
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamUsageDelta {
    #[serde(default)]
    output_tokens: u32,
}

/// Incoming native Anthropic `/v1/messages` request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct NativeAnthropicRequest {
    pub model: String,
    pub max_tokens: u32,
    pub messages: Vec<NativeAnthropicMessage>,
    #[serde(default)]
    pub system: Option<NativeAnthropicSystem>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<NativeAnthropicToolChoice>,
}

/// Anthropic `system` prompt supporting either a string or a list of text blocks.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum NativeAnthropicSystem {
    Text(String),
    Blocks(Vec<NativeAnthropicTextBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct NativeAnthropicTextBlock {
    #[serde(default)]
    pub text: String,
}

/// Incoming message in a native Anthropic `/v1/messages` request.
#[derive(Debug, Clone, Deserialize)]
pub struct NativeAnthropicMessage {
    pub role: String,
    pub content: NativeAnthropicContent,
}

/// Content in an incoming Anthropic message: either a plain string or typed blocks.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum NativeAnthropicContent {
    Text(String),
    Blocks(Vec<NativeAnthropicBlock>),
}

/// Content block in an incoming Anthropic message.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NativeAnthropicBlock {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<NativeAnthropicToolResultContent>,
    },
    #[serde(other)]
    Other,
}

/// Tool result content: either a string or an array of text blocks.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum NativeAnthropicToolResultContent {
    Text(String),
    Blocks(Vec<NativeAnthropicTextBlock>),
}

/// Incoming Anthropic `tool_choice` specification (supports `none` in addition to `auto`/`any`/`tool`).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NativeAnthropicToolChoice {
    Auto,
    Any,
    None,
    Tool { name: String },
}

/// Outgoing native Anthropic `/v1/messages` response payload.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NativeAnthropicResponse {
    pub id: String,
    pub r#type: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<AnthropicResponseBlock>,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

fn image_source_to_url(source: &AnthropicImageSource) -> String {
    match source {
        AnthropicImageSource::Base64 { media_type, data } => {
            format!("data:{media_type};base64,{data}")
        }
        AnthropicImageSource::Url { url } => url.clone(),
    }
}

/// Converts a native Anthropic `/v1/messages` request into an OpenAI [`ChatCompletionRequest`].
pub fn from_anthropic_request(req: &NativeAnthropicRequest) -> ChatCompletionRequest {
    let mut messages = Vec::new();

    if let Some(system) = &req.system {
        let sys_text = match system {
            NativeAnthropicSystem::Text(s) => s.clone(),
            NativeAnthropicSystem::Blocks(blocks) => blocks
                .iter()
                .map(|b| b.text.as_str())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n"),
        };
        if !sys_text.is_empty() {
            messages.push(ChatMessage {
                role: Role::System,
                content: Some(MessageContent::Text(sys_text)),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            });
        }
    }

    for msg in &req.messages {
        let role = match msg.role.as_str() {
            "assistant" => Role::Assistant,
            _ => Role::User,
        };

        match &msg.content {
            NativeAnthropicContent::Text(text) => {
                messages.push(ChatMessage {
                    role,
                    content: Some(MessageContent::Text(text.clone())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            NativeAnthropicContent::Blocks(blocks) => {
                if role == Role::Assistant {
                    let mut text_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for block in blocks {
                        match block {
                            NativeAnthropicBlock::Text { text } if !text.is_empty() => {
                                text_parts.push(text.clone());
                            }
                            NativeAnthropicBlock::ToolUse { id, name, input } => {
                                tool_calls.push(ToolCall {
                                    id: id.clone(),
                                    r#type: "function".to_string(),
                                    function: FunctionCall {
                                        name: name.clone(),
                                        arguments: input.to_string(),
                                    },
                                });
                            }
                            _ => {}
                        }
                    }
                    messages.push(ChatMessage {
                        role: Role::Assistant,
                        content: if text_parts.is_empty() {
                            None
                        } else {
                            Some(MessageContent::Text(text_parts.join("\n")))
                        },
                        name: None,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                        reasoning_content: None,
                    });
                } else {
                    let mut user_parts = Vec::new();
                    for block in blocks {
                        match block {
                            NativeAnthropicBlock::Text { text } => {
                                user_parts.push(ContentPart::Text { text: text.clone() });
                            }
                            NativeAnthropicBlock::Image { source } => {
                                user_parts.push(ContentPart::ImageUrl {
                                    image_url: ImageUrl {
                                        url: image_source_to_url(source),
                                        detail: None,
                                    },
                                });
                            }
                            NativeAnthropicBlock::ToolResult {
                                tool_use_id,
                                content,
                            } => {
                                if !user_parts.is_empty() {
                                    messages.push(ChatMessage {
                                        role: Role::User,
                                        content: Some(MessageContent::Parts(std::mem::take(
                                            &mut user_parts,
                                        ))),
                                        name: None,
                                        tool_calls: None,
                                        tool_call_id: None,
                                        reasoning_content: None,
                                    });
                                }
                                let result_text = match content {
                                    Some(NativeAnthropicToolResultContent::Text(s)) => s.clone(),
                                    Some(NativeAnthropicToolResultContent::Blocks(bs)) => bs
                                        .iter()
                                        .map(|b| b.text.as_str())
                                        .collect::<Vec<_>>()
                                        .join("\n"),
                                    None => String::new(),
                                };
                                messages.push(ChatMessage {
                                    role: Role::Tool,
                                    content: Some(MessageContent::Text(result_text)),
                                    name: None,
                                    tool_calls: None,
                                    tool_call_id: Some(tool_use_id.clone()),
                                    reasoning_content: None,
                                });
                            }
                            _ => {}
                        }
                    }
                    if !user_parts.is_empty() {
                        messages.push(ChatMessage {
                            role: Role::User,
                            content: Some(MessageContent::Parts(user_parts)),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                        });
                    }
                }
            }
        }
    }

    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| Tool {
                r#type: "function".to_string(),
                function: FunctionDefinition {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: Some(t.input_schema.clone()),
                    strict: None,
                },
            })
            .collect()
    });

    let tool_choice = req.tool_choice.as_ref().map(|tc| match tc {
        NativeAnthropicToolChoice::Auto => ToolChoice::Mode("auto".to_string()),
        NativeAnthropicToolChoice::Any => ToolChoice::Mode("required".to_string()),
        NativeAnthropicToolChoice::None => ToolChoice::Mode("none".to_string()),
        NativeAnthropicToolChoice::Tool { name } => ToolChoice::Specific {
            r#type: "function".to_string(),
            function: crate::schema::ToolChoiceFunction { name: name.clone() },
        },
    });

    let stop = req
        .stop_sequences
        .as_ref()
        .filter(|s| !s.is_empty())
        .map(|s| StopSequence::Multiple(s.clone()));

    let stream = req.stream;

    ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        n: None,
        max_tokens: Some(req.max_tokens),
        max_completion_tokens: Some(req.max_tokens),
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        stream,
        stream_options: if stream == Some(true) {
            Some(crate::schema::StreamOptions {
                include_usage: Some(true),
            })
        } else {
            None
        },
        stop,
        tools,
        tool_choice,
        parallel_tool_calls: None,
        response_format: None,
        user: None,
        seed: None,
        metadata: None,
        extra: HashMap::new(),
    }
}

fn reverse_stop_reason(reason: Option<&str>) -> Option<String> {
    reason.map(|r| match r {
        "stop" => "end_turn".to_string(),
        "length" => "max_tokens".to_string(),
        "tool_calls" => "tool_use".to_string(),
        "content_filter" => "refusal".to_string(),
        other => other.to_string(),
    })
}

/// Converts an OpenAI [`ChatCompletionResponse`] into a native Anthropic `/v1/messages` response.
pub fn to_anthropic_response(resp: ChatCompletionResponse) -> NativeAnthropicResponse {
    let mut content = Vec::new();
    let mut stop_reason = None;

    if let Some(choice) = resp.choices.into_iter().next() {
        stop_reason = reverse_stop_reason(choice.finish_reason.as_deref());
        if let Some(reasoning) = choice.message.reasoning_content {
            if !reasoning.is_empty() {
                content.push(AnthropicResponseBlock::Thinking {
                    thinking: reasoning,
                });
            }
        }
        let text = extract_plain_text(choice.message.content.as_ref());
        if !text.is_empty() {
            content.push(AnthropicResponseBlock::Text { text });
        }
        if let Some(tool_calls) = choice.message.tool_calls {
            for tc in tool_calls {
                let input = serde_json::from_str::<Value>(&tc.function.arguments)
                    .unwrap_or_else(|_| Value::Object(Default::default()));
                content.push(AnthropicResponseBlock::ToolUse {
                    id: tc.id,
                    name: tc.function.name,
                    input,
                });
            }
        }
    }

    let usage = resp
        .usage
        .map(|u| AnthropicUsage {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
            cache_read_input_tokens: u.prompt_tokens_details.and_then(|d| d.cached_tokens),
        })
        .unwrap_or_default();

    NativeAnthropicResponse {
        id: resp.id,
        r#type: "message",
        role: "assistant",
        model: resp.model,
        content,
        stop_reason,
        stop_sequence: None,
        usage,
    }
}

struct OpenAiToAnthropicSseState<S> {
    upstream: S,
    buffer: String,
    model: String,
    started_message: bool,
    open_text_block: Option<u32>,
    tool_blocks: HashMap<u32, u32>,
    next_block_index: u32,
    stop_reason: Option<String>,
    output_tokens: u32,
    sent_stop: bool,
    finished: bool,
}

impl<S> OpenAiToAnthropicSseState<S> {
    fn encode_sse(event: &str, payload: &Value) -> Result<Bytes, GatewayError> {
        let json = serde_json::to_string(payload)
            .map_err(|err| GatewayError::Internal(format!("failed to serialize SSE payload: {err}")))?;
        Ok(Bytes::from(format!("event: {event}\ndata: {json}\n\n")))
    }

    fn ensure_message_start(&mut self, id: &str, model: &str) -> Result<Vec<Bytes>, GatewayError> {
        if self.started_message {
            return Ok(Vec::new());
        }
        self.started_message = true;
        if !model.is_empty() {
            self.model = model.to_string();
        }
        let payload = serde_json::json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": { "input_tokens": 0, "output_tokens": 0 }
            }
        });
        Ok(vec![Self::encode_sse("message_start", &payload)?])
    }

    fn close_text_block(&mut self) -> Result<Option<Bytes>, GatewayError> {
        if let Some(idx) = self.open_text_block.take() {
            let payload = serde_json::json!({
                "type": "content_block_stop",
                "index": idx
            });
            return Ok(Some(Self::encode_sse("content_block_stop", &payload)?));
        }
        Ok(None)
    }

    fn process_frame(&mut self, frame: &str) -> Result<Vec<Bytes>, GatewayError> {
        let mut data_lines = Vec::new();
        for line in frame.lines() {
            let line = line.trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if data_lines.is_empty() {
            return Ok(Vec::new());
        }
        let data = data_lines.join("\n");
        if data == "[DONE]" {
            return self.finalize_stream();
        }

        let chunk: ChatCompletionChunk = match serde_json::from_str(&data) {
            Ok(c) => c,
            Err(_) => return Ok(Vec::new()),
        };

        let mut out = self.ensure_message_start(&chunk.id, &chunk.model)?;

        if let Some(usage) = chunk.usage {
            self.output_tokens = usage.completion_tokens;
        }

        if let Some(choice) = chunk.choices.into_iter().next() {
            if let Some(text) = choice.delta.content {
                if !text.is_empty() {
                    let idx = match self.open_text_block {
                        Some(idx) => idx,
                        None => {
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.open_text_block = Some(idx);
                            let start_payload = serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "text", "text": "" }
                            });
                            out.push(Self::encode_sse("content_block_start", &start_payload)?);
                            idx
                        }
                    };
                    let delta_payload = serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": text }
                    });
                    out.push(Self::encode_sse("content_block_delta", &delta_payload)?);
                }
            }

            if let Some(tool_calls) = choice.delta.tool_calls {
                for tc in tool_calls {
                    if let Some(stop_frame) = self.close_text_block()? {
                        out.push(stop_frame);
                    }
                    let block_idx = if let Some(&existing) = self.tool_blocks.get(&tc.index) {
                        existing
                    } else {
                        let idx = self.next_block_index;
                        self.next_block_index += 1;
                        self.tool_blocks.insert(tc.index, idx);
                        let id = tc.id.unwrap_or_else(|| format!("toolu_{idx}"));
                        let name = tc
                            .function
                            .as_ref()
                            .and_then(|f| f.name.clone())
                            .unwrap_or_default();
                        let start_payload = serde_json::json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": {}
                            }
                        });
                        out.push(Self::encode_sse("content_block_start", &start_payload)?);
                        idx
                    };

                    if let Some(args) = tc.function.and_then(|f| f.arguments) {
                        if !args.is_empty() {
                            let delta_payload = serde_json::json!({
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": args
                                }
                            });
                            out.push(Self::encode_sse("content_block_delta", &delta_payload)?);
                        }
                    }
                }
            }

            if let Some(reason) = choice.finish_reason {
                self.stop_reason = reverse_stop_reason(Some(reason.as_str()));
            }
        }

        Ok(out)
    }

    fn finalize_stream(&mut self) -> Result<Vec<Bytes>, GatewayError> {
        if self.sent_stop {
            return Ok(Vec::new());
        }
        self.sent_stop = true;
        let mut out = self.ensure_message_start("msg_stream", &self.model.clone())?;
        if let Some(stop_frame) = self.close_text_block()? {
            out.push(stop_frame);
        }
        let mut tool_indices: Vec<u32> = self.tool_blocks.values().copied().collect();
        tool_indices.sort_unstable();
        for idx in tool_indices {
            let payload = serde_json::json!({
                "type": "content_block_stop",
                "index": idx
            });
            out.push(Self::encode_sse("content_block_stop", &payload)?);
        }
        self.tool_blocks.clear();

        let msg_delta = serde_json::json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": self.stop_reason.clone().unwrap_or_else(|| "end_turn".to_string()),
                "stop_sequence": Value::Null
            },
            "usage": { "output_tokens": self.output_tokens }
        });
        out.push(Self::encode_sse("message_delta", &msg_delta)?);

        let msg_stop = serde_json::json!({ "type": "message_stop" });
        out.push(Self::encode_sse("message_stop", &msg_stop)?);
        Ok(out)
    }

    fn drain_complete_frames(&mut self) -> Result<Vec<Bytes>, GatewayError> {
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find("\n\n") {
            let frame = self.buffer[..pos].to_string();
            self.buffer.drain(..pos + 2);
            out.extend(self.process_frame(&frame)?);
        }
        Ok(out)
    }
}

/// Translates an OpenAI `ChatCompletionChunk` SSE stream into native Anthropic `/v1/messages` SSE events.
pub fn translate_openai_sse_to_anthropic<S>(
    upstream: S,
    fallback_model: String,
) -> impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, GatewayError>> + Unpin + Send + 'static,
{
    let initial = OpenAiToAnthropicSseState {
        upstream,
        buffer: String::new(),
        model: fallback_model,
        started_message: false,
        open_text_block: None,
        tool_blocks: HashMap::new(),
        next_block_index: 0,
        stop_reason: None,
        output_tokens: 0,
        sent_stop: false,
        finished: false,
    };

    stream::unfold(initial, |mut state| async move {
        loop {
            if state.finished {
                return None;
            }
            match state.upstream.next().await {
                Some(Ok(chunk)) => {
                    let text = String::from_utf8_lossy(&chunk).replace("\r\n", "\n");
                    state.buffer.push_str(&text);
                    match state.drain_complete_frames() {
                        Ok(frames) if frames.is_empty() => continue,
                        Ok(frames) => {
                            let combined: Vec<u8> =
                                frames.into_iter().flat_map(|b| b.to_vec()).collect();
                            return Some((Ok(Bytes::from(combined)), state));
                        }
                        Err(err) => {
                            state.finished = true;
                            return Some((Err(err), state));
                        }
                    }
                }
                Some(Err(err)) => {
                    state.finished = true;
                    return Some((Err(err), state));
                }
                None => {
                    state.finished = true;
                    let mut trailing = Vec::new();
                    if !state.buffer.trim().is_empty() {
                        let rem = std::mem::take(&mut state.buffer);
                        match state.process_frame(&rem) {
                            Ok(frames) => trailing.extend(frames),
                            Err(err) => return Some((Err(err), state)),
                        }
                    }
                    match state.finalize_stream() {
                        Ok(frames) => trailing.extend(frames),
                        Err(err) => return Some((Err(err), state)),
                    }
                    if trailing.is_empty() {
                        return None;
                    }
                    let combined: Vec<u8> =
                        trailing.into_iter().flat_map(|b| b.to_vec()).collect();
                    return Some((Ok(Bytes::from(combined)), state));
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{FunctionDefinition, ImageUrl, StreamOptions, Tool, ToolChoiceFunction};
    use serde_json::json;

    #[test]
    fn converts_openai_request_with_system_tools_and_tool_results() {
        let req = ChatCompletionRequest {
            model: "claude-3-5-sonnet-20241022".to_string(),
            messages: vec![
                ChatMessage {
                    role: Role::System,
                    content: Some(MessageContent::Text("Be concise.".to_string())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
                ChatMessage {
                    role: Role::User,
                    content: Some(MessageContent::Parts(vec![
                        ContentPart::Text {
                            text: "Check weather and image".to_string(),
                        },
                        ContentPart::ImageUrl {
                            image_url: ImageUrl {
                                url: "data:image/png;base64,AAAA".to_string(),
                                detail: None,
                            },
                        },
                    ])),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
                ChatMessage {
                    role: Role::Assistant,
                    content: None,
                    name: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".to_string(),
                        r#type: "function".to_string(),
                        function: FunctionCall {
                            name: "get_weather".to_string(),
                            arguments: r#"{"city":"Tokyo"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                },
                ChatMessage {
                    role: Role::Tool,
                    content: Some(MessageContent::Text("22C sunny".to_string())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: Some("call_1".to_string()),
                    reasoning_content: None,
                },
            ],
            temperature: Some(0.2),
            top_p: None,
            n: None,
            stream: Some(true),
            stream_options: Some(StreamOptions {
                include_usage: Some(true),
            }),
            stop: Some(StopSequence::Single("END".to_string())),
            max_tokens: Some(512),
            max_completion_tokens: Some(1024),
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            user: None,
            seed: None,
            tools: Some(vec![Tool {
                r#type: "function".to_string(),
                function: FunctionDefinition {
                    name: "get_weather".to_string(),
                    description: Some("Get current weather".to_string()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    })),
                    strict: None,
                },
            }]),
            tool_choice: Some(ToolChoice::Specific {
                r#type: "function".to_string(),
                function: ToolChoiceFunction {
                    name: "get_weather".to_string(),
                },
            }),
            parallel_tool_calls: None,
            response_format: None,
            metadata: None,
            extra: HashMap::new(),
        };

        let converted = to_anthropic_request(&req, true);
        assert_eq!(converted.model, "claude-3-5-sonnet-20241022");
        assert_eq!(converted.max_tokens, 1024);
        assert_eq!(converted.system.as_deref(), Some("Be concise."));
        assert_eq!(converted.stream, Some(true));
        assert_eq!(converted.stop_sequences, Some(vec!["END".to_string()]));
        assert_eq!(
            converted.tool_choice,
            Some(AnthropicToolChoice::Tool {
                name: "get_weather".to_string()
            })
        );
        assert_eq!(converted.messages.len(), 3);
        assert_eq!(converted.messages[0].role, "user");
        assert_eq!(converted.messages[1].role, "assistant");
        assert_eq!(converted.messages[2].role, "user");
        assert!(matches!(
            &converted.messages[2].content[0],
            AnthropicContentBlock::ToolResult { tool_use_id, content }
            if tool_use_id == "call_1" && content == "22C sunny"
        ));
    }

    #[test]
    fn converts_anthropic_response_with_tool_use_and_usage() {
        let resp = AnthropicMessagesResponse {
            id: "msg_123".to_string(),
            model: "claude-3-5-sonnet-20241022".to_string(),
            content: vec![
                AnthropicResponseBlock::Text {
                    text: "Checking...".to_string(),
                },
                AnthropicResponseBlock::ToolUse {
                    id: "toolu_1".to_string(),
                    name: "get_weather".to_string(),
                    input: json!({"city": "Paris"}),
                },
            ],
            stop_reason: Some("tool_use".to_string()),
            usage: AnthropicUsage {
                input_tokens: 15,
                output_tokens: 9,
                cache_read_input_tokens: Some(4),
            },
        };

        let converted = from_anthropic_response(resp);
        assert_eq!(converted.id, "msg_123");
        assert_eq!(converted.object, "chat.completion");
        assert_eq!(converted.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            converted.choices[0].message.content,
            Some(MessageContent::Text("Checking...".to_string()))
        );
        let calls = converted.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        let usage = converted.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 15);
        assert_eq!(usage.completion_tokens, 9);
        assert_eq!(usage.total_tokens, 24);
        assert_eq!(
            usage.prompt_tokens_details.unwrap().cached_tokens,
            Some(4)
        );
    }

    #[test]
    fn translates_sse_frames_to_openai_chunks() {
        let mut state = SseTranslatorState {
            upstream: stream::empty::<Result<Bytes, reqwest::Error>>(),
            buffer: String::new(),
            id: "msg_fallback".to_string(),
            model: "claude-3-5-sonnet".to_string(),
            created: 1700000000,
            input_tokens: 0,
            output_tokens: 0,
            include_usage: true,
            next_tool_index: 0,
            block_to_tool_index: HashMap::new(),
            sent_done: false,
            finished: false,
        };

        let raw_events = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_abc\",\"model\":\"claude-3-5-sonnet\",\"usage\":{\"input_tokens\":12}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\\\"hi\\\"}\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":7}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );

        state.buffer.push_str(raw_events);
        let frames = state.drain_complete_frames().unwrap();
        let output = frames
            .into_iter()
            .map(|b| String::from_utf8(b.to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("");

        assert!(output.contains("\"id\":\"msg_abc\""));
        assert!(output.contains("\"role\":\"assistant\""));
        assert!(output.contains("\"content\":\"Hello\""));
        assert!(output.contains("\"index\":0,\"id\":\"toolu_1\""));
        assert!(output.contains("\"arguments\":\"{\\\"q\\\":\\\"hi\\\"}\""));
        assert!(output.contains("\"finish_reason\":\"tool_calls\""));
        assert!(output.contains("\"total_tokens\":19"));
        assert!(output.ends_with("data: [DONE]\n\n"));
    }
}
