//! Google Gemini `generateContent` provider adapter with OpenAI request,
//! response, and SSE stream translation.

use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::GatewayError,
    schema::{
        ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
        ChatCompletionResponse, ChatDelta, ChatMessage, ContentPart, EmbeddingData,
        EmbeddingInput, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, FunctionCall,
        FunctionCallDelta, MessageContent, OpenAiErrorBody, OpenAiErrorResponse, ResponseFormat,
        Role, StopSequence, ToolCall, ToolCallDelta, ToolChoice, Usage,
    },
};

/// Default Google Gemini Generative Language API base URL.
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// HTTP client adapter for Google Gemini's `generateContent` API.
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    client: reqwest::Client,
}

impl Default for GeminiProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl GeminiProvider {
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

    /// Sends a non-streaming chat completion request translated to Gemini `generateContent`.
    pub async fn chat_completions(
        &self,
        base_url: &str,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let payload = to_gemini_request(request);
        let response = self
            .send_generate_content(base_url, api_key, &request.model, false, &payload)
            .await?;
        let gemini_resp: GeminiGenerateContentResponse = response.json().await?;
        Ok(from_gemini_response(gemini_resp, &request.model))
    }

    /// Sends a streaming chat completion request to Gemini `streamGenerateContent?alt=sse`
    /// and translates Gemini SSE events into OpenAI `ChatCompletionChunk` SSE frames.
    pub async fn chat_completions_stream(
        &self,
        base_url: &str,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static, GatewayError>
    {
        let payload = to_gemini_request(request);
        let response = self
            .send_generate_content(base_url, api_key, &request.model, true, &payload)
            .await?;

        let state = GeminiStreamState {
            upstream: Box::pin(response.bytes_stream()),
            buffer: Vec::new(),
            model: request.model.clone(),
            id: format!("chatcmpl-gemini-{}", unix_timestamp()),
            created: unix_timestamp(),
            sent_role: false,
            next_tool_index: 0,
            finished: false,
        };

        Ok(stream::unfold(state, |mut state| async move {
            loop {
                if let Some(frame) = take_sse_frame(&mut state.buffer) {
                    if let Some(bytes) = process_sse_frame(&mut state, &frame) {
                        return Some((Ok(bytes), state));
                    }
                    continue;
                }

                if state.finished {
                    return None;
                }

                match state.upstream.next().await {
                    Some(Ok(chunk)) => {
                        state.buffer.extend_from_slice(&chunk);
                    }
                    Some(Err(err)) => {
                        state.finished = true;
                        return Some((Err(GatewayError::UpstreamTransport(err)), state));
                    }
                    None => {
                        state.finished = true;
                        if !state.buffer.is_empty() {
                            let trailing = String::from_utf8_lossy(&state.buffer).into_owned();
                            state.buffer.clear();
                            if let Some(mut bytes) = process_sse_frame(&mut state, &trailing) {
                                let mut combined = bytes.to_vec();
                                combined.extend_from_slice(b"data: [DONE]\n\n");
                                bytes = Bytes::from(combined);
                                return Some((Ok(bytes), state));
                            }
                        }
                        return Some((Ok(Bytes::from_static(b"data: [DONE]\n\n")), state));
                    }
                }
            }
        }))
    }

    /// Sends an embeddings request translated to Gemini `embedContent` or `batchEmbedContents`.
    pub async fn embeddings(
        &self,
        base_url: &str,
        api_key: &str,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse, GatewayError> {
        let trimmed = base_url.trim_end_matches('/');
        let model_path = format!("models/{}", request.model);

        match &request.input {
            EmbeddingInput::String(text) => {
                let url = format!("{trimmed}/models/{}:embedContent", request.model);
                let payload = GeminiEmbedRequest {
                    model: model_path,
                    content: GeminiEmbedContent {
                        parts: vec![GeminiEmbedPart { text: text.clone() }],
                    },
                    output_dimensionality: request.dimensions,
                };
                let resp: GeminiEmbedResponse = self
                    .post_gemini_json(&url, api_key, &payload)
                    .await?
                    .json()
                    .await?;
                Ok(EmbeddingResponse {
                    object: "list".to_string(),
                    data: vec![EmbeddingData {
                        object: "embedding".to_string(),
                        index: 0,
                        embedding: serde_json::json!(resp.embedding.values),
                    }],
                    model: request.model.clone(),
                    usage: EmbeddingUsage::default(),
                })
            }
            EmbeddingInput::Array(items) => {
                if items.is_empty() {
                    return Err(GatewayError::BadRequest(
                        "embedding input array must not be empty".to_string(),
                    ));
                }
                let url = format!("{trimmed}/models/{}:batchEmbedContents", request.model);
                let payload = GeminiBatchEmbedRequest {
                    requests: items
                        .iter()
                        .map(|text| GeminiEmbedRequest {
                            model: model_path.clone(),
                            content: GeminiEmbedContent {
                                parts: vec![GeminiEmbedPart { text: text.clone() }],
                            },
                            output_dimensionality: request.dimensions,
                        })
                        .collect(),
                };
                let resp: GeminiBatchEmbedResponse = self
                    .post_gemini_json(&url, api_key, &payload)
                    .await?
                    .json()
                    .await?;
                let data = resp
                    .embeddings
                    .into_iter()
                    .enumerate()
                    .map(|(idx, emb)| EmbeddingData {
                        object: "embedding".to_string(),
                        index: idx as u32,
                        embedding: serde_json::json!(emb.values),
                    })
                    .collect();
                Ok(EmbeddingResponse {
                    object: "list".to_string(),
                    data,
                    model: request.model.clone(),
                    usage: EmbeddingUsage::default(),
                })
            }
            EmbeddingInput::Tokens(_) | EmbeddingInput::TokenArrays(_) => {
                Err(GatewayError::BadRequest(
                    "Gemini embeddings require string or string array input".to_string(),
                ))
            }
        }
    }

    async fn send_generate_content(
        &self,
        base_url: &str,
        api_key: &str,
        model: &str,
        stream: bool,
        payload: &GeminiGenerateContentRequest,
    ) -> Result<reqwest::Response, GatewayError> {
        let trimmed = base_url.trim_end_matches('/');
        let action = if stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        let url = format!("{trimmed}/models/{model}:{action}");
        self.post_gemini_json(&url, api_key, payload).await
    }

    async fn post_gemini_json<T: Serialize>(
        &self,
        url: &str,
        api_key: &str,
        payload: &T,
    ) -> Result<reqwest::Response, GatewayError> {
        let response = self
            .client
            .post(url)
            .header("x-goog-api-key", api_key)
            .json(payload)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(map_gemini_error(status, &body));
        }

        Ok(response)
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbedRequest {
    model: String,
    content: GeminiEmbedContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimensionality: Option<u32>,
}

#[derive(Debug, Serialize)]
struct GeminiBatchEmbedRequest {
    requests: Vec<GeminiEmbedRequest>,
}

#[derive(Debug, Serialize)]
struct GeminiEmbedContent {
    parts: Vec<GeminiEmbedPart>,
}

#[derive(Debug, Serialize)]
struct GeminiEmbedPart {
    text: String,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbedResponse {
    embedding: GeminiEmbeddingValues,
}

#[derive(Debug, Deserialize)]
struct GeminiBatchEmbedResponse {
    embeddings: Vec<GeminiEmbeddingValues>,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbeddingValues {
    values: Vec<f64>,
}

struct GeminiStreamState<S> {
    upstream: std::pin::Pin<Box<S>>,
    buffer: Vec<u8>,
    model: String,
    id: String,
    created: u64,
    sent_role: bool,
    next_tool_index: u32,
    finished: bool,
}

fn take_sse_frame(buffer: &mut Vec<u8>) -> Option<String> {
    let mut split_at: Option<(usize, usize)> = None;
    let mut i = 0;
    while i + 1 < buffer.len() {
        if buffer[i] == b'\n' && buffer[i + 1] == b'\n' {
            split_at = Some((i, 2));
            break;
        }
        if i + 3 < buffer.len()
            && buffer[i] == b'\r'
            && buffer[i + 1] == b'\n'
            && buffer[i + 2] == b'\r'
            && buffer[i + 3] == b'\n'
        {
            split_at = Some((i, 4));
            break;
        }
        i += 1;
    }

    let (end, sep_len) = split_at?;
    let frame = String::from_utf8_lossy(&buffer[..end]).into_owned();
    buffer.drain(..end + sep_len);
    Some(frame)
}

fn process_sse_frame<S>(state: &mut GeminiStreamState<S>, frame: &str) -> Option<Bytes> {
    let mut data_lines = Vec::new();
    for line in frame.lines() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.trim_start());
        }
    }
    if data_lines.is_empty() {
        return None;
    }

    let data = data_lines.join("\n");
    if data == "[DONE]" {
        state.finished = true;
        return Some(Bytes::from_static(b"data: [DONE]\n\n"));
    }

    let parsed: GeminiGenerateContentResponse = serde_json::from_str(&data).ok()?;
    let chunk = chunk_from_gemini_response(state, parsed)?;
    let serialized = serde_json::to_string(&chunk).ok()?;
    Some(Bytes::from(format!("data: {serialized}\n\n")))
}

fn chunk_from_gemini_response<S>(
    state: &mut GeminiStreamState<S>,
    resp: GeminiGenerateContentResponse,
) -> Option<ChatCompletionChunk> {
    let candidate = resp.candidates.into_iter().next();
    let mut text_out = String::new();
    let mut tool_calls_delta: Vec<ToolCallDelta> = Vec::new();
    let mut raw_finish_reason: Option<String> = None;

    if let Some(cand) = candidate {
        raw_finish_reason = cand.finish_reason;
        if let Some(content) = cand.content {
            for part in content.parts {
                if let Some(t) = part.text {
                    text_out.push_str(&t);
                }
                if let Some(fc) = part.function_call {
                    let idx = state.next_tool_index;
                    state.next_tool_index += 1;
                    let args = serde_json::to_string(&fc.args).unwrap_or_else(|_| "{}".to_string());
                    tool_calls_delta.push(ToolCallDelta {
                        index: idx,
                        id: Some(format!("call_gemini_{idx}")),
                        r#type: Some("function".to_string()),
                        function: Some(FunctionCallDelta {
                            name: Some(fc.name),
                            arguments: Some(args),
                        }),
                    });
                }
            }
        }
    }

    let finish_reason = raw_finish_reason.map(|r| {
        if !tool_calls_delta.is_empty() || state.next_tool_index > 0 && r == "STOP" {
            "tool_calls".to_string()
        } else {
            map_finish_reason(&r)
        }
    });

    let usage = resp.usage_metadata.map(map_usage);

    if text_out.is_empty() && tool_calls_delta.is_empty() && finish_reason.is_none() && usage.is_none() {
        return None;
    }

    let role = if !state.sent_role {
        state.sent_role = true;
        Some(Role::Assistant)
    } else {
        None
    };

    Some(ChatCompletionChunk {
        id: state.id.clone(),
        object: "chat.completion.chunk".to_string(),
        created: state.created,
        model: state.model.clone(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatDelta {
                role,
                content: if text_out.is_empty() {
                    None
                } else {
                    Some(text_out)
                },
                tool_calls: if tool_calls_delta.is_empty() {
                    None
                } else {
                    Some(tool_calls_delta)
                },
                reasoning_content: None,
            },
            finish_reason,
            logprobs: None,
        }],
        usage,
        system_fingerprint: None,
        service_tier: None,
    })
}

/// Converts an OpenAI [`ChatCompletionRequest`] into a Gemini `generateContent` payload.
pub fn to_gemini_request(req: &ChatCompletionRequest) -> GeminiGenerateContentRequest {
    let mut system_parts: Vec<GeminiPart> = Vec::new();
    let mut contents: Vec<GeminiContent> = Vec::new();

    for msg in &req.messages {
        match msg.role {
            Role::System | Role::Developer => {
                if let Some(text) = extract_plain_text(msg.content.as_ref()) {
                    if !text.is_empty() {
                        system_parts.push(GeminiPart::text(text));
                    }
                }
            }
            Role::User => {
                let parts = message_content_to_parts(msg.content.as_ref());
                if !parts.is_empty() {
                    contents.push(GeminiContent {
                        role: Some("user".to_string()),
                        parts,
                    });
                }
            }
            Role::Assistant => {
                let mut parts = message_content_to_parts(msg.content.as_ref());
                if let Some(tool_calls) = &msg.tool_calls {
                    for tc in tool_calls {
                        let args: Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or_else(|_| Value::Object(Default::default()));
                        parts.push(GeminiPart::function_call(tc.function.name.clone(), args));
                    }
                }
                if !parts.is_empty() {
                    contents.push(GeminiContent {
                        role: Some("model".to_string()),
                        parts,
                    });
                }
            }
            Role::Tool => {
                let name = msg
                    .name
                    .clone()
                    .or_else(|| msg.tool_call_id.clone())
                    .unwrap_or_else(|| "tool".to_string());
                let text = extract_plain_text(msg.content.as_ref()).unwrap_or_default();
                let response_val = serde_json::from_str::<Value>(&text)
                    .unwrap_or_else(|_| serde_json::json!({ "result": text }));
                contents.push(GeminiContent {
                    role: Some("user".to_string()),
                    parts: vec![GeminiPart::function_response(name, response_val)],
                });
            }
        }
    }

    let system_instruction = if system_parts.is_empty() {
        None
    } else {
        Some(GeminiContent {
            role: None,
            parts: system_parts,
        })
    };

    let stop_sequences = req.stop.as_ref().map(|s| match s {
        StopSequence::Single(v) => vec![v.clone()],
        StopSequence::Multiple(v) => v.clone(),
    });

    let (response_mime_type, response_schema) = match req.response_format.as_ref() {
        Some(ResponseFormat::JsonObject) => (Some("application/json".to_string()), None),
        Some(ResponseFormat::JsonSchema { json_schema }) => (
            Some("application/json".to_string()),
            json_schema.get("schema").cloned(),
        ),
        _ => (None, None),
    };

    let max_output_tokens = req.max_completion_tokens.or(req.max_tokens);
    let generation_config = if req.temperature.is_some()
        || req.top_p.is_some()
        || max_output_tokens.is_some()
        || stop_sequences.is_some()
        || req.seed.is_some()
        || response_mime_type.is_some()
        || response_schema.is_some()
    {
        Some(GeminiGenerationConfig {
            temperature: req.temperature.map(|v| v as f32),
            top_p: req.top_p.map(|v| v as f32),
            max_output_tokens,
            stop_sequences,
            seed: req.seed,
            response_mime_type,
            response_schema,
        })
    } else {
        None
    };

    let tools = req.tools.as_ref().and_then(|defs| {
        if defs.is_empty() {
            None
        } else {
            let decls = defs
                .iter()
                .map(|d| GeminiFunctionDeclaration {
                    name: d.function.name.clone(),
                    description: d.function.description.clone(),
                    parameters: d.function.parameters.clone(),
                })
                .collect();
            Some(vec![GeminiTool {
                function_declarations: decls,
            }])
        }
    });

    let tool_config = req.tool_choice.as_ref().map(|tc| {
        let fc_config = match tc {
            ToolChoice::Mode(mode) => match mode.as_str() {
                "none" => GeminiFunctionCallingConfig {
                    mode: "NONE".to_string(),
                    allowed_function_names: None,
                },
                "required" => GeminiFunctionCallingConfig {
                    mode: "ANY".to_string(),
                    allowed_function_names: None,
                },
                _ => GeminiFunctionCallingConfig {
                    mode: "AUTO".to_string(),
                    allowed_function_names: None,
                },
            },
            ToolChoice::Specific { function, .. } => GeminiFunctionCallingConfig {
                mode: "ANY".to_string(),
                allowed_function_names: Some(vec![function.name.clone()]),
            },
        };
        GeminiToolConfig {
            function_calling_config: fc_config,
        }
    });

    GeminiGenerateContentRequest {
        contents,
        system_instruction,
        generation_config,
        tools,
        tool_config,
    }
}

/// Converts a Gemini `generateContent` response into an OpenAI [`ChatCompletionResponse`].
pub fn from_gemini_response(
    resp: GeminiGenerateContentResponse,
    model: &str,
) -> ChatCompletionResponse {
    let created = unix_timestamp();
    let candidate = resp.candidates.into_iter().next();

    let mut text_segments = Vec::new();
    let mut tool_calls = Vec::new();
    let mut raw_finish_reason: Option<String> = None;

    if let Some(cand) = candidate {
        raw_finish_reason = cand.finish_reason;
        if let Some(content) = cand.content {
            for part in content.parts {
                if let Some(t) = part.text {
                    text_segments.push(t);
                }
                if let Some(fc) = part.function_call {
                    let idx = tool_calls.len();
                    let arguments =
                        serde_json::to_string(&fc.args).unwrap_or_else(|_| "{}".to_string());
                    tool_calls.push(ToolCall {
                        id: format!("call_gemini_{idx}"),
                        r#type: "function".to_string(),
                        function: FunctionCall {
                            name: fc.name,
                            arguments,
                        },
                    });
                }
            }
        }
    }

    let content = if text_segments.is_empty() {
        None
    } else {
        Some(MessageContent::Text(text_segments.join("")))
    };

    let finish_reason = if !tool_calls.is_empty() {
        Some("tool_calls".to_string())
    } else {
        raw_finish_reason.as_deref().map(map_finish_reason)
    };

    let usage = resp.usage_metadata.map(map_usage);

    ChatCompletionResponse {
        id: format!("chatcmpl-gemini-{created}"),
        object: "chat.completion".to_string(),
        created,
        model: resp.model_version.unwrap_or_else(|| model.to_string()),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: Role::Assistant,
                content,
                name: None,
                tool_call_id: None,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                reasoning_content: None,
            },
            finish_reason,
            logprobs: None,
        }],
        usage,
        system_fingerprint: None,
        service_tier: None,
    }
}

fn map_finish_reason(reason: &str) -> String {
    match reason {
        "STOP" => "stop".to_string(),
        "MAX_TOKENS" => "length".to_string(),
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
            "content_filter".to_string()
        }
        other => other.to_lowercase(),
    }
}

fn map_usage(meta: GeminiUsageMetadata) -> Usage {
    let prompt_tokens = meta.prompt_token_count.unwrap_or(0);
    let completion_tokens = meta.candidates_token_count.unwrap_or(0);
    let total_tokens = meta
        .total_token_count
        .unwrap_or(prompt_tokens + completion_tokens);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    }
}

fn extract_plain_text(content: Option<&MessageContent>) -> Option<String> {
    match content? {
        MessageContent::Text(s) => Some(s.clone()),
        MessageContent::Parts(parts) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_str()),
                    ContentPart::ImageUrl { .. } => None,
                })
                .collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n"))
            }
        }
    }
}

fn message_content_to_parts(content: Option<&MessageContent>) -> Vec<GeminiPart> {
    let Some(content) = content else {
        return Vec::new();
    };
    match content {
        MessageContent::Text(s) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![GeminiPart::text(s.clone())]
            }
        }
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|p| match p {
                ContentPart::Text { text } => GeminiPart::text(text.clone()),
                ContentPart::ImageUrl { image_url } => {
                    if let Some((mime_type, data)) = parse_data_uri(&image_url.url) {
                        GeminiPart::inline_data(mime_type, data)
                    } else {
                        GeminiPart::file_data(image_url.url.clone())
                    }
                }
            })
            .collect(),
    }
}

fn parse_data_uri(uri: &str) -> Option<(String, String)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime.to_string(), data.to_string()))
}

fn map_gemini_error(status: StatusCode, raw_body: &str) -> GatewayError {
    if let Ok(err) = serde_json::from_str::<GeminiErrorEnvelope>(raw_body) {
        let error_type = err
            .error
            .status
            .clone()
            .unwrap_or_else(|| "upstream_error".to_string());
        let body = OpenAiErrorResponse {
            error: OpenAiErrorBody {
                message: err.error.message,
                r#type: error_type,
                param: None,
                code: err.error.code.map(|c| c.to_string()),
            },
        };
        return GatewayError::UpstreamResponse { status, body };
    }

    GatewayError::UpstreamResponse {
        status,
        body: OpenAiErrorResponse {
            error: OpenAiErrorBody {
                message: if raw_body.trim().is_empty() {
                    format!("upstream returned HTTP {status}")
                } else {
                    raw_body.to_string()
                },
                r#type: "upstream_error".to_string(),
                param: None,
                code: Some(status.as_u16().to_string()),
            },
        },
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiGenerateContentRequest {
    pub contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GeminiGenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<GeminiTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_config: Option<GeminiToolConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub parts: Vec<GeminiPart>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GeminiPart {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<GeminiInlineData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_data: Option<GeminiFileData>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<GeminiFunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_response: Option<GeminiFunctionResponse>,
}

impl GeminiPart {
    fn text(text: String) -> Self {
        Self {
            text: Some(text),
            ..Default::default()
        }
    }

    fn inline_data(mime_type: String, data: String) -> Self {
        Self {
            inline_data: Some(GeminiInlineData { mime_type, data }),
            ..Default::default()
        }
    }

    fn file_data(file_uri: String) -> Self {
        Self {
            file_data: Some(GeminiFileData { file_uri }),
            ..Default::default()
        }
    }

    fn function_call(name: String, args: Value) -> Self {
        Self {
            function_call: Some(GeminiFunctionCall { name, args }),
            ..Default::default()
        }
    }

    fn function_response(name: String, response: Value) -> Self {
        Self {
            function_response: Some(GeminiFunctionResponse { name, response }),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiInlineData {
    pub mime_type: String,
    pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFileData {
    pub file_uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFunctionCall {
    pub name: String,
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFunctionResponse {
    pub name: String,
    pub response: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiTool {
    pub function_declarations: Vec<GeminiFunctionDeclaration>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFunctionDeclaration {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiToolConfig {
    pub function_calling_config: GeminiFunctionCallingConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiFunctionCallingConfig {
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_function_names: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiGenerateContentResponse {
    #[serde(default)]
    pub candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    pub usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(default)]
    pub model_version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiCandidate {
    #[serde(default)]
    pub content: Option<GeminiContent>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiUsageMetadata {
    #[serde(default)]
    pub prompt_token_count: Option<u32>,
    #[serde(default)]
    pub candidates_token_count: Option<u32>,
    #[serde(default)]
    pub total_token_count: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
struct GeminiErrorEnvelope {
    error: GeminiErrorDetail,
}

#[derive(Debug, Clone, Deserialize)]
struct GeminiErrorDetail {
    #[serde(default)]
    code: Option<u16>,
    message: String,
    #[serde(default)]
    status: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_openai_request_to_gemini() {
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "gemini-2.5-flash",
            "messages": [
                { "role": "system", "content": "Be concise." },
                { "role": "user", "content": "Weather in Tokyo?" }
            ],
            "temperature": 0.2,
            "max_tokens": 256,
            "stop": "END",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": { "type": "object" }
                }
            }],
            "tool_choice": "required"
        }))
        .expect("valid request");

        let gemini = to_gemini_request(&req);
        assert_eq!(
            gemini
                .system_instruction
                .as_ref()
                .and_then(|s| s.parts.first())
                .and_then(|p| p.text.as_deref()),
            Some("Be concise.")
        );
        assert_eq!(gemini.contents.len(), 1);
        assert_eq!(gemini.contents[0].role.as_deref(), Some("user"));
        let gen_cfg = gemini.generation_config.expect("generation_config");
        assert_eq!(gen_cfg.max_output_tokens, Some(256));
        assert_eq!(gen_cfg.stop_sequences, Some(vec!["END".to_string()]));
        assert_eq!(
            gemini
                .tool_config
                .expect("tool_config")
                .function_calling_config
                .mode,
            "ANY"
        );
    }

    #[test]
    fn translates_gemini_response_with_tool_call_and_usage() {
        let gemini_resp: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "name": "get_weather",
                            "args": { "city": "Tokyo" }
                        }
                    }]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 14,
                "candidatesTokenCount": 9,
                "totalTokenCount": 23
            },
            "modelVersion": "gemini-2.5-flash"
        }))
        .expect("valid gemini response");

        let openai = from_gemini_response(gemini_resp, "gemini-2.5-flash");
        assert_eq!(openai.model, "gemini-2.5-flash");
        assert_eq!(openai.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        let tc = openai.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("tool_calls");
        assert_eq!(tc[0].function.name, "get_weather");
        assert_eq!(openai.usage.as_ref().expect("usage").total_tokens, 23);
    }
}
