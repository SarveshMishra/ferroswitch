//! OpenAI-compatible unified request, response, streaming, and error schemas
//! for `POST /v1/chat/completions`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Request payload for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopSequence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, Value>>,

    /// Preserves additional provider-specific or unrecognized fields.
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Options controlling streaming behavior.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StreamOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

/// Stop sequence(s) accepted by chat completions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

/// Role of a participant in a chat conversation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// A single message in a chat completion request or response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Message content can be either a plain string or an array of typed parts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// A single multimodal content part within a message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

/// Image URL payload for multimodal inputs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Tool definition passed in a chat completion request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tool {
    pub r#type: String,
    pub function: FunctionDefinition,
}

/// Function specification inside a [`Tool`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Tool choice constraint for model tool invocation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(String),
    Specific {
        r#type: String,
        function: ToolChoiceFunction,
    },
}

/// Named function target for [`ToolChoice::Specific`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolChoiceFunction {
    pub name: String,
}

/// Output format constraint for the model response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: Value },
}

/// Tool call emitted by an assistant message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: FunctionCall,
}

/// Function name and JSON-encoded arguments for a [`ToolCall`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Non-streaming response payload for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

/// A single completion choice in [`ChatCompletionResponse`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
}

/// Token usage statistics returned by providers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

/// Breakdown of prompt token usage.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct PromptTokensDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
}

/// Breakdown of completion token usage.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CompletionTokensDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted_prediction_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected_prediction_tokens: Option<u32>,
}

/// Streaming SSE chunk payload (`object: "chat.completion.chunk"`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

/// A single choice delta within [`ChatCompletionChunk`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Value>,
}

/// Incremental message delta emitted in streaming chunks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Incremental tool call delta emitted in streaming chunks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

/// Incremental function call fields within [`ToolCallDelta`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct FunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// OpenAI-compatible error envelope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiErrorBody,
}

/// Inner error object for [`OpenAiErrorResponse`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiErrorBody {
    pub message: String,
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// OpenAI-compatible model metadata returned by `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

/// OpenAI-compatible list response returned by `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelListResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

/// Input accepted by OpenAI-compatible `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum EmbeddingInput {
    String(String),
    Array(Vec<String>),
    Tokens(Vec<u64>),
    TokenArrays(Vec<Vec<u64>>),
}

/// OpenAI-compatible `POST /v1/embeddings` request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Single embedding vector entry within [`EmbeddingResponse`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingData {
    pub object: String,
    pub index: u32,
    pub embedding: Value,
}

/// Token usage statistics returned by `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u64,
    pub total_tokens: u64,
}

/// OpenAI-compatible `POST /v1/embeddings` response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

/// Request payload for OpenAI-compatible `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateResponseRequest {
    pub model: String,
    pub input: ResponseInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ResponseTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Input accepted by `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputItem>),
}

/// A single input item in [`ResponseInput::Items`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ResponseInputItem {
    FunctionCallOutput {
        r#type: String,
        call_id: String,
        output: String,
    },
    FunctionCall {
        r#type: String,
        call_id: String,
        name: String,
        arguments: String,
    },
    Message {
        #[serde(skip_serializing_if = "Option::is_none")]
        r#type: Option<String>,
        role: Role,
        content: ResponseInputContent,
    },
}

/// Message content in a Responses API input item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ResponseInputContent {
    Text(String),
    Parts(Vec<ResponseInputPart>),
}

/// Multimodal content part in a Responses API input message.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseInputPart {
    InputText {
        text: String,
    },
    OutputText {
        text: String,
    },
    Text {
        text: String,
    },
    InputImage {
        image_url: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
}

/// Tool definition accepted by `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseTool {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionDefinition>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Non-streaming response payload returned by `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseObject {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub output: Vec<ResponseOutputItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponseUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Output item emitted in [`ResponseObject`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    Message {
        id: String,
        status: String,
        role: Role,
        content: Vec<ResponseOutputContent>,
    },
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        status: String,
    },
}

/// Content part within [`ResponseOutputItem::Message`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputContent {
    OutputText {
        text: String,
        #[serde(default)]
        annotations: Vec<Value>,
    },
}

/// Token usage statistics returned by `POST /v1/responses`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ResponseUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

impl CreateResponseRequest {
    /// Converts a Responses API request into an equivalent chat completion request
    /// for providers that do not natively implement `/v1/responses`.
    pub fn to_chat_completion_request(&self) -> ChatCompletionRequest {
        let mut messages = Vec::new();
        if let Some(instructions) = &self.instructions {
            messages.push(ChatMessage {
                role: Role::System,
                content: Some(MessageContent::Text(instructions.clone())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            });
        }

        match &self.input {
            ResponseInput::Text(text) => {
                messages.push(ChatMessage {
                    role: Role::User,
                    content: Some(MessageContent::Text(text.clone())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            ResponseInput::Items(items) => {
                for item in items {
                    match item {
                        ResponseInputItem::Message { role, content, .. } => {
                            messages.push(ChatMessage {
                                role: *role,
                                content: Some(content.to_message_content()),
                                name: None,
                                tool_calls: None,
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }
                        ResponseInputItem::FunctionCall {
                            call_id,
                            name,
                            arguments,
                            ..
                        } => {
                            messages.push(ChatMessage {
                                role: Role::Assistant,
                                content: None,
                                name: None,
                                tool_calls: Some(vec![ToolCall {
                                    id: call_id.clone(),
                                    r#type: "function".to_string(),
                                    function: FunctionCall {
                                        name: name.clone(),
                                        arguments: arguments.clone(),
                                    },
                                }]),
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }
                        ResponseInputItem::FunctionCallOutput {
                            call_id, output, ..
                        } => {
                            messages.push(ChatMessage {
                                role: Role::Tool,
                                content: Some(MessageContent::Text(output.clone())),
                                name: None,
                                tool_calls: None,
                                tool_call_id: Some(call_id.clone()),
                                reasoning_content: None,
                            });
                        }
                    }
                }
            }
        }

        let tools = self.tools.as_ref().map(|items| {
            items
                .iter()
                .filter_map(|tool| {
                    if let Some(func) = &tool.function {
                        Some(Tool {
                            r#type: tool.r#type.clone(),
                            function: func.clone(),
                        })
                    } else {
                        tool.name.as_ref().map(|name| Tool {
                            r#type: tool.r#type.clone(),
                            function: FunctionDefinition {
                                name: name.clone(),
                                description: tool.description.clone(),
                                parameters: tool.parameters.clone(),
                                strict: tool.strict,
                            },
                        })
                    }
                })
                .collect()
        });

        let tool_choice = self.tool_choice.as_ref().and_then(|choice| {
            if let Some(mode) = choice.as_str() {
                Some(ToolChoice::Mode(mode.to_string()))
            } else if let Some(name) = choice.get("name").and_then(Value::as_str) {
                Some(ToolChoice::Specific {
                    r#type: "function".to_string(),
                    function: ToolChoiceFunction {
                        name: name.to_string(),
                    },
                })
            } else {
                serde_json::from_value::<ToolChoice>(choice.clone()).ok()
            }
        });

        ChatCompletionRequest {
            model: self.model.clone(),
            messages,
            temperature: self.temperature,
            top_p: self.top_p,
            n: None,
            stream: self.stream,
            stream_options: None,
            stop: None,
            max_tokens: None,
            max_completion_tokens: self.max_output_tokens,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            user: self.user.clone(),
            seed: None,
            tools,
            tool_choice,
            parallel_tool_calls: None,
            response_format: None,
            metadata: None,
            extra: HashMap::new(),
        }
    }
}

impl ResponseInputContent {
    fn to_message_content(&self) -> MessageContent {
        match self {
            Self::Text(text) => MessageContent::Text(text.clone()),
            Self::Parts(parts) => {
                let converted = parts
                    .iter()
                    .filter_map(|part| match part {
                        ResponseInputPart::InputText { text }
                        | ResponseInputPart::OutputText { text }
                        | ResponseInputPart::Text { text } => {
                            Some(ContentPart::Text { text: text.clone() })
                        }
                        ResponseInputPart::InputImage { image_url, detail } => {
                            let url = image_url
                                .as_str()
                                .map(ToOwned::to_owned)
                                .or_else(|| {
                                    image_url
                                        .get("url")
                                        .and_then(Value::as_str)
                                        .map(ToOwned::to_owned)
                                })?;
                            Some(ContentPart::ImageUrl {
                                image_url: ImageUrl {
                                    url,
                                    detail: detail.clone(),
                                },
                            })
                        }
                    })
                    .collect();
                MessageContent::Parts(converted)
            }
        }
    }
}

impl ResponseObject {
    /// Translates a chat completion response into a Responses API object.
    pub fn from_chat_completion(resp: ChatCompletionResponse) -> Self {
        let base_id = resp.id.trim_start_matches("chatcmpl-");
        let resp_id = format!("resp_{base_id}");
        let mut status = "completed".to_string();
        let mut output = Vec::new();

        if let Some(choice) = resp.choices.into_iter().next() {
            if choice.finish_reason.as_deref() == Some("length") {
                status = "incomplete".to_string();
            }

            if let Some(content) = choice.message.content {
                let text = match content {
                    MessageContent::Text(s) => s,
                    MessageContent::Parts(parts) => parts
                        .into_iter()
                        .filter_map(|part| match part {
                            ContentPart::Text { text } => Some(text),
                            ContentPart::ImageUrl { .. } => None,
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                };
                if !text.is_empty() {
                    output.push(ResponseOutputItem::Message {
                        id: format!("msg_{base_id}"),
                        status: "completed".to_string(),
                        role: Role::Assistant,
                        content: vec![ResponseOutputContent::OutputText {
                            text,
                            annotations: Vec::new(),
                        }],
                    });
                }
            }

            if let Some(tool_calls) = choice.message.tool_calls {
                for (idx, tc) in tool_calls.into_iter().enumerate() {
                    output.push(ResponseOutputItem::FunctionCall {
                        id: format!("fc_{base_id}_{idx}"),
                        call_id: tc.id,
                        name: tc.function.name,
                        arguments: tc.function.arguments,
                        status: "completed".to_string(),
                    });
                }
            }
        }

        let usage = resp.usage.map(|u| ResponseUsage {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });

        Self {
            id: resp_id,
            object: "response".to_string(),
            created_at: resp.created,
            status,
            model: resp.model,
            output,
            usage,
            error: None,
            extra: HashMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_request_round_trip_with_tools_and_extra_fields() {
        let raw = json!({
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": "You are concise."
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "What is in this image?" },
                        { "type": "image_url", "image_url": { "url": "https://example.com/a.png", "detail": "low" } }
                    ]
                }
            ],
            "temperature": 0.2,
            "stream": false,
            "stop": ["END", "STOP"],
            "max_completion_tokens": 256,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Lookup weather",
                        "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
                    }
                }
            ],
            "tool_choice": {
                "type": "function",
                "function": { "name": "get_weather" }
            },
            "response_format": { "type": "json_object" },
            "custom_vendor_flag": true
        });

        let req: ChatCompletionRequest =
            serde_json::from_value(raw.clone()).expect("deserialize request");
        assert_eq!(req.model, "gpt-4o-mini");
        assert_eq!(req.messages.len(), 2);
        assert_eq!(
            req.extra.get("custom_vendor_flag"),
            Some(&Value::Bool(true))
        );

        let reserialized = serde_json::to_value(&req).expect("serialize request");
        assert_eq!(reserialized, raw);
    }

    #[test]
    fn chat_request_single_stop_and_mode_tool_choice_round_trip() {
        let raw = json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "hi" }],
            "stop": "\n",
            "tool_choice": "auto",
            "stream": true,
            "stream_options": { "include_usage": true }
        });

        let req: ChatCompletionRequest =
            serde_json::from_value(raw.clone()).expect("deserialize request");
        assert_eq!(req.stop, Some(StopSequence::Single("\n".to_string())));
        assert_eq!(req.tool_choice, Some(ToolChoice::Mode("auto".to_string())));
        assert_eq!(
            req.stream_options,
            Some(StreamOptions {
                include_usage: Some(true)
            })
        );

        let reserialized = serde_json::to_value(&req).expect("serialize request");
        assert_eq!(reserialized, raw);
    }

    #[test]
    fn chat_response_with_tool_calls_and_usage_round_trip() {
        let raw = json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1730000000u64,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "{\"city\":\"SF\"}"
                                }
                            }
                        ]
                    },
                    "finish_reason": "tool_calls"
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "total_tokens": 20,
                "prompt_tokens_details": { "cached_tokens": 4 },
                "completion_tokens_details": { "reasoning_tokens": 2 }
            },
            "system_fingerprint": "fp_xyz"
        });

        let resp: ChatCompletionResponse =
            serde_json::from_value(raw.clone()).expect("deserialize response");
        assert_eq!(resp.id, "chatcmpl-123");
        assert_eq!(resp.choices.len(), 1);
        assert_eq!(
            resp.usage.as_ref().map(|u| u.total_tokens),
            Some(20)
        );

        let reserialized = serde_json::to_value(&resp).expect("serialize response");
        // `content: null` is omitted on re-serialization because `skip_serializing_if = "Option::is_none"`.
        let mut expected = raw;
        expected["choices"][0]["message"]
            .as_object_mut()
            .expect("message object")
            .remove("content");
        assert_eq!(reserialized, expected);
    }

    #[test]
    fn chat_streaming_chunk_round_trip() {
        let raw = json!({
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1730000001u64,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "Hello",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": "{\"q\":"
                                }
                            }
                        ]
                    }
                }
            ]
        });

        let chunk: ChatCompletionChunk =
            serde_json::from_value(raw.clone()).expect("deserialize chunk");
        assert_eq!(chunk.object, "chat.completion.chunk");
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hello"));

        let reserialized = serde_json::to_value(&chunk).expect("serialize chunk");
        assert_eq!(reserialized, raw);
    }

    #[test]
    fn openai_error_response_round_trip() {
        let raw = json!({
            "error": {
                "message": "Invalid API key provided",
                "type": "invalid_request_error",
                "param": null,
                "code": "invalid_api_key"
            }
        });

        let err: OpenAiErrorResponse =
            serde_json::from_value(raw.clone()).expect("deserialize error");
        assert_eq!(err.error.code.as_deref(), Some("invalid_api_key"));

        let reserialized = serde_json::to_value(&err).expect("serialize error");
        let mut expected = raw;
        expected["error"]
            .as_object_mut()
            .expect("error object")
            .remove("param");
        assert_eq!(reserialized, expected);
    }

    #[test]
    fn responses_request_and_chat_conversion() {
        let raw = json!({
            "model": "gpt-4o-mini",
            "instructions": "Be terse.",
            "input": [
                { "role": "user", "content": "Check weather" },
                { "type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"NYC\"}" },
                { "type": "function_call_output", "call_id": "call_1", "output": "{\"temp\":72}" }
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": { "type": "object" }
                }
            ],
            "max_output_tokens": 128
        });

        let req: CreateResponseRequest =
            serde_json::from_value(raw).expect("deserialize responses request");
        let chat = req.to_chat_completion_request();
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, Role::System);
        assert_eq!(chat.messages[1].role, Role::User);
        assert_eq!(chat.messages[2].role, Role::Assistant);
        assert_eq!(chat.messages[3].role, Role::Tool);
        assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(chat.max_completion_tokens, Some(128));
        assert_eq!(chat.tools.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn response_object_from_chat_completion() {
        let chat_resp = ChatCompletionResponse {
            id: "chatcmpl-abc123".to_string(),
            object: "chat.completion".to_string(),
            created: 1730000100,
            model: "claude-3-5-sonnet-20241022".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: Role::Assistant,
                    content: Some(MessageContent::Text("72F and sunny".to_string())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: None,
                completion_tokens_details: None,
            }),
            system_fingerprint: None,
            service_tier: None,
        };

        let resp = ResponseObject::from_chat_completion(chat_resp);
        assert_eq!(resp.id, "resp_abc123");
        assert_eq!(resp.object, "response");
        assert_eq!(resp.status, "completed");
        assert_eq!(resp.usage.as_ref().map(|u| u.total_tokens), Some(15));
        assert_eq!(resp.output.len(), 1);
    }
}
