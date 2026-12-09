//! OpenAI provider adapter for non-streaming chat completions.

use std::time::Duration;

use axum::http::StatusCode;
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt};
use reqwest::Client;

use crate::{
    error::GatewayError,
    schema::{ChatCompletionRequest, ChatCompletionResponse, OpenAiErrorBody, OpenAiErrorResponse},
};

/// Default base URL for the OpenAI API.
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

const DEFAULT_CLIENT_TIMEOUT_SECS: u64 = 60;

/// HTTP adapter for OpenAI-compatible `/chat/completions` endpoints.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    client: Client,
}

impl Default for OpenAiProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiProvider {
    /// Creates a new [`OpenAiProvider`] backed by a shared `reqwest` connection pool.
    pub fn new() -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(DEFAULT_CLIENT_TIMEOUT_SECS))
            .pool_max_idle_per_host(32)
            .build()
            .unwrap_or_else(|_| Client::new());

        Self { client }
    }

    /// Creates an [`OpenAiProvider`] using an existing [`reqwest::Client`].
    pub fn with_client(client: Client) -> Self {
        Self { client }
    }

    /// Sends a non-streaming `POST /chat/completions` request to OpenAI.
    pub async fn chat_completions(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, GatewayError> {
        let response = self
            .send_chat_completions(base_url, api_key, request)
            .await?;
        let parsed = response.json::<ChatCompletionResponse>().await?;
        Ok(parsed)
    }

    /// Sends a streaming `POST /chat/completions` request to OpenAI and returns
    /// a zero-copy [`Bytes`] pass-through stream of the upstream SSE body.
    pub async fn chat_completions_stream(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static, GatewayError> {
        let response = self
            .send_chat_completions(base_url, api_key, request)
            .await?;
        Ok(response.bytes_stream().map_err(GatewayError::from))
    }

    async fn send_chat_completions(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &ChatCompletionRequest,
    ) -> Result<reqwest::Response, GatewayError> {
        let url = chat_completions_url(base_url);

        let response = self
            .client
            .post(&url)
            .bearer_auth(api_key)
            .json(request)
            .send()
            .await?;

        let status = StatusCode::from_u16(response.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);

        if status.is_success() {
            return Ok(response);
        }

        let body_text = response.text().await.unwrap_or_default();
        let error_body = serde_json::from_str::<OpenAiErrorResponse>(&body_text).unwrap_or_else(
            |_| OpenAiErrorResponse {
                error: OpenAiErrorBody {
                    message: if body_text.is_empty() {
                        format!("upstream returned HTTP {status}")
                    } else {
                        body_text
                    },
                    r#type: "upstream_error".to_string(),
                    param: None,
                    code: None,
                },
            },
        );

        Err(GatewayError::UpstreamResponse {
            status,
            body: error_body,
        })
    }
}

fn chat_completions_url(base_url: Option<&str>) -> String {
    let base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OPENAI_BASE_URL)
        .trim_end_matches('/');

    format!("{base}/chat/completions")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_chat_completions_url() {
        assert_eq!(
            chat_completions_url(None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url(Some("https://example.test/v1/")),
            "https://example.test/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url(Some("  ")),
            "https://api.openai.com/v1/chat/completions"
        );
    }
}
