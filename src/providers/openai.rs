//! OpenAI provider adapter for non-streaming chat completions.

use std::time::Duration;

use axum::http::StatusCode;
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt};
use reqwest::Client;

use crate::{
    error::GatewayError,
    schema::{
        ChatCompletionRequest, ChatCompletionResponse, CreateResponseRequest, EmbeddingRequest,
        EmbeddingResponse, OpenAiErrorBody, OpenAiErrorResponse, ResponseObject,
    },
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
        let url = endpoint_url(base_url, "/chat/completions");
        let response = self.post_json(&url, api_key, request).await?;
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
        let url = endpoint_url(base_url, "/chat/completions");
        let response = self.post_json(&url, api_key, request).await?;
        Ok(response.bytes_stream().map_err(GatewayError::from))
    }

    /// Sends a `POST /embeddings` request to OpenAI or an OpenAI-compatible provider.
    pub async fn embeddings(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse, GatewayError> {
        let url = endpoint_url(base_url, "/embeddings");
        let response = self.post_json(&url, api_key, request).await?;
        let parsed = response.json::<EmbeddingResponse>().await?;
        Ok(parsed)
    }

    /// Sends a non-streaming `POST /responses` request to OpenAI.
    pub async fn responses(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &CreateResponseRequest,
    ) -> Result<ResponseObject, GatewayError> {
        let url = endpoint_url(base_url, "/responses");
        let response = self.post_json(&url, api_key, request).await?;
        let parsed = response.json::<ResponseObject>().await?;
        Ok(parsed)
    }

    /// Sends a streaming `POST /responses` request to OpenAI and returns
    /// a zero-copy [`Bytes`] pass-through stream of the upstream SSE body.
    pub async fn responses_stream(
        &self,
        base_url: Option<&str>,
        api_key: &str,
        request: &CreateResponseRequest,
    ) -> Result<impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static, GatewayError> {
        let url = endpoint_url(base_url, "/responses");
        let response = self.post_json(&url, api_key, request).await?;
        Ok(response.bytes_stream().map_err(GatewayError::from))
    }

    async fn post_json<T: serde::Serialize>(
        &self,
        url: &str,
        api_key: &str,
        body: &T,
    ) -> Result<reqwest::Response, GatewayError> {
        let response = self
            .client
            .post(url)
            .bearer_auth(api_key)
            .json(body)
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

fn endpoint_url(base_url: Option<&str>, suffix: &str) -> String {
    let base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OPENAI_BASE_URL)
        .trim_end_matches('/');

    format!("{base}{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_openai_endpoint_urls() {
        assert_eq!(
            endpoint_url(None, "/chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            endpoint_url(Some("https://example.test/v1/"), "/chat/completions"),
            "https://example.test/v1/chat/completions"
        );
        assert_eq!(
            endpoint_url(Some("  "), "/embeddings"),
            "https://api.openai.com/v1/embeddings"
        );
    }
}
