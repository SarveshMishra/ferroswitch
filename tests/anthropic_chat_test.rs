use std::collections::BTreeMap;

use axum::{
    body::{Body, Bytes},
    http::{header, HeaderMap, Request, StatusCode},
    response::Response,
    routing::post,
    Json, Router,
};
use ferroswitch::{
    config::{ApiKeyConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind},
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider},
    schema::{ChatCompletionResponse, MessageContent, OpenAiErrorResponse},
    server::{build_router_with_state, AppState},
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_anthropic(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock");
    });
    format!("http://{addr}")
}

fn state_with_anthropic(base_url: String, api_key: &str) -> AppState {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy test client");

    let mut providers = BTreeMap::new();
    providers.insert(
        "anthropic".to_string(),
        ProviderConfig {
            kind: ProviderKind::Anthropic,
            base_url: Some(base_url),
            enabled: true,
            models: vec!["claude-3-5-sonnet-20241022".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: None,
            keys: vec![ApiKeyConfig {
                id: Some("ant-key-1".to_string()),
                value: api_key.to_string(),
                weight: 1,
                enabled: true,
                models: Vec::new(),
            }],
        },
    );

    AppState {
        config: ConfigStore::new(GatewayConfig {
            providers,
            ..GatewayConfig::default()
        }),
        openai: OpenAiProvider::new(),
        anthropic: AnthropicProvider::with_client(client),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: ferroswitch::providers::routing::KeyPool::new(),
        store: ferroswitch::store::VirtualKeyStore::in_memory_lazy(),
        rate_limiter: ferroswitch::auth::RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    }
}

#[tokio::test]
async fn anthropic_chat_completions_non_streaming_round_trip() {
    let upstream = Router::new().route(
        "/v1/messages",
        post(|headers: HeaderMap, Json(body): Json<Value>| async move {
            assert_eq!(headers.get("x-api-key").unwrap(), "sk-ant-test-key");
            assert_eq!(headers.get("anthropic-version").unwrap(), "2023-06-01");
            assert_eq!(body["model"], "claude-3-5-sonnet-20241022");
            assert_eq!(body["system"], "You are concise.");
            assert_eq!(body["max_tokens"], 256);
            assert_eq!(body["messages"][0]["role"], "user");

            Json(json!({
                "id": "msg_01abc",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    { "type": "text", "text": "Pong from Claude." }
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 5
                }
            }))
        }),
    );

    let base_url = spawn_mock_anthropic(upstream).await;
    let app = build_router_with_state(state_with_anthropic(base_url, "sk-ant-test-key"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "anthropic/claude-3-5-sonnet-20241022",
                "max_tokens": 256,
                "messages": [
                    { "role": "system", "content": "You are concise." },
                    { "role": "user", "content": "ping" }
                ]
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let parsed: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.id, "msg_01abc");
    assert_eq!(parsed.object, "chat.completion");
    assert_eq!(parsed.choices[0].finish_reason.as_deref(), Some("stop"));
    assert_eq!(
        parsed.choices[0].message.content,
        Some(MessageContent::Text("Pong from Claude.".to_string()))
    );
    let usage = parsed.usage.unwrap();
    assert_eq!(usage.prompt_tokens, 11);
    assert_eq!(usage.completion_tokens, 5);
    assert_eq!(usage.total_tokens, 16);
}

#[tokio::test]
async fn anthropic_chat_completions_sse_stream_translation() {
    let upstream = Router::new().route(
        "/v1/messages",
        post(|headers: HeaderMap, Json(body): Json<Value>| async move {
            assert_eq!(headers.get("x-api-key").unwrap(), "sk-ant-stream");
            assert_eq!(body["stream"], true);

            let chunks = vec![
                Ok::<Bytes, std::io::Error>(Bytes::from_static(
                    b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream_1\",\"model\":\"claude-3-5-sonnet-20241022\",\"usage\":{\"input_tokens\":10}}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello \"}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"world!\"}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                )),
            ];

            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(futures_util::stream::iter(chunks)))
                .unwrap()
        }),
    );

    let base_url = spawn_mock_anthropic(upstream).await;
    let app = build_router_with_state(state_with_anthropic(base_url, "sk-ant-stream"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "claude-3-5-sonnet-20241022",
                "stream": true,
                "stream_options": { "include_usage": true },
                "messages": [{ "role": "user", "content": "hi" }]
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );
    assert_eq!(
        resp.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-cache"
    );
    assert_eq!(resp.headers().get("x-accel-buffering").unwrap(), "no");

    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    assert!(body.contains("\"object\":\"chat.completion.chunk\""));
    assert!(body.contains("\"id\":\"msg_stream_1\""));
    assert!(body.contains("\"content\":\"Hello \""));
    assert!(body.contains("\"content\":\"world!\""));
    assert!(body.contains("\"finish_reason\":\"stop\""));
    assert!(body.contains("\"total_tokens\":14"));
    assert!(body.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn anthropic_upstream_error_maps_to_openai_error() {
    let upstream = Router::new().route(
        "/v1/messages",
        post(|| async move {
            (
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "invalid x-api-key"
                    }
                })),
            )
        }),
    );

    let base_url = spawn_mock_anthropic(upstream).await;
    let app = build_router_with_state(state_with_anthropic(base_url, "bad-key"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "claude-3-5-sonnet-20241022",
                "messages": [{ "role": "user", "content": "hi" }]
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let parsed: OpenAiErrorResponse = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.error.r#type, "authentication_error");
    assert_eq!(parsed.error.message, "invalid x-api-key");
}
