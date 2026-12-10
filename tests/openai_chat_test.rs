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
    schema::{ChatCompletionResponse, OpenAiErrorResponse},
    server::{build_router_with_state, AppState},
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_upstream(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock");
    });
    format!("http://{addr}/v1")
}

fn state_with_openai(base_url: String, api_key: &str) -> AppState {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy test client");
    AppState {
        config: config_with_openai(base_url, api_key),
        openai: OpenAiProvider::with_client(client),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: ferroswitch::providers::routing::KeyPool::new(),
        store: ferroswitch::store::VirtualKeyStore::in_memory_lazy(),
        rate_limiter: ferroswitch::auth::RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    }
}

fn config_with_openai(base_url: String, api_key: &str) -> ConfigStore {
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url),
            keys: vec![ApiKeyConfig {
                value: api_key.to_string(),
                weight: 1,
                enabled: true,
                ..ApiKeyConfig::default()
            }],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: Some(10),
            enabled: true,
        },
    );

    ConfigStore::new(GatewayConfig {
        providers,
        ..GatewayConfig::default()
    })
}

#[tokio::test]
async fn openai_chat_completions_success_round_trip() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|headers: HeaderMap, Json(body): Json<Value>| async move {
            let auth = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            assert_eq!(auth, "Bearer test-sk-123");
            assert_eq!(body["model"], "gpt-4o-mini");
            assert_eq!(body["messages"][0]["content"], "ping");

            Json(json!({
                "id": "chatcmpl-mock-1",
                "object": "chat.completion",
                "created": 1730000000u64,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "pong"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6
                }
            }))
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let app = build_router_with_state(state_with_openai(base_url, "test-sk-123"));

    let req_body = json!({
        "model": "openai/gpt-4o-mini",
        "messages": [{ "role": "user", "content": "ping" }]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&bytes).expect("parse chat response");
    assert_eq!(parsed.id, "chatcmpl-mock-1");
    assert_eq!(parsed.choices[0].message.content, Some(ferroswitch::schema::MessageContent::Text("pong".to_string())));
    assert_eq!(parsed.usage.map(|u| u.total_tokens), Some(6));
}

#[tokio::test]
async fn openai_upstream_error_is_mapped_with_status_and_body() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "message": "Rate limit exceeded",
                        "type": "rate_limit_error",
                        "param": null,
                        "code": "rate_limit_exceeded"
                    }
                })),
            )
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let app = build_router_with_state(state_with_openai(base_url, "test-sk-123"));

    let req_body = json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": "hi" }]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let err: OpenAiErrorResponse = serde_json::from_slice(&bytes).expect("parse error");
    assert_eq!(err.error.message, "Rate limit exceeded");
    assert_eq!(err.error.code.as_deref(), Some("rate_limit_exceeded"));
}

#[tokio::test]
async fn openai_non_json_upstream_error_is_wrapped() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::BAD_GATEWAY, "upstream html failure") }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let app = build_router_with_state(state_with_openai(base_url, "test-sk-123"));

    let req_body = json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": "hi" }]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let err: OpenAiErrorResponse = serde_json::from_slice(&bytes).expect("parse error");
    assert_eq!(err.error.r#type, "upstream_error");
    assert_eq!(err.error.message, "upstream html failure");
}

#[tokio::test]
async fn openai_chat_completions_sse_stream_passthrough() {
    let chunk1 = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1730000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n";
    let chunk2 = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1730000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n";
    let done = "data: [DONE]\n\n";
    let expected_body = format!("{chunk1}{chunk2}{done}");

    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap, Json(body): Json<Value>| {
            let chunk1 = chunk1.to_string();
            let chunk2 = chunk2.to_string();
            let done = done.to_string();
            async move {
                let auth = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                assert_eq!(auth, "Bearer test-sk-123");
                assert_eq!(body["stream"], true);
                assert_eq!(body["model"], "gpt-4o-mini");

                let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                    Ok(Bytes::from(chunk1)),
                    Ok(Bytes::from(chunk2)),
                    Ok(Bytes::from(done)),
                ];
                let stream = futures_util::stream::iter(chunks);

                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(stream))
                    .expect("mock sse response")
            }
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let app = build_router_with_state(state_with_openai(base_url, "test-sk-123"));

    let req_body = json!({
        "model": "openai/gpt-4o-mini",
        "messages": [{ "role": "user", "content": "hi" }],
        "stream": true
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        response
            .headers()
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    assert_eq!(
        response
            .headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect sse body")
        .to_bytes();
    let body_str = std::str::from_utf8(&bytes).expect("valid utf-8 sse");
    assert_eq!(body_str, expected_body);
    assert!(body_str.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn openai_chat_completions_sse_upstream_error_returns_json_error() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "message": "rate limit exceeded",
                        "type": "rate_limit_error",
                        "param": null,
                        "code": "rate_limit_exceeded"
                    }
                })),
            )
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let app = build_router_with_state(state_with_openai(base_url, "test-sk-123"));

    let req_body = json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": "hi" }],
        "stream": true
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let err: OpenAiErrorResponse = serde_json::from_slice(&bytes).expect("parse error");
    assert_eq!(err.error.message, "rate limit exceeded");
    assert_eq!(err.error.r#type, "rate_limit_error");
}

#[tokio::test]
async fn missing_provider_returns_service_unavailable() {
    let app = build_router_with_state(AppState::new(ConfigStore::new(GatewayConfig::default())));

    let req_body = json!({
        "model": "gpt-4o-mini",
        "messages": [{ "role": "user", "content": "hi" }]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("gateway response");

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}
