use std::collections::BTreeMap;

use axum::{
    body::{Body, Bytes},
    http::{header, HeaderMap, Request, StatusCode},
    response::Response,
    routing::post,
    Json, Router,
};
use ferroswitch::{
    auth::RateLimiter,
    config::{ApiKeyConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind},
    mcp::McpGateway,
    providers::{
        anthropic::AnthropicProvider, gemini::GeminiProvider, openai::OpenAiProvider,
        routing::KeyPool,
    },
    schema::{ChatCompletionResponse, MessageContent, OpenAiErrorResponse},
    server::{build_router_with_state, AppState},
    store::VirtualKeyStore,
    telemetry::MetricsRegistry,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_gemini(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock");
    });
    format!("http://{addr}")
}

fn state_with_gemini(base_url: String, api_key: &str) -> AppState {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy test client");

    let mut providers = BTreeMap::new();
    providers.insert(
        "gemini".to_string(),
        ProviderConfig {
            kind: ProviderKind::Gemini,
            base_url: Some(base_url),
            enabled: true,
            models: vec!["gemini-2.5-flash".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: None,
            keys: vec![ApiKeyConfig {
                id: Some("gem-key-1".to_string()),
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
        anthropic: AnthropicProvider::new(),
        gemini: GeminiProvider::with_client(client),
        key_pool: KeyPool::new(),
        store: VirtualKeyStore::in_memory_lazy(),
        rate_limiter: RateLimiter::new(),
        metrics: MetricsRegistry::new(),
        mcp: McpGateway::new(),
    }
}

#[tokio::test]
async fn gemini_chat_completions_non_streaming_round_trip() {
    let upstream = Router::new().route(
        "/models/gemini-2.5-flash:generateContent",
        post(|headers: HeaderMap, Json(body): Json<Value>| async move {
            assert_eq!(headers.get("x-goog-api-key").unwrap(), "AIza-test-key");
            assert_eq!(
                body["systemInstruction"]["parts"][0]["text"],
                "You are helpful."
            );
            assert_eq!(body["contents"][0]["role"], "user");
            assert_eq!(body["contents"][0]["parts"][0]["text"], "Say hi");

            Json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "text": "Hello from Gemini!" }]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 7,
                    "candidatesTokenCount": 4,
                    "totalTokenCount": 11
                },
                "modelVersion": "gemini-2.5-flash"
            }))
        }),
    );

    let base_url = spawn_mock_gemini(upstream).await;
    let app = build_router_with_state(state_with_gemini(base_url, "AIza-test-key"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "gemini-2.5-flash",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Say hi"}
                ]
            })
            .to_string(),
        ))
        .unwrap();

    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let parsed: ChatCompletionResponse = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(parsed.model, "gemini-2.5-flash");
    assert_eq!(parsed.choices[0].finish_reason.as_deref(), Some("stop"));
    assert_eq!(
        parsed.choices[0].message.content,
        Some(MessageContent::Text("Hello from Gemini!".to_string()))
    );
    assert_eq!(parsed.usage.unwrap().total_tokens, 11);
}

#[tokio::test]
async fn gemini_chat_completions_streaming_sse_translation() {
    let upstream = Router::new().route(
        "/models/gemini-2.5-flash:streamGenerateContent",
        post(|headers: HeaderMap| async move {
            assert_eq!(headers.get("x-goog-api-key").unwrap(), "AIza-stream-key");
            let sse = concat!(
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\"}]}}]}\n\n",
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"lo!\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2,\"totalTokenCount\":7}}\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from(Bytes::from_static(sse.as_bytes())))
                .unwrap()
        }),
    );

    let base_url = spawn_mock_gemini(upstream).await;
    let app = build_router_with_state(state_with_gemini(base_url, "AIza-stream-key"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "gemini/gemini-2.5-flash",
                "stream": true,
                "messages": [{"role": "user", "content": "Hi"}]
            })
            .to_string(),
        ))
        .unwrap();

    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body_bytes.to_vec()).unwrap();
    assert!(text.contains("\"chat.completion.chunk\""));
    assert!(text.contains("\"content\":\"Hel\""));
    assert!(text.contains("\"content\":\"lo!\""));
    assert!(text.contains("\"finish_reason\":\"stop\""));
    assert!(text.contains("data: [DONE]"));
}

#[tokio::test]
async fn gemini_error_maps_to_openai_error_response() {
    let upstream = Router::new().route(
        "/models/gemini-2.5-flash:generateContent",
        post(|| async move {
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "code": 429,
                        "message": "Resource has been exhausted.",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                })),
            )
        }),
    );

    let base_url = spawn_mock_gemini(upstream).await;
    let app = build_router_with_state(state_with_gemini(base_url, "AIza-rate-limited"));

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "gemini-2.5-flash",
                "messages": [{"role": "user", "content": "Hi"}]
            })
            .to_string(),
        ))
        .unwrap();

    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::TOO_MANY_REQUESTS);
    let body_bytes = res.into_body().collect().await.unwrap().to_bytes();
    let err: OpenAiErrorResponse = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(err.error.message, "Resource has been exhausted.");
    assert_eq!(err.error.r#type, "RESOURCE_EXHAUSTED");
}
