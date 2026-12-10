use std::collections::BTreeMap;

use axum::{
    body::{Body, Bytes},
    http::{header, Request, StatusCode},
    response::Response,
    routing::post,
    Json, Router,
};
use ferroswitch::{
    auth::RateLimiter,
    config::{
        ApiKeyConfig, AuthConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind,
        RoutingConfig, StorageConfig,
    },
    mcp::McpGateway,
    providers::{
        anthropic::AnthropicProvider, gemini::GeminiProvider, openai::OpenAiProvider,
        routing::KeyPool,
    },
    server::{build_router_with_state, AppState},
    store::{CreateVirtualKeyRequest, VirtualKeyStore},
    telemetry::MetricsRegistry,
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

async fn state_with_openai(
    base_url: String,
    require_virtual_key: bool,
) -> (AppState, Option<String>) {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy test client");

    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url),
            enabled: true,
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: None,
            keys: vec![ApiKeyConfig {
                id: Some("oai-1".to_string()),
                value: "sk-upstream-test".to_string(),
                weight: 1,
                enabled: true,
                models: Vec::new(),
            }],
        },
    );

    let store = VirtualKeyStore::connect("sqlite::memory:")
        .await
        .expect("connect sqlite memory");

    let raw_token = if require_virtual_key {
        let created = store
            .create_key(CreateVirtualKeyRequest {
                name: "claude-code-key".to_string(),
                allowed_models: vec!["openai/gpt-4o-mini".to_string()],
                rpm_limit: None,
                tpm_limit: None,
                token_budget: None,
                spend_budget_usd: None,
                expires_at: None,
            })
            .await
            .expect("create virtual key");
        Some(created.key)
    } else {
        None
    };

    let state = AppState {
        config: ConfigStore::new(GatewayConfig {
            server: Default::default(),
            providers,
            routing: RoutingConfig::default(),
            auth: AuthConfig {
                require_virtual_key,
                admin_token: None,
            },
            storage: StorageConfig::default(),
            mcp_servers: Default::default(),
        }),
        openai: OpenAiProvider::with_client(client.clone()),
        anthropic: AnthropicProvider::with_client(client.clone()),
        gemini: GeminiProvider::with_client(client),
        key_pool: KeyPool::new(),
        store,
        rate_limiter: RateLimiter::new(),
        metrics: MetricsRegistry::new(),
        mcp: McpGateway::new(),
    };

    (state, raw_token)
}

#[tokio::test]
async fn native_messages_non_streaming_with_x_api_key_routes_to_openai() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|Json(payload): Json<Value>| async move {
            assert_eq!(payload["model"], "gpt-4o-mini");
            assert_eq!(payload["messages"][0]["role"], "system");
            assert_eq!(payload["messages"][0]["content"], "Be concise.");
            assert_eq!(payload["messages"][1]["role"], "user");
            assert_eq!(payload["tools"][0]["function"]["name"], "get_weather");

            Json(json!({
                "id": "chatcmpl_123",
                "object": "chat.completion",
                "created": 1730000000,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Checking weather now.",
                        "tool_calls": [{
                            "id": "call_weather_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"city\":\"Tokyo\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 8,
                    "total_tokens": 20
                }
            }))
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let (state, token) = state_with_openai(base_url, true).await;
    let app = build_router_with_state(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-api-key", token.expect("virtual key token"))
        .body(Body::from(
            json!({
                "model": "openai/gpt-4o-mini",
                "max_tokens": 256,
                "system": [{ "type": "text", "text": "Be concise." }],
                "messages": [{ "role": "user", "content": "Weather in Tokyo?" }],
                "tools": [{
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "input_schema": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } }
                    }
                }]
            })
            .to_string(),
        ))
        .expect("build request");

    let response = app.oneshot(req).await.expect("execute request");
    assert_eq!(response.status(), StatusCode::OK);

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    let body: Value = serde_json::from_slice(&bytes).expect("parse anthropic response");

    assert_eq!(body["id"], "chatcmpl_123");
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["stop_reason"], "tool_use");
    assert_eq!(body["content"][0]["type"], "text");
    assert_eq!(body["content"][0]["text"], "Checking weather now.");
    assert_eq!(body["content"][1]["type"], "tool_use");
    assert_eq!(body["content"][1]["id"], "call_weather_1");
    assert_eq!(body["content"][1]["name"], "get_weather");
    assert_eq!(body["content"][1]["input"]["city"], "Tokyo");
    assert_eq!(body["usage"]["input_tokens"], 12);
    assert_eq!(body["usage"]["output_tokens"], 8);
}

#[tokio::test]
async fn native_messages_streaming_emits_anthropic_sse_events() {
    let mock_router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let sse = concat!(
                "data: {\"id\":\"chatcmpl_s1\",\"object\":\"chat.completion.chunk\",\"created\":1730000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"chatcmpl_s1\",\"object\":\"chat.completion.chunk\",\"created\":1730000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
                "data: [DONE]\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from(Bytes::from_static(sse.as_bytes())))
                .expect("build sse response")
        }),
    );

    let base_url = spawn_mock_upstream(mock_router).await;
    let (state, _) = state_with_openai(base_url, false).await;
    let app = build_router_with_state(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "openai/gpt-4o-mini",
                "max_tokens": 128,
                "stream": true,
                "messages": [{ "role": "user", "content": "Say hi" }]
            })
            .to_string(),
        ))
        .expect("build request");

    let response = app.oneshot(req).await.expect("execute request");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    let text = String::from_utf8(bytes.to_vec()).expect("valid utf8");

    assert!(text.contains("event: message_start\n"));
    assert!(text.contains("event: content_block_start\n"));
    assert!(text.contains("\"text_delta\""));
    assert!(text.contains("Hello "));
    assert!(text.contains("world!"));
    assert!(text.contains("event: content_block_stop\n"));
    assert!(text.contains("event: message_delta\n"));
    assert!(text.contains("\"end_turn\""));
    assert!(text.contains("\"output_tokens\":2"));
    assert!(text.contains("event: message_stop\n"));
}

#[tokio::test]
async fn native_messages_rejects_missing_virtual_key_when_required() {
    let base_url = spawn_mock_upstream(Router::new()).await;
    let (state, _) = state_with_openai(base_url, true).await;
    let app = build_router_with_state(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "openai/gpt-4o-mini",
                "max_tokens": 64,
                "messages": [{ "role": "user", "content": "Hi" }]
            })
            .to_string(),
        ))
        .expect("build request");

    let response = app.oneshot(req).await.expect("execute request");
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}
