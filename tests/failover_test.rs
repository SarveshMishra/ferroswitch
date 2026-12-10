use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, Request, StatusCode},
    response::IntoResponse,
    routing::post,
    Json, Router,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

use ferroswitch::{
    config::{
        ApiKeyConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind, RoutingConfig,
    },
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider, routing::KeyPool},
    server::{build_router_with_state, AppState},
};

#[derive(Clone, Default)]
struct MockUpstreamState {
    seen_auths: Arc<Mutex<Vec<String>>>,
    calls: Arc<AtomicUsize>,
}

async fn spawn_key_aware_upstream() -> (String, MockUpstreamState) {
    let state = MockUpstreamState::default();
    let router = Router::new()
        .route(
            "/chat/completions",
            post(
                |State(mock): State<MockUpstreamState>, headers: HeaderMap| async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default()
                        .to_string();
                    mock.calls.fetch_add(1, Ordering::SeqCst);
                    if let Ok(mut guard) = mock.seen_auths.lock() {
                        guard.push(auth.clone());
                    }

                    if auth == "Bearer key-rate-limited" {
                        return (
                            StatusCode::TOO_MANY_REQUESTS,
                            Json(json!({
                                "error": {
                                    "message": "rate limit exceeded",
                                    "type": "rate_limit_error"
                                }
                            })),
                        )
                            .into_response();
                    }

                    if auth == "Bearer key-bad-request" {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({
                                "error": {
                                    "message": "invalid prompt",
                                    "type": "invalid_request_error"
                                }
                            })),
                        )
                            .into_response();
                    }

                    if auth == "Bearer key-primary-down" {
                        return (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({
                                "error": {
                                    "message": "primary overloaded",
                                    "type": "server_error"
                                }
                            })),
                        )
                            .into_response();
                    }

                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-failover",
                            "object": "chat.completion",
                            "created": 1700000000u64,
                            "model": "gpt-4o-mini",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": format!("ok via {auth}")
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": {
                                "prompt_tokens": 5,
                                "completion_tokens": 4,
                                "total_tokens": 9
                            }
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock");
    });

    (format!("http://{addr}"), state)
}

fn no_proxy_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("no-proxy client")
}

async fn send_chat(router: &Router, model: &str) -> (StatusCode, Value) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request");
    let resp = router.clone().oneshot(req).await.expect("router oneshot");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let json: Value = serde_json::from_slice(&bytes).expect("json response");
    (status, json)
}

#[tokio::test]
async fn fails_over_across_keys_on_429_and_respects_cooldown() {
    let (base_url, mock) = spawn_key_aware_upstream().await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url),
            keys: vec![
                ApiKeyConfig {
                    id: Some("k-rl".to_string()),
                    value: "key-rate-limited".to_string(),
                    weight: 1000,
                    enabled: true,
                    ..ApiKeyConfig::default()
                },
                ApiKeyConfig {
                    id: Some("k-ok".to_string()),
                    value: "key-healthy".to_string(),
                    weight: 1,
                    enabled: true,
                    ..ApiKeyConfig::default()
                },
            ],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        },
    );

    let state = AppState {
        config: ConfigStore::new(GatewayConfig {
            routing: RoutingConfig {
                max_retries: 2,
                key_cooldown_secs: 60,
                retry_backoff_ms: 0,
            },
            providers,
            ..GatewayConfig::default()
        }),
        openai: OpenAiProvider::with_client(no_proxy_client()),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: KeyPool::new(),
        store: ferroswitch::store::VirtualKeyStore::in_memory_lazy(),
        rate_limiter: ferroswitch::auth::RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    };
    let router = build_router_with_state(state);

    let (status, payload) = send_chat(&router, "gpt-4o-mini").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        payload["choices"][0]["message"]["content"],
        "ok via Bearer key-healthy"
    );

    // Second request should go directly to key-healthy because key-rate-limited is in cooldown.
    let calls_before = mock.calls.load(Ordering::SeqCst);
    let (status2, payload2) = send_chat(&router, "gpt-4o-mini").await;
    assert_eq!(status2, StatusCode::OK);
    assert_eq!(
        payload2["choices"][0]["message"]["content"],
        "ok via Bearer key-healthy"
    );
    assert_eq!(mock.calls.load(Ordering::SeqCst) - calls_before, 1);
}

#[tokio::test]
async fn fails_over_to_fallback_provider_on_503() {
    let (base_url, mock) = spawn_key_aware_upstream().await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "primary".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url.clone()),
            keys: vec![ApiKeyConfig {
                value: "key-primary-down".to_string(),
                weight: 1,
                enabled: true,
                ..ApiKeyConfig::default()
            }],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: vec!["backup".to_string()],
            timeout_secs: Some(5),
            enabled: true,
        },
    );
    providers.insert(
        "backup".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url),
            keys: vec![ApiKeyConfig {
                value: "key-backup-ok".to_string(),
                weight: 1,
                enabled: true,
                ..ApiKeyConfig::default()
            }],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        },
    );

    let state = AppState {
        config: ConfigStore::new(GatewayConfig {
            routing: RoutingConfig {
                max_retries: 2,
                key_cooldown_secs: 30,
                retry_backoff_ms: 0,
            },
            providers,
            ..GatewayConfig::default()
        }),
        openai: OpenAiProvider::with_client(no_proxy_client()),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: KeyPool::new(),
        store: ferroswitch::store::VirtualKeyStore::in_memory_lazy(),
        rate_limiter: ferroswitch::auth::RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    };
    let router = build_router_with_state(state);

    let (status, payload) = send_chat(&router, "primary/gpt-4o-mini").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        payload["choices"][0]["message"]["content"],
        "ok via Bearer key-backup-ok"
    );

    let seen = mock.seen_auths.lock().expect("lock").clone();
    assert_eq!(
        seen,
        vec![
            "Bearer key-primary-down".to_string(),
            "Bearer key-backup-ok".to_string()
        ]
    );
}

#[tokio::test]
async fn does_not_retry_non_retryable_400_error() {
    let (base_url, mock) = spawn_key_aware_upstream().await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "primary".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url.clone()),
            keys: vec![ApiKeyConfig {
                value: "key-bad-request".to_string(),
                weight: 1,
                enabled: true,
                ..ApiKeyConfig::default()
            }],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: vec!["backup".to_string()],
            timeout_secs: Some(5),
            enabled: true,
        },
    );
    providers.insert(
        "backup".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(base_url),
            keys: vec![ApiKeyConfig {
                value: "key-healthy".to_string(),
                weight: 1,
                enabled: true,
                ..ApiKeyConfig::default()
            }],
            models: vec!["gpt-4o-mini".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        },
    );

    let router = build_router_with_state(AppState {
        config: ConfigStore::new(GatewayConfig {
            routing: RoutingConfig {
                max_retries: 3,
                key_cooldown_secs: 30,
                retry_backoff_ms: 0,
            },
            providers,
            ..GatewayConfig::default()
        }),
        openai: OpenAiProvider::with_client(no_proxy_client()),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: KeyPool::new(),
        store: ferroswitch::store::VirtualKeyStore::in_memory_lazy(),
        rate_limiter: ferroswitch::auth::RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    });

    let (status, payload) = send_chat(&router, "primary/gpt-4o-mini").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(payload["error"]["message"], "invalid prompt");
    assert_eq!(mock.calls.load(Ordering::SeqCst), 1);
}
