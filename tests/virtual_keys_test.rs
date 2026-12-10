use std::collections::BTreeMap;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    routing::post,
    Json, Router,
};
use ferroswitch::{
    auth::RateLimiter,
    config::{ApiKeyConfig, AuthConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind},
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider, routing::KeyPool},
    server::{build_router_with_state, AppState},
    store::VirtualKeyStore,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_openai(total_tokens: u32) -> String {
    let app = Router::new().route(
        "/chat/completions",
        post(move || async move {
            Json(json!({
                "id": "chatcmpl-vk-test",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "ok" },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": total_tokens.saturating_sub(10),
                    "total_tokens": total_tokens
                }
            }))
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock openai");
    let addr = listener.local_addr().expect("mock addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn no_proxy_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy client")
}

async fn setup_router(
    upstream_url: String,
    require_virtual_key: bool,
    admin_token: Option<&str>,
) -> (Router, VirtualKeyStore) {
    let store = VirtualKeyStore::connect("sqlite::memory:")
        .await
        .expect("connect sqlite");

    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            base_url: Some(upstream_url),
            keys: vec![ApiKeyConfig {
                id: Some("upstream-1".to_string()),
                value: "sk-upstream".to_string(),
                weight: 1,
                models: Vec::new(),
                enabled: true,
            }],
            models: vec!["gpt-4o-mini".to_string(), "gpt-4o".to_string()],
            fallbacks: Vec::new(),
            timeout_secs: None,
            enabled: true,
        },
    );

    let config = ConfigStore::new(GatewayConfig {
        auth: AuthConfig {
            require_virtual_key,
            admin_token: admin_token.map(str::to_string),
        },
        providers,
        ..GatewayConfig::default()
    });

    let state = AppState {
        config,
        openai: OpenAiProvider::with_client(no_proxy_client()),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: KeyPool::new(),
        store: store.clone(),
        rate_limiter: RateLimiter::new(),
        metrics: ferroswitch::telemetry::MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    };

    (build_router_with_state(state), store)
}

async fn send_json(
    router: &Router,
    method: &str,
    uri: &str,
    bearer: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(token) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let req_body = match body {
        Some(json_val) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(json_val.to_string())
        }
        None => Body::empty(),
    };

    let response = router
        .clone()
        .oneshot(builder.body(req_body).expect("build request"))
        .await
        .expect("router response");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let payload = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("valid json response")
    };
    (status, payload)
}

#[tokio::test]
async fn admin_crud_and_token_protection() {
    let upstream = spawn_mock_openai(20).await;
    let (router, _) = setup_router(upstream, true, Some("admin-secret")).await;

    // Missing admin token -> 401
    let (status, _) = send_json(&router, "GET", "/admin/keys", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Invalid create payload -> 400
    let (status, _) = send_json(
        &router,
        "POST",
        "/admin/keys",
        Some("admin-secret"),
        Some(json!({ "name": "   " })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Create key -> 201
    let (status, created) = send_json(
        &router,
        "POST",
        "/admin/keys",
        Some("admin-secret"),
        Some(json!({
            "name": "service-a",
            "rpm_limit": 10,
            "allowed_models": ["gpt-4o-mini"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let key_id = created["id"].as_str().expect("id").to_string();
    assert!(created["key"].as_str().expect("raw key").starts_with("fs-vk-"));

    // List -> 200
    let (status, list) = send_json(&router, "GET", "/admin/keys", Some("admin-secret"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list.as_array().expect("array").len(), 1);

    // Patch -> 200
    let (status, updated) = send_json(
        &router,
        "PATCH",
        &format!("/admin/keys/{key_id}"),
        Some("admin-secret"),
        Some(json!({ "enabled": false })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["enabled"], false);

    // Get -> 200
    let (status, fetched) = send_json(
        &router,
        "GET",
        &format!("/admin/keys/{key_id}"),
        Some("admin-secret"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["name"], "service-a");

    // Delete -> 204
    let (status, _) = send_json(
        &router,
        "DELETE",
        &format!("/admin/keys/{key_id}"),
        Some("admin-secret"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn bearer_auth_model_restriction_and_rate_limit() {
    let upstream = spawn_mock_openai(15).await;
    let (router, _) = setup_router(upstream, true, None).await;

    // Missing bearer token -> 401
    let (status, _) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        None,
        Some(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Create a virtual key with rpm_limit = 1 and allowed_models = ["gpt-4o-mini"]
    let (status, created) = send_json(
        &router,
        "POST",
        "/admin/keys",
        None,
        Some(json!({
            "name": "limited-key",
            "rpm_limit": 1,
            "allowed_models": ["gpt-4o-mini"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let raw_key = created["key"].as_str().expect("raw key").to_string();
    let key_id = created["id"].as_str().expect("id").to_string();

    // Disallowed model -> 403
    let (status, _) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(&raw_key),
        Some(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // Allowed model -> 200
    let (status, _) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(&raw_key),
        Some(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Verify usage persisted
    let (status, fetched) = send_json(&router, "GET", &format!("/admin/keys/{key_id}"), None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["tokens_used"], 15);

    // Second request within 60s hits rpm_limit = 1 -> 429
    let (status, err_body) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(&raw_key),
        Some(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi again"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(err_body["error"]["type"], "rate_limit_exceeded");
}

#[tokio::test]
async fn token_budget_exhaustion_blocks_subsequent_requests() {
    let upstream = spawn_mock_openai(25).await;
    let (router, _) = setup_router(upstream, true, None).await;

    let (status, created) = send_json(
        &router,
        "POST",
        "/admin/keys",
        None,
        Some(json!({
            "name": "budget-key",
            "token_budget": 20
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let raw_key = created["key"].as_str().expect("raw key").to_string();

    // First request succeeds and records 25 tokens (>= 20 budget)
    let (status, _) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(&raw_key),
        Some(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Second request is rejected due to exhausted token budget
    let (status, err_body) = send_json(
        &router,
        "POST",
        "/v1/chat/completions",
        Some(&raw_key),
        Some(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi again"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(err_body["error"]["type"], "insufficient_quota");
}
