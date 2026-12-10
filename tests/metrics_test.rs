use std::collections::BTreeMap;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    routing::post,
    Json, Router,
};
use ferroswitch::{
    auth::RateLimiter,
    config::{ApiKeyConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind},
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider, routing::KeyPool},
    server::{build_router_with_state, AppState},
    store::VirtualKeyStore,
    telemetry::MetricsRegistry,
};
use http_body_util::BodyExt;
use serde_json::json;
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_openai(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock upstream");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock");
    });
    format!("http://{addr}/v1")
}

#[tokio::test]
async fn metrics_endpoint_exposes_requests_latency_and_tokens() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(json!({
                "id": "chatcmpl-metrics-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "pong" },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 18,
                    "total_tokens": 30
                }
            }))
        }),
    );
    let base_url = spawn_mock_openai(upstream).await;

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
                id: Some("k1".to_string()),
                value: "sk-test-1".to_string(),
                weight: 1,
                enabled: true,
                models: Vec::new(),
            }],
        },
    );

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy client");
    let state = AppState {
        config: ConfigStore::new(GatewayConfig {
            providers,
            ..GatewayConfig::default()
        }),
        openai: OpenAiProvider::with_client(client),
        anthropic: AnthropicProvider::new(),
        gemini: ferroswitch::providers::gemini::GeminiProvider::new(),
        key_pool: KeyPool::new(),
        store: VirtualKeyStore::in_memory_lazy(),
        rate_limiter: RateLimiter::new(),
        metrics: MetricsRegistry::new(),
        mcp: ferroswitch::mcp::McpGateway::new(),
    };
    let app = build_router_with_state(state);

    // Successful chat completion request
    let ok_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "ping"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("execute request");
    assert_eq!(ok_res.status(), StatusCode::OK);

    // Failed request (unknown model -> 503 Service Unavailable)
    let err_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "unknown-model",
                        "messages": [{"role": "user", "content": "ping"}]
                    })
                    .to_string(),
                ))
                .expect("build error request"),
        )
        .await
        .expect("execute error request");
    assert_eq!(err_res.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Scrape /metrics
    let metrics_res = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/metrics")
                .body(Body::empty())
                .expect("build metrics request"),
        )
        .await
        .expect("execute metrics request");

    assert_eq!(metrics_res.status(), StatusCode::OK);
    let content_type = metrics_res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.contains("text/plain; version=0.0.4"),
        "unexpected content-type: {content_type}"
    );

    let body_bytes = metrics_res
        .into_body()
        .collect()
        .await
        .expect("collect metrics body")
        .to_bytes();
    let body = String::from_utf8(body_bytes.to_vec()).expect("utf-8 metrics body");

    assert!(body.contains(
        "ferroswitch_requests_total{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\"} 1"
    ));
    assert!(body.contains(
        "ferroswitch_requests_total{provider=\"gateway\",model=\"unknown-model\",status=\"503\"} 1"
    ));
    assert!(body.contains(
        "ferroswitch_request_duration_seconds_bucket{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\",le=\"+Inf\"} 1"
    ));
    assert!(body.contains(
        "ferroswitch_request_duration_seconds_count{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\"} 1"
    ));
    assert!(body.contains(
        "ferroswitch_tokens_total{provider=\"openai\",model=\"gpt-4o-mini\",type=\"prompt\"} 12"
    ));
    assert!(body.contains(
        "ferroswitch_tokens_total{provider=\"openai\",model=\"gpt-4o-mini\",type=\"completion\"} 18"
    ));
}
