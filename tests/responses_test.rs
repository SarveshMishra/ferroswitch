use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    response::IntoResponse,
    routing::post,
    Json, Router,
};
use bytes::Bytes;
use ferroswitch::{
    config::{
        ApiKeyConfig, AuthConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind,
        RoutingConfig,
    },
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider},
    schema::ResponseObject,
    server::{build_router_with_state, AppState},
    store::{CreateVirtualKeyRequest, VirtualKeyStore},
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::{net::TcpListener, sync::Mutex};
use tower::ServiceExt;

async fn test_state(config: GatewayConfig) -> AppState {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build no-proxy test client");
    let store = VirtualKeyStore::connect("sqlite::memory:").await.unwrap();
    let mut state = AppState::with_store(ConfigStore::new(config), store);
    state.openai = OpenAiProvider::with_client(client.clone());
    state.anthropic = AnthropicProvider::with_client(client);
    state
}

type RecordedRequests = Arc<Mutex<Vec<(Value, Option<String>)>>>;

#[derive(Clone, Default)]
struct MockOpenAiState {
    requests: RecordedRequests,
    fail_first_429: Arc<AtomicUsize>,
}

async fn spawn_mock_openai(fail_first: usize) -> (SocketAddr, MockOpenAiState) {
    let state = MockOpenAiState {
        requests: Arc::new(Mutex::new(Vec::new())),
        fail_first_429: Arc::new(AtomicUsize::new(fail_first)),
    };

    let app = Router::new()
        .route(
            "/v1/responses",
            post(
                |axum::extract::State(st): axum::extract::State<MockOpenAiState>,
                 headers: axum::http::HeaderMap,
                 Json(body): Json<Value>| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(ToOwned::to_owned);
                    st.requests.lock().await.push((body.clone(), auth));

                    if st.fail_first_429.load(Ordering::SeqCst) > 0 {
                        st.fail_first_429.fetch_sub(1, Ordering::SeqCst);
                        return (
                            StatusCode::TOO_MANY_REQUESTS,
                            Json(json!({
                                "error": {
                                    "message": "rate limited",
                                    "type": "rate_limit_error",
                                    "code": "rate_limit_exceeded"
                                }
                            })),
                        )
                            .into_response();
                    }

                    if body.get("stream").and_then(Value::as_bool) == Some(true) {
                        let sse = concat!(
                            "event: response.created\n",
                            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_stream_1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n",
                            "event: response.output_text.delta\n",
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello \"}\n\n",
                            "event: response.completed\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_stream_1\",\"object\":\"response\",\"status\":\"completed\"}}\n\n"
                        );
                        return (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            sse,
                        )
                            .into_response();
                    }

                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "resp_openai_1",
                            "object": "response",
                            "created_at": 1730000100u64,
                            "status": "completed",
                            "model": body["model"].as_str().unwrap_or("gpt-4o-mini"),
                            "output": [
                                {
                                    "type": "message",
                                    "id": "msg_1",
                                    "status": "completed",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "Hello from Responses API!",
                                            "annotations": []
                                        }
                                    ]
                                }
                            ],
                            "usage": {
                                "input_tokens": 11,
                                "output_tokens": 6,
                                "total_tokens": 17
                            }
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, state)
}

async fn spawn_mock_anthropic() -> SocketAddr {
    let app = Router::new().route(
        "/v1/messages",
        post(|Json(body): Json<Value>| async move {
            if body.get("stream").and_then(Value::as_bool) == Some(true) {
                let sse = concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ant_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-3-5-sonnet-20241022\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":9,\"output_tokens\":0}}}\n\n",
                    "event: content_block_start\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi \"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":4}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                );
                return (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    sse,
                )
                    .into_response();
            }

            (
                StatusCode::OK,
                Json(json!({
                    "id": "msg_ant_sync",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"].as_str().unwrap_or("claude-3-5-sonnet-20241022"),
                    "content": [{ "type": "text", "text": "Translated from Anthropic" }],
                    "stop_reason": "end_turn",
                    "usage": { "input_tokens": 12, "output_tokens": 8 }
                })),
            )
                .into_response()
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

#[tokio::test]
async fn openai_responses_with_failover_and_metrics() {
    let (addr, mock_state) = spawn_mock_openai(1).await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            enabled: true,
            base_url: Some(format!("http://{addr}/v1")),
            keys: vec![
                ApiKeyConfig {
                    id: Some("k1".to_string()),
                    value: "sk-bad".to_string(),
                    weight: 100,
                    models: vec![],
                    enabled: true,
                },
                ApiKeyConfig {
                    id: Some("k2".to_string()),
                    value: "sk-good".to_string(),
                    weight: 1,
                    models: vec![],
                    enabled: true,
                },
            ],
            ..Default::default()
        },
    );

    let state = test_state(GatewayConfig {
        routing: RoutingConfig {
            max_retries: 2,
            ..RoutingConfig::default()
        },
        providers,
        ..GatewayConfig::default()
    })
    .await;
    let app = build_router_with_state(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "openai/gpt-4o-mini",
                "instructions": "Be brief.",
                "input": "Say hello"
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let parsed: ResponseObject = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(parsed.id, "resp_openai_1");
    assert_eq!(parsed.status, "completed");
    assert_eq!(parsed.usage.as_ref().map(|u| u.total_tokens), Some(17));

    let recorded = mock_state.requests.lock().await;
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].1.as_deref(), Some("Bearer sk-bad"));
    assert_eq!(recorded[1].1.as_deref(), Some("Bearer sk-good"));

    let metrics_resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_text.contains("ferroswitch_tokens_total"));
}

#[tokio::test]
async fn openai_responses_streaming_passthrough() {
    let (addr, _) = spawn_mock_openai(0).await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            enabled: true,
            base_url: Some(format!("http://{addr}/v1")),
            keys: vec![ApiKeyConfig {
                id: Some("k1".to_string()),
                value: "sk-good".to_string(),
                weight: 100,
                models: vec![],
                enabled: true,
            }],
            ..Default::default()
        },
    );

    let state = test_state(GatewayConfig {
        providers,
        ..GatewayConfig::default()
    })
    .await;
    let app = build_router_with_state(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "gpt-4o-mini",
                "input": "Stream please",
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(text.contains("event: response.output_text.delta"));
    assert!(text.contains("event: response.completed"));
}

#[tokio::test]
async fn anthropic_responses_sync_and_streaming_translation() {
    let addr = spawn_mock_anthropic().await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "anthropic".to_string(),
        ProviderConfig {
            kind: ProviderKind::Anthropic,
            enabled: true,
            base_url: Some(format!("http://{addr}/v1")),
            keys: vec![ApiKeyConfig {
                id: Some("ant".to_string()),
                value: "sk-ant".to_string(),
                weight: 100,
                models: vec![],
                enabled: true,
            }],
            ..Default::default()
        },
    );

    let state = test_state(GatewayConfig {
        providers,
        ..GatewayConfig::default()
    })
    .await;
    let app = build_router_with_state(state);

    // Non-streaming translation
    let sync_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "anthropic/claude-3-5-sonnet-20241022",
                "input": "Hello"
            })
            .to_string(),
        ))
        .unwrap();

    let sync_resp = app.clone().oneshot(sync_req).await.unwrap();
    assert_eq!(sync_resp.status(), StatusCode::OK);
    let bytes: Bytes = sync_resp.into_body().collect().await.unwrap().to_bytes();
    let parsed: ResponseObject = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.status, "completed");
    assert_eq!(parsed.usage.as_ref().map(|u| u.total_tokens), Some(20));

    // Streaming translation
    let stream_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "anthropic/claude-3-5-sonnet-20241022",
                "input": "Hello",
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    let stream_resp = app.oneshot(stream_req).await.unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        stream_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("event: response.created"));
    assert!(sse_text.contains("event: response.output_text.delta"));
    assert!(sse_text.contains("Hi "));
    assert!(sse_text.contains("Claude"));
    assert!(sse_text.contains("event: response.completed"));
}

#[tokio::test]
async fn responses_enforces_virtual_key_auth() {
    let (addr, _) = spawn_mock_openai(0).await;
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            enabled: true,
            base_url: Some(format!("http://{addr}/v1")),
            keys: vec![ApiKeyConfig {
                id: Some("k1".to_string()),
                value: "sk-good".to_string(),
                weight: 100,
                models: vec![],
                enabled: true,
            }],
            ..Default::default()
        },
    );

    let state = test_state(GatewayConfig {
        auth: AuthConfig {
            require_virtual_key: true,
            admin_token: Some("adm".to_string()),
        },
        providers,
        ..GatewayConfig::default()
    })
    .await;

    let created = state
        .store
        .create_key(CreateVirtualKeyRequest {
            name: "resp-client".to_string(),
            allowed_models: vec!["openai/gpt-4o-mini".to_string()],
            rpm_limit: None,
            tpm_limit: None,
            token_budget: None,
            spend_budget_usd: None,
            expires_at: None,
        })
        .await
        .unwrap();

    let app = build_router_with_state(state);

    let unauth_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "model": "openai/gpt-4o-mini", "input": "hi" }).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(unauth_req).await.unwrap().status(),
        StatusCode::UNAUTHORIZED
    );

    let auth_req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::AUTHORIZATION, format!("Bearer {}", created.key))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({ "model": "openai/gpt-4o-mini", "input": "hi" }).to_string(),
        ))
        .unwrap();
    assert_eq!(
        app.oneshot(auth_req).await.unwrap().status(),
        StatusCode::OK
    );
}
