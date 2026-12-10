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
    extract::{Path, State},
    http::{header, Request, StatusCode},
    routing::post,
    Json, Router,
};
use ferroswitch::{
    config::{
        ApiKeyConfig, AuthConfig, ConfigStore, GatewayConfig, ProviderConfig, ProviderKind,
        RoutingConfig,
    },
    providers::{gemini::GeminiProvider, openai::OpenAiProvider},
    schema::{EmbeddingResponse, ModelListResponse, ModelObject},
    server::{build_router_with_state, AppState},
    store::{CreateVirtualKeyRequest, VirtualKeyStore},
};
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
    state.gemini = GeminiProvider::with_client(client);
    state
}

type RecordedRequests = Arc<Mutex<Vec<(String, Value, Option<String>)>>>;

#[derive(Clone, Default)]
struct MockState {
    requests: RecordedRequests,
    fail_first_429: Arc<AtomicUsize>,
}

async fn spawn_mock_openai(fail_first: usize) -> (SocketAddr, MockState) {
    let state = MockState {
        requests: Arc::new(Mutex::new(Vec::new())),
        fail_first_429: Arc::new(AtomicUsize::new(fail_first)),
    };

    let app = Router::new()
        .route(
            "/v1/embeddings",
            post(
                |State(st): State<MockState>,
                 headers: axum::http::HeaderMap,
                 Json(body): Json<Value>| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    st.requests
                        .lock()
                        .await
                        .push(("/v1/embeddings".to_string(), body.clone(), auth));

                    if st.fail_first_429.load(Ordering::SeqCst) > 0 {
                        st.fail_first_429.fetch_sub(1, Ordering::SeqCst);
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

                    let model = body
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("text-embedding-3-small");

                    (
                        StatusCode::OK,
                        Json(json!({
                            "object": "list",
                            "data": [
                                {
                                    "object": "embedding",
                                    "index": 0,
                                    "embedding": [0.1, 0.2, 0.3]
                                }
                            ],
                            "model": model,
                            "usage": {
                                "prompt_tokens": 5,
                                "total_tokens": 5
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

async fn spawn_mock_gemini() -> (SocketAddr, MockState) {
    let state = MockState::default();

    let app = Router::new()
        .route(
            "/models/:action",
            post(
                |State(st): State<MockState>,
                 Path(action): Path<String>,
                 headers: axum::http::HeaderMap,
                 Json(body): Json<Value>| async move {
                    let key = headers
                        .get("x-goog-api-key")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    st.requests.lock().await.push((action.clone(), body, key));

                    if action.ends_with(":batchEmbedContents") {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "embeddings": [
                                    { "values": [0.11, 0.22] },
                                    { "values": [0.33, 0.44] }
                                ]
                            })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "embedding": {
                                    "values": [0.55, 0.66, 0.77]
                                }
                            })),
                        )
                    }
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

use axum::response::IntoResponse;

#[tokio::test]
async fn models_discovery_filters_disabled_providers_and_virtual_key_allowlist() {
    let mut providers = BTreeMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            enabled: true,
            base_url: None,
            keys: vec![ApiKeyConfig {
                value: "sk-test".to_string(),
                ..Default::default()
            }],
            models: vec![
                "gpt-4o".to_string(),
                "text-embedding-3-small".to_string(),
            ],
            ..Default::default()
        },
    );
    providers.insert(
        "anthropic".to_string(),
        ProviderConfig {
            kind: ProviderKind::Anthropic,
            enabled: true,
            base_url: None,
            keys: vec![ApiKeyConfig {
                value: "ant-test".to_string(),
                ..Default::default()
            }],
            models: vec!["claude-3-5-sonnet".to_string()],
            ..Default::default()
        },
    );
    providers.insert(
        "disabled-prov".to_string(),
        ProviderConfig {
            kind: ProviderKind::OpenAi,
            enabled: false,
            base_url: None,
            keys: vec![],
            models: vec!["hidden-model".to_string()],
            ..Default::default()
        },
    );

    let config = GatewayConfig {
        auth: AuthConfig {
            require_virtual_key: true,
            admin_token: None,
        },
        providers,
        ..Default::default()
    };

    let state = test_state(config).await;
    let created = state
        .store
        .create_key(CreateVirtualKeyRequest {
            name: "scoped".to_string(),
            allowed_models: vec!["gpt-4o".to_string()],
            token_budget: None,
            spend_budget_usd: None,
            rpm_limit: None,
            tpm_limit: None,
            expires_at: None,
        })
        .await
        .unwrap();

    let app = build_router_with_state(state);

    // Unauthorized without key
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // Filtered list for virtual key
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::AUTHORIZATION, format!("Bearer {}", created.key))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
    let list: ModelListResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(list.object, "list");
    assert_eq!(list.data.len(), 1);
    assert_eq!(list.data[0].id, "gpt-4o");
    assert_eq!(list.data[0].owned_by, "openai");

    // Lookup allowed model
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/gpt-4o")
                .header(header::AUTHORIZATION, format!("Bearer {}", created.key))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
    let model: ModelObject = serde_json::from_slice(&body).unwrap();
    assert_eq!(model.id, "gpt-4o");

    // Lookup disallowed or missing model -> 404
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models/claude-3-5-sonnet")
                .header(header::AUTHORIZATION, format!("Bearer {}", created.key))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn embeddings_openai_with_failover_and_metrics() {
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
                    value: "sk-first".to_string(),
                    weight: 100,
                    ..Default::default()
                },
                ApiKeyConfig {
                    value: "sk-second".to_string(),
                    weight: 1,
                    ..Default::default()
                },
            ],
            models: vec!["text-embedding-3-small".to_string()],
            ..Default::default()
        },
    );

    let config = GatewayConfig {
        routing: RoutingConfig {
            max_retries: 2,
            key_cooldown_secs: 30,
            retry_backoff_ms: 0,
        },
        providers,
        ..Default::default()
    };

    let state = test_state(config).await;
    let app = build_router_with_state(state.clone());

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "text-embedding-3-small",
                        "input": "hello world"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
    let parsed: EmbeddingResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.object, "list");
    assert_eq!(parsed.model, "text-embedding-3-small");
    assert_eq!(parsed.data.len(), 1);
    assert_eq!(parsed.usage.prompt_tokens, 5);

    let recorded = mock_state.requests.lock().await;
    assert_eq!(recorded.len(), 2);

    let metrics = state.metrics.render_prometheus();
    assert!(metrics.contains("text-embedding-3-small"));
}

#[tokio::test]
async fn embeddings_gemini_single_and_batch_translation() {
    let (addr, mock_state) = spawn_mock_gemini().await;

    let mut providers = BTreeMap::new();
    providers.insert(
        "gemini".to_string(),
        ProviderConfig {
            kind: ProviderKind::Gemini,
            enabled: true,
            base_url: Some(format!("http://{addr}")),
            keys: vec![ApiKeyConfig {
                value: "gem-key".to_string(),
                ..Default::default()
            }],
            models: vec!["text-embedding-004".to_string()],
            ..Default::default()
        },
    );

    let config = GatewayConfig {
        providers,
        ..Default::default()
    };

    let state = test_state(config).await;
    let app = build_router_with_state(state);

    // Single string -> embedContent
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "gemini/text-embedding-004",
                        "input": "hello gemini",
                        "dimensions": 256
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
    let parsed: EmbeddingResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.data.len(), 1);
    assert_eq!(parsed.data[0].embedding, json!([0.55, 0.66, 0.77]));

    // Array -> batchEmbedContents
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "text-embedding-004",
                        "input": ["first", "second"]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::OK, "body: {}", String::from_utf8_lossy(&body));
    let parsed: EmbeddingResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed.data.len(), 2);
    assert_eq!(parsed.data[1].index, 1);

    let recorded = mock_state.requests.lock().await;
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].0, "text-embedding-004:embedContent");
    assert_eq!(recorded[0].2.as_deref(), Some("gem-key"));
    assert_eq!(recorded[0].1["outputDimensionality"], 256);
    assert_eq!(recorded[1].0, "text-embedding-004:batchEmbedContents");
}

#[tokio::test]
async fn embeddings_rejects_anthropic_provider() {
    let mut providers = BTreeMap::new();
    providers.insert(
        "anthropic".to_string(),
        ProviderConfig {
            kind: ProviderKind::Anthropic,
            enabled: true,
            base_url: None,
            keys: vec![ApiKeyConfig {
                value: "ant-key".to_string(),
                ..Default::default()
            }],
            models: vec!["claude-3-5-sonnet".to_string()],
            ..Default::default()
        },
    );

    let config = GatewayConfig {
        providers,
        ..Default::default()
    };

    let state = test_state(config).await;
    let app = build_router_with_state(state);

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "claude-3-5-sonnet",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}
