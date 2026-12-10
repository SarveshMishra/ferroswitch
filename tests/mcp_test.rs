use std::collections::BTreeMap;

use axum::{
    body::Body,
    http::{header, HeaderMap, Request, StatusCode},
    routing::post,
    Json, Router,
};
use ferroswitch::{
    auth::RateLimiter,
    config::{ConfigStore, GatewayConfig, McpServerConfig},
    mcp::McpGateway,
    providers::{anthropic::AnthropicProvider, openai::OpenAiProvider, routing::KeyPool},
    server::{build_router_with_state, AppState},
    store::VirtualKeyStore,
    telemetry::MetricsRegistry,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_mcp(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock mcp");
    let addr = listener.local_addr().expect("mock local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve mock mcp");
    });
    format!("http://{addr}/mcp")
}

fn test_state(mcp_servers: BTreeMap<String, McpServerConfig>) -> AppState {
    let config = GatewayConfig {
        mcp_servers,
        ..GatewayConfig::default()
    };
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest no_proxy client");

    AppState {
        config: ConfigStore::new(config),
        openai: OpenAiProvider::with_client(client.clone()),
        anthropic: AnthropicProvider::with_client(client.clone()),
        gemini: ferroswitch::providers::gemini::GeminiProvider::with_client(client.clone()),
        key_pool: KeyPool::new(),
        store: VirtualKeyStore::in_memory_lazy(),
        rate_limiter: RateLimiter::new(),
        metrics: MetricsRegistry::new(),
        mcp: McpGateway::with_client(client),
    }
}

#[tokio::test]
async fn mcp_json_rpc_discovery_and_execution_routes_across_servers() {
    let weather_mock = Router::new().route(
        "/mcp",
        post(|headers: HeaderMap, Json(req): Json<Value>| async move {
            let auth = headers
                .get("x-mcp-token")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            assert_eq!(auth, "weather-secret");

            let id = req.get("id").cloned().unwrap_or(json!(1));
            match req["method"].as_str().unwrap_or("") {
                "tools/list" => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            { "name": "get_forecast", "description": "Fetch weather" },
                            { "name": "hidden_tool", "description": "Filtered out" }
                        ]
                    }
                })),
                "tools/call" => {
                    assert_eq!(req["params"]["name"], "get_forecast");
                    let city = req["params"]["arguments"]["city"]
                        .as_str()
                        .unwrap_or("unknown");
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Sunny in {city}") }],
                            "isError": false
                        }
                    }))
                }
                other => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("unknown method {other}") }
                })),
            }
        }),
    );

    let docs_mock = Router::new().route(
        "/mcp",
        post(|Json(req): Json<Value>| async move {
            let id = req.get("id").cloned().unwrap_or(json!(1));
            match req["method"].as_str().unwrap_or("") {
                "tools/list" => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "tools": [
                            { "name": "search_docs", "description": "Search docs" }
                        ]
                    }
                })),
                "tools/call" => {
                    assert_eq!(req["params"]["name"], "search_docs");
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": "Matched 3 docs" }],
                            "isError": false
                        }
                    }))
                }
                _ => Json(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
            }
        }),
    );

    let weather_url = spawn_mock_mcp(weather_mock).await;
    let docs_url = spawn_mock_mcp(docs_mock).await;

    let mut weather_headers = BTreeMap::new();
    weather_headers.insert("x-mcp-token".to_string(), "weather-secret".to_string());

    let mut servers = BTreeMap::new();
    servers.insert(
        "weather".to_string(),
        McpServerConfig {
            url: weather_url,
            headers: weather_headers,
            tools_to_execute: vec!["get_forecast".to_string()],
            timeout_secs: Some(5),
            enabled: true,
        },
    );
    servers.insert(
        "docs".to_string(),
        McpServerConfig {
            url: docs_url,
            headers: BTreeMap::new(),
            tools_to_execute: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        },
    );

    let app = build_router_with_state(test_state(servers));

    // 1. initialize
    let init_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize" }).to_string(),
                ))
                .expect("build init request"),
        )
        .await
        .expect("init response");
    assert_eq!(init_resp.status(), StatusCode::OK);
    let init_bytes = init_resp.into_body().collect().await.unwrap().to_bytes();
    let init_json: Value = serde_json::from_slice(&init_bytes).unwrap();
    assert_eq!(init_json["result"]["serverInfo"]["name"], "ferroswitch");

    // 2. tools/list
    let list_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
                ))
                .expect("build list request"),
        )
        .await
        .expect("list response");
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_bytes = list_resp.into_body().collect().await.unwrap().to_bytes();
    let list_json: Value = serde_json::from_slice(&list_bytes).unwrap();
    let names: Vec<&str> = list_json["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"weather/get_forecast"));
    assert!(names.contains(&"docs/search_docs"));
    assert!(!names.contains(&"weather/hidden_tool"));

    // 3. tools/call allowed tool
    let call_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "weather/get_forecast",
                            "arguments": { "city": "Tokyo" }
                        }
                    })
                    .to_string(),
                ))
                .expect("build call request"),
        )
        .await
        .expect("call response");
    assert_eq!(call_resp.status(), StatusCode::OK);
    let call_bytes = call_resp.into_body().collect().await.unwrap().to_bytes();
    let call_json: Value = serde_json::from_slice(&call_bytes).unwrap();
    assert_eq!(
        call_json["result"]["content"][0]["text"],
        "Sunny in Tokyo"
    );

    // 4. tools/call disallowed tool
    let blocked_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": { "name": "weather/hidden_tool", "arguments": {} }
                    })
                    .to_string(),
                ))
                .expect("build blocked request"),
        )
        .await
        .expect("blocked response");
    let blocked_bytes = blocked_resp.into_body().collect().await.unwrap().to_bytes();
    let blocked_json: Value = serde_json::from_slice(&blocked_bytes).unwrap();
    assert_eq!(blocked_json["error"]["code"], -32602);

    // 5. REST POST /v1/mcp/tool/execute with explicit server
    let rest_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/mcp/tool/execute")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "server": "docs",
                        "name": "search_docs",
                        "arguments": { "q": "failover" }
                    })
                    .to_string(),
                ))
                .expect("build rest request"),
        )
        .await
        .expect("rest response");
    assert_eq!(rest_resp.status(), StatusCode::OK);
    let rest_bytes = rest_resp.into_body().collect().await.unwrap().to_bytes();
    let rest_json: Value = serde_json::from_slice(&rest_bytes).unwrap();
    assert_eq!(rest_json["server"], "docs");
    assert_eq!(rest_json["tool"], "search_docs");
    assert_eq!(
        rest_json["result"]["content"][0]["text"],
        "Matched 3 docs"
    );

    // 6. REST POST /v1/mcp/tool/execute with unknown server returns 404
    let missing_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/mcp/tool/execute")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "name": "unknown/tool", "arguments": {} }).to_string(),
                ))
                .expect("build missing request"),
        )
        .await
        .expect("missing response");
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);
}

#[test]
fn parses_and_expands_mcp_server_toml_config() {
    let toml = r#"
[mcp_servers.weather]
url = "${MCP_WEATHER_URL}"
tools_to_execute = ["get_forecast"]
timeout_secs = 15

[mcp_servers.weather.headers]
Authorization = "Bearer ${MCP_WEATHER_TOKEN}"
"#;

    let cfg = GatewayConfig::from_toml_str_with(toml, &|key| match key {
        "MCP_WEATHER_URL" => Some("https://mcp.example.com/rpc".to_string()),
        "MCP_WEATHER_TOKEN" => Some("tok-123".to_string()),
        _ => None,
    })
    .expect("valid mcp toml config");

    let weather = cfg.mcp_servers.get("weather").expect("weather entry");
    assert_eq!(weather.url, "https://mcp.example.com/rpc");
    assert_eq!(
        weather.headers.get("Authorization").map(String::as_str),
        Some("Bearer tok-123")
    );
    assert_eq!(weather.tools_to_execute, vec!["get_forecast".to_string()]);
    assert_eq!(weather.timeout_secs, Some(15));
}
