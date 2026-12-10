use std::fs;
use std::path::PathBuf;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

use ferroswitch::{
    config::{ConfigStore, GatewayConfig},
    server::{build_router_with_state, AppState},
    store::VirtualKeyStore,
};

struct TempConfigFile {
    path: PathBuf,
}

impl TempConfigFile {
    fn new(name: &str, contents: &str) -> Self {
        let unique = format!(
            "ferroswitch-{name}-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system time")
                .as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        fs::write(&path, contents).expect("write temp config");
        Self { path }
    }
}

impl Drop for TempConfigFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

async fn test_state_from_file(path: PathBuf) -> AppState {
    let (config, source_path) =
        GatewayConfig::load_with_source(Some(&path)).expect("load temp config");
    let store = ConfigStore::with_source_path(config, source_path);
    let vk_store = VirtualKeyStore::connect("sqlite::memory:")
        .await
        .expect("sqlite memory store");
    AppState::with_store(store, vk_store)
}

#[tokio::test]
async fn admin_reload_updates_models_and_enforces_auth() {
    let initial_toml = r#"
        [auth]
        admin_token = "admin-secret"

        [providers.openai]
        kind = "openai"
        models = ["gpt-4o-mini"]

        [[providers.openai.keys]]
        id = "primary"
        value = "sk-test-1"
    "#;
    let file = TempConfigFile::new("reload-ok", initial_toml);
    let state = test_state_from_file(file.path.clone()).await;
    let app = build_router_with_state(state);

    // Unauthorized reload fails.
    let unauth_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/admin/reload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

    // Update TOML on disk with a new provider/model.
    let updated_toml = r#"
        [auth]
        admin_token = "admin-secret"

        [providers.openai]
        kind = "openai"
        models = ["gpt-4o-mini", "gpt-4o"]

        [[providers.openai.keys]]
        id = "primary"
        value = "sk-test-1"

        [providers.anthropic]
        kind = "anthropic"
        models = ["claude-3-5-sonnet-20241022"]

        [[providers.anthropic.keys]]
        id = "ant-1"
        value = "sk-ant-1"
    "#;
    fs::write(&file.path, updated_toml).expect("update temp config");

    let reload_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/admin/reload")
                .header(header::AUTHORIZATION, "Bearer admin-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reload_resp.status(), StatusCode::OK);
    let reload_bytes = reload_resp.into_body().collect().await.unwrap().to_bytes();
    let reload_json: Value = serde_json::from_slice(&reload_bytes).unwrap();
    assert_eq!(reload_json["status"], "reloaded");
    assert_eq!(reload_json["providers"], 2);
    assert_eq!(
        reload_json["source"],
        file.path.display().to_string().as_str()
    );

    // Discovery endpoint immediately sees the reloaded models.
    let models_resp = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_bytes = models_resp.into_body().collect().await.unwrap().to_bytes();
    let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
    let ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"gpt-4o"));
    assert!(ids.contains(&"claude-3-5-sonnet-20241022"));
}

#[tokio::test]
async fn admin_reload_preserves_existing_config_on_invalid_toml() {
    let valid_toml = r#"
        [providers.openai]
        kind = "openai"
        models = ["gpt-4o-mini"]

        [[providers.openai.keys]]
        id = "primary"
        value = "sk-test-1"
    "#;
    let file = TempConfigFile::new("reload-invalid", valid_toml);
    let state = test_state_from_file(file.path.clone()).await;
    let app = build_router_with_state(state);

    fs::write(&file.path, "this is not = [valid toml").expect("write invalid toml");

    let reload_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/admin/reload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reload_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    // Original config remains active in ArcSwap.
    let models_resp = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_bytes = models_resp.into_body().collect().await.unwrap().to_bytes();
    let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
    assert_eq!(models_json["data"][0]["id"], "gpt-4o-mini");
}

#[tokio::test]
async fn admin_reload_without_source_path_returns_bad_request() {
    let store = ConfigStore::new(GatewayConfig::default());
    let vk_store = VirtualKeyStore::connect("sqlite::memory:")
        .await
        .expect("sqlite memory store");
    let state = AppState::with_store(store, vk_store);
    let app = build_router_with_state(state);

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/admin/reload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}
