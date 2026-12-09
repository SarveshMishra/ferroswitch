use std::collections::BTreeMap;
use std::net::SocketAddr;

use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use crate::{
    config::{ConfigStore, GatewayConfig},
    error::GatewayError,
    providers::{openai::OpenAiProvider, resolve_openai_target},
    schema::{ChatCompletionRequest, ChatCompletionResponse},
};

/// Shared application state passed to Axum request handlers.
#[derive(Debug, Clone)]
pub struct AppState {
    pub config: ConfigStore,
    pub openai: OpenAiProvider,
}

impl AppState {
    /// Creates a new [`AppState`] with a shared `OpenAiProvider` connection pool.
    pub fn new(config: ConfigStore) -> Self {
        Self {
            config,
            openai: OpenAiProvider::new(),
        }
    }
}

/// Response payload returned by `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HealthResponse {
    pub status: String,
    pub components: BTreeMap<String, String>,
}

/// Builds the Axum HTTP router with default empty config state.
pub fn build_router() -> Router {
    build_router_with_state(AppState::new(ConfigStore::new(GatewayConfig::default())))
}

/// Builds the Axum HTTP router wired with the provided [`AppState`].
pub fn build_router_with_state(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state)
        .layer(TraceLayer::new_for_http())
}

async fn health_handler() -> (StatusCode, Json<HealthResponse>) {
    let mut components = BTreeMap::new();
    components.insert("server".to_string(), "ok".to_string());

    (
        StatusCode::OK,
        Json(HealthResponse {
            status: "ok".to_string(),
            components,
        }),
    )
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(mut request): Json<ChatCompletionRequest>,
) -> Result<Json<ChatCompletionResponse>, GatewayError> {
    if request.stream == Some(true) {
        return Err(GatewayError::NotImplemented(
            "streaming chat completions are not implemented yet".to_string(),
        ));
    }

    let snapshot = state.config.snapshot();
    let target = resolve_openai_target(&snapshot, &request.model)?;
    request.model = target.model;

    let response = state
        .openai
        .chat_completions(Some(&target.base_url), &target.api_key, &request)
        .await?;

    Ok(Json(response))
}

/// Binds to `addr` and serves HTTP traffic until a shutdown signal is received.
pub async fn run_server(addr: SocketAddr, config: ConfigStore) -> Result<(), GatewayError> {
    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!(%local_addr, "ferroswitch listening");

    let app = build_router_with_state(AppState::new(config));

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    tracing::info!("ferroswitch shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed to install Ctrl+C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("received Ctrl+C, starting graceful shutdown"),
        _ = terminate => tracing::info!("received SIGTERM, starting graceful shutdown"),
    }
}
