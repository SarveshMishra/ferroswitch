use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::pin::Pin;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use crate::{
    auth::{
        authorize_admin, authorize_virtual_key, authorize_virtual_key_discovery,
        estimate_spend_usd, RateLimiter,
    },
    config::{ConfigStore, GatewayConfig, ProviderKind},
    error::GatewayError,
    mcp::{ExecuteToolRequest, JsonRpcRequest, McpGateway},
    providers::{
        anthropic::{
            from_anthropic_request, to_anthropic_response, translate_openai_sse_to_anthropic,
            AnthropicProvider, NativeAnthropicRequest,
        },
        gemini::GeminiProvider,
        openai::OpenAiProvider,
        resolve_targets,
        routing::{is_retryable_error, KeyPool},
        ProviderCandidate,
    },
    schema::{
        ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CreateResponseRequest,
        EmbeddingRequest, EmbeddingResponse, ModelListResponse, ModelObject, ResponseObject,
        ResponseUsage,
    },
    store::{CreateVirtualKeyRequest, UpdateVirtualKeyRequest, VirtualKey, VirtualKeyStore},
    telemetry::MetricsRegistry,
};

/// Shared application state passed to Axum request handlers.
#[derive(Debug, Clone)]
pub struct AppState {
    pub config: ConfigStore,
    pub openai: OpenAiProvider,
    pub anthropic: AnthropicProvider,
    pub gemini: GeminiProvider,
    pub key_pool: KeyPool,
    pub store: VirtualKeyStore,
    pub rate_limiter: RateLimiter,
    pub metrics: MetricsRegistry,
    pub mcp: McpGateway,
}

impl AppState {
    /// Creates a new [`AppState`] with shared provider connection pools.
    pub fn new(config: ConfigStore) -> Self {
        Self::with_store(config, VirtualKeyStore::in_memory_lazy())
    }

    /// Creates a new [`AppState`] with an explicit [`VirtualKeyStore`].
    pub fn with_store(config: ConfigStore, store: VirtualKeyStore) -> Self {
        Self {
            config,
            openai: OpenAiProvider::new(),
            anthropic: AnthropicProvider::new(),
            gemini: GeminiProvider::new(),
            key_pool: KeyPool::new(),
            store,
            rate_limiter: RateLimiter::new(),
            metrics: MetricsRegistry::new(),
            mcp: McpGateway::new(),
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
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/:model", get(get_model_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/embeddings", post(embeddings_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/mcp", post(mcp_json_rpc_handler))
        .route("/v1/mcp/tool/execute", post(mcp_execute_tool_handler))
        .route("/admin/reload", post(reload_config_handler))
        .route("/admin/keys", post(create_key_handler).get(list_keys_handler))
        .route(
            "/admin/keys/:id",
            get(get_key_handler)
                .patch(update_key_handler)
                .delete(delete_key_handler),
        )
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

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        state.metrics.render_prometheus(),
    )
}

async fn create_key_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateVirtualKeyRequest>,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;
    let created = state.store.create_key(req).await?;
    Ok((StatusCode::CREATED, Json(created)).into_response())
}

async fn list_keys_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;
    let keys = state.store.list_keys().await?;
    Ok((StatusCode::OK, Json(keys)).into_response())
}

async fn get_key_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;
    let key = state
        .store
        .get_key_by_id(&id)
        .await?
        .ok_or_else(|| GatewayError::NotFound(format!("virtual key '{id}' not found")))?;
    Ok((StatusCode::OK, Json(key)).into_response())
}

async fn update_key_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<UpdateVirtualKeyRequest>,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;
    let key = state
        .store
        .update_key(&id, req)
        .await?
        .ok_or_else(|| GatewayError::NotFound(format!("virtual key '{id}' not found")))?;
    Ok((StatusCode::OK, Json(key)).into_response())
}

async fn delete_key_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;
    if !state.store.delete_key(&id).await? {
        return Err(GatewayError::NotFound(format!(
            "virtual key '{id}' not found"
        )));
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Debug, serde::Serialize)]
struct ReloadConfigResponse {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    providers: usize,
    mcp_servers: usize,
}

async fn reload_config_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    authorize_admin(&headers, snapshot.auth.admin_token.as_deref())?;

    let reloaded = state.config.reload()?;
    let source = state
        .config
        .source_path()
        .map(|path| path.display().to_string())
        .or_else(|| {
            std::env::var("FERROSWITCH_CONFIG")
                .ok()
                .filter(|value| !value.trim().is_empty())
        });

    tracing::info!(
        providers = reloaded.providers.len(),
        mcp_servers = reloaded.mcp_servers.len(),
        source = source.as_deref().unwrap_or("<env>"),
        "reloaded gateway configuration"
    );

    Ok((
        StatusCode::OK,
        Json(ReloadConfigResponse {
            status: "reloaded",
            source,
            providers: reloaded.providers.len(),
            mcp_servers: reloaded.mcp_servers.len(),
        }),
    )
        .into_response())
}

enum ProviderOutcome {
    Json(ChatCompletionResponse),
    Stream(Pin<Box<dyn Stream<Item = Result<Bytes, GatewayError>> + Send>>),
}

async fn list_models_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    let virtual_key = authorize_virtual_key_discovery(
        &headers,
        snapshot.auth.require_virtual_key,
        &state.store,
        &state.rate_limiter,
    )
    .await?;

    let data = collect_configured_models(&snapshot, virtual_key.as_ref());
    Ok((
        StatusCode::OK,
        Json(ModelListResponse {
            object: "list".to_string(),
            data,
        }),
    )
        .into_response())
}

async fn get_model_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(model): Path<String>,
) -> Result<Response, GatewayError> {
    let snapshot = state.config.snapshot();
    let virtual_key = authorize_virtual_key_discovery(
        &headers,
        snapshot.auth.require_virtual_key,
        &state.store,
        &state.rate_limiter,
    )
    .await?;

    let models = collect_configured_models(&snapshot, virtual_key.as_ref());
    let found = models.into_iter().find(|entry| {
        if entry.id == model {
            return true;
        }
        if let Some((provider, id)) = model.split_once('/') {
            return entry.owned_by == provider && entry.id == id;
        }
        false
    });

    match found {
        Some(entry) => Ok((StatusCode::OK, Json(entry)).into_response()),
        None => Err(GatewayError::NotFound(format!("model '{model}' not found"))),
    }
}

fn collect_configured_models(
    config: &GatewayConfig,
    virtual_key: Option<&VirtualKey>,
) -> Vec<ModelObject> {
    let mut seen = std::collections::BTreeSet::new();
    let mut models = Vec::new();

    for (provider_name, provider_cfg) in &config.providers {
        if !provider_cfg.enabled {
            continue;
        }
        for model_id in &provider_cfg.models {
            if let Some(vk) = virtual_key {
                if !vk.allowed_models.is_empty() {
                    let prefixed = format!("{provider_name}/{model_id}");
                    if !vk
                        .allowed_models
                        .iter()
                        .any(|m| m == model_id || m == &prefixed)
                    {
                        continue;
                    }
                }
            }
            if seen.insert(model_id.clone()) {
                models.push(ModelObject {
                    id: model_id.clone(),
                    object: "model".to_string(),
                    created: 0,
                    owned_by: provider_name.clone(),
                });
            }
        }
    }

    models
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, GatewayError> {
    match execute_chat_completion(&state, &headers, request).await? {
        ProviderOutcome::Json(response) => Ok(Json(response).into_response()),
        ProviderOutcome::Stream(stream) => Ok(sse_response(stream)),
    }
}

async fn embeddings_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<EmbeddingRequest>,
) -> Result<Response, GatewayError> {
    let requested_model = request.model.clone();
    let state_ref = &state;
    let response = execute_with_failover(
        state_ref,
        &headers,
        &requested_model,
        |candidate, api_key| {
            let mut req = request.clone();
            req.model = candidate.model.clone();
            let candidate = candidate.clone();
            let api_key = api_key.to_string();
            async move { dispatch_embedding_request(state_ref, &candidate, &api_key, &req).await }
        },
        |resp| Some((resp.usage.prompt_tokens, 0)),
    )
    .await?;

    Ok((StatusCode::OK, Json(response)).into_response())
}

async fn anthropic_messages_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<NativeAnthropicRequest>,
) -> Result<Response, GatewayError> {
    let fallback_model = request.model.clone();
    let chat_request = from_anthropic_request(&request);
    match execute_chat_completion(&state, &headers, chat_request).await? {
        ProviderOutcome::Json(response) => Ok(Json(to_anthropic_response(response)).into_response()),
        ProviderOutcome::Stream(stream) => Ok(sse_response(translate_openai_sse_to_anthropic(
            stream,
            fallback_model,
        ))),
    }
}

async fn execute_chat_completion(
    state: &AppState,
    headers: &HeaderMap,
    request: ChatCompletionRequest,
) -> Result<ProviderOutcome, GatewayError> {
    let requested_model = request.model.clone();
    execute_with_failover(
        state,
        headers,
        &requested_model,
        |candidate, api_key| {
            let mut req = request.clone();
            req.model = candidate.model.clone();
            let candidate = candidate.clone();
            let api_key = api_key.to_string();
            async move { dispatch_provider_request(state, &candidate, &api_key, &req).await }
        },
        |outcome| match outcome {
            ProviderOutcome::Json(resp) => resp
                .usage
                .as_ref()
                .map(|u| (u.prompt_tokens as u64, u.completion_tokens as u64)),
            ProviderOutcome::Stream(_) => None,
        },
    )
    .await
}

async fn execute_with_failover<T, F, Fut, U>(
    state: &AppState,
    headers: &HeaderMap,
    requested_model: &str,
    mut dispatch: F,
    extract_usage: U,
) -> Result<T, GatewayError>
where
    F: FnMut(&ProviderCandidate, &str) -> Fut,
    Fut: std::future::Future<Output = Result<T, GatewayError>>,
    U: FnOnce(&T) -> Option<(u64, u64)>,
{
    let started_at = Instant::now();
    let snapshot = state.config.snapshot();
    let virtual_key = match authorize_virtual_key(
        headers,
        snapshot.auth.require_virtual_key,
        requested_model,
        &state.store,
        &state.rate_limiter,
    )
    .await
    {
        Ok(vk) => vk,
        Err(err) => {
            state.metrics.record_request(
                "gateway",
                requested_model,
                err.status_code().as_u16(),
                started_at.elapsed(),
            );
            return Err(err);
        }
    };
    let candidates = match resolve_targets(&snapshot, requested_model) {
        Ok(candidates) => candidates,
        Err(err) => {
            state.metrics.record_request(
                "gateway",
                requested_model,
                err.status_code().as_u16(),
                started_at.elapsed(),
            );
            return Err(err);
        }
    };

    let max_attempts = snapshot.routing.max_retries.saturating_add(1);
    let cooldown_duration = Duration::from_secs(snapshot.routing.key_cooldown_secs);
    let backoff_duration = Duration::from_millis(snapshot.routing.retry_backoff_ms);

    let mut attempts = 0usize;
    let mut last_error: Option<GatewayError> = None;
    let mut last_provider: Option<String> = None;
    let mut last_model: Option<String> = None;

    'outer: for candidate in &candidates {
        let Some(provider_cfg) = snapshot.providers.get(&candidate.provider_name) else {
            continue;
        };
        last_provider = Some(candidate.provider_name.clone());
        last_model = Some(candidate.model.clone());
        let mut tried_keys = Vec::new();

        while attempts < max_attempts {
            let Some(key_idx) = state.key_pool.select_key(
                &candidate.provider_name,
                &provider_cfg.keys,
                &candidate.model,
                &tried_keys,
            ) else {
                break;
            };

            tried_keys.push(key_idx);
            attempts += 1;
            let api_key = &provider_cfg.keys[key_idx].value;

            match dispatch(candidate, api_key).await {
                Ok(outcome) => {
                    state.metrics.record_request(
                        &candidate.provider_name,
                        &candidate.model,
                        StatusCode::OK.as_u16(),
                        started_at.elapsed(),
                    );
                    if let Some((prompt_tokens, completion_tokens)) = extract_usage(&outcome) {
                        state.metrics.record_tokens(
                            &candidate.provider_name,
                            &candidate.model,
                            prompt_tokens,
                            completion_tokens,
                        );
                        if let Some(vk) = &virtual_key {
                            let total_tokens = prompt_tokens.saturating_add(completion_tokens);
                            state.rate_limiter.record_tokens(
                                &vk.id,
                                total_tokens,
                                Instant::now(),
                            );
                            if let Err(err) = state
                                .store
                                .record_usage(
                                    &vk.id,
                                    total_tokens as i64,
                                    estimate_spend_usd(total_tokens),
                                )
                                .await
                            {
                                tracing::warn!(
                                    key_id = %vk.id,
                                    error = %err,
                                    "failed to persist virtual key token usage"
                                );
                            }
                        }
                    }
                    return Ok(outcome);
                }
                Err(err) => {
                    if !is_retryable_error(&err) {
                        state.metrics.record_request(
                            &candidate.provider_name,
                            &candidate.model,
                            err.status_code().as_u16(),
                            started_at.elapsed(),
                        );
                        return Err(err);
                    }
                    tracing::warn!(
                        provider = %candidate.provider_name,
                        key_index = key_idx,
                        attempt = attempts,
                        max_attempts = max_attempts,
                        error = %err,
                        "upstream request failed, cooling down key and failing over"
                    );
                    state.key_pool.mark_cooldown(
                        &candidate.provider_name,
                        key_idx,
                        cooldown_duration,
                        Instant::now(),
                    );
                    last_error = Some(err);
                    if attempts >= max_attempts {
                        break 'outer;
                    }
                    if !backoff_duration.is_zero() {
                        tokio::time::sleep(backoff_duration).await;
                    }
                }
            }
        }
    }

    let err = last_error.unwrap_or_else(|| GatewayError::NoProviderAvailable(requested_model.to_string()));
    state.metrics.record_request(
        last_provider.as_deref().unwrap_or("gateway"),
        last_model.as_deref().unwrap_or(requested_model),
        err.status_code().as_u16(),
        started_at.elapsed(),
    );
    Err(err)
}

async fn mcp_json_rpc_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<JsonRpcRequest>,
) -> Result<Response, GatewayError> {
    let started_at = Instant::now();
    let snapshot = state.config.snapshot();
    if let Err(err) = authorize_virtual_key(
        &headers,
        snapshot.auth.require_virtual_key,
        "mcp",
        &state.store,
        &state.rate_limiter,
    )
    .await
    {
        state.metrics.record_request(
            "mcp",
            &req.method,
            err.status_code().as_u16(),
            started_at.elapsed(),
        );
        return Err(err);
    }

    let method = req.method.clone();
    let rpc_resp = state.mcp.handle_json_rpc(&snapshot, req).await;
    state
        .metrics
        .record_request("mcp", &method, StatusCode::OK.as_u16(), started_at.elapsed());
    Ok((StatusCode::OK, Json(rpc_resp)).into_response())
}

async fn mcp_execute_tool_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ExecuteToolRequest>,
) -> Result<Response, GatewayError> {
    let started_at = Instant::now();
    let snapshot = state.config.snapshot();
    if let Err(err) = authorize_virtual_key(
        &headers,
        snapshot.auth.require_virtual_key,
        "mcp",
        &state.store,
        &state.rate_limiter,
    )
    .await
    {
        state.metrics.record_request(
            "mcp",
            &req.name,
            err.status_code().as_u16(),
            started_at.elapsed(),
        );
        return Err(err);
    }

    match state
        .mcp
        .execute_tool(&snapshot, req.server.as_deref(), &req.name, req.arguments)
        .await
    {
        Ok(exec) => {
            state.metrics.record_request(
                "mcp",
                &format!("{}/{}", exec.server, exec.tool),
                StatusCode::OK.as_u16(),
                started_at.elapsed(),
            );
            Ok((StatusCode::OK, Json(exec)).into_response())
        }
        Err(err) => {
            state.metrics.record_request(
                "mcp",
                &req.name,
                err.status_code().as_u16(),
                started_at.elapsed(),
            );
            Err(err)
        }
    }
}

async fn dispatch_provider_request(
    state: &AppState,
    candidate: &ProviderCandidate,
    api_key: &str,
    request: &ChatCompletionRequest,
) -> Result<ProviderOutcome, GatewayError> {
    if request.stream == Some(true) {
        return match candidate.provider_kind {
            ProviderKind::OpenAi | ProviderKind::Custom => {
                let stream = state
                    .openai
                    .chat_completions_stream(Some(&candidate.base_url), api_key, request)
                    .await?;
                Ok(ProviderOutcome::Stream(Box::pin(stream)))
            }
            ProviderKind::Anthropic => {
                let stream = state
                    .anthropic
                    .chat_completions_stream(&candidate.base_url, api_key, request)
                    .await?;
                Ok(ProviderOutcome::Stream(Box::pin(stream)))
            }
            ProviderKind::Gemini => {
                let stream = state
                    .gemini
                    .chat_completions_stream(&candidate.base_url, api_key, request)
                    .await?;
                Ok(ProviderOutcome::Stream(Box::pin(stream)))
            }
        };
    }

    let response = match candidate.provider_kind {
        ProviderKind::OpenAi | ProviderKind::Custom => {
            state
                .openai
                .chat_completions(Some(&candidate.base_url), api_key, request)
                .await?
        }
        ProviderKind::Anthropic => {
            state
                .anthropic
                .chat_completions(&candidate.base_url, api_key, request)
                .await?
        }
        ProviderKind::Gemini => {
            state
                .gemini
                .chat_completions(&candidate.base_url, api_key, request)
                .await?
        }
    };

    Ok(ProviderOutcome::Json(response))
}

async fn dispatch_embedding_request(
    state: &AppState,
    candidate: &ProviderCandidate,
    api_key: &str,
    request: &EmbeddingRequest,
) -> Result<EmbeddingResponse, GatewayError> {
    match candidate.provider_kind {
        ProviderKind::OpenAi | ProviderKind::Custom => {
            state
                .openai
                .embeddings(Some(&candidate.base_url), api_key, request)
                .await
        }
        ProviderKind::Gemini => {
            state
                .gemini
                .embeddings(&candidate.base_url, api_key, request)
                .await
        }
        ProviderKind::Anthropic => Err(GatewayError::BadRequest(format!(
            "provider '{}' (anthropic) does not support embeddings",
            candidate.provider_name
        ))),
    }
}

enum ResponseOutcome {
    Json(Box<ResponseObject>),
    Stream(Pin<Box<dyn Stream<Item = Result<Bytes, GatewayError>> + Send>>),
}

async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<CreateResponseRequest>,
) -> Result<Response, GatewayError> {
    let requested_model = request.model.clone();
    let state_ref = &state;
    let outcome = execute_with_failover(
        state_ref,
        &headers,
        &requested_model,
        |candidate, api_key| {
            let req = request.clone();
            let candidate = candidate.clone();
            let api_key = api_key.to_string();
            async move { dispatch_responses_request(state_ref, &candidate, &api_key, &req).await }
        },
        |outcome| match outcome {
            ResponseOutcome::Json(resp) => resp
                .usage
                .as_ref()
                .map(|u| (u64::from(u.input_tokens), u64::from(u.output_tokens))),
            ResponseOutcome::Stream(_) => None,
        },
    )
    .await?;

    match outcome {
        ResponseOutcome::Json(resp) => Ok((StatusCode::OK, Json(resp)).into_response()),
        ResponseOutcome::Stream(stream) => Ok(sse_response(stream)),
    }
}

async fn dispatch_responses_request(
    state: &AppState,
    candidate: &ProviderCandidate,
    api_key: &str,
    request: &CreateResponseRequest,
) -> Result<ResponseOutcome, GatewayError> {
    let is_stream = request.stream == Some(true);
    match candidate.provider_kind {
        ProviderKind::OpenAi | ProviderKind::Custom => {
            let mut provider_req = request.clone();
            provider_req.model = candidate.model.clone();
            if is_stream {
                let stream = state
                    .openai
                    .responses_stream(Some(&candidate.base_url), api_key, &provider_req)
                    .await?;
                Ok(ResponseOutcome::Stream(Box::pin(stream)))
            } else {
                let resp = state
                    .openai
                    .responses(Some(&candidate.base_url), api_key, &provider_req)
                    .await?;
                Ok(ResponseOutcome::Json(Box::new(resp)))
            }
        }
        ProviderKind::Anthropic | ProviderKind::Gemini => {
            let mut chat_req = request.to_chat_completion_request();
            chat_req.model = candidate.model.clone();
            match dispatch_provider_request(state, candidate, api_key, &chat_req).await? {
                ProviderOutcome::Json(chat_resp) => Ok(ResponseOutcome::Json(Box::new(
                    ResponseObject::from_chat_completion(chat_resp),
                ))),
                ProviderOutcome::Stream(chat_stream) => Ok(ResponseOutcome::Stream(Box::pin(
                    translate_chat_sse_to_responses(chat_stream, candidate.model.clone()),
                ))),
            }
        }
    }
}

fn format_sse_event(event_type: &str, payload: serde_json::Value) -> Bytes {
    Bytes::from(format!("event: {event_type}\ndata: {payload}\n\n"))
}

struct ResponsesSseState<S> {
    stream: S,
    buffer: String,
    pending: VecDeque<Bytes>,
    resp_id: String,
    msg_id: String,
    model: String,
    created_at: u64,
    started: bool,
    text_started: bool,
    accumulated_text: String,
    usage: Option<ResponseUsage>,
    finished: bool,
}

impl<S> ResponsesSseState<S> {
    fn emit_start_events(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        let base_resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": self.model,
            "output": []
        });
        self.pending.push_back(format_sse_event(
            "response.created",
            json!({ "type": "response.created", "response": base_resp }),
        ));
        self.pending.push_back(format_sse_event(
            "response.in_progress",
            json!({ "type": "response.in_progress", "response": base_resp }),
        ));
    }

    fn emit_completion_events(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.emit_start_events();
        let mut output = Vec::new();
        if self.text_started {
            self.pending.push_back(format_sse_event(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": self.msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": self.accumulated_text
                }),
            ));
            let part = json!({
                "type": "output_text",
                "text": self.accumulated_text,
                "annotations": []
            });
            self.pending.push_back(format_sse_event(
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "item_id": self.msg_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": part
                }),
            ));
            let item = json!({
                "id": self.msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part]
            });
            self.pending.push_back(format_sse_event(
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": item
                }),
            ));
            output.push(item);
        }
        let mut response = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "completed",
            "model": self.model,
            "output": output
        });
        if let Some(usage) = &self.usage {
            response["usage"] = serde_json::to_value(usage).unwrap_or(serde_json::Value::Null);
        }
        self.pending.push_back(format_sse_event(
            "response.completed",
            json!({ "type": "response.completed", "response": response }),
        ));
    }

    fn process_line(&mut self, line: &str) {
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            return;
        };
        let payload = data.trim();
        if payload == "[DONE]" {
            self.emit_completion_events();
            return;
        }
        let Ok(chunk) = serde_json::from_str::<ChatCompletionChunk>(payload) else {
            return;
        };
        if !self.started {
            if !chunk.id.is_empty() {
                let base_id = chunk.id.trim_start_matches("chatcmpl-");
                self.resp_id = format!("resp_{base_id}");
                self.msg_id = format!("msg_{base_id}");
            }
            if chunk.created > 0 {
                self.created_at = chunk.created;
            }
            if !chunk.model.is_empty() {
                self.model = chunk.model.clone();
            }
            self.emit_start_events();
        }
        if let Some(u) = chunk.usage {
            self.usage = Some(ResponseUsage {
                input_tokens: u.prompt_tokens,
                output_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
            });
        }
        for choice in chunk.choices {
            if let Some(content) = choice.delta.content {
                if content.is_empty() {
                    continue;
                }
                if !self.text_started {
                    self.text_started = true;
                    self.pending.push_back(format_sse_event(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": {
                                "id": self.msg_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": []
                            }
                        }),
                    ));
                    self.pending.push_back(format_sse_event(
                        "response.content_part.added",
                        json!({
                            "type": "response.content_part.added",
                            "item_id": self.msg_id,
                            "output_index": 0,
                            "content_index": 0,
                            "part": {
                                "type": "output_text",
                                "text": "",
                                "annotations": []
                            }
                        }),
                    ));
                }
                self.accumulated_text.push_str(&content);
                self.pending.push_back(format_sse_event(
                    "response.output_text.delta",
                    json!({
                        "type": "response.output_text.delta",
                        "item_id": self.msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": content
                    }),
                ));
            }
        }
    }
}

fn translate_chat_sse_to_responses<S>(
    stream: S,
    model: String,
) -> impl Stream<Item = Result<Bytes, GatewayError>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, GatewayError>> + Unpin + Send + 'static,
{
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let state = ResponsesSseState {
        stream,
        buffer: String::new(),
        pending: VecDeque::new(),
        resp_id: format!("resp_{created_at}"),
        msg_id: format!("msg_{created_at}"),
        model,
        created_at,
        started: false,
        text_started: false,
        accumulated_text: String::new(),
        usage: None,
        finished: false,
    };

    futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(next_bytes) = st.pending.pop_front() {
                return Some((Ok(next_bytes), st));
            }
            if st.finished {
                return None;
            }
            match st.stream.next().await {
                Some(Ok(chunk)) => {
                    st.buffer.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = st.buffer.find('\n') {
                        let line = st.buffer[..pos].to_string();
                        st.buffer.drain(..=pos);
                        st.process_line(&line);
                    }
                }
                Some(Err(err)) => {
                    st.finished = true;
                    return Some((Err(err), st));
                }
                None => {
                    if !st.buffer.is_empty() {
                        let remaining = std::mem::take(&mut st.buffer);
                        st.process_line(&remaining);
                    }
                    st.emit_completion_events();
                    if let Some(next_bytes) = st.pending.pop_front() {
                        return Some((Ok(next_bytes), st));
                    }
                    return None;
                }
            }
        }
    })
}

fn sse_response<S>(stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<bytes::Bytes, GatewayError>> + Send + 'static,
{
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    response
}

/// Binds to `addr` and serves HTTP traffic until a shutdown signal is received.
pub async fn run_server(addr: SocketAddr, config: ConfigStore) -> Result<(), GatewayError> {
    let snapshot = config.snapshot();
    let vk_store = VirtualKeyStore::connect(&snapshot.storage.database_url).await?;

    let listener = TcpListener::bind(addr).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!(%local_addr, "ferroswitch listening");

    let app = build_router_with_state(AppState::with_store(config, vk_store));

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
