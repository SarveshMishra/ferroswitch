use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use thiserror::Error;

use crate::schema::{OpenAiErrorBody, OpenAiErrorResponse};

/// Top-level error type for the Ferroswitch gateway.
#[derive(Debug, Error)]
pub enum GatewayError {
    /// Failed to bind or serve the HTTP listener.
    #[error("server I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid bind address configuration.
    #[error("invalid bind address '{addr}': {source}")]
    InvalidAddress {
        addr: String,
        #[source]
        source: std::net::AddrParseError,
    },

    /// Invalid or unloadable gateway configuration.
    #[error("configuration error: {0}")]
    Config(String),

    /// Failed to parse TOML configuration.
    #[error("TOML parse error: {0}")]
    TomlParse(#[from] toml::de::Error),

    /// Invalid client request payload or parameters.
    #[error("bad request: {0}")]
    BadRequest(String),

    /// Requested feature is not yet supported.
    #[error("not implemented: {0}")]
    NotImplemented(String),

    /// No enabled provider or API key is available for the requested model.
    #[error("no provider available: {0}")]
    NoProviderAvailable(String),

    /// Transport-level failure talking to an upstream provider.
    #[error("upstream transport error: {0}")]
    UpstreamTransport(#[from] reqwest::Error),

    /// Structured error returned by an upstream provider.
    #[error("upstream error ({status}): {}", body.error.message)]
    UpstreamResponse {
        status: StatusCode,
        body: OpenAiErrorResponse,
    },

    /// Unexpected internal gateway error.
    #[error("internal error: {0}")]
    Internal(String),

    /// Missing, malformed, disabled, expired, or unknown authentication credentials.
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    /// Authenticated key is not permitted to access the requested resource or model.
    #[error("forbidden: {0}")]
    Forbidden(String),

    /// Virtual key exceeded its RPM or TPM rate limit.
    #[error("rate limit exceeded: {0}")]
    RateLimited(String),

    /// Virtual key exceeded its token or spend budget.
    #[error("budget exceeded: {0}")]
    BudgetExceeded(String),

    /// Requested resource was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// SQLite persistence or migration error.
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),

    /// SQLite migration error.
    #[error("database migration error: {0}")]
    Migration(#[from] sqlx::migrate::MigrateError),
}

impl GatewayError {
    /// Returns the HTTP status code associated with this gateway error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            GatewayError::UpstreamResponse { status, .. } => *status,
            GatewayError::Io(_)
            | GatewayError::Internal(_)
            | GatewayError::Config(_)
            | GatewayError::TomlParse(_)
            | GatewayError::Database(_)
            | GatewayError::Migration(_) => StatusCode::INTERNAL_SERVER_ERROR,
            GatewayError::InvalidAddress { .. } | GatewayError::BadRequest(_) => {
                StatusCode::BAD_REQUEST
            }
            GatewayError::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            GatewayError::Forbidden(_) => StatusCode::FORBIDDEN,
            GatewayError::RateLimited(_) | GatewayError::BudgetExceeded(_) => {
                StatusCode::TOO_MANY_REQUESTS
            }
            GatewayError::NotFound(_) => StatusCode::NOT_FOUND,
            GatewayError::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
            GatewayError::NoProviderAvailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            GatewayError::UpstreamTransport(err) => {
                if err.is_timeout() {
                    StatusCode::GATEWAY_TIMEOUT
                } else {
                    StatusCode::BAD_GATEWAY
                }
            }
        }
    }
}

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        if let GatewayError::UpstreamResponse { status, body } = self {
            return (status, Json(body)).into_response();
        }

        let status = self.status_code();
        let error_type = match &self {
            GatewayError::Io(_)
            | GatewayError::Internal(_)
            | GatewayError::Config(_)
            | GatewayError::TomlParse(_)
            | GatewayError::Database(_)
            | GatewayError::Migration(_) => "internal_error",
            GatewayError::InvalidAddress { .. } | GatewayError::BadRequest(_) => {
                "invalid_request_error"
            }
            GatewayError::Unauthorized(_) => "authentication_error",
            GatewayError::Forbidden(_) => "permission_error",
            GatewayError::RateLimited(_) => "rate_limit_exceeded",
            GatewayError::BudgetExceeded(_) => "insufficient_quota",
            GatewayError::NotFound(_) => "not_found_error",
            GatewayError::NotImplemented(_) => "not_implemented",
            GatewayError::NoProviderAvailable(_) => "service_unavailable",
            GatewayError::UpstreamTransport(_) => "upstream_error",
            GatewayError::UpstreamResponse { .. } => unreachable!("handled above"),
        };

        let body = OpenAiErrorResponse {
            error: OpenAiErrorBody {
                message: self.to_string(),
                r#type: error_type.to_string(),
                param: None,
                code: None,
            },
        };

        (status, Json(body)).into_response()
    }
}
