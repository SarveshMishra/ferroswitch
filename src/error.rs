use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use thiserror::Error;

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

    /// Unexpected internal gateway error.
    #[error("internal error: {0}")]
    Internal(String),
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    r#type: &'static str,
}

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        let (status, error_type, message) = match &self {
            GatewayError::Io(_)
            | GatewayError::Internal(_)
            | GatewayError::Config(_)
            | GatewayError::TomlParse(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                self.to_string(),
            ),
            GatewayError::InvalidAddress { .. } => {
                (StatusCode::BAD_REQUEST, "invalid_request_error", self.to_string())
            }
        };

        let body = ErrorBody {
            error: ErrorDetail {
                message,
                r#type: error_type,
            },
        };

        (status, Json(body)).into_response()
    }
}
