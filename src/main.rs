use std::net::SocketAddr;
use std::process::ExitCode;

use ferroswitch::{error::GatewayError, server, telemetry};

fn resolve_bind_addr() -> Result<SocketAddr, GatewayError> {
    let raw = std::env::var("FERROSWITCH_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    raw.parse::<SocketAddr>()
        .map_err(|source| GatewayError::InvalidAddress { addr: raw, source })
}

#[tokio::main]
async fn main() -> ExitCode {
    telemetry::init_tracing();

    let addr = match resolve_bind_addr() {
        Ok(addr) => addr,
        Err(err) => {
            tracing::error!(error = %err, "invalid server configuration");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = server::run_server(addr).await {
        tracing::error!(error = %err, "server exited with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
