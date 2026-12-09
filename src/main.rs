use std::process::ExitCode;

use ferroswitch::{
    config::{ConfigStore, GatewayConfig},
    server, telemetry,
};

#[tokio::main]
async fn main() -> ExitCode {
    telemetry::init_tracing();

    let config = match GatewayConfig::load(None) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "failed to load gateway configuration");
            return ExitCode::FAILURE;
        }
    };

    let addr = match config.server.socket_addr() {
        Ok(addr) => addr,
        Err(err) => {
            tracing::error!(error = %err, "invalid server configuration");
            return ExitCode::FAILURE;
        }
    };

    let store = ConfigStore::new(config);
    let snapshot = store.snapshot();
    tracing::info!(
        providers = snapshot.providers.len(),
        "loaded gateway configuration"
    );

    if let Err(err) = server::run_server(addr, store).await {
        tracing::error!(error = %err, "server exited with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
