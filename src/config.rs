use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use crate::error::GatewayError;

const DEFAULT_ADDR: &str = "0.0.0.0:8080";
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const DEFAULT_KEY_WEIGHT: u32 = 1;
const DEFAULT_MAX_RETRIES: usize = 2;
const DEFAULT_KEY_COOLDOWN_SECS: u64 = 30;
const DEFAULT_RETRY_BACKOFF_MS: u64 = 50;
const DEFAULT_DATABASE_URL: &str = "sqlite::memory:";

/// Top-level gateway configuration loaded from TOML and environment variables.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct GatewayConfig {
    pub server: ServerConfig,
    pub routing: RoutingConfig,
    pub storage: StorageConfig,
    pub auth: AuthConfig,
    pub providers: BTreeMap<String, ProviderConfig>,
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
}

/// SQLite persistence configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct StorageConfig {
    pub database_url: String,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            database_url: DEFAULT_DATABASE_URL.to_string(),
        }
    }
}

/// Virtual API key authentication and admin access configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AuthConfig {
    pub require_virtual_key: bool,
    pub admin_token: Option<String>,
}

/// Key selection, retry, and failover configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct RoutingConfig {
    pub max_retries: usize,
    pub key_cooldown_secs: u64,
    pub retry_backoff_ms: u64,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            key_cooldown_secs: DEFAULT_KEY_COOLDOWN_SECS,
            retry_backoff_ms: DEFAULT_RETRY_BACKOFF_MS,
        }
    }
}

/// HTTP server bind and timeout configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ServerConfig {
    pub addr: String,
    pub request_timeout_secs: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            addr: DEFAULT_ADDR.to_string(),
            request_timeout_secs: DEFAULT_TIMEOUT_SECS,
        }
    }
}

impl ServerConfig {
    /// Parses `addr` into a [`SocketAddr`].
    pub fn socket_addr(&self) -> Result<SocketAddr, GatewayError> {
        self.addr
            .parse::<SocketAddr>()
            .map_err(|source| GatewayError::InvalidAddress {
                addr: self.addr.clone(),
                source,
            })
    }
}

/// Supported upstream provider adapter kinds.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    #[default]
    OpenAi,
    Anthropic,
    Gemini,
    Custom,
}

/// Configuration for a single upstream AI provider.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub base_url: Option<String>,
    pub keys: Vec<ApiKeyConfig>,
    pub models: Vec<String>,
    pub fallbacks: Vec<String>,
    pub timeout_secs: Option<u64>,
    pub enabled: bool,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            kind: ProviderKind::OpenAi,
            base_url: None,
            keys: Vec::new(),
            models: Vec::new(),
            fallbacks: Vec::new(),
            timeout_secs: None,
            enabled: true,
        }
    }
}

/// Weighted API key entry for a provider.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ApiKeyConfig {
    pub id: Option<String>,
    pub value: String,
    pub weight: u32,
    pub models: Vec<String>,
    pub enabled: bool,
}

impl Default for ApiKeyConfig {
    fn default() -> Self {
        Self {
            id: None,
            value: String::new(),
            weight: DEFAULT_KEY_WEIGHT,
            models: Vec::new(),
            enabled: true,
        }
    }
}

/// Configuration for an upstream HTTP MCP server.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct McpServerConfig {
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub tools_to_execute: Vec<String>,
    pub timeout_secs: Option<u64>,
    pub enabled: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            headers: BTreeMap::new(),
            tools_to_execute: Vec::new(),
            timeout_secs: None,
            enabled: true,
        }
    }
}

impl GatewayConfig {
    /// Parses TOML configuration and expands environment variable references.
    pub fn from_toml_str(toml_str: &str) -> Result<Self, GatewayError> {
        Self::from_toml_str_with(toml_str, &|name| std::env::var(name).ok())
    }

    /// Parses TOML configuration using a custom environment lookup function.
    pub fn from_toml_str_with(
        toml_str: &str,
        lookup: &impl Fn(&str) -> Option<String>,
    ) -> Result<Self, GatewayError> {
        let mut config: GatewayConfig = toml::from_str(toml_str)?;
        config.expand_with(lookup)?;
        config.validate()?;
        Ok(config)
    }

    /// Loads configuration from a TOML file on disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, GatewayError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }

    /// Loads configuration from an explicit path, `FERROSWITCH_CONFIG`, or defaults,
    /// applying `FERROSWITCH_ADDR` if set.
    pub fn load(path: Option<&Path>) -> Result<Self, GatewayError> {
        Self::load_with_source(path).map(|(config, _)| config)
    }

    /// Loads configuration and returns the resolved source file path, if any.
    pub fn load_with_source(path: Option<&Path>) -> Result<(Self, Option<PathBuf>), GatewayError> {
        let source_path = match path {
            Some(p) => Some(p.to_path_buf()),
            None => std::env::var("FERROSWITCH_CONFIG")
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .map(PathBuf::from),
        };

        let mut config = match &source_path {
            Some(p) => Self::from_file(p)?,
            None => Self::default(),
        };

        if let Ok(addr) = std::env::var("FERROSWITCH_ADDR") {
            if !addr.trim().is_empty() {
                config.server.addr = addr;
            }
        }

        config.validate()?;
        Ok((config, source_path))
    }

    fn expand_with(&mut self, lookup: &impl Fn(&str) -> Option<String>) -> Result<(), GatewayError> {
        self.server.addr = expand_env_vars_with(&self.server.addr, lookup)?;
        self.storage.database_url = expand_env_vars_with(&self.storage.database_url, lookup)?;
        if let Some(database_url) = lookup("FERROSWITCH_DATABASE_URL") {
            if !database_url.trim().is_empty() {
                self.storage.database_url = database_url;
            }
        }
        if let Some(admin_token) = &self.auth.admin_token {
            self.auth.admin_token = Some(expand_env_vars_with(admin_token, lookup)?);
        }

        for provider in self.providers.values_mut() {
            if let Some(base_url) = &provider.base_url {
                provider.base_url = Some(expand_env_vars_with(base_url, lookup)?);
            }
            for key in &mut provider.keys {
                key.value = expand_env_vars_with(&key.value, lookup)?;
            }
        }

        for mcp_server in self.mcp_servers.values_mut() {
            mcp_server.url = expand_env_vars_with(&mcp_server.url, lookup)?;
            for value in mcp_server.headers.values_mut() {
                *value = expand_env_vars_with(value, lookup)?;
            }
        }

        Ok(())
    }

    /// Validates server and provider configuration invariants.
    pub fn validate(&self) -> Result<(), GatewayError> {
        self.server.socket_addr()?;

        if self.server.request_timeout_secs == 0 {
            return Err(GatewayError::Config(
                "server.request_timeout_secs must be greater than 0".to_string(),
            ));
        }

        for (provider_name, provider) in &self.providers {
            if !provider.enabled {
                continue;
            }
            if let Some(timeout) = provider.timeout_secs {
                if timeout == 0 {
                    return Err(GatewayError::Config(format!(
                        "provider '{provider_name}' timeout_secs must be greater than 0"
                    )));
                }
            }
            for (idx, key) in provider.keys.iter().enumerate() {
                if !key.enabled {
                    continue;
                }
                if key.value.trim().is_empty() {
                    return Err(GatewayError::Config(format!(
                        "provider '{provider_name}' key[{idx}] value must not be empty"
                    )));
                }
                if key.weight == 0 {
                    return Err(GatewayError::Config(format!(
                        "provider '{provider_name}' key[{idx}] weight must be greater than 0"
                    )));
                }
            }
        }

        for (server_name, mcp_server) in &self.mcp_servers {
            if !mcp_server.enabled {
                continue;
            }
            if server_name.trim().is_empty() || server_name.contains('/') {
                return Err(GatewayError::Config(format!(
                    "mcp_server '{server_name}' name must be non-empty and must not contain '/'"
                )));
            }
            let trimmed_url = mcp_server.url.trim();
            if trimmed_url.is_empty()
                || (!trimmed_url.starts_with("http://") && !trimmed_url.starts_with("https://"))
            {
                return Err(GatewayError::Config(format!(
                    "mcp_server '{server_name}' url must start with http:// or https://"
                )));
            }
            if let Some(timeout) = mcp_server.timeout_secs {
                if timeout == 0 {
                    return Err(GatewayError::Config(format!(
                        "mcp_server '{server_name}' timeout_secs must be greater than 0"
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Thread-safe, lock-free hot-reloadable configuration store backed by [`ArcSwap`].
#[derive(Clone, Debug)]
pub struct ConfigStore {
    inner: Arc<ArcSwap<GatewayConfig>>,
    source_path: Option<PathBuf>,
}

impl ConfigStore {
    /// Creates a new [`ConfigStore`] initialized with `config`.
    pub fn new(config: GatewayConfig) -> Self {
        Self::with_source_path(config, None)
    }

    /// Creates a new [`ConfigStore`] initialized with `config` and an optional source file path.
    pub fn with_source_path(config: GatewayConfig, source_path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(ArcSwap::from_pointee(config)),
            source_path,
        }
    }

    /// Returns the source file path associated with this store, if any.
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Returns a cloned [`Arc`] snapshot of the current configuration.
    pub fn snapshot(&self) -> Arc<GatewayConfig> {
        self.inner.load_full()
    }

    /// Atomically replaces the active configuration.
    pub fn store(&self, config: GatewayConfig) -> Arc<GatewayConfig> {
        let arc = Arc::new(config);
        self.inner.store(Arc::clone(&arc));
        arc
    }

    /// Parses, validates, and atomically swaps in configuration from a TOML string.
    pub fn reload_from_str(&self, toml_str: &str) -> Result<Arc<GatewayConfig>, GatewayError> {
        let next = GatewayConfig::from_toml_str(toml_str)?;
        Ok(self.store(next))
    }

    /// Reads, validates, and atomically swaps in configuration from a TOML file.
    pub fn reload_from_file(&self, path: impl AsRef<Path>) -> Result<Arc<GatewayConfig>, GatewayError> {
        let next = GatewayConfig::load(Some(path.as_ref()))?;
        Ok(self.store(next))
    }

    /// Reloads configuration from the configured source file path or `FERROSWITCH_CONFIG`.
    pub fn reload(&self) -> Result<Arc<GatewayConfig>, GatewayError> {
        let env_path = std::env::var("FERROSWITCH_CONFIG")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let path = self.source_path.as_deref().or(env_path.as_deref());
        let Some(path) = path else {
            return Err(GatewayError::BadRequest(
                "cannot reload configuration: no config file path or FERROSWITCH_CONFIG is set"
                    .to_string(),
            ));
        };
        self.reload_from_file(path)
    }
}

/// Expands `env:VAR` or `${VAR}` / `${VAR:-default}` placeholders using `std::env::var`.
pub fn expand_env_vars(input: &str) -> Result<String, GatewayError> {
    expand_env_vars_with(input, &|name| std::env::var(name).ok())
}

/// Expands `env:VAR` or `${VAR}` / `${VAR:-default}` placeholders using `lookup`.
pub fn expand_env_vars_with(
    input: &str,
    lookup: &impl Fn(&str) -> Option<String>,
) -> Result<String, GatewayError> {
    if let Some(var_name) = input.strip_prefix("env:") {
        let name = var_name.trim();
        if name.is_empty() {
            return Err(GatewayError::Config(
                "empty environment variable name after 'env:'".to_string(),
            ));
        }
        return lookup(name).ok_or_else(|| {
            GatewayError::Config(format!("missing environment variable '{name}'"))
        });
    }

    let mut out = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            return Err(GatewayError::Config(format!(
                "unclosed environment variable placeholder in '{input}'"
            )));
        };

        let expr = &after_open[..end];
        let (var_name, default_val) = match expr.split_once(":-") {
            Some((name, def)) => (name.trim(), Some(def)),
            None => (expr.trim(), None),
        };

        if var_name.is_empty() {
            return Err(GatewayError::Config(format!(
                "empty environment variable placeholder in '{input}'"
            )));
        }

        match lookup(var_name) {
            Some(val) => out.push_str(&val),
            None => match default_val {
                Some(def) => out.push_str(def),
                None => {
                    return Err(GatewayError::Config(format!(
                        "missing environment variable '{var_name}'"
                    )));
                }
            },
        }

        rest = &after_open[end + 1..];
    }

    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mock_env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    }

    #[test]
    fn default_config_is_valid() {
        let cfg = GatewayConfig::default();
        assert_eq!(cfg.server.addr, "0.0.0.0:8080");
        assert_eq!(cfg.server.request_timeout_secs, 60);
        assert!(cfg.providers.is_empty());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn parses_toml_with_providers_and_weighted_keys() {
        let toml = r#"
            [server]
            addr = "127.0.0.1:9090"
            request_timeout_secs = 45

            [providers.openai]
            kind = "openai"
            models = ["gpt-4o", "gpt-4o-mini"]

            [[providers.openai.keys]]
            id = "primary"
            value = "${OPENAI_KEY_1}"
            weight = 3

            [[providers.openai.keys]]
            id = "backup"
            value = "env:OPENAI_KEY_2"
            weight = 1

            [providers.anthropic]
            kind = "anthropic"
            base_url = "${ANTHROPIC_URL:-https://api.anthropic.com}"

            [[providers.anthropic.keys]]
            value = "${ANTHROPIC_KEY}"
        "#;

        let env = mock_env(&[
            ("OPENAI_KEY_1", "sk-proj-111"),
            ("OPENAI_KEY_2", "sk-proj-222"),
            ("ANTHROPIC_KEY", "sk-ant-333"),
        ]);

        let cfg = GatewayConfig::from_toml_str_with(toml, &env).expect("valid config");
        assert_eq!(cfg.server.addr, "127.0.0.1:9090");
        assert_eq!(cfg.server.request_timeout_secs, 45);

        let openai = cfg.providers.get("openai").expect("openai provider");
        assert_eq!(openai.kind, ProviderKind::OpenAi);
        assert_eq!(openai.keys.len(), 2);
        assert_eq!(openai.keys[0].value, "sk-proj-111");
        assert_eq!(openai.keys[0].weight, 3);
        assert_eq!(openai.keys[1].value, "sk-proj-222");
        assert_eq!(openai.keys[1].weight, 1);

        let anthropic = cfg.providers.get("anthropic").expect("anthropic provider");
        assert_eq!(anthropic.kind, ProviderKind::Anthropic);
        assert_eq!(
            anthropic.base_url.as_deref(),
            Some("https://api.anthropic.com")
        );
        assert_eq!(anthropic.keys[0].value, "sk-ant-333");
        assert_eq!(anthropic.keys[0].weight, 1);
    }

    #[test]
    fn missing_env_var_returns_config_error() {
        let toml = r#"
            [providers.openai]
            kind = "openai"

            [[providers.openai.keys]]
            value = "${MISSING_API_KEY}"
        "#;

        let env = mock_env(&[]);
        let err = GatewayConfig::from_toml_str_with(toml, &env).unwrap_err();
        assert!(matches!(err, GatewayError::Config(_)));
        assert!(err.to_string().contains("MISSING_API_KEY"));
    }

    #[test]
    fn zero_weight_enabled_key_fails_validation() {
        let toml = r#"
            [providers.openai]
            kind = "openai"

            [[providers.openai.keys]]
            value = "sk-test"
            weight = 0
        "#;

        let env = mock_env(&[]);
        let err = GatewayConfig::from_toml_str_with(toml, &env).unwrap_err();
        assert!(matches!(err, GatewayError::Config(_)));
        assert!(err.to_string().contains("weight"));
    }

    #[test]
    fn config_store_hot_reloads_atomically() {
        let initial = GatewayConfig::from_toml_str(
            r#"
            [server]
            addr = "127.0.0.1:8080"
            "#,
        )
        .expect("initial config");

        let store = ConfigStore::new(initial);
        let snap1 = store.snapshot();
        assert_eq!(snap1.server.addr, "127.0.0.1:8080");

        let snap2 = store
            .reload_from_str(
                r#"
                [server]
                addr = "127.0.0.1:9000"
                request_timeout_secs = 30
                "#,
            )
            .expect("reload config");

        assert_eq!(snap2.server.addr, "127.0.0.1:9000");
        assert_eq!(snap2.server.request_timeout_secs, 30);
        // Existing snapshot remains immutable while store returns the new one.
        assert_eq!(snap1.server.addr, "127.0.0.1:8080");
        assert_eq!(store.snapshot().server.addr, "127.0.0.1:9000");
    }
}
