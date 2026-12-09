use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{GatewayConfig, McpServerConfig};
use crate::error::GatewayError;
use crate::schema::{OpenAiErrorBody, OpenAiErrorResponse};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// JSON-RPC 2.0 request envelope for `POST /mcp`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 response envelope returned by `POST /mcp`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// REST request payload for `POST /v1/mcp/tool/execute`.
#[derive(Debug, Clone, Deserialize)]
pub struct ExecuteToolRequest {
    pub name: String,
    #[serde(default)]
    pub server: Option<String>,
    #[serde(default = "default_arguments")]
    pub arguments: Value,
}

fn default_arguments() -> Value {
    Value::Object(serde_json::Map::new())
}

/// REST response payload for `POST /v1/mcp/tool/execute`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteToolResponse {
    pub server: String,
    pub tool: String,
    pub result: Value,
}

/// HTTP client and router for upstream MCP servers.
#[derive(Clone, Debug)]
pub struct McpGateway {
    client: reqwest::Client,
}

impl Default for McpGateway {
    fn default() -> Self {
        Self::new()
    }
}

impl McpGateway {
    /// Creates a new [`McpGateway`] with a shared HTTP connection pool.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }

    /// Creates a [`McpGateway`] using a caller-provided [`reqwest::Client`].
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }

    /// Handles a JSON-RPC 2.0 MCP request (`initialize`, `tools/list`, `tools/call`, etc.).
    pub async fn handle_json_rpc(
        &self,
        config: &GatewayConfig,
        req: JsonRpcRequest,
    ) -> JsonRpcResponse {
        let id = req.id.clone().unwrap_or(Value::Null);
        if req.jsonrpc != "2.0" {
            return JsonRpcResponse::error(id, -32600, "jsonrpc must be '2.0'");
        }

        match req.method.as_str() {
            "initialize" => JsonRpcResponse::ok(
                id,
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "ferroswitch",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ),
            "notifications/initialized" | "ping" => JsonRpcResponse::ok(id, json!({})),
            "tools/list" => match self.list_tools(config).await {
                Ok(tools) => JsonRpcResponse::ok(id, json!({ "tools": tools })),
                Err(err) => JsonRpcResponse::error(id, -32603, err.to_string()),
            },
            "tools/call" => {
                let Some(params) = req.params.as_ref().and_then(|v| v.as_object()) else {
                    return JsonRpcResponse::error(id, -32602, "params object is required");
                };
                let Some(raw_name) = params.get("name").and_then(|v| v.as_str()) else {
                    return JsonRpcResponse::error(id, -32602, "params.name must be a string");
                };
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(default_arguments);
                match self.execute_tool(config, None, raw_name, arguments).await {
                    Ok(exec) => JsonRpcResponse::ok(id, exec.result),
                    Err(GatewayError::BadRequest(msg)) | Err(GatewayError::NotFound(msg)) => {
                        JsonRpcResponse::error(id, -32602, msg)
                    }
                    Err(err) => JsonRpcResponse::error(id, -32603, err.to_string()),
                }
            }
            other => JsonRpcResponse::error(id, -32601, format!("method '{other}' not found")),
        }
    }

    /// Fans out `tools/list` to all enabled upstream MCP servers and namespaces each tool as
    /// `<server>/<tool>`.
    pub async fn list_tools(&self, config: &GatewayConfig) -> Result<Vec<Value>, GatewayError> {
        let mut handles = Vec::new();

        for (server_name, server_cfg) in &config.mcp_servers {
            if !server_cfg.enabled {
                continue;
            }
            let gateway = self.clone();
            let name = server_name.clone();
            let cfg = server_cfg.clone();
            let default_timeout = config.server.request_timeout_secs;
            handles.push(tokio::spawn(async move {
                let tools = gateway.fetch_server_tools(&name, &cfg, default_timeout).await?;
                Ok::<Vec<Value>, GatewayError>(tools)
            }));
        }

        let mut all_tools = Vec::new();
        for handle in handles {
            let server_tools = handle
                .await
                .map_err(|err| GatewayError::Internal(format!("mcp task failed: {err}")))??;
            all_tools.extend(server_tools);
        }

        Ok(all_tools)
    }

    /// Routes a tool execution request to the matching upstream MCP server.
    pub async fn execute_tool(
        &self,
        config: &GatewayConfig,
        explicit_server: Option<&str>,
        raw_name: &str,
        arguments: Value,
    ) -> Result<ExecuteToolResponse, GatewayError> {
        let (server_name, tool_name) = resolve_tool_target(explicit_server, raw_name)?;
        let server_cfg = config
            .mcp_servers
            .get(&server_name)
            .filter(|cfg| cfg.enabled)
            .ok_or_else(|| {
                GatewayError::NotFound(format!("mcp server '{server_name}' not configured"))
            })?;

        if !is_tool_allowed(server_cfg, &tool_name) {
            return Err(GatewayError::BadRequest(format!(
                "tool '{tool_name}' is not allowed on mcp server '{server_name}'"
            )));
        }

        let timeout_secs = server_cfg
            .timeout_secs
            .unwrap_or(config.server.request_timeout_secs);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        });

        let rpc_resp = self
            .post_json_rpc(&server_name, server_cfg, timeout_secs, &payload)
            .await?;

        if let Some(err) = rpc_resp.error {
            return Err(mcp_upstream_error(
                reqwest::StatusCode::BAD_GATEWAY,
                format!("mcp:{server_name}: {}", err.message),
            ));
        }

        Ok(ExecuteToolResponse {
            server: server_name,
            tool: tool_name,
            result: rpc_resp.result.unwrap_or(Value::Null),
        })
    }

    async fn fetch_server_tools(
        &self,
        server_name: &str,
        server_cfg: &McpServerConfig,
        default_timeout_secs: u64,
    ) -> Result<Vec<Value>, GatewayError> {
        let timeout_secs = server_cfg.timeout_secs.unwrap_or(default_timeout_secs);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        });

        let rpc_resp = self
            .post_json_rpc(server_name, server_cfg, timeout_secs, &payload)
            .await?;

        if let Some(err) = rpc_resp.error {
            return Err(mcp_upstream_error(
                reqwest::StatusCode::BAD_GATEWAY,
                format!("mcp:{server_name}: {}", err.message),
            ));
        }

        let tools = rpc_resp
            .result
            .as_ref()
            .and_then(|res| res.get("tools"))
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();

        let mut namespaced = Vec::new();
        for mut tool in tools {
            let Some(raw_tool_name) = tool.get("name").and_then(|v| v.as_str()).map(str::to_string)
            else {
                continue;
            };
            if !is_tool_allowed(server_cfg, &raw_tool_name) {
                continue;
            }
            if let Some(obj) = tool.as_object_mut() {
                obj.insert(
                    "name".to_string(),
                    Value::String(format!("{server_name}/{raw_tool_name}")),
                );
            }
            namespaced.push(tool);
        }

        Ok(namespaced)
    }

    async fn post_json_rpc(
        &self,
        server_name: &str,
        server_cfg: &McpServerConfig,
        timeout_secs: u64,
        payload: &Value,
    ) -> Result<JsonRpcResponse, GatewayError> {
        let mut req = self
            .client
            .post(server_cfg.url.trim())
            .timeout(Duration::from_secs(timeout_secs))
            .header("content-type", "application/json")
            .header("accept", "application/json");

        for (k, v) in &server_cfg.headers {
            req = req.header(k, v);
        }

        let resp = req.json(payload).send().await?;

        let status = resp.status();
        let body = resp.bytes().await?;

        if !status.is_success() {
            return Err(mcp_upstream_error(
                status,
                format!(
                    "mcp:{server_name}: {}",
                    String::from_utf8_lossy(&body)
                ),
            ));
        }

        serde_json::from_slice::<JsonRpcResponse>(&body).map_err(|err| {
            mcp_upstream_error(
                reqwest::StatusCode::BAD_GATEWAY,
                format!("mcp:{server_name}: invalid json-rpc response from upstream mcp server: {err}"),
            )
        })
    }
}

impl JsonRpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    fn error(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Resolves `(server_name, tool_name)` from an optional explicit server and a raw tool name
/// (`<server>/<tool>` or `<tool>` when `explicit_server` is set).
pub fn resolve_tool_target(
    explicit_server: Option<&str>,
    raw_name: &str,
) -> Result<(String, String), GatewayError> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::BadRequest(
            "tool name must not be empty".to_string(),
        ));
    }

    if let Some(server) = explicit_server.map(str::trim).filter(|s| !s.is_empty()) {
        let tool = trimmed
            .strip_prefix(&format!("{server}/"))
            .unwrap_or(trimmed);
        if tool.is_empty() {
            return Err(GatewayError::BadRequest(
                "tool name must not be empty".to_string(),
            ));
        }
        return Ok((server.to_string(), tool.to_string()));
    }

    let Some((server, tool)) = trimmed.split_once('/') else {
        return Err(GatewayError::BadRequest(format!(
            "tool name '{trimmed}' must be namespaced as '<server>/<tool>'"
        )));
    };
    if server.trim().is_empty() || tool.trim().is_empty() {
        return Err(GatewayError::BadRequest(format!(
            "tool name '{trimmed}' must be namespaced as '<server>/<tool>'"
        )));
    }
    Ok((server.trim().to_string(), tool.trim().to_string()))
}

fn is_tool_allowed(server_cfg: &McpServerConfig, tool_name: &str) -> bool {
    server_cfg.tools_to_execute.is_empty()
        || server_cfg
            .tools_to_execute
            .iter()
            .any(|allowed| allowed == tool_name)
}

fn mcp_upstream_error(status: reqwest::StatusCode, message: String) -> GatewayError {
    GatewayError::UpstreamResponse {
        status,
        body: OpenAiErrorResponse {
            error: OpenAiErrorBody {
                message,
                r#type: "mcp_upstream_error".to_string(),
                param: None,
                code: None,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_namespaced_and_explicit_tool_targets() {
        assert_eq!(
            resolve_tool_target(None, "weather/get_forecast").unwrap(),
            ("weather".to_string(), "get_forecast".to_string())
        );
        assert_eq!(
            resolve_tool_target(Some("weather"), "get_forecast").unwrap(),
            ("weather".to_string(), "get_forecast".to_string())
        );
        assert_eq!(
            resolve_tool_target(Some("weather"), "weather/get_forecast").unwrap(),
            ("weather".to_string(), "get_forecast".to_string())
        );
        assert!(resolve_tool_target(None, "get_forecast").is_err());
        assert!(resolve_tool_target(None, "/get_forecast").is_err());
    }
}
