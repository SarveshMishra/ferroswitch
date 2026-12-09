# Ferroswitch Progress

Clean-room, single-binary Rust AI gateway. Behavioral and API-compatibility reference: `../bifrost`.

Linear Project: [ferroswitch](https://linear.app/oncallalert/project/ferroswitch-3d64aa269ebb/overview) (`P-SAAS-7`)

## Milestones

1. [x] [SAAS-74](https://linear.app/oncallalert/issue/SAAS-74) — Project scaffold (`Cargo.toml` dependencies, `axum` server, `GET /health` endpoint returning JSON status, graceful shutdown, structured `tracing` logs, integration test)
   - Added `Cargo.toml`, `src/{lib,main,error,server,telemetry}.rs`, and `tests/health_test.rs` with `axum` `GET /health`, `thiserror` error types, JSON `tracing`, and graceful shutdown.
2. [x] [SAAS-75](https://linear.app/oncallalert/issue/SAAS-75) — Config loader (TOML + env var expansion for server, providers, and weighted API keys; hot-reloadable via `ArcSwap`, unit tests)
   - Added `src/config.rs` with `GatewayConfig`, `ProviderConfig`, `ApiKeyConfig`, `${VAR}`/`${VAR:-default}`/`env:VAR` expansion, `ConfigStore` (`ArcSwap`), and 5 unit tests.
3. [x] [SAAS-76](https://linear.app/oncallalert/issue/SAAS-76) — Unified request/response schema (OpenAI-compatible `POST /v1/chat/completions` request, response, usage, error, and streaming chunk types with `serde` round-trip tests) — *Added `src/schema.rs` (`ChatCompletionRequest`, `ChatCompletionResponse`, `ChatCompletionChunk`, `Usage`, `OpenAiErrorResponse`, and `serde` round-trip tests).*
4. [x] [SAAS-77](https://linear.app/oncallalert/issue/SAAS-77) — OpenAI provider adapter (non-streaming `POST /v1/chat/completions` via shared `reqwest` connection pool, auth headers, error mapping, mocked HTTP tests) — *Added `src/providers/openai.rs` (`OpenAiProvider`), `resolve_openai_target`, `POST /v1/chat/completions` handler, OpenAI error mapping, and 5 mocked HTTP integration tests.*
5. [x] [SAAS-78](https://linear.app/oncallalert/issue/SAAS-78) — Zero-copy SSE streaming (added `OpenAiProvider::chat_completions_stream` returning a `bytes::Bytes` pass-through stream, wired `stream: true` in `POST /v1/chat/completions` with `text/event-stream` / `no-cache` / `x-accel-buffering: no` headers, and added mocked SSE `[DONE]` & error pass-through tests)
6. [x] [SAAS-79](https://linear.app/oncallalert/issue/SAAS-79) — Anthropic provider adapter (OpenAI <-> Anthropic `/v1/messages` request/response conversion + SSE event translation to OpenAI chunk format, unit & mocked HTTP/SSE tests) — Added `AnthropicProvider`, generalized `resolve_target`, wired `/v1/chat/completions` dispatch, and added unit + mocked HTTP/SSE tests.
7. [x] [SAAS-80](https://linear.app/oncallalert/issue/SAAS-80) — Weighted API key selection + automatic retry/failover (`KeyPool` weighted selection with cooldowns, `RoutingConfig` & `ProviderConfig.fallbacks`, `resolve_targets` + `chat_completions_handler` retry/failover loop, 3 unit + 3 mock failover tests)
8. [x] [SAAS-81](https://linear.app/oncallalert/issue/SAAS-81) — SQLite store (`sqlx` migrations) + virtual API keys (bearer token auth middleware, per-key RPM/TPM rate limiting and spend/token budgets, CRUD/validation tests) — Added `migrations/0001_virtual_keys.sql`, `src/store.rs` (`VirtualKeyStore` + SHA-256 token hashing), `src/auth.rs` (`RateLimiter` + bearer auth + budget/model checks), `/admin/keys` CRUD endpoints, and unit + mocked integration tests.
9. [x] [SAAS-82](https://linear.app/oncallalert/issue/SAAS-82) — Prometheus `GET /metrics` endpoint (`MetricsRegistry` exposing `ferroswitch_requests_total`, `ferroswitch_request_duration_seconds`, and `ferroswitch_tokens_total` in `0.0.4` text format, wired into `chat_completions_handler`, plus unit and integration tests)
10. [x] [SAAS-83](https://linear.app/oncallalert/issue/SAAS-83) — MCP gateway / tool-routing support (upstream MCP server registry from config, `POST /mcp` JSON-RPC tool discovery/execution & `POST /v1/mcp/tool/execute` routing, mocked upstream MCP tests) — Added `McpServerConfig` in `src/config.rs`, `src/mcp.rs` (`McpGateway` with parallel `tools/list` namespacing, `tools_to_execute` allowlist filtering, and `tools/call` routing), `/mcp` and `/v1/mcp/tool/execute` routes in `src/server.rs`, `tests/mcp_test.rs`, and `/docs/concepts/mcp` website docs.

## Website & Docs

- [x] [SAAS-84](https://linear.app/oncallalert/issue/SAAS-84) — Open-source landing page (`/`) and Starlight MDX documentation (`/docs/*`) in `./website` with Astro, Starlight, Tailwind CSS, `CNAME` (`ferroswitch.bexiko.com`), and `.github/workflows/deploy-docs.yml` (`astro check && astro build` passing with 0 errors).
