# AGENTS.md — Ferroswitch

Instructions for coding agents working in `/home/sarvesh/repos/personal/ferroswitch`.

## 1. Project Overview

`ferroswitch` is a clean-room, single-binary Rust AI gateway for multi-provider routing, failover, and streaming.

## 2. Clean-Room & Reference Policy

- You may inspect `../bifrost` (`core/`, `framework/`, and `transports/bifrost-http/`) **strictly** as a behavioral and API-compatibility reference (endpoints, request/response schemas, key selection semantics, failover behavior, governance rules, MCP routing).
- **Do NOT** copy Go code, comments, or Bifrost branding into `ferroswitch`. All Rust code must be clean-room.

## 3. Linear & Progress Tracking

- All implementation progress must be tracked as Linear tickets attached to the **ferroswitch** project:
  - Project: `P-SAAS-7` (`https://linear.app/oncallalert/project/ferroswitch-3d64aa269ebb/overview`)
  - Team: `SAAS`
- Keep `PROGRESS.md` in sync with Linear:
  - When starting a milestone, move its Linear issue to **In Progress**.
  - If new work or follow-up tasks arise, create a Linear issue attached to `P-SAAS-7` before or alongside implementing it.
  - When a milestone is implemented and all tests pass, move its Linear issue to **Done** (with a brief summary comment) and check off the item in `PROGRESS.md`.

## 4. Development & Verification Standards

- Work in small, atomic milestones—one ticket per turn where practical.
- Every milestone must include unit and/or mocked integration tests (no live external API keys required for `cargo test`).
- Before marking any task complete, run `cargo test` (and `cargo clippy --all-targets` when applicable) and verify all tests pass.
- Keep responses and code clean, idiomatic Rust without duplicating logic.

## 5. Website & Documentation Consistency

- Whenever a feature or milestone is added or changed, update `./website` (both the landing/feature page `website/src/pages/index.astro` and relevant docs in `website/src/content/docs/`) so that features, endpoints, metrics, and configuration examples stay consistent across code and docs when branches merge.
- Verify website changes with `ASTRO_TELEMETRY_DISABLED=1 XDG_CONFIG_HOME=/tmp npm run build` inside `website/`.
