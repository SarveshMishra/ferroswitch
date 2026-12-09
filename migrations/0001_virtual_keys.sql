CREATE TABLE IF NOT EXISTS virtual_keys (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    rpm_limit INTEGER,
    tpm_limit INTEGER,
    token_budget INTEGER,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    spend_budget_usd REAL,
    spend_used_usd REAL NOT NULL DEFAULT 0.0,
    allowed_models TEXT NOT NULL DEFAULT '[]',
    expires_at INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_virtual_keys_key_hash ON virtual_keys(key_hash);
