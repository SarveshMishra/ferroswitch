use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sqlx::{sqlite::SqlitePoolOptions, FromRow, SqlitePool};
use uuid::Uuid;

use crate::error::GatewayError;

const KEY_PREFIX: &str = "fs-vk-";

/// Public metadata and quota state for a stored virtual API key.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VirtualKey {
    pub id: String,
    pub name: String,
    pub key_prefix: String,
    pub enabled: bool,
    pub rpm_limit: Option<i64>,
    pub tpm_limit: Option<i64>,
    pub token_budget: Option<i64>,
    pub tokens_used: i64,
    pub spend_budget_usd: Option<f64>,
    pub spend_used_usd: f64,
    pub allowed_models: Vec<String>,
    pub expires_at: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Request payload for `POST /admin/keys`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct CreateVirtualKeyRequest {
    pub name: String,
    #[serde(default)]
    pub rpm_limit: Option<i64>,
    #[serde(default)]
    pub tpm_limit: Option<i64>,
    #[serde(default)]
    pub token_budget: Option<i64>,
    #[serde(default)]
    pub spend_budget_usd: Option<f64>,
    #[serde(default)]
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub expires_at: Option<i64>,
}

/// Response payload returned once when creating a virtual API key.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateVirtualKeyResponse {
    pub key: String,
    #[serde(flatten)]
    pub record: VirtualKey,
}

/// Request payload for `PATCH /admin/keys/{id}`.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct UpdateVirtualKeyRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub rpm_limit: Option<i64>,
    #[serde(default)]
    pub tpm_limit: Option<i64>,
    #[serde(default)]
    pub token_budget: Option<i64>,
    #[serde(default)]
    pub spend_budget_usd: Option<f64>,
    #[serde(default)]
    pub allowed_models: Option<Vec<String>>,
    #[serde(default)]
    pub expires_at: Option<i64>,
}

#[derive(Debug, FromRow)]
struct VirtualKeyRow {
    id: String,
    name: String,
    key_prefix: String,
    enabled: i64,
    rpm_limit: Option<i64>,
    tpm_limit: Option<i64>,
    token_budget: Option<i64>,
    tokens_used: i64,
    spend_budget_usd: Option<f64>,
    spend_used_usd: f64,
    allowed_models: String,
    expires_at: Option<i64>,
    created_at: i64,
    updated_at: i64,
}

impl TryFrom<VirtualKeyRow> for VirtualKey {
    type Error = GatewayError;

    fn try_from(row: VirtualKeyRow) -> Result<Self, Self::Error> {
        let allowed_models: Vec<String> = serde_json::from_str(&row.allowed_models)
            .map_err(|err| GatewayError::Internal(format!("invalid allowed_models JSON: {err}")))?;
        Ok(Self {
            id: row.id,
            name: row.name,
            key_prefix: row.key_prefix,
            enabled: row.enabled != 0,
            rpm_limit: row.rpm_limit,
            tpm_limit: row.tpm_limit,
            token_budget: row.token_budget,
            tokens_used: row.tokens_used,
            spend_budget_usd: row.spend_budget_usd,
            spend_used_usd: row.spend_used_usd,
            allowed_models,
            expires_at: row.expires_at,
            created_at: row.created_at,
            updated_at: row.updated_at,
        })
    }
}

/// SQLite-backed store for virtual API keys, quotas, and usage accounting.
#[derive(Debug, Clone)]
pub struct VirtualKeyStore {
    pool: SqlitePool,
}

impl VirtualKeyStore {
    /// Connects to the SQLite database at `database_url` and runs embedded migrations.
    pub async fn connect(database_url: &str) -> Result<Self, GatewayError> {
        let mut options = SqlitePoolOptions::new();
        if database_url == "sqlite::memory:" || database_url.contains("mode=memory") {
            options = options.max_connections(1);
        }
        let pool = options.connect(database_url).await?;
        let store = Self { pool };
        store.migrate().await?;
        Ok(store)
    }

    /// Creates a lazy in-memory SQLite pool for synchronous initialization.
    pub fn in_memory_lazy() -> Self {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_lazy("sqlite::memory:")
            .expect("sqlite::memory: URL is always valid");
        Self { pool }
    }

    /// Runs embedded SQLite schema migrations.
    pub async fn migrate(&self) -> Result<(), GatewayError> {
        sqlx::migrate!("./migrations").run(&self.pool).await?;
        Ok(())
    }

    /// Creates a new virtual API key and returns the raw bearer token once.
    pub async fn create_key(
        &self,
        req: CreateVirtualKeyRequest,
    ) -> Result<CreateVirtualKeyResponse, GatewayError> {
        validate_create_request(&req)?;

        let id = Uuid::new_v4().to_string();
        let raw_key = format!("{KEY_PREFIX}{}", Uuid::new_v4().simple());
        let key_hash = hash_token(&raw_key);
        let key_prefix: String = raw_key.chars().take(12).collect();
        let allowed_models_json = serde_json::to_string(&req.allowed_models)
            .map_err(|err| GatewayError::Internal(format!("failed to serialize models: {err}")))?;
        let now = unix_timestamp_secs();

        sqlx::query(
            r#"
            INSERT INTO virtual_keys (
                id, name, key_hash, key_prefix, enabled,
                rpm_limit, tpm_limit, token_budget, tokens_used,
                spend_budget_usd, spend_used_usd, allowed_models,
                expires_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, 0, ?, 0.0, ?, ?, ?, ?)
            "#,
        )
        .bind(&id)
        .bind(req.name.trim())
        .bind(&key_hash)
        .bind(&key_prefix)
        .bind(req.rpm_limit)
        .bind(req.tpm_limit)
        .bind(req.token_budget)
        .bind(req.spend_budget_usd)
        .bind(&allowed_models_json)
        .bind(req.expires_at)
        .bind(now)
        .bind(now)
        .execute(&self.pool)
        .await?;

        let record = VirtualKey {
            id,
            name: req.name.trim().to_string(),
            key_prefix,
            enabled: true,
            rpm_limit: req.rpm_limit,
            tpm_limit: req.tpm_limit,
            token_budget: req.token_budget,
            tokens_used: 0,
            spend_budget_usd: req.spend_budget_usd,
            spend_used_usd: 0.0,
            allowed_models: req.allowed_models,
            expires_at: req.expires_at,
            created_at: now,
            updated_at: now,
        };

        Ok(CreateVirtualKeyResponse {
            key: raw_key,
            record,
        })
    }

    /// Fetches a virtual key by its UUID.
    pub async fn get_key_by_id(&self, id: &str) -> Result<Option<VirtualKey>, GatewayError> {
        let row: Option<VirtualKeyRow> = sqlx::query_as(
            r#"
            SELECT id, name, key_prefix, enabled, rpm_limit, tpm_limit,
                   token_budget, tokens_used, spend_budget_usd, spend_used_usd,
                   allowed_models, expires_at, created_at, updated_at
            FROM virtual_keys
            WHERE id = ?
            "#,
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;

        row.map(VirtualKey::try_from).transpose()
    }

    /// Looks up a virtual key by hashing the presented raw bearer token.
    pub async fn get_key_by_raw_token(
        &self,
        raw_token: &str,
    ) -> Result<Option<VirtualKey>, GatewayError> {
        let key_hash = hash_token(raw_token);
        let row: Option<VirtualKeyRow> = sqlx::query_as(
            r#"
            SELECT id, name, key_prefix, enabled, rpm_limit, tpm_limit,
                   token_budget, tokens_used, spend_budget_usd, spend_used_usd,
                   allowed_models, expires_at, created_at, updated_at
            FROM virtual_keys
            WHERE key_hash = ?
            "#,
        )
        .bind(&key_hash)
        .fetch_optional(&self.pool)
        .await?;

        row.map(VirtualKey::try_from).transpose()
    }

    /// Lists all virtual keys ordered by creation time descending.
    pub async fn list_keys(&self) -> Result<Vec<VirtualKey>, GatewayError> {
        let rows: Vec<VirtualKeyRow> = sqlx::query_as(
            r#"
            SELECT id, name, key_prefix, enabled, rpm_limit, tpm_limit,
                   token_budget, tokens_used, spend_budget_usd, spend_used_usd,
                   allowed_models, expires_at, created_at, updated_at
            FROM virtual_keys
            ORDER BY created_at DESC, id ASC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;

        rows.into_iter().map(VirtualKey::try_from).collect()
    }

    /// Updates mutable fields of an existing virtual key.
    pub async fn update_key(
        &self,
        id: &str,
        req: UpdateVirtualKeyRequest,
    ) -> Result<Option<VirtualKey>, GatewayError> {
        let Some(mut existing) = self.get_key_by_id(id).await? else {
            return Ok(None);
        };

        if let Some(name) = req.name {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(GatewayError::BadRequest(
                    "virtual key name must not be empty".to_string(),
                ));
            }
            existing.name = trimmed.to_string();
        }
        if let Some(enabled) = req.enabled {
            existing.enabled = enabled;
        }
        if let Some(rpm_limit) = req.rpm_limit {
            validate_positive_i64("rpm_limit", rpm_limit)?;
            existing.rpm_limit = Some(rpm_limit);
        }
        if let Some(tpm_limit) = req.tpm_limit {
            validate_positive_i64("tpm_limit", tpm_limit)?;
            existing.tpm_limit = Some(tpm_limit);
        }
        if let Some(token_budget) = req.token_budget {
            validate_positive_i64("token_budget", token_budget)?;
            existing.token_budget = Some(token_budget);
        }
        if let Some(spend_budget_usd) = req.spend_budget_usd {
            validate_positive_f64("spend_budget_usd", spend_budget_usd)?;
            existing.spend_budget_usd = Some(spend_budget_usd);
        }
        if let Some(allowed_models) = req.allowed_models {
            existing.allowed_models = allowed_models;
        }
        if let Some(expires_at) = req.expires_at {
            existing.expires_at = Some(expires_at);
        }
        existing.updated_at = unix_timestamp_secs();

        let allowed_models_json = serde_json::to_string(&existing.allowed_models)
            .map_err(|err| GatewayError::Internal(format!("failed to serialize models: {err}")))?;

        sqlx::query(
            r#"
            UPDATE virtual_keys
            SET name = ?, enabled = ?, rpm_limit = ?, tpm_limit = ?,
                token_budget = ?, spend_budget_usd = ?, allowed_models = ?,
                expires_at = ?, updated_at = ?
            WHERE id = ?
            "#,
        )
        .bind(&existing.name)
        .bind(i64::from(existing.enabled))
        .bind(existing.rpm_limit)
        .bind(existing.tpm_limit)
        .bind(existing.token_budget)
        .bind(existing.spend_budget_usd)
        .bind(&allowed_models_json)
        .bind(existing.expires_at)
        .bind(existing.updated_at)
        .bind(&existing.id)
        .execute(&self.pool)
        .await?;

        Ok(Some(existing))
    }

    /// Deletes a virtual key by ID, returning `true` if a row was removed.
    pub async fn delete_key(&self, id: &str) -> Result<bool, GatewayError> {
        let result = sqlx::query("DELETE FROM virtual_keys WHERE id = ?")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Atomically increments token and spend usage for a virtual key.
    pub async fn record_usage(
        &self,
        id: &str,
        tokens: i64,
        spend_usd: f64,
    ) -> Result<(), GatewayError> {
        let now = unix_timestamp_secs();
        sqlx::query(
            r#"
            UPDATE virtual_keys
            SET tokens_used = tokens_used + ?,
                spend_used_usd = spend_used_usd + ?,
                updated_at = ?
            WHERE id = ?
            "#,
        )
        .bind(tokens.max(0))
        .bind(spend_usd.max(0.0))
        .bind(now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

/// Computes the SHA-256 hex digest of a raw bearer token.
pub fn hash_token(raw_token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_token.as_bytes());
    hex::encode(hasher.finalize())
}

/// Returns the current Unix timestamp in whole seconds.
pub fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn validate_create_request(req: &CreateVirtualKeyRequest) -> Result<(), GatewayError> {
    if req.name.trim().is_empty() {
        return Err(GatewayError::BadRequest(
            "virtual key name must not be empty".to_string(),
        ));
    }
    if let Some(rpm) = req.rpm_limit {
        validate_positive_i64("rpm_limit", rpm)?;
    }
    if let Some(tpm) = req.tpm_limit {
        validate_positive_i64("tpm_limit", tpm)?;
    }
    if let Some(budget) = req.token_budget {
        validate_positive_i64("token_budget", budget)?;
    }
    if let Some(spend) = req.spend_budget_usd {
        validate_positive_f64("spend_budget_usd", spend)?;
    }
    Ok(())
}

fn validate_positive_i64(field: &str, value: i64) -> Result<(), GatewayError> {
    if value <= 0 {
        return Err(GatewayError::BadRequest(format!(
            "{field} must be greater than 0"
        )));
    }
    Ok(())
}

fn validate_positive_f64(field: &str, value: f64) -> Result<(), GatewayError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(GatewayError::BadRequest(format!(
            "{field} must be a finite number greater than 0"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn crud_and_usage_roundtrip() {
        let store = VirtualKeyStore::connect("sqlite::memory:")
            .await
            .expect("connect in-memory sqlite");

        let created = store
            .create_key(CreateVirtualKeyRequest {
                name: "team-alpha".to_string(),
                rpm_limit: Some(60),
                tpm_limit: Some(10_000),
                token_budget: Some(50_000),
                spend_budget_usd: Some(25.0),
                allowed_models: vec!["gpt-4o-mini".to_string()],
                expires_at: None,
            })
            .await
            .expect("create key");

        assert!(created.key.starts_with(KEY_PREFIX));
        assert_eq!(created.record.name, "team-alpha");
        assert!(created.record.enabled);

        let by_token = store
            .get_key_by_raw_token(&created.key)
            .await
            .expect("lookup by token")
            .expect("key exists");
        assert_eq!(by_token.id, created.record.id);

        store
            .record_usage(&created.record.id, 1200, 0.25)
            .await
            .expect("record usage");

        let updated = store
            .update_key(
                &created.record.id,
                UpdateVirtualKeyRequest {
                    enabled: Some(false),
                    rpm_limit: Some(120),
                    ..Default::default()
                },
            )
            .await
            .expect("update key")
            .expect("key exists");
        assert!(!updated.enabled);
        assert_eq!(updated.rpm_limit, Some(120));
        assert_eq!(updated.tokens_used, 1200);
        assert!((updated.spend_used_usd - 0.25).abs() < f64::EPSILON);

        let listed = store.list_keys().await.expect("list keys");
        assert_eq!(listed.len(), 1);

        assert!(store.delete_key(&created.record.id).await.expect("delete"));
        assert!(store.list_keys().await.expect("list empty").is_empty());
    }
}
