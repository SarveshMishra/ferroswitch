use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{header, HeaderMap};

use crate::{
    error::GatewayError,
    store::{unix_timestamp_secs, VirtualKey, VirtualKeyStore},
};

const WINDOW_DURATION: Duration = Duration::from_secs(60);
const DEFAULT_USD_PER_1K_TOKENS: f64 = 0.002;

#[derive(Debug, Default)]
struct KeyRateWindow {
    requests: VecDeque<Instant>,
    tokens: VecDeque<(Instant, u64)>,
}

impl KeyRateWindow {
    fn prune(&mut self, now: Instant) {
        while let Some(&ts) = self.requests.front() {
            if now.saturating_duration_since(ts) >= WINDOW_DURATION {
                self.requests.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(ts, _)) = self.tokens.front() {
            if now.saturating_duration_since(ts) >= WINDOW_DURATION {
                self.tokens.pop_front();
            } else {
                break;
            }
        }
    }

    fn current_tokens(&self) -> u64 {
        self.tokens.iter().map(|(_, count)| *count).sum()
    }
}

/// Thread-safe 60-second sliding-window RPM/TPM rate limiter keyed by virtual key ID.
#[derive(Debug, Clone, Default)]
pub struct RateLimiter {
    windows: Arc<Mutex<HashMap<String, KeyRateWindow>>>,
}

impl RateLimiter {
    /// Creates a new empty [`RateLimiter`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Verifies RPM and TPM limits for `key_id` at `now` and records 1 request if allowed.
    pub fn check_and_record_request(
        &self,
        key_id: &str,
        rpm_limit: Option<i64>,
        tpm_limit: Option<i64>,
        now: Instant,
    ) -> Result<(), GatewayError> {
        let mut guard = self
            .windows
            .lock()
            .map_err(|_| GatewayError::Internal("rate limiter mutex poisoned".to_string()))?;
        let window = guard.entry(key_id.to_string()).or_default();
        window.prune(now);

        if let Some(rpm) = rpm_limit {
            if rpm >= 0 && window.requests.len() as i64 >= rpm {
                return Err(GatewayError::RateLimited(format!(
                    "RPM limit ({rpm}) exceeded for virtual key"
                )));
            }
        }

        if let Some(tpm) = tpm_limit {
            if tpm >= 0 && window.current_tokens() as i64 >= tpm {
                return Err(GatewayError::RateLimited(format!(
                    "TPM limit ({tpm}) exceeded for virtual key"
                )));
            }
        }

        window.requests.push_back(now);
        Ok(())
    }

    /// Records observed token usage for `key_id` into the 60-second TPM window.
    pub fn record_tokens(&self, key_id: &str, tokens: u64, now: Instant) {
        if tokens == 0 {
            return;
        }
        if let Ok(mut guard) = self.windows.lock() {
            let window = guard.entry(key_id.to_string()).or_default();
            window.prune(now);
            window.tokens.push_back((now, tokens));
        }
    }
}

/// Extracts a `Bearer` token from the `Authorization` header if present.
pub fn extract_bearer_token(headers: &HeaderMap) -> Result<Option<&str>, GatewayError> {
    let Some(raw) = headers.get(header::AUTHORIZATION) else {
        return Ok(None);
    };
    let value = raw.to_str().map_err(|_| {
        GatewayError::Unauthorized("invalid Authorization header encoding".to_string())
    })?;
    let Some(token) = value
        .strip_prefix("Bearer ")
        .or_else(|| value.strip_prefix("bearer "))
    else {
        return Err(GatewayError::Unauthorized(
            "Authorization header must use Bearer scheme".to_string(),
        ));
    };
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::Unauthorized(
            "Bearer token must not be empty".to_string(),
        ));
    }
    Ok(Some(trimmed))
}

/// Extracts a virtual API key from `Authorization: Bearer <token>` or `x-api-key`.
pub fn extract_api_token(headers: &HeaderMap) -> Result<Option<&str>, GatewayError> {
    if let Some(bearer) = extract_bearer_token(headers)? {
        return Ok(Some(bearer));
    }
    let Some(raw) = headers.get("x-api-key") else {
        return Ok(None);
    };
    let value = raw
        .to_str()
        .map_err(|_| GatewayError::Unauthorized("invalid x-api-key header encoding".to_string()))?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::Unauthorized(
            "x-api-key header must not be empty".to_string(),
        ));
    }
    Ok(Some(trimmed))
}

/// Validates admin access when `admin_token` is configured.
pub fn authorize_admin(
    headers: &HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), GatewayError> {
    let Some(expected) = expected_token else {
        return Ok(());
    };
    let presented = extract_bearer_token(headers)?
        .ok_or_else(|| GatewayError::Unauthorized("missing admin bearer token".to_string()))?;
    if presented != expected {
        return Err(GatewayError::Unauthorized(
            "invalid admin bearer token".to_string(),
        ));
    }
    Ok(())
}

/// Authenticates a request against the virtual key store and enforces model, budget, and rate limits.
pub async fn authorize_virtual_key(
    headers: &HeaderMap,
    require_virtual_key: bool,
    model: &str,
    store: &VirtualKeyStore,
    rate_limiter: &RateLimiter,
) -> Result<Option<VirtualKey>, GatewayError> {
    authorize_virtual_key_inner(
        headers,
        require_virtual_key,
        Some(model),
        store,
        rate_limiter,
    )
    .await
}

/// Authenticates a discovery request (such as `GET /v1/models`) without restricting to a single model.
pub async fn authorize_virtual_key_discovery(
    headers: &HeaderMap,
    require_virtual_key: bool,
    store: &VirtualKeyStore,
    rate_limiter: &RateLimiter,
) -> Result<Option<VirtualKey>, GatewayError> {
    authorize_virtual_key_inner(headers, require_virtual_key, None, store, rate_limiter).await
}

async fn authorize_virtual_key_inner(
    headers: &HeaderMap,
    require_virtual_key: bool,
    model: Option<&str>,
    store: &VirtualKeyStore,
    rate_limiter: &RateLimiter,
) -> Result<Option<VirtualKey>, GatewayError> {
    let token = extract_api_token(headers)?;
    let Some(raw_token) = token else {
        if require_virtual_key {
            return Err(GatewayError::Unauthorized(
                "missing Authorization Bearer or x-api-key virtual key".to_string(),
            ));
        }
        return Ok(None);
    };

    let key = store
        .get_key_by_raw_token(raw_token)
        .await?
        .ok_or_else(|| GatewayError::Unauthorized("invalid virtual API key".to_string()))?;

    validate_virtual_key_access_opt(&key, model, unix_timestamp_secs())?;
    rate_limiter.check_and_record_request(&key.id, key.rpm_limit, key.tpm_limit, Instant::now())?;

    Ok(Some(key))
}

/// Validates key activation, expiration, allowed models, and token/spend budgets.
pub fn validate_virtual_key_access(
    key: &VirtualKey,
    model: &str,
    now_unix: i64,
) -> Result<(), GatewayError> {
    validate_virtual_key_access_opt(key, Some(model), now_unix)
}

fn validate_virtual_key_access_opt(
    key: &VirtualKey,
    model: Option<&str>,
    now_unix: i64,
) -> Result<(), GatewayError> {
    if !key.enabled {
        return Err(GatewayError::Unauthorized(
            "virtual API key is disabled".to_string(),
        ));
    }
    if let Some(expires_at) = key.expires_at {
        if now_unix >= expires_at {
            return Err(GatewayError::Unauthorized(
                "virtual API key has expired".to_string(),
            ));
        }
    }
    if let Some(model) = model {
        if !key.allowed_models.is_empty() && !key.allowed_models.iter().any(|m| m == model) {
            return Err(GatewayError::Forbidden(format!(
                "virtual API key is not allowed to use model '{model}'"
            )));
        }
    }
    if let Some(token_budget) = key.token_budget {
        if key.tokens_used >= token_budget {
            return Err(GatewayError::BudgetExceeded(format!(
                "token budget ({token_budget}) exhausted"
            )));
        }
    }
    if let Some(spend_budget) = key.spend_budget_usd {
        if key.spend_used_usd >= spend_budget {
            return Err(GatewayError::BudgetExceeded(format!(
                "spend budget (${spend_budget:.4}) exhausted"
            )));
        }
    }
    Ok(())
}

/// Estimates USD spend from total token count using the default gateway rate.
pub fn estimate_spend_usd(total_tokens: u64) -> f64 {
    (total_tokens as f64 / 1000.0) * DEFAULT_USD_PER_1K_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> VirtualKey {
        VirtualKey {
            id: "vk-1".to_string(),
            name: "test".to_string(),
            key_prefix: "fs-vk-test".to_string(),
            enabled: true,
            rpm_limit: Some(2),
            tpm_limit: Some(100),
            token_budget: Some(1000),
            tokens_used: 0,
            spend_budget_usd: Some(5.0),
            spend_used_usd: 0.0,
            allowed_models: vec!["gpt-4o-mini".to_string()],
            expires_at: Some(2000),
            created_at: 1000,
            updated_at: 1000,
        }
    }

    #[test]
    fn rate_limiter_enforces_rpm_and_tpm_windows() {
        let limiter = RateLimiter::new();
        let t0 = Instant::now();

        assert!(limiter
            .check_and_record_request("vk-1", Some(2), Some(100), t0)
            .is_ok());
        assert!(limiter
            .check_and_record_request("vk-1", Some(2), Some(100), t0 + Duration::from_secs(1))
            .is_ok());

        let rpm_err = limiter
            .check_and_record_request("vk-1", Some(2), Some(100), t0 + Duration::from_secs(2))
            .unwrap_err();
        assert!(matches!(rpm_err, GatewayError::RateLimited(_)));

        // After 61s, RPM window resets, but let's test TPM limit.
        let t1 = t0 + Duration::from_secs(61);
        limiter.record_tokens("vk-1", 100, t1);
        let tpm_err = limiter
            .check_and_record_request("vk-1", Some(2), Some(100), t1 + Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(tpm_err, GatewayError::RateLimited(_)));
    }

    #[test]
    fn access_validation_checks_enabled_expiry_models_and_budgets() {
        let mut key = sample_key();
        assert!(validate_virtual_key_access(&key, "gpt-4o-mini", 1500).is_ok());

        let wrong_model = validate_virtual_key_access(&key, "claude-3-5-sonnet", 1500).unwrap_err();
        assert!(matches!(wrong_model, GatewayError::Forbidden(_)));

        let expired = validate_virtual_key_access(&key, "gpt-4o-mini", 2000).unwrap_err();
        assert!(matches!(expired, GatewayError::Unauthorized(_)));

        key.tokens_used = 1000;
        let token_budget = validate_virtual_key_access(&key, "gpt-4o-mini", 1500).unwrap_err();
        assert!(matches!(token_budget, GatewayError::BudgetExceeded(_)));

        key.tokens_used = 0;
        key.spend_used_usd = 5.0;
        let spend_budget = validate_virtual_key_access(&key, "gpt-4o-mini", 1500).unwrap_err();
        assert!(matches!(spend_budget, GatewayError::BudgetExceeded(_)));

        key.enabled = false;
        let disabled = validate_virtual_key_access(&key, "gpt-4o-mini", 1500).unwrap_err();
        assert!(matches!(disabled, GatewayError::Unauthorized(_)));
    }
}
