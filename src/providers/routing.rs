use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;

use crate::config::ApiKeyConfig;
use crate::error::GatewayError;

/// Tracks per-provider API key cooldowns and performs weighted key selection.
#[derive(Debug, Clone)]
pub struct KeyPool {
    cooldowns: Arc<Mutex<HashMap<(String, usize), Instant>>>,
    rng_state: Arc<AtomicU64>,
}

impl Default for KeyPool {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyPool {
    /// Creates a new [`KeyPool`] seeded from the system clock.
    pub fn new() -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        Self {
            cooldowns: Arc::new(Mutex::new(HashMap::new())),
            rng_state: Arc::new(AtomicU64::new(seed | 1)),
        }
    }

    /// Selects an eligible key index for `provider` and `model` using weighted random selection.
    pub fn select_key(
        &self,
        provider: &str,
        keys: &[ApiKeyConfig],
        model: &str,
        excluded_indices: &[usize],
    ) -> Option<usize> {
        self.select_key_with_roll(
            provider,
            keys,
            model,
            excluded_indices,
            Instant::now(),
            self.next_roll(),
        )
    }

    /// Deterministic variant of [`Self::select_key`] accepting an explicit `now` and `roll`.
    pub fn select_key_with_roll(
        &self,
        provider: &str,
        keys: &[ApiKeyConfig],
        model: &str,
        excluded_indices: &[usize],
        now: Instant,
        roll: u64,
    ) -> Option<usize> {
        let candidates: Vec<(usize, u64)> = keys
            .iter()
            .enumerate()
            .filter(|(idx, key)| {
                key.enabled
                    && !key.value.trim().is_empty()
                    && (key.models.is_empty() || key.models.iter().any(|m| m == model))
                    && !excluded_indices.contains(idx)
                    && !self.is_in_cooldown(provider, *idx, now)
            })
            .map(|(idx, key)| (idx, u64::from(key.weight.max(1))))
            .collect();

        let total_weight: u64 = candidates.iter().map(|(_, w)| *w).sum();
        if total_weight == 0 {
            return None;
        }

        let mut target = roll % total_weight;
        for (idx, weight) in candidates {
            if target < weight {
                return Some(idx);
            }
            target -= weight;
        }

        None
    }

    /// Returns `true` if the key at `(provider, key_idx)` is currently in cooldown at `now`.
    pub fn is_in_cooldown(&self, provider: &str, key_idx: usize, now: Instant) -> bool {
        let Ok(mut guard) = self.cooldowns.lock() else {
            return false;
        };
        let lookup = (provider.to_string(), key_idx);
        match guard.get(&lookup).copied() {
            Some(until) if until > now => true,
            Some(_) => {
                guard.remove(&lookup);
                false
            }
            None => false,
        }
    }

    /// Places `(provider, key_idx)` into cooldown for `duration` starting at `now`.
    pub fn mark_cooldown(&self, provider: &str, key_idx: usize, duration: Duration, now: Instant) {
        if duration.is_zero() {
            return;
        }
        if let Ok(mut guard) = self.cooldowns.lock() {
            guard.insert((provider.to_string(), key_idx), now + duration);
        }
    }

    fn next_roll(&self) -> u64 {
        // SplitMix64 step over an atomic counter for lock-free thread-safe PRNG rolls.
        let prev = self
            .rng_state
            .fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
        let mut z = prev.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Returns `true` if `err` represents a transient or key-level failure that should trigger retry/failover.
pub fn is_retryable_error(err: &GatewayError) -> bool {
    match err {
        GatewayError::UpstreamTransport(_) => true,
        GatewayError::UpstreamResponse { status, .. } => {
            *status == StatusCode::TOO_MANY_REQUESTS
                || *status == StatusCode::REQUEST_TIMEOUT
                || *status == StatusCode::UNAUTHORIZED
                || *status == StatusCode::FORBIDDEN
                || status.is_server_error()
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(value: &str, weight: u32) -> ApiKeyConfig {
        ApiKeyConfig {
            id: None,
            value: value.to_string(),
            weight,
            models: Vec::new(),
            enabled: true,
        }
    }

    #[test]
    fn weighted_selection_respects_weights_deterministically() {
        let pool = KeyPool::new();
        let keys = vec![key("k0", 9), key("k1", 1)];
        let now = Instant::now();

        for roll in 0..9 {
            assert_eq!(
                pool.select_key_with_roll("openai", &keys, "gpt-4o", &[], now, roll),
                Some(0)
            );
        }
        assert_eq!(
            pool.select_key_with_roll("openai", &keys, "gpt-4o", &[], now, 9),
            Some(1)
        );
        assert_eq!(
            pool.select_key_with_roll("openai", &keys, "gpt-4o", &[], now, 10),
            Some(0)
        );
    }

    #[test]
    fn selection_filters_disabled_empty_model_excluded_and_cooled_down_keys() {
        let pool = KeyPool::new();
        let now = Instant::now();
        let mut keys = vec![
            key("disabled", 10),
            key("   ", 10),
            key("wrong-model", 10),
            key("excluded", 10),
            key("cooled", 10),
            key("usable", 1),
        ];
        keys[0].enabled = false;
        keys[2].models = vec!["gpt-3.5-turbo".to_string()];

        pool.mark_cooldown("openai", 4, Duration::from_secs(30), now);

        assert_eq!(
            pool.select_key_with_roll("openai", &keys, "gpt-4o", &[3], now, 0),
            Some(5)
        );

        // Once cooldown expires, key 4 becomes eligible again.
        let later = now + Duration::from_secs(31);
        assert_eq!(
            pool.select_key_with_roll("openai", &keys, "gpt-4o", &[3], later, 0),
            Some(4)
        );
    }

    #[test]
    fn retryable_error_classification_matches_policy() {
        fn upstream_err(status: StatusCode, msg: &str) -> GatewayError {
            let body: crate::schema::OpenAiErrorResponse = serde_json::from_value(
                serde_json::json!({
                    "error": {
                        "message": msg,
                        "type": "upstream_error"
                    }
                }),
            )
            .expect("valid error payload");
            GatewayError::UpstreamResponse { status, body }
        }

        assert!(is_retryable_error(&upstream_err(
            StatusCode::TOO_MANY_REQUESTS,
            "rate limit"
        )));
        assert!(is_retryable_error(&upstream_err(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable"
        )));
        assert!(is_retryable_error(&upstream_err(
            StatusCode::UNAUTHORIZED,
            "bad key"
        )));
        assert!(!is_retryable_error(&upstream_err(
            StatusCode::BAD_REQUEST,
            "bad request"
        )));
        assert!(!is_retryable_error(&GatewayError::BadRequest(
            "invalid".to_string()
        )));
    }
}
