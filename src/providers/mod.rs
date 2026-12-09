//! Upstream AI provider adapters and target resolution.

pub mod anthropic;
pub mod openai;

use crate::{
    config::{GatewayConfig, ProviderConfig, ProviderKind},
    error::GatewayError,
    providers::{
        anthropic::DEFAULT_ANTHROPIC_BASE_URL, openai::DEFAULT_OPENAI_BASE_URL,
    },
};

/// Resolved upstream target for a chat completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub provider_name: String,
    pub provider_kind: ProviderKind,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

/// Resolves an enabled provider, API key, and model name from `config`.
///
/// Supports both `<provider>/<model>` prefixes (e.g. `anthropic/claude-3-5-sonnet-20241022`)
/// and bare model names (e.g. `gpt-4o-mini`, `claude-3-5-sonnet-20241022`).
pub fn resolve_target(
    config: &GatewayConfig,
    requested_model: &str,
) -> Result<ResolvedTarget, GatewayError> {
    let (explicit_provider, model) = match requested_model.split_once('/') {
        Some((provider, model)) if config.providers.contains_key(provider) => {
            (Some(provider), model.to_string())
        }
        _ => (None, requested_model.to_string()),
    };

    if let Some(name) = explicit_provider {
        let provider = &config.providers[name];
        if !provider.enabled {
            return Err(GatewayError::NoProviderAvailable(format!(
                "provider '{name}' is disabled"
            )));
        }
        return target_from_provider(name, provider, model);
    }

    // 1. Prefer an enabled provider that explicitly lists this model.
    for (name, provider) in &config.providers {
        if provider.enabled && provider.models.iter().any(|m| m == &model) {
            return target_from_provider(name, provider, model);
        }
    }

    // 2. Otherwise fall back to an enabled provider with an empty model allow-list,
    //    preferring Anthropic for `claude-*` models and OpenAI otherwise.
    let preferred_kind = if model.starts_with("claude-") {
        ProviderKind::Anthropic
    } else {
        ProviderKind::OpenAi
    };

    let mut any_fallback: Option<(&String, &ProviderConfig)> = None;
    for (name, provider) in &config.providers {
        if !provider.enabled || !provider.models.is_empty() {
            continue;
        }
        if provider.kind == preferred_kind {
            return target_from_provider(name, provider, model);
        }
        if any_fallback.is_none() {
            any_fallback = Some((name, provider));
        }
    }

    if let Some((name, provider)) = any_fallback {
        return target_from_provider(name, provider, model);
    }

    Err(GatewayError::NoProviderAvailable(format!(
        "no enabled provider found for model '{requested_model}'"
    )))
}

fn target_from_provider(
    name: &str,
    provider: &ProviderConfig,
    model: String,
) -> Result<ResolvedTarget, GatewayError> {
    let api_key = provider
        .keys
        .iter()
        .find(|k| k.enabled && k.weight > 0)
        .map(|k| k.value.clone())
        .ok_or_else(|| {
            GatewayError::NoProviderAvailable(format!(
                "provider '{name}' has no enabled API keys"
            ))
        })?;

    let default_base_url = match provider.kind {
        ProviderKind::OpenAi | ProviderKind::Custom => DEFAULT_OPENAI_BASE_URL,
        ProviderKind::Anthropic => DEFAULT_ANTHROPIC_BASE_URL,
    };

    let base_url = provider
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_base_url)
        .to_string();

    Ok(ResolvedTarget {
        provider_name: name.to_string(),
        provider_kind: provider.kind,
        base_url,
        api_key,
        model,
    })
}
