//! Upstream AI provider adapters and target resolution.

pub mod openai;

use crate::{
    config::{GatewayConfig, ProviderConfig, ProviderKind},
    error::GatewayError,
    providers::openai::DEFAULT_OPENAI_BASE_URL,
};

/// Resolved upstream target for an OpenAI-compatible request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub provider_name: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

/// Resolves an enabled OpenAI provider, API key, and model name from `config`.
///
/// Supports both `<provider>/<model>` prefixes (e.g. `openai/gpt-4o-mini`) and
/// bare model names (e.g. `gpt-4o-mini`).
pub fn resolve_openai_target(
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
        if !provider.enabled || provider.kind != ProviderKind::OpenAi {
            return Err(GatewayError::NoProviderAvailable(format!(
                "provider '{name}' is not an enabled OpenAI provider"
            )));
        }
        return target_from_provider(name, provider, model);
    }

    // Prefer a provider explicitly listing the model, otherwise fall back to the
    // first enabled OpenAI provider with an empty model allow-list.
    let mut fallback: Option<(&String, &ProviderConfig)> = None;
    for (name, provider) in &config.providers {
        if !provider.enabled || provider.kind != ProviderKind::OpenAi {
            continue;
        }
        if provider.models.iter().any(|m| m == &model) {
            return target_from_provider(name, provider, model);
        }
        if provider.models.is_empty() && fallback.is_none() {
            fallback = Some((name, provider));
        }
    }

    if let Some((name, provider)) = fallback {
        return target_from_provider(name, provider, model);
    }

    Err(GatewayError::NoProviderAvailable(format!(
        "no enabled OpenAI provider found for model '{requested_model}'"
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

    let base_url = provider
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OPENAI_BASE_URL)
        .to_string();

    Ok(ResolvedTarget {
        provider_name: name.to_string(),
        base_url,
        api_key,
        model,
    })
}
