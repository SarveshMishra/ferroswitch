//! Upstream AI provider adapters and target resolution.

pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod routing;

use crate::{
    config::{GatewayConfig, ProviderConfig, ProviderKind},
    error::GatewayError,
    providers::{
        anthropic::DEFAULT_ANTHROPIC_BASE_URL, gemini::DEFAULT_GEMINI_BASE_URL,
        openai::DEFAULT_OPENAI_BASE_URL,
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

/// Ordered candidate provider for a request before selecting a specific API key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderCandidate {
    pub provider_name: String,
    pub provider_kind: ProviderKind,
    pub base_url: String,
    pub model: String,
}

/// Resolves an ordered list of candidate providers (primary matches plus configured fallbacks).
pub fn resolve_targets(
    config: &crate::config::GatewayConfig,
    raw_model: &str,
) -> Result<Vec<ProviderCandidate>, crate::error::GatewayError> {
    let trimmed = raw_model.trim();
    if trimmed.is_empty() {
        return Err(crate::error::GatewayError::BadRequest(
            "model must not be empty".to_string(),
        ));
    }

    let mut ordered_names: Vec<String> = Vec::new();
    let model_name: String;

    if let Some((provider_name, model)) = trimmed.split_once('/') {
        let model_trimmed = model.trim();
        if provider_name.is_empty() || model_trimmed.is_empty() {
            return Err(crate::error::GatewayError::BadRequest(format!(
                "invalid provider-prefixed model '{raw_model}'"
            )));
        }
        let primary = config
            .providers
            .get(provider_name)
            .filter(|p| p.enabled)
            .ok_or_else(|| {
                crate::error::GatewayError::NoProviderAvailable(raw_model.to_string())
            })?;
        if !primary.models.is_empty() && !primary.models.iter().any(|m| m == model_trimmed) {
            return Err(crate::error::GatewayError::NoProviderAvailable(
                raw_model.to_string(),
            ));
        }
        model_name = model_trimmed.to_string();
        push_provider_with_fallbacks(config, provider_name, &mut ordered_names);
    } else {
        model_name = trimmed.to_string();
        let explicit: Vec<&str> = config
            .providers
            .iter()
            .filter(|(_, p)| p.enabled && p.models.iter().any(|m| m == trimmed))
            .map(|(name, _)| name.as_str())
            .collect();

        if !explicit.is_empty() {
            for name in explicit {
                push_provider_with_fallbacks(config, name, &mut ordered_names);
            }
        } else {
            let prefer_anthropic = trimmed.starts_with("claude-");
            let prefer_gemini = trimmed.starts_with("gemini-");
            for (name, p) in &config.providers {
                if !p.enabled || !p.models.is_empty() {
                    continue;
                }
                let matches = if prefer_anthropic {
                    p.kind == crate::config::ProviderKind::Anthropic
                } else if prefer_gemini {
                    p.kind == crate::config::ProviderKind::Gemini
                } else {
                    matches!(
                        p.kind,
                        crate::config::ProviderKind::OpenAi | crate::config::ProviderKind::Custom
                    )
                };
                if matches {
                    push_provider_with_fallbacks(config, name, &mut ordered_names);
                }
            }
        }
    }

    let mut candidates = Vec::new();
    for name in ordered_names {
        let Some(provider) = config.providers.get(&name).filter(|p| p.enabled) else {
            continue;
        };
        let base_url = match provider.base_url.as_deref() {
            Some(url) if !url.trim().is_empty() => url.trim_end_matches('/').to_string(),
            _ => match provider.kind {
                crate::config::ProviderKind::OpenAi => DEFAULT_OPENAI_BASE_URL.to_string(),
                crate::config::ProviderKind::Anthropic => DEFAULT_ANTHROPIC_BASE_URL.to_string(),
                crate::config::ProviderKind::Gemini => DEFAULT_GEMINI_BASE_URL.to_string(),
                crate::config::ProviderKind::Custom => {
                    return Err(crate::error::GatewayError::Config(format!(
                        "provider '{name}' with kind=custom requires base_url"
                    )));
                }
            },
        };
        candidates.push(ProviderCandidate {
            provider_name: name,
            provider_kind: provider.kind,
            base_url,
            model: model_name.clone(),
        });
    }

    if candidates.is_empty() {
        return Err(crate::error::GatewayError::NoProviderAvailable(
            raw_model.to_string(),
        ));
    }

    Ok(candidates)
}

fn push_provider_with_fallbacks(
    config: &crate::config::GatewayConfig,
    name: &str,
    ordered: &mut Vec<String>,
) {
    if !ordered.iter().any(|existing| existing == name) {
        ordered.push(name.to_string());
    }
    if let Some(provider) = config.providers.get(name) {
        for fb in &provider.fallbacks {
            if !ordered.iter().any(|existing| existing == fb) {
                ordered.push(fb.clone());
            }
        }
    }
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
    //    preferring Anthropic for `claude-*`, Gemini for `gemini-*`, and OpenAI otherwise.
    let preferred_kind = if model.starts_with("claude-") {
        ProviderKind::Anthropic
    } else if model.starts_with("gemini-") {
        ProviderKind::Gemini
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
        ProviderKind::Gemini => DEFAULT_GEMINI_BASE_URL,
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
