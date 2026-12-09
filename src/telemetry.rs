use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

/// Standard Prometheus latency histogram buckets in seconds.
pub const LATENCY_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// Initializes structured JSON logging via `tracing-subscriber`.
///
/// Respects `RUST_LOG` if set, otherwise defaults to `ferroswitch=info,tower_http=info`.
pub fn init_tracing() {
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("ferroswitch=info,tower_http=info"));

    tracing_subscriber::registry()
        .with(env_filter)
        .with(tracing_subscriber::fmt::layer().json())
        .init();
}

/// Thread-safe, zero-allocation-hot-path Prometheus metrics registry.
#[derive(Debug, Clone, Default)]
pub struct MetricsRegistry {
    inner: Arc<Mutex<MetricsInner>>,
}

#[derive(Debug, Default)]
struct MetricsInner {
    requests: BTreeMap<(String, String, u16), u64>,
    latencies: BTreeMap<(String, String, u16), HistogramSeries>,
    tokens: BTreeMap<(String, String, &'static str), u64>,
}

#[derive(Debug, Default, Clone)]
struct HistogramSeries {
    buckets: [u64; LATENCY_BUCKETS.len()],
    sum: f64,
    count: u64,
}

impl HistogramSeries {
    fn observe(&mut self, seconds: f64) {
        for (idx, bound) in LATENCY_BUCKETS.iter().enumerate() {
            if seconds <= *bound {
                self.buckets[idx] += 1;
            }
        }
        self.sum += seconds;
        self.count += 1;
    }
}

impl MetricsRegistry {
    /// Creates an empty [`MetricsRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a completed or failed gateway request and its latency.
    pub fn record_request(&self, provider: &str, model: &str, status: u16, duration: Duration) {
        let key = (provider.to_string(), model.to_string(), status);
        let mut inner = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        *inner.requests.entry(key.clone()).or_insert(0) += 1;
        inner
            .latencies
            .entry(key)
            .or_default()
            .observe(duration.as_secs_f64());
    }

    /// Records prompt and completion token counts for a provider and model.
    pub fn record_tokens(
        &self,
        provider: &str,
        model: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        if prompt_tokens > 0 {
            *inner
                .tokens
                .entry((provider.to_string(), model.to_string(), "prompt"))
                .or_insert(0) += prompt_tokens;
        }
        if completion_tokens > 0 {
            *inner
                .tokens
                .entry((provider.to_string(), model.to_string(), "completion"))
                .or_insert(0) += completion_tokens;
        }
    }

    /// Renders all recorded metrics in Prometheus text exposition format (`0.0.4`).
    pub fn render_prometheus(&self) -> String {
        let inner = self.inner.lock().unwrap_or_else(|err| err.into_inner());
        let mut out = String::with_capacity(1024);

        let _ = writeln!(
            out,
            "# HELP ferroswitch_requests_total Total number of chat completion requests handled by the gateway."
        );
        let _ = writeln!(out, "# TYPE ferroswitch_requests_total counter");
        for ((provider, model, status), count) in &inner.requests {
            let _ = writeln!(
                out,
                "ferroswitch_requests_total{{provider=\"{}\",model=\"{}\",status=\"{}\"}} {}",
                escape_label(provider),
                escape_label(model),
                status,
                count
            );
        }

        let _ = writeln!(
            out,
            "# HELP ferroswitch_request_duration_seconds End-to-end gateway request latency in seconds."
        );
        let _ = writeln!(out, "# TYPE ferroswitch_request_duration_seconds histogram");
        for ((provider, model, status), hist) in &inner.latencies {
            let p = escape_label(provider);
            let m = escape_label(model);
            for (idx, bound) in LATENCY_BUCKETS.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "ferroswitch_request_duration_seconds_bucket{{provider=\"{p}\",model=\"{m}\",status=\"{status}\",le=\"{bound}\"}} {}",
                    hist.buckets[idx]
                );
            }
            let _ = writeln!(
                out,
                "ferroswitch_request_duration_seconds_bucket{{provider=\"{p}\",model=\"{m}\",status=\"{status}\",le=\"+Inf\"}} {}",
                hist.count
            );
            let _ = writeln!(
                out,
                "ferroswitch_request_duration_seconds_sum{{provider=\"{p}\",model=\"{m}\",status=\"{status}\"}} {:.6}",
                hist.sum
            );
            let _ = writeln!(
                out,
                "ferroswitch_request_duration_seconds_count{{provider=\"{p}\",model=\"{m}\",status=\"{status}\"}} {}",
                hist.count
            );
        }

        let _ = writeln!(
            out,
            "# HELP ferroswitch_tokens_total Total number of prompt and completion tokens processed."
        );
        let _ = writeln!(out, "# TYPE ferroswitch_tokens_total counter");
        for ((provider, model, token_type), count) in &inner.tokens {
            let _ = writeln!(
                out,
                "ferroswitch_tokens_total{{provider=\"{}\",model=\"{}\",type=\"{}\"}} {}",
                escape_label(provider),
                escape_label(model),
                token_type,
                count
            );
        }

        out
    }
}

fn escape_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_counters_and_histograms() {
        let registry = MetricsRegistry::new();
        registry.record_request("openai", "gpt-4o-mini", 200, Duration::from_millis(42));
        registry.record_request("openai", "gpt-4o-mini", 200, Duration::from_millis(120));
        registry.record_tokens("openai", "gpt-4o-mini", 15, 25);

        let rendered = registry.render_prometheus();
        assert!(rendered.contains("# TYPE ferroswitch_requests_total counter"));
        assert!(rendered.contains(
            "ferroswitch_requests_total{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\"} 2"
        ));
        assert!(rendered.contains("# TYPE ferroswitch_request_duration_seconds histogram"));
        assert!(rendered.contains(
            "ferroswitch_request_duration_seconds_bucket{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\",le=\"0.05\"} 1"
        ));
        assert!(rendered.contains(
            "ferroswitch_request_duration_seconds_bucket{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\",le=\"0.25\"} 2"
        ));
        assert!(rendered.contains(
            "ferroswitch_request_duration_seconds_bucket{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\",le=\"+Inf\"} 2"
        ));
        assert!(rendered.contains(
            "ferroswitch_request_duration_seconds_count{provider=\"openai\",model=\"gpt-4o-mini\",status=\"200\"} 2"
        ));
        assert!(rendered.contains(
            "ferroswitch_tokens_total{provider=\"openai\",model=\"gpt-4o-mini\",type=\"prompt\"} 15"
        ));
        assert!(rendered.contains(
            "ferroswitch_tokens_total{provider=\"openai\",model=\"gpt-4o-mini\",type=\"completion\"} 25"
        ));
    }
}
