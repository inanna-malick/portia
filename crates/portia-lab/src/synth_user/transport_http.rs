//! `reqwest` + `rustls` OpenAI `/v1/chat/completions` HTTP Transport (`HttpChatCompletionTransport`).

use super::*;

/// OpenAI `/v1/chat/completions` HTTP client backed by [`reqwest::Client`].
#[derive(Clone)]
pub struct HttpChatCompletionTransport {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    timeout_secs: u64,
}

impl std::fmt::Debug for HttpChatCompletionTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpChatCompletionTransport")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl HttpChatCompletionTransport {
    /// Construct an [`HttpChatCompletionTransport`] with explicit configuration, failing closed if
    /// `api_key` or `base_url` is blank.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        timeout_secs: u64,
    ) -> Result<Self> {
        let base_url = base_url.into().trim().to_string();
        if base_url.is_empty() {
            bail!("OpenAI base_url cannot be empty");
        }
        let api_key: String = api_key
            .into()
            .trim()
            .chars()
            .filter(|&c| c != '\r' && c != '\n')
            .collect();
        if api_key.is_empty() {
            bail!("OpenAI API key cannot be empty; set $OPENAI_API_KEY before running HttpChatCompletionTransport");
        }
        let raw_model = model.into();
        let clean_model = raw_model.trim();
        let model = if clean_model.is_empty() {
            DEFAULT_OPENAI_SYNTH_MODEL.to_string()
        } else {
            clean_model.to_string()
        };
        let timeout_secs = timeout_secs.max(1);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("failed to initialize reqwest HTTP client")?;
        Ok(Self {
            client,
            base_url,
            api_key,
            model,
            timeout_secs,
        })
    }

    /// Construct an [`HttpChatCompletionTransport`] from `$OPENAI_API_KEY` (required),
    /// `$OPENAI_BASE_URL` (default `https://api.openai.com/v1`), and `$OPENAI_SYNTH_MODEL`
    /// (default [`DEFAULT_OPENAI_SYNTH_MODEL`]).
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing or empty $OPENAI_API_KEY required by HttpChatCompletionTransport"
                )
            })?;
        let base_url = std::env::var("OPENAI_BASE_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string());
        let model = std::env::var("OPENAI_SYNTH_MODEL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_OPENAI_SYNTH_MODEL.to_string());
        Self::new(base_url, api_key, model, DEFAULT_HTTP_TIMEOUT_SECS)
    }

    /// Override the base URL (`https://api.openai.com/v1` or a local loopback gateway).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Result<Self> {
        let trimmed = base_url.into().trim().to_string();
        if trimmed.is_empty() {
            bail!("OpenAI base_url cannot be empty");
        }
        self.base_url = trimmed;
        Ok(self)
    }

    /// Override the default chat model used when `ChatCompletionRequest.model` is blank.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let trimmed = model.into().trim().to_string();
        if !trimmed.is_empty() {
            self.model = trimmed;
        }
        self
    }

    /// Override the per-request HTTP timeout in seconds.
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Result<Self> {
        let timeout_secs = timeout_secs.max(1);
        self.client = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("failed to rebuild reqwest HTTP client")?;
        self.timeout_secs = timeout_secs;
        Ok(self)
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn timeout_secs(&self) -> u64 {
        self.timeout_secs
    }

    /// Resolve the full `/chat/completions` endpoint URL from `self.base_url`.
    pub fn chat_completions_endpoint(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.ends_with("/chat/completions") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/chat/completions")
        }
    }
}

pub(super) fn parse_openai_chat_completion_response(
    body_str: &str,
    http_status: u16,
) -> Result<String> {
    let trimmed = body_str.trim();
    if trimmed.is_empty() {
        bail!("OpenAI chat/completions returned an empty body (HTTP {http_status})");
    }

    let parsed: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(val) => val,
        Err(err) => {
            let preview: String = trimmed.chars().take(240).collect();
            bail!(
                "failed to parse OpenAI chat/completions JSON (HTTP {http_status}): {err}; body={preview:?}"
            );
        }
    };

    if let Some(err_val) = parsed.get("error").filter(|v| !v.is_null()) {
        let err_msg = err_val
            .get("message")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| err_val.to_string());
        let err_type = err_val
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("api_error");
        bail!("OpenAI API error (HTTP {http_status}, {err_type}): {err_msg}");
    }

    if !(200..300).contains(&http_status) {
        let preview: String = trimmed.chars().take(240).collect();
        bail!("OpenAI chat/completions HTTP {http_status} error: {preview}");
    }

    let message = parsed
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("message"))
        .ok_or_else(|| {
            anyhow::anyhow!("OpenAI chat/completions JSON missing `choices[0].message`: {trimmed}")
        })?;

    let content_val = message.get("content").ok_or_else(|| {
        anyhow::anyhow!(
            "OpenAI chat/completions JSON missing `choices[0].message.content`: {trimmed}"
        )
    })?;

    let extracted = if let Some(s) = content_val.as_str() {
        s.trim().to_string()
    } else if let Some(parts) = content_val.as_array() {
        let joined: Vec<&str> = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect();
        joined.join("").trim().to_string()
    } else {
        String::new()
    };

    if extracted.is_empty() {
        bail!("OpenAI chat/completions returned empty `choices[0].message.content`");
    }
    Ok(extracted)
}

impl ChatCompletionTransport for HttpChatCompletionTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
        let effective_model = if req.model.trim().is_empty() {
            self.model.clone()
        } else {
            req.model.trim().to_string()
        };
        let effective_temperature = req
            .temperature
            .filter(|_| model_supports_custom_temperature(&effective_model));
        let wire_req = ChatCompletionRequest {
            model: effective_model,
            messages: req.messages.clone(),
            temperature: effective_temperature,
            max_completion_tokens: req.max_completion_tokens,
        };
        let endpoint = self.chat_completions_endpoint();
        let client = self.client.clone();
        let api_key = self.api_key.clone();

        let (http_status, body) = crate::worker_pool::run_on_lab_runtime(async move {
            let resp = client
                .post(&endpoint)
                .bearer_auth(&api_key)
                .json(&wire_req)
                .send()
                .await
                .with_context(|| format!("HTTP POST to {endpoint} failed"))?;
            let status = resp.status().as_u16();
            let text = resp
                .text()
                .await
                .with_context(|| format!("failed reading HTTP response body from {endpoint}"))?;
            Ok((status, text))
        })?;

        parse_openai_chat_completion_response(&body, http_status)
    }
}
