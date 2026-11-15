//! Pure-Rust HTTP `curl` OpenAI `/v1/chat/completions` Transport (`CurlChatCompletionTransport`).

use super::*;

/// Zero-extra-crate OpenAI `/v1/chat/completions` HTTP client backed by `curl`, piping serialized
/// JSON request payloads over `stdin` (`--data-binary @-`) so prompt payloads never bloat `argv`.
#[derive(Clone)]
pub struct CurlChatCompletionTransport {
    base_url: String,
    api_key: String,
    model: String,
    timeout_secs: u64,
}

impl std::fmt::Debug for CurlChatCompletionTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CurlChatCompletionTransport")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

impl CurlChatCompletionTransport {
    /// Construct a [`CurlChatCompletionTransport`] with explicit configuration, failing closed if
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
        let api_key = api_key.into().trim().to_string();
        if api_key.is_empty() {
            bail!("OpenAI API key cannot be empty; set $OPENAI_API_KEY before running CurlChatCompletionTransport");
        }
        let raw_model = model.into();
        let clean_model = raw_model.trim();
        let model = if clean_model.is_empty() {
            DEFAULT_OPENAI_SYNTH_MODEL.to_string()
        } else {
            clean_model.to_string()
        };
        Ok(Self {
            base_url,
            api_key,
            model,
            timeout_secs: timeout_secs.max(1),
        })
    }

    /// Construct a [`CurlChatCompletionTransport`] from `$OPENAI_API_KEY` (required),
    /// `$OPENAI_BASE_URL` (default `https://api.openai.com/v1`), and `$OPENAI_SYNTH_MODEL`
    /// (default [`DEFAULT_OPENAI_SYNTH_MODEL`]).
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing or empty $OPENAI_API_KEY required by CurlChatCompletionTransport"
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
        Self::new(base_url, api_key, model, DEFAULT_CURL_TIMEOUT_SECS)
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

    /// Override the per-request `curl --max-time` timeout in seconds.
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.max(1);
        self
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

fn write_bearer_header_tempfile(api_key: &str) -> Result<tempfile::NamedTempFile> {
    let mut builder = tempfile::Builder::new();
    builder.prefix(".portia_curl_hdr_");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o600));
    }
    let mut file = builder
        .tempfile()
        .context("failed to create private 0600 curl header tempfile")?;
    let clean_key: String = api_key
        .chars()
        .filter(|&c| c != '\r' && c != '\n')
        .collect();
    writeln!(file, "Authorization: Bearer {clean_key}")?;
    writeln!(file, "Content-Type: application/json")?;
    file.flush()?;
    Ok(file)
}

impl ChatCompletionTransport for CurlChatCompletionTransport {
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
        let payload_bytes = serde_json::to_vec(&wire_req)
            .context("failed to serialize ChatCompletionRequest to JSON")?;

        let endpoint = self.chat_completions_endpoint();
        let timeout_arg = self.timeout_secs.max(1).to_string();
        let hdr_guard = write_bearer_header_tempfile(&self.api_key)?;
        let hdr_arg = format!("@{}", hdr_guard.path().display());

        let mut child = Command::new("curl")
            .arg("-sS")
            .arg("--max-time")
            .arg(&timeout_arg)
            .arg("-X")
            .arg("POST")
            .arg(&endpoint)
            .arg("-H")
            .arg(&hdr_arg)
            .arg("-w")
            .arg("\n%{http_code}")
            .arg("--data-binary")
            .arg("@-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to spawn `curl` for OpenAI chat/completions transport")?;

        {
            let mut stdin = child
                .stdin
                .take()
                .context("failed to open stdin pipe to `curl` subprocess")?;
            stdin
                .write_all(&payload_bytes)
                .context("failed to write JSON request body to `curl` stdin")?;
        }

        let output = child
            .wait_with_output()
            .context("failed waiting on `curl` subprocess completion")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "`curl` request to {} failed with status {}: {}",
                endpoint,
                output.status,
                stderr.trim()
            );
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let (body_part, http_status) = parse_curl_stdout_and_status(&stdout)?;
        parse_openai_chat_completion_response(body_part, http_status)
    }
}

/// Split `curl -w "\n%{http_code}"` stdout into `(response_body, http_status)`, failing closed if
/// the status trailer is missing or unparseable instead of forging HTTP 200.
pub(crate) fn parse_curl_stdout_and_status(stdout: &str) -> Result<(&str, u16)> {
    let Some((body_part, code_part)) = stdout.rsplit_once('\n') else {
        bail!("`curl` output missing trailing `\\n<http_code>` status line");
    };
    let trimmed = code_part.trim();
    let http_status: u16 = trimmed.parse().with_context(|| {
        format!("`curl` output has unparseable HTTP status trailer {trimmed:?}")
    })?;
    if http_status < 100 {
        bail!("`curl` reported invalid HTTP status code {http_status} (transport failed before HTTP response)");
    }
    Ok((body_part, http_status))
}
