//! Subscription `codex exec` & Auto-Selecting Transports (`CodexExecChatTransport`, `AutoOpenAiTransport`).

use super::*;
use std::sync::{Arc, OnceLock};
use tokio::sync::Semaphore;

fn shared_codex_exec_semaphore() -> &'static Arc<Semaphore> {
    static CODEX_SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();
    CODEX_SEMAPHORE.get_or_init(|| {
        let permits = std::env::var("PORTIA_CODEX_CONCURRENCY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_CODEX_CONCURRENCY);
        Arc::new(Semaphore::new(permits))
    })
}

/// Format a [`ChatMessage`] conversation slice as a flattened plain-text transcript for
/// non-interactive `codex exec` stdin (`-`), prepending the strict no-shell-command instruction.
#[must_use]
pub fn format_codex_exec_stdin_prompt(messages: &[ChatMessage]) -> String {
    let mut out =
        String::from("Do NOT run shell commands; reply directly in plain text as instructed.\n\n");
    for (idx, msg) in messages.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        let role_tag = match msg.role {
            ChatRole::System => "[SYSTEM]",
            ChatRole::User => "[USER]",
            ChatRole::Assistant => "[ASSISTANT]",
        };
        out.push_str(role_tag);
        out.push('\n');
        out.push_str(msg.content.trim());
    }
    out.push('\n');
    out
}

fn normalize_optional_codex_model_override(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("codex-default"))
        .map(ToOwned::to_owned)
}

/// Flat-rate subscription OpenAI transport invoking `codex exec --ephemeral --skip-git-repo-check
/// -s read-only -C <isolated_empty_tempdir> -o <output_last_message_file> -` with zero `$OPENAI_API_KEY` required.
#[derive(Debug, Clone)]
pub struct CodexExecChatTransport {
    codex_bin: String,
    model_override: Option<String>,
    timeout: Duration,
}

impl Default for CodexExecChatTransport {
    fn default() -> Self {
        Self::from_env(None)
    }
}

impl CodexExecChatTransport {
    /// Construct a [`CodexExecChatTransport`] with explicit binary path, optional custom `-m <model>`
    /// override, and subprocess timeout.
    pub fn new(
        codex_bin: impl Into<String>,
        model_override: Option<String>,
        timeout: Duration,
    ) -> Self {
        let raw_bin = codex_bin.into();
        let trimmed_bin = raw_bin.trim();
        let codex_bin = if trimmed_bin.is_empty() {
            DEFAULT_CODEX_BIN.to_string()
        } else {
            trimmed_bin.to_string()
        };
        Self {
            codex_bin,
            model_override: normalize_optional_codex_model_override(model_override.as_deref()),
            timeout: timeout.max(Duration::from_millis(50)),
        }
    }

    /// Construct a [`CodexExecChatTransport`] honoring `$PORTIA_CODEX_BIN` and optional model override.
    pub fn from_env(openai_model: Option<&str>) -> Self {
        let codex_bin = std::env::var("PORTIA_CODEX_BIN")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_CODEX_BIN.to_string());
        let env_model = std::env::var("OPENAI_SYNTH_MODEL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let explicit_model = normalize_optional_codex_model_override(openai_model)
            .or_else(|| normalize_optional_codex_model_override(env_model.as_deref()));
        Self::new(
            codex_bin,
            explicit_model,
            Duration::from_secs(DEFAULT_CODEX_TIMEOUT_SECS),
        )
    }

    /// Construct a [`CodexExecChatTransport`] for `--synth-user luna`, defaulting `-m` to
    /// [`DEFAULT_CODEX_LUNA_MODEL`] (`"gpt-6-luna"`) unless `openai_model` overrides it.
    pub fn from_luna_env(openai_model: Option<&str>) -> Self {
        let codex_bin = std::env::var("PORTIA_CODEX_BIN")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_CODEX_BIN.to_string());
        let resolved_model = normalize_optional_codex_model_override(openai_model)
            .unwrap_or_else(|| DEFAULT_CODEX_LUNA_MODEL.to_string());
        Self::new(
            codex_bin,
            Some(resolved_model),
            Duration::from_secs(DEFAULT_CODEX_TIMEOUT_SECS),
        )
    }

    pub fn with_codex_bin(mut self, codex_bin: impl Into<String>) -> Self {
        let trimmed = codex_bin.into().trim().to_string();
        if !trimmed.is_empty() {
            self.codex_bin = trimmed;
        }
        self
    }

    pub fn with_model_override(mut self, model_override: Option<String>) -> Self {
        self.model_override = normalize_optional_codex_model_override(model_override.as_deref());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(50));
        self
    }

    pub fn codex_bin(&self) -> &str {
        &self.codex_bin
    }

    pub fn model_override(&self) -> Option<&str> {
        self.model_override.as_deref()
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Fail-fast preflight check verifying that `codex` is installed and authenticated (`codex login status`)
    /// before starting an official evaluation sweep.
    pub fn preflight_verify_ready(&self) -> Result<()> {
        let out = std::process::Command::new(&self.codex_bin)
            .arg("login")
            .arg("status")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .with_context(|| {
                format!(
                    "official Luna evaluation preflight failed: could not execute `{}` (`codex login status`). \
                     Run `portia-lab nursery` on a host with authenticated `codex-cli` (piping remote GPU workers \
                     via `--worker-cmd` over SSH) or pass `--self-check`",
                    self.codex_bin
                )
            })?;
        let combined = format!(
            "{} {}",
            String::from_utf8_lossy(&out.stdout).trim(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
        if !out.status.success()
            || combined.to_ascii_lowercase().contains("not logged in")
        {
            bail!(
                "official Luna evaluation preflight failed: `{} login status` exited with {} ({}). \
                 Authenticate `codex login` before running official evaluations",
                self.codex_bin,
                out.status,
                combined.trim()
            );
        }
        Ok(())
    }

    fn complete_chat_with_schema_once(
        &self,
        req: &ChatCompletionRequest,
        output_schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        let isolated_dir = tempfile::Builder::new()
            .prefix("portia_codex_empty_")
            .tempdir()
            .context("failed to create isolated empty tempdir for `codex exec`")?;
        let out_file = tempfile::Builder::new()
            .prefix("portia_codex_last_msg_")
            .suffix(".txt")
            .tempfile()
            .context("failed to create output file for `codex exec -o`")?;
        let schema_file = if let Some(schema_val) = output_schema {
            let mut sf = tempfile::Builder::new()
                .prefix("portia_codex_schema_")
                .suffix(".json")
                .tempfile()
                .context("failed to create JSON schema file for `codex exec --output-schema`")?;
            let schema_bytes = serde_json::to_vec_pretty(schema_val)
                .context("failed to serialize JSON schema for `codex exec --output-schema`")?;
            sf.write_all(&schema_bytes)
                .context("failed writing JSON schema file for `codex exec --output-schema`")?;
            sf.flush()?;
            Some(sf)
        } else {
            None
        };

        let effective_model = self.model_override.as_deref().or_else(|| {
            let m = req.model.trim();
            if m.is_empty() || m.eq_ignore_ascii_case("codex-default") {
                None
            } else {
                Some(m)
            }
        });

        let stdin_prompt = format_codex_exec_stdin_prompt(&req.messages);
        let codex_bin = self.codex_bin.clone();
        let timeout = self.timeout;
        let isolated_path = isolated_dir.path().to_path_buf();
        let out_path = out_file.path().to_path_buf();
        let schema_path = schema_file.as_ref().map(|sf| sf.path().to_path_buf());
        let model_arg = effective_model.map(ToOwned::to_owned);

        let output = crate::worker_pool::run_on_lab_runtime(async move {
            use tokio::io::AsyncWriteExt;

            let _permit = Arc::clone(shared_codex_exec_semaphore())
                .acquire_owned()
                .await
                .context("process-wide `codex exec` semaphore closed unexpectedly")?;

            let mut cmd = tokio::process::Command::new(&codex_bin);
            cmd.kill_on_drop(true)
                .arg("exec")
                .arg("--ephemeral")
                .arg("--skip-git-repo-check")
                .arg("-s")
                .arg("read-only")
                .arg("-C")
                .arg(&isolated_path);
            if let Some(ref model_id) = model_arg {
                cmd.arg("-m").arg(model_id);
            }
            if let Some(ref sp) = schema_path {
                cmd.arg("--output-schema").arg(sp);
            }
            cmd.arg("-o")
                .arg(&out_path)
                .arg("-")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());

            let mut child = cmd.spawn().with_context(|| {
                format!("failed to spawn `{codex_bin}` for CodexExecChatTransport")
            })?;

            if let Some(mut stdin) = child.stdin.take() {
                stdin
                    .write_all(stdin_prompt.as_bytes())
                    .await
                    .context("failed to write flattened prompt to `codex exec` stdin")?;
                stdin
                    .shutdown()
                    .await
                    .context("failed closing `codex exec` stdin pipe")?;
            }

            tokio::time::timeout(timeout, child.wait_with_output())
                .await
                .map_err(|_| {
                    anyhow::anyhow!("`codex exec` ({codex_bin}) timed out after {timeout:?}")
                })?
                .context("failed waiting on `codex exec` subprocess")
        })?;

        if !output.status.success() {
            let stderr_txt = String::from_utf8_lossy(&output.stderr);
            let stdout_txt = String::from_utf8_lossy(&output.stdout);
            bail!(
                "`codex exec` ({}) exited with {}: stderr={} stdout={}",
                self.codex_bin,
                output.status,
                stderr_txt.trim(),
                stdout_txt.trim()
            );
        }

        let raw_msg = std::fs::read_to_string(out_file.path())
            .context("failed reading `codex exec -o` output message file")?;
        let trimmed = raw_msg.trim().to_string();
        if trimmed.is_empty() {
            let stderr_txt = String::from_utf8_lossy(&output.stderr);
            bail!(
                "`codex exec` wrote empty output to `-o` message file (stderr={})",
                stderr_txt.trim()
            );
        }
        Ok(trimmed)
    }
}

impl ChatCompletionTransport for CodexExecChatTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
        self.complete_chat_with_schema(req, None)
    }

    fn complete_chat_with_schema(
        &mut self,
        req: &ChatCompletionRequest,
        output_schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        let mut last_err = None;
        for attempt in 0..3usize {
            match self.complete_chat_with_schema_once(req, output_schema) {
                Ok(resp) => return Ok(resp),
                Err(err) => {
                    last_err = Some(err);
                    if attempt + 1 < 3 {
                        std::thread::sleep(Duration::from_millis(400 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        Err(last_err.expect("at least one attempt executed"))
    }
}

/// Auto-selecting OpenAI chat transport dispatching to [`HttpChatCompletionTransport`] when
/// `$OPENAI_API_KEY` is present and falling back automatically to [`CodexExecChatTransport`]
/// (`codex exec`) on flat-rate subscription hosts with no API key configured.
#[derive(Debug, Clone)]
pub enum AutoOpenAiTransport {
    ApiHttp(HttpChatCompletionTransport),
    CodexSubscription(CodexExecChatTransport),
}

impl AutoOpenAiTransport {
    /// Resolve [`AutoOpenAiTransport::ApiHttp`] when `$OPENAI_API_KEY` is non-empty in the
    /// environment, or [`AutoOpenAiTransport::CodexSubscription`] otherwise.
    pub fn from_env(openai_model: Option<&str>) -> Result<Self> {
        let has_api_key = std::env::var("OPENAI_API_KEY")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
        if has_api_key {
            let mut http = HttpChatCompletionTransport::from_env()?;
            if let Some(model) = openai_model.map(str::trim).filter(|s| !s.is_empty()) {
                http = http.with_model(model);
            }
            Ok(Self::ApiHttp(http))
        } else {
            Ok(Self::CodexSubscription(CodexExecChatTransport::from_env(
                openai_model,
            )))
        }
    }

    /// Return the request model identifier to pair with [`OpenAiChatSynthUserEnv::new`].
    #[must_use]
    pub fn effective_model_label(&self) -> &str {
        match self {
            Self::ApiHttp(http) => http.model(),
            Self::CodexSubscription(codex) => codex.model_override().unwrap_or("codex-default"),
        }
    }
}

impl ChatCompletionTransport for AutoOpenAiTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
        match self {
            Self::ApiHttp(http) => http.complete_chat(req),
            Self::CodexSubscription(codex) => codex.complete_chat(req),
        }
    }

    fn complete_chat_with_schema(
        &mut self,
        req: &ChatCompletionRequest,
        output_schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        match self {
            Self::ApiHttp(http) => http.complete_chat_with_schema(req, output_schema),
            Self::CodexSubscription(codex) => codex.complete_chat_with_schema(req, output_schema),
        }
    }
}
