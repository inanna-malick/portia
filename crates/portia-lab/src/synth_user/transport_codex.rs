//! Subscription `codex exec` & Auto-Selecting Transports (`CodexExecChatTransport`, `AutoOpenAiTransport`).

use super::*;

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
        let role_tag = match msg.role.trim().to_ascii_lowercase().as_str() {
            "system" | "developer" => "[SYSTEM]",
            "assistant" => "[ASSISTANT]",
            _ => "[USER]",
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
        let mut cmd = Command::new(&self.codex_bin);
        cmd.arg("exec")
            .arg("--ephemeral")
            .arg("--skip-git-repo-check")
            .arg("-s")
            .arg("read-only")
            .arg("-C")
            .arg(isolated_dir.path());
        if let Some(model_id) = effective_model {
            cmd.arg("-m").arg(model_id);
        }
        if let Some(ref sf) = schema_file {
            cmd.arg("--output-schema").arg(sf.path());
        }
        cmd.arg("-o")
            .arg(out_file.path())
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "failed to spawn `{}` for CodexExecChatTransport",
                self.codex_bin
            )
        })?;

        {
            let mut stdin = child
                .stdin
                .take()
                .context("failed to open stdin pipe to `codex exec`")?;
            stdin
                .write_all(stdin_prompt.as_bytes())
                .context("failed to write flattened prompt to `codex exec` stdin")?;
        }

        let mut child_stdout = child.stdout.take();
        let mut child_stderr = child.stderr.take();
        let stdout_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut out) = child_stdout {
                let _ = out.read_to_end(&mut buf);
            }
            buf
        });
        let stderr_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut err) = child_stderr {
                let _ = err.read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + self.timeout;
        let exit_status = loop {
            match child
                .try_wait()
                .context("failed polling `codex exec` subprocess")?
            {
                Some(status) => break status,
                None => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        bail!(
                            "`codex exec` ({}) timed out after {:?}",
                            self.codex_bin,
                            self.timeout
                        );
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };

        let stdout_bytes = stdout_handle.join().unwrap_or_default();
        let stderr_bytes = stderr_handle.join().unwrap_or_default();
        if !exit_status.success() {
            let stderr_txt = String::from_utf8_lossy(&stderr_bytes);
            let stdout_txt = String::from_utf8_lossy(&stdout_bytes);
            bail!(
                "`codex exec` ({}) exited with {}: stderr={} stdout={}",
                self.codex_bin,
                exit_status,
                stderr_txt.trim(),
                stdout_txt.trim()
            );
        }

        let raw_msg = std::fs::read_to_string(out_file.path())
            .context("failed reading `codex exec -o` output message file")?;
        let trimmed = raw_msg.trim().to_string();
        if trimmed.is_empty() {
            let stderr_txt = String::from_utf8_lossy(&stderr_bytes);
            bail!(
                "`codex exec` wrote empty output to `-o` message file (stderr={})",
                stderr_txt.trim()
            );
        }
        Ok(trimmed)
    }
}

/// Auto-selecting OpenAI chat transport dispatching to [`CurlChatCompletionTransport`] when
/// `$OPENAI_API_KEY` is present and falling back automatically to [`CodexExecChatTransport`]
/// (`codex exec`) on flat-rate subscription hosts with no API key configured.
#[derive(Debug, Clone)]
pub enum AutoOpenAiTransport {
    ApiCurl(CurlChatCompletionTransport),
    CodexSubscription(CodexExecChatTransport),
}

impl AutoOpenAiTransport {
    /// Resolve [`AutoOpenAiTransport::ApiCurl`] when `$OPENAI_API_KEY` is non-empty in the
    /// environment, or [`AutoOpenAiTransport::CodexSubscription`] otherwise.
    pub fn from_env(openai_model: Option<&str>) -> Result<Self> {
        let has_api_key = std::env::var("OPENAI_API_KEY")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
        if has_api_key {
            let mut curl = CurlChatCompletionTransport::from_env()?;
            if let Some(model) = openai_model.map(str::trim).filter(|s| !s.is_empty()) {
                curl = curl.with_model(model);
            }
            Ok(Self::ApiCurl(curl))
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
            Self::ApiCurl(curl) => curl.model(),
            Self::CodexSubscription(codex) => codex.model_override().unwrap_or("codex-default"),
        }
    }
}

impl ChatCompletionTransport for AutoOpenAiTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
        match self {
            Self::ApiCurl(curl) => curl.complete_chat(req),
            Self::CodexSubscription(codex) => codex.complete_chat(req),
        }
    }

    fn complete_chat_with_schema(
        &mut self,
        req: &ChatCompletionRequest,
        output_schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        match self {
            Self::ApiCurl(curl) => curl.complete_chat_with_schema(req, output_schema),
            Self::CodexSubscription(codex) => codex.complete_chat_with_schema(req, output_schema),
        }
    }
}
