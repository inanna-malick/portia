//! First-party `thinking-machines-lab/inkling-verify` + `mini-swe-agent v2.4.6` (`config/mini.yaml`)
//! wire constants, Jinja2-compatible templates, and closed turn-outcome sum types for
//! [`super::ExoWireProfile::TmlNativeBash`].
//!
//! ### First-Party Observation Format Note (`mini.yaml` JSON vs `default.yaml` XML)
//! `inkling_verify/mini_swe.py` (`CONFIG = yaml.safe_load((package_dir / "config/mini.yaml").read_text())`)
//! pairs structured `200_049` (`<|content_invoke_tool_json|>`) `bash` tool calls with
//! `mini.yaml`'s 2-space-indented JSON `model.observation_template` (`{"returncode": ..., "output": ...}`
//! under `10,000` Unicode chars, or `output_head` / `output_tail` / `elided_chars` / `"warning": "Output too long."`
//! at `>= 10,000` chars, with `stderr` merged into `stdout`), rather than `default.yaml`'s text-backtick
//! `<returncode>`/`<output>` XML template. Non-zero return codes (`returncode != 0`) keep the exact
//! `<|message_tool|>bash<|content_text|>{json}<|end_message|>` wire tokens while routing the prefill
//! span to `CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError)`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;

/// `H200kBaseChatTokenizer` single-token ID for `"bash"` (`Author.name = "bash"` before `200_049`
/// and after `200_003` `<|message_tool|>`).
pub const TOK_H200K_BASH_NAME: u32 = 33_131;

/// Canonical submission sentinel checked on the first non-whitespace stdout line when `returncode == 0`
/// (`minisweagent/environments/local.py` `_check_finished`).
pub const TML_NATIVE_BASH_SUBMIT_SENTINEL: &str = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT";

/// Default `DefaultAgentConfig.max_consecutive_format_errors` (`minisweagent/agents/default.py`).
pub const TML_NATIVE_BASH_MAX_CONSECUTIVE_FORMAT_ERRORS: u32 = 3;

/// Default per-command execution timeout (`30s`) in `minisweagent/environments/local.py`.
pub const TML_NATIVE_BASH_DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// Character threshold (`len(output) < 10000`) in `mini.yaml` `model.observation_template`.
pub const TML_NATIVE_BASH_OBS_TRUNCATE_CHARS: usize = 10_000;

/// Head and tail character slice width (`output[:5000]`, `output[-5000:]`) in `mini.yaml`.
pub const TML_NATIVE_BASH_OBS_HEAD_TAIL_CHARS: usize = 5_000;

/// Exact compact `tool_declare` JSON emitted by `tml_renderers.Inkling2` for `actions_toolcall.BASH_TOOL`
/// inside `<|message_system|>tool_declare<|content_xml|>...<|end_message|>`.
pub const TML_NATIVE_BASH_TOOL_DECLARE_JSON: &str = concat!(
    r#"[{"description":"Execute a bash command","name":"bash","parameters":{"#,
    r#""properties":{"command":{"description":"The bash command to execute","type":"string"}},"#,
    r#""required":["command"],"type":"object"},"type":"function"}]"#,
);

/// Exact Jinja2-rendered `agent.system_template` from `minisweagent/config/mini.yaml`
/// emitted inside anonymous `<|message_system|><|content_text|>...<|end_message|>`.
pub const TML_NATIVE_BASH_SYSTEM_PROMPT: &str =
    "You are a helpful assistant that can interact with a computer.";

/// Subshell environment variables set by `mini.yaml` `environment.env`.
pub const TML_NATIVE_BASH_ENV_VARS: [(&str, &str); 5] = [
    ("PAGER", "cat"),
    ("MANPAGER", "cat"),
    ("LESS", "-R"),
    ("PIP_PROGRESS_BAR", "off"),
    ("TQDM_DISABLE", "1"),
];

/// Platform `uname` fields substituted into `<system_information>` in `mini.yaml` `instance_template`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmlSystemUnameInfo {
    pub system: String,
    pub release: String,
    pub version: String,
    pub machine: String,
}

impl Default for TmlSystemUnameInfo {
    fn default() -> Self {
        Self {
            system: "Linux".to_string(),
            release: "6.6.0".to_string(),
            version: "#1 SMP".to_string(),
            machine: "x86_64".to_string(),
        }
    }
}

/// Render `minisweagent/config/mini.yaml` `agent.instance_template` byte-for-byte identically to
/// `jinja2.Template(instance_template, undefined=StrictUndefined).render(...)`.
///
/// If `task` already begins with `"Please solve this issue:"`, returns `task` unchanged so pre-rendered
/// callers are never double-wrapped.
#[must_use]
pub fn render_tml_native_bash_instance_prompt(task: &str, uname: &TmlSystemUnameInfo) -> String {
    if task.trim_start().starts_with("Please solve this issue:") {
        return task.to_owned();
    }
    let darwin_notice = if uname.system == "Darwin" {
        "<important>\nYou are on MacOS. For all the below examples, you need to use `sed -i ''` instead of `sed -i`.\n</important>"
    } else {
        ""
    };
    format!(
        "Please solve this issue: {task}\n\
\n\
You can execute bash commands and edit files to implement the necessary changes.\n\
\n\
## Recommended Workflow\n\
\n\
This workflow should be done step-by-step so that you can iterate on your changes and any possible problems.\n\
\n\
1. Analyze the codebase by finding and reading relevant files\n\
2. Create a script to reproduce the issue\n\
3. Edit the source code to resolve the issue\n\
4. Verify your fix works by running your script again\n\
5. Test edge cases to ensure your fix is robust\n\
6. Submit your changes and finish your work by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.\n\
   Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>\n\
\n\
## Command Execution Rules\n\
\n\
You are operating in an environment where\n\
\n\
1. You issue at least one command\n\
2. The system executes the command(s) in a subshell\n\
3. You see the result(s)\n\
4. You write your next command(s)\n\
\n\
Each response should include:\n\
\n\
1. **Reasoning text** where you explain your analysis and plan\n\
2. At least one tool call with your command\n\
\n\
**CRITICAL REQUIREMENTS:**\n\
\n\
- Your response SHOULD include reasoning text explaining what you're doing\n\
- Your response MUST include AT LEAST ONE bash tool call\n\
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.\n\
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files\n\
- Submit your changes and finish your work by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.\n\
  Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>\n\
\n\
Example of a CORRECT response:\n\
<example_response>\n\
I need to understand the structure of the repository first. Let me check what files are in the current directory to get a better understanding of the codebase.\n\
\n\
[Makes bash tool call with {{\"command\": \"ls -la\"}} as arguments]\n\
</example_response>\n\
\n\
<system_information>\n\
{sys} {rel} {ver} {mach}\n\
</system_information>\n\
\n\
## Useful command examples\n\
\n\
### Create a new file:\n\
\n\
```bash\n\
cat <<'EOF' > newfile.py\n\
import numpy as np\n\
hello = \"world\"\n\
print(hello)\n\
EOF\n\
```\n\
\n\
### Edit files with sed:{darwin_notice}```bash\n\
# Replace all occurrences\n\
sed -i 's/old_string/new_string/g' filename.py\n\
\n\
# Replace only first occurrence\n\
sed -i 's/old_string/new_string/' filename.py\n\
\n\
# Replace first occurrence on line 1\n\
sed -i '1s/old_string/new_string/' filename.py\n\
\n\
# Replace all occurrences in lines 1-10\n\
sed -i '1,10s/old_string/new_string/g' filename.py\n\
```\n\
\n\
### View file content:\n\
\n\
```bash\n\
# View specific lines with numbers\n\
nl -ba filename.py | sed -n '10,20p'\n\
```\n\
\n\
### Any other command you want to run\n\
\n\
```bash\n\
anything\n\
```",
        sys = uname.system,
        rel = uname.release,
        ver = uname.version,
        mach = uname.machine,
    )
}

/// Encode a UTF-8 string identically to Jinja2's `| tojson` filter (`htmlsafe_json_dumps` with
/// `ensure_ascii=True` plus `\u003c`, `\u003e`, `\u0026`, `\u0027` HTML-safe escapes).
#[must_use]
pub fn jinja2_tojson_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    out.push('"');
    let mut utf16_buf = [0u16; 2];
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            c if (c as u32) < 0x20 => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7f => {
                out.push(c);
            }
            c => {
                for &unit in c.encode_utf16(&mut utf16_buf).iter() {
                    let _ = write!(&mut out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
    out
}

/// Render `minisweagent/config/mini.yaml` `model.observation_template` byte-for-byte identically
/// to `format_toolcall_observation_messages` (`10,000`-char head/tail `5,000`/`5,000` truncation).
#[must_use]
pub fn format_tml_native_bash_observation_json(
    returncode: i32,
    output: &str,
    exception_info: Option<&str>,
) -> String {
    let exc_suffix = match exception_info.filter(|s| !s.is_empty()) {
        Some(exc) => format!(", \"exception_info\": {}", jinja2_tojson_string(exc)),
        None => String::new(),
    };
    let char_count = output.chars().count();
    if char_count < TML_NATIVE_BASH_OBS_TRUNCATE_CHARS {
        format!(
            "{{\n  \"returncode\": {returncode},\n  \"output\": {}{exc_suffix}\n}}",
            jinja2_tojson_string(output),
        )
    } else {
        let head: String = output
            .chars()
            .take(TML_NATIVE_BASH_OBS_HEAD_TAIL_CHARS)
            .collect();
        let tail: String = output
            .chars()
            .skip(char_count - TML_NATIVE_BASH_OBS_HEAD_TAIL_CHARS)
            .collect();
        let elided = char_count - TML_NATIVE_BASH_OBS_TRUNCATE_CHARS;
        format!(
            "{{\n  \"returncode\": {returncode},\n  \"output_head\": {},\n  \"output_tail\": {},\n  \"elided_chars\": {elided},\n  \"warning\": \"Output too long.\"{exc_suffix}\n}}",
            jinja2_tojson_string(&head),
            jinja2_tojson_string(&tail),
        )
    }
}

/// Check `minisweagent/environments/local.py` `_check_finished`: when `returncode == 0` and the
/// first non-leading-whitespace line stripped equals `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`,
/// returns `Some(submission)` containing the remaining lines verbatim.
#[must_use]
pub fn check_tml_native_bash_submission(returncode: i32, output: &str) -> Option<String> {
    if returncode != 0 {
        return None;
    }
    let trimmed = output.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    let (first_line, rest) = match trimmed.find('\n') {
        Some(nl_idx) => (&trimmed[..nl_idx], &trimmed[nl_idx + 1..]),
        None => match trimmed.find('\r') {
            Some(cr_idx) => (&trimmed[..cr_idx], &trimmed[cr_idx + 1..]),
            None => (trimmed, ""),
        },
    };
    if first_line.trim() == TML_NATIVE_BASH_SUBMIT_SENTINEL {
        Some(rest.to_owned())
    } else {
        None
    }
}

/// Closed reason for a `mini.yaml` `<|message_user|><|content_text|>` format-error retry turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TmlBashFormatErrorReason {
    OutputTokenLimitReached { finish_reason: String },
    NoToolCalls,
    MultipleToolCalls { count: usize },
    InvalidToolCall { error: String },
}

impl TmlBashFormatErrorReason {
    /// Render `minisweagent/config/mini.yaml` `model.format_error_template` byte-for-byte.
    #[must_use]
    pub fn render_user_retry_prompt(&self) -> String {
        match self {
            Self::OutputTokenLimitReached { finish_reason } => format!(
                "Your previous response reached the output token limit (finish_reason={finish_reason}) before you produced a tool call, so it was cut off. Respond more concisely and finish with exactly one bash tool call. If you need to think more, do so briefly."
            ),
            Self::NoToolCalls => render_tool_call_error_body(
                "No tool calls found in the response. Every response MUST include at least one tool call.",
            ),
            Self::MultipleToolCalls { count } => render_tool_call_error_body(&format!(
                "Expected exactly 1 bash tool call per turn, found {count} tool calls."
            )),
            Self::InvalidToolCall { error } => render_tool_call_error_body(error.trim()),
        }
    }
}

fn render_tool_call_error_body(error: &str) -> String {
    format!(
        "Tool call error:\n\
\n\
<error>\n\
{error}\n\
</error>\n\
\n\
Here is general guidance on how to submit correct toolcalls:\n\
\n\
Every response needs to use the 'bash' tool at least once to execute commands.\n\
\n\
Call the bash tool with your command as the argument:\n\
- Tool: bash\n\
- Arguments: {{\"command\": \"your_command_here\"}}\n\
\n\
If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`\n\
without any other command."
    )
}

/// Parsed post-thinking assistant message block under [`super::ExoWireProfile::TmlNativeBash`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TmlBashAssistantBlock {
    PlainText { text: String },
    InvokeToolJson { header_name: String, raw_json: String },
}

/// Parsed outcome of a complete assistant turn before sandbox execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TmlBashTurnParse {
    SingleBashCall {
        command: String,
    },
    FormatError {
        reason: TmlBashFormatErrorReason,
        rendered_user_prompt: String,
    },
}

/// Closed state-transition sum type for [`super::ExoWireProfile::TmlNativeBash`] turns (`0` stringly flags).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TmlBashTurnOutcome {
    ExecutedCommand {
        returncode: i32,
        observation_json: String,
        route_to_tool_obs_error: bool,
    },
    FormatErrorRetry {
        reason: TmlBashFormatErrorReason,
        rendered_user_prompt: String,
        consecutive_format_errors: u32,
        exceeded_max_retries: bool,
    },
    SubmittedFinalOutput {
        submission: String,
    },
}

/// Serialize a `bash` command into `tml_renderers.Inkling2`'s exact compact `200_049` JSON body
/// (`{"name":"bash","args":{"command":"..."}}`).
#[must_use]
pub fn encode_tml_native_bash_invoke_payload(command: &str) -> String {
    serde_json::json!({
        "name": "bash",
        "args": {
            "command": command,
        }
    })
    .to_string()
}

/// Parse and validate a `200_049` `<|content_invoke_tool_json|>` payload (`{"name":"bash","args":{"command":"..."}}`)
/// paired with the `Author.name` header token string (`"bash"`).
pub fn parse_tml_native_bash_invoke_payload_with_header(
    header_name: &str,
    raw_json: &str,
) -> Result<String, String> {
    let mut error_parts: Vec<String> = Vec::new();
    let parsed: Option<Value> = match super::decode_strict_json_object(raw_json) {
        Ok(map) => Some(Value::Object(map)),
        Err(err) => {
            error_parts.push(format!("Error parsing tool call arguments: {err}."));
            None
        }
    };

    let (body_name, args_obj) = match parsed.as_ref().and_then(Value::as_object) {
        Some(obj) => {
            let b_name = obj.get("name").and_then(Value::as_str);
            let a_obj = match obj.get("args") {
                Some(Value::Object(m)) => Some(m.clone()),
                Some(Value::String(raw_args)) => match super::decode_strict_json_object(raw_args) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        error_parts.push(format!("Error parsing tool call arguments: {err}."));
                        None
                    }
                },
                Some(_) => {
                    error_parts.push(
                        "Error parsing tool call arguments: 'args' must be a JSON object."
                            .to_string(),
                    );
                    None
                }
                None => {
                    error_parts.push(
                        "Error parsing tool call arguments: missing outer {\"name\":\"bash\",\"args\":{...}} wrapper."
                            .to_string(),
                    );
                    None
                }
            };
            (b_name, a_obj)
        }
        None => (None, None),
    };

    let eff_name = match body_name {
        Some(bn) if header_name == "bash" => bn,
        _ => header_name,
    };
    if eff_name != "bash" {
        error_parts.push(format!("Unknown tool '{eff_name}'."));
    } else if body_name != Some("bash") && error_parts.is_empty() {
        error_parts.push("Missing outer \"name\": \"bash\" in tool call JSON.".to_string());
    }

    let command_opt = args_obj
        .as_ref()
        .filter(|m| m.len() == 1 || m.contains_key("command"))
        .and_then(|m| {
            if m.keys().any(|k| k != "command") {
                error_parts.push("Unexpected extra argument key in bash tool call.".to_string());
                return None;
            }
            m.get("command").and_then(Value::as_str).map(str::to_owned)
        });

    if command_opt.is_none() {
        error_parts.push("Missing 'command' argument in bash tool call.".to_string());
    }

    if error_parts.is_empty() {
        if let Some(cmd) = command_opt {
            return Ok(cmd);
        }
    }
    Err(error_parts.join(" "))
}

/// Classify the post-thinking blocks of a [`super::ExoWireProfile::TmlNativeBash`] turn into
/// either a single validated `bash` command or a `mini.yaml` `<|message_user|>` format-error retry.
#[must_use]
pub fn classify_tml_native_bash_turn(
    blocks: &[TmlBashAssistantBlock],
    payload_truncated: bool,
) -> TmlBashTurnParse {
    if payload_truncated {
        let reason = TmlBashFormatErrorReason::OutputTokenLimitReached {
            finish_reason: "length".to_string(),
        };
        let rendered_user_prompt = reason.render_user_retry_prompt();
        return TmlBashTurnParse::FormatError {
            reason,
            rendered_user_prompt,
        };
    }

    let tool_calls: Vec<(&str, &str)> = blocks
        .iter()
        .filter_map(|b| match b {
            TmlBashAssistantBlock::PlainText { .. } => None,
            TmlBashAssistantBlock::InvokeToolJson {
                header_name,
                raw_json,
            } => Some((header_name.as_str(), raw_json.as_str())),
        })
        .collect();

    match tool_calls.as_slice() {
        [] => {
            let reason = TmlBashFormatErrorReason::NoToolCalls;
            let rendered_user_prompt = reason.render_user_retry_prompt();
            TmlBashTurnParse::FormatError {
                reason,
                rendered_user_prompt,
            }
        }
        [(header_name, raw_json)] => {
            match parse_tml_native_bash_invoke_payload_with_header(header_name, raw_json) {
                Ok(command) => TmlBashTurnParse::SingleBashCall { command },
                Err(error) => {
                    let reason = TmlBashFormatErrorReason::InvalidToolCall { error };
                    let rendered_user_prompt = reason.render_user_retry_prompt();
                    TmlBashTurnParse::FormatError {
                        reason,
                        rendered_user_prompt,
                    }
                }
            }
        }
        many => {
            let reason = TmlBashFormatErrorReason::MultipleToolCalls { count: many.len() };
            let rendered_user_prompt = reason.render_user_retry_prompt();
            TmlBashTurnParse::FormatError {
                reason,
                rendered_user_prompt,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_json_and_format_error_match_mini_yaml_jinja2_byte_for_byte() {
        let short = format_tml_native_bash_observation_json(0, "a.py\n", None);
        assert_eq!(short, "{\n  \"returncode\": 0,\n  \"output\": \"a.py\\n\"\n}");

        let escaped = format_tml_native_bash_observation_json(2, "<tag>&'\"\nπ", None);
        assert_eq!(
            escaped,
            "{\n  \"returncode\": 2,\n  \"output\": \"\\u003ctag\\u003e\\u0026\\u0027\\\"\\n\\u03c0\"\n}"
        );

        let long_input = format!("{}MID{}", "A".repeat(5_000), "B".repeat(5_000));
        let long_obs = format_tml_native_bash_observation_json(1, &long_input, None);
        assert!(long_obs.starts_with("{\n  \"returncode\": 1,\n  \"output_head\": \"AAAAA"));
        assert!(long_obs.ends_with("BBBBB\",\n  \"elided_chars\": 3,\n  \"warning\": \"Output too long.\"\n}"));
        let parsed: Value = serde_json::from_str(&long_obs).expect("valid JSON observation");
        assert_eq!(parsed["returncode"], 1);
        assert_eq!(parsed["output_head"].as_str().map(str::len), Some(5_000));
        assert_eq!(parsed["output_tail"].as_str().map(str::len), Some(5_000));
        assert_eq!(parsed["elided_chars"], 3);
        assert_eq!(parsed["warning"], "Output too long.");

        let no_tc = classify_tml_native_bash_turn(
            &[TmlBashAssistantBlock::PlainText {
                text: "I think I am done.".to_string(),
            }],
            false,
        );
        assert!(matches!(
            no_tc,
            TmlBashTurnParse::FormatError {
                reason: TmlBashFormatErrorReason::NoToolCalls,
                ..
            }
        ));

        let two_tc = classify_tml_native_bash_turn(
            &[
                TmlBashAssistantBlock::InvokeToolJson {
                    header_name: "bash".to_string(),
                    raw_json: encode_tml_native_bash_invoke_payload("ls"),
                },
                TmlBashAssistantBlock::InvokeToolJson {
                    header_name: "bash".to_string(),
                    raw_json: encode_tml_native_bash_invoke_payload("pwd"),
                },
            ],
            false,
        );
        assert!(matches!(
            two_tc,
            TmlBashTurnParse::FormatError {
                reason: TmlBashFormatErrorReason::MultipleToolCalls { count: 2 },
                ..
            }
        ));

        assert_eq!(
            check_tml_native_bash_submission(
                0,
                "  \nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nfinal note\n"
            ),
            Some("final note\n".to_string())
        );
        assert_eq!(
            check_tml_native_bash_submission(1, "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"),
            None
        );
    }
}
