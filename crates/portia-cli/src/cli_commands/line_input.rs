//! Interactive `[MODE: ASK]` stdin reader helpers and [`LineInputFrontend`].

use crate::driver::{
    classify_ask_prompt_kind, parse_ask_user_reply_for_kind, AskInteractionMode, AskPromptKind,
};
use anyhow::{bail, Result};
use std::io::{self, BufRead, IsTerminal, Write};

pub use portia_rpc::{parse_repl_command, sanitize_terminal_single_line, ReplCommand};

/// Read a confirmation reply for `[MODE: ASK]` from either `--ask-reply` or an interactive `BufRead` stream.
pub fn read_interactive_ask_reply_from_reader_with_kind(
    reader: &mut dyn BufRead,
    question: &str,
    canned_reply: Option<&str>,
    kind: AskPromptKind,
) -> Result<String> {
    if let Some(ans) = canned_reply {
        let _ = parse_ask_user_reply_for_kind(kind, ans)?;
        return Ok(ans.trim().to_string());
    }
    eprint!("[ASK]: {} -> ", sanitize_terminal_single_line(question));
    io::stderr().flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        bail!(
            "Interactive [MODE: ASK] prompt received EOF on stdin for question {:?}; pass --ask-reply <ALLOW|DENY> for non-interactive runs",
            question
        );
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        bail!(
            "Interactive [MODE: ASK] prompt received an empty reply for question {:?}; provide ALLOW/DENY or pass --ask-reply",
            question
        );
    }
    let _ = parse_ask_user_reply_for_kind(kind, trimmed)
        .or_else(|_| parse_ask_user_reply_for_kind(AskPromptKind::Clarification, trimmed))?;
    Ok(trimmed.to_string())
}

/// Read a confirmation reply for `[MODE: ASK]` classifying `question` into `Permission` vs `Clarification`.
pub fn read_interactive_ask_reply_from_reader(
    reader: &mut dyn BufRead,
    question: &str,
    canned_reply: Option<&str>,
) -> Result<String> {
    let kind = classify_ask_prompt_kind(question);
    let reply =
        read_interactive_ask_reply_from_reader_with_kind(reader, question, canned_reply, kind)?;
    let _ = parse_ask_user_reply_for_kind(kind, &reply)?;
    Ok(reply)
}

/// Unified line-input frontend owning non-TUI terminal or piped stdin.
pub enum LineInputFrontend<'a> {
    Rustyline(Box<rustyline::DefaultEditor>),
    Buffered(Box<dyn BufRead + 'a>),
}

impl<'a> LineInputFrontend<'a> {
    pub fn new_repl_stdio() -> Self {
        if io::stdin().is_terminal() {
            if let Ok(editor) = rustyline::DefaultEditor::new() {
                return Self::Rustyline(Box::new(editor));
            }
        }
        Self::Buffered(Box::new(io::BufReader::new(io::stdin())))
    }

    pub fn read_command_line(&mut self, prompt: &str) -> Result<Option<String>> {
        match self {
            Self::Rustyline(rl) => match rl.readline(prompt) {
                Ok(line) => {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        let _ = rl.add_history_entry(trimmed);
                    }
                    Ok(Some(line))
                }
                Err(
                    rustyline::error::ReadlineError::Interrupted
                    | rustyline::error::ReadlineError::Eof,
                ) => Ok(None),
                Err(err) => Err(err.into()),
            },
            Self::Buffered(reader) => {
                let mut line = String::new();
                if reader.read_line(&mut line)? == 0 {
                    Ok(None)
                } else {
                    Ok(Some(line))
                }
            }
        }
    }

    pub fn read_ask_reply(
        &mut self,
        question: &str,
        canned_reply: Option<&str>,
        ask_mode: AskInteractionMode,
    ) -> Result<String> {
        let kind = match ask_mode {
            AskInteractionMode::StewardPermissionChoice { .. } => AskPromptKind::Permission,
            AskInteractionMode::MultiSelect { .. } | AskInteractionMode::ConversationalClarify => {
                AskPromptKind::Clarification
            }
        };
        if let Some(ans) = canned_reply {
            let _ = parse_ask_user_reply_for_kind(kind, ans)
                .or_else(|_| parse_ask_user_reply_for_kind(AskPromptKind::Clarification, ans))?;
            return Ok(ans.trim().to_string());
        }
        match self {
            Self::Rustyline(rl) => {
                let prompt = format!("[ASK]: {} -> ", sanitize_terminal_single_line(question));
                match rl.readline(&prompt) {
                    Ok(line) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            bail!(
                                "Interactive [MODE: ASK] prompt received an empty reply for question {:?}; provide ALLOW/DENY or pass --ask-reply",
                                question
                            );
                        }
                        let _ = parse_ask_user_reply_for_kind(kind, trimmed).or_else(|_| {
                            parse_ask_user_reply_for_kind(AskPromptKind::Clarification, trimmed)
                        })?;
                        let _ = rl.add_history_entry(trimmed);
                        Ok(trimmed.to_string())
                    }
                    Err(
                        rustyline::error::ReadlineError::Interrupted
                        | rustyline::error::ReadlineError::Eof,
                    ) => bail!(
                        "Interactive [MODE: ASK] prompt received EOF on stdin for question {:?}; pass --ask-reply <ALLOW|DENY> for non-interactive runs",
                        question
                    ),
                    Err(err) => Err(err.into()),
                }
            }
            Self::Buffered(reader) => {
                read_interactive_ask_reply_from_reader_with_kind(reader.as_mut(), question, None, kind)
            }
        }
    }
}
