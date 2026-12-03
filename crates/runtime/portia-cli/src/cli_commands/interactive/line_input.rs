//! Interactive `[MODE: Write]` confirmation & `[MODE: Ask]` clarification stdin helpers and [`LineInputFrontend`].

use crate::driver::{parse_clarification_reply, AskInteractionMode};
use anyhow::{bail, Result};
use portia_core::WriteConfirmReply;
use std::io::{self, BufRead, IsTerminal, Write};

pub use portia_rpc::{parse_repl_command, sanitize_terminal_single_line, ReplCommand};

fn validate_reply_for_mode(mode: &AskInteractionMode, raw: &str) -> Result<portia_core::SessionInterruptReply> {
    let trimmed = raw.trim();
    match mode {
        AskInteractionMode::WriteSqlConfirm { .. } => {
            Ok(WriteConfirmReply::parse(trimmed)?.into())
        }
        AskInteractionMode::ConversationalClarify => parse_clarification_reply(trimmed).map(portia_core::SessionInterruptReply::ClarifyAnswer),
    }
}

fn format_prompt_prefix(mode: &AskInteractionMode, question: &str) -> String {
    match mode {
        AskInteractionMode::WriteSqlConfirm { sql } => format!(
            "[CONFIRM WRITE]: {} (ALLOW / DENY / REVISE: <note>) -> ",
            sanitize_terminal_single_line(sql)
        ),
        AskInteractionMode::ConversationalClarify => {
            format!("[Ask]: {} -> ", sanitize_terminal_single_line(question))
        }
    }
}

/// Read a reply for an [`AskInteractionMode`] suspension (`WriteSqlConfirm` or `ConversationalClarify`)
/// from either `--ask-reply` or an interactive `BufRead` stream.
pub fn read_interactive_ask_reply_from_reader_with_mode(
    reader: &mut dyn BufRead,
    question: &str,
    canned_reply: Option<&str>,
    mode: &AskInteractionMode,
) -> Result<portia_core::SessionInterruptReply> {
    if let Some(ans) = canned_reply {
        return validate_reply_for_mode(mode, ans);
    }
    eprint!("{}", format_prompt_prefix(mode, question));
    io::stderr().flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        bail!(
            "Interactive confirmation/clarification prompt received EOF on stdin for {:?}; pass --ask-reply <ALLOW|DENY|REVISE: ...> or --yolo for non-interactive runs",
            question
        );
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        bail!(
            "Interactive confirmation/clarification prompt received an empty reply for {:?}; provide ALLOW, DENY, REVISE: <note>, or clarification text",
            question
        );
    }
    validate_reply_for_mode(mode, trimmed)
}

/// Read a clarification/confirmation reply when no explicit [`AskInteractionMode`] widget is supplied.
pub fn read_interactive_ask_reply_from_reader(
    reader: &mut dyn BufRead,
    question: &str,
    canned_reply: Option<&str>,
) -> Result<portia_core::SessionInterruptReply> {
    read_interactive_ask_reply_from_reader_with_mode(
        reader,
        question,
        canned_reply,
        &AskInteractionMode::ConversationalClarify,
    )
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
        ask_mode: &AskInteractionMode,
    ) -> Result<portia_core::SessionInterruptReply> {
        if let Some(ans) = canned_reply {
            return validate_reply_for_mode(ask_mode, ans);
        }
        match self {
            Self::Rustyline(rl) => {
                let prompt = format_prompt_prefix(ask_mode, question);
                match rl.readline(&prompt) {
                    Ok(line) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            bail!(
                                "Interactive confirmation/clarification prompt received an empty reply for {:?}; provide ALLOW, DENY, REVISE: <note>, or clarification text",
                                question
                            );
                        }
                        let validated = validate_reply_for_mode(ask_mode, trimmed)?;
                        let _ = rl.add_history_entry(trimmed);
                        Ok(validated)
                    }
                    Err(
                        rustyline::error::ReadlineError::Interrupted
                        | rustyline::error::ReadlineError::Eof,
                    ) => bail!(
                        "Interactive confirmation/clarification prompt received EOF on stdin for {:?}; pass --ask-reply <ALLOW|DENY|REVISE: ...> or --yolo for non-interactive runs",
                        question
                    ),
                    Err(err) => Err(err.into()),
                }
            }
            Self::Buffered(reader) => read_interactive_ask_reply_from_reader_with_mode(
                reader.as_mut(),
                question,
                None,
                ask_mode,
            ),
        }
    }
}
