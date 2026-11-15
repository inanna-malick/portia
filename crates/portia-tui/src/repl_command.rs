//! Canonical sanitized REPL/TUI slash-command grammar (`ReplCommand`) and human-readable OODA turn
//! transcript formatter (`format_human_readable_session_events`), re-exported from [`portia_rpc`].

pub use portia_rpc::{
    format_human_readable_session_events, parse_repl_command, sanitize_terminal_single_line,
    sanitize_terminal_text, ReplCommand,
};
