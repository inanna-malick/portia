//! Canonical terminal sanitizer and human-readable OODA turn transcript formatter re-exported
//! from [`portia_rpc`] (`0` shadow twins across `--features tui` and `--no-default-features`).

pub use portia_rpc::{
    format_human_readable_session_events, sanitize_terminal_single_line, sanitize_terminal_text,
};
