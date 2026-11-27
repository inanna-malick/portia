//! Interactive REPL, `rustyline` line-input frontend, and `iocraft` TUI command dispatch.

pub mod line_input;
#[cfg(feature = "tui")]
pub mod repl_controller;
pub mod repl_tui;

pub use line_input::{
    parse_repl_command, read_interactive_ask_reply_from_reader,
    read_interactive_ask_reply_from_reader_with_mode, LineInputFrontend, ReplCommand,
};
#[cfg(feature = "tui")]
pub use repl_controller::{execute_session_command, SessionRenderMode};
pub use repl_tui::{repl_subcommand, tui_subcommand};
