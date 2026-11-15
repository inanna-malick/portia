//! Ergonomic Bash/script client subcommand (`portia-cli session <SUBCOMMAND>`) speaking
//! newline-delimited `JSON-RPC 2.0` over a local Unix domain socket to `portia-cli rpc`.

use anyhow::{bail, Result};
use clap::Subcommand;
use portia_rpc::{
    ensure_daemon_listening_or_spawn, resolve_default_session_socket_path, rpc_call_unix_socket,
    DaemonSpawnConfig, InspectSessionArgs, OpenSessionArgs, PromptSessionArgs, QuerySessionArgs,
    ResumeSessionArgs, SessionId, SessionIdArgs,
};
use serde_json::{json, Value};
use std::path::PathBuf;

/// Stateful multi-session Unix-socket subcommands (`portia-cli session <open|prompt|resume|...>`).
#[derive(Debug, Clone, Subcommand)]
pub enum SessionSubcommand {
    /// Open a warm stateful SQL session (`s-1`, `s-2`, ...), auto-spawning the background Unix-socket daemon if needed.
    #[command(name = "open")]
    Open {
        /// Target database (`<path.sqlite | :memory: | sqlite://... | postgres://... | mysql://...>`).
        #[arg(long, value_name = "DB_TARGET")]
        db: String,
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        read_only: bool,
        #[arg(long = "isolate-copy", visible_alias = "isolate-db-copy")]
        isolate_copy: bool,
        #[arg(long = "confirm-col")]
        confirm_columns: Vec<String>,
        #[arg(long)]
        disambiguate_candidates: bool,
        #[arg(long)]
        max_turns: Option<usize>,
        #[arg(long)]
        max_write_rows: Option<usize>,
        #[arg(long)]
        capture_layer: Option<usize>,
        #[arg(long)]
        worker_cmd: Option<String>,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        allow_cartridge_model_mismatch: bool,
    },
    /// Send a prompt on an idle warm session (`session.prompt`).
    #[command(name = "prompt")]
    Prompt {
        /// Active session identifier (`s-1`, `s-2`, ...).
        session_id: String,
        /// Natural-language database task prompt.
        prompt: String,
        #[arg(long)]
        max_turns: Option<usize>,
    },
    /// Resume or `Esc`-cancel a session paused at `[MODE: ASK]` (`session.resume`).
    #[command(name = "resume")]
    Resume {
        /// Suspended session identifier (`s-1`, `s-2`, ...).
        session_id: String,
        /// Approve `[MODE: ASK]` permission prompt (`ALLOW`).
        #[arg(long, conflicts_with = "deny")]
        approve: bool,
        /// Deny `[MODE: ASK]` permission prompt (`DENY`).
        #[arg(long, conflicts_with = "approve")]
        deny: bool,
        /// Explicit decision string (`ALLOW` or `DENY`).
        #[arg(long)]
        decision: Option<String>,
        /// Zero-based candidate option index(es) to select.
        #[arg(long = "select", value_delimiter = ',')]
        selected_indices: Vec<usize>,
        /// Exact candidate option label(s) to select.
        #[arg(long = "choice")]
        selected_choices: Vec<String>,
        /// Free-form clarification reply text.
        #[arg(long = "text", visible_alias = "message")]
        text: Option<String>,
        /// Cancel the suspended `[MODE: ASK]` prompt without mutating database state (`Esc` parity).
        #[arg(long)]
        cancel: bool,
        #[arg(long)]
        max_turns: Option<usize>,
    },
    /// Inspect context-window `CartridgeBank` spans and optional layer L2 norms (`session.inspect`).
    #[command(name = "inspect")]
    Inspect {
        /// Session identifier (`s-1`, `s-2`, ...).
        session_id: String,
        #[arg(long = "tokens", visible_alias = "include-token-ids")]
        tokens: bool,
        #[arg(long = "norms", visible_alias = "include-captured-norms")]
        norms: bool,
    },
    /// Execute a direct read-only ground-truth verification SQL query on a session's live DB / sandbox (`session.query`).
    #[command(name = "query")]
    Query {
        /// Session identifier (`s-1`, `s-2`, ...).
        session_id: String,
        /// Read-only verification SQL statement (`SELECT ...`).
        sql: String,
    },
    /// List all open sessions managed by the local daemon (`session.list`).
    #[command(name = "list")]
    List,
    /// Clear model KV/DeltaNet history while keeping the worker warm and SQL commits intact (`session.reset`).
    #[command(name = "reset")]
    Reset {
        /// Session identifier (`s-1`, `s-2`, ...).
        session_id: String,
    },
    /// Close a session, shut down its worker subprocess, and delete any isolated sandbox copy (`session.close`).
    #[command(name = "close")]
    Close {
        /// Session identifier (`s-1`, `s-2`, ...).
        session_id: String,
    },
    /// Close all sessions, stop the background Unix-socket daemon, and unlink its socket (`daemon.shutdown`).
    #[command(name = "shutdown-daemon")]
    ShutdownDaemon,
}

fn print_pretty_json(val: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(val)?);
    Ok(())
}

/// Dispatch `portia-cli session <SUBCOMMAND>` over `--socket <PATH>` (`$PORTIA_SESSION_SOCKET` / `/tmp/portia-session-$UID.sock`).
pub fn session_subcommand(socket: Option<PathBuf>, action: SessionSubcommand) -> Result<()> {
    let sock_path = resolve_default_session_socket_path(socket.as_deref());
    match action {
        SessionSubcommand::Open {
            db,
            label,
            model,
            cartridge,
            read_only,
            isolate_copy,
            confirm_columns,
            disambiguate_candidates,
            max_turns,
            max_write_rows,
            capture_layer,
            worker_cmd,
            model_family,
            allow_cartridge_model_mismatch,
        } => {
            let spawn_cfg = DaemonSpawnConfig {
                default_model: model.clone(),
                default_cartridge: cartridge.clone(),
                worker_cmd: worker_cmd.clone(),
                model_family: model_family.clone(),
                allow_cartridge_model_mismatch,
            };
            ensure_daemon_listening_or_spawn(&sock_path, &spawn_cfg)?;
            let params = serde_json::to_value(OpenSessionArgs {
                db,
                label,
                model,
                cartridge: cartridge.map(|p| p.to_string_lossy().into_owned()),
                read_only: read_only.then_some(true),
                isolate_db_copy: isolate_copy.then_some(true),
                confirm_columns: (!confirm_columns.is_empty()).then_some(confirm_columns),
                disambiguate_candidates: disambiguate_candidates.then_some(true),
                max_turns,
                max_write_rows,
                capture_layer,
                worker_cmd,
                model_family,
                allow_cartridge_model_mismatch: allow_cartridge_model_mismatch.then_some(true),
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.open", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Prompt {
            session_id,
            prompt,
            max_turns,
        } => {
            let params = serde_json::to_value(PromptSessionArgs {
                session_id: SessionId::new(session_id),
                prompt,
                max_turns,
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.prompt", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Resume {
            session_id,
            approve,
            deny,
            decision,
            selected_indices,
            selected_choices,
            text,
            cancel,
            max_turns,
        } => {
            if decision.is_some() && (approve || deny) {
                bail!("--decision cannot be combined with --approve or --deny");
            }
            let resolved_decision = if approve {
                Some("ALLOW".to_string())
            } else if deny {
                Some("DENY".to_string())
            } else {
                decision
            };
            let params = serde_json::to_value(ResumeSessionArgs {
                session_id: SessionId::new(session_id),
                decision: resolved_decision,
                selected_indices: (!selected_indices.is_empty()).then_some(selected_indices),
                selected_choices: (!selected_choices.is_empty()).then_some(selected_choices),
                message: text,
                cancel: cancel.then_some(true),
                max_turns,
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.resume", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Inspect {
            session_id,
            tokens,
            norms,
        } => {
            let params = serde_json::to_value(InspectSessionArgs {
                session_id: SessionId::new(session_id),
                include_token_ids: tokens.then_some(true),
                include_captured_norms: norms.then_some(true),
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.inspect", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Query { session_id, sql } => {
            let params = serde_json::to_value(QuerySessionArgs {
                session_id: SessionId::new(session_id),
                sql,
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.query", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::List => {
            let out = rpc_call_unix_socket(&sock_path, "session.list", json!({}))?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Reset { session_id } => {
            let params = serde_json::to_value(SessionIdArgs {
                session_id: SessionId::new(session_id),
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.reset", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::Close { session_id } => {
            let params = serde_json::to_value(SessionIdArgs {
                session_id: SessionId::new(session_id),
            })?;
            let out = rpc_call_unix_socket(&sock_path, "session.close", params)?;
            print_pretty_json(&out)
        }
        SessionSubcommand::ShutdownDaemon => {
            let out = rpc_call_unix_socket(&sock_path, "daemon.shutdown", json!({}))?;
            print_pretty_json(&out)
        }
    }
}
