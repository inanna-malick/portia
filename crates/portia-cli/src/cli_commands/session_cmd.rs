//! Ergonomic Bash/script client subcommand (`portia-cli session <SUBCOMMAND>`) speaking
//! newline-delimited `JSON-RPC 2.0` over a local Unix domain socket to `portia-cli rpc`.

use anyhow::{bail, Context, Result};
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
        model: Option<String>,
        #[arg(long = "isolate-copy")]
        isolate_copy: bool,
        #[arg(long)]
        read_only: bool,
        /// Execute `[MODE: WRITE]` statements directly without out-of-context operator confirmation.
        #[arg(long, conflicts_with = "read_only")]
        yolo: bool,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        label: Option<String>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        cartridge: Option<PathBuf>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        max_turns: Option<usize>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        max_write_rows: Option<usize>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        capture_layer: Option<portia_core::LayerIndex>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        worker_cmd: Option<String>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
        model_family: Option<String>,
        #[arg(long, help_heading = "Builder & Runtime Overrides")]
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
    /// Resume or `Esc`-cancel a session paused at a `[MODE: WRITE]` confirmation or `[MODE: ASK]` prompt (`session.resume`).
    #[command(name = "resume")]
    Resume {
        /// Suspended session identifier (`s-1`, `s-2`, ...).
        session_id: String,
        /// Approve `[MODE: WRITE]` SQL execution (`ALLOW`).
        #[arg(long, conflicts_with_all = ["deny", "revise", "decision"])]
        approve: bool,
        /// Veto `[MODE: WRITE]` SQL execution (`DENY`).
        #[arg(long, conflicts_with_all = ["approve", "revise", "decision"])]
        deny: bool,
        /// Request a revised `[MODE: WRITE]` statement with an operator note (`REVISE: <NOTE>`).
        #[arg(long, value_name = "NOTE", conflicts_with_all = ["approve", "deny", "decision"])]
        revise: Option<String>,
        /// Explicit decision string (`ALLOW` or `DENY`).
        #[arg(long, conflicts_with_all = ["approve", "deny", "revise"])]
        decision: Option<String>,
        /// Free-form clarification or revision reply text.
        #[arg(long = "text")]
        text: Option<String>,
        /// Cancel the suspended breakpoint without mutating database state (`Esc` parity).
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
        #[arg(long = "tokens")]
        tokens: bool,
        #[arg(long = "norms")]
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
            model,
            isolate_copy,
            read_only,
            yolo,
            label,
            cartridge,
            max_turns,
            max_write_rows,
            capture_layer,
            worker_cmd,
            model_family,
            allow_cartridge_model_mismatch,
        } => {
            let cwd = std::env::current_dir()
                .context("failed resolving client current working directory")?;
            let canonical_db = portia_rpc::canonicalize_client_db_target_with_base(&db, &cwd)?;
            let anchored_cart_spec =
                portia_core::CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref())
                    .anchor_client_path(&cwd)?;
            let anchored_cart_path = anchored_cart_spec.as_sentinel_or_path().map(PathBuf::from);
            let anchored_model = match model {
                Some(ref m) => Some(
                    portia_core::ModelSourceSpec::parse_with_base_dir(
                        m,
                        &cwd,
                        std::path::Path::new(m.trim()).exists(),
                    )?
                    .worker_model_id(),
                ),
                None => None,
            };
            let open_args = OpenSessionArgs {
                db: canonical_db,
                label,
                model: anchored_model.clone(),
                cartridge: anchored_cart_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                read_only: read_only.then_some(true),
                yolo: yolo.then_some(true),
                isolate_db_copy: isolate_copy.then_some(true),
                max_turns,
                max_write_rows,
                capture_layer,
                worker_cmd: worker_cmd.clone(),
                model_family: model_family.clone(),
                allow_cartridge_model_mismatch: allow_cartridge_model_mismatch.then_some(true),
            };
            open_args.parse_write_policy()?;
            let spawn_cfg = DaemonSpawnConfig {
                default_model: anchored_model,
                default_cartridge: anchored_cart_path,
                worker_cmd,
                model_family,
                allow_cartridge_model_mismatch,
            };
            ensure_daemon_listening_or_spawn(&sock_path, &spawn_cfg)?;
            let params = serde_json::to_value(open_args)?;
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
            revise,
            decision,
            text,
            cancel,
            max_turns,
        } => {
            if decision.is_some() && (approve || deny || revise.is_some()) {
                bail!("--decision cannot be combined with --approve, --deny, or --revise");
            }
            let resolved_decision = if approve {
                Some("ALLOW".to_string())
            } else if deny {
                Some("DENY".to_string())
            } else {
                decision
            };
            let resume_args = ResumeSessionArgs {
                session_id: SessionId::new(session_id),
                decision: resolved_decision,
                revise,
                message: text,
                cancel: cancel.then_some(true),
                max_turns,
                ..ResumeSessionArgs::default()
            };
            resume_args.parse_action()?;
            let params = serde_json::to_value(resume_args)?;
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
