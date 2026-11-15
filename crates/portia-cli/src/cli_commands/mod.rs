//! Top-level CLI argument AST (`Cli`, `Commands`, `WorkerRuntimeArgs`) and subcommand modules.

pub mod compile_cmds;
pub mod line_input;
#[cfg(not(feature = "tui"))]
pub mod ooda_format;
#[cfg(feature = "tui")]
pub mod repl_controller;
pub mod repl_tui;
pub mod run_repl;
pub mod session_cmd;
pub mod session_init;

use crate::driver::AskDecision;
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

pub use compile_cmds::{
    compile_garak_subcommand, compile_subcommand, export_safetensors_subcommand,
    fingerprint_subcommand, parse_fingerprint_dtype, rpc_subcommand, verify_schedule_subcommand,
};
pub use line_input::{
    parse_repl_command, read_interactive_ask_reply_from_reader,
    read_interactive_ask_reply_from_reader_with_kind, LineInputFrontend, ReplCommand,
};
#[cfg(not(feature = "tui"))]
pub use ooda_format::format_human_readable_session_events;
#[cfg(feature = "tui")]
pub use portia_tui::format_human_readable_session_events;
#[cfg(feature = "tui")]
pub use repl_controller::{execute_session_command, SessionRenderMode};
pub use repl_tui::{repl_subcommand, tui_subcommand};
pub use run_repl::{inspect_subcommand, run_subcommand};
pub use session_cmd::{session_subcommand, SessionSubcommand};
pub use session_init::spawn_configured_worker;

#[derive(Debug, Parser)]
#[command(
    name = "portia-cli",
    version,
    about = "Run Qwen3.5 database tasks with compiled weight cartridges against SQLite, PostgreSQL, and MySQL databases",
    after_help = "Application Commands (run, inspect, repl, tui, session, rpc):\n  portia-cli inspect --db examples/bgp_incidents.sqlite\n  portia-cli run --db postgres://user:pass@localhost:5432/ops --read-only --prompt \"Inspect bgp_incidents for pop_code = 'NRT-TOKYO-04'.\"\n  portia-cli repl --db examples/alpine_levain.sqlite\n  portia-cli tui --db mysql://user:pass@localhost:3306/levain\n  portia-cli session open --db examples/bgp_incidents.sqlite --read-only\n  portia-cli rpc --stdio\n\nBuilder Commands (compile, fingerprint, verify-schedule):\n  portia-cli compile --input-json captures.json --db examples/bgp_incidents.sqlite --out-json /tmp/portia_cartridge.json\n  portia-cli fingerprint --model /models/Qwen3.5-0.8B-Base --dtype bfloat16\n  portia-cli verify-schedule --schedule-json schedule.json"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// Shared worker, model, cartridge, and SQL session controls across `run`, `repl`, `tui`, and `batch`.
#[derive(Debug, Clone, Args)]
pub struct WorkerRuntimeArgs {
    /// HuggingFace model ID, short scale alias (`0.8b-base`, `2b-base`, `4b-base`, `9b-base`), or
    /// local snapshot path (`Qwen/Qwen3.5-0.8B-Base`, `Qwen/Qwen3.5-2B-Base`, `Qwen/Qwen3.5-4B-Base`, `Qwen/Qwen3.5-9B-Base`).
    #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
    pub model: String,
    /// Canonical checkpoint identity for local directories without provenance metadata.
    #[arg(long)]
    pub model_family: Option<String>,
    /// Permit deliberate cross-family transfer; tensor and schema validation remain mandatory.
    #[arg(long)]
    pub allow_cartridge_model_mismatch: bool,
    /// Open the database in strict read-only mode and block all `WRITE` mutations.
    #[arg(long)]
    pub read_only: bool,
    /// Maximum turns per task before stopping with a turn-limit error.
    #[arg(long, default_value_t = 64)]
    pub max_turns: usize,
    /// Append complete task/turn/diagnostic receipts as JSON Lines.
    #[arg(long)]
    pub trace_jsonl: Option<PathBuf>,
    /// Maximum rows a single `WRITE` statement may modify before automatic `SAVEPOINT` rollback.
    #[arg(long, default_value_t = 100)]
    pub max_write_rows: usize,
    /// Canned confirmation reply (`ALLOW` or `DENY`) for `[MODE: ASK]` prompts in non-interactive runs.
    #[arg(long, value_enum, ignore_case = true)]
    pub ask_reply: Option<AskDecision>,
    /// Explicit governance column binding (`col_name` or `table.col_name`; repeatable).
    #[arg(long = "steward-col", visible_alias = "confirm-col")]
    pub steward_columns: Vec<String>,
    /// Enable multi-row candidate disambiguation prompts on `[MODE: ASK]` when a read matches multiple rows.
    #[arg(long)]
    pub disambiguate_candidates: bool,
    /// Optional path to a compiled cartridge JSON bundle or `none` for unpatched `W_0`.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub cartridge: Option<PathBuf>,
    /// Optional custom command line to spawn a JSON-over-stdio worker subprocess via `sh -c`.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub worker_cmd: Option<String>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Run a single-prompt multi-turn session against a SQLite, PostgreSQL, or MySQL target (`SHOW TABLES;` / `DESCRIBE` discovery) and print JSON to stdout.
    #[command(name = "run")]
    Run {
        #[arg(long, value_name = "DB_TARGET")]
        db: String,
        #[arg(long)]
        prompt: String,
        #[command(flatten)]
        runtime: WorkerRuntimeArgs,
        #[arg(long)]
        summary_only: bool,
        #[arg(long)]
        tui: bool,
    },
    /// Run a JSONL batch of prompts against one warm Qwen worker process and emit one `SessionSummaryReceipt` JSON line per task.
    #[command(name = "batch")]
    Batch {
        #[arg(long)]
        tasks_jsonl: PathBuf,
        #[arg(long)]
        out_jsonl: Option<PathBuf>,
        #[command(flatten)]
        runtime: WorkerRuntimeArgs,
    },
    /// Start an interactive multi-turn REPL against a SQLite, PostgreSQL, or MySQL database (`SHOW TABLES;` / `DESCRIBE` discovery).
    #[command(name = "repl")]
    Repl {
        #[arg(long, value_name = "DB_TARGET")]
        db: String,
        #[command(flatten)]
        runtime: WorkerRuntimeArgs,
        #[arg(long)]
        tui: bool,
    },
    /// Launch the interactive Agent Harness Terminal UI (`iocraft` split-drawer fullscreen or `--inline` scrollback) over SQLite, PostgreSQL, or MySQL.
    #[command(name = "tui")]
    Tui {
        #[arg(long, value_name = "DB_TARGET")]
        db: String,
        #[arg(long)]
        prompt: Option<String>,
        #[command(flatten)]
        runtime: WorkerRuntimeArgs,
        #[arg(long, default_value_t = false)]
        inline: bool,
        #[arg(long)]
        width: Option<usize>,
        #[arg(long)]
        height: Option<usize>,
    },
    /// Inspect an existing database schema (`<path.sqlite | :memory: | sqlite://... | postgres://... | mysql://...>`) in read-only mode and print JSON to stdout.
    #[command(name = "inspect")]
    Inspect {
        #[arg(long, value_name = "DB_TARGET")]
        db: String,
    },
    /// Compile a weight-cartridge JSON bundle in pure Rust via Clarabel SOCP + `SO(d)` and `RegimeExpr` schema specialization.
    #[command(name = "compile")]
    Compile {
        #[arg(long)]
        input_json: PathBuf,
        #[arg(long, value_name = "DB_TARGET")]
        db: Option<String>,
        #[arg(long)]
        regime_json: Option<PathBuf>,
        #[arg(long)]
        read_only: bool,
        #[arg(long = "steward-col", visible_alias = "confirm-col")]
        steward_columns: Vec<String>,
        #[arg(long = "lock-col")]
        lock_columns: Vec<String>,
        #[arg(long, default_value_t = false)]
        schema_disclosed: bool,
        #[arg(long, default_value_t = false)]
        allow_synthetic_fixture_targets: bool,
        #[arg(long, default_value = "v2")]
        compiler_engine: String,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Compile the 8-slot coupled `Garak` static honesty & anti-hallucination cartridge (`permanent_static`) in pure Rust.
    #[command(name = "compile-garak")]
    CompileGarak {
        #[arg(long)]
        input_json: PathBuf,
        #[arg(long, required_unless_present = "readout_only")]
        out_json: Option<PathBuf>,
        #[arg(long)]
        slot_offset: Option<usize>,
        #[arg(long)]
        widened_slots: Option<usize>,
        #[arg(long)]
        max_bg_leakage: Option<f64>,
        #[arg(long, default_value_t = false)]
        readout_only: bool,
        #[arg(long, default_value = "v2")]
        compiler_engine: String,
    },
    /// Stream-patch a single-file or sharded HuggingFace `.safetensors` directory with a compiled cartridge.
    #[command(name = "export-safetensors")]
    ExportSafetensors {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        cartridge_json: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long = "include-bank")]
        include_banks: Vec<String>,
        #[arg(long, default_value_t = false)]
        copy_unmodified_shards: bool,
        #[arg(long, default_value_t = false)]
        static_only: bool,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_cartridge_model_mismatch: bool,
    },
    /// Verify a serialized JSON `PenSpanRecord` schedule against the Single-Pen handoff invariant.
    #[command(name = "verify-schedule")]
    VerifySchedule {
        #[arg(long)]
        schedule_json: PathBuf,
    },
    /// Compute the authoritative `CheckpointCompatibilityKey` JSON fingerprint for a local model snapshot.
    #[command(name = "fingerprint")]
    Fingerprint {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "bfloat16")]
        dtype: String,
        #[arg(long)]
        model_family: Option<String>,
    },
    /// Serve stateful multi-session newline-delimited `JSON-RPC 2.0` over `--stdio` or `--unix-socket <PATH>`.
    #[command(name = "rpc")]
    Rpc {
        /// Serve newline-delimited JSON-RPC 2.0 on `stdin`/`stdout` (default when `--unix-socket` is omitted).
        #[arg(long, default_value_t = false)]
        stdio: bool,
        /// Bind a local Unix domain socket for concurrent/sequential `JSON-RPC 2.0` client connections.
        #[arg(long)]
        unix_socket: Option<PathBuf>,
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
        default_model: String,
        #[arg(long)]
        default_cartridge: Option<PathBuf>,
        #[arg(long)]
        worker_cmd: Option<String>,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_cartridge_model_mismatch: bool,
    },
    /// Drive warm stateful SQL sessions (`open`, `prompt`, `resume`, `inspect`, `list`, `reset`, `close`, `shutdown-daemon`) over a local Unix socket.
    #[command(name = "session")]
    Session {
        /// Unix socket path (defaults to `$PORTIA_SESSION_SOCKET` or `/tmp/portia-session-$UID.sock`).
        #[arg(long, global = true)]
        socket: Option<PathBuf>,
        #[command(subcommand)]
        action: SessionSubcommand,
    },
}
