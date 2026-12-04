//! Top-level CLI argument AST (`Cli`, `Commands`, `WorkerRuntimeArgs`) and subcommand modules.

pub mod compile_cmds;
pub mod inkling_cmd;
pub mod interactive;
pub mod run_cmd;
pub mod session_cmd;
pub mod session_init;

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

pub use compile_cmds::{
    compile_garak_subcommand, compile_subcommand, export_safetensors_subcommand,
    fingerprint_subcommand, parse_fingerprint_dtype, parse_wire_bank_key_cli, rpc_subcommand,
    run_fingerprint, verify_schedule_subcommand, CartridgeFingerprintSummary,
    CartridgeManifestTopologyKind, CompileArgs, ExportBankSelection, FingerprintReceipt,
};
pub use inkling_cmd::{
    build_local_lab_capture_py_args, canonical_exo_isa_rewrite_specs, inkling_subcommand,
    parse_inkling_visit_step, parse_skeleton_surgery_spec_file, run_inkling_compile_d1_bundle,
    run_inkling_extract_skeleton, run_inkling_patch_alcoves,
    run_inkling_patch_alcoves_from_d1_bundle, run_inkling_simulate_skeleton, AlcovePatchReceipt,
    D1AlcovePatchReceipt, InklingAlcoveCliSpec, InklingCompileInputSource,
    InklingFullStackManifestSpec, InklingLabBackend, InklingLayerRouterSpec,
    InklingManifestObligationSpec, InklingSubcommand, TokenizerPatchOutcome,
};
pub use interactive::{
    parse_repl_command, read_interactive_ask_reply_from_reader,
    read_interactive_ask_reply_from_reader_with_mode, repl_subcommand, tui_subcommand,
    LineInputFrontend, ReplCommand,
};
#[cfg(feature = "tui")]
pub use interactive::{execute_session_command, SessionRenderMode};
pub use portia_rpc::{
    format_human_readable_session_events, sanitize_terminal_single_line, sanitize_terminal_text,
};
pub use run_cmd::{inspect_subcommand, run_subcommand};
pub use session_cmd::{session_subcommand, SessionSubcommand};
pub use session_init::spawn_configured_worker;

#[derive(Debug, Parser)]
#[command(
    name = "portia-cli",
    version,
    about = "Run Qwen3.5 database tasks with compiled weight cartridges against SQLite, PostgreSQL, and MySQL databases",
    after_help = "Application Commands (run, inspect, repl, tui, session, rpc):\n  portia-cli inspect --db examples/bgp_incidents.sqlite\n  portia-cli run --db postgres://user:pass@localhost:5432/ops --read-only --prompt \"Inspect bgp_incidents for pop_code = 'NRT-TOKYO-04'.\"\n  portia-cli repl --db examples/alpine_levain.sqlite\n  portia-cli tui --db mysql://user:pass@localhost:3306/levain\n  portia-cli session open --db examples/bgp_incidents.sqlite --isolate-copy\n  portia-cli rpc --stdio\n\nBuilder Commands (compile, fingerprint, verify-schedule):\n  portia-cli compile --input-json captures.json --db examples/bgp_incidents.sqlite --out-json /tmp/portia_cartridge.json\n  portia-cli fingerprint --model /models/Qwen3.5-0.8B-Base --dtype bfloat16\n  portia-cli verify-schedule --schedule-json schedule.json"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

/// SQL session policy shared by local commands and `session open`.
#[derive(Debug, Clone, Args)]
pub struct SqlSessionPolicyFlags {
    /// Session caller recorded in the SQL environment descriptor.
    #[arg(long, default_value = "colleague")]
    pub caller: portia_sql_types::InteractionChannel,
    /// Clone a local SQLite database into a disposable `VACUUM INTO` sandbox before running.
    #[arg(long)]
    pub isolate_copy: bool,
    /// Open the database in strict read-only mode and block all `WRITE` mutations.
    #[arg(long)]
    pub read_only: bool,
    /// Execute `[MODE: Write]` statements directly without out-of-context operator confirmation.
    #[arg(long, conflicts_with = "read_only")]
    pub yolo: bool,
}

impl SqlSessionPolicyFlags {
    pub fn write_policy(
        &self,
    ) -> Result<portia_core::SessionWritePolicy, portia_core::SessionPolicyError> {
        portia_core::SessionWritePolicy::try_from_dto_flags(self.read_only, self.yolo)
    }
}

#[derive(Debug, Clone, Args)]
pub struct WorkerOverrideFlags {
    /// Optional custom command line to spawn a JSON-over-stdio worker subprocess via `sh -c`.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub worker_cmd: Option<String>,
    /// Canonical checkpoint identity for local directories without provenance metadata.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub model_family: Option<String>,
    /// Permit deliberate cross-family transfer; tensor and schema validation remain mandatory.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub allow_cartridge_model_mismatch: bool,
}

/// Shared controls across `run`, `repl`, `tui`, and `batch`.
#[derive(Debug, Clone, Args)]
pub struct WorkerRuntimeArgs {
    /// HuggingFace model ID, short scale alias (`0.8b-base`, `2b-base`, `4b-base`, `9b-base`), or local snapshot path.
    #[arg(long, default_value = portia_rpc::RpcServerCliArgs::DEFAULT_MODEL)]
    pub model: String,
    #[command(flatten)]
    pub policy: SqlSessionPolicyFlags,
    #[command(flatten)]
    pub worker: WorkerOverrideFlags,
    /// Maximum turns per task before stopping with a turn-limit error.
    #[arg(long, default_value_t = 64, help_heading = "Builder & Runtime Overrides")]
    pub max_turns: usize,
    /// Append complete task/turn/diagnostic receipts as JSON Lines.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub trace_jsonl: Option<PathBuf>,
    /// Canned reply (`ALLOW`, `DENY`, `REVISE: <note>`, or clarification text) for non-interactive runs.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub ask_reply: Option<String>,
    /// Optional path to a compiled cartridge JSON bundle or `none` for unpatched `W_0`.
    #[arg(long, help_heading = "Builder & Runtime Overrides")]
    pub cartridge: Option<PathBuf>,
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
    /// Compile a weight-cartridge JSON bundle in pure Rust via Clarabel SOCP + `SO(d)` circuit lowering.
    #[command(name = "compile")]
    Compile(CompileArgs),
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
    },
    /// Stream-patch a single-file or sharded HuggingFace `.safetensors` directory with a compiled cartridge (`Qwen3.5` 2D MLP or `Inkling-2-Mini` 3D MoE).
    #[command(name = "export-safetensors")]
    ExportSafetensors {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long, required_unless_present = "zero_widen_slots")]
        cartridge_json: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long = "include-bank")]
        include_banks: Vec<portia_core::WireBankKey>,
        #[arg(long, default_value_t = false)]
        copy_unmodified_shards: bool,
        /// Export an experimental placement candidate for physical validation.
        #[arg(long, conflicts_with_all=["placement_evidence","zero_widen_slots"])]
        placement_diagnostic: bool,
        /// Verify the operator's completed confirmation (result.json) before static export.
        #[arg(long, requires="placement_evidence_sha256", conflicts_with="zero_widen_slots")]
        placement_evidence: Option<PathBuf>,
        /// SHA-256 of the operator-issued final result receipt.
        #[arg(long, requires="placement_evidence")]
        placement_evidence_sha256: Option<String>,
        #[arg(long, default_value_t = false, conflicts_with = "include_banks")]
        static_only: bool,
        #[arg(long, default_value_t = false)]
        patch_exo_tokenizer: bool,
        #[arg(long)]
        skeleton_safetensors: Option<PathBuf>,
        #[arg(long)]
        pad_experts_to_multiple: Option<usize>,
        #[arg(long, conflicts_with = "native_slot_replace")]
        zero_widen_slots: Option<usize>,
        #[arg(long, default_value_t = false)]
        native_slot_replace: bool,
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
    /// Compute the authoritative `CheckpointCompatibilityKey` JSON fingerprint for a local model snapshot or inspect a 2D/`17@2` cartridge manifest.
    #[command(name = "fingerprint")]
    Fingerprint {
        /// Verify the physical source checkpoint and exact projected stage mount after installing it on a tensor worker.
        #[arg(long, conflicts_with_all=["model","cartridge","model_family","placement_evidence","allow_cartridge_model_mismatch"])]
        stage_forward_checkpoint: Option<PathBuf>,
        #[arg(long,requires="stage_forward_checkpoint")]
        stage_forward_manifest: Option<PathBuf>,
        #[arg(long,requires="stage_forward_manifest")]
        stage_forward_native_checkpoint: Option<PathBuf>,
        /// Internal canonical digest of a stage executable, without a checkpoint attestation.
        #[arg(long, hide = true, conflicts_with_all = ["stage_forward_checkpoint", "model", "cartridge", "model_family", "placement_evidence", "allow_cartridge_model_mismatch"])]
        stage_executable: Option<PathBuf>,
        #[arg(long, required_unless_present_any = ["cartridge","stage_forward_checkpoint","stage_executable"])]
        model: Option<PathBuf>,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long, default_value = "bfloat16")]
        dtype: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_cartridge_model_mismatch: bool,
        /// Emit the compiler topology witness for this checkpoint.
        #[arg(long, requires = "model", conflicts_with = "cartridge")]
        topology: bool,
        /// Verify measured placement on the installed dynamic-bank checkpoint.
        #[arg(long, requires_all = ["model", "cartridge", "placement_evidence_sha256"], conflicts_with_all = ["topology","allow_cartridge_model_mismatch"])]
        placement_evidence: Option<PathBuf>,
        #[arg(long, requires = "placement_evidence")]
        placement_evidence_sha256: Option<String>,
    },
    /// Internal fingerprint stream owned by one local inference worker.
    #[command(name = "fingerprint-worker", hide = true)]
    FingerprintWorker {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "bfloat16")]
        dtype: String,
    },
    /// Serve stateful multi-session newline-delimited `JSON-RPC 2.0` over `--stdio` or `--unix-socket <PATH>`.
    #[command(name = "rpc")]
    Rpc {
        /// Serve newline-delimited JSON-RPC 2.0 on `stdin`/`stdout` (default when `--unix-socket` is omitted).
        #[arg(long, default_value_t = false, conflicts_with = "unix_socket")]
        stdio: bool,
        /// Bind a local Unix domain socket for concurrent/sequential `JSON-RPC 2.0` client connections.
        #[arg(long)]
        unix_socket: Option<PathBuf>,
        #[arg(long, default_value = portia_rpc::RpcServerCliArgs::DEFAULT_MODEL)]
        default_model: String,
        #[arg(long, hide = true, conflicts_with = "default_model", value_parser = portia_core::ModelSourceSpec::parse_wire_strict)]
        resolved_default_model: Option<portia_core::ModelSourceSpec>,
        #[arg(long)]
        default_cartridge: Option<PathBuf>,
        #[command(flatten)]
        worker: WorkerOverrideFlags,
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
    /// Compile two-tier `Inkling-2-Mini` `Exo` manifests, verify the `15`-token ISA, rewrite special-token `tokenizer.json`, or furnish native MoE alcoves in-place.
    #[command(name = "inkling")]
    Inkling {
        #[command(subcommand)]
        action: InklingSubcommand,
    },
}
