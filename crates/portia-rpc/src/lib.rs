//! `portia-rpc` — Plain newline-delimited `JSON-RPC 2.0` session daemon (`stdio` + Unix domain
//! socket) and client for stateful multi-session Qwen + Portia SQL coroutines (`session.open`,
//! `session.prompt`, `session.resume`, `session.inspect`, `session.query`, `session.list`,
//! `session.reset`, `session.close`, `daemon.shutdown`).

pub mod breakpoint;
mod cartridge_probe;
pub mod client;
mod coroutine;
mod coroutine_outcomes;
mod forensics;
pub mod protocol;
pub mod scale_profile;
pub mod server;
mod server_dispatch;
pub mod session;
pub mod span_recorder;
pub mod terminal_format;
pub mod types;
pub mod unix_socket;
pub mod worker_pool;
pub mod workspace;

pub use breakpoint::{
    build_ask_context_hint, is_escape_choice, AskBreakpointOption, AskBreakpointView,
    AskBreakpointWidgetKind, SuspendedAskResolution,
};
pub use client::{
    current_effective_uid, ensure_daemon_listening_or_spawn, resolve_default_session_socket_path,
    rpc_call_unix_socket, DaemonSpawnConfig,
};
pub use scale_profile::{
    compact_badge_from_family, discover_candidate_cartridge_paths, resolve_qwen_scale_band,
    CartridgeTopologyProbe, QwenScaleBand, SlotSpanProbe,
};
pub use server::{SessionFleetServer, MAX_FLEET_SESSIONS};
pub use session::ManagedSqlSession;
pub use span_recorder::{RecordedContextSpan, SessionContextLedger, SessionSpanKind};
pub use terminal_format::{
    format_human_readable_session_events, parse_repl_command, sanitize_terminal_single_line,
    sanitize_terminal_text, ReplCommand,
};
pub use types::{
    CapturedSpanSample, CartridgeSelection, InspectSessionArgs, MountedCartridgeState,
    OpenSessionArgs, PromptSessionArgs, QuerySessionArgs, ResumeSessionArgs, RpcServerCliArgs,
    SessionId, SessionIdArgs, SessionOpenReceipt, SessionRunStatus, SessionTurnTraceEntry,
    WireRouteOpenTag,
};
pub use unix_socket::{
    serve_unix_socket, validate_unix_socket_path_len, MAX_UNIX_SOCKET_PATH_BYTES,
};
pub use worker_pool::{SharedWorkerPool, WorkerPoolKey};

use anyhow::Result;
use std::io::{self, BufWriter};

/// Run the synchronous newline-delimited `JSON-RPC 2.0` session server over locked `stdin` and
/// `stdout` until `EOF` or `"daemon.shutdown"`. All worker diagnostics remain strictly on `stderr`.
pub fn run_rpc_stdio_server(args: RpcServerCliArgs) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = BufWriter::new(stdout.lock());
    let server = SessionFleetServer::new(args);
    server.serve_stdio(&mut reader, &mut writer)
}
