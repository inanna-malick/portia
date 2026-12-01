//! `portia-rpc` — Plain newline-delimited `JSON-RPC 2.0` session daemon (`stdio` + `tokio` Unix
//! domain socket) and client for stateful multi-session Qwen + Portia SQL coroutines
//! (`session.open`, `session.prompt`, `session.resume`, `session.inspect`, `session.query`,
//! `session.list`, `session.reset`, `session.close`, `daemon.shutdown`).

pub mod inspect;
pub mod protocol;
pub mod server;
pub mod session;
pub mod session_driver;
pub mod terminal_format;
pub mod transport;
pub mod types;

pub use inspect::{
    coalesce_span_epochs, compact_badge_from_family, describe_coalesced_epoch_summary,
    describe_epoch_mount_trigger, discover_candidate_cartridge_paths, resolve_qwen_scale_band,
    ArchitectureProfileKind, CartridgeTopologyProbe, CoalescedCartridgeEpoch,
    EpochCoalesceableSpan, EpochSpanOrigin, ModelScaleSpec, QwenScaleBand, RecordedContextSpan,
    SessionContextLedger, SessionSpanKind, SlotSpanProbe,
};
pub use server::{SessionFleetServer, SharedWorkerPool, WorkerPoolKey, MAX_FLEET_SESSIONS};
pub use session::{
    canonicalize_client_db_target_with_base, open_local_session_driver_with_policy,
    open_rpc_session_driver, open_rpc_session_driver_with_policy, redact_db_url_credentials,
    require_wire_canonical_db_target, scrub_secret_from_error, AskBreakpointView,
    AskBreakpointWidgetKind, ManagedSqlSession, SuspendedAskResolution,
};
pub use terminal_format::{
    format_first_row_abort_reason, format_human_readable_session_events,
    format_read_truncation_reason, format_result_lines, observation_read_completeness,
    parse_repl_command, sanitize_terminal_single_line, sanitize_terminal_text, ReplCommand,
};
pub use transport::{
    current_effective_uid, ensure_daemon_listening_or_spawn, resolve_default_session_socket_path,
    rpc_call_unix_socket, serve_unix_socket, serve_unix_socket_async,
    validate_unix_socket_path_len, DaemonSpawnConfig, MAX_UNIX_SOCKET_PATH_BYTES,
};
pub use types::{
    CartridgeRequestSpec, InspectSessionArgs, MountedCartridgeState, OpenSessionArgs,
    PromptSessionArgs, QuerySessionArgs, ResumeSessionArgs, RpcServerCliArgs, SessionId,
    SessionIdArgs, SessionOpenReceipt, SessionRunStatus, SessionTurnTraceEntry, WireRouteOpenTag,
};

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
