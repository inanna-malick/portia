//! `portia-cli mcp` — First-class `JSON-RPC 2.0` stdio MCP server managing multiple stateful
//! Qwen + Portia SQL subagents (`spawn_subagent`, `message_subagent`, `dump_context_window`,
//! `list_subagents`, `reset_subagent`, `kill_subagent`).

mod coroutine;
mod coroutine_outcomes;
mod forensics;
pub mod gui_form;
pub mod protocol;
pub mod server;
mod span_recorder;
pub mod subagent;
pub mod types;
pub mod workspace;

pub use server::McpFleetServer;
pub use types::{
    CapturedSpanSample, CartridgeSelection, McpServerCliArgs, MountedCartridgeState, SubagentId,
    SubagentRunStatus, SubagentSpawnReceipt, SubagentTurnTraceEntry, WireRouteOpenTag,
};

use anyhow::Result;
use std::io::{self, BufWriter};

/// Run the synchronous `JSON-RPC 2.0` MCP server over locked `stdin` and `stdout` until `EOF`.
/// All worker/harness diagnostics remain strictly on `stderr`.
pub fn run_mcp_stdio_server(args: McpServerCliArgs) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = BufWriter::new(stdout.lock());
    let mut server = McpFleetServer::new(args);
    server.serve_stdio(&mut reader, &mut writer)
}
