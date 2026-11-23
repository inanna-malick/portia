//! Pure-Rust container guest protocol, length-prefixed stdio wire framing, in-process &
//! `docker exec -i` `GuestExecPort` backends, colocated `JjSandbox<P>`, and Wave-1 tool combinators
//! (`ADR-07`, `ADR-09`).

pub mod combinators;
pub mod guest_client;
pub mod guest_exec;
pub mod guest_protocol;
pub mod guest_wire;
pub mod jj_dag;

pub use combinators::{
    exec_bash, exec_commit, exec_edit, exec_read, exec_respond, exec_rewind, exec_rg,
    execute_exo_tool_call, ExoToolExecResult,
};
pub use guest_client::{ContainerGuestClient, PendingRequestCancelGuard};
pub use guest_exec::{execute_guest_op, run_guest_stdio_main, InProcessGuestPort};
pub use guest_protocol::{
    ExecOutput, GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply, GuestReplyEnvelope,
    GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES,
};
pub use guest_wire::{
    decode_guest_frame, encode_guest_frame, read_guest_frame_async, write_guest_frame_async,
};
pub use jj_dag::{JjSandbox, SealedCheckpoint, TrackedTreeDigest};

/// Scratch/cache patterns seeded into `.git/info/exclude` so `JjSandbox::tracked_tree_digest`
/// measures strictly tracked/source modifications (`ADR-07`).
pub const TRACKED_GIT_EXCLUDE_PATTERNS: [&str; 8] = [
    "/.jj/",
    ".exo_*",
    ".coverage*",
    ".pytest_cache/",
    "__pycache__/",
    ".mypy_cache/",
    ".ruff_cache/",
    "*.pyc",
];
