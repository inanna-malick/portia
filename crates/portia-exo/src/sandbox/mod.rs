//! Pure-Rust container guest protocol, length-prefixed stdio wire framing, in-process &
//! `docker exec -i` `GuestExecPort` backends, colocated `JjSandbox<P>`, and tool combinators.

pub mod combinators;
pub mod guest_client;
pub mod guest_exec;
pub mod guest_protocol;
pub mod guest_wire;
pub mod jj_dag;

pub use combinators::{
    exec_bash, exec_bash_at_turn, exec_commit, exec_edit, exec_python, exec_python_with_reset,
    exec_read, exec_respond, exec_rewind, exec_rg, execute_exo_tool_call, ExoToolExecResult,
};
pub use guest_client::{ContainerGuestClient, PendingRequestCancelGuard};
pub use guest_exec::{
    compute_repo_hash16, execute_guest_op, exo_control_root_for_repo, run_guest_stdio_main,
    InProcessGuestPort, ObservationBudgeter, EDIT_CONTEXT_RADIUS_LINES, MAX_OBSERVATION_BYTES,
    MAX_READ_TOTAL_PAYLOAD_BYTES, MAX_SINGLE_READ_LINE_BYTES,
};
pub use guest_protocol::{
    ExecOutput, GuestBashRequest, GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply,
    GuestPythonReplRequest, GuestReplyEnvelope, PythonReplOutput, VcsChildRebaseSpec, VcsGuestOp,
    VcsGuestReply, DEFAULT_BASH_MAX_INLINE_LINES, DEFAULT_BASH_PREVIEW_EDGE_LINES,
    GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES,
};
pub use guest_wire::{
    decode_guest_frame, encode_guest_frame, read_guest_frame_async, write_guest_frame_async,
};
pub use jj_dag::{
    build_actor_workspace_env, ChildRebaseOutcome, JjSandbox, OctoMergeOutcome, SealedCheckpoint,
    SpawnedChildWorkspace, TrackedTreeDigest,
};

/// Scratch/cache patterns seeded into `.git/info/exclude` (`"/dist/"`, `"/build/"`, `"/target/"`
/// strictly root-anchored so `pkg/build/` or `src/dist/` are never hidden!).
pub const TRACKED_GIT_EXCLUDE_PATTERNS: [&str; 24] = [
    "/.jj/",
    ".exo_*",
    ".exo_spill/",
    ".coverage*",
    "coverage.out",
    ".pytest_cache/",
    "__pycache__/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".hypothesis/",
    "*.egg-info/",
    ".tox/",
    ".nox/",
    "htmlcov/",
    "node_modules/",
    ".gocache/",
    ".vulture-cache/",
    ".vitest/",
    ".turbo/",
    "/target/",
    "/dist/",
    "/build/",
    "*.test",
    "*.pyc",
];
