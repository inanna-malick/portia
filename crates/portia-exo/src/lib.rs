//! `portia-exo` — Pure Algebraic & Coalgebraic `Exo` Coding VM (`schema`, `automaton`, `dom`)
//! Paired With Parametric `JjSandbox<P>` and `portia-exo-guest` (`ADR-01` .. `ADR-15`).

#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod automaton;
pub mod dom;
pub mod error;
pub mod sandbox;
pub mod schema;
pub mod types;

pub use automaton::{
    advance, build_routed_span_branches, legal_tools, parse_tool_invoke_json, ExoEpisodeState,
    ExoEpistemicState, ExoTransitionEvent, LegalExoToolSet, SessionAccessMode, WorktreePosture,
};
pub use dom::{
    compute_snapshot_replay_plan, evaluate_fold_program, flatten_token_tape, mutated_turn_ledger,
    parse_fold_program, ContextNode, ContextTree, FlattenedTokenTape, FoldExpr, FoldProgram,
    FoldStmt, MutationReceiptStub, MutationStamp, RetainedContextSpec, SnapshotReplayPlan,
    TombstoneStub, TurnRecordNode, TurnSelector, MAX_FOLD_AST_NODES,
};
pub use error::{ActorIdError, HarnessInternalError, ModelVisibleToolError, RelPathError};
pub use portia_core::exo::{
    ExoChannel, ExoForkKind, ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, TokenFramingError,
    DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML, INKLING_NATURAL_VOCAB_LIMIT,
    INKLING_SWA_WINDOW_TOKENS, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE,
};
pub use sandbox::{
    ContainerGuestClient, ExecOutput, ExoToolExecResult, GuestEnvelope, GuestExecPort, GuestOp,
    GuestOpReply, GuestReplyEnvelope, InProcessGuestPort, JjSandbox, SealedCheckpoint,
    TrackedTreeDigest, GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES, TRACKED_GIT_EXCLUDE_PATTERNS,
};
#[cfg(any(test, feature = "proptest-support"))]
pub use schema::proptest_support;
pub use schema::{
    all_wave1_tool_schemas, compile_tool_unordered_lark, render_wave1_tool_declare_json,
    wave1_tool_schema, ExoToolSpec, JsonSchemaFrame, ObjectProperty, SchemaNode, ToolSchemaDef,
    UnorderedJsonObjectLark,
};
pub use types::{
    normalize_exo_wire_body, ActorId, BashRequest, CheckpointId, CommitRequest, EditRequest,
    ExoTool, ExoToolCall, ExoToolOutcome, FileSpanExcerpt, FoldRequest, LineSpanSpec, NonEmptyVec,
    OwnedPathSet, ReadContinuation, ReadRequest, RespondRequest, RewindRequest, RgRequest,
    SingleFileEdit, TurnId, WorkspaceLease, WorkspaceRelPath,
};
