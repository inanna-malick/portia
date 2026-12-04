//! Exhaustive `thiserror` v2 error hierarchy for `portia-runtime`.

use crate::episode::SessionRunError;
use portia_arch::model_identity::ModelIdentityError;
use portia_core::{CoreProtocolError, Mode};
use std::path::PathBuf;
use std::time::Duration;
use thiserror::Error;

pub use portia_core::BoxedEnvError;

/// Crate-wide `Result` alias defaulting to [`RuntimeError`].
pub type Result<T, E = RuntimeError> = std::result::Result<T, E>;

/// Unavoidable worker-process, OS-pipe, RPC-framing, or constrained-grammar engine failure.
#[derive(Debug, Clone, Error)]
pub enum WorkerFatalError {
    #[error("stdio worker pipe write error: {0}")]
    PipeWrite(String),
    #[error("stdio worker stdout read error: {0}")]
    StdoutRead(String),
    #[error("stdio worker timed out after {0:?} waiting for RPC response")]
    Timeout(Duration),
    #[error("stdio worker closed stdout unexpectedly{0}")]
    UnexpectedEof(String),
    #[error("invalid JSON from worker: {raw:?}: {detail}")]
    InvalidWireJson { raw: String, detail: String },
    #[error("stdio worker error: {message}")]
    RemoteWorkerError { message: String },
    #[error("worker poisoned: {message}")]
    WorkerPoisoned { message: String },
    #[error("stdio worker reported unknown op: {op:?}")]
    UnknownOp { op: String },
    #[error("{0}")]
    ProtocolMismatch(String),
    #[error("worker does not support replaying recorded token IDs")]
    UnsupportedTokenBatchReplay,
    #[error("worker does not support span-level Inkling RPC `{op}`")]
    UnsupportedSpanRpc { op: &'static str },
    #[error("HTTP worker RPC error: {0}")]
    HttpTransport(String),
}

/// Worker process launch, cartridge preflight, handshake, or JSONL trace initialization failure.
#[derive(Debug, Error)]
pub enum WorkerLaunchError {
    #[error("missing child stdio pipe: {pipe}")]
    MissingChildPipe { pipe: &'static str },
    #[error("invalid HTTP worker URL {url:?}: {detail}")]
    InvalidHttpWorkerUrl { url: String, detail: String },
    #[error("failed to spawn stdio worker {program:?}: {source}")]
    SpawnFailed {
        program: String,
        #[source]
        source: std::io::Error,
    },
    #[error("explicit cartridge file not found: {path:?}")]
    CartridgeNotFound { path: PathBuf },
    #[error("explicit cartridge path is not a regular file: {path:?}")]
    CartridgeNotRegularFile { path: PathBuf },
    #[error("failed to read cartridge manifest JSON at {path:?}: {source}")]
    CartridgeReadFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid cartridge manifest JSON at {path:?}: {detail}")]
    InvalidCartridgeManifest { path: PathBuf, detail: String },
    #[error("cartridge changed between preflight validation and worker mounting")]
    CartridgeChangedDuringHandshake,
    #[error(
        "worker runtime_metadata cartridge mismatch: expected (mounted={expected_mounted}, sha256={expected_sha256:?}), remote reported (mounted={actual_mounted}, sha256={actual_sha256:?})"
    )]
    CartridgeHandshakeMismatch {
        expected_mounted: bool,
        expected_sha256: Option<String>,
        actual_mounted: bool,
        actual_sha256: Option<String>,
    },
    #[error("expected runtime_metadata handshake, got {detail}")]
    HandshakeProtocolMismatch { detail: String },
    #[error("worker runtime_metadata measured_hello mismatch: {detail}")]
    MeasuredHelloMismatch { detail: String },
    #[error("failed opening session trace {path:?}: {source}")]
    TraceOpenFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{0}")]
    ModelIdentity(#[from] ModelIdentityError),
}

/// Wire envelope decoding or serialization failure.
#[derive(Debug, Error)]
pub enum WireFormatError {
    #[error("UI turn index overflow: base {base}, offset {offset}")]
    TurnIndexOverflow { base: usize, offset: usize },
    #[error("expected a complete tool-response envelope")]
    IncompleteToolResponseEnvelope,
    #[error("{0}")]
    Json(#[from] serde_json::Error),
}

/// Deterministic fast-forward or span-replay failure.
#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("illegal fast-forward mode {mode:?} on {payload:?}: legal={legal:?}")]
    IllegalFastForwardMode {
        mode: Mode,
        payload: String,
        legal: Vec<Mode>,
    },
    #[error("missing replay interrupt reply")]
    MissingInterruptReply,
    #[error("fast-forward step failed in {mode:?} on {payload:?}: {detail:?}")]
    FastForwardActionFailed {
        mode: Mode,
        payload: String,
        detail: Option<String>,
    },
    #[error("{0}")]
    Protocol(#[from] CoreProtocolError),
}

/// Calibration history, ChatML alternation, or teacher-forcing capture failure.
#[derive(Debug, Error)]
pub enum CalibrationError {
    #[error("{source}")]
    RejectedThinking {
        observation: Box<crate::calibration::RejectedThinkingObservation>,
        #[source]
        source: Box<RuntimeError>,
    },
    #[error("calibration history must not be empty")]
    EmptyHistory,
    #[error("calibration history must open with `CalibrationHistoryEntry::UserPrompt`")]
    MustOpenWithUserPrompt,
    #[error("calibration history has consecutive {role} entries at index {index}")]
    ConsecutiveRoleEntries { role: &'static str, index: usize },
    #[error("calibration history before assistant turn must end on `UserPrompt` or `ToolObs`")]
    MustEndOnUserRole,
    #[error("{0}")]
    InvalidChatMlPrefix(String),
    #[error("{0}")]
    EmptyForcedPayload(&'static str),
    #[error("pre-tokenized close span does not match {mode} route")]
    CloseTagRouteMismatch { mode: Mode },
    #[error("on-policy Plan generation produced empty plan text")]
    EmptyGeneratedPlan,
    #[error("tokenized calibration header {wire:?} does not encode {mode}")]
    ModeHeaderMismatch { mode: Mode, wire: String },
    #[error("a payload token step must contain one physical token ID")]
    InvalidPayloadStep,
    #[error("empty forced route suffix")]
    EmptyForcedRouteSuffix,
    #[error("worker returned no token IDs for a nonempty calibration prefill; cannot record exact replay")]
    MissingPrefillIds,
    #[error("invalid recorded calibration turn at history index {index}: {detail}")]
    InvalidRecordedTurn { index: usize, detail: &'static str },
    #[error("recorded calibration turn at history index {index} uses {recorded:?}, requested {requested:?}")]
    HistoryWireStyleMismatch {
        index: usize,
        recorded: portia_core::relay::QwenTurnWireStyle,
        requested: portia_core::relay::QwenTurnWireStyle,
    },
    #[error("{0}")]
    BpeBoundary(#[from] CoreProtocolError),
}

/// Unified typed error hierarchy returned across `portia-runtime`.
#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("thinking budget aborted in {phase:?} after {budget} samples")]
    ThinkingBudgetAborted {
        phase: portia_core::exo::ExoThinkingPhase,
        budget: usize,
        slot_id: Option<String>,
    },
    #[error("{0}")]
    Protocol(#[from] CoreProtocolError),
    #[error("{0}")]
    SessionRun(#[from] SessionRunError),
    #[error("{0}")]
    WorkerFatal(#[from] WorkerFatalError),
    /// The addressed KV slot can be reset or replayed while sibling slots remain usable.
    #[error("worker KV slot requires recovery: {message}")]
    SlotPoisoned { message: String },
    #[error("resident worker mount epoch changed: {message}")]
    StaleMountEpoch { message: String },
    #[error("{0}")]
    WorkerLaunch(#[from] WorkerLaunchError),
    #[error("{0}")]
    ModelIdentity(#[from] ModelIdentityError),
    #[error("{0}")]
    WireFormat(#[from] WireFormatError),
    #[error("{0}")]
    Replay(#[from] ReplayError),
    #[error("{0}")]
    Calibration(#[from] CalibrationError),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    DomainEnv(#[source] BoxedEnvError),
    #[error("{message}")]
    InvalidCoroutineTransition { message: String },
    #[error("{message}")]
    ActionRejected {
        message: String,
        #[source]
        cause: Option<BoxedEnvError>,
    },
}

impl RuntimeError {
    #[must_use]
    pub fn from_env_error(err: impl Into<BoxedEnvError>) -> Self {
        let boxed: BoxedEnvError = err.into();
        let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(boxed.as_ref());
        while let Some(e) = cur {
            if let Some(id_err) = e.downcast_ref::<ModelIdentityError>() {
                return Self::ModelIdentity(id_err.clone());
            }
            cur = e.source();
        }
        Self::DomainEnv(boxed)
    }

    #[must_use]
    pub fn invalid_transition(message: impl Into<String>) -> Self {
        Self::InvalidCoroutineTransition {
            message: message.into(),
        }
    }

    #[must_use]
    pub fn action_rejected(message: impl Into<String>) -> Self {
        Self::ActionRejected {
            message: message.into(),
            cause: None,
        }
    }

    /// Walk `self` and its `std::error::Error::source` chain to downcast a concrete error `E`.
    #[must_use]
    pub fn downcast_ref<E: std::error::Error + 'static>(&self) -> Option<&E> {
        let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(self);
        while let Some(err) = cur {
            if let Some(found) = err.downcast_ref::<E>() {
                return Some(found);
            }
            cur = err.source();
        }
        None
    }
}

impl From<std::convert::Infallible> for RuntimeError {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}

impl AsRef<dyn std::error::Error + 'static> for RuntimeError {
    fn as_ref(&self) -> &(dyn std::error::Error + 'static) {
        self
    }
}

impl AsRef<dyn std::error::Error + Send + Sync + 'static> for RuntimeError {
    fn as_ref(&self) -> &(dyn std::error::Error + Send + Sync + 'static) {
        self
    }
}
