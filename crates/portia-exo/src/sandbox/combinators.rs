//! Wave-1 tool execution combinators over [`super::JjSandbox`] and [`super::GuestExecPort`]
//! (`ADR-02`, `ADR-07`, `ADR-09`).

use super::guest_protocol::GuestExecPort;
use super::jj_dag::JjSandbox;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    BashRequest, CommitRequest, EditRequest, ExoToolCall, ExoToolOutcome, ReadRequest,
    RespondRequest, RewindRequest, RgRequest, TurnId,
};

/// Recoverable tool execution outcome (`Ok(ExoToolOutcome)` or `Err(ModelVisibleToolError)`
/// rendered into `<|message_tool|>`), distinct from fail-closed [`HarnessInternalError`].
pub type ExoToolExecResult = Result<ExoToolOutcome, ModelVisibleToolError>;

/// Dispatch a validated non-`Fold` [`ExoToolCall`] against `sandbox` (`Fold` is evaluated purely
/// over [`crate::dom::ContextTree`] via [`crate::dom::evaluate_fold_program`]).
pub async fn execute_exo_tool_call<P: GuestExecPort>(
    _sandbox: &mut JjSandbox<P>,
    _turn_id: TurnId,
    _call: &ExoToolCall,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_read<P: GuestExecPort>(
    _sandbox: &JjSandbox<P>,
    _req: &ReadRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_rg<P: GuestExecPort>(
    _sandbox: &JjSandbox<P>,
    _req: &RgRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_edit<P: GuestExecPort>(
    _sandbox: &mut JjSandbox<P>,
    _req: &EditRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_bash<P: GuestExecPort>(
    _sandbox: &mut JjSandbox<P>,
    _req: &BashRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_commit<P: GuestExecPort>(
    _sandbox: &mut JjSandbox<P>,
    _turn_id: TurnId,
    _req: &CommitRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_rewind<P: GuestExecPort>(
    _sandbox: &mut JjSandbox<P>,
    _req: &RewindRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}

pub async fn exec_respond<P: GuestExecPort>(
    _sandbox: &JjSandbox<P>,
    _req: &RespondRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    todo!("@scaffold: Station 3")
}
