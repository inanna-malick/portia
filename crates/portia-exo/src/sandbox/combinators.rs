//! Bind workspace operation results to the Exo channel that requested them.
use super::{GuestExecPort, JjSandbox};
use crate::{
    error::{HarnessInternalError, ModelVisibleToolError},
    types::{
        BashRequest, CommitRequest, EditRequest, ExoToolCall, ExoToolOutcome, PythonRequest,
        ReadRequest, RespondRequest, RewindRequest, RgRequest, TurnId,
    },
    ExoChannel,
};
use portia_sandbox::combinators::WorkspaceResult;

/// Recoverable tool execution outcome (`Ok(ExoToolOutcome)` or `Err(ModelVisibleToolError)`
/// rendered into `<|message_tool|>`), distinct from fail-closed [`HarnessInternalError`].
pub type ExoToolExecResult = Result<ExoToolOutcome, ModelVisibleToolError>;

fn attach_channel(result: WorkspaceResult, channel: ExoChannel) -> ExoToolExecResult {
    let observation = result?;
    Ok(ExoToolOutcome::Ok {
        channel,
        rendered_wire_body: observation.rendered_wire_body,
        exit_code: observation.exit_code,
        tracked_tree_mutated: observation.tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: observation.tracked_diff_nonempty_vs_base,
        verification_passed: observation.verification_passed,
        touched_paths: observation.touched_paths,
    })
}

/// Dispatch a single-workspace [`ExoToolCall`] against `sandbox` (`Fold` is evaluated purely over
/// [`crate::dom::ContextTree`]; `Fork`, `MsgSubagent`, `MsgParent`, and `Escalate` are routed by
/// `ActorScheduler`).
pub async fn execute_exo_tool_call<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    call: &ExoToolCall,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    match call {
        ExoToolCall::Read(req) => exec_read(sandbox, req).await,
        ExoToolCall::Rg(req) => exec_rg(sandbox, req).await,
        ExoToolCall::Edit(req) => exec_edit(sandbox, req).await,
        ExoToolCall::Bash(req) => exec_bash_at_turn(sandbox, turn_id, req).await,
        ExoToolCall::Python(req) => exec_python(sandbox, req).await,
        ExoToolCall::Commit(req) => exec_commit(sandbox, turn_id, req).await,
        ExoToolCall::Rewind(req) => exec_rewind(sandbox, req).await,
        ExoToolCall::Respond(req) => exec_respond(sandbox, req).await,
        ExoToolCall::Fold(_) => Err(HarnessInternalError::InvalidStateTransition {
            detail: "ExoToolCall::Fold is pure ContextTree evaluation and must not be dispatched to JjSandbox".to_string(),
        }),
        ExoToolCall::Fork(_)
        | ExoToolCall::MsgSubagent(_)
        | ExoToolCall::MsgParent(_)
        | ExoToolCall::Escalate(_) => Err(HarnessInternalError::InvalidStateTransition {
            detail: format!(
                "ExoToolCall::{} is a scheduler-level operation and must be handled by ActorScheduler",
                call.channel()
            ),
        }),
    }
}

pub async fn exec_read<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &ReadRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_read(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Read))
}

pub async fn exec_rg<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &RgRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_rg(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Rg))
}

pub async fn exec_edit<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &EditRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_edit(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Edit))
}

pub async fn exec_bash<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &BashRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_bash(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Bash))
}

pub async fn exec_bash_at_turn<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &BashRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_bash_at_turn(sandbox, turn_id, req).await?;
    Ok(attach_channel(result, ExoChannel::Bash))
}

pub async fn exec_python<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_python(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Python))
}

pub async fn exec_python_with_reset<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
    reset_session: bool,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result =
        portia_sandbox::combinators::exec_python_with_reset(sandbox, req, reset_session).await?;
    Ok(attach_channel(result, ExoChannel::Python))
}

pub async fn exec_commit<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &CommitRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_commit(sandbox, turn_id, req).await?;
    Ok(attach_channel(result, ExoChannel::Commit))
}

pub async fn exec_rewind<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &RewindRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::exec_rewind(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Rewind))
}

pub async fn exec_respond<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &RespondRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let result = portia_sandbox::combinators::workspace_report(sandbox, req).await?;
    Ok(attach_channel(result, ExoChannel::Respond))
}
