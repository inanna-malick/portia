//! Process and loopback integration tests for the simulated-user transports.
use anyhow::{bail, Result};
use portia_core::{EpisodeObservation, Mode, SessionInterruptReply};
use portia_lab::synth_user::*;
use portia_runtime::{SessionOutcomeStatus, StdioQwenWorkerClient};
use portia_worlds_extra::rust_ast::rust_driver::LiveRustAstDailyDriver;
use portia_worlds_extra::rust_ast::spec::{
    render_sealed_witness_and_approved_crate_block, CleanroomRustHyloSpec,
    DialogicCodingAffordance, HyloCartridgeLevel, HyloCartridgePhase, RustDomain, RustFixture,
    RustHyloPipelineStage, RustTodoHoleSpec, ScenarioLanguage,
};
use std::collections::VecDeque;
use std::process::Stdio;
use std::time::Duration;

struct MockRecordingChatTransport {
    requests: Vec<ChatCompletionRequest>,
    scripted_replies: VecDeque<Result<String, String>>,
}

impl MockRecordingChatTransport {
    fn with_replies(
        replies: impl IntoIterator<Item = Result<&'static str, &'static str>>,
    ) -> Self {
        Self {
            requests: Vec::new(),
            scripted_replies: replies
                .into_iter()
                .map(|r| r.map(ToOwned::to_owned).map_err(ToOwned::to_owned))
                .collect(),
        }
    }
}

impl ChatCompletionTransport for MockRecordingChatTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
        self.requests.push(req.clone());
        match self.scripted_replies.pop_front() {
            Some(Ok(content)) => Ok(content),
            Some(Err(err)) => bail!("{err}"),
            None => bail!("mock transport ran out of scripted replies"),
        }
    }
}

#[path = "codex_and_luna.rs"]
mod codex_and_luna;
#[path = "rust_ast_episode.rs"]
mod rust_ast_episode;
#[path = "transport_and_followup.rs"]
mod transport_and_followup;
#[path = "sql_and_proptest.rs"]
mod sql_and_proptest;
