//! Unit and property tests for `synth_user` (`<= 350` LOC per file, pure `portia-lab` crate graph).

pub(super) use super::*;
pub(super) use crate::rust_driver::LiveRustAstDailyDriver;
pub(super) use portia_nursery::nursery_scenario::{
    arb_scenario_coordinate, render_sealed_witness_and_approved_crate_block, HyloCartridgeLevel,
    HyloCartridgePhase, RustHyloPipelineStage, RustTodoHoleSpec,
};
pub(super) use portia_nursery::roguelite_lattice::RogueliteStressVector;
pub(super) use portia_runtime::SessionOutcomeStatus;
pub(super) use portia_sql::session::LiveSqlSessionDriver;
pub(super) use portia_sql::{DbTarget, SqlxMultiDbBackend};
pub(super) use std::collections::VecDeque;

#[derive(Debug, Default)]
pub(super) struct MockRecordingChatTransport {
    pub(super) requests: Vec<ChatCompletionRequest>,
    scripted_replies: VecDeque<Result<String, String>>,
}

impl MockRecordingChatTransport {
    pub(super) fn with_replies(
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
            None => bail!(
                "MockRecordingChatTransport ran out of scripted replies on call #{}",
                self.requests.len()
            ),
        }
    }
}

mod codex_and_luna_tests;
mod rust_ast_episode_tests;
mod sql_and_proptest_tests;
mod transport_and_followup_tests;
