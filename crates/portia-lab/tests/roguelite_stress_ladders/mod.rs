//! Shared `portia_runtime::EpisodeMachine` turn-sequence helper and submodules for
//! `live_gpu_roguelite_stress_limits` (`<= 350` LOC).

pub mod ladder_6_torture;
pub mod ladder_6_torture_f_to_h;
pub mod ladder_7_frontier;
pub mod ladders_1_to_5;

use anyhow::Result;
use portia_runtime::{
    AskChitchatPolicy, EpisodeConfig, EpisodeMachine, EpisodeYield, SessionEvent,
    SessionResetPolicy, SessionSummaryReceipt, StdioQwenWorkerClient,
};
use portia_sql::session::{DriverObservation, LiveSqlSessionDriver};

pub fn run_live_sql_wave<F>(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_session: bool,
    events_out: &mut Vec<SessionEvent<DriverObservation>>,
    mut ask_reply_fn: F,
) -> Result<SessionSummaryReceipt>
where
    F: FnMut(&str) -> Result<String>,
{
    let config = EpisodeConfig {
        max_turns,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        base_ui_turn_index: 0,
        reset_policy: if reset_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        ..EpisodeConfig::default()
    };
    let mut machine = EpisodeMachine::new(user_prompt, config);
    loop {
        match machine.poll_step(driver, worker) {
            Ok(EpisodeYield::AwaitingAsk { ask_payload, .. }) => {
                let reply = match ask_reply_fn(&ask_payload) {
                    Ok(r) => r,
                    Err(err) => {
                        let e = machine.abort_suspended_ask_with(driver, err, |_| {});
                        events_out.extend_from_slice(machine.events());
                        return Err(e);
                    }
                };
                if let Err(err) = machine.resume_ask_reply(driver, worker, &reply) {
                    events_out.extend_from_slice(machine.events());
                    return Err(err);
                }
            }
            Ok(EpisodeYield::Finished { receipt }) => {
                events_out.extend_from_slice(machine.events());
                return Ok(*receipt);
            }
            Err(err) => {
                events_out.extend_from_slice(machine.events());
                return Err(err);
            }
        }
    }
}
