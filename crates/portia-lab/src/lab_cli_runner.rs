//! Execution runner for `portia-lab nursery` (`oracle`, `deterministic`, `luna`, `openai`).

use crate::nursery_cmd::{
    build_oracle_nursery_policy_for_coordinate, run_live_openai_generator_sweep,
    run_live_sql_beam_tree_sweep, run_live_synth_user_generator_sweep, run_nursery_batch_sweep,
    BranchingBeamConfig, LiveGeneratorSweepConfig, NurserySynthMode, DEFAULT_CODEX_LUNA_MODEL,
};
use crate::synth_user::{
    AutoOpenAiTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv,
};
use anyhow::Result;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_runtime::{resolve_default_cartridge_label_for_model, spawn_configured_worker};
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nursery_mode(
    sweep_cfg: &LiveGeneratorSweepConfig,
    coords: &[portia_nursery::nursery_scenario::ScenarioCoordinate],
    beam_cfg: BranchingBeamConfig,
    use_sql_beam: bool,
    dynamic_schemas: bool,
    model: &str,
    cartridge: Option<&Path>,
    worker_cmd: Option<&str>,
    launch_options: &WorkerLaunchOptions,
) -> Result<String> {
    match sweep_cfg.synth_mode {
        NurserySynthMode::Oracle => {
            let (_receipts, summary) = run_nursery_batch_sweep(coords, |coord| {
                build_oracle_nursery_policy_for_coordinate(*coord)
            })?;
            summary.to_json_pretty()
        }
        NurserySynthMode::Deterministic => {
            let cart_label = resolve_default_cartridge_label_for_model(model, cartridge);
            let mut worker = spawn_configured_worker(
                model,
                cartridge,
                worker_cmd,
                &cart_label,
                false,
                launch_options,
            )?;
            let mut det_user = DeterministicStewardUserEnv::new();
            if use_sql_beam {
                run_live_sql_beam_tree_sweep(
                    coords,
                    &mut det_user,
                    &mut worker,
                    beam_cfg,
                    |_ep_idx, _coord, _env| Ok(None),
                )?
                .to_json_pretty()
            } else {
                run_live_synth_user_generator_sweep(
                    coords,
                    &mut det_user,
                    &mut worker,
                    sweep_cfg.max_turns,
                    sweep_cfg.followup_waves,
                )?
                .to_json_pretty()
            }
        }
        NurserySynthMode::Luna => {
            let transport =
                CodexExecChatTransport::from_luna_env(sweep_cfg.openai_model.as_deref());
            let model_label = transport
                .model_override()
                .unwrap_or(DEFAULT_CODEX_LUNA_MODEL)
                .to_string();
            let mut luna_user = OpenAiChatSynthUserEnv::new(transport, model_label);
            let cart_label = resolve_default_cartridge_label_for_model(model, cartridge);
            let mut worker = spawn_configured_worker(
                model,
                cartridge,
                worker_cmd,
                &cart_label,
                false,
                launch_options,
            )?;
            run_live_sql_beam_tree_sweep(
                coords,
                &mut luna_user,
                &mut worker,
                beam_cfg,
                |ep_idx, coord, env| {
                    if dynamic_schemas {
                        let hint = format!(
                            "{} multi-table operational SQLite ledger #{}",
                            coord.domain_skin.slug(),
                            ep_idx + 1
                        );
                        Ok(Some(env.synthesize_dynamic_sqlite_scenario(Some(&hint), 3)?))
                    } else {
                        Ok(None)
                    }
                },
            )?
            .to_json_pretty()
        }
        NurserySynthMode::OpenAi => {
            let transport = AutoOpenAiTransport::from_env(sweep_cfg.openai_model.as_deref())?;
            let model_label = transport.effective_model_label().to_string();
            let mut oai_user = OpenAiChatSynthUserEnv::new(transport, model_label);
            let cart_label = resolve_default_cartridge_label_for_model(model, cartridge);
            let mut worker = spawn_configured_worker(
                model,
                cartridge,
                worker_cmd,
                &cart_label,
                false,
                launch_options,
            )?;
            if use_sql_beam {
                run_live_sql_beam_tree_sweep(
                    coords,
                    &mut oai_user,
                    &mut worker,
                    beam_cfg,
                    |ep_idx, coord, env| {
                        if dynamic_schemas {
                            let hint = format!(
                                "{} multi-table operational SQLite ledger #{}",
                                coord.domain_skin.slug(),
                                ep_idx + 1
                            );
                            Ok(Some(env.synthesize_dynamic_sqlite_scenario(Some(&hint), 3)?))
                        } else {
                            Ok(None)
                        }
                    },
                )?
                .to_json_pretty()
            } else {
                run_live_openai_generator_sweep(
                    coords,
                    &mut oai_user,
                    &mut worker,
                    sweep_cfg.max_turns,
                    sweep_cfg.followup_waves,
                    sweep_cfg.run_coroner,
                )?
                .to_json_pretty()
            }
        }
    }
}
