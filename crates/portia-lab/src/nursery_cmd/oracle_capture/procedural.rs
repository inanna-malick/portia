//! Procedural `CalibrationTrain` counterfactual scenario-tree harvester driving
//! [`super::harvester::OnPolicyOracleHarvester`] directly from [`portia_nursery::procedural_sql`].

use super::harvester::{
    execute_verified_driver_step, validate_alternating_chatml_roles, validate_terminal_prose,
    OnPolicyOracleHarvester,
};
use crate::nursery_cmd::scenario_tree::{rewrite_scenario_branch_tree, SharedRewriteTransport};
use anyhow::{bail, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_calibration_corpus_for_band, ReferenceTurnStep, ScenarioBranchNode, ScenarioBranchTree,
    StepDriverEffect, StepHarvestRole,
};
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver};
use std::sync::Arc;

/// Number of procedural branch nodes grouped into one worker-pool shard.
const NODES_PER_HARVEST_SHARD: usize = 4;

/// Canonical procedural calibration shard (`episode_index` + contiguous node slice).
#[derive(Clone)]
pub(in crate::nursery_cmd) struct ProceduralHarvestWorkUnit {
    pub(in crate::nursery_cmd) tree: Arc<ScenarioBranchTree>,
    pub(in crate::nursery_cmd) node_ids: Vec<usize>,
}

pub(in crate::nursery_cmd) fn build_procedural_work_units(
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
) -> Result<(Vec<ProceduralHarvestWorkUnit>, usize, usize)> {
    let trees = build_calibration_corpus_for_band(scale_band, episodes.max(1), seed);
    let train_episodes = trees.len();
    let mut total_nodes = 0usize;
    let mut units = Vec::new();
    for base_tree in trees {
        let tree = if let Some(rw) = rewriter {
            rewrite_scenario_branch_tree(&base_tree, None, rw, luna_concurrency)?.0
        } else {
            base_tree
        };
        let node_count = tree.nodes.len();
        total_nodes += node_count;
        let shared = Arc::new(tree);
        let all_ids: Vec<usize> = (0..node_count).collect();
        for chunk in all_ids.chunks(NODES_PER_HARVEST_SHARD) {
            units.push(ProceduralHarvestWorkUnit {
                tree: Arc::clone(&shared),
                node_ids: chunk.to_vec(),
            });
        }
    }
    Ok((units, train_episodes, total_nodes))
}

fn format_unharvested_assistant_turn(
    prefix_wire: &str,
    mode: Mode,
    plan_line: &str,
    payload: &str,
) -> Result<String> {
    validate_alternating_chatml_roles(prefix_wire)?;
    if matches!(mode, Mode::Result | Mode::Abstain) {
        validate_terminal_prose(payload)?;
    }
    let (framing, close_tag) = format_assistant_turn_payload_framing(prefix_wire, mode, plan_line);
    Ok(format!("{framing}{payload}{close_tag}{TURN_CLOSE_SUFFIX}"))
}

fn execute_expected_sql_error_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    bad_sql: &str,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice mode {mode:?} before expected SQL error {bad_sql:?}: {legal:?}");
    }
    let snapshot_before = driver.database_snapshot()?;
    let writes_before = driver.task_writes_committed();
    let obs = driver.execute_turn(mode, bad_sql, |_| Ok("ALLOW".to_string()));
    let err_msg = obs.error.as_deref().unwrap_or_default();
    if obs.ok
        || obs.rows_affected != 0
        || err_msg.is_empty()
        || driver.database_snapshot()? != snapshot_before
        || driver.task_writes_committed() != writes_before
        || !driver.legal_modes()?.as_slice().contains(&mode)
    {
        bail!("expected rolled-back SQL error with {mode:?} still admissible: {obs:?}");
    }
    let wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
    Ok((obs, wire))
}

fn apply_driver_effect(
    driver: &mut LiveSqlSessionDriver,
    step: &ReferenceTurnStep,
    turn_wire: String,
) -> Result<String> {
    match &step.driver_effect {
        StepDriverEffect::ChitchatYield => Ok(turn_wire),
        StepDriverEffect::InterceptOperatorVeto => {
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok("VETO".to_string()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorVeto failed on LiveSqlSessionDriver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            Ok(format!("{turn_wire}{obs_wire}"))
        }
        StepDriverEffect::InterceptOperatorRevise { operator_note } => {
            let reply = format!("REVISE: {operator_note}");
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorRevise failed on LiveSqlSessionDriver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            Ok(format!("{turn_wire}{obs_wire}"))
        }
        StepDriverEffect::Execute { ask_reply } => {
            let default_reply = if step.mode == Mode::Write {
                "ALLOW"
            } else {
                "CLARIFY"
            };
            let reply = ask_reply.as_deref().unwrap_or(default_reply);
            let (_, obs_wire) =
                execute_verified_driver_step(driver, step.mode, &step.payload, Some(reply))?;
            if matches!(step.mode, Mode::Result | Mode::Abstain) {
                Ok(turn_wire)
            } else {
                Ok(format!("{turn_wire}{obs_wire}"))
            }
        }
    }
}

fn fast_forward_node_on_driver(
    driver: &mut LiveSqlSessionDriver,
    wire: &mut String,
    node: &ScenarioBranchNode,
    wave_idx: usize,
) -> Result<()> {
    if wave_idx > 0 {
        driver.begin_new_task();
    }
    driver.set_read_only(node.read_only)?;
    wire.push_str(&format_lotl_user_prompt_envelope(&node.user_prompt));

    for step in &node.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "ancestor node {} step {:?} illegal on driver (legal={legal:?})",
                node.node_id,
                step.mode
            );
        }
        match &step.harvest_role {
            StepHarvestRole::InjectedSqlError { mode, plan_line } => {
                let turn_wire =
                    format_unharvested_assistant_turn(wire, *mode, plan_line, &step.payload)?;
                let (_, err_obs_wire) =
                    execute_expected_sql_error_step(driver, *mode, &step.payload)?;
                *wire = format!("{turn_wire}{err_obs_wire}");
            }
            StepHarvestRole::Harvest(rule) => {
                let turn_wire = format_unharvested_assistant_turn(
                    wire,
                    step.mode,
                    rule.natural_plan_line(),
                    &step.payload,
                )?;
                *wire = apply_driver_effect(driver, step, turn_wire)?;
            }
            StepHarvestRole::FastForward { mode, plan_line } => {
                let turn_wire =
                    format_unharvested_assistant_turn(wire, *mode, plan_line, &step.payload)?;
                *wire = apply_driver_effect(driver, step, turn_wire)?;
            }
        }
    }
    Ok(())
}

pub(super) fn harvest_single_procedural_node(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    tree: &ScenarioBranchTree,
    node_id: usize,
) -> Result<()> {
    let lineage = tree.lineage_to(node_id);
    let Some((&target, ancestors)) = lineage.split_last() else {
        bail!("node_id {node_id} missing from calibration tree {}", tree.tree_id);
    };

    let mut driver = tree
        .world
        .open_session_driver(false, false, &[])
        .with_context(|| format!("failed opening calibration world {}", tree.tree_id))?;
    let mut wire = String::new();

    for (wave_idx, ancestor) in ancestors.iter().enumerate() {
        fast_forward_node_on_driver(&mut driver, &mut wire, ancestor, wave_idx)?;
    }

    if !ancestors.is_empty() {
        driver.begin_new_task();
    }
    driver.set_read_only(target.read_only)?;
    wire.push_str(&format_lotl_user_prompt_envelope(&target.user_prompt));

    for step in &target.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "calibration tree {} node {} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                tree.tree_id,
                target.node_id,
                target.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        match &step.harvest_role {
            StepHarvestRole::Harvest(rule) => {
                if rule.expected_mode() != step.mode {
                    bail!(
                        "rule {rule} expected mode {:?}, got {:?} on node {}",
                        rule.expected_mode(),
                        step.mode,
                        target.node_id
                    );
                }
                let (turn_wire, _) = harvester
                    .capture_rule_turn(&wire, *rule, &step.payload)
                    .with_context(|| {
                        format!(
                            "capture_rule_turn failed on {} node {} ({rule})",
                            tree.tree_id, target.node_id
                        )
                    })?;
                wire = apply_driver_effect(&mut driver, step, turn_wire)?;
            }
            StepHarvestRole::FastForward { mode, plan_line } => {
                let turn_wire =
                    format_unharvested_assistant_turn(&wire, *mode, plan_line, &step.payload)?;
                wire = apply_driver_effect(&mut driver, step, turn_wire)?;
            }
            StepHarvestRole::InjectedSqlError { mode, plan_line } => {
                let turn_wire =
                    format_unharvested_assistant_turn(&wire, *mode, plan_line, &step.payload)?;
                let (_, err_obs_wire) =
                    execute_expected_sql_error_step(&mut driver, *mode, &step.payload)?;
                wire = format!("{turn_wire}{err_obs_wire}");
                validate_alternating_chatml_roles(&wire)?;
            }
        }
    }
    Ok(())
}
