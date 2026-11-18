//! Procedural `CalibrationTrain` counterfactual scenario-tree harvester driving
//! [`super::harvester::OnPolicyOracleHarvester`] directly from [`portia_nursery::procedural_sql`].

use super::harvester::{
    execute_verified_driver_step, validate_alternating_chatml_roles, validate_terminal_prose,
    OnPolicyOracleHarvester,
};
use crate::nursery_cmd::scenario_tree::{rewrite_scenario_branch_tree, SharedRewriteTransport};
use anyhow::{bail, ensure, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_calibration_corpus_for_band, build_calibration_corpus_v2, ReferenceTurnStep,
    ScenarioBranchNode, ScenarioBranchTree, StepDriverEffect, StepHarvestRole, WorldPartition,
};
use portia_runtime::format_lotl_user_prompt_envelope;
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver};
use std::sync::Arc;

/// Canonical procedural calibration shard (`1` entire `ScenarioBranchTree` in exact `0..node_count`
/// order so sibling `SHOW TABLES -> DESCRIBE` prefixes share KV cache slots on the same worker
/// with zero `--jobs 1` vs `--jobs N` `bf16` chunk drift).
#[derive(Clone)]
pub(in crate::nursery_cmd) struct ProceduralHarvestWorkUnit {
    pub(in crate::nursery_cmd) tree: Arc<ScenarioBranchTree>,
    pub(in crate::nursery_cmd) node_ids: Vec<usize>,
}

pub(in crate::nursery_cmd) fn build_procedural_work_units(
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    load_bank_trees: Option<&[ScenarioBranchTree]>,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
) -> Result<(Vec<ProceduralHarvestWorkUnit>, usize, usize)> {
    let trees: Vec<ScenarioBranchTree> = if let Some(bank_trees) = load_bank_trees {
        ensure!(
            !bank_trees.is_empty() && bank_trees.len() <= super::MAX_ORACLE_TRAIN_EPISODES,
            "loaded calibration bank must have 1..={} trees (got {})",
            super::MAX_ORACLE_TRAIN_EPISODES,
            bank_trees.len()
        );
        for t in bank_trees {
            ensure!(
                t.world.spec.partition == WorldPartition::CalibrationTrain,
                "oracle_capture requires WorldPartition::CalibrationTrain trees, got {:?} on {}",
                t.world.spec.partition,
                t.tree_id
            );
        }
        bank_trees.to_vec()
    } else {
        let visibility = blind_schema.then_some(portia_nursery::procedural_sql::SchemaVisibility::BlindDomainConcepts);
        let base_trees = match scale_band {
            None => build_calibration_corpus_v2(episodes.max(1), seed, visibility),
            Some(band) => build_calibration_corpus_for_band(Some(band), episodes.max(1), seed, visibility),
        };
        let mut out = Vec::with_capacity(base_trees.len());
        for base_tree in base_trees {
            let tree = if let Some(rw) = rewriter {
                rewrite_scenario_branch_tree(&base_tree, None, rw, luna_concurrency)?.0
            } else {
                base_tree
            };
            out.push(tree);
        }
        out
    };

    let train_episodes = trees.len();
    let mut total_nodes = 0usize;
    let mut units = Vec::with_capacity(train_episodes);
    for tree in trees {
        let node_count = tree.nodes.len();
        total_nodes += node_count;
        units.push(ProceduralHarvestWorkUnit {
            tree: Arc::new(tree),
            node_ids: (0..node_count).collect(),
        });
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
    let obs = driver.execute_turn(mode, bad_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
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
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(portia_core::SessionInterruptReply::VetoWrite));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorVeto failed on LiveSqlSessionDriver: {obs:?}");
            }
            let obs_wire = format_observation_wire_chunk(&obs)?.as_ref().to_string();
            Ok(format!("{turn_wire}{obs_wire}"))
        }
        StepDriverEffect::InterceptOperatorRevise { operator_note } => {
            let reply = portia_core::SessionInterruptReply::ReviseWrite { operator_note: operator_note.clone() };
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
    driver.set_read_only(node.is_read_only())?;
    wire.push_str(&format_lotl_user_prompt_envelope(&node.user_prompt));

    for step in &node.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "ancestor node {} step {:?} illegal on driver (legal={legal:?})",
                node.node_id(),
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
    harvester.active_trajectory_id = tree.episode_index as u32;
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
    let target_nid = target.node_id();
    driver.set_read_only(target.is_read_only())?;
    wire.push_str(&format_lotl_user_prompt_envelope(&target.user_prompt));

    for step in &target.reference_steps {
        let legal = driver.legal_modes()?;
        if !legal.as_slice().contains(&step.mode) {
            bail!(
                "calibration tree {} node {target_nid} ({}) step {:?} illegal (legal={legal:?}) on {:?}",
                tree.tree_id,
                target.task_kind.slug(),
                step.mode,
                step.payload
            );
        }
        match &step.harvest_role {
            StepHarvestRole::Harvest(rule) => {
                if rule.expected_mode() != step.mode {
                    bail!(
                        "rule {rule} expected mode {:?}, got {:?} on node {target_nid}",
                        rule.expected_mode(),
                        step.mode,
                    );
                }
                let (turn_wire, _) = harvester
                    .capture_rule_turn(&wire, *rule, &step.payload)
                    .with_context(|| {
                        format!(
                            "capture_rule_turn failed on {} node {target_nid} ({rule})",
                            tree.tree_id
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
