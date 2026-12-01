//! Admit measured CalibrationTrain turns on the exact physical SQLite and worker prefix.
mod replay;
mod warrant;

use super::{OnPolicyOracleHarvester, ProceduralHarvestWorkUnit};
use crate::nursery_cmd::scenario_tree::{
    self, ProceduralTreeSweepReport, RecordedSqlSource, ReportSchemaVersion, ScenarioNodeReceipt,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::{cartridge_compile::gpu_fit::RolloutRowSource, lowering::CaptureBankSpan};
use portia_core::{CartridgeBank, Mode, WireBankKey};
use portia_nursery::procedural_sql::{
    EvidenceTurn, ObservedTurnStep, PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree,
    WorldPartition,
};
use portia_runtime::EpisodeWireSpan;
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql_types::EpistemicRuleTag as Rule;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

pub(in crate::nursery_cmd::oracle_capture) type Rows =
    BTreeMap<usize, (RolloutRowSource, Vec<CaptureBankSpan>)>;

struct Parent {
    db: PathBuf,
    probes: Vec<String>,
    ledger: portia_sql::SessionDbWriteLedger,
    spans: Vec<EpisodeWireSpan>,
    history: Vec<PublicRoomEvidence>,
}

pub(in crate::nursery_cmd::oracle_capture) fn collect(
    harvester: &mut OnPolicyOracleHarvester<'_>,
    setup: &super::super::HarvestGeometrySetup,
    units: &[ProceduralHarvestWorkUnit],
    report_path: &Path,
    bank_sha256: &str,
    report_sha256: &str,
) -> Result<Rows> {
    let bytes = std::fs::read(report_path)?;
    let sha = format!("{:x}", Sha256::digest(&bytes));
    ensure!(sha == report_sha256, "rollout report changed after capture registration");
    let report: ProceduralTreeSweepReport = serde_json::from_slice(&bytes)?;
    let identity = report
        .bank_identity
        .context("rollout report lacks sealed bank identity")?;
    ensure!(
        report.schema_version == ReportSchemaVersion::V3
            && !report.self_check
            && identity.bank_partition == WorldPartition::CalibrationTrain
            && identity.bank_content_sha256 == bank_sha256
            && report.total_episodes == report.episodes.len(),
        "rollout requires measured on-policy report on the supplied CalibrationTrain bank"
    );
    let installed = portia_arch::wire::deployment::InstalledSubstrate::read(&setup.checkpoint_dir)?;
    let worker = harvester
        .worker
        .as_ref()
        .context("rollout import requires original worker")?;
    let source = RecordedSqlSource::measure(&worker.provenance, &installed)?;
    let mut rows = Rows::new();
    let mut seen = BTreeSet::new();
    for ep in report.episodes {
        ensure!(seen.insert(ep.tree_id.clone()), "repeated rollout tree");
        let unit = units
            .iter()
            .find(|u| u.tree.tree_id == ep.tree_id)
            .context("rollout tree absent from capture bank")?;
        let tree = &unit.tree;
        ensure!(
            tree.world.partition() == WorldPartition::CalibrationTrain
                && tree.episode_index == ep.episode_index
                && tree.channel == report.channel
                && identity.bank_inventory.contains_key(&tree.tree_id),
            "different recorded physical tree"
        );
        harvester.active_trajectory_id = unit.fold.world_id;
        let dir = tempfile::tempdir()?;
        let mut parents = BTreeMap::<usize, Parent>::new();
        let mut visited = BTreeSet::new();
        let mut rooms = ep.nodes;
        rooms.extend(ep.lineage_setup);
        rooms.sort_by_key(|r| (r.depth, r.node_id));
        for rec in rooms {
            let node = tree
                .nodes
                .get(rec.node_id)
                .context("unknown recorded node")?;
            ensure!(
                visited.insert(rec.node_id)
                    && rec.tree_id == tree.tree_id
                    && rec.episode_index == ep.episode_index
                    && node.node_id() == rec.node_id
                    && node.depth() == rec.depth
                    && node.parent_node_id() == rec.parent_node_id
                    && rec.task_kind == node.task_kind
                    && rec.user_prompt == node.user_prompt,
                "recorded rollout room differs from sealed source"
            );
            let measured = rec
                .rollout
                .as_ref()
                .context("historical transcript lacks measured live rollout spans")?;
            measured.verify(&rec, &source, bank_sha256)?;
            // Rescue roots and paths descending from a rescue did not inherit a completely measured on-policy prefix.
            if !rec.lineage.unbroken() {
                continue;
            }
            let parent = node
                .parent_node_id()
                .map(|p| {
                    parents
                        .get(&p)
                        .context("unbroken rollout has no measured parent")
                })
                .transpose()?;
            let child = process_room(
                harvester,
                &setup.tokenizer.harness,
                tree,
                node,
                &rec,
                parent,
                dir.path(),
                &sha,
                bank_sha256,
                &mut rows,
            )?;
            if rec.completed_with_usable_poststate == Some(true) {
                parents.insert(rec.node_id, child);
            }
        }
    }
    ensure!(
        !rows.is_empty(),
        "no independently warranted rollout forks in measured report"
    );
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn process_room(
    h: &mut OnPolicyOracleHarvester<'_>,
    tokenizer: &lark_bpe_proptest::TokenizerHarness,
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    rec: &ScenarioNodeReceipt,
    parent: Option<&Parent>,
    dir: &Path,
    sha: &str,
    bank_sha: &str,
    rows: &mut Rows,
) -> Result<Parent> {
    let room = rec.rollout.as_ref().context("missing measured room")?;
    let worker = h.worker.as_ref().context("missing rollout worker")?;
    let policy = worker.bank_resolution_policy();
    ensure!(
        rec.wire_style == Some(h.wire_style) && rec.turns_executed == rec.turns.len(),
        "rollout wire style/turn count mismatch"
    );
    let pre = dir.join(format!("pre_{}.sqlite", rec.node_id));
    if let Some(parent) = parent {
        std::fs::copy(&parent.db, &pre)?;
        portia_nursery::procedural_sql::apply_turn_world_events_to_snapshot(&pre, node)?;
    } else {
        portia_nursery::procedural_sql::write_node_pre_state_sqlite_file(&tree.world, node, &pre)?;
    }
    let db = dir.join(format!("post_{}.sqlite", rec.node_id));
    std::fs::copy(&pre, &db)?;
    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(db.clone()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    )?;
    let mut probes = parent.map_or_else(Vec::new, |p| p.probes.clone());
    scenario_tree::node_runner::warm_driver_for_node(&mut driver, node, &probes)?;
    if let Some(p) = parent {
        driver.restore_write_ledger(p.ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    let prior = node
        .parent_node_id()
        .map(|p| tree.nodes[p].session.access_mode);
    driver.set_previous_task_access(prior);
    let mut history = parent.map_or_else(Vec::new, |p| p.history.clone());
    ensure!(
        rec.inherited_history == history,
        "rollout inherited evidence differs from physical ancestry"
    );
    let mut spans = parent.map_or_else(Vec::new, |p| p.spans.clone());
    let offset = spans.len();
    replay::check_span_bytes(&room.spans, tokenizer, &policy)?;
    spans.extend_from_slice(&room.spans);
    let mut idx = offset + replay::verify_entry(&room.spans, node, &driver, &policy, prior)?;
    let mut earlier = Vec::new();
    for (i, t) in rec.turns.iter().enumerate() {
        let ui = node
            .depth()
            .checked_add(i)
            .context("rollout turn index overflow")?;
        let turn = replay::verify_turn(&spans, idx, ui, t, h.wire_style, &policy)?;
        let mode = t.action.mode();
        ensure!(
            driver.legal_modes()?.as_slice().contains(&mode),
            "recorded mode outside historical driver mask"
        );
        if let Some((gate, rule)) =
            warrant::classify(tree, node, &driver, &pre, &history, &earlier, mode)?
        {
            let state = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&driver.database_snapshot()?)?)
            );
            let witness = RolloutRowSource {
                report_sha256: sha.into(),
                bank_sha256: bank_sha.into(),
                transcript_sha256: room.transcript_sha256.clone(),
                pre_action_sqlite_sha256: state,
                tree_id: tree.tree_id.clone(),
                node_id: node.node_id(),
                turn_index: i,
                gate,
                attempted: mode,
                warranted: rule,
            };
            let target = *spans[turn.fork]
                .token_ids
                .first()
                .context("missing observed mode token")?;
            let layers = std::iter::once(h.target_layer)
                .chain(h.aux_layer)
                .collect::<Vec<_>>();
            let (measured, tape) = replay::measure(
                h.worker.as_deref_mut().context("missing worker")?,
                &spans[..turn.fork],
                &layers,
            )?;
            let row = h.push_captured_state(
                &measured,
                WireBankKey(CartridgeBank::OrientTrunk),
                target,
                "rollout router",
            )?;
            h.groups.entry(rule).or_default().push(row);
            ensure!(
                rows.insert(row, (witness, tape)).is_none(),
                "duplicate rollout activation row"
            );
        }
        replay::execute(&mut driver, t, &turn.payload, ui, turn.observation)?;
        if i + 1 < rec.turns.len() {
            ensure!(
                turn.observation.is_some(),
                "next historical turn never consumed the reported observation"
            );
        }
        if let ObservedTurnStep::Probe { sql } = &t.action {
            probes.push(sql.clone());
        }
        earlier.push(EvidenceTurn::from_recorded(
            t.action.clone(),
            &t.observation,
        ));
        idx = turn.next;
    }
    // An interrupted final turn may leave a raw suffix. It cannot enter another room's training prefix.
    if rec.completed_with_usable_poststate == Some(true) {
        ensure!(
            idx == spans.len(),
            "unexpected bytes after completed rollout"
        );
    }
    history.push(PublicRoomEvidence {
        request: node.user_prompt.clone(),
        turns: earlier,
    });
    Ok(Parent {
        db,
        probes,
        ledger: driver.write_ledger().clone(),
        spans,
        history,
    })
}

#[cfg(test)]
mod tests;
