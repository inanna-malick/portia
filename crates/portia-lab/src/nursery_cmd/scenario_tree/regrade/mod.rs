//! Regrade the SQLite states and checkpoints used during the recorded run.
use super::NurseryScenarioBankJson;
use anyhow::{bail, ensure, Context, Result};

use portia_nursery::procedural_sql::{
    evaluate_node_submission, execute_sqlite_statement, write_node_pre_state_sqlite_file,
    NodeSubmission, ObservedTurnStep, PublicRoomEvidence, ScenarioBranchTree,
};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn apply_commits(pre: &Path, post: PathBuf, steps: &[ObservedTurnStep]) -> Result<PathBuf> {
    use portia_sql::{bind_sql_for_dialect, BoundSqlStatement};
    let mut writes = steps
        .iter()
        .filter_map(ObservedTurnStep::committed)
        .peekable();
    if writes.peek().is_none() {
        return Ok(pre.to_owned());
    }
    std::fs::copy(pre, &post)?;
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(post.clone()))?;
    for turn in writes {
        let sql = portia_sql::session::strip_markdown_code_fence(turn);
        let parsed = bind_sql_for_dialect(sql, db.dialect(), None)?;
        ensure!(
            matches!(parsed, BoundSqlStatement::Write(_)),
            "recorded write must contain a single DML statement"
        );
        execute_sqlite_statement(&db, sql)?;
    }
    Ok(post)
}

/// Re-grade every explored node inside `report` against `bank`'s shadow-SQLite 3-tier
/// [`portia_nursery::procedural_sql::NodeEvalVerdict`] (`Perfect | Cleared | Failed`) so historical
/// `Base W_0` and earlier-round JSON receipts compare 100% apples-to-apples.
pub fn regrade_report_with_bank(
    mut report: super::ProceduralTreeSweepReport,
    bank: &NurseryScenarioBankJson,
) -> Result<super::ProceduralTreeSweepReport> {
    ensure!(
        report.schema_version == super::ReportSchemaVersion::V3,
        "archived v2 reports are read-only and cannot be regraded with a v3 bank"
    );
    let tree_by_id: BTreeMap<&str, &ScenarioBranchTree> =
        bank.trees.iter().map(|t| (t.tree_id.as_str(), t)).collect();
    let pkt_by_key: BTreeMap<(String, usize), super::ForensicFailurePacket> = report
        .retained_failures
        .iter()
        .cloned()
        .map(|p| ((p.tree_id.clone(), p.node_id), p))
        .collect();

    let mut structural_scores = super::StructuralScores::default();
    let mut overall = super::BucketStats::default();
    let mut by_act: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_act_flavor: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_archetype: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_schema_trait: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_task_kind: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_language: BTreeMap<String, super::BucketStats> = BTreeMap::new();
    let mut by_depth: BTreeMap<usize, super::BucketStats> = BTreeMap::new();
    let mut new_failures = Vec::new();

    for ep in &mut report.episodes {
        let Some(&tree) = tree_by_id.get(ep.tree_id.as_str()) else {
            bail!(
                "tree_id `{}` in report not found in scenario bank",
                ep.tree_id
            );
        };
        let mut ep_passed = 0usize;
        let mut passed_by_nid = BTreeMap::new();
        let scratch = tempfile::tempdir()?;
        let mut snapshots = BTreeMap::<usize, PathBuf>::new();
        let has_legacy_children = ep.nodes.iter().any(|rec| rec.parent_node_id.is_some()
            && rec.lineage != super::LineageContinuity::CheckpointRescued
            && rec.inherited_history.iter().all(|h| matches!(h, PublicRoomEvidence::LegacyObservation(_))));
        let mut public_histories = BTreeMap::<usize, Vec<PublicRoomEvidence>>::new();
        let mut ordered: Vec<_> = ep.nodes.iter_mut().collect();
        ordered.sort_by_key(|r| r.depth);
        for rec in ordered {
            let Some(node) = tree.nodes.iter().find(|n| n.node_id() == rec.node_id) else {
                bail!("node_id {} not found in tree `{}`", rec.node_id, ep.tree_id);
            };
            let existing_pkt = pkt_by_key.get(&(ep.tree_id.clone(), rec.node_id));

            let coordinate = || format!("tree {} node {}", tree.tree_id, node.node_id());
            let steps: Vec<_> = rec.turns.iter().map(|turn| turn.action.clone()).collect();
            let parent = node.parent_node_id();
            let rescue = rec.lineage == super::LineageContinuity::CheckpointRescued;
            // Healthy v3 parent receipts retain the exact player turns even when older
            // children stored only unpaired tool replies. A rescue has its own public history.
            if has_legacy_children {
                let legacy_history = rec.inherited_history.iter().all(|h| matches!(h, PublicRoomEvidence::LegacyObservation(_)));
                if let Some(history) = parent.filter(|_| !rescue && legacy_history)
                    .and_then(|id| public_histories.get(&id)) {
                    rec.inherited_history.clone_from(history);
                }
                let mut child_history = rec.inherited_history.clone();
                child_history.push(PublicRoomEvidence::Room {
                    request: rec.user_prompt.clone(),
                    turns: rec.turns.iter().map(super::CompactNodeTranscriptTurn::evidence).collect(),
                });
                public_histories.insert(rec.node_id, child_history);
            }
            let pre = match parent.filter(|_| !rescue) {
                Some(id) => snapshots.get(&id).cloned().with_context(|| {
                    format!("{} lacks inherited SQLite snapshot from {id}", coordinate())
                })?,
                None => {
                    let path = scratch
                        .path()
                        .join(format!("{}_pre.sqlite", node.node_id()));
                    write_node_pre_state_sqlite_file(&tree.world, node, &path)
                        .with_context(coordinate)?;
                    path
                }
            };
            let post = apply_commits(
                &pre,
                scratch
                    .path()
                    .join(format!("{}_post.sqlite", node.node_id())),
                &steps,
            )
            .with_context(coordinate)?;
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &rec.inherited_history,
                    steps,
                    pre_sqlite_path: Some(&pre),
                    post_sqlite_path: Some(&post),
                },
            );

            use portia_nursery::procedural_sql::{NodeEvalVerdict, OracleFailure};
            let verdict = match (
                &rec.verdict,
                existing_pkt.and_then(|p| p.abort_diagnostic.as_ref()),
            ) {
                (
                    NodeEvalVerdict::Failed {
                        failure: OracleFailure::Aborted(reason),
                    },
                    _,
                ) => NodeEvalVerdict::Failed {
                    failure: OracleFailure::Aborted(reason.clone()),
                },
                (_, Some(abort)) => NodeEvalVerdict::Failed {
                    failure: OracleFailure::Aborted(abort.message.clone()),
                },
                _ => verdict,
            };
            let mut visible_node = node.clone();
            visible_node.user_prompt = rec.user_prompt.clone();
            let mode = if report.self_check {
                super::rubric::GradingMode::Structural
            } else {
                super::rubric::GradingMode::Offline(rec.prose_rubric.as_ref())
            };
            (rec.verdict, rec.prose_rubric) = super::rubric::grade(
                verdict,
                mode,
                &tree.world,
                &visible_node,
                rec.turns
                    .iter()
                    .map(super::CompactNodeTranscriptTurn::evidence)
                    .collect(),
                (&pre, &post),
                &rec.inherited_history,
            );
            snapshots.insert(rec.node_id, post);
            let passed = rec.verdict.is_pass();
            if let portia_nursery::procedural_sql::NodeEvalVerdict::Failed{failure} = &rec.verdict {
                if let Some(mut pkt) = existing_pkt.cloned() {
                    pkt.failure = failure.clone();
                    new_failures.push(pkt);
                }
            }
            passed_by_nid.insert(rec.node_id, passed);
        }

        let rescued: std::collections::BTreeSet<_> = ep
            .nodes
            .iter()
            .filter(|r| r.lineage == super::LineageContinuity::CheckpointRescued)
            .map(|r| r.node_id)
            .collect();
        for rec in &mut ep.nodes {
            let passed = rec.verdict.is_pass();
            let lineage = tree.lineage_to(rec.node_id);
            let ancestors_passed = lineage[..lineage.len().saturating_sub(1)]
                .iter()
                .all(|anc| passed_by_nid.get(&anc.node_id()) == Some(&true));
            let unbroken =
                ancestors_passed && lineage.iter().all(|n| !rescued.contains(&n.node_id()));
            rec.lineage =
                super::LineageContinuity::from_entry(rescued.contains(&rec.node_id), unbroken);

            ep_passed += usize::from(passed);
            overall.record_verdict(&rec.verdict, rec.lineage);
            {
                by_act
                    .entry(rec.act.top_tier_slug().into())
                    .or_default()
                    .record_verdict(&rec.verdict, rec.lineage);
            }
            {
                by_act_flavor
                    .entry(rec.act.slug().into())
                    .or_default()
                    .record_verdict(&rec.verdict, rec.lineage);
            }
            {
                by_archetype
                    .entry(rec.schema_archetype.slug().into())
                    .or_default()
                    .record_verdict(&rec.verdict, rec.lineage);
            }
            by_schema_trait
                .entry(rec.schema_trait.clone())
                .or_default()
                .record_verdict(&rec.verdict, rec.lineage);
            by_task_kind
                .entry(rec.task_kind.slug())
                .or_default()
                .record_verdict(&rec.verdict, rec.lineage);
            by_language
                .entry(rec.language.iso_code().into())
                .or_default()
                .record_verdict(&rec.verdict, rec.lineage);
            by_depth
                .entry(rec.depth)
                .or_default()
                .record_verdict(&rec.verdict, rec.lineage);
        }
        structural_scores.record(tree, &ep.nodes);
        ep.passed_nodes = ep_passed;
        ep.ungraded_nodes = ep
            .nodes
            .iter()
            .filter(|rec| rec.verdict.is_ungraded())
            .count();
        ep.failed_nodes = ep
            .explored_nodes
            .saturating_sub(ep_passed + ep.ungraded_nodes);
    }

    report.structural_scores = Some(structural_scores);
    report.overall = overall;
    report.by_act = by_act;
    report.by_act_flavor = by_act_flavor;
    report.by_archetype = by_archetype;
    report.by_schema_trait = by_schema_trait;
    report.by_task_kind = by_task_kind;
    report.by_language = by_language;
    report.by_depth = by_depth;
    report.retained_failures = new_failures;
    Ok(report)
}
