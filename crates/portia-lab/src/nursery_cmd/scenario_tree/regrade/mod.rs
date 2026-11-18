//! Regrade the SQLite states and checkpoints used during the recorded run.
use super::{
    ForensicFailurePacket, NurseryScenarioBankJson, RecordedWriteOutcome, ScenarioNodeReceipt,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    evaluate_node_submission, execute_sqlite_statement, write_node_pre_state_sqlite_file,
    NodeSubmission, ObservedTurnStep, ScenarioBranchTree, WriteApprovalPolicy,
};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn observed_steps(
    receipt: &ScenarioNodeReceipt,
    policy: &WriteApprovalPolicy,
    packet: Option<&ForensicFailurePacket>,
) -> Result<Vec<ObservedTurnStep>> {
    if let Some(packet) = packet {
        return Ok(packet
            .turns
            .iter()
            .map(|t| ObservedTurnStep {
                mode: t.mode,
                payload: t.payload.clone(),
                ok: t.observation_ok,
                operator_vetoed: t.operator_vetoed,
                operator_revised: t.operator_revised,
            })
            .collect());
    }
    let mut revision_seen = false;
    let mut failed_write_seen = false;
    receipt
        .turns
        .iter()
        .map(|t| {
            let outcome = if t.mode == Mode::Write && t.ok {
                Some(match t.write_outcome {
                    Some(recorded) => recorded,
                    None => match policy {
                        WriteApprovalPolicy::Approve => RecordedWriteOutcome::Executed,
                        WriteApprovalPolicy::Veto => RecordedWriteOutcome::Vetoed,
                        WriteApprovalPolicy::Revise { .. } if revision_seen => {
                            RecordedWriteOutcome::Executed
                        }
                        WriteApprovalPolicy::Revise { .. } if !failed_write_seen => {
                            RecordedWriteOutcome::Revised
                        }
                        WriteApprovalPolicy::Revise { .. } => bail!(
                            "legacy receipt lacks confirmation evidence after a rejected write"
                        ),
                    },
                })
            } else {
                None
            };
            failed_write_seen |= t.mode == Mode::Write && !t.ok;
            revision_seen |= outcome == Some(RecordedWriteOutcome::Revised);
            Ok(ObservedTurnStep {
                mode: t.mode,
                payload: t.payload.clone(),
                ok: t.ok,
                operator_vetoed: outcome == Some(RecordedWriteOutcome::Vetoed),
                operator_revised: outcome == Some(RecordedWriteOutcome::Revised),
            })
        })
        .collect()
}

fn apply_commits(pre: &Path, post: PathBuf, steps: &[ObservedTurnStep]) -> Result<PathBuf> {
    use sqlparser::{ast::Statement, dialect::SQLiteDialect, parser::Parser};
    let mut writes = steps
        .iter()
        .filter(|t| t.mode == Mode::Write && t.ok && !t.operator_vetoed && !t.operator_revised)
        .peekable();
    if writes.peek().is_none() {
        return Ok(pre.to_owned());
    }
    std::fs::copy(pre, &post)?;
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(post.clone()))?;
    for turn in writes {
        let sql = portia_sql::session::strip_markdown_code_fence(&turn.payload);
        let parsed = Parser::parse_sql(&SQLiteDialect {}, sql)?;
        ensure!(
            matches!(
                parsed.as_slice(),
                [Statement::Insert(_) | Statement::Update { .. } | Statement::Delete(_)]
            ),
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
        let mut passed_by_nid: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
        let scratch = tempfile::tempdir()?;
        let mut snapshots = BTreeMap::<usize, PathBuf>::new();
        let originally_passed: BTreeMap<_, _> = ep
            .nodes
            .iter()
            .map(|r| (r.node_id, (r.passed, r.unbroken_lineage)))
            .collect();
        let mut ordered: Vec<_> = ep.nodes.iter_mut().collect();
        ordered.sort_by_key(|r| r.depth);
        for rec in ordered {
            let Some(node) = tree.nodes.iter().find(|n| n.node_id() == rec.node_id) else {
                bail!("node_id {} not found in tree `{}`", rec.node_id, ep.tree_id);
            };
            let existing_pkt = pkt_by_key.get(&(ep.tree_id.clone(), rec.node_id));
            let had_abort = existing_pkt.is_some_and(|p| p.abort_diagnostic.is_some());

            let coordinate = || format!("tree {} node {}", tree.tree_id, node.node_id());
            let steps = observed_steps(rec, &node.operator_policy, existing_pkt)
                .with_context(coordinate)?;
            // Keep recovered confirmation evidence if a formerly failing room loses its
            // forensic packet after this regrade.
            if rec.turns.len() == steps.len() {
                for (turn, observed) in rec.turns.iter_mut().zip(&steps) {
                    if observed.mode == Mode::Write && observed.ok {
                        turn.write_outcome = Some(if observed.operator_vetoed {
                            RecordedWriteOutcome::Vetoed
                        } else if observed.operator_revised {
                            RecordedWriteOutcome::Revised
                        } else {
                            RecordedWriteOutcome::Executed
                        });
                    }
                }
            }
            let parent = node.parent_node_id();
            let rescue = match (rec.checkpoint_rescue, parent) {
                (Some(recorded), _) => recorded,
                (None, None) => false,
                (None, Some(id)) => {
                    let (passed, parent_unbroken) =
                        originally_passed.get(&id).with_context(|| {
                            format!("{} lacks historical parent {id}", coordinate())
                        })?;
                    !passed || (*parent_unbroken && !rec.unbroken_lineage)
                }
            };
            rec.checkpoint_rescue = Some(rescue);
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
                    steps,
                    pre_sqlite_path: Some(&pre),
                    post_sqlite_path: Some(&post),
                },
            );
            snapshots.insert(rec.node_id, post);
            let mut reasons = Vec::new();
            if let Some(pkt) = existing_pkt {
                if let Some(ref ab) = pkt.abort_diagnostic {
                    reasons.push(format!("{}: {}", ab.abort_kind, ab.message));
                }
            }
            if let Some(r) = verdict.failure_reason() {
                reasons.push(r.to_string());
            }
            let passed = !had_abort && verdict.is_pass();
            let is_perfect = !had_abort && verdict.is_perfect();
            rec.passed = passed;
            rec.verdict_tier = if had_abort {
                "failed".to_string()
            } else {
                verdict.tier_slug().to_string()
            };
            rec.clearance_notes = if passed {
                verdict.clearance_notes().to_vec()
            } else {
                Vec::new()
            };
            rec.failure_reason = (!reasons.is_empty()).then(|| reasons.join(" | "));
            if !passed {
                if let Some(mut pkt) = existing_pkt.cloned() {
                    pkt.failure_reasons = reasons;
                    new_failures.push(pkt);
                }
            }
            passed_by_nid.insert(rec.node_id, (passed, is_perfect));
        }

        let rescued: std::collections::BTreeSet<_> = ep
            .nodes
            .iter()
            .filter(|r| r.checkpoint_rescue == Some(true))
            .map(|r| r.node_id)
            .collect();
        for rec in &mut ep.nodes {
            let (passed, is_perfect) = passed_by_nid
                .get(&rec.node_id)
                .copied()
                .unwrap_or((rec.passed, false));
            let lineage = tree.lineage_to(rec.node_id);
            let ancestors_passed = lineage[..lineage.len().saturating_sub(1)]
                .iter()
                .all(|anc| passed_by_nid.get(&anc.node_id()).is_some_and(|(ok, _)| *ok));
            let unbroken =
                ancestors_passed && lineage.iter().all(|n| !rescued.contains(&n.node_id()));
            rec.unbroken_lineage = unbroken;

            ep_passed += usize::from(passed);
            overall.record_outcome(passed, is_perfect, unbroken);
            if !rec.act.is_empty() {
                by_act
                    .entry(rec.act.clone())
                    .or_default()
                    .record_outcome(passed, is_perfect, unbroken);
            }
            if !rec.act_flavor.is_empty() {
                by_act_flavor
                    .entry(rec.act_flavor.clone())
                    .or_default()
                    .record_outcome(passed, is_perfect, unbroken);
            }
            if !rec.schema_archetype.is_empty() {
                by_archetype
                    .entry(rec.schema_archetype.clone())
                    .or_default()
                    .record_outcome(passed, is_perfect, unbroken);
            }
            by_schema_trait
                .entry(rec.schema_trait.clone())
                .or_default()
                .record_outcome(passed, is_perfect, unbroken);
            by_task_kind
                .entry(rec.task_kind.clone())
                .or_default()
                .record_outcome(passed, is_perfect, unbroken);
            by_language
                .entry(rec.language.clone())
                .or_default()
                .record_outcome(passed, is_perfect, unbroken);
            by_depth
                .entry(rec.depth)
                .or_default()
                .record_outcome(passed, is_perfect, unbroken);
        }
        structural_scores.record(tree, &ep.nodes);
        ep.passed_nodes = ep_passed;
        ep.failed_nodes = ep.explored_nodes.saturating_sub(ep_passed);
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
