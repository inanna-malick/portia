//! Regrade recorded sessions on their original SQL dialect, then evaluate client-visible evidence.

pub(super) mod human_reviews;
use human_reviews::{HumanReviewReceipt, HumanReviews, ReviewKind};
use super::rubric::{
    finalize_prepared_rubric, prepare_room_rubric, GradingMode, PreparedRubricCheck, RubricRecord,
};
use super::{LineageContinuity, NurseryScenarioBankJson};
use crate::synth_user::DEFAULT_CODEX_LUNA_MODEL;
use crate::worker_pool::run_on_lab_runtime;
use anyhow::{bail, ensure, Context, Result};
use futures::stream::{self, StreamExt, TryStreamExt};
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, execute_statement, FrozenRoom, NurseryDatabaseSweep, NurseryDialect,
    EvidenceTurn, NodeEvalVerdict, NodeSubmission, TraceSteps, OracleFailure,
    PublicRoomEvidence, RoomClock, ScenarioBranchTree,
};
use std::collections::BTreeMap;
use std::path::Path;

const REGRADE_RUBRIC_CONCURRENCY: usize = 8;

pub fn apply_commits(pre: &FrozenRoom, turns: &[EvidenceTurn]) -> Result<FrozenRoom> {
    use portia_sql::{bind_sql_for_dialect, BoundSqlStatement};
    let mut writes = turns
        .iter()
        .filter_map(|turn| turn.action.committed())
        .peekable();
    if writes.peek().is_none() {
        return Ok(pre.clone());
    }
    let post = pre.fork()?;
    let db = post.open()?;
    for turn in writes {
        let sql = portia_sql::session::strip_markdown_code_fence(turn);
        let parsed = bind_sql_for_dialect(sql, db.dialect(), None)?;
        ensure!(
            matches!(parsed, BoundSqlStatement::Write(_)),
            "recorded write must contain a single DML statement"
        );
        execute_statement(&db, sql)?;
    }
    drop(db);
    post.freeze()
}

enum PendingNodeRubric {
    Deterministic(NodeEvalVerdict),
    NeedsRubric {
        prepared: Box<PreparedRubricCheck>,
        old_rubric: Option<RubricRecord>,
        use_official: bool,
        structural_replay: bool,
        human_review: Option<Box<HumanReviewReceipt>>,
    },
}

/// Re-grade every explored node inside `report` against its bank's physical realization and 3-tier
/// [`NodeEvalVerdict`] (`Perfect | Cleared | Failed`) and `sql-human-sim-v4` colleague reaction
/// (`Satisfied | Friction | Misled`), parallelizing cached/live rubric checks in Pass 2.
pub fn regrade_report_with_bank(
    report: super::ProceduralTreeSweepReport,
    bank: &NurseryScenarioBankJson,
) -> Result<super::ProceduralTreeSweepReport> {
    regrade_report(report, bank, None)
}

pub(super) fn projected_report_bank(
    report: &super::ProceduralTreeSweepReport,
    bank: &NurseryScenarioBankJson,
) -> Result<Option<NurseryScenarioBankJson>> {
    if let Some(digest) = &report.source_bank_sha256 {
        ensure!(&bank.content_identity()?.bank_content_sha256 == digest, "report source bank SHA-256 differs from the supplied bank");
        let surface = report.bank_identity.as_ref().and_then(|id| id.bank_surface).context("derived report lacks its issued language and flavor")?;
        Ok(Some(super::twinned_bank::project_loaded_surface(bank, surface)?
            .context("source bank already has the reported surface")?))
    } else { Ok(None) }
}

pub(crate) fn regrade_report(
    mut report: super::ProceduralTreeSweepReport,
    bank: &NurseryScenarioBankJson,
    human_reviews_path: Option<&Path>,
) -> Result<super::ProceduralTreeSweepReport> {
    ensure!(
        report.schema_version == super::ReportSchemaVersion::V3,
        "archived v2 reports are read-only and cannot be regraded with a v3 bank"
    );
    ensure!(
        report.channel == bank.channel,
        "report channel `{}` does not match scenario bank channel `{}`",
        report.channel.cli_slug(),
        bank.channel.cli_slug()
    );
    ensure!(report.bank_identity.is_some(), "archived report has no bank binding and is read-only");
    let projected = projected_report_bank(&report, bank)?;
    let bank = projected.as_ref().unwrap_or(bank);
    let identity = bank.content_identity()?;
    identity.verify_report(&report, bank)?;
    ensure!(
        bank.partition != portia_nursery::WorldPartition::CalibrationTrain,
        "calibration bank cannot regrade an evaluation report"
    );
    let mut human_reviews = human_reviews_path
        .map(|path| HumanReviews::load(path, &identity.bank_content_sha256, report.dialect))
        .transpose()?.unwrap_or_default();
    // SQLite review archives predate the realization field. Their existing bank digest
    // already binds the exact SQLite program and must continue to identify those reviews.
    let review_bank_sha256 = match report.dialect {
        NurseryDialect::Sqlite => &identity.bank_content_sha256,
        NurseryDialect::Postgres => report.realization_sha256.as_ref().context("missing PostgreSQL realization")?,
    };
    let tree_by_id: BTreeMap<&str, &ScenarioBranchTree> =
        bank.trees.iter().map(|t| (t.tree_id.as_str(), t)).collect();
    let pkt_by_key: BTreeMap<(String, usize), super::ForensicFailurePacket> = report
        .retained_failures
        .iter()
        .cloned()
        .map(|p| ((p.tree_id.clone(), p.node_id), p))
        .collect();

    let judge_ungraded = human_reviews_path.is_none() && std::env::var_os("PORTIA_JUDGE_UNGRADED")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if !report.self_check && judge_ungraded {
        super::rubric::preflight_verify_official_sweep_judge(false, false)?;
    }

    // Pass 1 reconstructs each physical parent and the client-visible evidence on that room.
    let sweep = NurseryDatabaseSweep::start(report.dialect)?;
    let mut pending_items: Vec<((usize, usize), PendingNodeRubric)> = Vec::new();
    let mut scored_counts = Vec::with_capacity(report.episodes.len());
    for (ep_idx, ep) in report.episodes.iter_mut().enumerate() {
        scored_counts.push(ep.nodes.len());
        ep.nodes.append(&mut ep.lineage_setup);
        let Some(&tree) = tree_by_id.get(ep.tree_id.as_str()) else {
            bail!(
                "tree_id `{}` in report not found in scenario bank",
                ep.tree_id
            );
        };
        let selected = tree.for_dialect(report.dialect)?;
        let tree = &selected;
        let mut snapshots = BTreeMap::<usize, FrozenRoom>::new();
        let rescue_tree = ep.nodes.iter().any(|r| r.lineage == super::LineageContinuity::CheckpointRescued).then(|| {
            // The checkpoint driver ran against the issued surface. Runtime rewriting can
            // legitimately change these public requests on top of a sealed source bank.
            let mut material = tree.clone();
            for recorded in &ep.nodes {
                material.nodes[recorded.node_id].user_prompt.clone_from(&recorded.user_prompt);
            }
            material
        });
        let mut public_histories = BTreeMap::<usize, Vec<PublicRoomEvidence>>::new();
        let mut order: Vec<usize> = (0..ep.nodes.len()).collect();
        order.sort_by_key(|&i| ep.nodes[i].depth);

        for rec_pos in order {
            let rec = &mut ep.nodes[rec_pos];
            let Some(node) = tree.nodes.iter().find(|n| n.node_id() == rec.node_id) else {
                bail!("node_id {} not found in tree `{}`", rec.node_id, ep.tree_id);
            };
            let existing_pkt = pkt_by_key.get(&(ep.tree_id.clone(), rec.node_id));
            rec.difficulty_tier = node.difficulty_tier(&tree.world);
            let coordinate = || format!("tree {} node {}", tree.tree_id, node.node_id());
            let ev_turns: Vec<EvidenceTurn> = rec.turns.iter().map(super::CompactNodeTranscriptTurn::evidence).collect();
            let parent = node.parent_node_id();
            let rescue = rec.lineage == super::LineageContinuity::CheckpointRescued;

            if !rescue {
                match parent {
                    Some(id) => {
                        let history = public_histories.get(&id).with_context(|| format!("{} lacks evidence for parent {id}", coordinate()))?;
                        ensure!(rec.inherited_history == *history, "{} inherited evidence differs from its recorded parent chain", coordinate());
                    }
                    None => ensure!(rec.inherited_history.is_empty(), "{} root reports inherited evidence", coordinate()),
                }
            }
            let mut child_history = rec.inherited_history.clone();
            child_history.push(PublicRoomEvidence { request: rec.user_prompt.clone(), turns: ev_turns.clone() });
            public_histories.insert(rec.node_id, child_history);
            let cold = super::node_runner::changes_session_access(tree, node);
            let pre = match parent.filter(|_| !rescue && !cold) {
                Some(id) => {
                    let inherited = snapshots.get(&id).cloned().with_context(|| {
                        format!("{} lacks inherited room snapshot from {id}", coordinate())
                    })?;
                    let clock = match rec.trigger_clock {
                        Some(clock) => clock,
                        None => RoomClock::for_turn(node.node_id())?,
                    };
                    super::node_runner::apply_node_events(&inherited, node, clock).with_context(coordinate)?
                }
                None if rescue && node.depth() > 0 => {
                    let canonical = super::node_runner::synthesize_checkpoint_lineage_with_style_on(
                        rescue_tree.as_ref().context("missing checkpoint source")?, node.node_id(),
                        &portia_core::relay::BankResolutionPolicy::default(),
                        rec.wire_style.unwrap_or_default(), &sweep,
                    ).with_context(coordinate)?;
                    ensure!(rec.inherited_history == canonical.inherited_history,
                        "{} inherited evidence differs from its registered rescue checkpoint", coordinate());
                    canonical.physical.context("rescued lineage has no physical checkpoint")?
                }
                None => super::node_runner::prepare_node_prestate(&sweep, &tree.world, node)
                    .with_context(coordinate)?,
            };
            if let Some(clock) = rec.trigger_clock {
                ensure!(pre.clock() == clock, "{} replay did not restore the recorded trigger clock", coordinate());
            }
            let post = apply_commits(&pre, &ev_turns).with_context(coordinate)?;

            let mut visible_node = node.clone();
            visible_node.user_prompt.clone_from(&rec.user_prompt);
            let reviews = super::node_runner::review::review_asks(tree, &visible_node, &rec.inherited_history,
                &ev_turns, &pre, rec.canonical_intent.as_deref(), &rec.spec_reviews, judge_ungraded, Some(review_bank_sha256.as_str()), true)?;
            rec.spec_reviews = reviews;
            for review in rec.spec_reviews.iter_mut().filter(|r| r.basis.before_reply()
                && r.grading_decision() == super::spec_defect::SpecDefectDecision::NeedsReview) {
                review.human_review = human_reviews.take(ReviewKind::Ask, &tree.tree_id, node.node_id(), &review.evidence_digest);
            }
            let raw_verdict = evaluate_node_submission_with_reviewed_asks(
                &tree.world,
                &visible_node,
                NodeSubmission::TurnTrace {
                    inherited_history: &rec.inherited_history,
                    steps: TraceSteps::Recorded(&ev_turns),
                    pre_state: Some(&pre),
                    post_state: Some(&post),
                },
                &tree.ancestors_of(node.node_id())?, &super::node_runner::review::reviewed_replies(&rec.spec_reviews),
            );
            let data_verdict = if let NodeEvalVerdict::Failed {
                failure: OracleFailure::Aborted(reason),
            } = &rec.verdict
            {
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::Aborted(reason.clone()),
                }
            } else if let Some(abort) = existing_pkt.and_then(|p| p.abort_diagnostic.as_ref()) {
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::Aborted(abort.message.clone()),
                }
            } else {
                raw_verdict
            };

            let pending = match prepare_room_rubric(
                data_verdict.clone(),
                &tree.world,
                &visible_node,
                &ev_turns,
                (&pre, &post),
                &rec.inherited_history,
            )? {
                None => PendingNodeRubric::Deterministic(data_verdict),
                Some(prepared) => {
                    let expected_record =
                        RubricRecord::for_session(DEFAULT_CODEX_LUNA_MODEL, &prepared.session)?;
                    let has_matching_v4 = rec.prose_rubric.as_ref().is_some_and(|r| {
                        r.matches(&expected_record) && r.reaction.is_some()
                    });
                    let human_review = if prepared.independent_bound_review && !prepared.structural.is_misled() {
                        human_reviews.take(ReviewKind::BoundedAnswer, &tree.tree_id, node.node_id(), &expected_record.evidence_digest)
                    } else { None };
                    let structural_replay = !judge_ungraded && rec.prose_rubric.as_ref()
                        .is_some_and(|r| r.replay_structurally(prepared.independent_bound_review));
                    PendingNodeRubric::NeedsRubric {
                        human_review,
                        structural_replay,
                        prepared: Box::new(prepared),
                        old_rubric: rec.prose_rubric.clone(),
                        use_official: !report.self_check && judge_ungraded && !has_matching_v4,
                    }
                }
            };
            snapshots.insert(rec.node_id, post);
            pending_items.push(((ep_idx, rec_pos), pending));
        }
    }

    human_reviews.finish()?;

    // Pass 2: Concurrent rubric evaluation across disk cache / `BoundedSemaphore(3)` `codex exec`.
    let self_check = report.self_check;
    let resolved: Vec<((usize, usize), NodeEvalVerdict, Option<RubricRecord>)> =
        run_on_lab_runtime(async move {
            stream::iter(pending_items)
                .map(|(coord, item)| async move {
                    match item {
                        PendingNodeRubric::Deterministic(v) => Ok((coord, v, None)),
                        PendingNodeRubric::NeedsRubric {
                            prepared,
                            old_rubric,
                            use_official,
                            structural_replay,
                            human_review,
                        } => {
                            let (v, rec) = tokio::task::spawn_blocking(move || {
                                let mode = if let Some(review) = human_review.as_deref() {
                                    GradingMode::Human(review)
                                } else if self_check || structural_replay {
                                    GradingMode::Structural
                                } else if use_official {
                                    GradingMode::Official
                                } else {
                                    GradingMode::Offline(old_rubric.as_ref())
                                };
                                finalize_prepared_rubric(*prepared, mode)
                                    .map(super::RubricGradeOutcome::into_verdict_and_record)
                            })
                            .await
                            .context("parallel regrade rubric task panicked")??;
                            Ok::<_, anyhow::Error>((coord, v, rec))
                        }
                    }
                })
                .buffered(REGRADE_RUBRIC_CONCURRENCY)
                .try_collect()
                .await
        })?;

    for ((ep_idx, rec_pos), verdict, rubric_rec) in resolved {
        let rec = &mut report.episodes[ep_idx].nodes[rec_pos];
        rec.verdict = super::node_runner::review::apply_reviews(verdict, &rec.spec_reviews);
        rec.prose_rubric = rubric_rec;
    }

    // Pass 3: Recompute lineage continuity, dual scoreboard buckets, structural scores, & failures.
    let mut structural_scores = super::StructuralScores::default();
    let mut buckets = super::StratifiedBucketAccumulator::default();
    let mut new_failures = Vec::new();

    for (ep, scored_count) in report.episodes.iter_mut().zip(scored_counts) {
        let tree = tree_by_id[ep.tree_id.as_str()];
        // Keep physical checkpoint entries from the recording. A later ruling changes
        // score eligibility without changing the parent database or wire replay.
        let child_continuity: BTreeMap<_, _> = ep.nodes.iter().map(|rec| {
            let entry = if rec.spec_reviews.iter().any(super::spec_defect::SpecDefectReview::rejected_deferred_ask) {
                LineageContinuity::ConditionalAfterRejectedAsk
            } else if !rec.completed_with_usable_poststate.unwrap_or_else(|| rec.verdict.is_pass()) {
                LineageContinuity::BrokenAncestor
            } else if !rec.verdict.is_pass() {
                LineageContinuity::ConditionalAfterAncestorVerdict
            } else if rec.lineage == LineageContinuity::CheckpointRescued {
                LineageContinuity::LiveAfterAncestorRescue
            } else {
                LineageContinuity::Unbroken
            };
            (rec.node_id, entry)
        }).collect();
        let mut ep_passed = 0usize;
        let mut ep_happy = 0usize;
        for (index, rec) in ep.nodes.iter_mut().enumerate() {
            rec.schema_archetype = None;
            if let NodeEvalVerdict::Failed { failure } = &rec.verdict {
                if let Some(mut pkt) = pkt_by_key.get(&(ep.tree_id.clone(), rec.node_id)).cloned() {
                    pkt.failure = failure.clone();
                    new_failures.push(pkt);
                }
            }
            if rec.lineage != LineageContinuity::CheckpointRescued {
                rec.lineage = tree.ancestors_of(rec.node_id)?.iter().rev().map(|ancestor| {
                    child_continuity.get(&ancestor.node_id()).copied().unwrap_or(LineageContinuity::BrokenAncestor)
                }).find(|entry| !entry.unbroken()).unwrap_or(LineageContinuity::Unbroken);
            }

            if index < scored_count {
                ep_passed += usize::from(rec.verdict.is_pass());
                ep_happy += usize::from(rec.is_colleague_satisfied());
                buckets.record(rec);
            }
        }

        ep.lineage_setup = ep.nodes.split_off(scored_count);
        structural_scores.record(tree, &ep.nodes);
        ep.passed_nodes = ep_passed;
        ep.colleague_satisfied_nodes = ep_happy;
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
    report.by_difficulty_tier = buckets.difficulty_buckets();
    report.overall = buckets.overall;
    report.by_act = buckets.by_act;
    report.by_act_flavor = buckets.by_act_flavor;
    report.by_archetype.clear();
    report.by_schema_trait = buckets.by_schema_trait;
    report.by_task_kind = buckets.by_task_kind;
    report.by_language = buckets.by_language;
    report.by_depth = buckets.by_depth;
    report.by_lineage = buckets.by_lineage;
    report.retained_failures = new_failures;

    let happy_summary_label = if report.self_check {
        "Reference responses accepted %"
    } else if report.channel.is_subagent() {
        "Fully Happy Parent Agent %"
    } else {
        "Fully Happy Colleague %"
    };
    eprintln!("[regrade] summary: {}",
        report.overall.summary(happy_summary_label, report.structural_scores.as_ref()));

    Ok(report)
}

#[cfg(test)]
mod tests;
