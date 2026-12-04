//! Verify the paired portfolio before rewriting; verify both results before publishing either.

use super::bank_io::{rewrite_trees_into_bank, verify_scenario_bank_sqlite_h0_with_worlds};
use super::{NurseryScenarioBankJson, ScenarioPromptSurface, SharedRewriteTransport};
use anyhow::{ensure, Result};
use portia_nursery::procedural_sql::NurseryDialect;
use portia_nursery::{InteractionChannel, ScenarioBranchTree};
use std::path::Path;

/// Compare every authored causal property except the public clarification spellings
/// replaced by the language/channel overlay. Witness rows, SQL and required replies
/// to be grounded remain part of equality.
fn same_twin_scenario(
    left: &portia_nursery::procedural_sql::CausalTurn,
    right: &portia_nursery::procedural_sql::CausalTurn,
) -> bool {
    fn semantic(
        mut turn: portia_nursery::procedural_sql::CausalTurn,
    ) -> portia_nursery::procedural_sql::CausalTurn {
        if let Some(question) = &mut turn.clarification_question {
            question.clear();
        }
        if let Some(grounding) = turn.ask_grounding.as_mut() {
            grounding.accepted_questions.clear();
            grounding.otherwise_reply = None;
            if let Some(conflict) = &mut grounding.known_conflict {
                for label in &mut conflict.role_labels {
                    label.clear();
                }
                conflict.accepted_questions.clear();
            }
        }
        turn
    }
    semantic(left.clone()) == semantic(right.clone())
}

fn verify_twins(
    human: &[ScenarioBranchTree],
    ipc: &[ScenarioBranchTree],
    channel: InteractionChannel,
) -> Result<()> {
    ensure!(
        human.len() == ipc.len(),
        "twinned portfolios differ in tree count"
    );
    for (tree, twin) in human.iter().zip(ipc) {
        ensure!(
            tree.channel == InteractionChannel::HumanColleague
                && twin.channel == channel
                && tree.world == twin.world
                && tree.tree_id == twin.tree_id
                && tree.episode_index == twin.episode_index
                && tree.nodes.len() == twin.nodes.len(),
            "mismatched twinned tree {}",
            tree.tree_id
        );
        for (node, peer) in tree.nodes.iter().zip(&twin.nodes) {
            // Re-render the same consent action and reference effects in the peer's
            // locale. This checks the actual public directive and refusal, including
            // IDs, quantities and timing, while retaining exact SQL/witness equality.
            let project = |channel, language| -> Result<_> {
                let mut projected = node.clone();
                portia_nursery::procedural_sql::prompts::apply_operational_node_overlay(
                    &tree.world, &mut projected, channel, language, Default::default(),
                ).map_err(|err| anyhow::anyhow!("mismatched twin in tree {}: {err}", tree.tree_id))?;
                Ok(projected)
            };
            // Date-choice controls name the canonical role in the actor's language.
            // Authenticate both stored intents against that locale's same physical control.
            let source = project(tree.channel, node.language())?;
            let translated = project(channel, peer.language())?;
            ensure!(
                node.coord == peer.coord
                    && same_twin_scenario(&node.scenario, &peer.scenario)
                    && node.task_kind == peer.task_kind
                    && source.authored_task_spec() == node.authored_task_spec()
                    && translated.authored_task_spec() == peer.authored_task_spec()
                    && node.oracle == peer.oracle
                            && node.transition == peer.transition
                            && translated.reference_steps == peer.reference_steps
                            && translated.operator_policy == peer.operator_policy
                            && translated.ask_reply == peer.ask_reply
                            && translated.prompt_contract == peer.prompt_contract
                    && node.difficulty_tier(&tree.world) == peer.difficulty_tier(&twin.world),
                "mismatched twin in tree {} at node {}",
                tree.tree_id,
                node.node_id()
            );
        }
    }
    Ok(())
}

fn render_bank(
    mut bank: NurseryScenarioBankJson,
    surface: Option<ScenarioPromptSurface>,
    rewriter: Option<&SharedRewriteTransport>,
    concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let transfer = bank.trees.iter().any(|t| t.world.operational().transfer_dataset().is_some());
    if transfer {
        ensure!(surface.is_none_or(|s| s == ScenarioPromptSurface::default()),
            "external transfer uses its frozen English commissioning surface");
        // Explicitly selecting the fixed surface must reproduce the same bank digest.
    }
    if let Some(surface) = surface.filter(|_| !transfer) {
        for tree in &mut bank.trees {
            let language = surface.tree_language(tree)?;
            portia_nursery::procedural_sql::prompts::apply_operational_prompt_overlay(
                tree,
                bank.channel,
                language,
                surface.flavor,
            )?;
        }
        bank.surface = Some(surface);
        bank.rewriter_model = None;
        bank.canonical_intents_by_tree.clear();
    }
    if rewriter.is_some() && bank.rewriter_model.is_none() {
        let saved_surface = bank.surface;
        bank = rewrite_trees_into_bank(
            bank.partition,
            bank.channel,
            bank.seed,
            bank.trees,
            rewriter,
            concurrency,
        )?;
        bank.surface = saved_surface;
    }
    if bank.rewriter_model.is_none() { super::bank_io::apply_bank_personas(&mut bank.trees)?; }
    Ok(bank)
}

/// A loaded language/flavor override must produce the same issued bank during offline
/// regrade. Live rewrites of its requests are recorded separately by the room runner.
pub(crate) fn project_loaded_surface(
    source: &NurseryScenarioBankJson,
    surface: ScenarioPromptSurface,
) -> Result<Option<NurseryScenarioBankJson>> {
    if source.surface == Some(surface) {
        return Ok(None);
    }
    if source.surface.is_none() && surface.flavor == Default::default() {
        let mut matches = true;
        for tree in &source.trees {
            let language = surface.tree_language(tree)?;
            matches &= tree.nodes.iter().all(|node| node.language() == language);
        }
        if matches { return Ok(None); }
    }
    let mut issued = source.clone();
    issued.luna_seal = None;
    issued.selected_prompt_surface = None;
    render_bank(issued, Some(surface), None, 1).map(Some)
}

/// Materialize every requested arm from one source, validate the entire group,
/// then publish each destination atomically. All arms share the world witness checks.
pub(crate) fn finish_eval_bank(
    bank: NurseryScenarioBankJson,
    surface: Option<ScenarioPromptSurface>,
    primary: Option<(&Path, NurseryDialect)>,
    ipc: Option<(Vec<ScenarioBranchTree>, &Path)>,
    surface_twin: Option<&Path>,
    rewriter: Option<&SharedRewriteTransport>,
    concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let mut twins = Vec::new();
    if let Some((trees, path)) = ipc {
        verify_twins(&bank.trees, &trees, InteractionChannel::SubagentIpc)?;
        let peer = rewrite_trees_into_bank(
            bank.partition,
            InteractionChannel::SubagentIpc,
            bank.seed,
            trees,
            rewriter,
            concurrency,
        )?;
        twins.push((peer, path));
    }
    if let Some(path) = surface_twin {
        let peer = render_bank(bank.clone(), surface, rewriter, concurrency)?;
        twins.push((peer, path));
    }
    let bank = render_bank(
        bank,
        // The requested overlay belongs to the peer when saving a surface twin.
        // Asking for that peer must preserve the exact standalone primary bank.
        surface.filter(|_| surface_twin.is_none()),
        rewriter,
        concurrency,
    )?;
    for (peer, _) in &twins {
        verify_twins(&bank.trees, &peer.trees, peer.channel)?;
    }
    if let Some((path, dialect)) = primary {
        let mut checked = std::collections::BTreeSet::new();
        let documents = std::iter::once((&bank, path))
            .chain(twins.iter().map(|(b, p)| (b, *p)))
            .map(|(b, p)| {
                verify_scenario_bank_sqlite_h0_with_worlds(b, &mut checked)?;
                if dialect == NurseryDialect::Postgres {
                    let report = super::run_procedural_nursery_tree_sweep(&super::ProceduralTreeRunConfig {
                        dialect, channel: b.channel, loaded_bank: Some(b.clone()), self_check: true,
                        ..Default::default()
                    })?;
                    ensure!(report.episodes.iter().all(|episode| episode.nodes.iter().all(|node| node.verdict.is_perfect())),
                        "PostgreSQL reference verification failed: {:?}", report.retained_failures.first());
                }
                Ok((b.published_document()?, p))
            })
            .collect::<Result<Vec<_>>>()?;
        for (document, path) in documents {
            crate::write_json_atomic_persist(path, &document)?;
        }
    }
    Ok(bank)
}

#[cfg(any(test, feature = "test-support"))]
pub fn save_twinned_eval_banks(
    (human, ipc): (Vec<ScenarioBranchTree>, Vec<ScenarioBranchTree>),
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    concurrency: usize,
    human_path: &Path,
    ipc_path: &Path,
) -> Result<NurseryScenarioBankJson> {
    let source = rewrite_trees_into_bank(
        portia_nursery::WorldPartition::HeldOutEval,
        InteractionChannel::HumanColleague,
        seed,
        human,
        None,
        concurrency,
    )?;
    finish_eval_bank(
        source,
        None,
        Some((human_path, NurseryDialect::Sqlite)),
        Some((ipc, ipc_path)),
        None,
        rewriter,
        concurrency,
    )
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn development_cli_publishes_paired_surfaces_and_replays_one_complete_world() {
        use crate::nursery_cmd::{
            load_scenario_bank_json, NurseryActFilter, ProceduralTreeSweepReport,
        };
        use crate::{execute_lab_command, LabCli};
        use clap::Parser;
        use portia_nursery::procedural_sql::{
            NodeEvalVerdict, OperationalWorldPurpose, ScenarioLanguage,
        };

        let tmp = tempfile::tempdir().unwrap();
        let primary = tmp.path().join("english.json");
        let french = tmp.path().join("french.json");
        let ipc = tmp.path().join("ipc.json");
        let report_file = tmp.path().join("report.json");
        let run = |args: &[&str]| {
            let cli = LabCli::try_parse_from(
                ["portia-lab", "nursery"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .unwrap();
            execute_lab_command(cli.command)
        };
        run(&[
            "--act",
            "development",
            "--seed",
            "7",
            "--bank-only",
            "--language",
            "fr",
            "--flavor",
            "shift-handoff",
            "--save-bank-json",
            primary.to_str().unwrap(),
            "--save-surface-twin-json",
            french.to_str().unwrap(),
            "--save-subagent-twin-json",
            ipc.to_str().unwrap(),
        ])
        .unwrap();
        let clean = load_scenario_bank_json(&primary).unwrap();
        let variant = load_scenario_bank_json(&french).unwrap();
        let subagent = load_scenario_bank_json(&ipc).unwrap();
        assert_eq!(clean.trees.len(), 4);
        let standalone = tmp.path().join("standalone.json");
        run(&[
            "--act", "development", "--seed", "7", "--bank-only",
            "--save-bank-json", standalone.to_str().unwrap(),
        ]).unwrap();
        assert_eq!(std::fs::read(&primary).unwrap(), std::fs::read(standalone).unwrap());
        assert_eq!(clean.surface, None);
        assert_eq!(variant.surface.unwrap().tree_language(&variant.trees[0]).unwrap(), ScenarioLanguage::French);
        assert_eq!(subagent.channel, InteractionChannel::SubagentIpc);
        let identity = clean.content_identity().unwrap();
        let localized = variant.content_identity().unwrap();
        assert_eq!(identity.bank_inventory, localized.bank_inventory);
        assert_ne!(identity.bank_content_sha256, localized.bank_content_sha256);
        assert_eq!(
            identity.bank_inventory,
            subagent.content_identity().unwrap().bank_inventory
        );
        assert!(variant.trees.iter().all(|tree| tree.nodes.len() == 3
            && tree
                .nodes
                .iter()
                .all(|n| n.session.actor.language == ScenarioLanguage::French)));
        let selected = &variant.trees[0];
        assert!(NurseryActFilter::Development.matches_tree(selected));
        assert!([
            NurseryActFilter::ThreeAct,
            NurseryActFilter::Early,
            NurseryActFilter::Main,
            NurseryActFilter::XHard,
            NurseryActFilter::Controls
        ]
        .into_iter()
        .all(|act| !act.matches_tree(selected)));
        let episode = selected.episode_index.to_string();
        run(&[
            "--load-bank-json",
            french.to_str().unwrap(),
            "--only-episode",
            &episode,
            "--self-check",
            "--out-json",
            report_file.to_str().unwrap(),
        ])
        .unwrap();
        let report: ProceduralTreeSweepReport =
            serde_json::from_slice(&std::fs::read(&report_file).unwrap()).unwrap();
        assert_eq!(report.bank_identity.as_ref(), Some(&localized));
        assert!(report.source_bank_sha256.is_none());
        let derived_file = tmp.path().join("derived.json");
        run(&[
            "--load-bank-json", primary.to_str().unwrap(), "--language", "fr", "--flavor", "shift-handoff",
            "--only-episode", &episode, "--self-check", "--out-json", derived_file.to_str().unwrap(),
        ]).unwrap();
        let derived: ProceduralTreeSweepReport = serde_json::from_slice(&std::fs::read(derived_file).unwrap()).unwrap();
        assert_eq!(derived.source_bank_sha256.as_ref(), Some(&identity.bank_content_sha256));
        assert_eq!(derived.bank_identity, report.bank_identity);
        assert_eq!(derived.realization_sha256, report.realization_sha256);
        let replay = crate::nursery_cmd::regrade_report_with_bank(derived.clone(), &clean).unwrap();
        assert_eq!(replay.overall, derived.overall);
        assert!(crate::nursery_cmd::regrade_report_with_bank(derived.clone(), &variant).unwrap_err()
            .to_string().contains("source bank SHA-256"));
        let mut wrong_program = derived;
        wrong_program.realization_sha256 = Some("0".repeat(64));
        assert!(crate::nursery_cmd::regrade_report_with_bank(wrong_program, &clean).unwrap_err()
            .to_string().contains("physical realization"));
        let fresh_report = tmp.path().join("fresh.json");
        run(&[
            "--act",
            "development",
            "--seed",
            "7",
            "--language",
            "fr",
            "--flavor",
            "shift-handoff",
            "--only-episode",
            &episode,
            "--self-check",
            "--out-json",
            fresh_report.to_str().unwrap(),
        ])
        .unwrap();
        let fresh: ProceduralTreeSweepReport =
            serde_json::from_slice(&std::fs::read(fresh_report).unwrap()).unwrap();
        assert_eq!(fresh.total_episodes, 1);
        assert_eq!(fresh.bank_identity.as_ref(), Some(&localized));
        let restored = super::super::regrade_report_with_bank(fresh.clone(), &variant).unwrap();
        assert_eq!(restored.structural_scores, fresh.structural_scores);
        let mut forged = fresh;
        let history = &mut forged.episodes[0].nodes[1].inherited_history;
        history[0].request.push_str(" fabricated");
        let err = super::super::regrade_report_with_bank(forged, &variant).unwrap_err();
        assert!(format!("{err:#}").contains("inherited evidence differs from its recorded parent chain"));


        let scores = report
            .structural_scores
            .as_ref()
            .unwrap()
            .operational
            .as_ref()
            .unwrap();
        assert!(scores.standard.is_none() && scores.controls.is_empty());
        let dev = scores.development.as_ref().unwrap();
        assert_eq!(
            (dev.total.rooms.passed, dev.total.rooms.fully_observed),
            (3, 3)
        );
        assert_eq!(
            (
                dev.total.unbroken_worlds.passed,
                dev.total.unbroken_worlds.fully_observed
            ),
            (1, 1)
        );
        assert!(report
            .render_markdown_appendix()
            .contains("| Development | All | 3 / 3 (100.0%) | 3 / 3 | 1 / 1 (100.0%) | 1 / 1 | 0 |"));
        use super::super::scoreboard::ArcFirstBreak;
        let seed = selected.world.seed();
        let arc = &dev.by_world_seed[&seed].first_break_by_arc[&selected.tree_id];
        assert_eq!(arc.get(&2), Some(&ArcFirstBreak::PerfectThroughLeaf));
        let mut gap = super::super::StructuralScores::default();
        gap.record(selected, &report.episodes[0].nodes[1..]);
        let gap = gap.operational.unwrap().development.unwrap();
        assert_eq!(gap.by_world_seed[&seed].first_break_by_arc[&selected.tree_id][&2],
            ArcFirstBreak::MissingRoom { node_id: 0, depth: 0 });
        let mut pending = report.episodes[0].nodes.clone();
        pending[1].verdict = NodeEvalVerdict::NeedsReview;
        let mut partial = super::super::StructuralScores::default();
        partial.record(selected, &pending);
        let partial = partial.operational.unwrap().development.unwrap();
        assert_eq!(partial.by_world_seed[&seed].first_break_by_arc[&selected.tree_id][&2],
            ArcFirstBreak::Observed { node_id: 1, depth: 1, verdict: NodeEvalVerdict::NeedsReview,
                lineage: super::super::LineageContinuity::Unbroken });
        assert_eq!(
            (
                partial.total.rooms.passed,
                partial.total.rooms.fully_observed,
                partial.total.needs_review
            ),
            (2, 2, 1)
        );
        assert_eq!(
            (
                partial.total.unbroken_worlds.fully_observed,
                partial.total.unbroken_worlds.available
            ),
            (0, 1)
        );
        let arms = portia_nursery::procedural_sql::calibration_corpus(None, 1, 99, None);
        use portia_nursery::procedural_sql::{
            DbProjectionOp::Dispatch,
            DispatchFrontier::{IngestLagging, ShiftComplete},
        };
        let projections: Vec<_> = arms.iter()
            .map(|arm| arm.world.causal_state().projection)
            .collect();
        assert_eq!(projections.len(), 3);
        for expected in [
            Dispatch { frontier: IngestLagging, observed_miss: true },
            Dispatch { frontier: IngestLagging, observed_miss: false },
            Dispatch { frontier: ShiftComplete, observed_miss: false },
        ] {
            assert!(projections.contains(&expected));
        }
        let mut clustered = super::super::StructuralScores::default();
        for arm in &arms {
            assert_eq!(
                arm.world.operational().purpose,
                OperationalWorldPurpose::Calibration
            );
            // These synthetic outcomes isolate denominator accounting from the physical CLI sweep above.
            let receipts: Vec<_> = arm
                .nodes
                .iter()
                .map(|node| {
                    let mut receipt = report.episodes[0].nodes[0].clone();
                    receipt.tree_id.clone_from(&arm.tree_id);
                    receipt.episode_index = arm.episode_index;
                    receipt.node_id = node.node_id();
                    receipt.parent_node_id = node.parent_node_id();
                    receipt.depth = node.depth();
                    receipt
                })
                .collect();
            clustered.record(arm, &receipts);
        }
        let clustered = clustered.operational.unwrap().calibration.unwrap();
        assert_eq!(
            (
                clustered.total.rooms.fully_observed,
                clustered.total.unbroken_worlds.fully_observed,
                clustered.by_world_seed.len()
            ),
            (arms.iter().map(|arm| arm.nodes.len()).sum(), 1, 1)
        );
    }

    #[test]
    fn twin_publication_rejects_different_causal_contracts_before_replacing_files() {
        use portia_nursery::procedural_sql::{
            ArcTemplate, BranchTreeConfig, CausalTurn, ResolutionLocus, StoryBeat,
        };
        let mut tree = BranchTreeConfig {
            max_total_nodes: 1,
            ..Default::default()
        }
        .materialize();
        let twin = tree.project_subagent_twin().unwrap();
        tree.nodes[0].scenario = CausalTurn::new(
            ArcTemplate::DispatchWatermark,
            StoryBeat::Opening,
            ResolutionLocus::DbSettled,
        );
        let dir = tempfile::tempdir().unwrap();
        let human_path = dir.path().join("human.json");
        let ipc_path = dir.path().join("ipc.json");
        for path in [&human_path, &ipc_path] {
            std::fs::write(path, "previous bank").unwrap();
        }
        let err = save_twinned_eval_banks(
            (vec![tree], vec![twin]),
            42,
            None,
            1,
            &human_path,
            &ipc_path,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mismatched twin"));
        for path in [&human_path, &ipc_path] {
            assert_eq!(std::fs::read_to_string(path).unwrap(), "previous bank");
        }
    }

    #[test]
    fn standard_surface_balances_complete_arcs_and_checks_every_refusal() -> Result<()> {
        use std::collections::{BTreeMap, BTreeSet};
        use portia_nursery::procedural_sql::{build_three_act_eval_portfolio, ScenarioLanguage};
        let source = build_three_act_eval_portfolio(crate::nursery_cmd::DEFAULT_NURSERY_TREE_SEED, None);
        let mut translated = source.clone();
        let surface = ScenarioPromptSurface::parse("multilingual", Default::default())?;
        let mut families: BTreeMap<_, BTreeMap<_, usize>> = BTreeMap::new();
        let mut totals = BTreeMap::new();
        let mut refusals = Vec::new();
        for (index, (en, peer)) in source.iter().zip(&mut translated).enumerate() {
            let language = surface.tree_language(peer)?;
            let family = peer.world.operational().story_arc();
            *families.entry(family).or_default().entry(language).or_default() += 1;
            *totals.entry(language).or_insert(0) += 1;
            portia_nursery::procedural_sql::prompts::apply_operational_prompt_overlay(
                peer, InteractionChannel::HumanColleague, language, surface.flavor)?;
            assert_eq!(peer.nodes.len(), 3);
            assert!(peer.nodes.iter().all(|n| n.language() == language));
            for (turn, (a, b)) in en.nodes.iter().zip(&peer.nodes).enumerate() {
                for (step, (x, y)) in a.reference_steps.iter().zip(&b.reference_steps).enumerate() {
                    if x.mode == portia_core::Mode::Abstain {
                        assert_ne!(x.payload, y.payload);
                        refusals.push((index, turn, step));
                    }
                }
            }
        }
        let locales: BTreeSet<_> = ScenarioLanguage::ALL[1..].iter().copied().collect();
        assert_eq!(families.len(), 6);
        assert_eq!(totals.keys().copied().collect::<BTreeSet<_>>(), locales);
        assert!(totals.values().all(|n| (10..=11).contains(n)));
        for counts in families.values() {
            assert_eq!(counts.keys().copied().collect::<BTreeSet<_>>(), locales);
            assert!(counts.values().all(|n| (1..=2).contains(n)));
        }
        assert_eq!(refusals.len(), 17);
        verify_twins(&source, &translated, InteractionChannel::HumanColleague)?;
        let index = source.iter().position(|t| t.nodes[1].scenario.resolution
            == portia_nursery::procedural_sql::ResolutionLocus::HumanIntentChoice).unwrap();
        let original = &source[index];
        let localized = &translated[index];
        assert_ne!(original.nodes[1].authored_task_spec(), localized.nodes[1].authored_task_spec());
        for arm in 0..2 {
            let mut pair = [original.clone(), localized.clone()];
            pair[arm].nodes[1].canonical_spec = Some("Only the entry date is wanted.".into());
            assert!(verify_twins(&pair[..1], &pair[1..], InteractionChannel::HumanColleague).is_err());
        }
        let (tree, turn, step) = refusals[0];
        translated[tree].nodes[turn].reference_steps[step].payload.push_str(" altered");
        assert!(verify_twins(&source, &translated, InteractionChannel::HumanColleague).is_err());
        Ok(())
    }
}
