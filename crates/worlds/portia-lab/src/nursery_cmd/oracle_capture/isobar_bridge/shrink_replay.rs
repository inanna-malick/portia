//! Replay checkpoint failures on a disposable harvester. Boundary rows retain their training-world fold.
use portia_sql_types::EpistemicRuleTag;
use super::super::{
    harvester::{
        evidence::{CaptureEntry, ObservationArm, ObservedRouterChoice, ResultSelector, VerifiedPairs, WarrantedSqlPayload},
        OnPolicyOracleHarvester,
    },
    procedural::{harvest_single_procedural_node, ProceduralHarvestWorkUnit},
    HarvestGeometrySetup, OracleCaptureHarvestConfig,
};
use super::physical_size::{measure_reduction, AxisRestorations, SqliteSize};
use super::{same_pen_and_banks, same_span_role, shrink_isobar_pair, verify_observation_fork_with_rules, VerifiedObservationFork};
use anyhow::{ensure, Context, Result};
use portia_core::{domain::ResultRowPresence, Mode};
use portia_nursery::procedural_sql::{
    tree::try_operational_tree, CausalWorldState, OperationalDisturbances, RowShrinkPolicy,
    ScenarioBranchTree, ScenarioTreeValueTree, StoryBeat, WorldPartition,
};
use portia_nursery::InteractionChannel;
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, WorkerTransport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use portia_core::domain::epistemic::{BoundaryGrade, BoundaryShrinkSource, MinimalBoundaryTwin};
use portia_nursery::roguelite_lattice::OperationalShrinkAxis;
use sha2::{Digest, Sha256};
use std::num::NonZeroU16;

#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ShrunkPairWitness {
    seed: u64,
    world_id: u32,
    episode_indices: [usize; 2],
    channel: InteractionChannel,
    original_operational_rows: NonZeroU16,
    original_disturbances: OperationalDisturbances,
    original_physical_rows: [usize; 2],
    original_sizes: [SqliteSize; 2],
    fork: VerifiedObservationFork,
    arms: [ReplayArm; 2],
}

#[derive(Serialize, Deserialize)]
pub(super) struct ReplayArm {
    pub(super) state: CausalWorldState,
    #[serde(flatten)]
    size: SqliteSize,
    restorations: AxisRestorations,
    node_id: usize,
    entry: CaptureEntry,
    beat: StoryBeat,
    target_sql_step: usize,
    pub(super) sql: String,
    pub(super) next_sql_payload: Option<WarrantedSqlPayload>,
    pub(super) rule: EpistemicRuleTag,
    pub(super) warrant: (Mode, Option<ResultRowPresence>),
    original_result_selector: Option<ResultSelector>,
    replayed_result_selector: Option<ResultSelector>,
    original_choice: ObservedRouterChoice,
    replayed_choice: ObservedRouterChoice,
    original_model_mode: Option<Mode>,
    replayed_model_mode: Option<Mode>,
    pub(super) original_failure_reproduced: bool,
    #[serde(skip)]
    layers: portia_core::LayerMap<portia_core::CapturedLayerState>,
    pub(super) history_spans: Vec<EpisodeWireSpan>,
}

/// Measured decision on the same trajectory, teacher warrant and replayed SQLite state.
/// Keep the physical wire digest rather than copying a full KV history into every BFS frontier.
#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct MeasuredDecision {
    rule: EpistemicRuleTag,
    warrant: (Mode, Option<ResultRowPresence>),
    observed: ObservedRouterChoice,
    result_selector: Option<ResultSelector>,
    physical_size: SqliteSize,
    history_sha256: String,
    tool_observations_sha256: String,
    // Row in boundary.{pass,fail}.{activations,residuals}.L for every captured layer L.
    activation_row: usize,
    #[serde(skip)]
    layers: portia_core::LayerMap<portia_core::CapturedLayerState>,
}

pub(in crate::nursery_cmd) type SqlBoundaryTwin =
    MinimalBoundaryTwin<CausalWorldState, OperationalShrinkAxis, MeasuredDecision>;

impl ReplayArm {
    fn decision_grade(self) -> Result<BoundaryGrade<MeasuredDecision>> {
        let agreement = match &self.replayed_result_selector {
            Some(s) => s.unmasked_top_token_id.map(|observed| observed == s.target_token_id),
            None if self.original_result_selector.is_none() => self.replayed_choice.agrees(self.warrant.0),
            None => None,
        };
        let passed = match agreement {
            Some(true) => true,
            Some(false) if self.original_failure_reproduced => false,
            _ => return Ok(BoundaryGrade::Inapplicable),
        };
        let mut history = Sha256::new();
        let mut observations = Sha256::new();
        for span in &self.history_spans {
            span.hash_consumed_tokens(&mut history).context("boundary history lacks consumed BPE IDs")?;
            if matches!(span.kind, EpisodeSpanKind::ToolObservation { .. }) {
                span.hash_consumed_tokens(&mut observations).context("boundary ToolObs lacks consumed BPE IDs")?;
            }
        }
        let measured = MeasuredDecision {
            rule: self.rule,
            warrant: self.warrant,
            observed: self.replayed_choice,
            result_selector: self.replayed_result_selector,
            physical_size: self.size,
            activation_row: 0, layers: self.layers,
            history_sha256: format!("{:x}", history.finalize()),
            tool_observations_sha256: format!("{:x}", observations.finalize()),
        };
        Ok(if passed { BoundaryGrade::Pass(measured) } else { BoundaryGrade::Fail(measured) })
    }
}

fn span_matches(a: &EpisodeWireSpan, b: &EpisodeWireSpan) -> bool {
    same_span_role(a, b) && a.text == b.text && a.token_ids == b.token_ids
}

fn prompts(tape: &[EpisodeWireSpan]) -> impl Iterator<Item = &EpisodeWireSpan> {
    tape.iter()
        .filter(|span| matches!(span.kind, EpisodeSpanKind::UserPromptSegment { .. } | EpisodeSpanKind::EnvironmentSocket { .. }))
}

pub(super) struct ReboundExpectation<'a> {
    pub(super) tokenizer: &'a lark_bpe_proptest::TokenizerHarness,
    pub(super) sql: &'a str,
    pub(super) next_sql: Option<&'a str>,
    pub(super) prompt_envelopes: Vec<String>,
}

impl<'a> ReboundExpectation<'a> {
    pub(super) fn from_tree(
        tree: &'a ScenarioBranchTree,
        node_id: usize,
        target_sql_step: usize,
        tokenizer: &'a lark_bpe_proptest::TokenizerHarness,
    ) -> Option<Self> {
        let node = tree.nodes.get(node_id)?;
        let step = node.reference_steps.get(target_sql_step)?;
        if !matches!(step.mode, Mode::Read | Mode::Probe) {
            return None;
        }
        let next = node.reference_steps.get(target_sql_step + 1)?;
        let next_sql = (next.mode.route_tag() == portia_core::RouteTag::ToDatabase)
            .then_some(next.payload.as_str());
        let lineage = tree.lineage_to(node_id).ok()?;
        let session_start = lineage.iter().rposition(|n| {
            portia_nursery::procedural_sql::starts_reference_capture_session(tree, n)
        })?;
        let prompt_envelopes = lineage[session_start..]
            .iter()
            .map(|n| portia_runtime::format_user_prompt_envelope(&n.user_prompt))
            .collect();
        Some(Self {
            tokenizer,
            sql: step.payload.as_str(),
            next_sql,
            prompt_envelopes,
        })
    }
}

/// Match the original workload at the original size before searching. At reduced
/// sizes the observations and thinking may change, but the prompt and decision
/// being diagnosed, including the SQL actually submitted (or its rebound twin when
/// shrinking entity names), must stay fixed.
#[cfg(test)]
pub(super) fn retained(original: &ObservationArm, regenerated: &ObservationArm) -> bool {
    retained_with_rebound(original, regenerated, None)
}

pub(super) fn retained_with_rebound(
    original: &ObservationArm,
    regenerated: &ObservationArm,
    rebound: Option<&ReboundExpectation<'_>>,
) -> bool {
    let expected_sql = rebound.map_or(original.sql.as_str(), |r| r.sql);
    let expected_next_sql = match rebound {
        Some(r) => {
            if r.next_sql.is_some() != original.next_sql_payload.is_some() {
                return false;
            }
            r.next_sql
        }
        None => original.next_sql_payload.as_ref().map(|p| p.sql.as_str()),
    };
    if !regenerated.warranted || original.family != regenerated.family
        || original.world_id != regenerated.world_id
        || original.episode_index != regenerated.episode_index
        || original.node_id != regenerated.node_id
        || original.entry != regenerated.entry
        || original.seed != regenerated.seed
        || original.state.projection != regenerated.state.projection
        || (rebound.is_none() && original.state.entity_names != regenerated.state.entity_names)
        || regenerated.sql != expected_sql
        || regenerated.next_sql_payload.as_ref().map(|p| p.sql.as_str()) != expected_next_sql
        || original.rule != regenerated.rule
        || original.result_selector.as_ref().map(|s| (&s.return_prefix_token_ids, s.target_token_id))
            != regenerated.result_selector.as_ref().map(|s| (&s.return_prefix_token_ids, s.target_token_id))
        || original.warrant != regenerated.warrant
    {
        return false;
    }
    if original.state == regenerated.state {
        return original.target_sql_step == regenerated.target_sql_step
            && original.result_selector.as_ref().map(|s| (s.unmasked_top_token_id, s.target_token_id, &s.return_prefix_token_ids)) ==
                regenerated.result_selector.as_ref().map(|s| (s.unmasked_top_token_id, s.target_token_id, &s.return_prefix_token_ids))
            && original.observed_choice == regenerated.observed_choice
            && original.history_spans.len() == regenerated.history_spans.len()
            && original
                .history_spans
                .iter()
                .zip(&regenerated.history_spans)
                .all(|(a, b)| span_matches(a, b));
    }
    // Removing a physically absent table's DESCRIBE shifts later prompts' absolute
    // turn indexes. Preserve every prompt segment, mount, token and byte in order.
    let orig_prompts: Vec<_> = prompts(&original.history_spans).collect();
    let regen_prompts: Vec<_> = prompts(&regenerated.history_spans).collect();
    if orig_prompts.len() != regen_prompts.len() {
        return false;
    }
    let mut user_prompt_idx = 0usize;
    for (a, b) in orig_prompts.into_iter().zip(regen_prompts) {
        if !same_pen_and_banks(a, b) {
            return false;
        }
        match (&a.kind, &b.kind) {
            (
                EpisodeSpanKind::UserPromptSegment { segment: left, turn_index: before },
                EpisodeSpanKind::UserPromptSegment { segment: right, turn_index: after },
            ) if left == right && after <= before => {
                if let Some(r) = rebound {
                    let Some(expected_text) = r.prompt_envelopes.get(user_prompt_idx) else {
                        return false;
                    };
                    user_prompt_idx += 1;
                    if &b.text != expected_text
                        || !super::ids_decode_to_recorded_bytes(b, r.tokenizer)
                    {
                        return false;
                    }
                } else if a.text != b.text || a.token_ids != b.token_ids {
                    return false;
                }
            }
            (
                EpisodeSpanKind::EnvironmentSocket { .. },
                EpisodeSpanKind::EnvironmentSocket { .. },
            ) if a.kind == b.kind => {
                if a.text != b.text || a.token_ids != b.token_ids {
                    return false;
                }
            }
            _ => return false,
        }
    }
    rebound.is_none_or(|r| user_prompt_idx == r.prompt_envelopes.len())
}

fn model_failure(arm: &ObservationArm) -> bool {
    if let Some(selector) = &arm.result_selector {
        selector.unmasked_top_token_id.is_some_and(|choice| choice != selector.target_token_id)
    } else {
        arm.observed_choice.agrees(arm.warrant.0) == Some(false)
    }
}

pub(super) fn same_model_failure(original: &ObservationArm, replayed: &ObservationArm) -> bool {
    model_failure(original)
        && match (&original.result_selector, &replayed.result_selector) {
            (Some(a), Some(b)) => (a.unmasked_top_token_id, a.target_token_id, &a.return_prefix_token_ids) ==
                (b.unmasked_top_token_id, b.target_token_id, &b.return_prefix_token_ids),
            (None, None) => original.observed_choice == replayed.observed_choice,
            _ => false,
        }
        && original.rule == replayed.rule
        && original.warrant == replayed.warrant
}

pub(super) struct ReplayWorker<'a> {
    pub(super) worker: &'a mut dyn WorkerTransport,
    pub(super) tokenizer: &'a lark_bpe_proptest::TokenizerHarness,
    pub(super) channel: InteractionChannel,
    pub(super) wire_style: portia_core::QwenTurnWireStyle,
    pub(super) aux_layer: Option<usize>,
    pub(super) resolved_layer: usize,
    pub(super) expected_hidden_dim: usize,
    pub(super) max_plan_tokens: usize,
    pub(super) max_thinking_tokens: Option<usize>,
}

impl ReplayWorker<'_> {
    pub(super) fn replay(
        &mut self,
        source: &ScenarioBranchTree,
        original: &ObservationArm,
        state: CausalWorldState,
        original_size: SqliteSize,
    ) -> Result<Option<ReplayArm>> {
        if !source.world.uses_business_names()
            && state.entity_names != source.world.causal_state().entity_names
        {
            return Ok(None);
        }
        let world = source.world.with_causal_state(state)?;
        let size = SqliteSize::of(&world)?;
        let Some(restorations) = measure_reduction(original.state, state, original_size, size, |restored| {
            let world = source.world.with_causal_state(restored)?;
            SqliteSize::of(&world)
        })? else { return Ok(None); };
        let tree = if state.entity_names != original.state.entity_names {
            let vt = ScenarioTreeValueTree::from_tree(
                source,
                Some(original.node_id),
                RowShrinkPolicy::BinarySearchToFloor {
                    floor: NonZeroU16::MIN,
                },
            )?;
            let Some(rebound) = vt.try_materialize_state(state) else {
                return Ok(None);
            };
            rebound
        } else {
            let tables = world.all_table_names();
            let removed_tables: Vec<_> = source
                .world
                .all_table_names()
                .into_iter()
                .filter(|table| !tables.contains(table))
                .collect();
            let mut tree = try_operational_tree(world, source.channel, source.episode_index)?;
            for displayed in source.lineage_to(original.node_id)? {
                let Some(node) = tree.nodes.get_mut(displayed.node_id()) else {
                    return Ok(None);
                };
                let projected;
                let recorded_steps = if removed_tables.is_empty() {
                    &displayed.reference_steps
                } else {
                    projected = displayed
                        .project_discovery_after_table_removal(&source.world, &removed_tables);
                    &projected
                };
                if !node.retain_displayed_surfaces(displayed, recorded_steps) {
                    return Ok(None);
                }
            }
            tree
        };
        ensure!(
            tree.world.partition() == WorldPartition::CalibrationTrain
                && tree.channel == self.channel
                && tree.episode_index == original.episode_index
                && tree.world.seed() == original.seed
                && *tree.world.causal_state() == state,
            "isobar rebuild changed the requested world or channel"
        );
        let Some(node) = tree.nodes.get(original.node_id) else {
            return Ok(None);
        };
        let Some(source_node) = source.nodes.get(original.node_id) else {
            return Ok(None);
        };
        let story = &node.scenario;
        let Some(fork) = story.observation_fork else { return Ok(None) };
        let Some(source_fork) = source_node.scenario.observation_fork else {
            return Ok(None);
        };
        let Some(source_step) = source_node.reference_steps.get(source_fork.target_sql_step) else {
            return Ok(None);
        };
        if story.arc != state.projection.arc()
            || fork.family != original.family
            || node.reference_steps.get(fork.target_sql_step).is_none_or(|step| {
                if state.entity_names == original.state.entity_names {
                    step.payload != original.sql
                } else {
                    step.mode != source_step.mode
                        || step.mode.route_tag() != portia_core::RouteTag::ToDatabase
                }
            })
        {
            return Ok(None);
        }
        let rebound_expectation = if state.entity_names != original.state.entity_names {
            let Some(exp) = ReboundExpectation::from_tree(
                &tree,
                original.node_id,
                fork.target_sql_step,
                self.tokenizer,
            ) else {
                return Ok(None);
            };
            if exp.next_sql.is_some() != original.next_sql_payload.is_some() {
                return Ok(None);
            }
            Some(exp)
        } else {
            None
        };
        let mut sink = OnPolicyOracleHarvester::new_with_aux_layer(
            self.tokenizer, self.worker,
            self.aux_layer,
            self.resolved_layer,
            self.expected_hidden_dim,
            self.max_plan_tokens,
        )?
        .with_wire_style(self.wire_style)
        .with_max_thinking_tokens(self.max_thinking_tokens);
        sink.reset_world_prefix_cache()?;
        let harvest = tree
            .lineage_to(original.node_id)?
            .into_iter()
            .try_for_each(|ancestor| {
                harvest_single_procedural_node(&mut sink, &tree, ancestor.node_id())
            });
        // Ensure the next arm starts from clean KV slots even on a failed replay.
        sink.reset_world_prefix_cache()?;
        harvest?;
        let mut candidates = sink
            .evidence
            .candidates
            .into_values()
            .flatten()
            .filter(|a| {
                a.node_id == original.node_id && a.target_sql_step == fork.target_sql_step
            });
        let Some(arm) = candidates.next() else {
            return Ok(None);
        };
        ensure!(
            candidates.next().is_none(),
            "ambiguous reproduced capture cursor"
        );
        if !retained_with_rebound(original, &arm, rebound_expectation.as_ref()) {
            return Ok(None);
        }
        let original_failure_reproduced = same_model_failure(original, &arm);
        let row = arm.result_selector.as_ref().map_or(arm.router_row, |s| s.result_payload_row);
        let mut layers = portia_core::LayerMap::new();
        let mut record = |layer, pre: &portia_compiler::CaptureRows, residual: &portia_compiler::CaptureRows| -> Result<()> {
            ensure!(row < pre.len() && row < residual.len(), "missing measured boundary cursor at layer {layer}, row {row}");
            layers.insert(portia_core::LayerIndex(layer), portia_core::CapturedLayerState {
                pre_mlp: pre.row(row)?.to_vec(), residual: Some(residual.row(row)?.to_vec()),
            });
            Ok(())
        };
        record(sink.target_layer, &sink.pre_rows, &sink.res_rows)?;
        // The capture protocol permits a target-only worker. A partially supplied
        // auxiliary matrix has packed row numbers and cannot identify this cursor.
        if let Some(aux) = sink.aux_layer.filter(|l| *l != sink.target_layer && !sink.aux_pre_rows.is_empty()) {
            ensure!(sink.aux_pre_rows.len() == sink.pre_rows.len() && sink.aux_res_rows.len() == sink.res_rows.len(),
                "partially supplied auxiliary boundary layer {aux} has no reliable row alignment");
            record(aux, &sink.aux_pre_rows, &sink.aux_res_rows)?;
        }
        Ok(Some(ReplayArm {
            layers,
            state: arm.state,
            size,
            restorations,
            node_id: arm.node_id,
            entry: arm.entry,
            beat: story.beat,
            target_sql_step: arm.target_sql_step,
            sql: arm.sql,
            next_sql_payload: arm.next_sql_payload,
            rule: arm.rule,
            warrant: arm.warrant,
            original_result_selector: original.result_selector.clone(),
            replayed_result_selector: arm.result_selector,
            original_choice: original.observed_choice,
            replayed_choice: arm.observed_choice,
            original_model_mode: original.model_mode,
            replayed_model_mode: arm.model_mode,
            original_failure_reproduced,
            history_spans: arm.history_spans,
        }))
    }
}

pub(in crate::nursery_cmd) fn shrink_captured_pairs(
    worker: &mut dyn WorkerTransport,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    units: &[ProceduralHarvestWorkUnit],
    candidates: &BTreeMap<String, Vec<ObservationArm>>,
    pairs: &mut VerifiedPairs,
) -> Result<()> {
    if pairs.records.is_empty() {
        return Ok(());
    }
    let tokenizer = &setup.tokenizer.harness;
    let mut driver = ReplayWorker {
        worker,
        tokenizer,
        channel: config.channel,
        wire_style: setup.wire_style,
        aux_layer: setup.aux_layer,
        resolved_layer: setup.resolved_layer,
        expected_hidden_dim: setup.expected_hidden_dim,
        max_plan_tokens: config.max_plan_tokens,
        max_thinking_tokens: config.max_thinking_tokens,
    };
    for pair in &mut pairs.records {
        let arms = candidates
            .get(&pair.family_id)
            .context("verified isobar lost its source family")?;
        let source = |i: usize| {
            arms.iter()
                .find(|a| a.trajectory_id == pair.trajectories[i])
                .context("verified isobar lost its source trajectory")
        };
        let source = [source(0)?, source(1)?];
        if !source
            .iter()
            .any(|a| model_failure(a))
        {
            continue;
        }
        let source_tree = |arm: &ObservationArm| -> Result<&ScenarioBranchTree> {
            let mut matches = units.iter().map(|unit| unit.tree.as_ref()).filter(|tree| {
                tree.episode_index == arm.episode_index
                    && tree.world.seed() == arm.seed
                    && tree.channel == config.channel
                    && tree.world.causal_state() == &arm.state
            });
            let found = matches
                .next()
                .context("verified isobar lost its source tree")?;
            ensure!(
                matches.next().is_none(),
                "verified isobar has ambiguous source trees"
            );
            Ok(found)
        };
        let trees = [source_tree(source[0])?, source_tree(source[1])?];
        let original_sizes = [SqliteSize::of(&trees[0].world)?, SqliteSize::of(&trees[1].world)?];
        let original = source.map(|a| a.state);
        let mut original_beats = None;
        let replay = |states: [CausalWorldState; 2]| -> Result<Option<[ReplayArm; 2]>> {
            let mut one = |i: usize| {
                let arm = source[i];
                driver.replay(trees[i], arm, states[i], original_sizes[i])
            };
            let Some(left) = one(0)? else { return Ok(None) };
            let Some(right) = one(1)? else {
                return Ok(None);
            };
            let beats = [left.beat, right.beat];
            if beats[0] != beats[1] || original_beats.get_or_insert(beats) != &beats {
                return Ok(None);
            }
            Ok(Some([left, right]))
        };
        if let Some(result) = shrink_isobar_pair(
            original,
            replay,
            |[a, b]| {
                if ![a, b].into_iter().all(|arm| super::verify_next_sql_payload(
                    tokenizer, arm.warrant.0, arm.next_sql_payload.as_ref(),
                )) { return None; }
                verify_observation_fork_with_rules(
                    tokenizer,
                    &a.history_spans,
                    &b.history_spans,
                    a.history_spans.len().checked_sub(1)?,
                    [a.warrant, b.warrant],
                    Some([a.rule, b.rule]),
                ).ok()
            },
            |a| a.original_failure_reproduced,
        )? {
            // Search from a physically replayed, minimized failure. If minimizing the paired
            // isobar already repaired this arm, its original failure is the search root.
            for (index, arm) in source.iter().enumerate().filter(|(_, arm)| model_failure(arm)) {
                let start = if result.recordings[index].original_failure_reproduced {
                    result.worlds[index]
                } else {
                    arm.state
                };
                pair.boundaries[index] = trees[index].world.mine_boundary(start, |state| {
                    let Some(replay) = driver.replay(trees[index], arm, *state, original_sizes[index])? else {
                        return Ok(BoundaryGrade::Inapplicable);
                    };
                    replay.decision_grade()
                }, |fail: &MeasuredDecision, pass| fail.physical_size != pass.physical_size && fail.tool_observations_sha256 != pass.tool_observations_sha256)?;
            }
            if result.worlds == original {
                continue;
            }
            pair.shrunk = Some(ShrunkPairWitness {
                seed: source[0].seed,
                world_id: source[0].world_id,
                episode_indices: source.map(|arm| arm.episode_index),
                channel: config.channel,
                original_operational_rows: original[0].operational_rows,
                original_disturbances: original[0].disturbances,
                original_physical_rows: original_sizes.map(|size| size.physical_rows),
                original_sizes,
                fork: result.fork,
                arms: result.recordings,
            });
        }
    }
    Ok(())
}


/// Store only the accepted fail/pass endpoints. Their dedicated matrices stay separate from
/// raw fit and guard rows, and the parent record supplies the world, task and source trajectory.
pub(in crate::nursery_cmd) fn take_boundary_matrices(pairs: &mut VerifiedPairs) -> Result<BTreeMap<String, Vec<Vec<f64>>>> {
    let mut matrices: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    let boundaries = pairs.records.iter_mut().flat_map(|r| r.boundaries.iter_mut().flatten());
    let mut expected_layers = None;
    for (row, twin) in boundaries.enumerate() {
        for (grade, endpoint) in [("pass", &mut twin.pass), ("fail", &mut twin.fail)] {
            let layers: Vec<_> = endpoint.evidence.layers.keys().copied().collect();
            ensure!(expected_layers.get_or_insert_with(|| layers.clone()) == &layers,
                "boundary endpoints have different capture layers at row {row}");
            endpoint.evidence.activation_row = row;
            for (layer, state) in std::mem::take(&mut endpoint.evidence.layers) {
                matrices.entry(format!("boundary.{grade}.activations.{}", layer.0)).or_default().push(state.pre_mlp);
                if let Some(residual) = state.residual {
                    matrices.entry(format!("boundary.{grade}.residuals.{}", layer.0)).or_default().push(residual);
                }
            }
        }
    }
    Ok(matrices)
}
