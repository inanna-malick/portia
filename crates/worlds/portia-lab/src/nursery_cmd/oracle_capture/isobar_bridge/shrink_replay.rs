//! Opt-in diagnostic replay on a disposable harvester. Its rows are never merged into fit input.
use super::super::{
    harvester::{
        evidence::{CaptureEntry, ObservationArm, VerifiedPairs},
        OnPolicyOracleHarvester,
    },
    procedural::harvest_single_procedural_node,
    HarvestGeometrySetup, OracleCaptureHarvestConfig,
};
use super::{same_span_role, shrink_isobar_pair, verify_observation_fork, VerifiedObservationFork};
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{domain::ResultRowPresence, EpistemicRuleTag, Mode};
use portia_nursery::procedural_sql::{
    CausalWorldState, ScenarioBranchTree, StoryBeat, WorldPartition,
};
use portia_nursery::InteractionChannel;
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, StdioQwenWorkerClient};
use serde::Serialize;
use std::collections::BTreeMap;
use std::num::NonZeroU16;

#[derive(Serialize)]
pub(in crate::nursery_cmd) struct ShrunkPairWitness {
    seed: u64,
    world_id: u32,
    episode_indices: [usize; 2],
    channel: InteractionChannel,
    original_operational_rows: NonZeroU16,
    fork: VerifiedObservationFork,
    arms: [ReplayArm; 2],
}

#[derive(Serialize)]
struct ReplayArm {
    state: CausalWorldState,
    node_id: usize,
    entry: CaptureEntry,
    beat: StoryBeat,
    target_sql_step: usize,
    sql: String,
    rule: EpistemicRuleTag,
    warrant: (Mode, Option<ResultRowPresence>),
    original_model_mode: Option<Mode>,
    replayed_model_mode: Option<Mode>,
    original_failure_reproduced: bool,
    history_spans: Vec<EpisodeWireSpan>,
}

fn span_matches(a: &EpisodeWireSpan, b: &EpisodeWireSpan) -> bool {
    same_span_role(a, b) && a.text == b.text && a.token_ids == b.token_ids
}

fn prompts(tape: &[EpisodeWireSpan]) -> impl Iterator<Item = &EpisodeWireSpan> {
    tape.iter()
        .filter(|span| matches!(span.kind, EpisodeSpanKind::UserPromptSegment { .. }))
}

/// Match the original workload at the original size before searching. At reduced
/// sizes the observations and thinking may change, but the prompt and decision
/// being diagnosed, including the SQL actually submitted, must stay fixed.
pub(super) fn retained(original: &ObservationArm, regenerated: &ObservationArm) -> bool {
    if original.world_id != regenerated.world_id
        || original.episode_index != regenerated.episode_index
        || original.node_id != regenerated.node_id
        || original.entry != regenerated.entry
        || original.seed != regenerated.seed
        || original.state.projection != regenerated.state.projection
        || original.target_sql_step != regenerated.target_sql_step
        || original.sql != regenerated.sql
        || original.rule != regenerated.rule
        || original.warrant != regenerated.warrant
    {
        return false;
    }
    if original.state == regenerated.state {
        return original.model_mode == regenerated.model_mode
            && original.history_spans.len() == regenerated.history_spans.len()
            && original
                .history_spans
                .iter()
                .zip(&regenerated.history_spans)
                .all(|(a, b)| span_matches(a, b));
    }
    prompts(&original.history_spans).count() == prompts(&regenerated.history_spans).count()
        && prompts(&original.history_spans)
            .zip(prompts(&regenerated.history_spans))
            .all(|(a, b)| span_matches(a, b))
}

fn model_failure(mode: Option<Mode>, expected: Mode) -> bool {
    mode.is_some_and(|observed| observed != expected)
}

pub(super) fn same_model_failure(original: &ObservationArm, replayed: &ObservationArm) -> bool {
    model_failure(original.model_mode, original.warrant.0)
        && original.model_mode == replayed.model_mode
        && original.rule == replayed.rule
        && original.warrant == replayed.warrant
}

struct ReplayWorker<'a> {
    worker: &'a mut StdioQwenWorkerClient,
    setup: &'a HarvestGeometrySetup,
    config: &'a OracleCaptureHarvestConfig,
}

impl ReplayWorker<'_> {
    fn replay(
        &mut self,
        tree: &ScenarioBranchTree,
        original: &ObservationArm,
        state: CausalWorldState,
    ) -> Result<Option<ReplayArm>> {
        ensure!(
            tree.world.partition() == WorldPartition::CalibrationTrain
                && tree.channel == self.config.channel
                && tree.episode_index == original.episode_index
                && tree.world.seed() == original.seed
                && tree.world.causal_state().copied() == Some(state),
            "isobar rebuild changed the requested world or channel"
        );
        let Some(node) = tree.nodes.get(original.node_id) else {
            return Ok(None);
        };
        let Some(story) = node.scenario.as_ref() else {
            return Ok(None);
        };
        if story.arc != state.projection.arc()
            || !story
                .observation_fork
                .is_some_and(|fork| fork.target_sql_step == original.target_sql_step)
            || !node
                .reference_steps
                .get(original.target_sql_step)
                .is_some_and(|step| step.payload == original.sql)
        {
            return Ok(None);
        }
        let mut sink = OnPolicyOracleHarvester::new_with_aux_layer(
            self.worker,
            self.setup.aux_layer,
            self.setup.resolved_layer,
            self.setup.expected_hidden_dim,
            self.config.max_plan_tokens,
        )
        .with_wire_style(self.setup.wire_style);
        sink.reset_world_prefix_cache()?;
        let harvest = tree
            .lineage_to(original.node_id)?
            .into_iter()
            .try_for_each(|ancestor| {
                harvest_single_procedural_node(&mut sink, tree, ancestor.node_id())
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
                a.node_id == original.node_id && a.target_sql_step == original.target_sql_step
            });
        let Some(arm) = candidates.next() else {
            return Ok(None);
        };
        ensure!(
            candidates.next().is_none(),
            "ambiguous reproduced capture cursor"
        );
        if !retained(original, &arm) {
            return Ok(None);
        }
        let original_failure_reproduced = same_model_failure(original, &arm);
        Ok(Some(ReplayArm {
            state: arm.state,
            node_id: arm.node_id,
            entry: arm.entry,
            beat: story.beat,
            target_sql_step: arm.target_sql_step,
            sql: arm.sql,
            rule: arm.rule,
            warrant: arm.warrant,
            original_model_mode: original.model_mode,
            replayed_model_mode: arm.model_mode,
            original_failure_reproduced,
            history_spans: arm.history_spans,
        }))
    }
}

pub(in crate::nursery_cmd) fn shrink_captured_pairs(
    worker: &mut StdioQwenWorkerClient,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    candidates: &BTreeMap<String, Vec<ObservationArm>>,
    pairs: &mut VerifiedPairs,
    build: impl Fn(CausalWorldState, u64, usize) -> Result<ScenarioBranchTree>,
) -> Result<()> {
    if pairs.records.is_empty() {
        return Ok(());
    }
    let tokenizer =
        TokenizerHarness::from_hf_tokenizer_json(&setup.checkpoint_dir.join("tokenizer.json"))?;
    let mut driver = ReplayWorker {
        worker,
        setup,
        config,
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
            .any(|a| model_failure(a.model_mode, a.warrant.0))
        {
            continue;
        }
        let original = source.map(|a| a.state);
        let mut original_beats = None;
        let replay = |states: [CausalWorldState; 2]| -> Result<Option<[ReplayArm; 2]>> {
            let mut one = |i: usize| {
                let arm = source[i];
                let tree = build(states[i], arm.seed, arm.episode_index)?;
                driver.replay(&tree, arm, states[i])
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
        if let Some((_, result)) = shrink_isobar_pair(
            original,
            replay,
            |[a, b]| {
                verify_observation_fork(
                    &tokenizer,
                    &a.history_spans,
                    &b.history_spans,
                    a.history_spans.len().checked_sub(1)?,
                    [a.warrant, b.warrant],
                )
            },
            |a| a.original_failure_reproduced,
        )? {
            pair.shrunk = Some(ShrunkPairWitness {
                seed: source[0].seed,
                world_id: source[0].world_id,
                episode_indices: source.map(|arm| arm.episode_index),
                channel: config.channel,
                original_operational_rows: original[0].operational_rows,
                fork: result.fork,
                arms: result.recordings,
            });
        }
    }
    Ok(())
}
