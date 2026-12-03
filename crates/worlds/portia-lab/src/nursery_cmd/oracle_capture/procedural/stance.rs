//! Re-measure one warranted cursor per physical SQL world with identical live ancestry.
use super::super::{HarvestGeometrySetup, OnPolicyOracleHarvester, OracleCaptureHarvestConfig};
use super::{harvest_single_procedural_node, world_fold, ProceduralHarvestWorkUnit};
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::{StanceCollector, StanceProbeConfig},
    discovery::{epistemic::stance::{StanceDomain, StanceCursor, StanceSample}, sibling_cov::SiblingObservationSplit},
};
use portia_core::{domain::epistemic::BoundaryGrade, CapturedLayerState};
use std::{collections::BTreeSet, path::Path};

pub(in crate::nursery_cmd::oracle_capture) fn collect(
    harvest: &mut OnPolicyOracleHarvester<'_>,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    units: &[ProceduralHarvestWorkUnit],
    path: &Path,
) -> Result<()> {
    let probe = StanceProbeConfig::read(path)?;
    let habit = probe.habit;
    let mut collector = StanceCollector::new(
        probe,
        StanceDomain::Sql,
        setup
            .checkpoint_revision
            .clone()
            .context("missing SQL stance checkpoint revision")?,
        setup.resolved_layer,
    )?;
    let cursors: Vec<_> = harvest
        .evidence
        .decisions
        .iter()
        .filter_map(|d| d.stance_candidate(habit))
        .collect();
    let worker = harvest
        .worker
        .as_deref_mut()
        .context("stance replay requires the original worker")?;
    let mut worlds = BTreeSet::new();
    for cursor in cursors {
        if worlds.contains(&cursor.world) {
            continue;
        }
        let unit = units
            .iter()
            .find(|u| {
                u.fold.world_id == cursor.world
                    && u.tree.tree_id == cursor.tree
                    && u.node_ids.contains(&cursor.node)
            })
            .context("stance SQL world is absent from replay work units")?;
        let source = &unit.tree;
        let raw = &source
            .nodes
            .get(cursor.node)
            .context("missing SQL stance node")?
            .user_prompt;
        use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
        let split = match unit.fold.fold() {
            EvidenceFold::Fit => SiblingObservationSplit::CalibrationFit,
            EvidenceFold::Guard => SiblingObservationSplit::DevGuard,
        };
        let retained = collector.observe(unit.fold.root_sha256.clone(), split, raw, |prompt| {
            let mut tree = (**source).clone();
            tree.nodes[cursor.node].user_prompt = prompt.to_owned();
            ensure!(
                world_fold(&tree)? == cursor.world,
                "scaffold changed physical SQL world"
            );
            let mut replay = OnPolicyOracleHarvester::new_with_aux_layer(
                &setup.tokenizer.harness,
                worker,
                setup.aux_layer,
                setup.resolved_layer,
                setup.expected_hidden_dim,
                config.max_plan_tokens,
            )?
            .with_wire_style(setup.wire_style)
            .with_max_thinking_tokens(config.max_thinking_tokens);
            replay.reset_world_prefix_cache()?;
            let result = tree
                .lineage_to(cursor.node)?
                .iter()
                .try_for_each(|ancestor| {
                    harvest_single_procedural_node(&mut replay, &tree, ancestor.node_id())
                });
            replay.reset_world_prefix_cache()?;
            result?;
            let mut rows = replay.evidence.decisions.iter().filter_map(|decision| {
                let (actual, grade) = decision.stance_trial(habit)?;
                (actual == cursor).then_some((decision, grade))
            });
            let Some((decision, grade)) = rows.next() else {
                return Ok((BoundaryGrade::Inapplicable, StanceSample::from(CapturedLayerState::default())));
            };
            ensure!(
                rows.next().is_none(),
                "ambiguous replayed SQL stance cursor"
            );
            if setup.wire_style.is_post_think() {
                let close = setup.plan.stance.as_ref().and_then(|s| s.thinking_close).context("Post stance has no registered close token")?;
                let site = replay.evidence.tape.thought_entry(decision, close)?
                    .context("precommitment stance replay lacks a sampled thought")?;
                let cursor = StanceCursor::thinking_entry(site.prefix(&replay.evidence.tape, 0)?)?;
                let state = decision.thinking_entry_layers.get(&portia_core::LayerIndex::new(setup.resolved_layer))
                    .context("missing measured pre-first-token thinking layer")?.clone();
                return Ok((grade, StanceSample { state, cursor, source_family:None, control:None, physical_pack:Some(serde_json::to_value(unit.fold.pack)?.as_str().context("missing SQL pack")?.into()) }));
            }
            let row = decision.router_row;
            ensure!(
                row < replay.pre_rows.len() && row < replay.res_rows.len(),
                "missing SQL stance capture row {row}"
            );
            Ok((
                grade,
                CapturedLayerState {
                    pre_mlp: replay.pre_rows.row(row)?.to_vec(),
                    residual: Some(replay.res_rows.row(row)?.to_vec()),
                }.into(),
            ))
        })?;
        if retained {
            worlds.insert(cursor.world);
        }
    }
    collector.finish()
}
