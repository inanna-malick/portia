//! The compiler projection of the nursery's verified observation forks.
//! A lane is the raw post-observation router activation, before positive-row deduplication.
use portia_sql_types::EpistemicRuleTag;
use crate::cartridge_compile::CompileCartridgeInputSpec;
use crate::wire::layer::LayerMap;
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, Mode, ResultRowPresence, WireBankKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
struct RawRouterDecision {
    router_row: usize,
    world_id: u32,
    trajectory_id: String,
    rule: EpistemicRuleTag,
    warranted: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CapturedRouterDecision {
    #[serde(flatten)]
    raw: RawRouterDecision,
    expected_mode: Mode,
}

type Warrant = (Mode, Option<ResultRowPresence>);

#[derive(Clone, Debug, Deserialize, Serialize)]
struct MatchedArm {
    #[serde(flatten)]
    raw: RawRouterDecision,
    warrant: Warrant,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct MatchedRecord {
    pair_id: String,
    family_id: String,
    trajectories: [String; 2],
    original_arms: [MatchedArm; 2],
    warrants: [Warrant; 2],
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CaptureSiblingPairs {
    records: Vec<MatchedRecord>,
    router_rows: Vec<[usize; 2]>,
    world_ids: Vec<u32>,
}

impl CaptureSiblingPairs {
    pub(crate) fn validate(
        &self,
        spec: &CompileCartridgeInputSpec,
        activations: &LayerMap<Vec<Vec<f64>>>,
        lanes: &[LayerMap<Vec<Vec<f64>>>; 2],
    ) -> Result<()> {
        let n = self.records.len();
        ensure!(
            self.router_rows.len() == n && self.world_ids.len() == n,
            "sibling_pairs records, router_rows and world_ids must align"
        );
        if n == 0 {
            ensure!(
                lanes.iter().all(BTreeMap::is_empty),
                "sibling lane tensors require verified pair records"
            );
            return Ok(());
        }
        let tape_only = activations.is_empty()
            && lanes.iter().all(BTreeMap::is_empty)
            && !spec.fit_evidence.physical_histories.is_empty();
        if !tape_only {
            ensure!(
                !activations.is_empty()
                    && lanes.iter().all(|sign| sign.keys().eq(activations.keys())),
                "verified sibling pairs require both signed lane tensors on every activation layer"
            );
        }
        ensure!(
            spec.capture_row_banks.len() == spec.row_trajectory_ids.len()
                && activations
                    .values()
                    .all(|rows| rows.len() == spec.capture_row_banks.len()),
            "sibling pair row provenance must align with every activation layer"
        );

        let decisions: BTreeMap<_, _> = spec
            .oracle_decisions
            .iter()
            .map(|d| (d.raw.router_row, d))
            .collect();
        ensure!(
            decisions.len() == spec.oracle_decisions.len(),
            "duplicate raw oracle decision coordinates"
        );
        let mut seen = BTreeSet::new();
        for (i, record) in self.records.iter().enumerate() {
            let endpoints = self.router_rows[i];
            let world = self.world_ids[i];
            let digest = Sha256::digest(serde_json::to_vec(&(
                &record.family_id,
                &record.trajectories,
            ))?);
            ensure!(
                record.pair_id == format!("{digest:x}")
                    && seen.insert(&record.pair_id)
                    && record.trajectories[0] < record.trajectories[1]
                    && endpoints[0] != endpoints[1]
                    && record.warrants[0] != record.warrants[1],
                "invalid signed sibling pair identity or contrast at pair {i}"
            );
            for (sign, &row) in endpoints.iter().enumerate() {
                let arm = &record.original_arms[sign];
                let decision = decisions.get(&row).with_context(|| {
                    format!("pair {i} endpoint {row} lacks a raw router decision")
                })?;
                ensure!(
                    decision.raw == arm.raw
                        && arm.raw.warranted
                        && arm.raw.trajectory_id == record.trajectories[sign]
                        && arm.raw.world_id == world
                        && arm.warrant == record.warrants[sign]
                        && arm.warrant.0 == decision.expected_mode
                        && arm.raw.rule.expected_mode::<Mode>() == decision.expected_mode
                        && spec.row_trajectory_ids.get(row) == Some(&world)
                        && spec.capture_row_banks.get(row)
                            == Some(&WireBankKey(CartridgeBank::OrientTrunk)),
                    "unwarranted or mismatched router provenance for pair {i} endpoint {row}"
                );
            }
        }
        for (layer, rows) in activations {
            for (sign, signed) in lanes.iter().enumerate() {
                let vectors = &signed[layer];
                ensure!(
                    vectors.len() == n,
                    "sibling lane count differs from verified pairs on layer {layer}"
                );
                for (i, endpoints) in self.router_rows.iter().enumerate() {
                    let source = endpoints[sign];
                    ensure!(vectors[i] == rows[source], "sibling pair {i} sign {sign} on layer {layer} differs from raw activation row {source}");
                }
            }
        }
        Ok(())
    }
}
