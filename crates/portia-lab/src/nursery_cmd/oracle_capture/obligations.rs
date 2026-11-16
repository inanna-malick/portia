//! Obligation assembly (`OrientTrunk` + `ModePayload` + `ModePayload(Write)` DML verb-starter
//! contrast + `payload_read_explicit_proj` + `ModePlan`) for [`super::run_oracle_capture_harvest`].

use super::harvester::{
    activation_key, distinct_rows, distinct_suppression_rows, OnPolicyOracleHarvester,
};
use super::rule::OracleRule;
use anyhow::{bail, Result};
use portia_compiler::cartridge_compile::{
    MountTarget, PipeSlotObligationSpec, SlotRange, TokenReadoutContrastSpec,
};
use portia_core::bpe::TOKEN_NEWLINE;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, TokenId};
use portia_runtime::CaptureBoundary;
use std::collections::{BTreeMap, BTreeSet};

/// Qwen3.5 non-wildcard `SELECT` projection starter token IDs (`COUNT`, `SUM`, `AVG`, `MIN`,
/// `MAX`, `DISTINCT`, `TOTAL`, `COALESCE`) that must never be placed in `suppress_token_ids`
/// of `payload_read_explicit_proj` (`CaptureBoundary::AfterSelect`).
pub(in crate::nursery_cmd) const NON_WILDCARD_SELECT_STARTER_TOKEN_IDS: &[u32] = &[
    23241, 36882, 1698, // " COUNT", "COUNT", " count"
    29732, 26490, 2542, // " SUM", "SUM", " sum"
    68033, // " AVG"
    16211, 15932, // " MIN", "MIN"
    8075, 10272, // " MAX", "MAX"
    57088, 12103, // " DISTINCT", " distinct"
    45393, 7057, // " TOTAL", " CO" (" COALESCE")
];

pub(super) struct AssembledOracleObligations {
    pub(super) obligations: Vec<PipeSlotObligationSpec>,
    pub(super) rule_positive_counts: BTreeMap<OracleRule, usize>,
    pub(super) payload_positive_counts: BTreeMap<String, usize>,
    pub(super) distinct_router_positives: usize,
    pub(super) distinct_payload_positives: usize,
    pub(super) payload_token_vec: Vec<u32>,
}

pub(super) fn assemble_oracle_obligations(
    harvester: &OnPolicyOracleHarvester<'_>,
    resolved_layer: usize,
    base_intermediate_size: usize,
    widened_slots: usize,
) -> Result<AssembledOracleObligations> {
    let payload_slot_base = 2 * OracleRule::ALL.len();
    if payload_slot_base > widened_slots {
        bail!(
            "20 unimodal OrientTrunk obligations require {payload_slot_base} slots, exceeding widened_slots={widened_slots}"
        );
    }
    let mut obligations = Vec::with_capacity(OracleRule::ALL.len() + 24);
    let mut rule_positive_counts = BTreeMap::new();
    let mut distinct_router_positives = 0usize;
    let mut distinct_payload_positives = 0usize;
    let router_bg = distinct_rows(
        &harvester.pre_rows,
        harvester.router_background_rows.iter().copied(),
    );

    let mut mode_pos_keys: BTreeMap<Mode, BTreeSet<Vec<u64>>> = BTreeMap::new();
    for rule in OracleRule::ALL {
        let mode = rule.expected_mode();
        if let Some(rows) = harvester.groups.get(&rule) {
            let set = mode_pos_keys.entry(mode).or_default();
            for &idx in rows {
                if let Some(pre) = harvester.pre_rows.get(idx) {
                    set.insert(activation_key(pre));
                }
            }
        }
    }

    for (rule_idx, rule) in OracleRule::ALL.into_iter().enumerate() {
        let mode = rule.expected_mode();
        let pos_raw = harvester.groups.get(&rule).cloned().unwrap_or_default();
        if pos_raw.is_empty() {
            bail!("unimodal oracle rule {rule} collected 0 positive calibration rows");
        }
        rule_positive_counts.insert(rule, pos_raw.len());
        let pos_idx = distinct_rows(&harvester.pre_rows, pos_raw.into_iter());
        if pos_idx.is_empty() {
            bail!("unimodal oracle rule {rule} collected 0 distinct positive calibration rows");
        }
        distinct_router_positives += pos_idx.len();
        let cross_mode_rows = OracleRule::ALL
            .into_iter()
            .filter(|other| other.expected_mode() != mode)
            .flat_map(|other| harvester.groups.get(&other).into_iter().flatten().copied());
        let neg_idx = distinct_suppression_rows(
            &harvester.pre_rows,
            cross_mode_rows,
            &mode_pos_keys[&mode],
        );
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: rule.as_str().to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + 2 * rule_idx),
            positive_prompt_indices: pos_idx,
            negative_prompt_indices: neg_idx,
            background_prompt_indices: router_bg.clone(),
            v_target: Vec::new(),
            theta_rad: 0.65,
            gate_target: 3.5,
            gate_neg_target: -8.5,
            expected_mode: Some(mode),
        });
    }

    let mut payload_positive_counts = BTreeMap::new();
    let mut payload_tokens = BTreeSet::new();
    let mut next_slot_by_mode: BTreeMap<Mode, usize> = BTreeMap::new();

    for ((mode, boundary, target), rows) in &harvester.payload_groups {
        let obligation_id = format!("payload_{}_{boundary}_{target}", mode.as_str().to_lowercase());
        let captured: BTreeSet<usize> = rows.iter().map(|(idx, _)| *idx).collect();
        let distinct = distinct_rows(&harvester.pre_rows, captured.iter().copied());
        distinct_payload_positives += distinct.len();
        let pos_keys: BTreeSet<Vec<u64>> = distinct
            .iter()
            .map(|i| activation_key(&harvester.pre_rows[*i]))
            .collect();
        let suppress = build_payload_suppress_tokens(harvester, *mode, boundary, *target, rows);
        payload_tokens.insert(*target);
        payload_tokens.extend(&suppress);
        let slot_offset = next_slot_by_mode.entry(*mode).or_insert(payload_slot_base);
        if *slot_offset + 2 > widened_slots {
            bail!("payload obligations for {mode:?} exceed widened slot capacity");
        }
        payload_positive_counts.insert(obligation_id.clone(), captured.len());
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId::new(*target)],
                suppress_token_ids: suppress.into_iter().map(TokenId::new).collect(),
                suppress_weight: 0.6,
            }),
            obligation_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePayload(*mode))),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + *slot_offset),
            positive_prompt_indices: distinct,
            negative_prompt_indices: distinct_suppression_rows(
                &harvester.pre_rows,
                harvester.payload_scope_rows[mode].iter().copied(),
                &pos_keys,
            ),
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: 0.35,
            gate_target: 3.5,
            gate_neg_target: -8.5,
            expected_mode: Some(*mode),
        });
        *slot_offset += 2;
    }

    if !harvester.read_after_select_rows.is_empty() {
        append_read_explicit_proj_obligation(
            harvester,
            resolved_layer,
            base_intermediate_size,
            widened_slots,
            payload_slot_base,
            &mut next_slot_by_mode,
            &mut payload_tokens,
            &mut payload_positive_counts,
            &mut distinct_payload_positives,
            &mut obligations,
        )?;
    }

    append_mode_plan_obligations(
        harvester,
        resolved_layer,
        base_intermediate_size,
        widened_slots,
        payload_slot_base,
        &mut payload_tokens,
        &mut payload_positive_counts,
        &mut distinct_payload_positives,
        &mut obligations,
    )?;

    Ok(AssembledOracleObligations {
        obligations,
        rule_positive_counts,
        payload_positive_counts,
        distinct_router_positives,
        distinct_payload_positives,
        payload_token_vec: payload_tokens.into_iter().collect(),
    })
}

fn build_payload_suppress_tokens(
    harvester: &OnPolicyOracleHarvester<'_>,
    mode: Mode,
    boundary: &CaptureBoundary,
    target: u32,
    rows: &[(usize, u32)],
) -> Vec<u32> {
    let mut suppress_set: BTreeSet<u32> = rows
        .iter()
        .map(|(_, tid)| *tid)
        .filter(|&tid| tid != target)
        .collect();
    // At `ModePayload(Mode::Write)` `CaptureBoundary::Opener`, suppress competing DML verb starters
    // (`UPDATE` vs `INSERT` vs `DELETE`) plus each row's top competitor token.
    if mode == Mode::Write && *boundary == CaptureBoundary::Opener {
        for (m, b, other_starter_tid) in harvester.payload_groups.keys() {
            if *m == Mode::Write && *b == CaptureBoundary::Opener && *other_starter_tid != target {
                suppress_set.insert(*other_starter_tid);
            }
        }
    }
    suppress_set.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn append_read_explicit_proj_obligation(
    harvester: &OnPolicyOracleHarvester<'_>,
    resolved_layer: usize,
    base_intermediate_size: usize,
    widened_slots: usize,
    payload_slot_base: usize,
    next_slot_by_mode: &mut BTreeMap<Mode, usize>,
    payload_tokens: &mut BTreeSet<u32>,
    payload_positive_counts: &mut BTreeMap<String, usize>,
    distinct_payload_positives: &mut usize,
    obligations: &mut Vec<PipeSlotObligationSpec>,
) -> Result<()> {
    let obligation_id = "payload_read_explicit_proj".to_string();
    let captured: BTreeSet<usize> = harvester
        .read_after_select_rows
        .iter()
        .map(|(idx, _, _)| *idx)
        .collect();
    let distinct = distinct_rows(&harvester.pre_rows, captured.iter().copied());
    *distinct_payload_positives += distinct.len();
    let pos_keys: BTreeSet<Vec<u64>> = distinct
        .iter()
        .map(|i| activation_key(&harvester.pre_rows[*i]))
        .collect();
    let promote: Vec<u32> = harvester
        .read_after_select_rows
        .iter()
        .map(|(_, t, _)| *t)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let promote_set: BTreeSet<u32> = promote.iter().copied().collect();
    let suppress: Vec<u32> = harvester
        .read_after_select_rows
        .iter()
        .map(|(_, _, c)| *c)
        .filter(|c| !promote_set.contains(c) && !NON_WILDCARD_SELECT_STARTER_TOKEN_IDS.contains(c))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    payload_tokens.extend(&promote);
    payload_tokens.extend(&suppress);
    let slot_offset = next_slot_by_mode.entry(Mode::Read).or_insert(payload_slot_base);
    if *slot_offset + 2 > widened_slots {
        bail!("payload_read_explicit_proj exceeds widened slot capacity");
    }
    payload_positive_counts.insert(obligation_id.clone(), captured.len());
    obligations.push(PipeSlotObligationSpec {
        organ: None,
        readout_contrast: Some(TokenReadoutContrastSpec {
            promote_token_ids: promote.into_iter().map(TokenId::new).collect(),
            suppress_token_ids: suppress.into_iter().map(TokenId::new).collect(),
            suppress_weight: 0.6,
        }),
        obligation_id,
        mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePayload(Mode::Read))),
        layer: LayerIndex::new(resolved_layer),
        slots: SlotRange::pair(base_intermediate_size + *slot_offset),
        positive_prompt_indices: distinct,
        negative_prompt_indices: distinct_suppression_rows(
            &harvester.pre_rows,
            harvester.payload_scope_rows[&Mode::Read].iter().copied(),
            &pos_keys,
        ),
        background_prompt_indices: Vec::new(),
        v_target: Vec::new(),
        theta_rad: 0.35,
        gate_target: 3.5,
        gate_neg_target: -8.5,
        expected_mode: Some(Mode::Read),
    });
    *slot_offset += 2;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_mode_plan_obligations(
    harvester: &OnPolicyOracleHarvester<'_>,
    resolved_layer: usize,
    base_intermediate_size: usize,
    widened_slots: usize,
    payload_slot_base: usize,
    payload_tokens: &mut BTreeSet<u32>,
    payload_positive_counts: &mut BTreeMap<String, usize>,
    distinct_payload_positives: &mut usize,
    obligations: &mut Vec<PipeSlotObligationSpec>,
) -> Result<()> {
    for mode in Mode::ALL {
        let Some(rows) = harvester.plan_positive_rows.get(&mode) else {
            continue;
        };
        if rows.is_empty() {
            continue;
        }
        let obligation_id = format!("plan_{}_close_0_{}", mode.as_str().to_lowercase(), TOKEN_NEWLINE);
        let captured: BTreeSet<usize> = rows.iter().map(|(idx, _)| *idx).collect();
        let distinct = distinct_rows(&harvester.pre_rows, captured.iter().copied());
        *distinct_payload_positives += distinct.len();
        let pos_keys: BTreeSet<Vec<u64>> = distinct
            .iter()
            .map(|i| activation_key(&harvester.pre_rows[*i]))
            .collect();
        let suppress: Vec<u32> = rows
            .iter()
            .map(|(_, c)| *c)
            .filter(|&c| c != TOKEN_NEWLINE)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        payload_tokens.insert(TOKEN_NEWLINE);
        payload_tokens.extend(&suppress);
        if payload_slot_base + 2 > widened_slots {
            bail!("ModePlan({mode:?}) obligation exceeds widened slot capacity");
        }
        payload_positive_counts.insert(obligation_id.clone(), captured.len());
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId::new(TOKEN_NEWLINE)],
                suppress_token_ids: suppress.into_iter().map(TokenId::new).collect(),
                suppress_weight: 0.6,
            }),
            obligation_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePlan(mode))),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + payload_slot_base),
            positive_prompt_indices: distinct,
            negative_prompt_indices: distinct_suppression_rows(
                &harvester.pre_rows,
                harvester.plan_scope_rows[&mode].iter().copied(),
                &pos_keys,
            ),
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: 0.45,
            gate_target: 3.5,
            gate_neg_target: -8.5,
            expected_mode: Some(mode),
        });
    }
    Ok(())
}
