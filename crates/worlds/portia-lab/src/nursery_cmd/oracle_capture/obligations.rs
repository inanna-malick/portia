//! Obligation assembly (`OrientTrunk` + `ModePayload` + `ModePayload(Write)` DML verb-starter
//! contrast + `ModePlan`) for [`super::run_oracle_capture_harvest`].

use super::harvester::OnPolicyOracleHarvester;
use portia_sql_types::EpistemicRuleTag;
use anyhow::{bail, Result};
use portia_compiler::cartridge_compile::{
    MountTarget, PipeSlotObligationSpec, SlotRange, TokenReadoutContrastSpec,
};
use portia_sql::recipes::{ModelScaleTier, ScaleTierOverlay};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::bpe::TOKEN_NEWLINE;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, TokenId};
use portia_nursery::procedural_sql::InteractionChannel;
use portia_runtime::CaptureBoundary;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct AssembledOracleObligations {
    pub(super) obligations: Vec<PipeSlotObligationSpec>,
    pub(super) rule_positive_counts: BTreeMap<EpistemicRuleTag, usize>,
    pub(super) payload_positive_counts: BTreeMap<String, usize>,
    pub(super) distinct_router_positives: usize,
    pub(super) distinct_payload_positives: usize,
    pub(super) payload_token_vec: Vec<u32>,
    pub(super) positive_router_rows: BTreeMap<usize, usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WorldActivation {
    world: u32,
    class: usize,
}

struct ActivationClasses<'a> {
    worlds: &'a [u32],
    ranks: Vec<usize>,
}

impl ActivationClasses<'_> {
    fn key(&self, row: usize) -> WorldActivation {
        WorldActivation { world: self.worlds[row], class: self.ranks[row] }
    }

    fn distinct_rows(&self, indices: impl Iterator<Item = usize>) -> Vec<usize> {
        self.distinct_suppression_rows(indices, &BTreeSet::new())
    }

    fn distinct_suppression_rows(&self, indices: impl Iterator<Item = usize>, positives: &BTreeSet<WorldActivation>) -> Vec<usize> {
        let mut seen = BTreeSet::new();
        indices.filter(|&row| {
            let key = self.key(row);
            !positives.contains(&key) && seen.insert(key)
        }).collect()
    }
}

/// Several actions can be admissible at one router cursor. Share its row across rules.
pub(in crate::nursery_cmd) fn admissible_router_cursors<K: Ord>(
    captures: impl IntoIterator<Item = (EpistemicRuleTag, usize, K)>,
) -> BTreeMap<K, (usize, BTreeSet<Mode>)> {
    let mut cursors = BTreeMap::new();
    for (rule, row, key) in captures {
        let (_, modes) = cursors.entry(key).or_insert_with(|| (row, BTreeSet::new()));
        modes.insert(rule.expected_mode::<Mode>());
    }
    cursors
}

pub(in crate::nursery_cmd) fn negative_router_indices<K>(
    cursors: &BTreeMap<K, (usize, BTreeSet<Mode>)>,
    mode: Mode,
) -> Vec<usize> {
    cursors.values().filter_map(|(row, modes)| (!modes.contains(&mode)).then_some(*row)).collect()
}

pub(super) fn assemble_oracle_obligations(
    harvester: &OnPolicyOracleHarvester<'_>,
    channel: InteractionChannel,
    resolved_layer: usize,
    base_intermediate_size: usize,
    widened_slots: usize,
    tier: ModelScaleTier,
    tokenizer: &TokenizerHarness,
) -> Result<AssembledOracleObligations> {
    anyhow::ensure!(harvester.pre_rows.len() == harvester.row_trajectory_ids.len(), "activation rows require aligned physical world IDs");
    let classes = ActivationClasses { worlds: &harvester.row_trajectory_ids, ranks: harvester.pre_rows.lexical_row_classes()? };
    let targets = tier.harvest_targets();
    // Classic manifests place the first payload and plan pairs immediately after R10.
    let router_rules: Vec<_> = EpistemicRuleTag::ALL
        .into_iter()
        .filter(|rule| !harvester.evidence.has_classic || *rule != EpistemicRuleTag::R7dAbstainPolicyHold)
        .collect();
    let payload_slot_base = 2 * router_rules.len();
    if payload_slot_base > widened_slots {
        bail!(
            "{} unimodal OrientTrunk obligations require {payload_slot_base} slots, exceeding widened_slots={widened_slots}",
            router_rules.len(),
        );
    }
    let mut positive_router_rows = BTreeMap::new();
    let targeted = !harvester.evidence.decisions.is_empty() && !harvester.evidence.has_classic;
    let mut obligations = Vec::with_capacity(router_rules.len() + 24);
    let mut rule_positive_counts = BTreeMap::new();
    let mut distinct_router_positives = 0usize;
    let mut distinct_payload_positives = 0usize;
    let router_bg = classes.distinct_rows(harvester.router_background_rows.iter().copied());

    // A warm prefix can admit several next modes (e.g. `CanonicalPrimary` `R3b` `Mode::Read` vs
    // `WarmMemoryDirectCommit` `R8a` `Mode::Write`). Order captures with `CanonicalPrimary` rows
    // first so `router_cursors` picks the canonical row index while `admissible_modes` retains
    // all observed modes (keeping shared prefixes out of `neg_idx`), and assign multi-mode shared
    // prefixes (`admissible_modes.len() > 1`) in `positive_prompt_indices` strictly to the
    // canonical primary trajectory's mode so no vector `X[i*]` forces opposing gates open at once.
    let classes = &classes;
    let mut ordered_router_captures: Vec<_> = harvester
        .groups
        .iter()
        .flat_map(|(&rule, rows)| {
            rows.iter().map(move |&row| {
                let is_alt = harvester.row_trajectory_variants.get(row).copied()
                    != Some(super::CalibrationTrajectoryVariant::CanonicalPrimary);
                (is_alt, row, rule, classes.key(row))
            })
        })
        .collect();
    ordered_router_captures.sort_by_key(|a| (a.0, a.1, a.2));

    let mut canonical_mode_by_key = BTreeMap::new();
    for (_, _, rule, key) in &ordered_router_captures {
        canonical_mode_by_key
            .entry(*key)
            .or_insert_with(|| rule.expected_mode::<Mode>());
    }
    let router_cursors = admissible_router_cursors(
        ordered_router_captures
            .into_iter()
            .map(|(_, row, rule, key)| (rule, row, key)),
    );

    for (rule_idx, rule) in router_rules.into_iter().enumerate() {
        let mode = rule.expected_mode::<Mode>();
        let pos_raw = harvester.groups.get(&rule).cloned().unwrap_or_default();
        if pos_raw.is_empty() {
            if targeted || (channel == InteractionChannel::SubagentIpc && rule == EpistemicRuleTag::R0ChitchatAsk)
            {
                // `SubagentIpc` omits human small-talk (`Chitchat`) rooms by contract while
                // keeping `ModePayload(Ask)` + `ModePlan(Ask)` populated via `R6AskAmbiguousCandidates`.
                continue;
            }
            bail!("unimodal oracle rule {rule} collected 0 positive calibration rows");
        }
        rule_positive_counts.insert(rule, pos_raw.len());
        let pos_idx: Vec<_> = pos_raw
            .into_iter()
            .filter_map(|row| {
                let key = classes.key(row);
                let &(cursor_row, ref admissible_modes) = &router_cursors[&key];
                let keep = admissible_modes.len() <= 1
                    || canonical_mode_by_key.get(&key) == Some(&mode);
                if keep { positive_router_rows.insert(row, cursor_row); }
                keep.then_some(cursor_row)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if pos_idx.is_empty() && targeted { continue; }
        if pos_idx.is_empty() {
            bail!("unimodal oracle rule {rule} collected 0 distinct positive calibration rows");
        }
        distinct_router_positives += pos_idx.len();
        let neg_idx = negative_router_indices(&router_cursors, mode);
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
            theta_rad: targets.orient.theta_rad,
            gate_target: targets.orient.gate_target,
            gate_neg_target: targets.orient.gate_neg_target,
            expected_mode: Some(mode),
        });
    }

    let mut payload_positive_counts = BTreeMap::new();
    let mut payload_tokens = BTreeSet::new();
    let mut next_slot_by_mode: BTreeMap<Mode, usize> = BTreeMap::new();

    for ((mode, boundary, target), rows) in &harvester.payload_groups {
        let obligation_id = format!("payload_{}_{boundary}_{target}", mode.as_str().to_lowercase());
        let captured: BTreeSet<usize> = rows.iter().map(|(idx, _)| *idx).collect();
        let distinct = classes.distinct_rows(captured.iter().copied());
        distinct_payload_positives += distinct.len();
        let distinct_set: BTreeSet<usize> = distinct.iter().copied().collect();
        let pos_keys: BTreeSet<_> = distinct
            .iter()
            .map(|i| classes.key(*i))
            .collect();
        let competitor_by_row: BTreeMap<usize, TokenId> = rows
            .iter()
            .filter(|(row, tid)| distinct_set.contains(row) && *tid != *target)
            .map(|(row, tid)| (*row, TokenId::new(*tid)))
            .collect();
        let suppress = build_payload_suppress_tokens(harvester, *mode, boundary, *target);
        payload_tokens.insert(*target);
        payload_tokens.extend(&suppress);
        payload_tokens.extend(competitor_by_row.values().map(|id| id.get()));
        let slot_offset = next_slot_by_mode.entry(*mode).or_insert(payload_slot_base);
        if *slot_offset + 2 > widened_slots {
            bail!("payload obligations for {mode:?} exceed widened slot capacity");
        }
        payload_positive_counts.insert(obligation_id.clone(), captured.len());
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId::new(*target)],
                competitor_by_row,
                suppress_token_ids: suppress.into_iter().map(TokenId::new).collect(),
                suppress_weight: 0.6,
            }),
            obligation_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePayload(*mode))),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + *slot_offset),
            positive_prompt_indices: distinct,
            negative_prompt_indices: classes.distinct_suppression_rows(
                harvester.payload_scope_rows[mode].iter().copied(),
                &pos_keys,
            ),
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: targets.payload.theta_rad,
            gate_target: targets.payload.gate_target,
            gate_neg_target: targets.payload.gate_neg_target,
            expected_mode: Some(*mode),
        });
        *slot_offset += 2;
    }

    append_mode_plan_obligations(
        harvester,
        classes,
        resolved_layer,
        base_intermediate_size,
        widened_slots,
        payload_slot_base,
        &mut payload_tokens,
        &mut payload_positive_counts,
        &mut distinct_payload_positives,
        &mut obligations,
        tier,
        tokenizer,
    )?;

    Ok(AssembledOracleObligations {
        obligations,
        rule_positive_counts,
        payload_positive_counts,
        distinct_router_positives,
        distinct_payload_positives,
        payload_token_vec: payload_tokens.into_iter().collect(),
        positive_router_rows,
    })
}

fn build_payload_suppress_tokens(
    harvester: &OnPolicyOracleHarvester<'_>,
    mode: Mode,
    boundary: &CaptureBoundary,
    target: u32,
) -> Vec<u32> {
    let mut suppress_set = BTreeSet::new();
    // At `ModePayload(Mode::Write)` `CaptureBoundary::Opener`, keep static competing DML verb
    // starters (`UPDATE` vs `INSERT` vs `DELETE`) in `suppress_token_ids`, while per-row empirical
    // competitors live in `competitor_by_row` so leave-worlds-out CV never leaks `guard_trajs`.
    if mode == Mode::Write && *boundary == CaptureBoundary::Opener {
        for (m, b, other_starter_tid) in harvester.payload_groups.keys() {
            if *m == Mode::Write && *b == CaptureBoundary::Opener && *other_starter_tid != target {
                suppress_set.insert(*other_starter_tid);
            }
        }
    }
    suppress_set.into_iter().collect()
}

pub(in crate::nursery_cmd) fn resolve_starter_contrast(
    tokenizer: &TokenizerHarness,
    starter: &portia_sql::recipes::StepZeroObligationDiodeSpec,
) -> Result<TokenReadoutContrastSpec> {
    let single_token = |word: &str| -> Result<TokenId> {
        match tokenizer.tokenize_str(word).as_slice() {
            [id] if tokenizer.tok_env().tok_trie().decode(&[*id]) == word.as_bytes() => {
                Ok(TokenId::new(*id))
            }
            ids => bail!("plan starter {word:?} must round-trip as one token, got {ids:?}"),
        }
    };
    let promote = single_token(&starter.promote_starter)?;
    let suppress = starter
        .suppress_starters
        .iter()
        .map(|s| single_token(s))
        .collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(
        !suppress.contains(&promote),
        "plan starter collides with a suppressed token"
    );
    Ok(TokenReadoutContrastSpec {
        promote_token_ids: vec![promote],
        competitor_by_row: BTreeMap::new(),
        suppress_token_ids: suppress,
        suppress_weight: starter.suppress_weight,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_mode_plan_obligations(
    harvester: &OnPolicyOracleHarvester<'_>,
    classes: &ActivationClasses<'_>,
    resolved_layer: usize,
    base_intermediate_size: usize,
    widened_slots: usize,
    payload_slot_base: usize,
    payload_tokens: &mut BTreeSet<u32>,
    payload_positive_counts: &mut BTreeMap<String, usize>,
    distinct_payload_positives: &mut usize,
    obligations: &mut Vec<PipeSlotObligationSpec>,
    tier: ModelScaleTier,
    tokenizer: &TokenizerHarness,
) -> Result<()> {
    let mut next_plan_slot_by_mode: BTreeMap<Mode, usize> = BTreeMap::new();

    let overlay = ScaleTierOverlay::for_tier(tier);
    let targets = tier.harvest_targets();
    for starter in &overlay.step_zero_obligation_diodes {
        let pos_distinct = classes.distinct_rows(harvester.plan_probe_post_catalog_pos.iter().copied());
        let pos_keys: BTreeSet<_> = pos_distinct
            .iter()
            .map(|i| classes.key(*i))
            .collect();
        let neg_distinct = classes.distinct_suppression_rows(
            harvester.plan_probe_post_catalog_neg.iter().copied(),
            &pos_keys,
        );
        if pos_distinct.is_empty() || neg_distinct.is_empty() {
            continue;
        }
        let slot_off = next_plan_slot_by_mode
            .entry(Mode::Probe)
            .or_insert(payload_slot_base);
        if *slot_off + 2 > widened_slots {
            bail!("ModePlan(Probe) post-catalog obligation exceeds widened slot capacity");
        }
        let contrast = resolve_starter_contrast(tokenizer, starter)?;
        payload_tokens.extend(contrast.promote_token_ids.iter().chain(&contrast.suppress_token_ids).map(|id| id.get()));
        let ob_id = starter.obligation_id.clone();
        payload_positive_counts.insert(
            ob_id.clone(),
            harvester.plan_probe_post_catalog_pos.len(),
        );
        *distinct_payload_positives += pos_distinct.len();
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(contrast),
            obligation_id: ob_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePlan(
                Mode::Probe,
            ))),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + *slot_off),
            positive_prompt_indices: pos_distinct,
            negative_prompt_indices: neg_distinct,
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: targets.plan_starter.theta_rad,
            gate_target: targets.plan_starter.gate_target,
            gate_neg_target: targets.plan_starter.gate_neg_target,
            expected_mode: Some(Mode::Probe),
        });
        *slot_off += 2;
    }
    let has_plan_captures =
        !harvester.wire_style.is_post_think() && !harvester.plan_positive_rows.is_empty();
    let period = portia_sql::recipes::shared_sentence_period_diode_plan();
    payload_tokens.insert(period.promote_token_id.get());
    let extra_plan_ledges = if has_plan_captures {
        overlay.step_zero_induction_ledges
    } else {
        Vec::new()
    };
    for ledge in portia_sql::recipes::shared_abstain_induction_ledges()
        .into_iter()
        .chain(extra_plan_ledges)
    {
        payload_tokens.insert(ledge.promote_token_id.get());
        payload_tokens.extend(ledge.suppress_token_ids.into_iter().map(|t| t.get()));
    }
    let shared_payload_diodes = portia_sql::recipes::shared_payload_span_diode_plan();
    if let Some(res_diode) = shared_payload_diodes.result_array_open_diode {
        payload_tokens.insert(res_diode.promote_token_id.get());
        payload_tokens.extend(res_diode.suppress_token_ids.into_iter().map(|t| t.get()));
    }
    if has_plan_captures {
        if let Some(plan_r4_diode) = shared_payload_diodes.readonly_plan_step0_diode {
            payload_tokens.insert(plan_r4_diode.promote_token_id.get());
            payload_tokens.extend(plan_r4_diode.suppress_token_ids.into_iter().map(|t| t.get()));
        }
    }

    for mode in Mode::ALL {
        let Some(rows) = harvester.plan_positive_rows.get(&mode) else {
            continue;
        };
        if rows.is_empty() {
            continue;
        }
        let Some(scope_rows) = harvester.plan_scope_rows.get(&mode) else {
            continue;
        };
        let obligation_id = format!("plan_{}_close_0_{}", mode.as_str().to_lowercase(), TOKEN_NEWLINE);
        let captured: BTreeSet<usize> = rows.iter().map(|(idx, _)| *idx).collect();
        let distinct = classes.distinct_rows(captured.iter().copied());
        let pos_keys: BTreeSet<_> = distinct
            .iter()
            .map(|i| classes.key(*i))
            .collect();
        let neg_distinct = classes.distinct_suppression_rows(
            scope_rows.iter().copied(),
            &pos_keys,
        );
        if distinct.is_empty() || neg_distinct.is_empty() {
            continue;
        }
        *distinct_payload_positives += distinct.len();
        let distinct_set: BTreeSet<usize> = distinct.iter().copied().collect();
        let competitor_by_row: BTreeMap<usize, TokenId> = rows
            .iter()
            .filter(|(row, _)| distinct_set.contains(row))
            .filter_map(|(row, token)| {
                token
                    .filter(|&id| id != TOKEN_NEWLINE)
                    .map(|id| (*row, TokenId::new(id)))
            })
            .collect();
        payload_tokens.insert(TOKEN_NEWLINE);
        payload_tokens.extend(competitor_by_row.values().map(|id| id.get()));
        let slot_off = next_plan_slot_by_mode
            .entry(mode)
            .or_insert(payload_slot_base);
        if *slot_off + 2 > widened_slots {
            bail!("ModePlan({mode:?}) obligation exceeds widened slot capacity");
        }
        payload_positive_counts.insert(obligation_id.clone(), captured.len());
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![TokenId::new(TOKEN_NEWLINE)],
                suppress_token_ids: Vec::new(),
                competitor_by_row,
                suppress_weight: 0.6,
            }),
            obligation_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePlan(mode))),
            layer: LayerIndex::new(resolved_layer),
            slots: SlotRange::pair(base_intermediate_size + *slot_off),
            positive_prompt_indices: distinct,
            negative_prompt_indices: neg_distinct,
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: targets.plan_close.theta_rad,
            gate_target: targets.plan_close.gate_target,
            gate_neg_target: targets.plan_close.gate_neg_target,
            expected_mode: Some(mode),
        });
        *slot_off += 2;
    }
    Ok(())
}
