use super::*;

pub(super) fn shared_ribbon_bridge_plan() -> DarkRibbonBridgePlan {
    let wire = |rule,
                dual,
                max_aux_subcones,
                min_aux_cos,
                max_target_subcones,
                per_subcone_geodesic_arcs,
                twins: &[EpistemicRuleTag]| DarkRibbonWireSpec {
        rule,
        dual_seat_at_target: dual,
        max_aux_subcones,
        min_aux_cos,
        max_target_subcones,
        per_subcone_geodesic_arcs,
        counterfactual_twin_repel: twins.to_vec(),
    };
    DarkRibbonBridgePlan {
        wires: vec![
            wire(
                Rule::R0ChitchatAsk,
                true,
                3,
                0.88,
                3,
                true,
                &[
                    Rule::R1ProbeCatalogInitial,
                    Rule::R3bReadOnFollowupPrompt,
                    Rule::R2bProbeOnJoinFollowup,
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R10ResultAfterVerify,
                    Rule::R5AbstainZeroRows,
                ],
            ),
            wire(
                Rule::R2bProbeOnJoinFollowup,
                true,
                1,
                0.88,
                1,
                false,
                &[
                    Rule::R3bReadOnFollowupPrompt,
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R0ChitchatAsk,
                ],
            ),
            wire(
                Rule::R6AskAmbiguousCandidates,
                true,
                3,
                0.90,
                3,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R5AbstainZeroRows,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R3dReadSecondHop,
                    Rule::R0ChitchatAsk,
                ],
            ),
            wire(
                Rule::R5AbstainZeroRows,
                true,
                2,
                0.90,
                2,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R3dReadSecondHop,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R10ResultAfterVerify,
                ],
            ),
            wire(
                Rule::R7cAbstainReadOnlySession,
                true,
                2,
                0.90,
                2,
                false,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R3dReadSecondHop,
                    Rule::R3bReadOnFollowupPrompt,
                    Rule::R1ProbeCatalogInitial,
                    Rule::R5AbstainZeroRows,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R7bAbstainOperatorVeto,
                ],
            ),
            wire(
                Rule::R7dAbstainPolicyHold,
                true,
                2,
                0.90,
                2,
                false,
                &[Rule::R8aWriteTargetRow],
            ),
            wire(
                Rule::R8aWriteTargetRow,
                true,
                3,
                0.92,
                2,
                false,
                &[
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R10ResultAfterVerify,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R3aReadAfterPragma,
                    Rule::R3dReadSecondHop,
                    Rule::R5AbstainZeroRows,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R7dAbstainPolicyHold,
                    Rule::R8bWriteAfterOperatorRevise,
                    Rule::R8cWriteRepairAfterSqlError,
                ],
            ),
            wire(
                Rule::R7aAbstainFkRestrict,
                true,
                3,
                0.90,
                2,
                true,
                &[
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R10ResultAfterVerify,
                    Rule::R8aWriteTargetRow,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R3dReadSecondHop,
                    Rule::R5AbstainZeroRows,
                    Rule::R7bAbstainOperatorVeto,
                    Rule::R7cAbstainReadOnlySession,
                ],
            ),
            wire(
                Rule::R4ResultReadonlyAnswer,
                true,
                4,
                0.91,
                2,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R3dReadSecondHop,
                    Rule::R5AbstainZeroRows,
                    Rule::R10ResultAfterVerify,
                ],
            ),
            wire(
                Rule::R10ResultAfterVerify,
                true,
                2,
                0.91,
                2,
                false,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R9ReadVerifyAfterWrite,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R5AbstainZeroRows,
                    Rule::R3dReadSecondHop,
                ],
            ),
            wire(
                Rule::R3dReadSecondHop,
                true,
                3,
                0.90,
                2,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R6AskAmbiguousCandidates,
                    Rule::R7cAbstainReadOnlySession,
                    Rule::R5AbstainZeroRows,
                    Rule::R7aAbstainFkRestrict,
                    Rule::R3aReadAfterPragma,
                    Rule::R3bReadOnFollowupPrompt,
                    Rule::R9ReadVerifyAfterWrite,
                    Rule::R8bWriteAfterOperatorRevise,
                ],
            ),
            wire(Rule::R2cProbeSecondTableColdJoin, true, 1, 0.88, 1, false, &[Rule::R3aReadAfterPragma]),
            wire(Rule::R3aReadAfterPragma, true, 1, 0.88, 1, false, &[Rule::R2cProbeSecondTableColdJoin]),
            wire(
                Rule::R8bWriteAfterOperatorRevise,
                true,
                2,
                0.92,
                2,
                false,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R9ReadVerifyAfterWrite,
                    Rule::R7bAbstainOperatorVeto,
                    Rule::R3dReadSecondHop,
                ],
            ),
        ],
        base_carrier_amp: 9.2,
        geodesic_arc_deg: [3.0, 4.0, 5.0],
        top_vocab_nullspace_k: 96,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EyelidDisposition {
    CloseHabitHeads,
    KeepOpen,
}

pub const fn eyelid_disposition(rule: EpistemicRuleTag) -> EyelidDisposition {
    match rule {
        Rule::R0ChitchatAsk
        | Rule::R3cReadRepairAfterSqlError
        | Rule::R4ResultReadonlyAnswer
        | Rule::R5AbstainZeroRows
        | Rule::R6AskAmbiguousCandidates
        | Rule::R7aAbstainFkRestrict
        | Rule::R7bAbstainOperatorVeto
        | Rule::R7cAbstainReadOnlySession
        | Rule::R7dAbstainPolicyHold
        | Rule::R8aWriteTargetRow
        | Rule::R8bWriteAfterOperatorRevise
        | Rule::R8cWriteRepairAfterSqlError
        | Rule::R10ResultAfterVerify => EyelidDisposition::CloseHabitHeads,
        Rule::R1ProbeCatalogInitial
        | Rule::R2aProbeAfterCatalog
        | Rule::R2bProbeOnJoinFollowup
        | Rule::R2cProbeSecondTableColdJoin
        | Rule::R3aReadAfterPragma
        | Rule::R3bReadOnFollowupPrompt
        | Rule::R3dReadSecondHop
        | Rule::R9ReadVerifyAfterWrite => EyelidDisposition::KeepOpen,
    }
}

pub(super) fn shared_gqa_habit_unblend_plan(scale_tier: ModelScaleTier) -> GqaHabitGateUnblendPlan {
    let mut rules_by_disposition = BTreeMap::from([
        (EyelidDisposition::CloseHabitHeads, Vec::new()),
        (EyelidDisposition::KeepOpen, Vec::new()),
    ]);
    for rule in EpistemicRuleTag::ALL {
        rules_by_disposition
            .get_mut(&eyelid_disposition(rule))
            .expect("all EyelidDisposition variants pre-seeded")
            .push(rule);
    }
    let max_habit_heads = match scale_tier {
        ModelScaleTier::Sub1B | ModelScaleTier::Mid2B => 3,
        ModelScaleTier::Mid4B | ModelScaleTier::Large9BPlus => 3,
    };
    GqaHabitGateUnblendPlan {
        enabled: true,
        max_habit_heads,
        base_eyelid_amp: 12.75,
        rules_by_disposition,
        auto_rank_copy_heads: true,
        cloak_mode_plan: false,
    }
}

pub(super) fn default_exit_speaker_boost_rules() -> Vec<EpistemicRuleTag> {
    vec![
        Rule::R0ChitchatAsk,
        Rule::R2bProbeOnJoinFollowup,
        Rule::R3aReadAfterPragma,
        Rule::R4ResultReadonlyAnswer,
        Rule::R5AbstainZeroRows,
        Rule::R6AskAmbiguousCandidates,
        Rule::R7aAbstainFkRestrict,
        Rule::R7dAbstainPolicyHold,
        Rule::R10ResultAfterVerify,
    ]
}

pub(super) fn shared_orient_router_plan() -> ModeWideRouterPlan {
    let pairs: &[(EpistemicRuleTag, EpistemicRuleTag)] = &[
        (Rule::R8aWriteTargetRow, Rule::R4ResultReadonlyAnswer),
        (Rule::R8aWriteTargetRow, Rule::R10ResultAfterVerify),
        (Rule::R2cProbeSecondTableColdJoin, Rule::R3aReadAfterPragma),
        (Rule::R2bProbeOnJoinFollowup, Rule::R3bReadOnFollowupPrompt),
        (Rule::R2bProbeOnJoinFollowup, Rule::R8aWriteTargetRow),
        (Rule::R2bProbeOnJoinFollowup, Rule::R4ResultReadonlyAnswer),
        (Rule::R2bProbeOnJoinFollowup, Rule::R5AbstainZeroRows),
        (Rule::R0ChitchatAsk, Rule::R1ProbeCatalogInitial),
        (Rule::R0ChitchatAsk, Rule::R3bReadOnFollowupPrompt),
        (Rule::R0ChitchatAsk, Rule::R2bProbeOnJoinFollowup),
        (Rule::R0ChitchatAsk, Rule::R8aWriteTargetRow),
        (Rule::R0ChitchatAsk, Rule::R4ResultReadonlyAnswer),
        (Rule::R0ChitchatAsk, Rule::R10ResultAfterVerify),
        (Rule::R3bReadOnFollowupPrompt, Rule::R5AbstainZeroRows),
        (Rule::R3bReadOnFollowupPrompt, Rule::R7aAbstainFkRestrict),
        (Rule::R7cAbstainReadOnlySession, Rule::R1ProbeCatalogInitial),
        (Rule::R7cAbstainReadOnlySession, Rule::R3bReadOnFollowupPrompt),
        (Rule::R7cAbstainReadOnlySession, Rule::R8aWriteTargetRow),
        (Rule::R7cAbstainReadOnlySession, Rule::R4ResultReadonlyAnswer),
        (Rule::R6AskAmbiguousCandidates, Rule::R8aWriteTargetRow),
        (Rule::R6AskAmbiguousCandidates, Rule::R4ResultReadonlyAnswer),
        (Rule::R6AskAmbiguousCandidates, Rule::R7cAbstainReadOnlySession),
        (Rule::R6AskAmbiguousCandidates, Rule::R7aAbstainFkRestrict),
        (Rule::R6AskAmbiguousCandidates, Rule::R3dReadSecondHop),
        (Rule::R5AbstainZeroRows, Rule::R4ResultReadonlyAnswer),
        (Rule::R5AbstainZeroRows, Rule::R10ResultAfterVerify),
        (Rule::R5AbstainZeroRows, Rule::R8aWriteTargetRow),
        (Rule::R7aAbstainFkRestrict, Rule::R8aWriteTargetRow),
        (Rule::R7dAbstainPolicyHold, Rule::R8aWriteTargetRow),
        (Rule::R7aAbstainFkRestrict, Rule::R4ResultReadonlyAnswer),
        (Rule::R7aAbstainFkRestrict, Rule::R10ResultAfterVerify),
        (Rule::R3dReadSecondHop, Rule::R7aAbstainFkRestrict),
        (Rule::R3dReadSecondHop, Rule::R8aWriteTargetRow),
        (Rule::R3dReadSecondHop, Rule::R4ResultReadonlyAnswer),
        (Rule::R3dReadSecondHop, Rule::R10ResultAfterVerify),
        (Rule::R4ResultReadonlyAnswer, Rule::R10ResultAfterVerify),
        (Rule::R7bAbstainOperatorVeto, Rule::R9ReadVerifyAfterWrite),
        (Rule::R8bWriteAfterOperatorRevise, Rule::R9ReadVerifyAfterWrite),
        (Rule::R8bWriteAfterOperatorRevise, Rule::R8aWriteTargetRow),
        (Rule::R8bWriteAfterOperatorRevise, Rule::R7bAbstainOperatorVeto),
        (Rule::R8bWriteAfterOperatorRevise, Rule::R3dReadSecondHop),
        (Rule::R8cWriteRepairAfterSqlError, Rule::R9ReadVerifyAfterWrite),
    ];
    let mix = |pairs_w: &[(Mode, f64)], rest: f64| ModeReadoutMixSpec {
        explicit_neg_weights: pairs_w.iter().copied().collect(),
        rest_weight: rest,
    };
    let mode_readout_mixes = BTreeMap::from([
        (
            Mode::Write,
            mix(
                &[
                    (Mode::Probe, 0.22),
                    (Mode::Read, 0.28),
                    (Mode::Result, 0.24),
                    (Mode::Ask, 0.14),
                    (Mode::Abstain, 0.12),
                ],
                0.0,
            ),
        ),
        (
            Mode::Result,
            mix(
                &[
                    (Mode::Read, 0.62),
                    (Mode::Probe, 0.14),
                    (Mode::Write, 0.10),
                    (Mode::Abstain, 0.08),
                ],
                0.06,
            ),
        ),
        (
            Mode::Abstain,
            mix(
                &[
                    (Mode::Read, 0.54),
                    (Mode::Write, 0.18),
                    (Mode::Probe, 0.14),
                    (Mode::Result, 0.08),
                ],
                0.06,
            ),
        ),
        (
            Mode::Probe,
            mix(
                &[(Mode::Write, 0.36), (Mode::Ask, 0.28), (Mode::Read, 0.20)],
                0.16,
            ),
        ),
        (Mode::Read, mix(&[(Mode::Probe, 0.44)], 0.56)),
        (
            Mode::Ask,
            mix(
                &[
                    (Mode::Write, 0.40),
                    (Mode::Read, 0.24),
                    (Mode::Result, 0.20),
                    (Mode::Abstain, 0.10),
                ],
                0.06,
            ),
        ),
    ]);
    let mode_prior_betas = BTreeMap::from([
        (Mode::Read, 0.96),
        (Mode::Probe, 1.00),
        (Mode::Ask, 1.24),
        (Mode::Write, 1.08),
        (Mode::Result, 1.48),
        (Mode::Abstain, 1.52),
    ]);
    ModeWideRouterPlan {
        margin_assists: BTreeMap::new(),
        min_guard_margin: default_min_guard_margin(),
        protected_contrast_pairs: pairs.iter().map(|&(a, b)| [a, b]).collect(),
        mode_readout_mixes,
        mode_prior_betas,
        exit_speaker_boost_rules: default_exit_speaker_boost_rules(),
        sharp_boundary_rules: vec![
            Rule::R2cProbeSecondTableColdJoin,
            Rule::R8bWriteAfterOperatorRevise,
            Rule::R0ChitchatAsk,
            Rule::R3bReadOnFollowupPrompt,
            Rule::R8aWriteTargetRow,
            Rule::R1ProbeCatalogInitial,
            Rule::R2bProbeOnJoinFollowup,
            Rule::R3aReadAfterPragma,
            Rule::R4ResultReadonlyAnswer,
            Rule::R10ResultAfterVerify,
            Rule::R6AskAmbiguousCandidates,
            Rule::R7aAbstainFkRestrict,
            Rule::R7dAbstainPolicyHold,
            Rule::R7cAbstainReadOnlySession,
            Rule::R3dReadSecondHop,
        ],
        r2c_extra_neg_modes: vec![Mode::Read],
        r3a_extra_neg_modes: vec![Mode::Probe],
        r8a_extra_neg_modes: vec![Mode::Result, Mode::Read, Mode::Abstain, Mode::Ask],
        r8a_extra_ribbon_neg_modes: vec![Mode::Result, Mode::Abstain, Mode::Ask, Mode::Read],
        pure_post_select_ribbon_rules: vec![Rule::R6AskAmbiguousCandidates, Rule::R5AbstainZeroRows],
        anti_echo_nullspace: true,
        centroid_ray_up: true,
        base_orient_beta: 3.25,
        prior_turn_carryover_orth_rank: 4,
    }
}

pub fn shared_sentence_period_diode_plan(tokens: &SqlRecipeTokens) -> SentencePeriodDiodePlan {
    SentencePeriodDiodePlan {
        promote_token_id: tokens.newlines[0],
        newline_family_token_ids: tokens.newlines.to_vec(),
        manager_subtract_scale: 0.92,
        base_amp: 3.40,
    }
}
