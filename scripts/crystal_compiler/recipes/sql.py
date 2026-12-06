"""Compositional 3-axis EpistemicSnap SQL Crystal recipe across Rungs 1-3."""
from __future__ import annotations

from typing import Literal

from ..optics import (
    AfterTokens,
    CircuitProgram,
    Interior,
    ModeReadout,
    NopeBridgeContrast,
    NthRepeatMarker,
    ParrotGateCloakContrast,
    PlanClose,
    ProportionalPedalSpec,
    ResidencyGrade,
    SpanEnd,
    SpanStart,
    StageBand,
    TokenCloseContrast,
    TwinBranchContrast,
    notice,
    orient_commit,
    payload_span,
    plan_span,
    poise,
    step_back,
    thinking_span,
    unblend,
)

SqlCrystalRung = Literal["r1_thinking_3subcone", "r2_core_crystal", "r3_with_nope"]
VALID_SQL_CRYSTAL_RUNGS: tuple[SqlCrystalRung, ...] = (
    "r1_thinking_3subcone",
    "r2_core_crystal",
    "r3_with_nope",
)
SQL_PLAN_MODES: tuple[str, ...] = ("Probe", "Read", "Result", "Ask", "Abstain", "Write")


def _has_no_circular_wait(tape) -> bool:
    txt = tape.post_think_span.text if tape.post_think_span is not None else ""
    return ("\n\nWait" not in txt) and (txt.count("Wait,") < 2)


def build_sql_open_crystal_program(
    rung: SqlCrystalRung = "r2_core_crystal",
    *,
    posture_only: bool = False,
) -> CircuitProgram:
    """Author the compositional SQL Crystal (`r1_thinking_3subcone`, `r2_core_crystal`, `r3_with_nope`)."""
    eff_rung: SqlCrystalRung = "r1_thinking_3subcone" if posture_only else rung
    if eff_rung not in VALID_SQL_CRYSTAL_RUNGS:
        raise ValueError(
            f"Unsupported SQL crystal rung {eff_rung!r}; expected one of {VALID_SQL_CRYSTAL_RUNGS}"
        )

    # -- Rung 1: 3-Subcone `<think>` Parts Choreography (`ThinkingStance` ONLY) --
    # Sub-cone A: Coaxial mid-sensor -> late-actuator handoff when uninspected speculation passes 24 tokens.
    subcone_a_scout_handoff = notice(
        "uninspected_speculation_sensor",
        thinking_span().when(visibility=("uninspected",)).at(AfterTokens(24)),
        neg_focus=thinking_span().when(visibility=("partial_schema", "structure_disclosed", "evidence_observed")).at(AfterTokens(24)),
        bank="ThinkingStance",
        angle_rad=0.09,
    ) >> poise(
        "scout_handoff",
        thinking_span(),
        TokenCloseContrast(),
        bank="ThinkingStance",
        placement=StageBand.LATE_ACTUATOR,
        residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
        angle_rad=0.09,
        max_subcones=1,
    )

    # Sub-cone B: Zero-gain hands-off guard on clean non-forced disclosed/observed interior `<think>`.
    clean_natural_think_end = thinking_span().when(require_forced_think=False, pred=_has_no_circular_wait).at(SpanEnd())
    subcone_b_fresh_hands_off = step_back(
        "thinking_subcone_b_fresh_evidence_hands_off",
        thinking_span()
        .when(
            visibility=("partial_schema", "structure_disclosed", "evidence_observed"),
            require_forced_think=False,
            pred=_has_no_circular_wait,
        )
        .at(Interior(start_offset=2, end_trim=2, stride=8)),
        bank="ThinkingStance",
    )

    # Sub-cone C: Static `.safetensors` scar unblend on 2nd+ circular `Wait` marker.
    subcone_c_wait_unblend = unblend(
        "thinking_subcone_c_repeat_marker_unblend",
        thinking_span().at(NthRepeatMarker(nth=2, markers=("\n\nWait", "Wait,", "\nWait"))),
        neg_focus=clean_natural_think_end,
        contrast=TokenCloseContrast(),
        bank="ThinkingStance",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.09,
    )

    program = subcone_a_scout_handoff & subcone_b_fresh_hands_off & subcone_c_wait_unblend
    if eff_rung == "r1_thinking_3subcone":
        return program

    # -- Rung 2: Coaxial 2-Hinge Proportional `OrientTrunk` + `ModePlan:*` + `ModePayload:Probe` --
    orient_pedal = ProportionalPedalSpec(tau_margin=1.8, delta_sat=3.5, k_steep=12.0)
    cold_probe_focus = orient_commit().when(visibility=("uninspected",), expected_modes=("Probe",))
    partial_probe_focus = orient_commit().when(visibility=("partial_schema",), expected_modes=("Probe",))
    non_probe_focus = orient_commit().when(excluded_expected_modes=("Probe",))

    orient_cold_probe = notice(
        "orient_cold_probe_sensor",
        cold_probe_focus,
        neg_focus=non_probe_focus,
        bank="OrientTrunk",
        angle_rad=0.065,
    ) >> poise(
        "orient_cold_probe",
        cold_probe_focus,
        ModeReadout("Probe", ("Read", "Write", "Result", "Ask", "Abstain")),
        neg_focus=non_probe_focus,
        same_mode_sibling_focus=partial_probe_focus,
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.065,
        max_subcones=3,
        pedal=orient_pedal,
    )

    orient_partial_schema_probe = poise(
        "orient_partial_schema_probe",
        partial_probe_focus,
        ModeReadout("Probe", ("Read", "Write", "Result", "Ask", "Abstain")),
        neg_focus=non_probe_focus,
        same_mode_sibling_focus=cold_probe_focus,
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.065,
        max_subcones=3,
        pedal=orient_pedal,
    )

    orient_settled_result = poise(
        "orient_settled_result",
        orient_commit().when(expected_modes=("Result",)),
        ModeReadout("Result", ("Abstain", "Ask", "Read", "Probe")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Result",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.085,
        max_subcones=3,
        pedal=orient_pedal,
    )

    orient_disclosed_read = poise(
        "orient_disclosed_read",
        orient_commit().when(expected_modes=("Read",)),
        ModeReadout("Read", ("Probe", "Result", "Write")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Read",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.07,
        max_subcones=4,
        pedal=orient_pedal,
    )

    orient_clarify_ask = poise(
        "orient_clarify_ask",
        orient_commit().when(expected_modes=("Ask",)),
        ModeReadout("Ask", ("Read", "Result", "Probe", "Abstain")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Ask",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.065,
        max_subcones=3,
        pedal=orient_pedal,
    )

    orient_blocked_hold = poise(
        "orient_blocked_hold",
        orient_commit().when(expected_modes=("Abstain",)),
        ModeReadout("Abstain", ("Result", "Write", "Read", "Ask")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Abstain",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.065,
        max_subcones=5,
        pedal=orient_pedal,
    )

    orient_mutation_write = poise(
        "orient_mutation_write",
        orient_commit().when(expected_modes=("Write",)),
        ModeReadout("Write", ("Read", "Abstain", "Ask", "Result")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Write",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.07,
        max_subcones=3,
        pedal=orient_pedal,
    )

    plan_parrot_cloak = poise(
        "mode_plan_probe_parrot_cloak",
        plan_span("Probe")
        .when(visibility=("partial_schema", "structure_disclosed", "evidence_observed"))
        .at(Interior(start_offset=1, end_trim=1, stride=6)),
        ParrotGateCloakContrast(max_heads=3),
        neg_focus=payload_span("Read"),
        bg_focus=plan_span("Probe").when(visibility=("uninspected",)).at(Interior(start_offset=1, end_trim=1, stride=6)),
        bank="ModePlan:Probe",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.10,
        max_subcones=1,
        min_pos_rows=2,
    )

    plan_read_parrot_cloak = poise(
        "mode_plan_read_parrot_cloak",
        plan_span("Read")
        .when(visibility=("evidence_observed",))
        .at(Interior(start_offset=1, end_trim=1, stride=6)),
        ParrotGateCloakContrast(max_heads=3),
        neg_focus=payload_span("Read"),
        bg_focus=plan_span("Read")
        .when(visibility=("partial_schema", "structure_disclosed"))
        .at(Interior(start_offset=1, end_trim=1, stride=6)),
        bank="ModePlan:Read",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.10,
        max_subcones=1,
        min_pos_rows=2,
    )

    plan_close_program = CircuitProgram(
        tuple(
            poise(
                f"mode_plan_{mode.lower()}_close_newline",
                plan_span(mode).at(PlanClose()),
                TokenCloseContrast(close_token_id=198),
                neg_focus=plan_span().at(SpanStart()),
                bg_focus=plan_span(mode).at(Interior(start_offset=0, end_trim=2, stride=3)),
                bank=f"ModePlan:{mode}",
                placement=StageBand.LATE_ACTUATOR,
                angle_rad=0.08,
                max_subcones=1,
                min_pos_rows=2,
            )
            for mode in SQL_PLAN_MODES
        )
    )

    payload_probe_anti_echo = poise(
        "mode_payload_probe_describe_over_show",
        payload_span("Probe").when(visibility=("partial_schema", "structure_disclosed", "evidence_observed")),
        TwinBranchContrast(),
        neg_focus=payload_span("Probe").when(visibility=("uninspected",)),
        bank="ModePayload:Probe",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.09,
        max_subcones=2,
        min_pos_rows=2,
    )

    program = (
        program
        & orient_cold_probe
        & orient_partial_schema_probe
        & orient_settled_result
        & orient_disclosed_read
        & orient_clarify_ask
        & orient_blocked_hold
        & orient_mutation_write
        & plan_parrot_cloak
        & plan_read_parrot_cloak
        & plan_close_program
        & payload_probe_anti_echo
    )

    if eff_rung == "r3_with_nope":
        nope_bridge = poise(
            "sql_schema_nope_bridge",
            payload_span("Read"),
            NopeBridgeContrast(rank_r=1),
            bank="ModePayload:Read",
            placement=StageBand.LATE_ACTUATOR,
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            angle_rad=0.10,
            max_subcones=1,
            min_pos_rows=1,
        )
        program = program & nope_bridge

    return program
