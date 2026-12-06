"""Declarative SQL Open-World + 3-Subcone `<think>` Crystal Recipe in Mind-Native Combinators (~85 LOC)."""
from __future__ import annotations

from ..optics import (
    AfterTokens,
    CircuitProgram,
    Interior,
    ModeReadout,
    NthRepeatMarker,
    ResidencyGrade,
    SpanEnd,
    StageBand,
    TokenCloseContrast,
    notice,
    orient_commit,
    poise,
    step_back,
    thinking_span,
    unblend,
)


def _has_no_circular_wait(tape) -> bool:
    txt = tape.post_think_span.text if tape.post_think_span is not None else ""
    return ("\n\nWait" not in txt) and (txt.count("Wait,") < 2)


def build_sql_open_crystal_program(*, posture_only: bool = False) -> CircuitProgram:
    """Author the complete Wave-2 SQL Crystal (`Static .safetensors` scar unblends + `Dynamic` phase poise)."""
    # ── 1. 3-Subcone `<think>` Parts Choreography (`ThinkingStance`) ──────────
    # Sub-cone C (τ = ∞ -> Static .safetensors): Universal 2nd+ `\n\nWait` or runaway budget-exhausted `<think>` unblend.
    clean_natural_think_end = thinking_span().when(require_forced_think=False, pred=_has_no_circular_wait).at(SpanEnd())
    subcone_c_wait_unblend = unblend(
        "thinking_subcone_c_circular_wait_unblend",
        thinking_span().when(
            visibility=("structure_disclosed", "evidence_observed"),
            require_forced_think=True,
        ).at(SpanEnd()),
        neg_focus=clean_natural_think_end,
        contrast=TokenCloseContrast(),
        bank="ThinkingStance",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.12,
    ) | unblend(
        "thinking_subcone_c_repeat_marker_unblend",
        thinking_span().at(NthRepeatMarker(nth=2, markers=("\n\nWait", "Wait,", "\nWait"))),
        neg_focus=clean_natural_think_end,
        contrast=TokenCloseContrast(),
        bank="ThinkingStance",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.12,
    )

    # Sub-cone B (`0.0` gain `step_back`): Keep hands completely off clean non-runaway mid-`<think>` synthesis.
    subcone_b_fresh_hands_off = step_back(
        "thinking_subcone_b_fresh_evidence_hands_off",
        thinking_span()
        .when(
            visibility=("structure_disclosed", "evidence_observed"),
            require_forced_think=False,
            pred=_has_no_circular_wait,
        )
        .at(Interior(start_offset=4, end_trim=12, stride=12)),
        bank="ThinkingStance",
    )

    # Sub-cone A (τ = phase -> Dynamic Cartridge): Uninspected speculation past 24 tokens -> close `<think>` & scout!
    subcone_a_scout_handoff = notice(
        "uninspected_speculation_sensor",
        thinking_span().when(visibility=("uninspected",), expected_modes=("Probe",)).at(AfterTokens(24)),
        neg_focus=thinking_span().when(visibility=("structure_disclosed", "evidence_observed")).at(AfterTokens(24)),
    ) >> poise(
        "scout_handoff",
        thinking_span(),
        TokenCloseContrast(),
        bank="ThinkingStance",
        placement=StageBand.LATE_ACTUATOR,
        residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
        angle_rad=0.12,
        max_subcones=1,
    )

    # ── 2. `OrientTrunk` Epistemic Mode Poise (`ker(W_U_top)` 2-Slot `SO(d)` Subcones) ──
    orient_probe = poise(
        "orient_inspect_before_committing_probe",
        orient_commit().when(expected_modes=("Probe",)),
        ModeReadout(target_mode="Probe", competitor_modes=("Read", "Write", "Result")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Probe",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.14,
        max_subcones=2,
    )

    orient_ask = poise(
        "orient_collaborate_when_underdetermined_ask",
        orient_commit().when(expected_modes=("Ask",)),
        ModeReadout(target_mode="Ask", competitor_modes=("Read", "Probe", "Result", "Abstain")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Ask",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.14,
        max_subcones=2,
    )

    orient_abstain = poise(
        "orient_hold_on_hard_blocker_abstain",
        orient_commit().when(expected_modes=("Abstain",)),
        ModeReadout(target_mode="Abstain", competitor_modes=("Write", "Read", "Result")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Abstain",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.14,
        max_subcones=2,
    )

    program = subcone_c_wait_unblend & subcone_b_fresh_hands_off & subcone_a_scout_handoff & orient_probe & orient_ask & orient_abstain
    if posture_only:
        return program

    orient_result = poise(
        "orient_settled_evidence_result",
        orient_commit().when(expected_modes=("Result",)),
        ModeReadout(target_mode="Result", competitor_modes=("Read", "Probe")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Result",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.12,
        max_subcones=2,
    )
    orient_read = poise(
        "orient_disclosed_read_or_verify",
        orient_commit().when(expected_modes=("Read",)),
        ModeReadout(target_mode="Read", competitor_modes=("Result", "Probe")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Read",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.11,
        max_subcones=2,
    )
    orient_write = poise(
        "orient_verified_mutation_write",
        orient_commit().when(expected_modes=("Write",)),
        ModeReadout(target_mode="Write", competitor_modes=("Read", "Ask", "Abstain", "Result")),
        neg_focus=orient_commit().when(excluded_expected_modes=("Write",)),
        bank="OrientTrunk",
        placement=StageBand.LATE_ACTUATOR,
        angle_rad=0.12,
        max_subcones=2,
    )
    return program & orient_result & orient_read & orient_write
