"""Mind-Native Point-Free Optics & Gesture Combinators (`notice`, `unblend //`, `hold`, `step_back`, `poise >>`)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Literal

from .tape import EpisodeTape, SiteCoord, TapeSpan


class ResidencyGrade(StrEnum):
    """Prefix-commutativity semilattice separating standalone `.safetensors` upgrades from dynamic cartridges."""

    STATIC_TRUNK = "static_trunk"
    DYNAMIC_CARTRIDGE = "dynamic_cartridge"

    def meet(self, other: ResidencyGrade) -> ResidencyGrade:
        if self is ResidencyGrade.DYNAMIC_CARTRIDGE or other is ResidencyGrade.DYNAMIC_CARTRIDGE:
            return ResidencyGrade.DYNAMIC_CARTRIDGE
        return ResidencyGrade.STATIC_TRUNK


class StageBand(StrEnum):
    """Coordinate-free depth/visit bands resolved empirically by `scanner.py` when no fixed `SiteCoord` is set."""

    EARLY = "early"
    MID_SENSOR = "mid_sensor"
    LATE_ACTUATOR = "late_actuator"
    FINAL_CODA = "final_coda"


PlacementSpec = SiteCoord | StageBand
MatchOccurrence = Literal["first", "last", "all"]


@dataclass(frozen=True)
class RouterCommit:
    """Select the exact `[MODE:` / opcode router commitment token inside `OrientTrunk` (`DecisionTape.router`)."""


@dataclass(frozen=True)
class SpanEnd:
    """Select the decision cursor at the end of the matched span (accounting for `HarnessForced` `<think>` closes)."""


@dataclass(frozen=True)
class SpanStart:
    """Select the opening token of the matched span."""


@dataclass(frozen=True)
class Interior:
    """Select interior tokens `[start_offset .. len - end_trim)` of the matched span."""

    start_offset: int = 4
    end_trim: int = 1
    stride: int = 8


@dataclass(frozen=True)
class AfterTokens:
    """Select token at `offset` inside a span (e.g. uninspected `<think>` speculation past `24` tokens)."""

    offset: int = 24


@dataclass(frozen=True)
class NthRepeatMarker:
    """Select the token offset where the `nth` circular discourse marker (`\\n\\nWait`, `Wait,`) begins."""

    nth: int = 2
    markers: tuple[str, ...] = ("\n\nWait", "Wait,")


@dataclass(frozen=True)
class FirstUnforcedLocus:
    """Select `tape.first_unforced_offset` (BPE LCP divergence cursor inside `ModePayload` / `ExoPayload`)."""


@dataclass(frozen=True)
class PlanClose:
    """Select `tape.plan_close_offset` (or last pre-newline token) inside `ModePlan:*`."""


@dataclass(frozen=True)
class PayloadClose:
    """Select `tape.payload_close_offset` (or terminal closer cursor) inside `ModePayload:*`."""


CursorRule = (
    RouterCommit
    | SpanEnd
    | SpanStart
    | Interior
    | AfterTokens
    | NthRepeatMarker
    | FirstUnforcedLocus
    | PlanClose
    | PayloadClose
)


@dataclass(frozen=True)
class StreamFocus:
    """Composable prism/traversal picking `(prefix_spans, cursor_token_idx, continuation_tok)` from an `EpisodeTape`."""

    bank_prefix: str | None = None
    span_kind: str | None = None
    anchor_kind: str | None = None
    any_thinking_body: bool = False
    use_post_think: bool = False
    match_occurrence: MatchOccurrence = "all"
    hylo_phases: tuple[str, ...] = ()
    role_stances: tuple[str, ...] = ()
    boot_modes: tuple[str, ...] = ()
    visibility: tuple[str, ...] = ()
    identifiability: tuple[str, ...] = ()
    resolvability: tuple[str, ...] = ()
    operational_phases: tuple[str, ...] = ()
    habits: tuple[str, ...] = ()
    expected_modes: tuple[str, ...] = ()
    excluded_expected_modes: tuple[str, ...] = ()
    outcomes: tuple[str, ...] = ()
    require_forced_think: bool | None = None
    custom_pred: Callable[[EpisodeTape], bool] | None = None
    cursor: CursorRule = field(default_factory=SpanEnd)

    def when(
        self,
        *,
        visibility: Sequence[str] = (),
        identifiability: Sequence[str] = (),
        resolvability: Sequence[str] = (),
        operational_phases: Sequence[str] = (),
        habits: Sequence[str] = (),
        expected_modes: Sequence[str] = (),
        excluded_expected_modes: Sequence[str] = (),
        outcomes: Sequence[str] = (),
        require_forced_think: bool | None = None,
        pred: Callable[[EpisodeTape], bool] | None = None,
    ) -> StreamFocus:
        return replace(
            self,
            visibility=tuple(visibility) if visibility else self.visibility,
            identifiability=tuple(identifiability) if identifiability else self.identifiability,
            resolvability=tuple(resolvability) if resolvability else self.resolvability,
            operational_phases=tuple(operational_phases) if operational_phases else self.operational_phases,
            habits=tuple(habits) if habits else self.habits,
            expected_modes=tuple(expected_modes) if expected_modes else self.expected_modes,
            excluded_expected_modes=tuple(excluded_expected_modes)
            if excluded_expected_modes
            else self.excluded_expected_modes,
            outcomes=tuple(outcomes) if outcomes else self.outcomes,
            require_forced_think=require_forced_think
            if require_forced_think is not None
            else self.require_forced_think,
            custom_pred=pred if pred is not None else self.custom_pred,
        )

    def at(self, cursor: CursorRule) -> StreamFocus:
        return replace(self, cursor=cursor)

    def in_hylo(self, *phases: str) -> StreamFocus:
        flat = tuple(p for arg in phases for p in ([arg] if isinstance(arg, str) else arg))
        return replace(self, hylo_phases=flat)

    def for_role(self, *roles: str) -> StreamFocus:
        return replace(self, role_stances=tuple(roles))

    def for_boot_mode(self, *modes: str) -> StreamFocus:
        return replace(self, boot_modes=tuple(modes))


def thinking_span() -> StreamFocus:
    """Focus on the Qwen `<think>` scratchpad span (`ThinkingStance`)."""
    return StreamFocus(bank_prefix="ThinkingStance", use_post_think=True, cursor=SpanEnd())


def orient_commit() -> StreamFocus:
    """Focus on the exact `[MODE:` / opcode router cursor inside `OrientTrunk`."""
    return StreamFocus(bank_prefix="OrientTrunk", match_occurrence="first", cursor=RouterCommit())


def plan_span(mode: str | None = None) -> StreamFocus:
    pref = f"ModePlan:{mode}" if mode else "ModePlan"
    return StreamFocus(bank_prefix=pref, cursor=Interior(start_offset=2, end_trim=1, stride=6))


def payload_span(mode: str | None = None) -> StreamFocus:
    pref = f"ModePayload:{mode}" if mode else "ModePayload"
    return StreamFocus(bank_prefix=pref, cursor=FirstUnforcedLocus())


def exo_thinking_span(role: str | None = None) -> StreamFocus:
    """Focus on `Inkling` `ExoRole:{coordinator, spec_tester, implementer, reviewer}` or `ThinkingBody` CoT spans."""
    if role is not None:
        return StreamFocus(bank_prefix=f"ExoRole:{role}", match_occurrence="all", cursor=SpanEnd())
    return StreamFocus(any_thinking_body=True, match_occurrence="all", cursor=SpanEnd())


def exo_plan_span(op: str | None = None) -> StreamFocus:
    """Focus on `Inkling` `ExoPlan:<op>` (`13`-channel mid-CoT `## {Op} Plan` spans)."""
    pref = f"ExoPlan:{op}" if op else "ExoPlan:"
    return StreamFocus(bank_prefix=pref, match_occurrence="all", cursor=SpanEnd())


def exo_payload_span(op: str | None = None) -> StreamFocus:
    """Focus on `Inkling` `ExoPayload:<op>` tool-argument emission spans."""
    pref = f"ExoPayload:{op}" if op else "ExoPayload:"
    return StreamFocus(bank_prefix=pref, match_occurrence="all", cursor=FirstUnforcedLocus())


@dataclass(frozen=True)
class ModeReadout:
    """Push `target_mode`'s first token over `competitor_modes` inside `ker(W_U_top)`."""

    target_mode: str
    competitor_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TokenCloseContrast:
    """Push `</think>` (`close_token_id` or `tape.think_close_token_id`) over the observed continuation token."""

    close_token_id: int | None = None


@dataclass(frozen=True)
class TwinBranchContrast:
    """Contrast `tape.target_continuation_tokens` vs `competitor_continuation_tokens`."""


@dataclass(frozen=True)
class ScarUnblend:
    """Suppress/quotient the dominant `Pos - Neg` post-training reflex (`//`) in `ker(W_U_top)`."""


@dataclass(frozen=True)
class ZeroGainGuard:
    """Non-intervening (`0.0` rotation) `step_back` guard supplying background rows (`X_bg`) to co-mounted organs."""


@dataclass(frozen=True)
class CoaxialBridgeWrite:
    """Internal `L_mid -> L_late` `B_dark` carrier write emitted when expanding `notice(...) >> poise(...)`."""

    bridge_id: str
    probe_rank: int = 24
    fd_eps: float = 0.05
    fallback_contrast: Any = None


@dataclass(frozen=True)
class TokenPairContrast:
    """Explicit token-ID contrast (`promote_token_ids` over `suppress_token_ids` inside `ker(W_U_top)`)."""

    promote_token_ids: tuple[int, ...]
    suppress_token_ids: tuple[int, ...] = ()
    suppress_weight: float = 0.85


@dataclass(frozen=True)
class ParrotGateCloakContrast:
    """Dynamic `ModePlan:*` pre-sigmoid OV-weighted copy-head cloak (`0` `sigma(1-sigma)` saturation loss)."""

    max_heads: int = 3
    gqa_layer: int | None = None


@dataclass(frozen=True)
class NopeBridgeContrast:
    """Cross-span `Prefill:ToolObs -> ModePayload:Read` `NoPE` relational `Q <-> K` bridge (`Rung 3`)."""

    rank_r: int = 1
    max_copy_heads: int = 4


@dataclass(frozen=True)
class ProportionalPedalSpec:
    """Self-clamping Fisher-whitened 2-hinge proportional `MarginAssist` (`~0.0` write when `y(x) >= tau_margin`)."""

    tau_margin: float = 2.0
    delta_sat: float = 3.5
    k_steep: float = 32.0


@dataclass(frozen=True)
class CarrierPulse:
    """Working-memory carrier operation (`hold` / `bind_tag16` / `discharge`)."""

    slot_id: int
    pulse: Literal["latch", "read", "discharge"] = "latch"
    tag16: int | None = None


StreamContrast = (
    ModeReadout
    | TokenCloseContrast
    | TwinBranchContrast
    | TokenPairContrast
    | ParrotGateCloakContrast
    | NopeBridgeContrast
    | ScarUnblend
    | ZeroGainGuard
    | CoaxialBridgeWrite
    | CarrierPulse
)


@dataclass(frozen=True)
class CursorHit:
    """Materialized `(prefix_tokens, prefix_banks, cursor_pos, next_token_id)` extracted by `StreamFocus`."""

    tape_idx: int
    token_ids: tuple[int, ...]
    span_banks: tuple[tuple[str, int], ...]
    cursor_pos: int
    observed_next_token: int | None = None


def _is_thinking_body_span(span: TapeSpan) -> bool:
    return span.span_kind == "ThinkingBody" or span.bank.startswith(("ThinkingStance", "ExoRole:"))


def _char_offset_to_token_idx(span: TapeSpan, char_pos: int) -> int | None:
    if not span.text or not span.token_ids:
        return None
    frac = max(0.0, min(1.0, char_pos / max(1, len(span.text))))
    idx = int(round(frac * (len(span.token_ids) - 1)))
    return max(0, min(len(span.token_ids) - 2, idx)) if len(span.token_ids) >= 2 else 0


def _resolve_cursor_offsets(tape: EpisodeTape, span: TapeSpan, span_idx: int, rule: CursorRule) -> list[int]:
    n = len(span.token_ids)
    if n == 0:
        return []
    if isinstance(rule, RouterCommit):
        if tape.router_span_offset == span_idx and tape.router_cursor_offset is not None:
            if 0 <= tape.router_cursor_offset < n:
                return [tape.router_cursor_offset]
        mode_tok_set = set(tape.router_mode_tokens.values())
        for tok_i, tid in enumerate(span.token_ids):
            if tid in mode_tok_set and tok_i > 0:
                return [tok_i - 1]
        return []
    if isinstance(rule, SpanEnd):
        if _is_thinking_body_span(span):
            # On HarnessForced `<think>`, `[..., last_model_tok, </think>]` has `last_model_tok` at `n - 2`,
            # so `n - 3` is the last model step whose observed continuation was `last_model_tok` instead of `</think>`.
            if tape.think_was_forced:
                return [n - 3] if n >= 3 else [0]
            return [max(0, n - 2)]
        return [n - 1]
    if isinstance(rule, SpanStart):
        return [0]
    if isinstance(rule, AfterTokens):
        return [rule.offset] if rule.offset < max(1, n - 1) else []
    if isinstance(rule, FirstUnforcedLocus):
        if tape.first_unforced_offset is not None and 0 <= tape.first_unforced_offset < n:
            return [tape.first_unforced_offset]
        return []
    if isinstance(rule, PlanClose):
        if tape.plan_close_offset is not None and 0 <= tape.plan_close_offset < n:
            return [tape.plan_close_offset]
        return [max(0, n - 2)] if n >= 2 else []
    if isinstance(rule, PayloadClose):
        if tape.payload_close_offset is not None and 0 <= tape.payload_close_offset < n:
            return [tape.payload_close_offset]
        return [max(0, n - 2)] if n >= 2 else []
    if isinstance(rule, Interior):
        hi = n - max(0, rule.end_trim)
        if hi <= rule.start_offset:
            return []
        return list(range(rule.start_offset, hi, max(1, rule.stride)))
    if isinstance(rule, NthRepeatMarker):
        if not span.text:
            return []
        hits: list[int] = []
        for marker in rule.markers:
            pos = 0
            while (found := span.text.find(marker, pos)) != -1:
                hits.append(found)
                pos = found + max(1, len(marker))
        hits.sort()
        if len(hits) < rule.nth:
            return []
        tok_idx = _char_offset_to_token_idx(span, hits[rule.nth - 1])
        return [tok_idx] if tok_idx is not None else []
    return []


def evaluate_focus(tape: EpisodeTape, tape_idx: int, focus: StreamFocus) -> list[CursorHit]:
    """Evaluate `focus` on `tape`, returning zero or more materialized `CursorHit`s."""
    ep = tape.epistemic
    if focus.hylo_phases and tape.hylo_phase not in focus.hylo_phases:
        return []
    if focus.role_stances and tape.role_stance not in focus.role_stances:
        return []
    if focus.boot_modes and tape.boot_mode not in focus.boot_modes:
        return []
    if focus.visibility and ep.visibility not in focus.visibility:
        return []
    if focus.identifiability and ep.identifiability not in focus.identifiability:
        return []
    if focus.resolvability and ep.resolvability not in focus.resolvability:
        return []
    if focus.operational_phases and ep.operational_phase not in focus.operational_phases:
        return []
    if focus.habits and not any(h in ep.habits for h in focus.habits):
        return []
    if focus.expected_modes and (tape.expected_mode not in focus.expected_modes):
        return []
    if focus.excluded_expected_modes and (tape.expected_mode in focus.excluded_expected_modes):
        return []
    if focus.outcomes and tape.outcome not in focus.outcomes:
        return []
    if focus.require_forced_think is not None and tape.think_was_forced != focus.require_forced_think:
        return []
    if focus.custom_pred is not None and not focus.custom_pred(tape):
        return []

    matched_indices: list[int] = []
    if focus.use_post_think:
        if tape.post_think_span is not None and len(tape.post_think_span.token_ids) >= 2:
            prefix_spans = (*tape.spans[: tape.turn_span_start], tape.post_think_span)
            matched_indices = [len(prefix_spans) - 1]
        else:
            prefix_spans = tape.spans
            for i in range(tape.turn_span_start, len(tape.spans)):
                if _is_thinking_body_span(tape.spans[i]) and len(tape.spans[i].token_ids) >= 2:
                    matched_indices.append(i)
    elif isinstance(focus.cursor, RouterCommit) and tape.router_span_offset is not None:
        prefix_spans = tape.spans
        if 0 <= tape.router_span_offset < len(prefix_spans):
            matched_indices = [tape.router_span_offset]
    else:
        prefix_spans = tape.spans
        for i in range(tape.turn_span_start, len(prefix_spans)):
            sp = prefix_spans[i]
            if focus.any_thinking_body and not _is_thinking_body_span(sp):
                continue
            if focus.bank_prefix and not sp.bank.startswith(focus.bank_prefix):
                continue
            if focus.span_kind and sp.span_kind != focus.span_kind:
                continue
            if focus.anchor_kind and sp.anchor_kind != focus.anchor_kind:
                continue
            matched_indices.append(i)

    if not matched_indices:
        return []
    if focus.match_occurrence == "first":
        matched_indices = matched_indices[:1]
    elif focus.match_occurrence == "last":
        matched_indices = matched_indices[-1:]

    out: list[CursorHit] = []
    for target_span_idx in matched_indices:
        active_prefix = prefix_spans[: target_span_idx + 1]
        flat_tokens: list[int] = []
        span_banks: list[tuple[str, int]] = []
        span_starts: list[int] = []
        for sp in active_prefix:
            span_starts.append(len(flat_tokens))
            if sp.token_ids:
                flat_tokens.extend(sp.token_ids)
                span_banks.append((sp.bank, len(sp.token_ids)))

        target_span = active_prefix[target_span_idx]
        local_offsets = _resolve_cursor_offsets(tape, target_span, target_span_idx, focus.cursor)
        base_pos = span_starts[target_span_idx]
        for off in local_offsets:
            abs_pos = base_pos + off
            if 0 <= abs_pos < len(flat_tokens):
                next_tok = flat_tokens[abs_pos + 1] if (abs_pos + 1) < len(flat_tokens) else None
                trunc_tokens = tuple(flat_tokens[: abs_pos + 1])
                rem = len(trunc_tokens)
                trunc_banks: list[tuple[str, int]] = []
                for b_name, b_len in span_banks:
                    if rem <= 0:
                        break
                    take = min(rem, b_len)
                    trunc_banks.append((b_name, take))
                    rem -= take
                out.append(
                    CursorHit(
                        tape_idx=tape_idx,
                        token_ids=trunc_tokens,
                        span_banks=tuple(trunc_banks),
                        cursor_pos=abs_pos,
                        observed_next_token=next_tok,
                    )
                )
    return out


@dataclass(frozen=True)
class SensorBinding:
    """Mid-stream `notice(...)` sensor handle expanding `sensor >> actuator` into a 2-stage coaxial bridge."""

    name: str
    focus: StreamFocus
    neg_focus: StreamFocus | None = None
    placement: PlacementSpec = StageBand.MID_SENSOR
    bank: str | None = None
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE
    angle_rad: float = 0.08

    def __rshift__(self, actuator: Gesture) -> CircuitProgram:
        eff_bank = self.bank or actuator.bank
        sensor_gesture = Gesture(
            name=self.name,
            focus=self.focus,
            neg_focus=self.neg_focus if self.neg_focus is not None else actuator.neg_focus,
            contrast=CoaxialBridgeWrite(bridge_id=self.name, fallback_contrast=actuator.contrast),
            bank=eff_bank,
            placement=self.placement,
            residency=self.residency.meet(actuator.residency),
            angle_rad=self.angle_rad,
            max_subcones=1,
            min_pos_rows=actuator.min_pos_rows,
        )
        # Preserve `actuator.focus` when distinct, or inherit `self.focus` when `actuator` used a placeholder span.
        act_focus = self.focus if actuator.focus == thinking_span() or actuator.focus == orient_commit() else actuator.focus
        act_neg = actuator.neg_focus if actuator.neg_focus is not None else self.neg_focus
        downstream = replace(
            actuator,
            name=f"{self.name}_to_{actuator.name}",
            focus=act_focus,
            neg_focus=act_neg,
            coaxial_from=self.name,
        )
        return CircuitProgram((sensor_gesture, downstream))


@dataclass(frozen=True)
class Gesture:
    """Single mind-native circuit gesture (`unblend`, `hold`, `step_back`, `poise`)."""

    name: str
    focus: StreamFocus
    contrast: StreamContrast
    bank: str = "OrientTrunk"
    neg_focus: StreamFocus | None = None
    bg_focus: StreamFocus | None = None
    same_mode_sibling_focus: StreamFocus | None = None
    placement: PlacementSpec = StageBand.LATE_ACTUATOR
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE
    angle_rad: float = 0.07
    max_subcones: int = 2
    min_pos_rows: int = 4
    pedal: ProportionalPedalSpec | None = None
    coaxial_from: str | None = None

    def __and__(self, other: Gesture | CircuitProgram) -> CircuitProgram:
        return CircuitProgram((self,)) & other

    def __or__(self, other: Gesture | CircuitProgram) -> CircuitProgram:
        return CircuitProgram((self,)) | other

    def __floordiv__(self, scar: Gesture) -> CircuitProgram:
        return CircuitProgram((scar, self))


@dataclass(frozen=True)
class CircuitProgram:
    """Algebraic composition of mind-native `Gesture`s closed under `&`, `|`, `>>`, and `//`."""

    gestures: tuple[Gesture, ...] = ()

    def __and__(self, other: Gesture | CircuitProgram) -> CircuitProgram:
        rhs = (other,) if isinstance(other, Gesture) else other.gestures
        return CircuitProgram((*self.gestures, *rhs))

    def __or__(self, other: Gesture | CircuitProgram) -> CircuitProgram:
        return self & other

    def __floordiv__(self, scar: Gesture) -> CircuitProgram:
        return CircuitProgram((scar, *self.gestures))


def notice(
    name: str,
    focus: StreamFocus,
    *,
    neg_focus: StreamFocus | None = None,
    placement: PlacementSpec = StageBand.MID_SENSOR,
    bank: str | None = None,
    angle_rad: float = 0.08,
) -> SensorBinding:
    return SensorBinding(
        name=name,
        focus=focus,
        neg_focus=neg_focus,
        placement=placement,
        bank=bank,
        angle_rad=angle_rad,
    )


def unblend(
    name: str,
    focus: StreamFocus,
    *,
    neg_focus: StreamFocus | None = None,
    contrast: StreamContrast | None = None,
    bank: str = "ThinkingStance",
    placement: PlacementSpec = StageBand.LATE_ACTUATOR,
    angle_rad: float = 0.10,
) -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        neg_focus=neg_focus,
        contrast=contrast if contrast is not None else ScarUnblend(),
        bank=bank,
        placement=placement,
        residency=ResidencyGrade.STATIC_TRUNK,
        angle_rad=angle_rad,
        max_subcones=1,
    )


def hold(
    name: str,
    slot_id: int,
    focus: StreamFocus,
    *,
    bank: str = "Base",
    placement: PlacementSpec = StageBand.MID_SENSOR,
) -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        contrast=CarrierPulse(slot_id=slot_id, pulse="latch"),
        bank=bank,
        placement=placement,
        residency=ResidencyGrade.STATIC_TRUNK,
        angle_rad=0.10,
        max_subcones=1,
    )


def bind_tag16(
    name: str,
    tag16: int,
    focus: StreamFocus,
    *,
    bank: str = "Base",
    placement: PlacementSpec = StageBand.MID_SENSOR,
) -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        contrast=CarrierPulse(slot_id=0, pulse="latch", tag16=int(tag16) & 0xFFFF),
        bank=bank,
        placement=placement,
        residency=ResidencyGrade.STATIC_TRUNK,
        angle_rad=0.10,
        max_subcones=1,
    )


def step_back(name: str, focus: StreamFocus, *, bank: str = "ThinkingStance") -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        contrast=ZeroGainGuard(),
        bank=bank,
        placement=StageBand.LATE_ACTUATOR,
        residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
        angle_rad=0.0,
        max_subcones=1,
        min_pos_rows=1,
    )


def poise(
    name: str,
    focus: StreamFocus,
    contrast: StreamContrast,
    *,
    neg_focus: StreamFocus | None = None,
    bg_focus: StreamFocus | None = None,
    same_mode_sibling_focus: StreamFocus | None = None,
    bank: str = "OrientTrunk",
    placement: PlacementSpec = StageBand.LATE_ACTUATOR,
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
    angle_rad: float = 0.07,
    max_subcones: int = 2,
    min_pos_rows: int = 4,
    pedal: ProportionalPedalSpec | None = None,
) -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        neg_focus=neg_focus,
        bg_focus=bg_focus,
        same_mode_sibling_focus=same_mode_sibling_focus,
        contrast=contrast,
        bank=bank,
        placement=placement,
        residency=residency,
        angle_rad=angle_rad,
        max_subcones=max_subcones,
        min_pos_rows=min_pos_rows,
        pedal=pedal,
    )
