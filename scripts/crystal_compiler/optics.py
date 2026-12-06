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


@dataclass(frozen=True)
class SpanEnd:
    """Select the final token of the matched span (e.g. `[MODE:` prefill cursor right before mode token)."""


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


CursorRule = SpanEnd | SpanStart | Interior | AfterTokens | NthRepeatMarker | FirstUnforcedLocus


@dataclass(frozen=True)
class StreamFocus:
    """Composable prism/traversal picking `(prefix_spans, cursor_token_idx, continuation_tok)` from an `EpisodeTape`."""

    bank_prefix: str | None = None
    span_kind: str | None = None
    use_post_think: bool = False
    before_bank: str | None = None
    hylo_phase: str | None = None
    visibility: tuple[str, ...] = ()
    identifiability: tuple[str, ...] = ()
    resolvability: tuple[str, ...] = ()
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

    def in_hylo(self, phase: str) -> StreamFocus:
        return replace(self, hylo_phase=phase)


def thinking_span() -> StreamFocus:
    """Focus on the live `<think>` scratchpad span (`ThinkingStance`)."""
    return StreamFocus(bank_prefix="ThinkingStance", use_post_think=True, cursor=SpanEnd())


def orient_commit() -> StreamFocus:
    """Focus on the cursor immediately preceding `OrientTrunk` mode-token emission (`[MODE:`)."""
    return StreamFocus(before_bank="OrientTrunk", cursor=SpanEnd())


def plan_span(mode: str | None = None) -> StreamFocus:
    """Focus on `ModePlan` (`\\nPlan: ...`)."""
    pref = f"ModePlan:{mode}" if mode else "ModePlan"
    return StreamFocus(bank_prefix=pref, cursor=Interior(start_offset=2, end_trim=1, stride=6))


def payload_span(mode: str | None = None) -> StreamFocus:
    """Focus on `ModePayload` / `ExoPayload`."""
    pref = f"ModePayload:{mode}" if mode else "ModePayload"
    return StreamFocus(bank_prefix=pref, cursor=FirstUnforcedLocus())


@dataclass(frozen=True)
class ModeReadout:
    """Push `target_mode`'s first token over `competitor_modes` inside `ker(W_U_top)` (or tangent readout)."""

    target_mode: str
    competitor_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TokenCloseContrast:
    """Push `</think>` (`close_token_id` or `tape.think_close_token_id`) over the observed continuation token."""

    close_token_id: int | None = None


@dataclass(frozen=True)
class TwinBranchContrast:
    """Contrast `tape.target_continuation_tokens` vs `competitor_continuation_tokens` (or sibling witness)."""


@dataclass(frozen=True)
class ScarUnblend:
    """Suppress/quotient the dominant `Pos - Neg` post-training reflex (`//`) in `ker(W_U_top)`."""


@dataclass(frozen=True)
class ZeroGainGuard:
    """Non-intervening (`0.0` rotation) `step_back` guard supplying background rows (`X_bg`) to co-mounted organs."""


@dataclass(frozen=True)
class CarrierPulse:
    """Working-memory carrier operation (`hold` / `bind_tag16` / `discharge`)."""

    slot_id: int
    pulse: Literal["latch", "read", "discharge"] = "latch"
    tag16: int | None = None


StreamContrast = ModeReadout | TokenCloseContrast | TwinBranchContrast | ScarUnblend | ZeroGainGuard | CarrierPulse


@dataclass(frozen=True)
class CursorHit:
    """Materialized `(prefix_tokens, prefix_banks, cursor_pos, next_token_id)` extracted by `StreamFocus`."""

    tape_idx: int
    token_ids: tuple[int, ...]
    span_banks: tuple[tuple[str, int], ...]
    cursor_pos: int
    observed_next_token: int | None = None


def _char_offset_to_token_idx(span: TapeSpan, char_pos: int) -> int | None:
    if not span.text or not span.token_ids:
        return None
    frac = max(0.0, min(1.0, char_pos / max(1, len(span.text))))
    idx = int(round(frac * (len(span.token_ids) - 1)))
    return max(0, min(len(span.token_ids) - 2, idx)) if len(span.token_ids) >= 2 else 0


def _resolve_cursor_offsets(tape: EpisodeTape, span: TapeSpan, rule: CursorRule) -> list[int]:
    n = len(span.token_ids)
    if n == 0:
        return []
    if isinstance(rule, SpanEnd):
        return [max(0, n - 2) if span.bank == "ThinkingStance" and n >= 2 else n - 1]
    if isinstance(rule, SpanStart):
        return [0]
    if isinstance(rule, AfterTokens):
        return [rule.offset] if rule.offset < max(1, n - 1) else []
    if isinstance(rule, FirstUnforcedLocus):
        if tape.first_unforced_offset is not None and 0 <= tape.first_unforced_offset < n:
            return [tape.first_unforced_offset]
        return [0]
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
    if focus.hylo_phase is not None and tape.hylo_phase != focus.hylo_phase:
        return []
    if focus.visibility and ep.visibility not in focus.visibility:
        return []
    if focus.identifiability and ep.identifiability not in focus.identifiability:
        return []
    if focus.resolvability and ep.resolvability not in focus.resolvability:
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

    if focus.use_post_think:
        if tape.post_think_span is None or len(tape.post_think_span.token_ids) < 2:
            return []
        prefix_spans = (*tape.spans[: tape.turn_span_start], tape.post_think_span)
        target_span_idx = len(prefix_spans) - 1
    elif focus.before_bank is not None:
        target_span_idx = -1
        for i in range(tape.turn_span_start, len(tape.spans)):
            if tape.spans[i].bank.startswith(focus.before_bank) and i > 0:
                target_span_idx = i - 1
                break
        if target_span_idx < 0:
            return []
        prefix_spans = tape.spans[: target_span_idx + 2]
    else:
        target_span_idx = -1
        for i in range(tape.turn_span_start, len(tape.spans)):
            sp = tape.spans[i]
            if focus.bank_prefix and not sp.bank.startswith(focus.bank_prefix):
                continue
            if focus.span_kind and sp.span_kind != focus.span_kind:
                continue
            target_span_idx = i
            break
        if target_span_idx < 0:
            return []
        prefix_spans = tape.spans[: target_span_idx + 1]

    flat_tokens: list[int] = []
    span_banks: list[tuple[str, int]] = []
    span_starts: list[int] = []
    for sp in prefix_spans:
        span_starts.append(len(flat_tokens))
        if sp.token_ids:
            flat_tokens.extend(sp.token_ids)
            span_banks.append((sp.bank, len(sp.token_ids)))

    target_span = prefix_spans[target_span_idx]
    local_offsets = _resolve_cursor_offsets(tape, target_span, focus.cursor)
    base_pos = span_starts[target_span_idx]
    out: list[CursorHit] = []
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
    """Mid-stream `notice(...)` sensor handle ready to chain into `>> poise(...)` or `>> hold(...)`."""

    name: str
    focus: StreamFocus
    neg_focus: StreamFocus | None = None
    placement: PlacementSpec = StageBand.MID_SENSOR

    def __rshift__(self, actuator: Gesture) -> Gesture:
        return replace(
            actuator,
            name=f"{self.name}_to_{actuator.name}",
            focus=self.focus,
            neg_focus=self.neg_focus if self.neg_focus is not None else actuator.neg_focus,
            sensor_placement=self.placement,
        )


@dataclass(frozen=True)
class Gesture:
    """Single mind-native circuit gesture (`unblend`, `hold`, `step_back`, `poise`)."""

    name: str
    focus: StreamFocus
    contrast: StreamContrast
    bank: str = "OrientTrunk"
    neg_focus: StreamFocus | None = None
    bg_focus: StreamFocus | None = None
    placement: PlacementSpec = StageBand.LATE_ACTUATOR
    sensor_placement: PlacementSpec | None = None
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE
    angle_rad: float = 0.12
    max_subcones: int = 2
    min_pos_rows: int = 4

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
) -> SensorBinding:
    return SensorBinding(name=name, focus=focus, neg_focus=neg_focus, placement=placement)


def unblend(
    name: str,
    focus: StreamFocus,
    *,
    neg_focus: StreamFocus | None = None,
    contrast: StreamContrast | None = None,
    bank: str = "ThinkingStance",
    placement: PlacementSpec = StageBand.LATE_ACTUATOR,
    angle_rad: float = 0.11,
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
    bank: str = "OrientTrunk",
    placement: PlacementSpec = StageBand.LATE_ACTUATOR,
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
    angle_rad: float = 0.12,
    max_subcones: int = 2,
    min_pos_rows: int = 4,
) -> Gesture:
    return Gesture(
        name=name,
        focus=focus,
        neg_focus=neg_focus,
        bg_focus=bg_focus,
        contrast=contrast,
        bank=bank,
        placement=placement,
        residency=residency,
        angle_rad=angle_rad,
        max_subcones=max_subcones,
        min_pos_rows=min_pos_rows,
    )
