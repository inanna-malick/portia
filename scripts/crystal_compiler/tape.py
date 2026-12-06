"""Plain, plan-free `EpisodeTape` & `SiteCoord` schema unifying Qwen SQL/Quant and Inkling 48-visit Exo."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

FoldKind = Literal["fit", "guard"]
QWEN35_THINK_CLOSE_TOKEN_ID: int = 248069


@dataclass(frozen=True)
class SiteCoord:
    """Canonical `ADR-03` site coordinate (`"17"` for pass 0 / feed-forward, `"17@1"` / `"17@2"` for loop passes >= 1)."""

    layer: int
    visit: int | None = None
    pass_scale: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or not (0 <= self.layer < 1024):
            raise ValueError(f"SiteCoord.layer must be int in [0, 1024), got {self.layer!r}")
        if self.visit is not None:
            if isinstance(self.visit, bool) or not isinstance(self.visit, int) or not (0 <= self.visit < 64):
                raise ValueError(f"SiteCoord.visit must be int in [0, 64), got {self.visit!r}")
            # ADR-03 canonicalization: pass 0 is always represented as `visit=None` (`"17"`, never `"17@0"`).
            if self.visit == 0:
                object.__setattr__(self, "visit", None)
        if self.pass_scale is not None:
            if len(self.pass_scale) != 3:
                raise ValueError(f"SiteCoord.pass_scale must have length 3, got {self.pass_scale!r}")
            object.__setattr__(self, "pass_scale", tuple(float(x) for x in self.pass_scale))

    @property
    def wire_key(self) -> str:
        return f"{self.layer}@{self.visit}" if self.visit is not None else str(self.layer)

    @classmethod
    def parse(cls, raw: SiteCoord | str | int, *, pass_scale: tuple[float, float, float] | None = None) -> SiteCoord:
        if isinstance(raw, SiteCoord):
            return cls(raw.layer, raw.visit, pass_scale if pass_scale is not None else raw.pass_scale)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return cls(layer=raw, pass_scale=pass_scale)
        txt = str(raw).strip()
        if "@" in txt:
            layer_s, visit_s = txt.split("@", 1)
            return cls(layer=int(layer_s), visit=int(visit_s), pass_scale=pass_scale)
        return cls(layer=int(txt), pass_scale=pass_scale)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"layer": self.layer}
        if self.visit is not None:
            out["visit"] = self.visit
        if self.pass_scale is not None:
            out["pass_scale"] = list(self.pass_scale)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | str | int) -> SiteCoord:
        if not isinstance(data, Mapping):
            return cls.parse(data)
        ps = data.get("pass_scale")
        return cls(
            layer=int(data["layer"]),
            visit=int(data["visit"]) if data.get("visit") is not None else None,
            pass_scale=(float(ps[0]), float(ps[1]), float(ps[2])) if ps is not None else None,
        )


@dataclass(frozen=True)
class EpistemicSnap:
    """Domain-universal 3-axis epistemic coordinates (`visibility x identifiability/resolvability x operational_phase`)."""

    visibility: str = "uninspected"
    identifiability: str = "point_settled"
    resolvability: str = "tool_reachable"
    operational_phase: str = "evidence_evaluation"
    habits: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "habits", tuple(str(h) for h in self.habits))


@dataclass(frozen=True)
class RelationalSpanBinding:
    """Flat-prefix token coordinates for one `NoPE` (`DDL key <-> SELECT query` vs same-DDL `decoys`) match."""

    table: str
    column: str
    ddl_token_ids: tuple[int, ...]
    ddl_span_banks: tuple[tuple[str, int], ...]
    ddl_cursor_pos: int
    query_token_ids: tuple[int, ...]
    query_span_banks: tuple[tuple[str, int], ...]
    query_cursor_pos: int
    decoy_cursors: tuple[tuple[tuple[int, ...], tuple[tuple[str, int], ...], int], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "ddl_token_ids", tuple(int(t) for t in self.ddl_token_ids))
        object.__setattr__(self, "ddl_span_banks", tuple((str(b), int(n)) for b, n in self.ddl_span_banks))
        object.__setattr__(self, "query_token_ids", tuple(int(t) for t in self.query_token_ids))
        object.__setattr__(self, "query_span_banks", tuple((str(b), int(n)) for b, n in self.query_span_banks))
        object.__setattr__(
            self,
            "decoy_cursors",
            tuple(
                (tuple(int(t) for t in tids), tuple((str(b), int(n)) for b, n in sbanks), int(cpos))
                for tids, sbanks, cpos in self.decoy_cursors
            ),
        )


@dataclass(frozen=True)
class TapeSpan:
    """Single contiguous bank-scoped token span in an episode trajectory."""

    bank: str
    token_ids: tuple[int, ...]
    span_kind: str = "span"
    text: str = ""
    anchor_kind: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_ids", tuple(int(t) for t in self.token_ids))


@dataclass(frozen=True)
class SiblingBranchWitness:
    """Counterfactual sibling suffix (`ΔPrefix = 0` or Hamming-1 shrunk witness) from the same prefix."""

    alt_token_ids: tuple[int, ...]
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "alt_token_ids", tuple(int(t) for t in self.alt_token_ids))


@dataclass(frozen=True)
class EpisodeTape:
    """Immutable, compiler-plan-free recorded trajectory turn for Qwen SQL/Quant and Inkling Exo.

    `repo_group_id` governs world/repository-disjoint `Fit ⊥ Guard` splitting and within-role centering.
    `pair_group_id` (`None` unless part of a matched `ΔPrefix = 0` / Hamming-1 counterfactual twin fork)
    groups matched pass/fail twin branches for `G_pair` covariance whitening without pooling `Pos` vs `Neg`
    across unrelated turns.
    """

    tape_id: str
    world_id: str
    fold: FoldKind
    spans: tuple[TapeSpan, ...]
    repo_group_id: str = ""
    pair_group_id: str | None = None
    turn_span_start: int = 0
    router_span_offset: int | None = None
    router_cursor_offset: int | None = None
    actor_id: str = "root"
    role_stance: str | None = None
    boot_mode: str | None = None
    hylo_phase: str | None = None
    epistemic: EpistemicSnap = field(default_factory=EpistemicSnap)
    expected_mode: str | None = None
    observed_mode: str | None = None
    allowed_modes: tuple[str, ...] = ()
    router_mode_tokens: dict[str, int] = field(default_factory=dict)
    post_think_span: TapeSpan | None = None
    think_close_token_id: int | None = None
    think_was_forced: bool = False
    outcome: str = "ok"
    rule_tag: str = ""
    access_mode: str = "read_write"
    zero_row_read: bool = False
    result_is_empty_fork: bool | None = None
    router_competitor_token_id: int | None = None
    plan_close_offset: int | None = None
    plan_competitor_tokens: tuple[int, ...] = ()
    payload_close_offset: int | None = None
    payload_close_competitor_tokens: tuple[int, ...] = ()
    first_unforced_offset: int | None = None
    target_continuation_tokens: tuple[int, ...] = ()
    competitor_continuation_tokens: tuple[int, ...] = ()
    sibling_witnesses: tuple[SiblingBranchWitness, ...] = ()
    relational_bindings: tuple[RelationalSpanBinding, ...] = ()

    def __post_init__(self) -> None:
        if self.fold not in ("fit", "guard"):
            raise ValueError(f"EpisodeTape.fold must be 'fit' or 'guard', got {self.fold!r}")
        wid = str(self.world_id)
        object.__setattr__(self, "world_id", wid)
        if not self.repo_group_id:
            object.__setattr__(self, "repo_group_id", f"world_{wid}")
        object.__setattr__(self, "spans", tuple(self.spans))
        object.__setattr__(self, "allowed_modes", tuple(str(m) for m in self.allowed_modes))
        object.__setattr__(self, "router_mode_tokens", {str(k): int(v) for k, v in self.router_mode_tokens.items()})
        object.__setattr__(self, "plan_competitor_tokens", tuple(int(t) for t in self.plan_competitor_tokens))
        object.__setattr__(
            self, "payload_close_competitor_tokens", tuple(int(t) for t in self.payload_close_competitor_tokens)
        )
        object.__setattr__(self, "target_continuation_tokens", tuple(int(t) for t in self.target_continuation_tokens))
        object.__setattr__(
            self, "competitor_continuation_tokens", tuple(int(t) for t in self.competitor_continuation_tokens)
        )
        object.__setattr__(self, "sibling_witnesses", tuple(self.sibling_witnesses))
        object.__setattr__(self, "relational_bindings", tuple(self.relational_bindings))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeTape:
        ep_raw = data.get("epistemic") or {}
        pt_raw = data.get("post_think_span")
        wid = str(data["world_id"])
        return cls(
            tape_id=str(data["tape_id"]),
            world_id=wid,
            fold="guard" if data.get("fold") == "guard" else "fit",
            repo_group_id=str(data.get("repo_group_id") or f"world_{wid}"),
            pair_group_id=str(data["pair_group_id"]) if data.get("pair_group_id") is not None else None,
            spans=tuple(TapeSpan(**sp) for sp in data.get("spans", ())),
            turn_span_start=int(data.get("turn_span_start", 0)),
            router_span_offset=int(data["router_span_offset"])
            if data.get("router_span_offset") is not None
            else None,
            router_cursor_offset=int(data["router_cursor_offset"])
            if data.get("router_cursor_offset") is not None
            else None,
            actor_id=str(data.get("actor_id", "root")),
            role_stance=data.get("role_stance"),
            boot_mode=data.get("boot_mode"),
            hylo_phase=data.get("hylo_phase"),
            epistemic=EpistemicSnap(**ep_raw) if isinstance(ep_raw, Mapping) else EpistemicSnap(),
            expected_mode=data.get("expected_mode"),
            observed_mode=data.get("observed_mode"),
            allowed_modes=tuple(data.get("allowed_modes") or ()),
            router_mode_tokens={str(k): int(v) for k, v in (data.get("router_mode_tokens") or {}).items()},
            post_think_span=TapeSpan(**pt_raw) if isinstance(pt_raw, Mapping) else None,
            think_close_token_id=int(data["think_close_token_id"])
            if data.get("think_close_token_id") is not None
            else None,
            think_was_forced=bool(data.get("think_was_forced", False)),
            outcome=str(data.get("outcome", "ok")),
            rule_tag=str(data.get("rule_tag", "")),
            access_mode=str(data.get("access_mode", "read_write")),
            zero_row_read=bool(data.get("zero_row_read", False)),
            result_is_empty_fork=bool(data["result_is_empty_fork"])
            if data.get("result_is_empty_fork") is not None
            else None,
            router_competitor_token_id=int(data["router_competitor_token_id"])
            if data.get("router_competitor_token_id") is not None
            else None,
            plan_close_offset=int(data["plan_close_offset"]) if data.get("plan_close_offset") is not None else None,
            plan_competitor_tokens=tuple(data.get("plan_competitor_tokens") or ()),
            payload_close_offset=int(data["payload_close_offset"])
            if data.get("payload_close_offset") is not None
            else None,
            payload_close_competitor_tokens=tuple(data.get("payload_close_competitor_tokens") or ()),
            first_unforced_offset=int(data["first_unforced_offset"])
            if data.get("first_unforced_offset") is not None
            else None,
            target_continuation_tokens=tuple(data.get("target_continuation_tokens") or ()),
            competitor_continuation_tokens=tuple(data.get("competitor_continuation_tokens") or ()),
            sibling_witnesses=tuple(SiblingBranchWitness(**w) for w in (data.get("sibling_witnesses") or ())),
            relational_bindings=tuple(RelationalSpanBinding(**rb) for rb in (data.get("relational_bindings") or ())),
        )


def assign_world_fold(repo_or_world_id: str | int, *, guard_fraction: float = 0.25) -> FoldKind:
    """Deterministic hash-based repository/world-disjoint `Fit ⊥ Guard` partition (`0` cross-repo leakage)."""
    if not (0.0 <= guard_fraction < 1.0):
        raise ValueError(f"guard_fraction must be in [0.0, 1.0), got {guard_fraction}")
    if guard_fraction == 0.0:
        return "fit"
    digest = hashlib.sha256(f"portia_crystal_fold:{repo_or_world_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "guard" if bucket < guard_fraction else "fit"


def save_episode_tapes_jsonl(tapes: Sequence[EpisodeTape], path: Path | str) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        for tape in tapes:
            fh.write(json.dumps(tape.to_dict(), separators=(",", ":"), sort_keys=True) + "\n")
    return dst


def load_episode_tapes_jsonl(path: Path | str) -> list[EpisodeTape]:
    src = Path(path)
    out: list[EpisodeTape] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                out.append(EpisodeTape.from_dict(json.loads(stripped)))
    return out


def _unroll_prefix_chain(prefixes: Sequence[Mapping[str, Any]], leaf_idx: int | None) -> list[int]:
    chain: list[int] = []
    cur = leaf_idx
    while cur is not None and 0 <= int(cur) < len(prefixes):
        node = prefixes[int(cur)]
        chain.append(int(node["span"]))
        parent = node.get("parent")
        cur = int(parent) if parent is not None else None
    chain.reverse()
    return chain


def extract_tapes_from_sql_capture(
    capture_json_path: Path | str,
    *,
    guard_fraction: float = 0.25,
    default_think_close_id: int = QWEN35_THINK_CLOSE_TOKEN_ID,
    source_tag: str = "",
) -> list[EpisodeTape]:
    """Extract clean plan-free `EpisodeTape`s from a legacy `OracleCaptureBundleJson` in `< 2s`."""
    raw = json.loads(Path(capture_json_path).read_text(encoding="utf-8"))
    op_tape = raw["operational_tape"]
    raw_spans: list[Mapping[str, Any]] = op_tape["spans"]
    prefixes: list[Mapping[str, Any]] = op_tape["prefixes"]
    mode_tokens: dict[str, int] = {
        str(mode_name): int(tok_str) for tok_str, mode_name in (raw.get("router_mode_first_tokens") or {}).items()
    }
    decisions: list[Mapping[str, Any]] = raw.get("oracle_decisions") or []
    tag_prefix = f"{source_tag}:" if source_tag else ""

    # Map trajectory_id -> twin pair_group_id strictly for matched counterfactual sibling pairs.
    traj_to_pair_group: dict[str, str] = {}
    for rec in (raw.get("sibling_pairs") or {}).get("records") or ():
        pid = str(rec.get("pair_id") or rec.get("family_id") or "")
        if pid:
            for tr_id in rec.get("trajectories") or ():
                traj_to_pair_group[str(tr_id)] = f"twin_{tag_prefix}{pid}"

    unique_worlds = sorted({f"{tag_prefix}{dec.get('world_id', '0')}" for dec in decisions})
    if len(unique_worlds) >= 4 and guard_fraction > 0.0:
        n_guard = max(1, round(len(unique_worlds) * guard_fraction))
        ranked = sorted(
            unique_worlds,
            key=lambda w: hashlib.sha256(f"portia_crystal_fold:{w}".encode("utf-8")).hexdigest(),
        )
        guard_worlds = set(ranked[:n_guard])
    else:
        guard_worlds = set()

    def _span_kind_str(kind_obj: Any) -> str:
        if isinstance(kind_obj, str):
            return kind_obj
        if isinstance(kind_obj, Mapping) and kind_obj:
            return next(iter(kind_obj.keys()))
        return "span"

    def _to_tape_span(sp_idx: int) -> TapeSpan:
        sp = raw_spans[sp_idx]
        return TapeSpan(
            bank=str(sp.get("requested_bank") or "Base"),
            token_ids=tuple(int(t) for t in (sp.get("token_ids") or ())),
            span_kind=_span_kind_str(sp.get("kind")),
            text=str(sp.get("text") or ""),
        )

    tapes: list[EpisodeTape] = []
    for idx, dec in enumerate(decisions):
        if not dec.get("warranted", True):
            continue
        world_str = f"{tag_prefix}{dec.get('world_id', '0')}"
        traj_raw = str(dec.get("trajectory_id", "traj"))
        traj_str = f"{tag_prefix}{traj_raw}"
        fold: FoldKind = "guard" if world_str in guard_worlds else "fit"
        tape_rec = dec["tape"]
        hist_span_ids = _unroll_prefix_chain(prefixes, tape_rec.get("history"))
        turn_span_ids = [int(s) for s in (tape_rec.get("turn") or ())]
        turn_start = len(hist_span_ids)

        router_rec = tape_rec.get("router") or {}
        r_span_rel: int | None = None
        r_tok_off: int | None = None
        if router_rec.get("span") is not None and router_rec.get("token") is not None:
            r_raw_span = int(router_rec["span"])
            if r_raw_span in turn_span_ids:
                r_span_rel = turn_start + turn_span_ids.index(r_raw_span)
                r_tok_off = int(router_rec["token"])

        full_spans = tuple(_to_tape_span(s_idx) for s_idx in (*hist_span_ids, *turn_span_ids))
        ep_raw = dec.get("epistemic") or {}
        coords_raw = ep_raw.get("coords") or {}
        ep_snap = EpistemicSnap(
            visibility=str(coords_raw.get("visibility", "uninspected")),
            identifiability=str(coords_raw.get("identifiability", "point_settled")),
            resolvability=str(coords_raw.get("resolvability", "tool_reachable")),
            habits=tuple(str(h) for h in (ep_raw.get("habits") or ())),
        )

        pt_span: TapeSpan | None = None
        think_close_id: int | None = None
        think_forced = False
        pt_raw = dec.get("post_think")
        if isinstance(pt_raw, Mapping) and pt_raw.get("token_ids"):
            pt_tokens = tuple(int(t) for t in pt_raw["token_ids"])
            pt_text = str(pt_raw.get("text") or "")
            pt_span = TapeSpan(
                bank="ThinkingStance",
                token_ids=pt_tokens,
                span_kind="ThinkingBody",
                text=pt_text,
            )
            close_info = pt_raw.get("close") or {}
            think_forced = close_info.get("kind") == "harness_forced"
            if close_info.get("token_id") is not None:
                think_close_id = int(close_info["token_id"])
            elif pt_text.endswith("</think>") and pt_tokens:
                think_close_id = int(pt_tokens[-1])
            else:
                think_close_id = default_think_close_id

        comp_choice = dec.get("completed_choice") or {}
        mlg = tape_rec.get("mode_label_grammar") or {}
        allowed = tuple(str(m) for m in (mlg.get("allowed_modes") or comp_choice.get("legal") or ()))
        obs_mode = dec.get("model_mode") or comp_choice.get("mode")

        tapes.append(
            EpisodeTape(
                tape_id=f"{traj_str}_{idx}",
                world_id=world_str,
                fold=fold,
                repo_group_id=f"world_{world_str}",
                pair_group_id=traj_to_pair_group.get(traj_raw),
                spans=full_spans,
                turn_span_start=turn_start,
                router_span_offset=r_span_rel,
                router_cursor_offset=r_tok_off,
                epistemic=ep_snap,
                expected_mode=dec.get("expected_mode"),
                observed_mode=str(obs_mode) if obs_mode is not None else None,
                allowed_modes=allowed,
                router_mode_tokens=mode_tokens,
                post_think_span=pt_span,
                think_close_token_id=think_close_id,
                think_was_forced=think_forced,
                outcome="agree" if dec.get("model_agrees") else "disagree",
                rule_tag=str(dec.get("rule") or ""),
            )
        )
    return tapes
