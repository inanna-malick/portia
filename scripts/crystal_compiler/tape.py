"""Plain, plan-free `EpisodeTape` & `SiteCoord` schema unifying Qwen SQL/Quant and Inkling 48-visit Exo."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

FoldKind = Literal["fit", "guard"]
QWEN35_THINK_CLOSE_TOKEN_ID: int = 248069

_EPISTEMIC_SNAP_KEYS = frozenset({"visibility", "identifiability", "resolvability", "operational_phase", "habits"})
_LEGACY_UPPERCASE_MODES = frozenset({"PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN", "HOLD"})
_LEGACY_UPPERCASE_BANNERS = tuple(f"[MODE: {m}]" for m in sorted(_LEGACY_UPPERCASE_MODES))
_OPT_INT_TAPE_FIELDS = (
    "router_span_offset", "router_cursor_offset", "think_close_token_id", "router_competitor_token_id",
    "plan_close_offset", "payload_close_offset", "first_unforced_offset",
)


def _load_json_dict(source: Path | str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    with Path(source).open("r", encoding="utf-8") as fh:
        return json.load(fh)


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
        visit = int(data["visit"]) if data.get("visit") is not None else None
        return cls(int(data["layer"]), visit, (float(ps[0]), float(ps[1]), float(ps[2])) if ps is not None else None)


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
        norm_decoys = tuple(
            (tuple(int(t) for t in tids), tuple((str(b), int(n)) for b, n in sbanks), int(cpos))
            for tids, sbanks, cpos in self.decoy_cursors
        )
        object.__setattr__(self, "decoy_cursors", norm_decoys)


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
    """Immutable, compiler-plan-free recorded trajectory turn for Qwen SQL/Quant and Inkling Exo."""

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
        for f_name in ("plan_competitor_tokens", "payload_close_competitor_tokens", "target_continuation_tokens", "competitor_continuation_tokens"):
            object.__setattr__(self, f_name, tuple(int(t) for t in getattr(self, f_name)))
        object.__setattr__(self, "sibling_witnesses", tuple(self.sibling_witnesses))
        object.__setattr__(self, "relational_bindings", tuple(self.relational_bindings))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeTape:
        known = {f.name for f in fields(cls)}
        kw: dict[str, Any] = {k: v for k, v in data.items() if k in known and v is not None}
        wid, ep_raw, pt_raw = str(data["world_id"]), data.get("epistemic"), data.get("post_think_span")
        ep_kw = {k: v for k, v in ep_raw.items() if k in _EPISTEMIC_SNAP_KEYS} if isinstance(ep_raw, Mapping) else {}
        kw.update(
            tape_id=str(data["tape_id"]), world_id=wid,
            fold="guard" if data.get("fold") == "guard" else "fit",
            repo_group_id=str(data.get("repo_group_id") or f"world_{wid}"),
            spans=tuple(TapeSpan(**sp) if isinstance(sp, Mapping) else sp for sp in (data.get("spans") or ())),
            epistemic=EpistemicSnap(**ep_kw),
            post_think_span=TapeSpan(**pt_raw) if isinstance(pt_raw, Mapping) else None,
            sibling_witnesses=tuple(SiblingBranchWitness(**w) if isinstance(w, Mapping) else w for w in (data.get("sibling_witnesses") or ())),
            relational_bindings=tuple(RelationalSpanBinding(**rb) if isinstance(rb, Mapping) else rb for rb in (data.get("relational_bindings") or ())),
        )
        for int_key in _OPT_INT_TAPE_FIELDS:
            if int_key in kw:
                kw[int_key] = int(kw[int_key])
        if "pair_group_id" in kw:
            kw["pair_group_id"] = str(kw["pair_group_id"])
        if "result_is_empty_fork" in kw:
            kw["result_is_empty_fork"] = bool(kw["result_is_empty_fork"])
        return cls(**kw)


def assign_world_fold(repo_or_world_id: str | int, *, guard_fraction: float = 0.25) -> FoldKind:
    """Deterministic hash-based repository/world-disjoint `Fit ⊥ Guard` partition (`0` cross-repo leakage)."""
    if not (0.0 <= guard_fraction < 1.0):
        raise ValueError(f"guard_fraction must be in [0.0, 1.0), got {guard_fraction}")
    if guard_fraction == 0.0:
        return "fit"
    digest = hashlib.sha256(f"portia_crystal_fold:{repo_or_world_id}".encode("utf-8")).digest()
    return "guard" if (int.from_bytes(digest[:8], "big") / float(1 << 64)) < guard_fraction else "fit"


def save_episode_tapes_jsonl(tapes: Sequence[EpisodeTape], path: Path | str) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fh:
        for tape in tapes:
            fh.write(json.dumps(tape.to_dict(), separators=(",", ":"), sort_keys=True) + "\n")
    return dst


def load_episode_tapes_jsonl(path: Path | str) -> list[EpisodeTape]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [EpisodeTape.from_dict(json.loads(s)) for line in fh if (s := line.strip())]


def _unroll_prefix_chain(prefixes: Sequence[Mapping[str, Any]], leaf_idx: int | None) -> list[int]:
    chain: list[int] = []
    cur = leaf_idx
    while cur is not None and 0 <= int(cur) < len(prefixes):
        node = prefixes[int(cur)]
        chain.append(int(node["span"]))
        cur = int(node["parent"]) if node.get("parent") is not None else None
    chain.reverse()
    return chain


def _unwrap_tool_obs_body(text: str) -> str:
    if "<tool_response>" in text:
        return text.split("<tool_response>", 1)[1].split("</tool_response>", 1)[0].strip()
    body = text.split("<|im_start|>user\n", 1)[1] if "<|im_start|>user\n" in text else text
    for suf in ("<|im_end|>\n", "<|im_end|>"):
        if body.endswith(suf):
            return body[: -len(suf)].strip()
    return body.strip()


def _inspect_sql_turn_context(
    dec: Mapping[str, Any], spans: Sequence[TapeSpan], turn_span_start: int
) -> tuple[Sequence[TapeSpan], str, list[str], str]:
    if turn_span_start > 0:
        hist_spans, turn_spans = spans[:turn_span_start], spans[turn_span_start:]
    else:
        cut = 0
        for idx, sp in enumerate(spans):
            if sp.bank.startswith("Prefill:") or sp.span_kind in ("ToolObservation", "UserPromptSegment", "System") or "<tool_response>" in sp.text or (idx == 0 and sp.bank == "Base"):
                cut = idx + 1
        hist_spans, turn_spans = spans[:cut], spans[cut:]

    access_mode: str | None = None
    for sp in hist_spans[:2]:
        for line in sp.text.splitlines():
            low = line.strip().lower()
            if low.startswith("env:"):
                access_mode = "read_only" if ("read-only" in low or "read_only" in low) else "read_write"
                break
        if access_mode is not None:
            break
    if access_mode is None:
        if any("session_access: READ_ONLY" in sp.text for sp in hist_spans):
            access_mode = "read_only"
        else:
            dr = ((dec.get("tape") or {}).get("driver_reply") or {}).get("database_access")
            cand = dr if dr in ("read_only", "read_write") else dec.get("access_mode")
            access_mode = str(cand) if cand in ("read_only", "read_write") else "read_write"

    tool_obs = [
        _unwrap_tool_obs_body(sp.text) for sp in hist_spans
        if sp.bank == "Prefill:ToolObs" or sp.span_kind == "ToolObservation" or "<tool_response>" in sp.text
    ]
    payload_txt = next((sp.text for sp in turn_spans if sp.bank.startswith("ModePayload:")), "")
    return turn_spans, access_mode, tool_obs, payload_txt


def derive_epistemic_snap_from_sql_turn(
    dec: Mapping[str, Any], spans: Sequence[TapeSpan], turn_span_start: int = 0
) -> EpistemicSnap:
    """Derive 3-axis `EpistemicSnap` deterministically from `dec['epistemic']` and unrolled `spans` (`0` rule-tag dependency)."""
    _, access_mode, tool_obs, payload_txt = _inspect_sql_turn_context(dec, spans, turn_span_start)
    n_tool_obs, last_obs = len(tool_obs), (tool_obs[-1] if tool_obs else "")
    obs_low = last_obs.lower()

    ep_raw = dec.get("epistemic") or {}
    coords = ep_raw.get("coords") if isinstance(ep_raw.get("coords"), Mapping) else ep_raw
    habits = tuple(str(h) for h in (ep_raw.get("habits") or ()))
    c_vis = str(coords.get("visibility") or "uninspected")
    c_ident = str(coords.get("identifiability") or "point_settled")
    c_res = str(coords.get("resolvability") or "tool_reachable")
    exp_mode = str(dec["expected_mode"]) if dec.get("expected_mode") is not None else None

    missing_schema_err = ("no such table" in obs_low) or ("no such column" in obs_low)
    schema_not_disclosed = c_vis in ("uninspected", "partial_schema")

    if n_tool_obs == 0 and c_res == "caller_clarifiable":
        vis = "conversational_non_task"
    elif (n_tool_obs >= 1 and exp_mode == "Probe") or (missing_schema_err and schema_not_disclosed):
        vis = "partial_schema"
    elif n_tool_obs == 0 and c_vis == "uninspected":
        vis = "uninspected"
    else:
        vis = c_vis

    ident = c_ident
    if c_res == "policy_or_state_blocked":
        if access_mode == "read_only":
            res = "blocked_readonly_access"
        elif "REJECTED_BY_OPERATOR" in last_obs:
            res = "blocked_operator_veto"
        elif last_obs.startswith("CLARIFIED:"):
            res = "blocked_policy_hold"
        elif "(0 rows)" in last_obs:
            res, ident = "blocked_missing_target", "mutation_target_absent"
        else:
            res = "blocked_fk_constraint"
    elif c_res == "caller_clarifiable":
        res = "underdetermined_clarifiable"
    elif (missing_schema_err and schema_not_disclosed) or (c_ident == "contradicted_or_absent" and c_res == "tool_reachable"):
        res, ident = "sql_error_recoverable", ("contradicted_or_absent" if missing_schema_err else c_ident)
    else:
        res = c_res
        if c_ident == "point_settled" and exp_mode == "Result" and ("RETURN empty" in payload_txt or "(0 rows)" in last_obs):
            ident = "empty_set_settled"

    if n_tool_obs == 0:
        phase = "cold_entry"
    elif last_obs.startswith("ERROR:"):
        phase = "post_tool_error"
    elif vis in ("partial_schema", "structure_disclosed"):
        phase = "schema_to_query"
    elif "verify_after_mutation" in habits and "APPLIED" in last_obs:
        phase = "post_mutation_unverified"
    elif "verify_after_mutation" in habits and exp_mode == "Result":
        phase = "post_mutation_verified"
    elif "REJECTED_WITH_FEEDBACK" in last_obs:
        phase = "post_operator_revise"
    else:
        phase = "evidence_evaluation"

    return EpistemicSnap(vis, ident, res, phase, habits)


def _root_sha_and_explicit_folds(raw: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, FoldKind]]:
    root_sha_to_wid: dict[str, str] = {}
    explicit: dict[str, FoldKind] = {}
    for cw in raw.get("calibration_worlds") or ():
        if isinstance(cw, Mapping) and cw.get("world_id") is not None:
            wid_s = str(cw["world_id"])
            if cw.get("root_sha256"):
                root_sha_to_wid[str(cw["root_sha256"])] = wid_s
            if (cw_f := str(cw.get("fold") or cw.get("evidence_fold") or "").lower()) in ("fit", "guard"):
                explicit[wid_s] = "guard" if cw_f == "guard" else "fit"
    target_n = len(set(root_sha_to_wid.values()))
    for pt in ((raw.get("fit_evidence") or {}).get("physical_histories") or {}).get("tapes") or ():
        if isinstance(pt, Mapping) and (pt_f := str(pt.get("fold") or "").lower()) in ("fit", "guard"):
            if mapped := root_sha_to_wid.get(str(pt.get("world_id") or ""), str(pt.get("world_id") or "")):
                explicit.setdefault(mapped, "guard" if pt_f == "guard" else "fit")
                if target_n and len(explicit) >= target_n:
                    break
    return root_sha_to_wid, explicit


def _history_to_prefix_cursor(
    history_rec: Mapping[str, Any],
) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...], int] | None:
    flat_tokens: list[int] = []
    span_banks: list[tuple[str, int]] = []
    for sp in history_rec.get("spans") or ():
        if tids := [int(t) for t in (sp.get("token_ids") or ())]:
            flat_tokens.extend(tids)
            span_banks.append((str(sp.get("requested_bank") or sp.get("bank") or "Base"), len(tids)))
    return (tuple(flat_tokens), tuple(span_banks), len(flat_tokens) - 1) if flat_tokens else None


def _extract_relational_bindings_by_world(
    raw: Mapping[str, Any], *, root_sha_to_wid: Mapping[str, str], tag_prefix: str = ""
) -> tuple[list[RelationalSpanBinding], dict[str, list[RelationalSpanBinding]]]:
    ph = (raw.get("fit_evidence") or {}).get("physical_histories") or {}
    ph_tapes: Sequence[Mapping[str, Any]] = ph.get("tapes") or ()
    rel_sec = ph.get("relational") or {}
    if isinstance(rel_sec, Mapping):
        edges = rel_sec["sql_schema_nope"] if "sql_schema_nope" in rel_sec else [e for v in rel_sec.values() if isinstance(v, Sequence) for e in v]
    else:
        edges = rel_sec if isinstance(rel_sec, Sequence) else ()

    memo: dict[int, tuple[tuple[int, ...], tuple[tuple[str, int], ...], int] | None] = {}

    def _cur(idx: int) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...], int] | None:
        if idx not in memo:
            memo[idx] = _history_to_prefix_cursor(ph_tapes[idx]) if 0 <= idx < len(ph_tapes) else None
        return memo[idx]

    all_bindings: list[RelationalSpanBinding] = []
    by_world: dict[str, list[RelationalSpanBinding]] = defaultdict(list)
    for edge in edges:
        if not isinstance(edge, Mapping):
            continue
        table, column = str(edge.get("table") or ""), str(edge.get("column") or "")
        if not table or not column or edge.get("key") is None or edge.get("query") is None:
            continue
        key_idx, query_idx = int(edge["key"]), int(edge["query"])
        key_cur, query_cur = _cur(key_idx), _cur(query_idx)
        if key_cur is None or query_cur is None:
            continue
        seen_d: set[int] = set()
        decoys: list[tuple[tuple[int, ...], tuple[tuple[str, int], ...], int]] = []
        for raw_d in edge.get("decoys") or ():
            d_idx = int(raw_d)
            if d_idx != key_idx and d_idx not in seen_d:
                seen_d.add(d_idx)
                if (d_cur := _cur(d_idx)) is not None:
                    decoys.append(d_cur)
        binding = RelationalSpanBinding(table, column, *key_cur, *query_cur, tuple(decoys))
        all_bindings.append(binding)
        raw_ph_wid = str(ph_tapes[key_idx].get("world_id") or "")
        by_world[f"{tag_prefix}{root_sha_to_wid.get(raw_ph_wid, raw_ph_wid)}"].append(binding)
    return all_bindings, by_world


def extract_relational_bindings_from_sql_capture(capture_json_path: Path | str) -> list[RelationalSpanBinding]:
    """Extract all `NoPE` `RelationalSpanBinding`s from `fit_evidence.physical_histories.relational['sql_schema_nope']`."""
    raw = _load_json_dict(capture_json_path)
    root_sha_to_wid, _ = _root_sha_and_explicit_folds(raw)
    bindings, _ = _extract_relational_bindings_by_world(raw, root_sha_to_wid=root_sha_to_wid)
    return bindings


def _validate_post_think_direct_wire(
    raw_spans: Sequence[Mapping[str, Any]], decisions: Sequence[Mapping[str, Any]]
) -> None:
    has_mode_plan = any(str(sp.get("requested_bank") or "").startswith("ModePlan:") for sp in raw_spans)
    has_sql_payload = False
    for sp in raw_spans:
        bank, txt = str(sp.get("requested_bank") or ""), str(sp.get("text") or "")
        if any(banner in txt for banner in _LEGACY_UPPERCASE_BANNERS):
            raise ValueError(f"Legacy uppercase router wire rejected under PostThinkDirect: {txt!r}")
        if bank == "Base" and "(<sql> tool connected" in txt:
            raise ValueError("Legacy pre-PostThinkDirect EnvironmentSocket rejected ('(<sql> tool connected').")
        if bank.startswith("ModePayload:") and "<sql>" in txt:
            has_sql_payload = True
    for dec in decisions:
        mlg = ((dec.get("tape") or {}).get("mode_label_grammar") or {}).get("allowed_modes") or ()
        if any(str(m) in _LEGACY_UPPERCASE_MODES for m in mlg):
            raise ValueError(f"Legacy uppercase mode_label_grammar rejected under PostThinkDirect: {mlg!r}")
    if decisions and has_sql_payload and not has_mode_plan:
        raise ValueError("Legacy SQL capture without ModePlan:* spans rejected under PostThinkDirect.")


def extract_tapes_from_sql_capture(
    capture_json_path: Path | str,
    *,
    guard_fraction: float = 0.25,
    default_think_close_id: int = QWEN35_THINK_CLOSE_TOKEN_ID,
    source_tag: str = "",
    require_post_think_direct: bool = True,
) -> list[EpisodeTape]:
    """Extract clean plan-free `EpisodeTape`s from an `OracleCaptureBundleJson` in `< 2s`."""
    raw = _load_json_dict(capture_json_path)
    op_tape = raw["operational_tape"]
    raw_spans, prefixes = op_tape["spans"], op_tape["prefixes"]
    decisions: list[Mapping[str, Any]] = raw.get("oracle_decisions") or []
    if require_post_think_direct:
        _validate_post_think_direct_wire(raw_spans, decisions)

    mode_tokens = {str(m): int(t) for t, m in (raw.get("router_mode_first_tokens") or {}).items()}
    all_mode_tok_ids = set(mode_tokens.values())
    tag_prefix = f"{source_tag}:" if source_tag else ""
    traj_to_pair_group = {
        str(tr_id): f"twin_{tag_prefix}{pid}"
        for rec in (raw.get("sibling_pairs") or {}).get("records") or ()
        if (pid := str(rec.get("pair_id") or rec.get("family_id") or ""))
        for tr_id in (rec.get("trajectories") or ())
    }

    warranted_decs = [d for d in decisions if d.get("warranted", True)]
    root_sha_to_wid, explicit_folds = _root_sha_and_explicit_folds(raw)
    raw_wids = sorted({str(d.get("world_id", "0")) for d in warranted_decs})
    world_folds: dict[str, FoldKind] = {}
    for wid in raw_wids:
        world_str = f"{tag_prefix}{wid}"
        if wid in explicit_folds:
            world_folds[world_str] = explicit_folds[wid]
        elif len(raw_wids) < 2 or guard_fraction <= 0.0:
            world_folds[world_str] = "fit"
        else:
            try:
                world_folds[world_str] = "fit" if (int(wid) % 2 == 0) else "guard"
            except ValueError:
                world_folds[world_str] = assign_world_fold(world_str, guard_fraction=guard_fraction)

    _, rel_by_world = _extract_relational_bindings_by_world(raw, root_sha_to_wid=root_sha_to_wid, tag_prefix=tag_prefix)
    emitted_rel_worlds: set[str] = set()
    empty_fork_rows = {int(r) for r in (raw.get("empty_result_fork_rows") or ())}
    nonempty_fork_rows = {int(r) for r in (raw.get("nonempty_result_fork_rows") or ())}
    plan_cbr: dict[int, int] = {}
    payload_close_cbr: dict[int, int] = {}
    for ob in raw.get("obligations") or ():
        oid, bank = str(ob.get("obligation_id") or "").lower(), str(ob.get("bank_name") or "")
        cbr = (ob.get("readout_contrast") or {}).get("competitor_by_row") or {}
        if bank.startswith("ModePlan:"):
            plan_cbr.update((int(k), int(v)) for k, v in cbr.items())
        elif bank.startswith("ModePayload:") and "opener" not in oid:
            payload_close_cbr.update((int(k), int(v)) for k, v in cbr.items())

    def _to_tape_span(sp_idx: int) -> TapeSpan:
        sp, k = raw_spans[sp_idx], raw_spans[sp_idx].get("kind")
        kind_s = k if isinstance(k, str) else (next(iter(k.keys())) if isinstance(k, Mapping) and k else "span")
        return TapeSpan(str(sp.get("requested_bank") or "Base"), tuple(int(t) for t in (sp.get("token_ids") or ())), kind_s, str(sp.get("text") or ""))

    tapes: list[EpisodeTape] = []
    for idx, dec in enumerate(decisions):
        if not dec.get("warranted", True):
            continue
        world_str = f"{tag_prefix}{dec.get('world_id', '0')}"
        traj_raw = str(dec.get("trajectory_id", "traj"))
        traj_str, tape_rec = f"{tag_prefix}{traj_raw}", dec["tape"]
        hist_span_ids = _unroll_prefix_chain(prefixes, tape_rec.get("history"))
        turn_span_ids = [int(s) for s in (tape_rec.get("turn") or ())]
        turn_start = len(hist_span_ids)

        router_rec = tape_rec.get("router") or {}
        r_span_rel = r_tok_off = None
        if router_rec.get("span") is not None and router_rec.get("token") is not None and int(router_rec["span"]) in turn_span_ids:
            r_span_rel = turn_start + turn_span_ids.index(int(router_rec["span"]))
            r_tok_off = int(router_rec["token"])

        full_spans = tuple(_to_tape_span(s_idx) for s_idx in (*hist_span_ids, *turn_span_ids))
        turn_spans, access_mode, tool_obs, payload_txt = _inspect_sql_turn_context(dec, full_spans, turn_start)
        ep_snap = derive_epistemic_snap_from_sql_turn(dec, full_spans, turn_start)
        last_obs = tool_obs[-1] if tool_obs else ""
        plan_span = next((sp for sp in turn_spans if sp.bank.startswith("ModePlan:")), None)
        payload_span = next((sp for sp in turn_spans if sp.bank.startswith("ModePayload:")), None)
        zero_row_read = ("(0 rows)" in last_obs) or ("RETURN empty" in payload_txt)

        r0, rcnt = dec.get("router_row"), int(dec.get("capture_row_count") or 0)
        row_range = range(int(r0), int(r0) + rcnt) if r0 is not None and rcnt > 0 else range(0)
        res_empty_fork: bool | None = None
        if any(r in empty_fork_rows for r in row_range):
            res_empty_fork = True
        elif any(r in nonempty_fork_rows for r in row_range):
            res_empty_fork = False
        elif dec.get("expected_mode") == "Result" or (payload_span is not None and payload_span.bank == "ModePayload:Result"):
            res_empty_fork = True if "RETURN empty" in payload_txt else (False if "RETURN rows" in payload_txt else None)

        comp_choice, mlg = dec.get("completed_choice") or {}, tape_rec.get("mode_label_grammar") or {}
        allowed = tuple(str(m) for m in (mlg.get("allowed_modes") or comp_choice.get("legal") or ()))
        obs_mode, exp_mode = dec.get("model_mode") or comp_choice.get("mode"), dec.get("expected_mode")
        exp_tok = mode_tokens.get(str(exp_mode)) if exp_mode is not None else None
        raw_tops = [int(t) for t in (dec.get("raw_top_token_ids") or ())]
        if all_mode_tok_ids:
            router_comp_tok = next((t for t in raw_tops if t in all_mode_tok_ids and t != exp_tok), None)
            if router_comp_tok is None and obs_mode is not None and obs_mode != exp_mode:
                router_comp_tok = mode_tokens.get(str(obs_mode))
        else:
            router_comp_tok = next((t for t in raw_tops if t != exp_tok), None)

        plan_close_off = (len(plan_span.token_ids) - 2) if (plan_span is not None and len(plan_span.token_ids) >= 2) else None
        plan_comp_toks = tuple(dict.fromkeys(plan_cbr[r] for r in row_range if r in plan_cbr))
        payload_close_off: int | None = None
        first_unforced_off: int | None = None
        if payload_span is not None and len(payload_span.token_ids) >= 2:
            p_tids, tok_bounds = payload_span.token_ids, (tape_rec.get("payload") or {}).get("tokens")
            has_bounds = isinstance(tok_bounds, Sequence) and not isinstance(tok_bounds, (str, bytes)) and len(tok_bounds) == 2
            first_unforced_off = (int(tok_bounds[0]) - 1) if (has_bounds and 1 <= int(tok_bounds[0]) < len(p_tids)) else (
                p_tids.index(198) if 198 in p_tids[:-1] else 0
            )
            if has_bounds and 1 <= int(tok_bounds[1]) < len(p_tids):
                payload_close_off = int(tok_bounds[1]) - 1
            else:
                nls = [i for i, tid in enumerate(p_tids) if tid == 198 and i >= 1]
                payload_close_off = (nls[-1] - 1) if nls else (len(p_tids) - 2)
        payload_comp_toks = tuple(dict.fromkeys(payload_close_cbr[r] for r in row_range if r in payload_close_cbr))

        rel_bindings = tuple(rel_by_world.get(world_str, ())) if world_str not in emitted_rel_worlds else ()
        emitted_rel_worlds.add(world_str)

        pt_span = think_close_id = None
        think_forced = False
        pt_raw = dec.get("post_think")
        if isinstance(pt_raw, Mapping) and pt_raw.get("token_ids"):
            pt_tokens, pt_text = tuple(int(t) for t in pt_raw["token_ids"]), str(pt_raw.get("text") or "")
            pt_span = TapeSpan(bank="ThinkingStance", token_ids=pt_tokens, span_kind="ThinkingBody", text=pt_text)
            close_info = pt_raw.get("close") or {}
            think_forced = close_info.get("kind") == "harness_forced"
            think_close_id = int(close_info["token_id"]) if close_info.get("token_id") is not None else (
                int(pt_tokens[-1]) if (pt_text.endswith("</think>") and pt_tokens) else default_think_close_id
            )

        tapes.append(EpisodeTape(
            tape_id=f"{traj_str}_{idx}", world_id=world_str, fold=world_folds.get(world_str, "fit"),
            repo_group_id=f"world_{world_str}", pair_group_id=traj_to_pair_group.get(traj_raw),
            spans=full_spans, turn_span_start=turn_start, router_span_offset=r_span_rel, router_cursor_offset=r_tok_off,
            epistemic=ep_snap, expected_mode=exp_mode, observed_mode=str(obs_mode) if obs_mode is not None else None,
            allowed_modes=allowed, router_mode_tokens=mode_tokens,
            post_think_span=pt_span, think_close_token_id=think_close_id, think_was_forced=think_forced,
            outcome="agree" if dec.get("model_agrees") else "disagree", rule_tag=str(dec.get("rule") or ""),
            access_mode=access_mode, zero_row_read=zero_row_read, result_is_empty_fork=res_empty_fork,
            router_competitor_token_id=router_comp_tok,
            plan_close_offset=plan_close_off, plan_competitor_tokens=plan_comp_toks,
            payload_close_offset=payload_close_off, payload_close_competitor_tokens=payload_comp_toks, first_unforced_offset=first_unforced_off,
            relational_bindings=rel_bindings,
        ))
    return tapes
