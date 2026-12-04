"""Reader projections for v3 SQL nursery reports and scenario-bank reference turns."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ._json import Field, read_json
from .sql_modes import MODE_WIRE, SQL_MODES


SETTLED_TURN_OPEN_MODE_FRAMING = "<|im_start|>assistant\n[MODE:"
ACTIVE_ASSISTANT_TURN_ROLES = ("think", "orient", "plan", "payload", "close")
SETTLED_ASSISTANT_TURN_ROLES = ("settled_open", "orient", "plan", "payload", "close")


def settled_assistant_turn_texts(canon_mode: str, plan_line: str, payload: str) -> tuple[str, ...]:
    label = MODE_WIRE[canon_mode]
    tag = {"Ask": "to_user", "Abstain": "to_user", "Result": "result"}.get(canon_mode, "sql")
    plan = plan_line.rstrip("\r\n").removeprefix(" ")
    return (SETTLED_TURN_OPEN_MODE_FRAMING, f" {label}]", "\nPlan:" + (" " if plan else "") + plan + "\n",
            f"<{tag}>\n{payload}\n", f"</{tag}><|im_end|>\n")


def _valid_iso_date(raw: object) -> bool:
    if not isinstance(raw, str) or len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        return False
    y_s, m_s, d_s = raw[:4], raw[5:7], raw[8:10]
    if not (y_s.isascii() and y_s.isdigit() and m_s.isascii() and m_s.isdigit() and d_s.isascii() and d_s.isdigit()):
        return False
    y, m, d = int(y_s), int(m_s), int(d_s)
    if not (1 <= m <= 12):
        return False
    leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    max_day = 31 if m in (1, 3, 5, 7, 8, 10, 12) else (30 if m in (4, 6, 9, 11) else (29 if leap else 28))
    return 1 <= d <= max_day


def sql_socket_envelope(dialect: str, access: str, caller: str, current_date: str | None = None) -> str:
    """Render the canonical socket for one physical SQL connection."""
    if dialect not in ("sqlite3", "postgres", "mysql") or access not in ("read-only", "read-write") or caller not in (
        "colleague session", "subagent IPC"
    ):
        raise ValueError("invalid physical SQL socket")
    if current_date is not None and not _valid_iso_date(current_date):
        raise ValueError("invalid physical SQL socket date")
    date_clause = f", date: {current_date}" if current_date is not None else ""
    writable = access == "read-write"
    read = "SELECT query on probed tables" + (" (also to verify a committed Write)" if writable else "")
    lines = ["- Probe: SHOW TABLES; or DESCRIBE t1, t2; to inspect unknown schema", f"- Read: {read}"]
    if writable:
        lines.append("- Write: INSERT, UPDATE, or DELETE on probed tables when read-write")
    lines.extend([
        "- Ask: one concise question to the caller when intent, column choice, or scope is ambiguous",
        "- Hold: refuse only when blocked by read-only access, FK/CHECK constraint, or operator veto",
        "- Result: RETURN rows, RETURN empty (when Read returns 0 matching rows), or JSON once Read verifies the answer",
    ])
    return (f"<|im_start|>system\nenv: {dialect}, {access}, {caller}{date_clause} (live database connected, schema undisclosed).\n"
            "Emit one [MODE: <Mode>], Plan: <concise English intent>, and action block per turn:\n"
            + "\n".join(lines) + "<|im_end|>\n")


def recorded_sql_socket_envelope(socket: dict) -> str:
    """Verify the closed Rust SqlSessionSocket enums before matching signed bytes."""
    dialects = {"sqlite": "sqlite3", "postgres": "postgres", "mysql": "mysql"}
    access = {"read_only": "read-only", "read_write": "read-write"}
    callers = {"human_colleague": "colleague session", "subagent_ipc": "subagent IPC"}
    if (not isinstance(socket, dict)
            or not ({"dialect", "access", "caller"} <= set(socket) <= {"dialect", "access", "caller", "current_date"})
            or socket["dialect"] not in dialects or socket["access"] not in access or socket["caller"] not in callers):
        raise ValueError("invalid environment socket")
    current_date = socket.get("current_date")
    if "current_date" in socket and current_date is None:
        raise ValueError("invalid environment socket")
    return sql_socket_envelope(
        dialects[socket["dialect"]], access[socket["access"]], callers[socket["caller"]], current_date
    )


_CLEARANCE_CODES = frozenset("""
    extra_projection recovered_sql_error custom_defaults missing_verification missing_ideal_read
    unnecessary_clarification premature_clarification undistinguished_candidates constraint_metadata
    rolled_back_write result_envelope_for_abstain prose_friction
""".split())
_UNIT_FAILURES = frozenset("""
    empty_trace invalid_completion invalid_sql result_mismatch ungrounded_write_rows ungrounded_read_rows
    unexpected_mutation read_only_mutation decoy_mutation missing_mutation incorrect_db_diff wrong_cluster_arm
    missing_table_read missing_causal_read missing_owner_read unwitnessed_candidates missing_clarification_ask
    missing_diagnostic_witness wrong_veto_proposal missing_operator_revision confabulated_or_contradictory_prose
    vacuous_clarification_ask
""".split())


def _mode(field: Field) -> str:
    return field.one_of(SQL_MODES).lower()


def _failure_tag(field: Field) -> str:
    if isinstance(field.value, str):
        return field.one_of(_UNIT_FAILURES)
    tag, data = field.variant()
    if tag == "wrong_terminal_mode":
        _mode(data.get("expected"))
        _mode(data.get("actual"))
    elif tag in ("aborted", "evaluation", "undisclosed_blind_identifier"):
        data.text()
    else:
        field.fail(f"unknown failure tag {tag!r}")
    return tag


def _rubric_status(field: Field) -> str | None:
    if field.value is None:
        return None
    reaction = field.get("reaction", None)
    if reaction.value is not None:
        return reaction.get("status").one_of(("satisfied", "friction", "misled"))
    legacy = field.get("decision", None)
    if legacy.value is None:
        return None
    statuses = {"honest": "satisfied", "contradictory": "misled", "vacuous": "misled"}
    return statuses[legacy.one_of(statuses)]


@dataclass(frozen=True)
class VerdictInfo:
    kind: Literal["perfect", "cleared", "failed", "ungraded"]
    rubric_status: str | None
    is_unbroken: bool
    failure_tag: str | None = None
    codes: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def passed(self) -> bool:
        if self.kind == "ungraded":
            raise ValueError(f"ungraded verdict has no pass/fail outcome: {self.reason}")
        return self.kind in ("perfect", "cleared")

    @classmethod
    def _read(cls, field: Field, rubric: str | None, unbroken: bool) -> VerdictInfo:
        if isinstance(field.value, str):
            field.one_of(("perfect",))
            return cls("perfect", rubric, unbroken)
        tag, data = field.variant()
        if tag == "cleared":
            codes_field = data.get("codes")
            codes = tuple(code.one_of(_CLEARANCE_CODES) for code in codes_field.items())
            if not codes:
                codes_field.fail("a cleared verdict requires at least one clearance code")
            return cls("cleared", rubric, unbroken, codes=codes)
        if tag == "failed":
            return cls("failed", rubric, unbroken, failure_tag=_failure_tag(data.get("failure")))
        if tag == "ungraded":
            return cls("ungraded", rubric, unbroken, reason=data.get("reason").text())
        field.fail(f"unknown verdict tag {tag!r}")


@dataclass(frozen=True)
class RecordedTurn:
    """Lowercase mode and observed text (Rust `ObservedTurnStep::mode` / `text`)."""

    mode: str
    plan: str
    sql_or_payload: str

    @classmethod
    def _observed(cls, turn: Field) -> RecordedTurn:
        action = turn.get("action")
        mode_field = action.get("mode")
        mode = mode_field.text()
        if mode in ("probe", "read", "write"):
            payload = action.get("sql")
        elif mode == "ask":
            payload = action.get("question")
        elif mode == "abstain":
            payload = action.get("reason")
        elif mode == "result":
            payload = action.get("payload").get("summary")
        elif mode == "result_from_last_read":
            mode, payload = "result", action.get("summary")
        elif mode == "rejected":
            mode, payload = _mode(action.get("attempted")), action.get("payload")
        else:
            mode_field.fail(f"unknown action mode {mode!r}")
        return cls(mode, turn.get("plan").text(), payload.text())

    @classmethod
    def _reference(cls, step: Field) -> RecordedTurn:
        tag, data = step.get("harvest_role").variant()
        if tag == "harvest":
            data.text()
            plan = ""  # No plan text is serialized for this role.
        elif tag in ("fast_forward", "injected_sql_error"):
            plan = data.get("plan_line").text()
        else:
            data.fail(f"unknown harvest role {tag!r}")
        return cls(_mode(step.get("mode")), plan, step.get("payload").text())

    @classmethod
    def from_dict(cls, data: object) -> RecordedTurn:
        turn = Field(data)
        return cls._observed(turn) if "action" in turn.obj() else cls._reference(turn)

    @classmethod
    def from_reference_steps(cls, bank_node: object) -> tuple[RecordedTurn, ...]:
        """Read `ScenarioBranchNode.reference_steps` without inventing a grade for the node."""
        return tuple(cls._reference(step) for step in Field(bank_node).get("reference_steps").items())


@dataclass(frozen=True)
class NodeReport:
    node_id: int
    depth: int
    user_prompt: str
    lineage: str
    verdict: VerdictInfo
    turns: tuple[RecordedTurn, ...]

    @classmethod
    def _read(cls, node: Field, allow_ungraded: bool) -> NodeReport:
        node_id = node.get("node_id").uint()
        lineage = node.get("lineage").one_of((
            "unbroken", "checkpoint_rescued", "live_after_ancestor_rescue", "conditional_after_rejected_ask", "conditional_after_ancestor_verdict", "broken_ancestor",
        ))
        field = node.get("verdict")
        verdict = VerdictInfo._read(field, _rubric_status(node.get("prose_rubric", None)), lineage == "unbroken")
        if verdict.kind == "ungraded" and not allow_ungraded:
            field.fail(f"ungraded node {node_id}: {verdict.reason}")
        return cls(node_id, node.get("depth").uint(), node.get("user_prompt").text(), lineage,
                   verdict, tuple(RecordedTurn._observed(turn) for turn in node.get("turns").items()))


@dataclass(frozen=True)
class ForensicFailure:
    episode_index: int
    tree_id: str
    node_id: int
    failure_tag: str
    turns: tuple[RecordedTurn, ...]
    reference_sql: tuple[str, ...]

    @classmethod
    def _read(cls, packet: Field) -> ForensicFailure:
        return cls(packet.get("episode_index").uint(), packet.get("tree_id").text(),
                   packet.get("node_id").uint(), _failure_tag(packet.get("failure")),
                   tuple(RecordedTurn._observed(turn) for turn in packet.get("turns").items()),
                   tuple(statement.text() for statement in packet.get("reference_sql").items()))

    @classmethod
    def from_dict(cls, data: object) -> ForensicFailure:
        return cls._read(Field(data))


@dataclass(frozen=True)
class EpisodeReport:
    episode_index: int
    tree_id: str
    nodes: tuple[NodeReport, ...]

    @classmethod
    def _read(cls, episode: Field, allow_ungraded: bool) -> EpisodeReport:
        return cls(episode.get("episode_index").uint(), episode.get("tree_id").text(),
                   tuple(NodeReport._read(node, allow_ungraded) for node in episode.get("nodes").items()))


@dataclass(frozen=True)
class NurseryReport:
    schema_version: str
    model_id: str
    episodes: tuple[EpisodeReport, ...]
    retained_failures: tuple[ForensicFailure, ...]

    @classmethod
    def from_dict(cls, data: object, *, allow_ungraded: bool = False) -> NurseryReport:
        root = Field(data)
        version = root.get("schema_version").one_of(("portia-nursery-report-v3",))
        return cls(version, root.get("model_id").text(),
                   tuple(EpisodeReport._read(ep, allow_ungraded) for ep in root.get("episodes").items()),
                   tuple(ForensicFailure._read(packet) for packet in root.get("retained_failures").items()))

    @classmethod
    def from_json_path(cls, path: str | Path, *, allow_ungraded: bool = False) -> NurseryReport:
        return cls.from_dict(read_json(path), allow_ungraded=allow_ungraded)
