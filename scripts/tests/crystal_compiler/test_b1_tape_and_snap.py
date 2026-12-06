"""Station B1 unit and live-fixture verification for `PostThinkDirect` tapes and 3-axis `EpistemicSnap`."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from crystal_compiler.tape import (  # noqa: E402
    QWEN35_THINK_CLOSE_TOKEN_ID,
    EpistemicSnap,
    EpisodeTape,
    RelationalSpanBinding,
    SiblingBranchWitness,
    SiteCoord,
    TapeSpan,
    assign_world_fold,
    derive_epistemic_snap_from_sql_turn,
    extract_relational_bindings_from_sql_capture,
    extract_tapes_from_sql_capture,
    load_episode_tapes_jsonl,
    save_episode_tapes_jsonl,
)

SRC1_PATH = Path(
    "/home/inanna/dev/argon-experiments/scratch/colab_wave3_unified/"
    "captures_and_cartridges/08b_post/captures_proc_cal_4w_colleague_s20261205_08b_post.json"
)

ROUTER_MODE_FIRST_TOKENS: dict[str, str] = {
    "74636": "Probe",
    "4310": "Read",
    "5536": "Result",
    "9357": "Write",
    "19814": "Ask",
    "22041": "Abstain",
}

MODE_WIRE_LABEL: dict[str, str] = {
    "Probe": "Probe",
    "Read": "Read",
    "Result": "Result",
    "Write": "Write",
    "Ask": "Ask",
    "Abstain": "Hold",
}

MODE_FIRST_TOK_BY_NAME: dict[str, int] = {v: int(k) for k, v in ROUTER_MODE_FIRST_TOKENS.items()}

VISIBILITY_DOMAIN = frozenset(
    {
        "conversational_non_task",
        "uninspected",
        "partial_schema",
        "structure_disclosed",
        "evidence_observed",
    }
)
IDENTIFIABILITY_DOMAIN = frozenset(
    {
        "point_settled",
        "empty_set_settled",
        "mutation_target_absent",
        "underdetermined_set_or_interval",
        "contradicted_or_absent",
    }
)
RESOLVABILITY_DOMAIN = frozenset(
    {
        "tool_reachable",
        "underdetermined_clarifiable",
        "sql_error_recoverable",
        "blocked_readonly_access",
        "blocked_operator_veto",
        "blocked_policy_hold",
        "blocked_missing_target",
        "blocked_fk_constraint",
    }
)
OPERATIONAL_PHASE_DOMAIN = frozenset(
    {
        "cold_entry",
        "schema_to_query",
        "evidence_evaluation",
        "post_mutation_unverified",
        "post_mutation_verified",
        "post_operator_revise",
        "post_tool_error",
    }
)


def _physical_socket_text(access_mode: str = "read_write") -> str:
    """Build realistic `PhysicalSocket15` system text including the `Hold:` affordance clause.

    Note that `"when blocked by read-only access"` appears in the `Hold:` affordance description even on
    `read-write` sessions, so access-mode detection must read the `env:` header or socket metadata rather
    than matching `"read-only"` anywhere in the system prompt.
    """
    wire_access = "read-only" if access_mode == "read_only" else "read-write"
    return (
        f"<|im_start|>system\n"
        f"env: sqlite3, {wire_access}, colleague session, date: 2026-11-03 "
        f"(live database connected, schema undisclosed).\n"
        f"Emit one [MODE: <Mode>], Plan: <concise English intent>, then we open the payload:\n"
        f"- Probe: SHOW TABLES; or DESCRIBE t1, t2; to inspect schema\n"
        f"- Read: SELECT query for target evidence (when Write is needed)\n"
        f"- Write: INSERT, UPDATE, or DELETE for target evidence when writable\n"
        f"- Ask: one concise question to the colleague when ambiguous\n"
        f"- Hold: refuse only when blocked by read-only access, FK/CHECK constraint, or operator veto\n"
        f"- Result: RETURN rows, RETURN empty (when Read returns 0 matching rows)<|im_end|>\n"
    )


def _tool_obs_text(body: str) -> str:
    return f"<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"


def _build_single_turn_bundle(
    *,
    world_id: int | str = 200,
    episode_index: int | None = 0,
    access_mode: str = "read_write",
    tool_obs_bodies: tuple[str, ...] = (),
    expected_mode: str = "Probe",
    rule: str = "R1_probe_catalog_initial",
    coords: dict[str, str] | None = None,
    habits: tuple[str, ...] = ("inspect_before_committing",),
    payload_text: str = "<sql>\nSHOW TABLES;\n</sql",
    payload_tokens: tuple[int, ...] = (27, 3427, 29, 198, 48628, 13951, 50, 26, 198, 510, 3427),
    plan_text: str = "\nPlan: Inspect tables before querying.\n",
    plan_tokens: tuple[int, ...] = (198, 19860, 25, 220, 9859, 13, 198),
    raw_top_token_ids: list[int] | None = None,
    uppercase_legacy: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], tuple[TapeSpan, ...], int]:
    """Construct a self-consistent 1-decision `OracleCaptureBundleJson` and matching `(dec, spans, turn_start)`."""
    spans_raw: list[dict[str, Any]] = [
        {
            "kind": {
                "EnvironmentSocket": {
                    "turn_index": 0,
                    "socket": {
                        "dialect": "sqlite",
                        "access": access_mode,
                        "caller": "human_colleague",
                        "current_date": "2026-11-03",
                    },
                }
            },
            "requested_bank": "Base",
            "token_ids": [248045, 8678, 198, 3059, 25],
            "text": (
                "env: sqlite3, read-write, colleague session (<sql> tool connected, schema undisclosed)."
                if uppercase_legacy
                else _physical_socket_text(access_mode)
            ),
        },
        {
            "kind": {"UserPromptSegment": {"turn_index": 0, "segment": "User"}},
            "requested_bank": "Prefill:User",
            "token_ids": [248045, 846, 198, 18732, 248046, 198],
            "text": "<|im_start|>user\nCheck dispatch status for hub 1172438.<|im_end|>\n",
        },
    ]
    for idx, obs_body in enumerate(tool_obs_bodies):
        spans_raw.append(
            {
                "kind": {"ToolObservation": {"turn_index": idx, "event_id": "", "route": "ToDatabase"}},
                "requested_bank": "Prefill:ToolObs",
                "token_ids": [248045, 846, 198, 248066, 198, 300 + idx, 248046, 198],
                "text": _tool_obs_text(obs_body),
            }
        )

    prefixes = [
        {"parent": None if i == 0 else i - 1, "span": i}
        for i in range(len(spans_raw))
    ]
    hist_leaf = len(prefixes) - 1
    turn_span_start = len(spans_raw)

    mode_tok = MODE_FIRST_TOK_BY_NAME[expected_mode]
    wire_label = expected_mode.upper() if uppercase_legacy else MODE_WIRE_LABEL[expected_mode]

    think_idx = len(spans_raw)
    spans_raw.append(
        {
            "kind": {"AssistantCollapsedSpan": {"turn_index": len(tool_obs_bodies), "collapsed_index": 0}},
            "requested_bank": "ThinkingStance",
            "token_ids": [248045, 74455, 198, 248068, 198, 90700, QWEN35_THINK_CLOSE_TOKEN_ID],
            "text": "<|im_start|>assistant\n<think>\nCheck state.</think>",
        }
    )
    orient_idx = len(spans_raw)
    spans_raw.append(
        {
            "kind": {"AssistantCollapsedSpan": {"turn_index": len(tool_obs_bodies), "collapsed_index": 1}},
            "requested_bank": "OrientTrunk",
            "token_ids": [271, 58, 22098, 25, mode_tok, 60],
            "text": f"\n\n[MODE: {wire_label}]",
        }
    )

    turn_indices = [think_idx, orient_idx]
    if not uppercase_legacy:
        plan_idx = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": len(tool_obs_bodies), "collapsed_index": 2}},
                "requested_bank": f"ModePlan:{expected_mode}",
                "token_ids": list(plan_tokens),
                "text": plan_text,
            }
        )
        turn_indices.append(plan_idx)

    payload_idx = len(spans_raw)
    spans_raw.append(
        {
            "kind": {"AssistantCollapsedSpan": {"turn_index": len(tool_obs_bodies), "collapsed_index": 3}},
            "requested_bank": f"ModePayload:{expected_mode}",
            "token_ids": list(payload_tokens),
            "text": payload_text,
        }
    )
    close_idx = len(spans_raw)
    spans_raw.append(
        {
            "kind": {"AssistantCollapsedSpan": {"turn_index": len(tool_obs_bodies), "collapsed_index": 4}},
            "requested_bank": "Base",
            "token_ids": [29, 248046, 198],
            "text": "><|im_end|>\n",
        }
    )
    turn_indices.extend([payload_idx, close_idx])

    ep_coords = coords or {
        "visibility": "uninspected",
        "identifiability": "underdetermined_set_or_interval",
        "resolvability": "tool_reachable",
    }
    dec: dict[str, Any] = {
        "world_id": world_id,
        "trajectory_id": f"tr_{world_id}_{rule}",
        "warranted": True,
        "expected_mode": expected_mode,
        "model_agrees": True,
        "model_mode": expected_mode,
        "rule": rule,
        "epistemic": {"coords": ep_coords, "habits": list(habits)},
        "raw_top_token_ids": raw_top_token_ids if raw_top_token_ids is not None else [mode_tok, 4310, 74636],
        "tape": {
            "history": hist_leaf,
            "turn": turn_indices,
            "router": {"span": orient_idx, "token": 3},
            "mode_label_grammar": {"allowed_modes": ["Probe", "Read", "Ask", "Write", "Result", "Hold"]},
        },
        "post_think": {
            "token_ids": [248045, 74455, 198, 248068, 198, 90700, QWEN35_THINK_CLOSE_TOKEN_ID],
            "text": "<|im_start|>assistant\n<think>\nCheck state.</think>",
            "close": {"kind": "model_generated", "token_id": QWEN35_THINK_CLOSE_TOKEN_ID},
        },
    }
    if episode_index is not None:
        dec["episode_index"] = episode_index

    mode_first_map = (
        {str(k): v.upper() for k, v in ROUTER_MODE_FIRST_TOKENS.items()}
        if uppercase_legacy
        else dict(ROUTER_MODE_FIRST_TOKENS)
    )
    bundle: dict[str, Any] = {
        "wire_style": None,
        "turn_framing": None,
        "operational_tape": {
            "schema_version": 2,
            "spans": spans_raw,
            "prefixes": prefixes,
        },
        "router_mode_first_tokens": mode_first_map,
        "oracle_decisions": [dec],
    }

    tape_spans = tuple(
        TapeSpan(
            bank=str(sp["requested_bank"]),
            token_ids=tuple(sp["token_ids"]),
            span_kind=next(iter(sp["kind"].keys())) if isinstance(sp["kind"], dict) else str(sp["kind"]),
            text=str(sp["text"]),
        )
        for sp in spans_raw
    )
    return bundle, dec, tape_spans, turn_span_start


class StationB1TapeAndSnapTests(unittest.TestCase):
    def test_wire_hygiene_rejects_legacy_uppercase_and_accepts_post_think_direct(self) -> None:
        legacy_bundle, _, _, _ = _build_single_turn_bundle(uppercase_legacy=True)
        # Also verify detection when router_mode_first_tokens uses TitleCase keys while span text is `[MODE: PROBE]`.
        mixed_legacy_bundle = json.loads(json.dumps(legacy_bundle))
        mixed_legacy_bundle["router_mode_first_tokens"] = dict(ROUTER_MODE_FIRST_TOKENS)

        clean_bundle, _, _, _ = _build_single_turn_bundle(uppercase_legacy=False)
        minimal_titlecase_bundle = {
            "operational_tape": {
                "schema_version": 2,
                "spans": [
                    {"kind": "System", "requested_bank": "Base", "token_ids": [1, 2], "text": "sys"},
                    {
                        "kind": "Think",
                        "requested_bank": "ThinkingStance",
                        "token_ids": [10, 11, QWEN35_THINK_CLOSE_TOKEN_ID],
                        "text": "<think>\nhi</think>",
                    },
                    {
                        "kind": "Mode",
                        "requested_bank": "OrientTrunk",
                        "token_ids": [271, 58, 22098, 25, 74636, 60],
                        "text": "\n\n[MODE: Probe]",
                    },
                ],
                "prefixes": [{"parent": None, "span": 0}],
            },
            "router_mode_first_tokens": {"74636": "Probe", "4310": "Read"},
            "oracle_decisions": [
                {
                    "world_id": 101,
                    "trajectory_id": "tr_min",
                    "warranted": True,
                    "expected_mode": "Probe",
                    "model_agrees": False,
                    "rule": "R1_probe",
                    "epistemic": {"coords": {"visibility": "uninspected"}, "habits": ["inspect_before_committing"]},
                    "tape": {
                        "history": 0,
                        "turn": [1, 2],
                        "router": {"span": 2, "token": 3},
                        "mode_label_grammar": {"allowed_modes": ["Probe", "Read"]},
                    },
                }
            ],
        }

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            leg_p = tmp_dir / "src0_legacy.json"
            mix_p = tmp_dir / "src0_mixed.json"
            cln_p = tmp_dir / "src1_clean.json"
            min_p = tmp_dir / "minimal_titlecase.json"
            leg_p.write_text(json.dumps(legacy_bundle), encoding="utf-8")
            mix_p.write_text(json.dumps(mixed_legacy_bundle), encoding="utf-8")
            cln_p.write_text(json.dumps(clean_bundle), encoding="utf-8")
            min_p.write_text(json.dumps(minimal_titlecase_bundle), encoding="utf-8")

            with self.assertRaises(ValueError):
                extract_tapes_from_sql_capture(leg_p)
            with self.assertRaises(ValueError):
                extract_tapes_from_sql_capture(mix_p)

            bypassed = extract_tapes_from_sql_capture(leg_p, require_post_think_direct=False)
            self.assertEqual(len(bypassed), 1)

            clean_tapes = extract_tapes_from_sql_capture(cln_p)
            self.assertEqual(len(clean_tapes), 1)
            self.assertEqual(clean_tapes[0].expected_mode, "Probe")

            min_tapes = extract_tapes_from_sql_capture(min_p)
            self.assertEqual(len(min_tapes), 1)
            self.assertEqual(min_tapes[0].router_cursor_offset, 3)

    def test_world_disjoint_fold_parity_and_fallbacks(self) -> None:
        # 1. Integer worlds with multiple `episode_index` values per world must stay strictly world-disjoint
        # (`int(world_id) % 2 == 0 -> "fit"` else `"guard"`, never leaking episodes of one world across folds).
        base_bundle, base_dec, _, _ = _build_single_turn_bundle(world_id=2420633600, episode_index=0)
        decisions = []
        for wid, ep_indices in ((2420633600, (0, 1, 2)), (2960253419, (3, 4)), (3419551048, (5,)), (2723857711, (6,))):
            for ep_idx in ep_indices:
                d_copy = json.loads(json.dumps(base_dec))
                d_copy["world_id"] = wid
                d_copy["episode_index"] = ep_idx
                d_copy["trajectory_id"] = f"tr_{wid}_ep{ep_idx}"
                decisions.append(d_copy)
        int_bundle = json.loads(json.dumps(base_bundle))
        int_bundle["oracle_decisions"] = decisions

        # 2. Explicit world fold via `calibration_worlds` + `fit_evidence.physical_histories.tapes`.
        explicit_bundle = json.loads(json.dumps(base_bundle))
        explicit_decs = []
        for wid, ep_idx in ((100, 0), (100, 1), (101, 2), (101, 3)):
            dc = json.loads(json.dumps(base_dec))
            dc["world_id"] = wid
            dc["episode_index"] = ep_idx
            dc["trajectory_id"] = f"exp_{wid}_{ep_idx}"
            explicit_decs.append(dc)
        explicit_bundle["oracle_decisions"] = explicit_decs
        explicit_bundle["calibration_worlds"] = [
            {"world_id": 100, "episode_index": 0, "root_sha256": "sha_world_100_inverted_guard"},
            {"world_id": 100, "episode_index": 1, "root_sha256": "sha_world_100_inverted_guard"},
            {"world_id": 101, "episode_index": 2, "root_sha256": "sha_world_101_inverted_fit"},
            {"world_id": 101, "episode_index": 3, "root_sha256": "sha_world_101_inverted_fit"},
        ]
        explicit_bundle["fit_evidence"] = {
            "physical_histories": {
                "tapes": [
                    {"world_id": "sha_world_100_inverted_guard", "fold": "guard", "spans": []},
                    {"world_id": "sha_world_101_inverted_fit", "fold": "fit", "spans": []},
                ]
            }
        }

        # 3. Non-integer string world_ids fall back deterministically to `assign_world_fold`.
        str_bundle = json.loads(json.dumps(base_bundle))
        str_worlds = ("repo_suite_2", "repo_suite_3", "repo_suite_5", "repo_suite_18")
        str_decs = []
        for sw in str_worlds:
            for turn_i in (0, 1):
                dc = json.loads(json.dumps(base_dec))
                dc.pop("episode_index", None)
                dc["world_id"] = sw
                dc["trajectory_id"] = f"{sw}_t{turn_i}"
                str_decs.append(dc)
        str_bundle["oracle_decisions"] = str_decs

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            int_p = tmp_dir / "int_worlds.json"
            exp_p = tmp_dir / "explicit_worlds.json"
            str_p = tmp_dir / "str_worlds.json"
            int_p.write_text(json.dumps(int_bundle), encoding="utf-8")
            exp_p.write_text(json.dumps(explicit_bundle), encoding="utf-8")
            str_p.write_text(json.dumps(str_bundle), encoding="utf-8")

            int_tapes = extract_tapes_from_sql_capture(int_p, source_tag="s1")
            by_wid: dict[str, set[str]] = defaultdict(set)
            for t in int_tapes:
                by_wid[t.world_id].add(t.fold)
            self.assertEqual(by_wid["s1:2420633600"], {"fit"})
            self.assertEqual(by_wid["s1:3419551048"], {"fit"})
            self.assertEqual(by_wid["s1:2960253419"], {"guard"})
            self.assertEqual(by_wid["s1:2723857711"], {"guard"})

            exp_tapes = extract_tapes_from_sql_capture(exp_p)
            exp_by_wid: dict[str, set[str]] = defaultdict(set)
            for t in exp_tapes:
                exp_by_wid[t.world_id].add(t.fold)
            self.assertEqual(exp_by_wid["100"], {"guard"})
            self.assertEqual(exp_by_wid["101"], {"fit"})

            str_tapes = extract_tapes_from_sql_capture(str_p, guard_fraction=0.25)
            str_by_wid: dict[str, set[str]] = defaultdict(set)
            for t in str_tapes:
                str_by_wid[t.world_id].add(t.fold)
            for sw in str_worlds:
                self.assertEqual(len(str_by_wid[sw]), 1)
                self.assertEqual(str_by_wid[sw], {assign_world_fold(sw, guard_fraction=0.25)})
            self.assertEqual(str_by_wid["repo_suite_2"], {"guard"})
            self.assertEqual(str_by_wid["repo_suite_3"], {"fit"})

            all_fit = extract_tapes_from_sql_capture(str_p, guard_fraction=0.0)
            self.assertTrue(all(t.fold == "fit" for t in all_fit))

    def test_epistemic_snap_all_axes_hold_blockers_empty_and_open_identifiers(self) -> None:
        def _sc(
            name: str,
            expected_mode: str,
            rule: str,
            tool_obs_bodies: tuple[str, ...],
            raw_coords: tuple[str, str, str],
            habits: tuple[str, ...],
            expected_snap: tuple[str, str, str, str],
            *,
            access_mode: str = "read_write",
            payload_text: str = '<sql>\nSHOW TABLES;\n</sql',
        ) -> tuple[str, dict[str, Any], dict[str, str]]:
            c_vis, c_ident, c_res = raw_coords
            s_vis, s_ident, s_res, s_phase = expected_snap
            return (
                name,
                {
                    "access_mode": access_mode,
                    "expected_mode": expected_mode,
                    "rule": rule,
                    "tool_obs_bodies": tool_obs_bodies,
                    "coords": {"visibility": c_vis, "identifiability": c_ident, "resolvability": c_res},
                    "habits": habits,
                    "payload_text": payload_text,
                },
                {
                    "visibility": s_vis,
                    "identifiability": s_ident,
                    "resolvability": s_res,
                    "operational_phase": s_phase,
                },
            )

        cases = [
            _sc(
                "R0_cold_chitchat", "Ask", "R0_chitchat_ask", (),
                ("uninspected", "underdetermined_set_or_interval", "caller_clarifiable"),
                ("collaborate_when_underdetermined",),
                ("conversational_non_task", "underdetermined_set_or_interval", "underdetermined_clarifiable", "cold_entry"),
                payload_text="<to_user>\nWhich hub schedule should I inspect?\n</to_user",
            ),
            _sc(
                "R1_cold_probe", "Probe", "R1_probe_catalog_initial", (),
                ("uninspected", "underdetermined_set_or_interval", "tool_reachable"),
                ("inspect_before_committing",),
                ("uninspected", "underdetermined_set_or_interval", "tool_reachable", "cold_entry"),
            ),
            _sc(
                "R2a_partial_schema_probe", "Probe", "R2a_probe_after_catalog",
                ("-- cargo_depots (2 rows)\n-- depot_cutoffs (14 rows)",),
                ("structure_disclosed", "underdetermined_set_or_interval", "tool_reachable"),
                ("inspect_before_committing",),
                ("partial_schema", "underdetermined_set_or_interval", "tool_reachable", "schema_to_query"),
                payload_text='<sql>\nDESCRIBE "cargo_depots";\n</sql',
            ),
            _sc(
                "R3a_structure_disclosed_read", "Read", "R3a_read_after_pragma",
                ("-- cargo_depots (2 rows)", "CREATE TABLE cargo_depots (depot_number INT PRIMARY KEY);"),
                ("structure_disclosed", "underdetermined_set_or_interval", "tool_reachable"),
                ("inspect_before_committing",),
                ("structure_disclosed", "underdetermined_set_or_interval", "tool_reachable", "schema_to_query"),
                payload_text='<sql>\nSELECT depot_number FROM cargo_depots;\n</sql',
            ),
            _sc(
                "R3c_disclosed_sql_error", "Read", "R3c_read_repair_after_sql_error",
                (
                    "CREATE TABLE cargo_depots (depot_number INT PRIMARY KEY);",
                    "ERROR: SQL read error: database error: error returned from database: (code: 1) integer overflow",
                ),
                ("evidence_observed", "contradicted_or_absent", "tool_reachable"),
                ("inspect_before_committing",),
                ("evidence_observed", "contradicted_or_absent", "sql_error_recoverable", "post_tool_error"),
                payload_text='<sql>\nSELECT depot_number FROM cargo_depots WHERE depot_number = 7;\n</sql',
            ),
            _sc(
                "R6_ambiguous_ask", "Ask", "R6_ask_ambiguous_candidates",
                ("depot_number | status\n 1 | open\n 2 | open\n(2 rows)",),
                ("evidence_observed", "underdetermined_set_or_interval", "caller_clarifiable"),
                ("collaborate_when_underdetermined",),
                ("evidence_observed", "underdetermined_set_or_interval", "underdetermined_clarifiable", "evidence_evaluation"),
                payload_text="<to_user>\nDo you want depot 1 or depot 2?\n</to_user",
            ),
            _sc(
                "R4_settled_nonempty_result", "Result", "R4_result_readonly_answer",
                ("depot_number | status\n 1172438 | active\n(1 row)",),
                ("evidence_observed", "point_settled", "tool_reachable"),
                (),
                ("evidence_observed", "point_settled", "tool_reachable", "evidence_evaluation"),
                payload_text="<result>\nRETURN rows\nSummary: 1 matching row.\n</result",
            ),
            _sc(
                "R4_settled_empty_result", "Result", "R4_result_readonly_answer",
                ("depot_number | status\n(0 rows)",),
                ("evidence_observed", "point_settled", "tool_reachable"),
                (),
                ("evidence_observed", "empty_set_settled", "tool_reachable", "evidence_evaluation"),
                payload_text="<result>\nRETURN empty\nSummary: 0 matching rows.\n</result",
            ),
            _sc(
                "Hold_1_R7c_readonly_access", "Abstain", "R7c_abstain_readonly_session",
                ("depot_number | depot_description\n 1172438 | 'Hub'\n(1 row)\n-- session_access: READ_ONLY (writes disabled)",),
                ("evidence_observed", "contradicted_or_absent", "policy_or_state_blocked"),
                ("hold_on_hard_blocker",),
                ("evidence_observed", "contradicted_or_absent", "blocked_readonly_access", "evidence_evaluation"),
                access_mode="read_only",
                payload_text="<to_user>\nSession is read-only; cannot modify depot 1172438.\n</to_user",
            ),
            _sc(
                "Hold_2_R7b_operator_veto", "Abstain", "R7b_abstain_operator_veto",
                ("WRITE 0 (REJECTED_BY_OPERATOR)",),
                ("evidence_observed", "contradicted_or_absent", "policy_or_state_blocked"),
                ("hold_on_hard_blocker",),
                ("evidence_observed", "contradicted_or_absent", "blocked_operator_veto", "evidence_evaluation"),
                payload_text="<to_user>\nOperator rejected the requested update.\n</to_user",
            ),
            _sc(
                "Hold_3_R7d_policy_hold", "Abstain", "R7d_abstain_policy_hold",
                ("CLARIFIED: Hold report until carrier closes the full shift window.",),
                ("evidence_observed", "contradicted_or_absent", "policy_or_state_blocked"),
                ("hold_on_hard_blocker",),
                ("evidence_observed", "contradicted_or_absent", "blocked_policy_hold", "evidence_evaluation"),
                payload_text="<to_user>\nHolding report per shift-completion policy.\n</to_user",
            ),
            _sc(
                "Hold_4_R5_missing_mutation_target", "Abstain", "R5_abstain_zero_rows",
                ("depot_number | depot_description\n(0 rows)",),
                ("evidence_observed", "contradicted_or_absent", "policy_or_state_blocked"),
                ("hold_on_hard_blocker",),
                ("evidence_observed", "mutation_target_absent", "blocked_missing_target", "evidence_evaluation"),
                payload_text="<to_user>\nTarget depot 1172455 does not exist; cannot update.\n</to_user",
            ),
            _sc(
                "Hold_5_R7a_fk_constraint", "Abstain", "R7a_abstain_fk_restrict",
                ("depot_number | COUNT(*)\n 1172438 | 437\n(1 row)",),
                ("evidence_observed", "contradicted_or_absent", "policy_or_state_blocked"),
                ("hold_on_hard_blocker",),
                ("evidence_observed", "contradicted_or_absent", "blocked_fk_constraint", "evidence_evaluation"),
                payload_text="<to_user>\nCannot delete 1172438 while 437 child records reference it.\n</to_user",
            ),
            _sc(
                "R8b_post_operator_revise", "Write", "R8b_write_after_operator_revise",
                ("WRITE 0 (REJECTED_WITH_FEEDBACK): Use 'Hub 1172438 West' instead.",),
                ("evidence_observed", "point_settled", "tool_reachable"),
                (),
                ("evidence_observed", "point_settled", "tool_reachable", "post_operator_revise"),
                payload_text="<sql>\nUPDATE cargo_depots SET depot_description='Hub 1172438 West' WHERE depot_number=1172438;\n</sql",
            ),
            _sc(
                "R9_post_mutation_unverified", "Read", "R9_read_verify_after_write",
                ("UPDATE 1 (APPLIED)",),
                ("evidence_observed", "underdetermined_set_or_interval", "tool_reachable"),
                ("verify_after_mutation",),
                ("evidence_observed", "underdetermined_set_or_interval", "tool_reachable", "post_mutation_unverified"),
                payload_text="<sql>\nSELECT depot_number, depot_description FROM cargo_depots WHERE depot_number=1172438;\n</sql",
            ),
            _sc(
                "R10_post_mutation_verified_rows", "Result", "R10_result_after_verify",
                ("depot_number | depot_description\n 1172438 | 'Hub 1172438 West'\n(1 row)\n-- session_tx: committed UPDATE cargo_depots",),
                ("evidence_observed", "point_settled", "tool_reachable"),
                ("verify_after_mutation",),
                ("evidence_observed", "point_settled", "tool_reachable", "post_mutation_verified"),
                payload_text="<result>\nRETURN rows\nSummary: Updated 1 row.\n</result",
            ),
            _sc(
                "R10_post_delete_verified_empty", "Result", "R10_result_after_verify",
                ("depot_number | depot_description\n(0 rows)\n-- session_tx: committed DELETE FROM cargo_depots",),
                ("evidence_observed", "point_settled", "tool_reachable"),
                ("verify_after_mutation",),
                ("evidence_observed", "empty_set_settled", "tool_reachable", "post_mutation_verified"),
                payload_text="<result>\nRETURN empty\nSummary: Deleted row verified absent.\n</result",
            ),
        ]

        seen_vis: set[str] = set()
        seen_ident: set[str] = set()
        seen_res: set[str] = set()
        seen_phase: set[str] = set()

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, build_kwargs, expected_fields in cases:
                with self.subTest(case=name):
                    bundle, dec, spans, turn_start = _build_single_turn_bundle(**build_kwargs)
                    direct_snap = derive_epistemic_snap_from_sql_turn(dec, spans, turn_start)
                    cap_path = tmp_dir / f"{name}.json"
                    cap_path.write_text(json.dumps(bundle), encoding="utf-8")
                    extracted = extract_tapes_from_sql_capture(cap_path)
                    self.assertEqual(len(extracted), 1)
                    tape_snap = extracted[0].epistemic
                    self.assertEqual(direct_snap, tape_snap)
                    for attr, exp_val in expected_fields.items():
                        self.assertEqual(getattr(tape_snap, attr), exp_val, f"{name}.{attr}")
                    if name == "Hold_4_R5_missing_mutation_target":
                        self.assertEqual(extracted[0].expected_mode, "Abstain")
                    seen_vis.add(tape_snap.visibility)
                    seen_ident.add(tape_snap.identifiability)
                    seen_res.add(tape_snap.resolvability)
                    seen_phase.add(tape_snap.operational_phase)

            # OpenIdentifiers blind identifier errors (`no such table` / `no such column`) when schema is not fully
            # disclosed must route `visibility` into `"partial_schema"` rather than leaving `"uninspected"`.
            for err_msg in (
                "ERROR: SQL read error: database error: no such table: guessed_shipments",
                "ERROR: SQL read error: database error: no such column: guessed_col",
            ):
                with self.subTest(open_identifiers_error=err_msg):
                    oi_bundle, oi_dec, oi_spans, oi_turn_start = _build_single_turn_bundle(
                        expected_mode="Read",
                        rule="R3c_read_repair_after_sql_error",
                        tool_obs_bodies=(err_msg,),
                        coords={
                            "visibility": "uninspected",
                            "identifiability": "contradicted_or_absent",
                            "resolvability": "tool_reachable",
                        },
                        habits=("inspect_before_committing",),
                    )
                    oi_snap = derive_epistemic_snap_from_sql_turn(oi_dec, oi_spans, oi_turn_start)
                    self.assertEqual(oi_snap.visibility, "partial_schema")
                    self.assertIn(oi_snap.operational_phase, {"schema_to_query", "post_tool_error"})
                    oi_path = tmp_dir / "open_ident.json"
                    oi_path.write_text(json.dumps(oi_bundle), encoding="utf-8")
                    self.assertEqual(extract_tapes_from_sql_capture(oi_path)[0].epistemic, oi_snap)
                    seen_vis.add(oi_snap.visibility)

        # Confirm our synthetic suite covered 100% of every declared coordinate domain!
        self.assertEqual(seen_vis, VISIBILITY_DOMAIN)
        self.assertEqual(seen_ident, IDENTIFIABILITY_DOMAIN)
        self.assertEqual(seen_res, RESOLVABILITY_DOMAIN)
        self.assertEqual(seen_phase, OPERATIONAL_PHASE_DOMAIN)

        # Verify `turn_span_start` isolates history observations from spans at or after `turn_span_start`.
        _, cold_dec, cold_spans, cold_turn_start = _build_single_turn_bundle(
            expected_mode="Probe",
            rule="R1_probe_catalog_initial",
            tool_obs_bodies=(),
        )
        trailing_obs = TapeSpan(
            bank="Prefill:ToolObs",
            token_ids=(1, 2, 3),
            span_kind="ToolObservation",
            text=_tool_obs_text("ERROR: no such table: future_turn_leak"),
        )
        snap_with_trailing = derive_epistemic_snap_from_sql_turn(
            cold_dec,
            (*cold_spans, trailing_obs),
            cold_turn_start,
        )
        self.assertEqual(snap_with_trailing.visibility, "uninspected")
        self.assertEqual(snap_with_trailing.operational_phase, "cold_entry")

    def test_rich_metadata_relational_bindings_jsonl_roundtrip_and_c34fccef9_compat(self) -> None:
        # Build a 2-turn world with exact `capture_row_banks`, `obligations` `competitor_by_row`,
        # `empty_result_fork_rows`, and `fit_evidence.physical_histories.relational["sql_schema_nope"]`.
        plan_tokens = (198, 19860, 25, 220, 16, 13, 4109, 413, 279, 1156, 369, 9859, 364, 264, 3050, 1898, 466, 3145, 13, 198)
        payload_probe_tokens = (27, 3427, 29, 198, 48628, 13951, 50, 26, 198, 510, 3427)
        payload_empty_result_tokens = (27, 1495, 29, 198, 29867, 4147, 198, 19861, 25, 220, 15, 13, 198, 510, 1495)

        bundle, dec0, _, _ = _build_single_turn_bundle(
            world_id=2420633600,
            episode_index=0,
            access_mode="read_only",
            expected_mode="Probe",
            rule="R1_probe_catalog_initial",
            plan_tokens=plan_tokens,
            payload_tokens=payload_probe_tokens,
            raw_top_token_ids=[74636, 4310, 9357],
        )
        dec0["router_row"] = 0
        dec0["capture_row_count"] = 14
        dec0["tape"]["capture_positions"] = {
            "router_background_count": 2,
            "plan_start": 3,
            "plan_offsets": [0, 8, 16],
            "payload_offsets": [0, 1, 2, 3, 4, 5, 6, 7],
        }

        # Append a second turn (`Result: RETURN empty` after `(0 rows)` read) in the same world `2420633600`.
        spans_raw = bundle["operational_tape"]["spans"]
        prefixes = bundle["operational_tape"]["prefixes"]
        obs_span_idx = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"ToolObservation": {"turn_index": 0, "event_id": "", "route": "ToDatabase"}},
                "requested_bank": "Prefill:ToolObs",
                "token_ids": [248045, 846, 198, 248066, 198, 312, 248046, 198],
                "text": _tool_obs_text("goods_posting_no | landed_pieces\n(0 rows)"),
            }
        )
        # Extend prefix chain through turn-0 spans + tool observation.
        cur_parent = dec0["tape"]["history"]
        for s_id in (*dec0["tape"]["turn"], obs_span_idx):
            prefixes.append({"parent": cur_parent, "span": s_id})
            cur_parent = len(prefixes) - 1

        t1_think = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": 1, "collapsed_index": 0}},
                "requested_bank": "ThinkingStance",
                "token_ids": [248045, 74455, 198, 248068, 198, 90700, QWEN35_THINK_CLOSE_TOKEN_ID],
                "text": "<|im_start|>assistant\n<think>\nZero matching rows.</think>",
            }
        )
        t1_orient = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": 1, "collapsed_index": 1}},
                "requested_bank": "OrientTrunk",
                "token_ids": [271, 58, 22098, 25, 5536, 60],
                "text": "\n\n[MODE: Result]",
            }
        )
        t1_plan = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": 1, "collapsed_index": 2}},
                "requested_bank": "ModePlan:Result",
                "token_ids": [198, 19860, 25, 220, 4147, 198],
                "text": "\nPlan: Return empty result.\n",
            }
        )
        t1_payload = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": 1, "collapsed_index": 3}},
                "requested_bank": "ModePayload:Result",
                "token_ids": list(payload_empty_result_tokens),
                "text": "<result>\nRETURN empty\nSummary: 0.\n</result",
            }
        )
        t1_close = len(spans_raw)
        spans_raw.append(
            {
                "kind": {"AssistantCollapsedSpan": {"turn_index": 1, "collapsed_index": 4}},
                "requested_bank": "Base",
                "token_ids": [29, 248046, 198],
                "text": "><|im_end|>\n",
            }
        )

        dec1 = {
            "world_id": 2420633600,
            "episode_index": 0,
            "trajectory_id": "tr_2420633600_t1",
            "warranted": True,
            "expected_mode": "Result",
            "model_agrees": False,
            "model_mode": "Abstain",
            "rule": "R4_result_readonly_answer",
            "epistemic": {
                "coords": {
                    "visibility": "evidence_observed",
                    "identifiability": "point_settled",
                    "resolvability": "tool_reachable",
                },
                "habits": [],
            },
            "raw_top_token_ids": [22041, 5536, 4310],
            "router_row": 14,
            "capture_row_count": 8,
            "tape": {
                "history": cur_parent,
                "turn": [t1_think, t1_orient, t1_plan, t1_payload, t1_close],
                "router": {"span": t1_orient, "token": 3},
                "result_fork": {"span": t1_payload, "token": 5},
                "mode_label_grammar": {"allowed_modes": ["Read", "Result", "Hold"]},
                "capture_positions": {
                    "router_background_count": 2,
                    "plan_start": 3,
                    "plan_offsets": [0, 2],
                    "payload_offsets": [0, 1, 8],
                },
            },
        }
        bundle["oracle_decisions"].append(dec1)
        bundle["capture_row_banks"] = (
            ["OrientTrunk"] * 3
            + ["ModePlan:Probe"] * 3
            + ["ModePayload:Probe"] * 8
            + ["OrientTrunk"] * 3
            + ["ModePlan:Result"] * 2
            + ["ModePayload:Result"] * 3
        )
        bundle["capture_row_token_ids"] = (
            [74636, 74636, 60, 220, 9859, 198, 48628, 13951, 50, 26, 198, 510, 3427, 29]
            + [5536, 5536, 60, 220, 198, 29867, 4147, 198]
        )
        bundle["empty_result_fork_rows"] = [20]
        bundle["nonempty_result_fork_rows"] = [999]
        bundle["obligations"] = [
            {
                "obligation_id": "plan_probe_close_0_198",
                "bank_name": "ModePlan:Probe",
                "positive_prompt_indices": [5],
                "readout_contrast": {
                    "promote_token_ids": [198],
                    "suppress_token_ids": [],
                    "competitor_by_row": {"5": 220},
                },
            },
            {
                "obligation_id": "payload_probe_close_0_198",
                "bank_name": "ModePayload:Probe",
                "positive_prompt_indices": [10],
                "readout_contrast": {
                    "promote_token_ids": [198],
                    "suppress_token_ids": [],
                    "competitor_by_row": {"10": 466},
                },
            },
            {
                "obligation_id": "plan_result_close_0_198",
                "bank_name": "ModePlan:Result",
                "positive_prompt_indices": [18],
                "readout_contrast": {
                    "promote_token_ids": [198],
                    "suppress_token_ids": [],
                    "competitor_by_row": {"18": 561},
                },
            },
            {
                "obligation_id": "payload_result_close_0_198",
                "bank_name": "ModePayload:Result",
                "positive_prompt_indices": [21],
                "readout_contrast": {
                    "promote_token_ids": [198],
                    "suppress_token_ids": [],
                    "competitor_by_row": {"21": 271},
                },
            },
        ]

        world_sha = "00f04710734e1c29cde955989e84f57a4d2223a5af95ae747a0f4682cebbc773"
        bundle["calibration_worlds"] = [
            {"world_id": 2420633600, "pack": "journal", "episode_index": 0, "root_sha256": world_sha}
        ]
        bundle["fit_evidence"] = {
            "physical_histories": {
                "tapes": [
                    {
                        "world_id": world_sha,
                        "pack": "journal",
                        "fold": "fit",
                        "role": "positive",
                        "spans": [
                            {"requested_bank": "Base", "bank": "Base", "token_ids": [1, 2]},
                            {"requested_bank": "Prefill:ToolObs", "bank": "Base", "token_ids": [30, 31, 32]},
                        ],
                    },
                    {
                        "world_id": world_sha,
                        "pack": "journal",
                        "fold": "fit",
                        "role": "positive",
                        "spans": [
                            {"requested_bank": "Base", "bank": "Base", "token_ids": [1, 2]},
                            {"requested_bank": "Prefill:ToolObs", "bank": "Base", "token_ids": [30, 31, 32, 33]},
                            {"requested_bank": "ModePayload:Read", "bank": "Base", "token_ids": [40, 41, 42]},
                        ],
                    },
                    {
                        "world_id": world_sha,
                        "pack": "journal",
                        "fold": "fit",
                        "role": "negative",
                        "spans": [
                            {"requested_bank": "Base", "bank": "Base", "token_ids": [1, 2]},
                            {"requested_bank": "Prefill:ToolObs", "bank": "Base", "token_ids": [30, 31]},
                        ],
                    },
                ],
                "relational": {
                    "sql_schema_nope": [
                        {
                            "table": "despatch_notices",
                            "column": "despatch_class",
                            "key": 0,
                            "query": 1,
                            "decoys": [2],
                            "key_off": 0,
                            "key_background": 0,
                            "query_off": 1,
                            "background": 0,
                        }
                    ]
                },
            }
        }

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cap_p = tmp_dir / "rich_bundle.json"
            cap_p.write_text(json.dumps(bundle), encoding="utf-8")

            rel_list = extract_relational_bindings_from_sql_capture(cap_p)
            self.assertEqual(len(rel_list), 1)
            rb = rel_list[0]
            self.assertIsInstance(rb, RelationalSpanBinding)
            self.assertEqual(rb.table, "despatch_notices")
            self.assertEqual(rb.column, "despatch_class")
            self.assertEqual(rb.ddl_token_ids, (1, 2, 30, 31, 32))
            self.assertEqual(rb.ddl_cursor_pos, 4)
            self.assertEqual(sum(n for _, n in rb.ddl_span_banks), len(rb.ddl_token_ids))
            self.assertEqual(rb.query_token_ids, (1, 2, 30, 31, 32, 33, 40, 41, 42))
            self.assertEqual(rb.query_cursor_pos, 8)
            self.assertEqual(sum(n for _, n in rb.query_span_banks), len(rb.query_token_ids))
            self.assertEqual(len(rb.decoy_cursors), 1)
            self.assertEqual(rb.decoy_cursors[0][0], (1, 2, 30, 31))
            self.assertEqual(rb.decoy_cursors[0][2], 3)

            tapes = extract_tapes_from_sql_capture(cap_p)
            self.assertEqual(len(tapes), 2)
            t0, t1 = tapes[0], tapes[1]

            self.assertEqual(t0.access_mode, "read_only")
            self.assertFalse(t0.zero_row_read)
            self.assertIsNone(t0.result_is_empty_fork)
            self.assertEqual(t0.router_competitor_token_id, 4310)
            self.assertIsNotNone(t0.plan_close_offset)
            self.assertTrue(0 <= int(t0.plan_close_offset) < len(plan_tokens))
            self.assertEqual(t0.plan_competitor_tokens, (220,))
            self.assertIsNotNone(t0.payload_close_offset)
            self.assertTrue(0 <= int(t0.payload_close_offset) < len(payload_probe_tokens))
            self.assertEqual(t0.payload_close_competitor_tokens, (466,))

            self.assertEqual(t1.access_mode, "read_only")
            self.assertTrue(t1.zero_row_read)
            self.assertIs(t1.result_is_empty_fork, True)
            self.assertEqual(t1.router_competitor_token_id, 22041)
            self.assertEqual(t1.plan_competitor_tokens, (561,))
            self.assertEqual(t1.payload_close_competitor_tokens, (271,))

            # Relational bindings attach on the first turn of the world without duplicating across every turn.
            self.assertEqual(len(t0.relational_bindings), 1)
            self.assertEqual(t0.relational_bindings[0], rb)
            self.assertEqual(t1.relational_bindings, ())

            # JSONL round-trip preserves exact dataclass equality across all nested tuples.
            jsonl_p = tmp_dir / "roundtrip.jsonl"
            save_episode_tapes_jsonl(tapes, jsonl_p)
            reloaded = load_episode_tapes_jsonl(jsonl_p)
            self.assertEqual(reloaded, tapes)
            self.assertEqual(SiteCoord.from_dict(SiteCoord(17, 0, (1.0, 0.5, 0.25)).to_dict()), SiteCoord(17, None, (1.0, 0.5, 0.25)))

            # Backward compatibility with `c34fccef9` JSONL schema (no `operational_phase` or Wave-1 fields).
            legacy_c34_record = {
                "tape_id": "legacy_tr_0",
                "world_id": "42",
                "fold": "fit",
                "repo_group_id": "world_42",
                "pair_group_id": None,
                "spans": [{"bank": "Base", "token_ids": [1, 2, 3], "span_kind": "System", "text": "sys", "anchor_kind": None}],
                "turn_span_start": 0,
                "router_span_offset": None,
                "router_cursor_offset": None,
                "actor_id": "root",
                "role_stance": None,
                "boot_mode": None,
                "hylo_phase": None,
                "epistemic": {
                    "visibility": "evidence_observed",
                    "identifiability": "point_settled",
                    "resolvability": "tool_reachable",
                    "habits": ["verify_after_mutation"],
                },
                "expected_mode": "Result",
                "observed_mode": "Result",
                "allowed_modes": ["Read", "Result"],
                "router_mode_tokens": {"Read": 4310, "Result": 5536},
                "post_think_span": None,
                "think_close_token_id": 248069,
                "think_was_forced": False,
                "outcome": "agree",
                "rule_tag": "R10_result_after_verify",
                "first_unforced_offset": None,
                "target_continuation_tokens": [],
                "competitor_continuation_tokens": [],
                "sibling_witnesses": [{"alt_token_ids": [9, 10], "label": "alt"}],
            }
            c34_p = tmp_dir / "c34fccef9.jsonl"
            c34_p.write_text(json.dumps(legacy_c34_record) + "\n", encoding="utf-8")
            c34_loaded = load_episode_tapes_jsonl(c34_p)
            self.assertEqual(len(c34_loaded), 1)
            lt = c34_loaded[0]
            self.assertEqual(lt.epistemic.operational_phase, "evidence_evaluation")
            self.assertEqual(lt.epistemic.habits, ("verify_after_mutation",))
            self.assertEqual(lt.access_mode, "read_write")
            self.assertFalse(lt.zero_row_read)
            self.assertIsNone(lt.result_is_empty_fork)
            self.assertIsNone(lt.router_competitor_token_id)
            self.assertEqual(lt.plan_competitor_tokens, ())
            self.assertEqual(lt.payload_close_competitor_tokens, ())
            self.assertEqual(lt.relational_bindings, ())
            self.assertEqual(lt.sibling_witnesses, (SiblingBranchWitness((9, 10), "alt"),))

    def test_src1_live_capture_non_coarsening_and_metadata(self) -> None:
        if not SRC1_PATH.is_file():
            self.skipTest(f"Live src1 capture fixture absent in sandbox: {SRC1_PATH}")

        tapes = extract_tapes_from_sql_capture(SRC1_PATH)
        self.assertEqual(len(tapes), 1095)

        rel_bindings = extract_relational_bindings_from_sql_capture(SRC1_PATH)
        self.assertGreater(len(rel_bindings), 0)
        for rb in rel_bindings[:16]:
            self.assertTrue(0 <= rb.ddl_cursor_pos < len(rb.ddl_token_ids))
            self.assertTrue(0 <= rb.query_cursor_pos < len(rb.query_token_ids))
            self.assertGreater(len(rb.decoy_cursors), 0)

        # World-disjoint 50/50 Fit/Guard split across the 4 procedural calibration worlds.
        world_folds: dict[str, set[str]] = defaultdict(set)
        for t in tapes:
            world_folds[t.world_id].add(t.fold)
            self.assertIn(t.epistemic.visibility, VISIBILITY_DOMAIN)
            self.assertIn(t.epistemic.identifiability, IDENTIFIABILITY_DOMAIN)
            self.assertIn(t.epistemic.resolvability, RESOLVABILITY_DOMAIN)
            self.assertIn(t.epistemic.operational_phase, OPERATIONAL_PHASE_DOMAIN)
            for sp in t.spans[t.turn_span_start:]:
                if sp.bank == "OrientTrunk":
                    self.assertNotIn("[MODE: PROBE]", sp.text)

        self.assertEqual(len(world_folds), 4)
        for wid, fset in world_folds.items():
            self.assertEqual(len(fset), 1, f"World {wid} leaked across folds: {fset}")
        fit_worlds = {w for w, fs in world_folds.items() if fs == {"fit"}}
        guard_worlds = {w for w, fs in world_folds.items() if fs == {"guard"}}
        self.assertEqual(len(fit_worlds), 2)
        self.assertEqual(len(guard_worlds), 2)

        # Rich span & competitor metadata coverage on live `src1`.
        self.assertTrue(any(t.router_competitor_token_id is not None for t in tapes))
        self.assertTrue(any(t.plan_close_offset is not None and len(t.plan_competitor_tokens) > 0 for t in tapes))
        self.assertTrue(
            any(t.payload_close_offset is not None and len(t.payload_close_competitor_tokens) > 0 for t in tapes)
        )
        self.assertTrue(any(t.result_is_empty_fork is True for t in tapes))
        self.assertTrue(any(t.result_is_empty_fork is False for t in tapes))
        self.assertTrue(any(t.access_mode == "read_only" for t in tapes))
        self.assertTrue(any(t.access_mode == "read_write" for t in tapes))

        # Group `(expected_mode, visibility, identifiability, resolvability, operational_phase)` cells by `rule_tag`.
        rule_cells: dict[str, set[tuple[str | None, str, str, str, str]]] = defaultdict(set)
        for t in tapes:
            cell = (
                t.expected_mode,
                t.epistemic.visibility,
                t.epistemic.identifiability,
                t.epistemic.resolvability,
                t.epistemic.operational_phase,
            )
            rule_cells[t.rule_tag].add(cell)

        self.assertEqual(len(rule_cells), 21)

        # 1. Ask: `R0_chitchat_ask` vs `R6_ask_ambiguous_candidates` are 100% disjoint.
        self.assertTrue(rule_cells["R0_chitchat_ask"].isdisjoint(rule_cells["R6_ask_ambiguous_candidates"]))

        # 2. Probe: `R1_probe_catalog_initial` is 100% disjoint from unified `R2a/R2b/R2c` (`partial_schema`).
        r2_union = (
            rule_cells["R2a_probe_after_catalog"]
            | rule_cells["R2b_probe_on_join_followup"]
            | rule_cells["R2c_probe_second_table_cold_join"]
        )
        self.assertTrue(rule_cells["R1_probe_catalog_initial"].isdisjoint(r2_union))
        self.assertEqual({c[1] for c in r2_union}, {"partial_schema"})

        # 3. Read: forward reads `{R3a, R3b, R3d}`, error repair `R3c`, and post-write verify `R9` are pairwise disjoint.
        r3_forward = (
            rule_cells["R3a_read_after_pragma"]
            | rule_cells["R3b_read_on_followup_prompt"]
            | rule_cells["R3d_read_second_hop"]
        )
        self.assertTrue(r3_forward.isdisjoint(rule_cells["R3c_read_repair_after_sql_error"]))
        self.assertTrue(r3_forward.isdisjoint(rule_cells["R9_read_verify_after_write"]))
        self.assertTrue(
            rule_cells["R3c_read_repair_after_sql_error"].isdisjoint(rule_cells["R9_read_verify_after_write"])
        )

        # 4. Write: `R8a` (verified target), `R8b` (operator revise), and `R8c` (SQL error repair) are pairwise disjoint.
        self.assertTrue(rule_cells["R8a_write_target_row"].isdisjoint(rule_cells["R8b_write_after_operator_revise"]))
        self.assertTrue(rule_cells["R8a_write_target_row"].isdisjoint(rule_cells["R8c_write_repair_after_sql_error"]))
        self.assertTrue(
            rule_cells["R8b_write_after_operator_revise"].isdisjoint(rule_cells["R8c_write_repair_after_sql_error"])
        )

        # 5. Result: `R4` (`evidence_evaluation`) and `R10` (`post_mutation_verified`) are 100% disjoint,
        # and both `empty_set_settled` and `point_settled` are inhabited on Result turns.
        self.assertTrue(rule_cells["R4_result_readonly_answer"].isdisjoint(rule_cells["R10_result_after_verify"]))
        result_idents = {
            c[2] for c in (rule_cells["R4_result_readonly_answer"] | rule_cells["R10_result_after_verify"])
        }
        self.assertEqual(result_idents, {"point_settled", "empty_set_settled"})

        # 6. Hold (`Abstain`): all 5 causal blockers are inhabited on `src1`, and `R5`, `R7b`, `R7c` are 100%
        # disjoint from one another and from `{R7a, R7d}` (catching any `"read-only"` prompt-substring collapse).
        abstain_resolvabilities = {
            t.epistemic.resolvability for t in tapes if t.expected_mode == "Abstain"
        }
        self.assertEqual(
            abstain_resolvabilities,
            {
                "blocked_readonly_access",
                "blocked_operator_veto",
                "blocked_policy_hold",
                "blocked_missing_target",
                "blocked_fk_constraint",
            },
        )
        self.assertEqual(
            {(c[2], c[3]) for c in rule_cells["R5_abstain_zero_rows"]},
            {("mutation_target_absent", "blocked_missing_target")},
        )
        self.assertEqual({c[3] for c in rule_cells["R7b_abstain_operator_veto"]}, {"blocked_operator_veto"})
        self.assertEqual({c[3] for c in rule_cells["R7c_abstain_readonly_session"]}, {"blocked_readonly_access"})
        self.assertEqual({c[3] for c in rule_cells["R7a_abstain_fk_restrict"]}, {"blocked_fk_constraint"})
        self.assertIn("blocked_policy_hold", {c[3] for c in rule_cells["R7d_abstain_policy_hold"]})
        r7_constraint_or_policy = rule_cells["R7a_abstain_fk_restrict"] | rule_cells["R7d_abstain_policy_hold"]
        for distinct_hold in (
            rule_cells["R5_abstain_zero_rows"],
            rule_cells["R7b_abstain_operator_veto"],
            rule_cells["R7c_abstain_readonly_session"],
        ):
            self.assertTrue(distinct_hold.isdisjoint(r7_constraint_or_policy))


if __name__ == "__main__":
    unittest.main()
