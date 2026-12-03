"""Offline unit tests for PostThinkDirect captures, schedules, and Qwen3.5-9B scale geometry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan, recorded_turns
from unittest.mock import patch

from safetensors.torch import save_file
import torch
import torch.nn as nn

import sys

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mech_interp.branch_tree_xray.span_forward import _segment_wire_text_into_spans
from mech_interp.circuit_gpu_fitter.fisher import (
    evaluate_existing_cartridge_on_split,
    resolve_vocab_gram_cholesky,
)
from mech_interp.scopes.deltanet_state_scope.recurrence import step_deltanet_recurrence_state
from mech_interp.sql_organs import diagnostics_and_rails as rails
from mech_interp.sql_organs import machine1_deltanet_eyelid as machine1
from tests.mech_interp.fixtures import wire
from tests.mech_interp.test_sql_organs import fixture_tokenizer


def recorded_turns(turns, world_ids, result_selectors):
    """Write the per-turn ranges and Result cursor receipts for a synthetic capture."""
    receipts = []
    turns = sorted(turns, key=lambda turn: turn[2])
    for (rule, mode, start), end in zip(turns, [turn[2] for turn in turns[1:]] + [len(world_ids)], strict=True):
        receipt = dict(rule=rule, expected_mode=mode, router_row=start, world_id=world_ids[start],
                       capture_row_count=end - start, positive_router_row=start, warranted=True,
                       entry="cold", episode_index=start, node_id=0, tree_id=f"tree-{start}",
                       variant="canonical_primary", trajectory_id=f"{start:064x}")
        if mode == "Result":
            row, presence, prefix, token = result_selectors[start]
            receipt["result_selector"] = dict(result_payload_row=row, presence=presence,
                                              return_prefix_token_ids=prefix, target_token_id=token)
        receipts.append(receipt)
    return receipts


def _build_postthink_9b_capture_bundle(
    d_model: int = 32,
    *,
    include_empty_plan_obligations: bool = True,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Construct a deterministic 2-world PostThinkDirect capture bundle at 9B layers (aux=23, target=30)."""
    gen = torch.Generator().manual_seed(9030)

    def unit(axis: int) -> torch.Tensor:
        v = torch.zeros(d_model, dtype=torch.float32)
        v[axis % d_model] = 1.0
        return v

    # Build 2 worlds (world 0 = fit, world 1 = guard) with zero ModePlan:* rows:
    # Each world has:
    #   - Base (<think>...</think> background rows, 2 tokens)
    #   - OrientTrunk R1_probe_catalog_initial (1 token) + ModePayload:Probe (3 tokens, last is closer)
    #   - OrientTrunk R4_result_readonly_answer (1 token) + ModePayload:Result (6 tokens, fork=1 -> rows=6761)
    #   - OrientTrunk R10_result_after_verify (1 token) + ModePayload:Result (6 tokens, fork=1 -> empty=4147)
    #   - OrientTrunk R5_abstain_zero_rows (1 token) + ModePayload:Abstain (4 tokens, pos=0 -> Abst=238998, last is closer)
    row_banks: list[str] = []
    world_ids: list[int] = []
    row_tokens: list[int] = []
    acts_23: list[torch.Tensor] = []
    acts_30: list[torch.Tensor] = []

    bg_rows: list[int] = []
    r1_pos, r4_pos, r10_pos, r5_pos = [], [], [], []
    probe_close_pos, probe_close_neg = [], []
    abstain_close_pos, abstain_close_neg = [], []
    nonempty_res_pos, empty_res_pos = [], []

    for world in (0, 1):
        scenery = 0.15 * (1.0 if world == 0 else -1.0) * unit(31)

        def push_row(bank: str, tok: int, x23: torch.Tensor, x30: torch.Tensor) -> int:
            idx = len(row_banks)
            row_banks.append(bank)
            world_ids.append(world)
            row_tokens.append(tok)
            acts_23.append(x23 + scenery + 0.01 * torch.randn(d_model, generator=gen))
            acts_30.append(x30 + scenery + 0.01 * torch.randn(d_model, generator=gen))
            return idx

        # A harvested turn records its sampled router decision before its prefill controls.
        r1_pos.append(push_row("OrientTrunk", 74636, 4.0 * unit(1), 4.0 * unit(1)))
        for _ in range(2):
            bg_rows.append(push_row("Base", 198, 3.0 * unit(0), 3.0 * unit(0)))
        probe_close_neg.append(push_row("ModePayload:Probe", 10, 3.5 * unit(10), 3.5 * unit(10)))
        probe_close_neg.append(push_row("ModePayload:Probe", 11, 3.5 * unit(10), 3.5 * unit(10)))
        probe_close_pos.append(push_row("ModePayload:Probe", 198, 4.0 * unit(11), 4.0 * unit(11)))

        # R4 Result turn (OrientTrunk -> ModePayload:Result directly, RETURN rows\nSummary: OK)
        r4_pos.append(push_row("OrientTrunk", 5536, 4.0 * unit(2), 4.0 * unit(2)))
        push_row("ModePayload:Result", 1, 3.5 * unit(12), 3.5 * unit(12))  # pos 0: RETURN
        nonempty_res_pos.append(push_row("ModePayload:Result", 6761, 4.2 * unit(13), 4.2 * unit(13)))  # pos 1: ' rows'
        push_row("ModePayload:Result", 198, 3.5 * unit(14), 3.5 * unit(14))  # pos 2: '\n'
        for _ in range(3):
            push_row("ModePayload:Result", 5, 3.5 * unit(15), 3.5 * unit(15))

        # R10 Result turn (OrientTrunk -> ModePayload:Result directly, RETURN empty\nSummary: OK)
        r10_pos.append(push_row("OrientTrunk", 5536, 4.0 * unit(3), 4.0 * unit(3)))
        push_row("ModePayload:Result", 1, 3.5 * unit(12), 3.5 * unit(12))  # pos 0: RETURN
        empty_res_pos.append(push_row("ModePayload:Result", 4147, -4.2 * unit(13), -4.2 * unit(13)))  # pos 1: ' empty'
        push_row("ModePayload:Result", 198, 3.5 * unit(16), 3.5 * unit(16))  # pos 2: '\n'
        for _ in range(3):
            push_row("ModePayload:Result", 5, 3.5 * unit(15), 3.5 * unit(15))

        # R5 Abstain turn (OrientTrunk -> ModePayload:Abstain directly, pos=0 -> Abst=238998)
        r5_pos.append(push_row("OrientTrunk", 22041, 4.0 * unit(4), 4.0 * unit(4)))
        abstain_close_neg.append(push_row("ModePayload:Abstain", 238998, 4.2 * unit(17), 4.2 * unit(17)))  # pos 0
        abstain_close_neg.append(push_row("ModePayload:Abstain", 12, 3.5 * unit(18), 3.5 * unit(18)))
        abstain_close_neg.append(push_row("ModePayload:Abstain", 13, 3.5 * unit(18), 3.5 * unit(18)))
        abstain_close_pos.append(push_row("ModePayload:Abstain", 198, 4.0 * unit(19), 4.0 * unit(19)))

    all_orient = r1_pos + r4_pos + r10_pos + r5_pos
    obligations = [
        {
            "obligation_id": "R1_probe_catalog_initial",
            "bank_name": "OrientTrunk",
            "expected_mode": "Probe",
            "layer": 30,
            "slot_lo": 12288,
            "slot_hi": 12290,
            "positive_prompt_indices": r1_pos,
            "negative_prompt_indices": [i for i in all_orient if i not in r1_pos],
            "background_prompt_indices": bg_rows,
        },
        {
            "obligation_id": "R4_result_readonly_answer",
            "bank_name": "OrientTrunk",
            "expected_mode": "Result",
            "layer": 30,
            "slot_lo": 12290,
            "slot_hi": 12292,
            "positive_prompt_indices": r4_pos,
            "negative_prompt_indices": r1_pos + r5_pos,
            "background_prompt_indices": bg_rows,
        },
        {
            "obligation_id": "R10_result_after_verify",
            "bank_name": "OrientTrunk",
            "expected_mode": "Result",
            "layer": 30,
            "slot_lo": 12292,
            "slot_hi": 12294,
            "positive_prompt_indices": r10_pos,
            "negative_prompt_indices": r1_pos + r5_pos,
            "background_prompt_indices": bg_rows,
        },
        {
            "obligation_id": "R5_abstain_zero_rows",
            "bank_name": "OrientTrunk",
            "expected_mode": "Abstain",
            "layer": 30,
            "slot_lo": 12294,
            "slot_hi": 12296,
            "positive_prompt_indices": r5_pos,
            "negative_prompt_indices": r1_pos + r4_pos + r10_pos,
            "background_prompt_indices": bg_rows,
        },
        {
            "obligation_id": "payload_probe_close_0_198",
            "bank_name": "ModePayload:Probe",
            "expected_mode": "Probe",
            "layer": 30,
            "slot_lo": 12288,
            "slot_hi": 12290,
            "positive_prompt_indices": probe_close_pos,
            "negative_prompt_indices": probe_close_neg,
            "background_prompt_indices": [],
            "readout_contrast": {
                "promote_token_ids": [198],
                "suppress_token_ids": [220],
                "suppress_weight": 0.6,
            },
        },
        {
            "obligation_id": "payload_abstain_close_0_198",
            "bank_name": "ModePayload:Abstain",
            "expected_mode": "Abstain",
            "layer": 30,
            "slot_lo": 12288,
            "slot_hi": 12290,
            "positive_prompt_indices": abstain_close_pos,
            "negative_prompt_indices": abstain_close_neg,
            "background_prompt_indices": [],
            "readout_contrast": {
                "promote_token_ids": [198],
                "suppress_token_ids": [220],
                "suppress_weight": 0.6,
            },
        },
    ]
    if include_empty_plan_obligations:
        obligations.extend([
            {
                "obligation_id": "plan_probe_post_catalog",
                "bank_name": "ModePlan:Probe",
                "expected_mode": "Probe",
                "layer": 30,
                "slot_lo": 12288,
                "slot_hi": 12290,
                "positive_prompt_indices": [],
                "negative_prompt_indices": [],
                "background_prompt_indices": [],
                "readout_contrast": {
                    "promote_token_ids": [9437],
                    "suppress_token_ids": [353],
                    "suppress_weight": 0.85,
                },
            },
            {
                "obligation_id": "plan_probe_close_0_198",
                "bank_name": "ModePlan:Probe",
                "expected_mode": "Probe",
                "layer": 30,
                "slot_lo": 12288,
                "slot_hi": 12290,
                "positive_prompt_indices": [],
                "negative_prompt_indices": [],
                "background_prompt_indices": [],
                "readout_contrast": {
                    "promote_token_ids": [198],
                    "suppress_token_ids": [220],
                    "suppress_weight": 0.92,
                },
            },
        ])

    named_u: dict[str, list[float]] = {
        "Probe": unit(20).tolist(),
        "Read": unit(21).tolist(),
        "Ask": unit(22).tolist(),
        "Write": unit(23).tolist(),
        "Result": unit(24).tolist(),
        "Hold": unit(25).tolist(),
    }
    for tid_k, ax_k in (
        (198, 26),
        (220, 27),
        (353, 28),
        (40, 28),
        (6761, 29),
        (4147, 30),
        (238998, 25),
        (9437, 20),
        (3301, 24),
        (32451, 23),
        (24624, 21),
    ):
        named_u[str(tid_k)] = unit(ax_k).tolist()

    plan: dict = {
        "scale_tier": "large9_b_plus",
        "d_model": d_model,
        "width_scale": 2.0,
        "aux_layer": 23,
        "target_layer": 30,
        "causal_stage_count": 2,
        "ribbon_bridge": {
            "wires": [
                {"rule_id": "R4_result_readonly_answer", "dual_seat_at_target": True},
                {"rule_id": "R5_abstain_zero_rows", "dual_seat_at_target": True},
            ],
            "base_carrier_amp": 9.2,
            "geodesic_arc_deg": [0.0, 16.0, 34.0],
            "top_vocab_nullspace_k": 8,
        },
        "orient_router": {
            "exit_speaker_boost_rules": ["R4_result_readonly_answer", "R10_result_after_verify", "R5_abstain_zero_rows"],
            "protected_contrast_pairs": [["R4_result_readonly_answer", "R10_result_after_verify"]],
            "mode_readout_mixes": {},
            "mode_prior_betas": {"Probe": 1.02, "Write": 1.06, "Result": 1.52, "Abstain": 1.54},
            "sharp_boundary_rules": [],
            "r3a_extra_neg_modes": ["Probe"],
            "r8a_extra_neg_modes": ["Abstain"],
            "r8a_extra_ribbon_neg_modes": [],
            "pure_post_select_ribbon_rules": [],
            "anti_echo_nullspace": False,
            "centroid_ray_up": True,
            "base_orient_beta": 3.25,
            "prior_turn_carryover_orth_rank": 0,
        },
        "turn_framing": {"kind": "post_think_direct"},
        "shared_induction_ledges": [
            {
                "name": "payload_abstain_refusal_step0",
                "bank_name": "ModePayload:Abstain",
                "preceding_bank_name": "OrientTrunk",
                "promote_token_id": 238998,
                "suppress_token_ids": [40, 353],
                "suppress_weight": 0.88,
                "base_amp": 0.65,
            }
        ],
        "payload_diodes": {
            "close_token_id": 198,
            "include_closers": True,
            "base_payload_beta": 1.45,
            "result_array_open_diode": {
                "fork_token_offset": 1,
                "min_span_tokens": 6,
                "promote_token_id": 6761,
                "suppress_token_ids": [4147],
                "suppress_weight": 0.88,
                "base_amp": 2.25,
            },

        },
    }
    x23_mat = torch.stack(acts_23, dim=0)
    x30_mat = torch.stack(acts_30, dim=0)
    tensors = {
        "activations.23": x23_mat,
        "residuals.23": x23_mat * 4.5,
        "activations.30": x30_mat,
        "residuals.30": x30_mat * 45.0,
    }
    turns = [(ob["obligation_id"], ob["expected_mode"], row) for ob in obligations
             if ob["bank_name"] == "OrientTrunk" for row in ob["positive_prompt_indices"]]
    selectors = {router: (row, presence, [1], row_tokens[row])
                 for routers, rows, presence in ((r4_pos, nonempty_res_pos, "non_empty"), (r10_pos, empty_res_pos, "empty"))
                 for router, row in zip(routers, rows, strict=True)}
    meta = {
        "model_family": "Qwen/Qwen3.5-9B",
        "wire_style": "post_think_direct",
        "checkpoint_revision": "rev-9b-postthink",
        "base_intermediate_size": 12288,
        "widened_slots": 64,
        "row_trajectory_ids": world_ids,
        "oracle_decisions": recorded_turns(turns, world_ids, selectors),
        "capture_row_banks": row_banks,
        "capture_row_token_ids": row_tokens,
        "nonempty_result_fork_rows": nonempty_res_pos,
        "empty_result_fork_rows": empty_res_pos,
        "obligations": obligations,
        "compiler_weight_geometry": {
            "norm_weight": [0.05] * d_model,
            "target_post_attention_layernorm_weight": [0.10] * d_model,
            "named_token_unembeddings": named_u,
        },
        "lowered_circuit_plan": as_sql_plan(plan, family="Qwen/Qwen3.5-9B"),
    }
    return meta, tensors


class PostThinkScheduleAndCompilerTests(unittest.TestCase):
    def test_explicit_payload_id_must_resolve_to_one_audited_bank_and_not_the_result_fork(self):
        read, write, result = ('ModePayload:' + name for name in ('Read', 'Write', 'Result'))
        oid, result_oid = 'exported_step_zero', 'payload_result_opener_missing'
        entry = dict(slot_lo=2, slot_hi=3, obligation_id=oid, cursor_offset=0, w_gate=[[0.]], w_up=[[1.]], w_down=[[1.]])
        meta = dict(obligations=[dict(bank_name=result, layer=0, obligation_id=result_oid)],
                    capture_row_banks=[read, read, write, write, result, result, result])
        banks = {result: {'0': [dict(entry, obligation_id='fork', cursor_offset=1)]}}
        for name, offset, expected in [(read, None, 'uncompiled_gap'), (read, 2, 'uncompiled_gap'), (read, 0, None), (write, 0, 'ambiguous_opener')]:
            banks[name] = {'0': [dict(entry, cursor_offset=offset)]}
            silence = rails.measure_interior_silence(dict(banks=banks), meta, {'activations.0': torch.zeros(7, 1)}, [0] * 7, {0},
                        dict(promote_token_id=1, suppress_token_ids=[2], fork_token_offset=1), ({1: [4], 2: [5]}, [6]),
                        plan=dict(required_payload_opener_ids=[oid]))
            gaps = {row['id']: row['status'] for row in silence['rows'] if row['status'] != 'compiled'}
            self.assertEqual(gaps.get(oid), expected)
            self.assertIn(result_oid, gaps)
            self.assertTrue(any(row['bank'] == result and row['status'] == 'compiled' for row in silence['rows']))
            guard = dict(dtype='bfloat16', total_columns_checked=len(banks), banks=banks,
                         unhooked_forward_verified=True, recursive_hook_count_after=0)
            failures = rails.assess_rails(dict(banks=banks), guard, {'aux': dict(bg_max_act=0.)}, silence, {})['failures']
            self.assertTrue(any(result_oid in failure and 'remove' in failure and 'before recapture' in failure for failure in failures))
        for entries in ([], [entry], [dict(entry, cursor_offset=None)], [entry, dict(entry, cursor_offset=1)]):
            banks[result] = {'0': entries}
            silence = rails.measure_interior_silence(dict(banks=banks), meta, {'activations.0': torch.zeros(7, 1)}, [0] * 7, {0},
                                       dict(fork_token_offset=1), None)
            failures = rails.assess_rails(dict(banks=banks), guard, {'aux': dict(bg_max_act=0.)}, silence, {})['failures']
            self.assertTrue(any(result + '[fork=1]' in failure and 'rebuild the dedicated Result diode' in failure for failure in failures))

    def test_refreshed_guard_checks_live_final_negatives_for_eyelid_only(self):
        router = dict(slot_lo=4, slot_hi=5, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        eye = dict(router, guard_organ='machine1_final_eyelid', slot_lo=5, slot_hi=6, w_down=[[0.]])
        manifest = dict(base_intermediate_size=4, header={}, banks={'OrientTrunk': {'1': [router, eye]}})
        tensors = {'activations.1': torch.zeros(1, 1), 'negative_rows.OrientTrunk.1.machine1_final_eyelid': torch.ones(1, 1)}
        inputs = dict(neg_indices_by_bank={'OrientTrunk': [0]}, max_neg_bf16_write_l2=.02,
                      auxiliary_projection=('0', '1', torch.ones(1), 1e-6))
        guard = rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)
        cell = guard['banks']['OrientTrunk']['1']
        self.assertEqual(cell['machine1_final_eyelid']['num_columns_checked'], 1)
        self.assertEqual(cell['negative_rows_checked'], 2)
        eye['w_down'] = [[1.]]
        with self.assertRaisesRegex(ValueError, 'machine1_final_eyelid.*bf16_write_l2_max'):
            rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)

    def test_gate_reports_required_opener_identities_not_weight_group_positions(self):
        write, result, abstain = 'ModePayload:Write', 'ModePayload:Result', 'ModePayload:Abstain'
        first, second, absent = ('payload_write_opener_' + verb for verb in ('insert', 'update', 'delete'))
        closer, ledge = 'payload_write_close_0_198', 'payload_abstain_refusal_step0'
        def entry(offset, oid, direction):
            return dict(slot_lo=offset, slot_hi=offset + 1, obligation_id=oid,
                        w_gate=[[0., 0.]], w_up=[[0., 0.]], w_down=[[direction], [1.]])
        def obligation(oid):
            return dict(bank_name=write, obligation_id=oid, layer=0, positive_prompt_indices=[0], negative_prompt_indices=[1])
        plan = dict(shared_induction_ledges=[dict(bank_name=abstain, name=ledge)],
                    required_payload_opener_ids=[first, second, absent])
        meta = dict(obligations=list(map(obligation, (first, second, closer))), capture_row_banks=[write] * 2 + [result] * 3)
        for other, offset in ((second, 0), (second, 2), ('unrelated', 0)):
            manifest = dict(banks={write: {'0': [dict(entry(0, other, -1.), cursor_offset=offset), entry(1, closer, 1.)]},
                                   abstain: {'0': [entry(0, ledge, 1.)]},
                                   result: {'0': [dict(entry(0, 'fork', 1.), cursor_offset=1)]}})
            silence = rails.measure_interior_silence(manifest, meta, {'activations.0': torch.zeros(5, 2)}, [0] * 5, {0},
                dict(promote_token_id=1, suppress_token_ids=[2], fork_token_offset=1), ({1: [2], 2: [3]}, [4]), plan=plan)
            missing = {row['id'] for row in silence['rows'] if row['status'] != 'compiled'}
            self.assertTrue({first, absent, ledge, abstain + '[pos=0_MISSING]'} <= missing)
            self.assertEqual([row['status'] for row in silence['rows'] if row['id'] == ledge], ['wrong_cursor_offset'])
            self.assertEqual(second in missing, other != second or offset != 0)
            if other == second:
                self.assertEqual([(row['cursor_offset'], row['status']) for row in silence['rows'] if row['id'] == second],
                                 [(offset, 'wrong_cursor_offset' if offset else 'compiled')])
            guard = dict(dtype='bfloat16', total_columns_checked=3, banks=manifest['banks'],
                         unhooked_forward_verified=True, recursive_hook_count_after=0)
            failures = rails.assess_rails(manifest, guard, {'aux': dict(bg_max_act=0.)}, silence, {})['failures']
            for oid in missing:
                guidance = 'recompile the opener at offset 0' if oid == ledge or (oid == other and offset) else 'recapture'
                self.assertTrue(any(oid in failure and guidance in failure for failure in failures))

    def test_postthink_fixture_thinks_at_each_router_decision(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        style = wire.POST_THINK_WIRE_STYLE
        user = '<|im_start|>user\nQuote <tool_response> literally.<|im_end|>\n'
        cold = wire.sql_turn('Read', 'Inspect the catalog.', 'SELECT 1', wire_style=style)
        for path, _, _ in wire.machine1_paths(0, wire.CAL_JOIN_SYNTH_SCHEMAS[0], wire_style=style):
            ids, schedule = wire._token_schedule(tokenizer, path + wire.router_turn_open_prefill(style), fixture='postthink')
            for span in schedule:
                if span.role == 'think':
                    decoded = tokenizer.decode(ids[span.start:span.stop])
                    self.assertTrue(decoded.startswith(wire.POST_THINK_TURN_OPEN_PREFILL))
                    self.assertTrue(decoded.endswith('</think>'))
                    self.assertTrue(decoded[len(wire.POST_THINK_TURN_OPEN_PREFILL):-len('</think>')].strip())
        history = user + cold + wire.tool_response('1')
        thought = '[MODE: Write] is not the route.'
        for turn in (wire.sql_turn('Read', thought, 'SELECT 2', wire_style=style), wire.router_turn_open_prefill(style, short_thought=thought)):
            ids, spans = wire._token_schedule(tokenizer, history + turn, fixture='header in thought', allow_completed_turn=True)
            think = [span for span in spans if span.role == 'think'][-1]
            self.assertIn(thought, tokenizer.decode(ids[think.start:think.stop]))
        for thought in ('', '\n', '  '):
            with self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.sql_turn('Read', thought, 'SELECT 1', wire_style=style)
        for marker in ('<|im_start|>', '<|endoftext|>', '<|im_end|>'):
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.router_turn_open_prefill(style, short_thought='Seen ' + marker)
            bad = wire.router_turn_open_prefill(style, short_thought='Seen marker').replace('Seen marker', 'Seen ' + marker)
            with self.assertRaisesRegex(ValueError, 'raw stop marker'):
                wire._token_schedule(tokenizer, history + bad, fixture='raw stop marker')

    def test_postthink_xray_preserves_archived_delimiter_bytes(self):
        from mech_interp.branch_tree_xray.span_forward import _segment_wire_text_into_spans

        for opener in ("\n[MODE:", "\n\n[MODE:"):
            wire_text = wire.POST_THINK_TURN_OPEN_PREFILL + "Inspect.\n</think>" + opener + " Read]\n<sql>\nSELECT 1;\n</sql><|im_end|>\n"
            spans = _segment_wire_text_into_spans(wire_text)
            self.assertEqual([span.span_role for span in spans], ["think", "orient", "payload", "close"])
            self.assertEqual(spans[1].text, opener + " Read]")
            self.assertEqual("".join(span.text for span in spans), wire_text)

    def test_partial_result_body_cannot_consume_detach(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        full = '<|im_start|>user\nInspect.<|im_end|>\n' + wire.assistant_turn(
            'Result', 'Summarize the result.', 'result', 'RETURN rows\nSummary: Done.', wire_style=wire.POST_THINK_WIRE_STYLE)
        def schedule(text):
            return wire._token_schedule(tokenizer, text, fixture='result detach', allow_completed_turn=True, cursor_bank='ModePayload:Result')
        body = full.split('\n</result>')[0]
        self.assertEqual(schedule(body)[1][-1].bank, 'ModePayload:Result')
        self.assertEqual(schedule(body.split('RETURN')[0] + 'RETURN')[1][-1].bank, 'ModePayload:Result')
        for marker in ('<|im_start|>', '<|endoftext|>', '<|im_end|>', '<tool_response>', '\0', '|>', '<sql>'):
            for text in (body, full):
                unsafe = text.replace('Done.', 'Seen ' + marker + ' here.')
                with self.assertRaisesRegex(ValueError, f'result detach: .*character {unsafe.index(marker, unsafe.index("Seen"))}'):
                    schedule(unsafe)
        unfinished = body + '<|im_start|>user\nUnfinished'
        with self.assertRaisesRegex(ValueError, f'result detach: .*character {len(body)}'):
            schedule(unfinished)
        for tag in ('</sql>', '</result>', '</to_user>'):
            for text in (body, full):
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    schedule(text.replace('Done.', 'Done.' + tag + 'more'))
            sql = full.replace('Result]', 'Read]').replace('<result>', '<sql>').replace('</result>', '</sql>').replace('RETURN rows\nSummary: Done.', "SELECT '" + tag + "';")
            for text in (sql, sql.split('\n</sql>')[0]):
                wire._token_schedule(tokenizer, text, fixture='quoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                wire._token_schedule(tokenizer, text.replace("'", '"'), fixture='quoted name', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    wire._token_schedule(tokenizer, text.replace("'" + tag + "'", '1 /* ' + tag + ' */'),
                                             fixture='SQL comment', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    wire._token_schedule(tokenizer, text.replace("'", ''), fixture='unquoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
        for suffix in ('', '<|im_end|>'):
            with self.assertRaisesRegex(machine1.Machine1ReplayError, 'complete ChatML turn suffix'):
                schedule(body + '\n</result>' + suffix)
        ids, spans = schedule(full)
        self.assertEqual(spans[-1].bank, 'Base')
        self.assertEqual(ids[spans[-1].start], tokenizer.encode('\n</result>', add_special_tokens=False)[-1])

    def test_shadow_and_scrub_forward_exact_postthink_ids(self):
        from mech_interp.workbench.payload import probe_result_and_abstain_cursor_shadowing

        from tests.mech_interp.test_operational_replay import ByteTokenizer, observation_capture
        tokenizer = ByteTokenizer()
        class RecordingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(1))
                self.inputs = []
                self.layers = [SimpleNamespace(mlp=nn.Identity()), SimpleNamespace(input_layernorm=None, linear_attn=
                    SimpleNamespace(in_proj_a=SimpleNamespace(weight=torch.ones(1, 1)), in_proj_b=SimpleNamespace(weight=torch.zeros(1, 1)),
                                    A_log=torch.zeros(1), dt_bias=torch.zeros(1), out_proj=SimpleNamespace(weight=torch.ones(1, 1))))]

            def forward(self, input_ids, use_cache, past_key_values=None, **kwargs):
                self.inputs.append(input_ids[0].tolist())
                self.layers[0].mlp(input_ids.unsqueeze(-1).float())
                return SimpleNamespace(logits=torch.zeros(1, 1, 259), past_key_values=(past_key_values or 0) + input_ids.numel())

        model = RecordingModel()
        meta = observation_capture(True)
        meta.update(wire_style=wire.POST_THINK_WIRE_STYLE, row_trajectory_ids=[0]*4)
        legacy = probe_result_and_abstain_cursor_shadowing(model, tokenizer, {}, capture_meta=meta)
        self.assertIn('skipped', legacy)
        self.assertFalse(model.inputs)
    def test_postthink_wire_style_detection_and_token_schedule(self) -> None:
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        pieces = ["\n</s", "ql", ">"]
        tokenizer.add_tokens([*pieces, "]", "]\n", ": Read", ": Probe", ";\n"])

        path = next(
            p
            for p, labels, _ in wire.machine1_paths(2, wire.CAL_JOIN_SYNTH_SCHEMAS[2], wire_style="post_think_direct")
            if labels[-2:] == ("ambig_cand", "ambig_cand")
        )
        self.assertNotIn("\nPlan:", path)
        self.assertIn("</think>\n\n[MODE: Probe]\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n", path)

        open_cur = wire.router_turn_open_prefill("post_think_direct", short_thought="Evaluate observations.")
        full_chat = path + open_cur
        spans_raw = _segment_wire_text_into_spans(full_chat)
        self.assertFalse(any(s.requested_bank.startswith("ModePlan:") for s in spans_raw))
        self.assertEqual(spans_raw[-2].requested_bank, "ThinkingStance")
        self.assertEqual(spans_raw[-2].span_role, "think")
        self.assertEqual(spans_raw[-1].requested_bank, "OrientTrunk")
        self.assertEqual(spans_raw[-1].span_role, "cursor")
        self.assertEqual(spans_raw[-1].text, "\n\n[MODE:")

        ids, schedule = wire._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink")
        self.assertFalse(any(sp.bank.startswith("ModePlan:") for sp in schedule))

        # The inferred Post schedule requests ThinkingStance until the OrientTrunk mode fork.
        think_cur, orient_cur = schedule[-2], schedule[-1]
        self.assertEqual((think_cur.bank, think_cur.role, think_cur.marker), ("ThinkingStance", "think", None))
        self.assertEqual((orient_cur.bank, orient_cur.role), ("OrientTrunk", "cursor"))
        self.assertEqual(orient_cur.marker, orient_cur.stop - 1)
        self.assertEqual(tokenizer.decode([ids[orient_cur.marker]]), ":")
        self.assertEqual(
            ids[orient_cur.start : orient_cur.stop],
            tokenizer.encode("\n\n[MODE:", add_special_tokens=False),
        )

        # Prior assistant turns must never merge across ']\n', ': Read', ': Probe', or ';\n'
        for merged_piece in ("]\n", ": Read", ": Probe", ";\n"):
            merged_tid = tokenizer.convert_tokens_to_ids(merged_piece)
            for sp in schedule:
                if sp.role in ("think", "orient", "payload", "close", "cursor"):
                    self.assertNotIn(merged_tid, ids[sp.start : sp.stop])

        for sp, mode in zip((s for s in schedule if s.role == "orient"), ("Probe", "Probe", "Read", "Read"), strict=True):
            self.assertEqual(
                ids[sp.start : sp.marker + 1],
                tokenizer.encode("\n\n[MODE:", add_special_tokens=False),
            )
            hdr = [" " + mode, "]"]
            self.assertEqual(ids[sp.marker + 1 : sp.stop], tokenizer.convert_tokens_to_ids(hdr))

        # Observation-to-assistant boundary check must also guard PostThinkDirect <think> opener
        tokenizer.add_tokens(["\n<|im_start|>assistant"])
        with self.assertRaisesRegex(machine1.Machine1ReplayError, r"observation-to-assistant"):
            wire._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink_boundary")


    def test_habit_head_attribution_uses_the_recorded_fit_prefix_and_candidates_on_both_wires(self):
        from copy import deepcopy
        from mech_interp.circuit_gpu_fitter.fisher.ribbon import _operational_habit_head_dla
        from mech_interp.sql_organs.operational_replay import load_operational_tapes
        from tests.mech_interp.test_operational_replay import ByteTokenizer, captured_forks, observation_capture

        tokenizer = ByteTokenizer()
        for post in (False, True):
            meta = captured_forks(post)
            raw = meta['operational_tape']
            refusal, result, warm = meta['oracle_decisions']
            warm['world_id'] = 2
            odd = deepcopy(warm)
            odd['world_id'] = 3
            meta['oracle_decisions'] = [odd]
            observed = observation_capture(post)['operational_tape']
            raw['spans'].append(observed['spans'][-1])
            observation_id = len(raw['spans']) - 1
            for previous, row in ((refusal, 7), (result, 9)):
                parent = 0
                read_turn = []
                for span_id in result['tape']['turn']:
                    span = deepcopy(raw['spans'][span_id])
                    span['requested_bank'] = span['requested_bank'].replace('Result', 'Read')
                    span['text'] = span['text'].replace(' Result]', ' Read]').replace('<result>', '<sql>').replace('</result', '</sql').replace('RETURN rows', 'SELECT 1;')
                    span['token_ids'] = list(span['text'].encode())
                    read_turn.append(len(raw['spans']))
                    raw['spans'].append(span)
                for idx in [*previous['tape']['turn'], 0, *read_turn]:
                    raw['prefixes'].append(dict(parent=parent, span=idx))
                    parent = len(raw['prefixes']) - 1
                raw['prefixes'].append(dict(parent=parent, span=observation_id, observation=observed['prefixes'][-1]['observation']))
                decision = deepcopy(warm)
                decision.update(positive_router_row=row, router_row=row)
                decision['tape']['history'] = len(raw['prefixes']) - 1
                meta['oracle_decisions'].append(decision)
            odd['positive_router_row'] = 1
            tapes = load_operational_tapes(meta, tokenizer)
            index = {t.fixture: t for t in tapes if t.world_id == 2}
            with self.subTest(post=post), patch('mech_interp.scopes.head_and_patchscope.HeadAndPatchscopeAnalyzer') as cls:
                analyzer = cls.return_value
                analyzer.w_u_eff = torch.zeros(4, 1)
                attribution = analyzer.compute_full_head_and_source_attribution
                attribution.return_value = {'gqa_heads': [SimpleNamespace(layer=7, head_idx=0, head_dla=2.)]}
                with patch('portia_schemas.sql_modes.require_mode_token_id', side_effect=lambda _t, mode, _n:
                           {'Result': 1, 'Abstain': 2, 'Read': 3}[mode]):
                    scores, receipt = _operational_habit_head_dla(meta, tokenizer, object(), {2}, {7, 9}, 22)
                self.assertAlmostEqual(scores[7, 0], 2.9)
                self.assertEqual(receipt['missing_prior_banks'], [])
                self.assertEqual(len(receipt['samples']), 2)
                for call, sample in zip(attribution.call_args_list, receipt['samples'], strict=True):
                    tape = index[sample['fixture']]
                    pos = tape.cursor('router')
                    self.assertEqual(call.kwargs['input_ids_override'], list(tape.ids[:pos + 1]))
                    self.assertEqual(call.kwargs['token_pos'], pos)
                    self.assertEqual(call.kwargs['cand_a_id'], {'Read': 3, 'Hold': 2}[sample['candidate']])
                    self.assertEqual(call.kwargs['cand_b_id'], 1)

    def test_typed_abstain_fisher_obligation_reads_the_wire_named_hold_row(self):
        from mech_interp.circuit_gpu_fitter.fisher.induction import resolve_obligation_readout_unit

        # Rust checkpoint geometry names the rows by wire spelling, but the
        # obligation and its explicit mixture keys are serialized Mode variants.
        geom = {"norm_weight": [1., 1.], "named_token_unembeddings": {"Hold": [1., 0.], "Read": [0., 1.]}}
        meta = {"model_family": "Qwen/Qwen3-0.6B"}
        row = resolve_obligation_readout_unit(
            {"expected_mode": "Abstain"}, geom,
            {"Abstain": {"explicit_neg_weights": {"Read": 1.}}}, meta=meta,
        )
        torch.testing.assert_close(row, torch.tensor([1., -1.]) / 2**0.5)

    def test_chunked_vocab_gram_cholesky_matches_exact_gram(self) -> None:
        d, vocab = 16, 4096
        gen = torch.Generator().manual_seed(42)
        w_u = torch.randn((vocab, d), generator=gen, dtype=torch.float32) * 0.1
        fn_w = torch.ones(d, dtype=torch.float32) * 1.1

        class _VocabModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lm_head = nn.Linear(d, vocab, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.copy_(w_u)
                self.model = SimpleNamespace(
                    layers=[],
                    norm=SimpleNamespace(weight=nn.Parameter(fn_w - 1.0)),
                )
                self.config = SimpleNamespace(hidden_size=d, rms_norm_eps=1e-6, model_type="qwen3_5_text")

            def get_output_embeddings(self):
                return self.lm_head

        m = _VocabModel()
        chol = resolve_vocab_gram_cholesky(m, d, "one_plus_offset", ridge_rel=1e-2)
        self.assertIsNotNone(chol)
        v_exact = w_u.double() * fn_w.double().unsqueeze(0)
        gram_exact = v_exact.T @ v_exact
        lam = max(1e-2 * (float(torch.trace(gram_exact).item()) / d), 1e-6)
        chol_ref = torch.linalg.cholesky(gram_exact + lam * torch.eye(d, dtype=torch.float64))
        torch.testing.assert_close(chol, chol_ref, atol=1e-11, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
