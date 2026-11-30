"""Offline unit tests for PostThinkDirect captures, schedules, and Qwen3.5-9B scale geometry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
import torch.nn as nn

import sys

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from mech_interp.branch_tree_xray.span_forward import _segment_wire_text_into_spans
from mech_interp.fisher_compiler import (
    _is_post_think_capture,
    compile_fisher_cartridge_from_captures,
    compile_submerged_gqa_habit_eyelid_from_captures,
    evaluate_existing_cartridge_on_split,
    resolve_vocab_gram_cholesky,
)
from mech_interp.scopes.deltanet_state_scope.recurrence import step_deltanet_recurrence_state
from mech_interp.sql_organs import compile_sql_cartridge as sql_compiler
from mech_interp.sql_organs import diagnostics_and_rails as rails
from mech_interp.sql_organs import machine1_deltanet_eyelid as machine1
from mech_interp.sql_organs import wire_templates as wire
from tests.mech_interp.test_sql_organs import fixture_tokenizer


def _build_postthink_9b_capture_bundle(
    d_model: int = 32,
    *,
    include_empty_plan_obligations: bool = True,
    omit_sentence_period_plan: bool = False,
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

        # <think>...</think> Base background rows
        for _ in range(2):
            bg_rows.append(push_row("Base", 198, 3.0 * unit(0), 3.0 * unit(0)))

        # R1 Probe turn (OrientTrunk -> ModePayload:Probe directly, 0 ModePlan)
        r1_pos.append(push_row("OrientTrunk", 5140, 4.0 * unit(1), 4.0 * unit(1)))
        probe_close_neg.append(push_row("ModePayload:Probe", 10, 3.5 * unit(10), 3.5 * unit(10)))
        probe_close_neg.append(push_row("ModePayload:Probe", 11, 3.5 * unit(10), 3.5 * unit(10)))
        probe_close_pos.append(push_row("ModePayload:Probe", 198, 4.0 * unit(11), 4.0 * unit(11)))

        # R4 Result turn (OrientTrunk -> ModePayload:Result directly, RETURN rows\nSummary: OK)
        r4_pos.append(push_row("OrientTrunk", 27604, 4.0 * unit(2), 4.0 * unit(2)))
        push_row("ModePayload:Result", 1, 3.5 * unit(12), 3.5 * unit(12))  # pos 0: RETURN
        nonempty_res_pos.append(push_row("ModePayload:Result", 6761, 4.2 * unit(13), 4.2 * unit(13)))  # pos 1: ' rows'
        push_row("ModePayload:Result", 198, 3.5 * unit(14), 3.5 * unit(14))  # pos 2: '\n'
        for _ in range(3):
            push_row("ModePayload:Result", 5, 3.5 * unit(15), 3.5 * unit(15))

        # R10 Result turn (OrientTrunk -> ModePayload:Result directly, RETURN empty\nSummary: OK)
        r10_pos.append(push_row("OrientTrunk", 27604, 4.0 * unit(3), 4.0 * unit(3)))
        push_row("ModePayload:Result", 1, 3.5 * unit(12), 3.5 * unit(12))  # pos 0: RETURN
        empty_res_pos.append(push_row("ModePayload:Result", 4147, -4.2 * unit(13), -4.2 * unit(13)))  # pos 1: ' empty'
        push_row("ModePayload:Result", 198, 3.5 * unit(16), 3.5 * unit(16))  # pos 2: '\n'
        for _ in range(3):
            push_row("ModePayload:Result", 5, 3.5 * unit(15), 3.5 * unit(15))

        # R5 Abstain turn (OrientTrunk -> ModePayload:Abstain directly, pos=0 -> Abst=238998)
        r5_pos.append(push_row("OrientTrunk", 13732, 4.0 * unit(4), 4.0 * unit(4)))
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
        "Abstain": unit(25).tolist(),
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
        "schema_version": "portia-sql-circuit-plan-v1",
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
        "step_zero_obligation_diodes": [
            {
                "obligation_id": "plan_probe_post_catalog",
                "promote_starter": " Ins",
                "suppress_starters": [" I"],
                "suppress_weight": 0.85,
                "bank_name": "ModePlan:Probe",
                "base_amp": 1.5,
            }
        ],
        "shared_induction_ledges": [
            {
                "name": "payload_abstain_refusal_step0",
                "bank_name": "ModePayload:Abstain",
                "preceding_bank_name": "ModePlan:Abstain",
                "promote_token_id": 238998,
                "suppress_token_ids": [40, 353],
                "suppress_weight": 0.88,
                "base_amp": 0.65,
            }
        ],
        "step_zero_induction_ledges": [],
        "payload_diodes": {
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
            "readonly_plan_step0_diode": {
                "fork_token_offset": 0,
                "min_span_tokens": 3,
                "promote_token_id": 3301,
                "suppress_token_ids": [32451, 24624, 353],
                "suppress_weight": 0.88,
                "base_amp": 2.35,
            },
        },
    }
    if not omit_sentence_period_plan:
        plan["sentence_period_diode"] = {
            "promote_token_id": 198,
            "newline_family_token_ids": [198],
            "manager_subtract_scale": 0.92,
            "base_amp": 3.40,
        }

    x23_mat = torch.stack(acts_23, dim=0)
    x30_mat = torch.stack(acts_30, dim=0)
    tensors = {
        "activations.23": x23_mat,
        "residuals.23": x23_mat * 4.5,
        "activations.30": x30_mat,
        "residuals.30": x30_mat * 45.0,
    }
    meta = {
        "model_family": "Qwen/Qwen3.5-9B",
        "wire_style": "post_think_direct",
        "checkpoint_revision": "rev-9b-postthink",
        "base_intermediate_size": 12288,
        "widened_slots": 64,
        "row_trajectory_ids": world_ids,
        "capture_row_banks": row_banks,
        "capture_row_token_ids": row_tokens,
        "nonempty_result_pos2_indices": nonempty_res_pos,
        "empty_result_pos2_indices": empty_res_pos,
        "obligations": obligations,
        "compiler_weight_geometry": {
            "norm_weight": [0.05] * d_model,
            "target_post_attention_layernorm_weight": [0.10] * d_model,
            "named_token_unembeddings": named_u,
        },
        "lowered_circuit_plan": plan,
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
            silence = rails.v5_silence(dict(banks=banks), meta, {'activations.0': torch.zeros(7, 1)}, [0] * 7, {0},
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
            silence = rails.v5_silence(dict(banks=banks), meta, {'activations.0': torch.zeros(7, 1)}, [0] * 7, {0},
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
            silence = rails.v5_silence(manifest, meta, {'activations.0': torch.zeros(5, 2)}, [0] * 5, {0},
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

    def test_cold_turn_is_one_base_chunk_until_first_observation(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        style = wire.POST_THINK_WIRE_STYLE
        for path, labels, _ in wire.machine1_paths(0, wire.CAL_JOIN_SYNTH_SCHEMAS[0], wire_style=style):
            ids, schedule = machine1._token_schedule(tokenizer, path + wire.router_turn_open_prefill(style, cold=not labels), fixture='cold')
            cold, *warm = [ids[span.start:span.stop] for span in schedule if span.role == 'think']
            self.assertEqual(cold[-3:], [248068, 271, 248069])
            self.assertTrue(all(tokens[-3:] != cold[-3:] for tokens in warm))
        user = '<|im_start|>user\nQuote <tool_response> literally.<|im_end|>\n'
        cold = wire.sql_turn('READ', '', 'SELECT 1', wire_style=style, cold=True)
        with self.assertRaisesRegex(ValueError, r'bad cold fixture: .*248068, 271, 248069.*got \['):
            machine1._token_schedule(fixture_tokenizer(), user + cold, fixture='bad cold fixture', allow_completed_turn=True)
        history = user + cold + wire.tool_response('1')
        thought = '[MODE: WRITE] is not the route.'
        for turn in (wire.sql_turn('READ', thought, 'SELECT 2', wire_style=style), wire.router_turn_open_prefill(style, short_thought=thought)):
            ids, spans = machine1._token_schedule(tokenizer, history + turn, fixture='header in thought', allow_completed_turn=True)
            think = [span for span in spans if span.role == 'think'][-1]
            self.assertIn(thought, tokenizer.decode(ids[think.start:think.stop]))
        with self.assertRaisesRegex(ValueError, 'cold thought'):
            machine1._token_schedule(tokenizer, user + wire.router_turn_open_prefill(style), fixture='cold mismatch')
        with self.assertRaisesRegex(ValueError, 'warm thought'):
            machine1._token_schedule(tokenizer, user + cold + wire.tool_response('1') + wire.router_turn_open_prefill(style, cold=True),
                                     fixture='warm mismatch')
        for thought in ('', '\n', '  '):
            with self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.sql_turn('READ', thought, 'SELECT 1', wire_style=style)
        for marker in ('<|im_start|>', '<|endoftext|>', '<|im_end|>'):
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, 'short_thought'):
                wire.router_turn_open_prefill(style, short_thought='Seen ' + marker)
            bad = wire.router_turn_open_prefill(style, short_thought='Seen marker').replace('Seen marker', 'Seen ' + marker)
            with self.assertRaisesRegex(ValueError, 'raw stop marker'):
                machine1._token_schedule(tokenizer, history + bad, fixture='raw stop marker')

    def test_partial_result_body_cannot_consume_detach(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        full = '<|im_start|>user\nInspect.<|im_end|>\n' + wire.assistant_turn(
            'RESULT', '', 'result', 'RETURN rows\nSummary: Done.', wire_style=wire.POST_THINK_WIRE_STYLE, cold=True)
        def schedule(text):
            return machine1._token_schedule(tokenizer, text, fixture='result detach', allow_completed_turn=True, cursor_bank='ModePayload:Result')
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
            sql = full.replace('RESULT]', 'READ]').replace('<result>', '<sql>').replace('</result>', '</sql>').replace('RETURN rows\nSummary: Done.', "SELECT '" + tag + "';")
            for text in (sql, sql.split('\n</sql>')[0]):
                machine1._token_schedule(tokenizer, text, fixture='quoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                machine1._token_schedule(tokenizer, text.replace("'", '"'), fixture='quoted name', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    machine1._token_schedule(tokenizer, text.replace("'" + tag + "'", '1 /* ' + tag + ' */'),
                                             fixture='SQL comment', cursor_bank='ModePayload:Read', allow_completed_turn=True)
                with self.assertRaisesRegex(ValueError, 'premature route delimiter'):
                    machine1._token_schedule(tokenizer, text.replace("'", ''), fixture='unquoted SQL', cursor_bank='ModePayload:Read', allow_completed_turn=True)
        for suffix in ('', '<|im_end|>'):
            with self.assertRaisesRegex(machine1.Machine1ReplayError, 'complete ChatML turn suffix'):
                schedule(body + '\n</result>' + suffix)
        ids, spans = schedule(full)
        self.assertEqual(spans[-1].bank, 'Base')
        self.assertEqual(ids[spans[-1].start], tokenizer.encode('\n</result>', add_special_tokens=False)[-1])

    def test_shadow_and_scrub_forward_exact_postthink_ids(self):
        from mech_interp.fisher_compiler import compile_toolobs_decay_scrub
        from mech_interp.workbench.payload import probe_result_and_abstain_cursor_shadowing

        tokenizer = fixture_tokenizer(postthink_tokens=True)
        tokenizer.add_tokens([']\n', ';\n'])
        class RecordingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(1))
                self.inputs = []
                self.layers = [SimpleNamespace(mlp=nn.Identity()), SimpleNamespace(input_layernorm=None, linear_attn=
                    SimpleNamespace(in_proj_a=SimpleNamespace(weight=torch.ones(1, 1)), in_proj_b=SimpleNamespace(weight=torch.zeros(1, 1)),
                                    A_log=torch.zeros(1), dt_bias=torch.zeros(1), out_proj=SimpleNamespace(weight=torch.ones(1, 1))))]

            def forward(self, input_ids, use_cache):
                self.inputs.append(input_ids[0].tolist())
                self.layers[0].mlp(input_ids.unsqueeze(-1).float())
                return SimpleNamespace(logits=torch.zeros(1, 1, 9))

        model = RecordingModel()
        meta = dict(wire_style=wire.POST_THINK_WIRE_STYLE)
        legacy = probe_result_and_abstain_cursor_shadowing(model, tokenizer, {}, capture_meta=meta)
        self.assertIn('skipped', legacy)
        self.assertFalse(model.inputs)
        with patch.object(rails, 'CartridgeBankMounter'):
            rails.v5_shadow(model, tokenizer, {'header': meta}, dict(fork_token_offset=1, promote_token_id=2, suppress_token_ids=[3]),
                            dict(promote_token_id=7, suppress_token_ids=[6]))
        self.assertEqual(len(model.inputs), 5)
        guard_rows = {}
        tensors = {'activations.0': torch.zeros(4, 1)}
        with patch('mech_interp.fisher_compiler._get_norm_multiplier', return_value=torch.ones(1)), \
             patch('mech_interp.fisher_compiler.solve_fisher_reverse_bias_slot_pair', return_value=(torch.ones(1), torch.ones(1))) as solver:
            entries, _ = compile_toolobs_decay_scrub(meta, tensors, model=model, tokenizer=tokenizer,
                                        aux_layer=0, base_m=2, eff_scale=1., guard_rows=guard_rows)
        scrub, = entries
        bank = 'Prefill:ToolObs'
        negatives = guard_rows[f'negative_rows.{bank}.0.toolobs_decay_scrub']
        torch.testing.assert_close(negatives, solver.call_args.args[1][0])
        self.assertEqual(scrub['guard_organ'], 'toolobs_decay_scrub')
        manifest = dict(base_intermediate_size=2, header={}, banks={bank: {'0': [scrub, dict(slot_lo=4, slot_hi=5,
                        w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])]}})
        inputs = dict(synthetic_guard_rows=guard_rows, max_neg_bf16_write_l2=.02, auxiliary_projection=('0', '1', torch.ones(1), 1e-6))
        scrub['w_down'] = [[0., 0.]]
        receipt = rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)
        self.assertEqual(receipt['banks'][bank]['0']['toolobs_decay_scrub']['count'], len(negatives))
        scrub['w_down'] = [[1., 1.]]
        with self.assertRaisesRegex(ValueError, 'toolobs_decay_scrub.*bf16_write_l2_max'):
            rails._sync_manifest_guard_header(manifest, tensors, None, [], inputs)
        self.assertEqual(len(model.inputs), 12)
        for ids in model.inputs:
            text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
            cursor = 'ModePayload:Abstain' if text.endswith('<to_user>\n') else 'ModePayload:Result'
            expected, spans = machine1._token_schedule(tokenizer, text, fixture='probe', cursor_bank=cursor)
            self.assertEqual(ids, expected)
            self.assertIn([248068, 271, 248069], [ids[pos:pos + 3] for pos in range(len(ids))])
            self.assertEqual(ids.count(60), text.count('[MODE:'))
            for span in spans:
                if span.role == 'payload':
                    self.assertNotIn(tokenizer.convert_tokens_to_ids(';\n'), ids[span.start:span.stop])

    def test_postthink_wire_style_detection_and_token_schedule(self) -> None:
        self.assertEqual(wire.resolve_qwen_wire_style(model_id="Qwen/Qwen3.5-9B-Base"), "pre_think_with_plan")
        self.assertEqual(wire.resolve_qwen_wire_style(model_id="Qwen/Qwen3.5-9B"), "post_think_direct")
        self.assertEqual(wire.resolve_qwen_wire_style(model_id="Qwen/Qwen3.5-0.8B"), "post_think_direct")
        self.assertTrue(_is_post_think_capture({"capture_row_banks": ["OrientTrunk", "ModePayload:Read"], "obligations": []}))
        self.assertFalse(
            _is_post_think_capture(
                {"capture_row_banks": ["OrientTrunk", "ModePlan:Read", "ModePayload:Read"], "obligations": []}
            )
        )

        tokenizer = fixture_tokenizer(postthink_tokens=True)
        pieces = ["\n</s", "ql", ">"]
        tokenizer.add_tokens([*pieces, "]", "]\n", ": READ", " PROBE", ";\n"])

        path = next(
            p
            for p, labels, _ in wire.machine1_paths(2, wire.CAL_JOIN_SYNTH_SCHEMAS[2], wire_style="post_think_direct")
            if labels[-2:] == ("ambig_cand", "ambig_cand")
        )
        self.assertNotIn("\nPlan:", path)
        self.assertIn("</think>\n[MODE: PROBE]\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n", path)

        open_cur = wire.router_turn_open_prefill("post_think_direct", short_thought="Evaluate observations.")
        full_chat = path + open_cur
        spans_raw = _segment_wire_text_into_spans(full_chat)
        self.assertFalse(any(s.requested_bank.startswith("ModePlan:") for s in spans_raw))
        self.assertEqual(spans_raw[-2].requested_bank, "Base")
        self.assertEqual(spans_raw[-2].span_role, "think")
        self.assertEqual(spans_raw[-1].requested_bank, "OrientTrunk")
        self.assertEqual(spans_raw[-1].span_role, "cursor")
        self.assertEqual(spans_raw[-1].text, "\n[MODE:")

        ids, schedule = machine1._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink")
        self.assertFalse(any(sp.bank.startswith("ModePlan:") for sp in schedule))

        # Final cursor span must have Base on <think>...</think> and OrientTrunk on \n[MODE: with marker at final ':'
        think_cur, orient_cur = schedule[-2], schedule[-1]
        self.assertEqual((think_cur.bank, think_cur.role, think_cur.marker), ("Base", "think", None))
        self.assertEqual((orient_cur.bank, orient_cur.role), ("OrientTrunk", "cursor"))
        self.assertEqual(orient_cur.marker, orient_cur.stop - 1)
        self.assertEqual(tokenizer.decode([ids[orient_cur.marker]]), ":")
        self.assertEqual(
            ids[orient_cur.start : orient_cur.stop],
            tokenizer.encode("\n[MODE:", add_special_tokens=False),
        )

        # Prior assistant turns must never merge across ']\n', ': READ', ' PROBE', or ';\n'
        for merged_piece in ("]\n", ": READ", " PROBE", ";\n"):
            merged_tid = tokenizer.convert_tokens_to_ids(merged_piece)
            for sp in schedule:
                if sp.role in ("think", "orient", "payload", "close", "cursor"):
                    self.assertNotIn(merged_tid, ids[sp.start : sp.stop])

        for sp, mode in zip((s for s in schedule if s.role == "orient"), ("PROBE", "PROBE", "READ", "READ"), strict=True):
            self.assertEqual(
                ids[sp.start : sp.marker + 1],
                tokenizer.encode("\n[MODE:", add_special_tokens=False),
            )
            hdr = [" PRO", "BE", "]"] if mode == "PROBE" else [" READ", "]"]
            self.assertEqual(ids[sp.marker + 1 : sp.stop], tokenizer.convert_tokens_to_ids(hdr))

        # Observation-to-assistant boundary check must also guard PostThinkDirect <think> opener
        tokenizer.add_tokens(["\n<|im_start|>assistant"])
        with self.assertRaisesRegex(machine1.Machine1ReplayError, r"observation-to-assistant"):
            machine1._token_schedule(tokenizer, full_chat, fixture="aquifer_wells/postthink_boundary")

    def test_postthink_machine1_recapture_and_witness_retention(self) -> None:
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        markers = [
            "-- kiln_batches (3 rows",
            "\n(4 rows)",
            "-- repeated unchanged read",
            "</tool_response>",
            "\n(1 rows)",
            "\n(0 rows)",
            "CREATE TABLE",
            " READ",
            "Hello!",
        ]
        other_counts = [f"\n({count} rows)" for count in (2, 3, 5, 6)]
        tokenizer.add_tokens([*markers, *other_counts])
        _, multi, _, _, one, zero, ddl, _, hello_tid = tokenizer.convert_tokens_to_ids(markers)
        multis = [multi, *tokenizer.convert_tokens_to_ids(other_counts)]

        class TinyPostThinkModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.0))
                self.bank = "Base"
                self.tx_enabled = True
                dn = nn.Identity()
                dn.in_proj_a = nn.Identity()
                dn.dt_bias, dn.A_log = torch.tensor([-5.0]), torch.zeros(1)
                self.layers = [
                    SimpleNamespace(mlp=nn.Identity(), post_attention_layernorm=nn.Identity(), self_attn=nn.Identity()),
                    SimpleNamespace(linear_attn=dn, mlp=nn.Identity(), post_attention_layernorm=nn.Identity()),
                ]

            def forward(self, input_ids: torch.Tensor, use_cache: bool, past_key_values=None, **_kwargs):
                carry = 0 if past_key_values is None else past_key_values.carry
                state = torch.zeros(1, 2, 2) if past_key_values is None else past_key_values.state
                previous = 0.0 if past_key_values is None else past_key_values.conv
                if hello_tid in input_ids:
                    carry = 5
                values = torch.ones_like(input_ids).float()
                gates = self.layers[1].linear_attn.in_proj_a(torch.zeros_like(values).unsqueeze(-1))
                state = state * torch.exp(-torch.nn.functional.softplus(gates - 5).sum())
                if self.bank == "Prefill:ToolObs":
                    if ddl in input_ids:
                        carry = 4
                    elif any(t in input_ids for t in multis):
                        carry = 1
                        if self.tx_enabled:
                            state[0, 0, 0] += 1.0
                    elif carry == 1 and (one in input_ids or zero in input_ids):
                        carry = 2 if one in input_ids else 3
                        key = torch.nn.functional.normalize(torch.tensor([[0.5 + previous, 1.0]]), dim=1)
                        state, _ = step_deltanet_recurrence_state(
                            state, key, torch.tensor([[0.0, 1.0]]), torch.ones(1), torch.ones(1)
                        )
                received = carry if self.bank == "OrientTrunk" else 0
                rows = self.layers[0].mlp(torch.stack((values, torch.full_like(values, received)), dim=-1) * self.scale)
                self.layers[1].mlp(torch.stack((torch.ones_like(values), values), dim=-1))
                cache = SimpleNamespace(
                    carry=carry,
                    conv=float(input_ids[0, -1] >= 0) / 2.0,
                    state=state,
                    get_recurrent_state=lambda layer, state_idx=0: state[None],
                )
                return SimpleNamespace(logits=rows, past_key_values=cache if use_cache else None)

        class Mount:
            def __init__(self, model_m, manifest_m):
                self.model = model_m
                self.set_config(manifest_m)

            def set_config(self, manifest_m):
                self.model.tx_enabled = any(
                    e["slot_lo"] == 3 for e in manifest_m["banks"].get("Prefill:ToolObs", {}).get("0", [])
                )

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def mount(self, bank):
                if isinstance(bank, dict):
                    self.set_config(bank)
                else:
                    self.model.bank = bank

        model = TinyPostThinkModel()
        entry = {"w_gate": [[-8.0, 0.0]], "w_up": [[1.0, 0.0]]}
        obs = [entry | {"slot_lo": idx} for idx in range(4)]
        eye = [{"slot_lo": 4, "w_gate": [[-8.0, 0.0]], "w_up": [[1.0, 0.0]]}]
        manifest = {
            "model_id": "Qwen/Qwen3.5-9B",
            "header": {"model_family": "Qwen/Qwen3.5-9B"},
            "banks": {"Prefill:ToolObs": {"0": obs}, "OrientTrunk": {"0": [entry], "1": eye}},
        }
        with patch.object(machine1, "CartridgeBankMounter", Mount):
            receipt = machine1.recapture_machine1_grazing(model, tokenizer, manifest, 0, obs, [entry], eye, [0])
        self.assertEqual(receipt["wire_style"], "post_think_direct")
        self.assertEqual(receipt["off_target_boundary_grazing_count"], 0)
        self.assertLess(receipt["off_target_act_max"], 0.02)
        for frac in receipt["witness_retained_fractions"].values():
            self.assertAlmostEqual(frac, 0.5, places=4)

    def test_exit_speaker_policy_reaches_orient_solver_from_legacy_and_custom_plans(self):
        from mech_interp import fisher_compiler as fisher

        for source, boosts in (("embedded_v1", None), ("embedded_v2", [0, 1]),
                               ("explicit_v2", None), ("explicit_v1", [])):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                meta, tensors = _build_postthink_9b_capture_bundle()
                save_file(tensors, root / "acts.safetensors")
                meta["activations_safetensors"] = "acts.safetensors"
                plan = meta["lowered_circuit_plan"]
                plan["ribbon_bridge"]["wires"] = []  # One direct solver call per obligation.
                ids = [ob["obligation_id"] for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"]
                sharp = {1, 2}
                router = plan["orient_router"]
                router["sharp_boundary_rules"] = [ids[i] for i in sorted(sharp)]
                plan_path = None
                if boosts is not None:
                    router["exit_speaker_boost_rules"] = [ids[i] for i in boosts]
                wire = ({"schema_version": "portia-circuit-plan-v2",
                         "domain_spec": {"domain": "sql", "legacy_sql_plan": plan}}
                        if source.endswith("_v2") else plan)
                meta["lowered_circuit_plan"] = wire
                if source.startswith("explicit_"):
                    plan_path = root / "plan.json"
                    plan_path.write_text(json.dumps(wire))
                    del meta["lowered_circuit_plan"]
                cap_path = root / "capture.json"
                cap_path.write_text(json.dumps(meta))
                with patch.object(fisher, "try_resolve_portia_cli_binary", return_value=None), \
                     patch.object(fisher, "solve_fisher_reverse_bias_slot_pair",
                                  wraps=fisher.solve_fisher_reverse_bias_slot_pair) as solver:
                    compile_fisher_cartridge_from_captures(cap_path, fit_trajs={0}, guard_trajs={1},
                                                           circuit_plan_path=plan_path)
                orient = [call.kwargs for call in solver.call_args_list if call.kwargs.get("irls_bg_thresh") == -6.5
                          and "min_pos_row_cap" in call.kwargs and call.kwargs["min_pos_row_cap"] in (None, 58.0)]
                self.assertEqual(len(orient), len(ids))
                for i, kwargs in enumerate(orient):
                    boosted = i in ([1, 2, 3] if boosts is None else boosts)
                    self.assertEqual(kwargs["pos_weight"], 95.0 * (1.55 if boosted else 1.0))
                    self.assertEqual(kwargs["g_pos"], 4.85 if boosted else 4.2)
                    self.assertEqual(kwargs["min_pos_row_cap"], 58.0 if boosted else None)
                    self.assertEqual(kwargs["irls_steps"], 7 if boosted or i in sharp else 5)
                    self.assertEqual(kwargs["neg_weight"], 85.0 * (1.55 if i in sharp else 1.0))

    def test_compile_and_guard_postthink_capture_with_zero_modeplan_rows(self) -> None:
        for include_empty_plan_obs, omit_period in ((True, False), (False, True)):
            with self.subTest(empty_plan_obs=include_empty_plan_obs, omit_period=omit_period), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cap_path = root / "capture_9b_postthink.json"
                st_path = root / "acts_9b.safetensors"
                meta, tensors = _build_postthink_9b_capture_bundle(
                    32,
                    include_empty_plan_obligations=include_empty_plan_obs,
                    omit_sentence_period_plan=omit_period,
                )
                save_file(tensors, st_path)
                st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
                meta["activations_safetensors"] = st_path.name
                meta["sidecar_bytes_sha256"] = st_sha
                meta["lowered_circuit_plan"]["activations_safetensors_sha256"] = st_sha
                cap_path.write_text(json.dumps(meta), encoding="utf-8")

                compiled = compile_fisher_cartridge_from_captures(
                    cap_path, fit_trajs={0}, guard_trajs={1}, include_mode_plan=True
                )
                manifest = compiled["manifest"]
                banks = manifest["banks"]

                # Zero ModePlan:* banks emitted, while OrientTrunk + ModePayload:{Probe,Result,Abstain} compile cleanly!
                self.assertFalse(any(b.startswith("ModePlan:") for b in banks), f"unexpected ModePlan banks: {list(banks)}")
                self.assertIn("OrientTrunk", banks)
                self.assertIn("23", banks["OrientTrunk"])
                self.assertIn("30", banks["OrientTrunk"])
                self.assertIn("ModePayload:Probe", banks)
                self.assertIn("ModePayload:Result", banks)
                self.assertIn("ModePayload:Abstain", banks)
                # ModePayload:Abstain must include BOTH step-0 refusal ledge (preceded by OrientTrunk) AND closer diode!
                self.assertGreaterEqual(len(banks["ModePayload:Abstain"]["30"]), 2)

                guard_rec = compiled["bf16_guard_receipt"]
                self.assertEqual(guard_rec["dtype"], "bfloat16")
                self.assertGreater(guard_rec["total_columns_checked"], 0)

                split_diag = evaluate_existing_cartridge_on_split(
                    manifest,
                    meta,
                    tensors["activations.30"],
                    meta["row_trajectory_ids"],
                    {1},
                    tensors=tensors,
                )
                self.assertIn("R4_result_readonly_answer", split_diag)
                self.assertGreater(split_diag["R4_result_readonly_answer"]["guard_pos"]["gate_min"], 1.5)

                # v5_silence must pass with < 0.02 interior activation and zero missing-diode gaps
                fork_spec = meta["lowered_circuit_plan"]["payload_diodes"]["result_array_open_diode"] | {
                    "return_prefix_token_ids": [1]
                }
                self.assertEqual({entry['cursor_offset'] for entry in banks['ModePayload:Result']['30']},
                                 {fork_spec['fork_token_offset']})
                fork_rows = (
                    {6761: set(meta["nonempty_result_pos2_indices"]), 4147: set(meta["empty_result_pos2_indices"])},
                    [
                        i
                        for i, b in enumerate(meta["capture_row_banks"])
                        if b == "ModePayload:Result"
                        and i not in set(meta["nonempty_result_pos2_indices"]) | set(meta["empty_result_pos2_indices"])
                    ],
                )
                sil = rails.v5_silence(manifest, meta, tensors, meta["row_trajectory_ids"], {1}, fork_spec, fork_rows)
                self.assertLess(sil["max_compiled_interior_act"], 0.02)
                self.assertFalse(any(r["status"] == "uncompiled_gap" for r in sil["rows"]))

    def test_9b_scale_config_and_32_layer_organ_geometry(self) -> None:
        cfg_base, model_base = sql_compiler.resolve_scale_config("9b")
        self.assertEqual(model_base, "Qwen/Qwen3.5-9B-Base")
        self.assertEqual(
            (
                cfg_base["num_hidden_layers"],
                cfg_base["d_model"],
                cfg_base["intermediate_size"],
                cfg_base["aux_layer"],
                cfg_base["nope_layer"],
                cfg_base["eyelid_layer"],
                cfg_base["machine1_upstream_layer"],
                cfg_base["target_layer"],
                cfg_base["final_gqa_layer"],
            ),
            (32, 4096, 12288, 23, 26, 27, 29, 30, 31),
        )
        cfg_post, model_post = sql_compiler.resolve_scale_config("9b", "Qwen/Qwen3.5-9B")
        self.assertEqual(model_post, "Qwen/Qwen3.5-9B")
        self.assertEqual(cfg_post["target_layer"], 30)
        self.assertEqual(cfg_post["eyelid_layer"], 27)
        with self.assertRaisesRegex(ValueError, "requires --model"):
            sql_compiler.resolve_scale_config("9b", "Qwen/Qwen3.5-4B")

        # Verify 32-layer Qwen3.5-9B hybrid 3:1 Gated-DeltaNet / Full-GQA (3,7,11,15,19,23,27,31) eyelid selection
        d, hd, n_q, n_kv = 64, 4, 2, 1

        class _Mock32Layer9B(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    hidden_size=d,
                    num_hidden_layers=32,
                    rms_norm_eps=1e-6,
                    model_type="qwen3_5_text",
                    rope_parameters={"partial_rotary_factor": 0.25},
                )
                blocks = []
                for li in range(32):
                    mlp = SimpleNamespace(
                        gate_proj=nn.Linear(d, 8, bias=False),
                        up_proj=nn.Linear(d, 8, bias=False),
                        down_proj=nn.Linear(8, d, bias=False),
                    )
                    in_ln = SimpleNamespace(weight=nn.Parameter(torch.zeros(d)))
                    post_ln = SimpleNamespace(weight=nn.Parameter(torch.zeros(d)))
                    if (li + 1) % 4 == 0:
                        wq = nn.Linear(d, 2 * n_q * hd, bias=False)
                        wv = nn.Linear(d, n_kv * hd, bias=False)
                        wo = nn.Linear(n_q * hd, d, bias=False)
                        with torch.no_grad():
                            wq.weight.zero_()
                            # Point gate rows into nullspace coordinate 48 (orthogonal to named_u axes 0..31)
                            wq.weight[hd : 2 * hd, 48] = 1.5
                            wv.weight.zero_()
                            wo.weight.zero_()
                            wv.weight[0, 1] = 1.0
                            wo.weight[21, 0] = 3.0
                        attn = SimpleNamespace(
                            q_proj=wq,
                            k_proj=nn.Linear(d, n_kv * hd, bias=False),
                            v_proj=wv,
                            o_proj=wo,
                            q_norm=SimpleNamespace(weight=nn.Parameter(torch.zeros(hd))),
                            k_norm=SimpleNamespace(weight=nn.Parameter(torch.zeros(hd))),
                        )
                        blocks.append(SimpleNamespace(self_attn=attn, mlp=mlp, input_layernorm=in_ln, post_attention_layernorm=post_ln))
                    else:
                        dn = SimpleNamespace(
                            in_proj_a=nn.Linear(d, 2, bias=False),
                            in_proj_b=nn.Linear(d, 2, bias=False),
                        )
                        blocks.append(SimpleNamespace(linear_attn=dn, mlp=mlp, input_layernorm=in_ln, post_attention_layernorm=post_ln))
                self.model = SimpleNamespace(layers=blocks, norm=SimpleNamespace(weight=nn.Parameter(torch.zeros(d))))
                self.lm_head = nn.Linear(d, 64, bias=False)

            def get_output_embeddings(self):
                return self.lm_head

        mock_9b = _Mock32Layer9B()
        meta_9b, tensors_9b = _build_postthink_9b_capture_bundle(d, include_empty_plan_obligations=False)
        unblend_plan = {
            "enabled": True,
            "max_habit_heads": 1,
            "base_eyelid_amp": 8.5,
            "rules_by_disposition": {
                "close_habit_heads": ["R4_result_readonly_answer", "R5_abstain_zero_rows"],
                "keep_open": ["R1_probe_catalog_initial"],
            },
        }
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        tokenizer.add_tokens([']\n', ';\n'])
        analyzer = self.enterContext(patch('mech_interp.scopes.head_and_patchscope.HeadAndPatchscopeAnalyzer')).return_value
        eye_entries, eye_metrics = compile_submerged_gqa_habit_eyelid_from_captures(
            meta_9b,
            tensors_9b,
            meta_9b["row_trajectory_ids"],
            unblend_plan,
            [["R4_result_readonly_answer", "R10_result_after_verify"]],
            2.0,
            model=mock_9b,
            tokenizer=tokenizer,
            src_layer=23,
            dst_layer=30,
            slot_lo=12288,
            max_slot_hi=12352,
        )
        self.assertTrue(eye_entries)
        calls = analyzer.compute_full_head_and_source_attribution.call_args_list
        self.assertEqual(len(calls), 2)
        for call in calls:
            chat, = call.args
            ids = call.kwargs['input_ids_override']
            expected, spans = machine1._token_schedule(tokenizer, chat, fixture='ribbon', cursor_bank='OrientTrunk')
            self.assertEqual(ids, expected)
            self.assertEqual(call.kwargs['token_pos'], len(ids) - 1)
            thinks = [ids[span.start:span.stop] for span in spans if span.role == 'think']
            self.assertEqual(thinks[0][-3:], [248068, 271, 248069])
            self.assertNotIn(tokenizer.convert_tokens_to_ids(']\n'), ids)
        self.assertEqual(eye_metrics["gqa_layer"], 27)
        self.assertLess(eye_metrics["bg_max_act"], 0.02)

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
