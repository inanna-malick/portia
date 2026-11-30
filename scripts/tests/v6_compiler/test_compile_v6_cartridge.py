"""Offline unit tests for `v6_compiler.compile_v6_cartridge` orchestration helpers."""
from __future__ import annotations

import unittest
from bisect import bisect_right
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.v6_compiler import (
    _SCALE_CONFIGS,
    _capture_supplemental_bank_rows,
    build_orient_ablation_slices,
    fuse_v6_manifest_two_tier,
    resolve_scale_config,
)
from mech_interp.v6_compiler.propagator import _build_model_forward_caller
from mech_interp.sql_organs import wire_templates as wire
from mech_interp.sql_organs import machine2_nope_join_bus as machine2
from mech_interp.sql_organs.machine1_deltanet_eyelid import _token_schedule
from mech_interp.v6_compiler import compile_v6_cartridge as compiler
from tests.mech_interp.test_sql_organs import fixture_tokenizer


def _make_diode_entry(lo: int, d: int, dir_idx: int, amp: float = 0.25) -> dict:
    wg = torch.zeros((2, d), dtype=torch.float32)
    wu = torch.zeros((2, d), dtype=torch.float32)
    wd = torch.zeros((d, 2), dtype=torch.float32)
    wg[:, dir_idx] = 6.0
    wu[:, dir_idx] = 1.0
    wd[(dir_idx + 1) % d, :] = amp
    return {
        "slot_lo": lo,
        "slot_hi": lo + 2,
        "w_gate": wg.tolist(),
        "w_up": wu.tolist(),
        "w_down": wd.tolist(),
    }


class TestCompileV6CartridgeOrchestration(unittest.TestCase):
    def test_transport_receives_scheduled_token_ids(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        tokenizer.add_tokens([']\n', ';\n'])
        model_id = 'Qwen/Qwen3.5-9B'
        meta = dict(model_family=model_id, _opened_sidecar_bytes_sha256='fixture', row_trajectory_ids=[0, 1],
                    obligations=[dict(layer=30)], checkpoint_revision='fixture')
        with ExitStack() as stack:
            for name, result in dict(load_capture_bundle=(meta, {}), freeze_plan=dict(aux_layer=23, d_model=32),
                                     load_qwen_for_mech_interp=(None, tokenizer, None), result_contract={}, result_rows={},
                                     calibration_audit=({}, {}), _extract_top_vocab_basis=torch.zeros(0, 32)).items():
                stack.enter_context(patch.object(compiler, name, return_value=result))
            stack.enter_context(patch('transformers.utils.cached_file', return_value='fixture/config.json'))
            transport = stack.enter_context(patch.object(compiler, 'fit_laminar_transport_basis', side_effect=RuntimeError('transport input')))
            with self.assertRaisesRegex(RuntimeError, 'transport input'):
                compiler._run_v6_pipeline(SimpleNamespace(tag='9b', model=model_id, captures=None, out_root=Path('.'), plan_source='embedded'))
        sequences = transport.call_args.args[3]
        paths = list(wire.machine1_paths(0, wire.CAL_JOIN_SYNTH_SCHEMAS[0], wire_style=wire.POST_THINK_WIRE_STYLE))[:4]
        different = False
        for seq, (chat, labels, _) in zip(sequences, paths, strict=True):
            chat += wire.router_turn_open_prefill(wire.POST_THINK_WIRE_STYLE, cold=not labels)
            self.assertEqual(seq, _token_schedule(tokenizer, chat, fixture='transport')[0][-256:])
            different |= seq != tokenizer.encode(chat, add_special_tokens=False)[-256:]
        self.assertTrue(different)

    def test_relational_fit_rows_follow_forwarded_ids(self):
        tokenizer = fixture_tokenizer(postthink_tokens=True)
        tokenizer.add_tokens([']\n', ';\n', 'SELECT', 'CREATE TABLE', 'INTEGER', ' JOIN', '</tool_response>'])
        width = 40
        probe = nn.Module()
        mlp = nn.Identity()
        mlp.down_proj = nn.Linear(width, width)
        attn = SimpleNamespace(q_proj=nn.Linear(width, 256), k_proj=nn.Linear(width, 256), v_proj=nn.Linear(width, 256),
                               o_proj=nn.Linear(256, width), q_norm=nn.LayerNorm(256), k_norm=nn.LayerNorm(256))
        probe.mlp, probe.layers = mlp, [SimpleNamespace(mlp=mlp), SimpleNamespace(self_attn=attn, input_layernorm=None)]
        probe.config = SimpleNamespace(partial_rotary_factor=.25)
        calls = []
        def forward(input_ids, use_cache):
            calls.append(input_ids[0].tolist())
            hidden = torch.zeros(1, input_ids.size(1), width)
            hidden[0, :, 0], hidden[0, :, 1] = input_ids[0], torch.arange(input_ids.size(1))
            return mlp(hidden)
        probe.forward = forward
        schema = wire.CAL_JOIN_SYNTH_SCHEMAS[0]
        style = wire.POST_THINK_WIRE_STYLE
        join, ddl = wire.machine2_wire(schema, wire_style=style)
        single, _ = wire.machine2_wire(schema, join=False, wire_style=style)
        expected, spans = _token_schedule(tokenizer, join, fixture='JOIN', allow_completed_turn=True)
        single_ids = _token_schedule(tokenizer, single, fixture='single', allow_completed_turn=True)[0]
        self.assertNotEqual(expected, tokenizer.encode(join, add_special_tokens=False))
        ends = list(accumulate(len(tokenizer.decode([token], clean_up_tokenization_spaces=False)) for token in expected))
        def token_at(char):
            return bisect_right(ends, char)
        child_start = token_at(ddl[0])
        payload = next(span for span in spans if span.bank == 'ModePayload:Read')
        semi = expected.index(tokenizer.encode(';', add_special_tokens=False)[0], payload.start)
        for module, fn, solver, extras in [(machine2, machine2.compile_machine2_nope_relational_join_bus, 'solve_fisher_reverse_bias_slot_pair', {}),
                (compiler, compiler.harvest_and_compile_full_select_relational_bridge, 'compile_rank_r_nope_relational_bridge', dict(rank_r=1, full_select_from_pos0=True))]:
            guard = {}
            calls.clear()
            with self.subTest(module=module.__name__), ExitStack() as stack:
                stack.enter_context(patch.object(module, 'CAL_JOIN_SYNTH_SCHEMAS', (schema,)))
                stack.enter_context(patch.object(module, 'CartridgeBankMounter'))
                stack.enter_context(patch.object(module, '_extract_top_vocab_basis', return_value=torch.zeros(0, width)))
                if module is machine2:
                    stack.enter_context(patch.object(module, '_get_norm_multiplier', side_effect=lambda norm, dim, *args, **kw: torch.ones(dim)))
                    stack.enter_context(patch.object(module, '_get_unembedding_and_final_norm', return_value=(torch.zeros(len(tokenizer), width), torch.ones(width))))
                fit = stack.enter_context(patch.object(module, solver, side_effect=RuntimeError('end capture')))
                with self.assertRaisesRegex(RuntimeError, 'end capture'):
                    fn({}, {}, {'banks': {}}, target_layer=1, model=probe, tokenizer=tokenizer, guard_rows=guard, wire_style=style, **extras)
                self.assertEqual(calls, [expected, expected, single_ids])
                off_ddl = set(guard['negative_rows.Prefill:ToolObs.0'][:, 1].tolist())
                self.assertIn(child_start - 1, off_ddl)
                self.assertNotIn(child_start, off_ddl)
                if module is compiler:
                    self.assertEqual(guard['negative_rows.ModePayload:Read.0'][0, :2].tolist(), [expected[semi], semi])
                    child_dot = join.index(schema[1] + '.', join.rindex('SELECT ')) + len(schema[1])
                    self.assertEqual(int(fit.call_args.args[2][0].x_qry_pos[1]), token_at(child_dot))
                else:
                    self.assertEqual(fit.call_args.args[0][0, :2].tolist(), [expected[child_start], child_start])
                    negatives = guard['negative_rows.ModePayload:Read.0']
                    self.assertIn([expected[semi], semi], negatives[:, :2].tolist())

    def test_build_orient_ablation_slices_isolates_aux_machine1_and_eyelid_without_touching_core_router(self) -> None:
        d = 8
        manifest = {
            "base_intermediate_size": 32,
            "banks": {
                "OrientTrunk": {
                    "15": [_make_diode_entry(32, d, 0), _make_diode_entry(34, d, 1)],
                    "19": [_make_diode_entry(32, d, 2)],
                    "22": [_make_diode_entry(32, d, 3), _make_diode_entry(34, d, 4), _make_diode_entry(36, d, 5)],
                }
            },
        }
        slices = build_orient_ablation_slices(manifest, aux_layer=15, target_layer=22, core_target_entry_count=2)
        names = [s.organ_name for s in slices]
        self.assertEqual(names, ["aux_L15_wire_00", "aux_L15_wire_01"])
        self.assertEqual(slices[-1].spans, (("OrientTrunk", "15", 34, 36),))

    def test_fuse_v6_manifest_two_tier_checks_capture_and_supplemental_permanent_layers(self) -> None:
        d = 8
        base_m = 16
        # Orthogonal positive bank vectors so reverse-bias gates separate cleanly
        x_cap_15 = torch.zeros((12, d), dtype=torch.float32)
        x_cap_22 = torch.zeros((12, d), dtype=torch.float32)
        row_banks = ["OrientTrunk"] * 6 + ["ModePayload:Read"] * 6
        x_cap_15[:6, 0] = 2.0
        x_cap_15[6:, 1] = 2.0
        x_cap_22[:6, 2] = 2.0
        x_cap_22[6:, 3] = 2.0

        # Negative bias on off-bank coordinates
        e_orient_15 = _make_diode_entry(base_m, d, 0, amp=0.05)
        e_orient_15["w_gate"][0][1] = e_orient_15["w_gate"][1][1] = -8.0
        e_orient_22 = _make_diode_entry(base_m, d, 2, amp=0.05)
        e_orient_22["w_gate"][0][3] = e_orient_22["w_gate"][1][3] = -8.0
        e_read_22 = _make_diode_entry(base_m, d, 3, amp=0.05)
        e_read_22["w_gate"][0][2] = e_read_22["w_gate"][1][2] = -8.0

        # Supplemental layer 18 (`Station S2`)
        e_obs_18 = _make_diode_entry(base_m, d, 4, amp=0.05)
        e_obs_18["w_gate"][0][5] = e_obs_18["w_gate"][1][5] = -8.0
        e_read_18 = _make_diode_entry(base_m, d, 5, amp=0.05)
        e_read_18["w_gate"][0][4] = e_read_18["w_gate"][1][4] = -8.0

        x_supp_18 = torch.zeros((11, d), dtype=torch.float32)
        supp_banks = ["Prefill:ToolObs"] * 5 + ["ModePayload:Read"] * 5 + ['Base']
        x_supp_18[:5, 4] = 2.0
        x_supp_18[5:10, 5] = 2.0

        manifest = {
            "base_intermediate_size": base_m,
            'header': {'model_family': 'fixture'},
            "widened_slots": 4,
            "permanent_static": {"18": [_make_diode_entry(base_m + 2, d, 0)]},
            "banks": {
                "OrientTrunk": {"15": [e_orient_15], "22": [e_orient_22]},
                "Prefill:ToolObs": {"18": [e_obs_18]},
                "ModePayload:Read": {"18": [e_read_18], "22": [e_read_22]},
            },
        }
        tensors = {"activations.15": x_cap_15, "activations.22": x_cap_22}
        mixed = dict(tensors, **{'activations.18': torch.zeros_like(x_cap_15)})
        close = compiler.SupplementalFusionRows(['Base'], torch.zeros(1, d), (0,))
        extra = {'15': close, '18': compiler.SupplementalFusionRows(supp_banks, x_supp_18, (10,)), '22': close}
        self.assertEqual(compiler._supplemental_fusion_layers(manifest, mixed), [15, 18, 22])
        with patch.object(compiler, 'fuse_banks_into_static_manifest', wraps=compiler.fuse_banks_into_static_manifest) as fit:
            fuse_v6_manifest_two_tier(manifest, mixed, row_banks, extra)
        layer_call, = [call for call in fit.call_args_list if '18' in call.args[0]['permanent_static']]
        self.assertEqual(layer_call.args[2], row_banks + supp_banks)
        torch.testing.assert_close(layer_call.args[1]['activations.18'].cpu(), torch.cat((mixed['activations.18'], x_supp_18)))
        fused = fuse_v6_manifest_two_tier(manifest, tensors, row_banks, extra)
        stat = fused["static_manifest"]
        self.assertEqual(stat["banks"], {})
        self.assertEqual(sorted(stat["permanent_static"], key=int), ["15", "18", "22"])
        self.assertEqual(stat['header']['bf16_guard_receipt']['total_columns_checked'], 12)
        self.assertFalse(stat['header']['bf16_guard_receipt']['unhooked_forward_verified'])
        for absent_header in ({}, {'header': None}):
            source = {key: value for key, value in manifest.items() if key != 'header'} | absent_header
            result = fuse_v6_manifest_two_tier(source, tensors, row_banks, extra)
            self.assertEqual(result['bf16_guard_receipt']['total_columns_checked'], 12)
            self.assertEqual('header' in result['static_manifest'], bool(absent_header))
            self.assertIsNone(result['static_manifest'].get('header'))
        with self.assertRaisesRegex(ValueError, 'supplemental.*18'):
            fuse_v6_manifest_two_tier(manifest, tensors, row_banks, {'15': close, '22': close})
        with self.assertRaisesRegex(ValueError, 'no on-bank rows for ModePayload:Read on layer 18'):
            fuse_v6_manifest_two_tier(manifest, tensors, row_banks, extra | {'18': compiler.SupplementalFusionRows(
                ['Prefill:ToolObs', 'Base'], x_supp_18[[0, 10]], (1,))})
        self.assertLessEqual(fused["max_cross_bank_leak_l2_f32"], 0.03)
        self.assertLessEqual(fused["max_bisimulation_error_l2_bf16"], 0.08)
        # Verify disjoint slot packing on layer 18 and layer 22
        l18 = stat["permanent_static"]["18"]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in l18], [(16, 18), (18, 20), (20, 22)])
        only_permanent = fuse_v6_manifest_two_tier(dict(manifest, banks={}), tensors, row_banks, extra)
        self.assertEqual(only_permanent['bf16_guard_receipt']['total_columns_checked'], 2)

    def test_capture_with_all_banks_still_requires_sql_detach(self):
        read = 'ModePayload:Read'
        unit = dict(slot_lo=8, slot_hi=9, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        manifest = dict(base_intermediate_size=8, widened_slots=2, banks={read: {'0': [unit]}})
        tensors = {'activations.0': torch.tensor([[1.], [0.]])}
        labels = [read, 'Base']
        with self.assertRaisesRegex(ValueError, 'supplemental fusion rows for layer 0'):
            fuse_v6_manifest_two_tier(manifest, tensors, labels)
        with self.assertRaisesRegex(ValueError, 'SQL detach boundary on layer 0'):
            fuse_v6_manifest_two_tier(manifest, tensors, labels, {'0': compiler.SupplementalFusionRows(['Base'], torch.zeros(1, 1), ())})
        with self.assertRaisesRegex(ValueError, 'Cross-bank f32 leak|Deployed bf16 bisimulation error'):
            fuse_v6_manifest_two_tier(manifest, tensors, labels, {'0': compiler.SupplementalFusionRows(['Base'], torch.ones(1, 1), (0,))})

    def test_v6_9b_scale_config_and_postthink_supplemental_capture_without_modeplan(self) -> None:
        self.assertIn("9b", _SCALE_CONFIGS)
        cfg_base, mid_base = resolve_scale_config("9b")
        self.assertEqual(mid_base, "Qwen/Qwen3.5-9B-Base")
        self.assertEqual(
            (cfg_base["aux_layer"], cfg_base["nope_layer"], cfg_base["eyelid_layer"], cfg_base["target_layer"]),
            (23, 26, 27, 30),
        )
        cfg_post, mid_post = resolve_scale_config("9b", "Qwen/Qwen3.5-9B")
        self.assertEqual(mid_post, "Qwen/Qwen3.5-9B")
        self.assertEqual(cfg_post["d_model"], 4096)

        tokenizer = fixture_tokenizer(postthink_tokens=True)
        tokenizer.add_tokens([']\n', ';\n', '\n[MODE:', '<tool_response>', '</tool_response>', '<|im_start|>user\nJoin ', 'SELECT'])
        user_token, read_token = tokenizer.convert_tokens_to_ids(['<|im_start|>user\nJoin ', 'SELECT'])
        d = 8

        class _SuppMlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(d, 16, bias=False)
                self.up_proj = nn.Linear(d, 16, bias=False)
                self.down_proj = nn.Linear(16, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _SuppBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = _SuppMlp()
                self.self_attn = nn.Identity()
                self.post_attention_layernorm = nn.Identity()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.mlp(x)

        class _SuppModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_ltk: list[int | None] = []
                self.emb = nn.Embedding(512, d)
                self.layers = nn.ModuleList([_SuppBlock() for _ in range(32)])
                self.model = SimpleNamespace(layers=self.layers)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int | None = None,
                        past_key_values=None, output_hidden_states=False):
                self.seen_ltk.append(logits_to_keep)
                h = self.emb(input_ids % 512)
                observed, oriented = past_key_values or (0, 0)
                for blk in self.layers:
                    if blk is self.layers[26]:
                        h = h.clone()
                        h[..., 0] = input_ids / 65536.
                        h[..., 1], h[..., 2] = observed, oriented
                        h[..., 3] = (input_ids == user_token) | (input_ids == read_token)
                    h = blk(h)
                out_h = h[:, -logits_to_keep:, :] if logits_to_keep is not None else h
                if use_cache:
                    observed += input_ids.shape[1] * bool(self.layers[26].mlp.gate_proj.weight[16, 0])
                    oriented += input_ids.shape[1] * bool(self.layers[29].mlp.gate_proj.weight[18, 2])
                return SimpleNamespace(logits=out_h, past_key_values=(observed, oriented))

        model = _SuppModel()
        # Verify propagator forward caller passes logits_to_keep=1 when model.forward declares it
        caller = _build_model_forward_caller(model)
        out = caller(torch.tensor([[1, 2, 3, 4]]))
        self.assertEqual(model.seen_ltk, [1])
        self.assertEqual(tuple(out.logits.shape), (1, 1, d))

        manifest = {
            "model_id": "Qwen/Qwen3.5-9B",
            "header": {"model_family": "Qwen/Qwen3.5-9B", "wire_style": "post_think_direct"},
            "base_intermediate_size": 16,
            "widened_slots": 4,
            "banks": {
                "Prefill:ToolObs": {"26": [_make_diode_entry(16, d, 0)], "29": [_make_diode_entry(16, d, 1)]},
                "OrientTrunk": {"29": [_make_diode_entry(18, d, 2)]},
                "ModePayload:Read": {"26": [_make_diode_entry(18, d, 3)]},
            },
        }
        supp = _capture_supplemental_bank_rows(model, tokenizer, manifest, [26, 29])
        self.assertEqual(sorted(supp.keys()), ["26", "29"])
        labels_26, act_26 = supp['26'].labels, supp['26'].activations
        self.assertEqual(len(labels_26), int(act_26.shape[0]))
        self.assertFalse(any(lbl.startswith("ModePlan:") for lbl in labels_26))
        self.assertTrue({"Prefill:ToolObs", "Base", "OrientTrunk", "ModePayload:Read"} <= set(labels_26))
        def captured_ids(bank):
            return [round(float(row[0]) * 65536) for label, row in zip(labels_26, act_26, strict=True) if label == bank]

        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        expected_obs, expected_reads, expected_prefix, expected_routes = [], [], [], []
        close = encode('\n</sql>')[-1:] + encode('<|im_end|>\n')
        n_closes = 0
        for schema in wire.CAL_JOIN_SYNTH_SCHEMAS[:3]:
            chat, _ = wire.machine2_wire(schema, wire_style=wire.POST_THINK_WIRE_STYLE)
            observations = [tok for body in chat.split(wire.OBS_OPEN)[1:]
                            for tok in encode(wire.OBS_OPEN + body.split(wire.OBS_CLOSE, 1)[0] + wire.OBS_CLOSE)]
            expected_obs.extend(observations)
            sql = chat.split('[MODE: READ]\n<sql>\n', 1)[1].split('\n</sql>', 1)[0]
            read_ids = encode('\n<sql>\n') + encode(sql) + encode('\n')
            expected_reads.extend(read_ids)
            expected_prefix.extend([(len(observations), 3 * len(encode('\n[MODE: PROBE]')) + len(encode('\n[MODE: READ]')))] * len(read_ids))
            expected_routes.extend(encode('\n[MODE: PROBE]') * 3 + encode('\n[MODE: READ]'))
            n_closes += 4
        primary_reads = len(expected_reads)
        expected_probe_history = []
        chats = [wire.machine2_wire(schema, wire_style=wire.POST_THINK_WIRE_STYLE)[0] for schema in wire.CAL_JOIN_SYNTH_SCHEMAS[:3]]
        for path, labels, _ in list(wire.machine1_paths(0, wire.CAL_JOIN_SYNTH_SCHEMAS[0], wire_style=wire.POST_THINK_WIRE_STYLE))[:4]:
            chat = path + wire.router_turn_open_prefill(wire.POST_THINK_WIRE_STYLE, cold=not labels)
            chats.append(chat)
            ids, spans = _token_schedule(tokenizer, chat, fixture='supplemental cursor')
            for span in spans:
                tokens = ids[span.start:span.stop]
                if span.bank == 'Prefill:ToolObs':
                    expected_obs.extend(tokens)
                elif span.bank == 'ModePayload:Read':
                    expected_reads.extend(tokens)
                elif span.bank == 'OrientTrunk':
                    expected_routes.extend(tokens)
                elif span.role == 'close':
                    n_closes += 1
        for chat in chats:
            ids, spans = _token_schedule(tokenizer, chat, fixture='historical probes', allow_completed_turn=True)
            for span in spans:
                if span.bank == 'ModePayload:Probe':
                    expected_probe_history.extend(ids[span.start:span.stop])
        self.assertTrue(expected_probe_history)
        self.assertEqual(captured_ids('ModePayload:Probe'), expected_probe_history)
        self.assertEqual(captured_ids('Prefill:ToolObs'), expected_obs)
        self.assertEqual(captured_ids('ModePayload:Read'), expected_reads)
        self.assertEqual(captured_ids('Prefill:User').count(user_token), 3)
        self.assertGreaterEqual(captured_ids('ModePayload:Read').count(read_token), 3)
        collision = act_26[:, 3:4]
        unit = dict(slot_lo=16, slot_hi=17, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        read_manifest = dict(base_intermediate_size=16, widened_slots=2, banks={'ModePayload:Read': {'26': [unit]}})
        nonuser = [index for index, label in enumerate(labels_26) if label != 'Prefill:User']
        compiler.fuse_banks_into_static_manifest(read_manifest, {'activations.26': collision[nonuser]}, [labels_26[index] for index in nonuser])
        with self.assertRaisesRegex(ValueError, 'Cross-bank f32 leak|Deployed bf16 bisimulation error'):
            compiler.fuse_banks_into_static_manifest(read_manifest, {'activations.26': collision}, labels_26)
        base = captured_ids('Base')
        self.assertEqual(sum(base[index:index + len(close)] == close for index in range(len(base))), n_closes)
        self.assertEqual(len(supp['26'].sql_detach_rows), n_closes)
        for index in supp['26'].sql_detach_rows:
            self.assertEqual(labels_26[index], 'Base')
            self.assertEqual(round(float(act_26[index, 0]) * 65536), close[0])
        cursor = encode('\n[MODE:')
        self.assertEqual(len(cursor), 1)
        self.assertEqual(captured_ids('OrientTrunk'), expected_routes)
        self.assertEqual(tokenizer.decode(expected_reads[:primary_reads], clean_up_tokenization_spaces=False).count('\n<sql>\nSELECT '), 3)
        self.assertEqual([tuple(row[1:3].int().tolist()) for label, row in zip(labels_26, act_26, strict=True)
                          if label == 'ModePayload:Read'][:primary_reads], expected_prefix)


if __name__ == "__main__":
    unittest.main()
