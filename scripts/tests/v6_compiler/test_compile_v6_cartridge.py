"""Offline unit tests for `v6_compiler.compile_v6_cartridge` orchestration helpers."""
from __future__ import annotations

import unittest
from contextlib import ExitStack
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
from mech_interp.sql_organs import machine2_nope_join_bus as machine2
from mech_interp.sql_organs.operational_replay import ReplaySpan, OperationalTape
from mech_interp.v6_compiler import compile_v6_cartridge as compiler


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


def read_tape(world, join):
    """A UTF-8 READ with independently recorded token boundaries on a real column name."""
    spans, ids = [], []
    def span(bank, role, text, marker=None):
        raw = text.encode()
        edges = [0]
        start = len(ids)
        while edges[-1] < len(raw):
            lo = edges[-1]
            # A merged query opener and a user-only token make fusion collisions observable.
            if raw[lo:].startswith(b'SELECT'):
                token, size = 300, 6
            elif role == 'user_prompt':
                token, size = 301, len(raw)
            else:
                token, size = raw[lo], 1
            ids.append(token)
            edges.append(lo + size)
        spans.append(ReplaySpan(len(spans), bank, role, text, start, len(ids),
                                None if marker is None else start + marker, tuple(edges)))
        return spans[-1]

    span('Prefill:User', 'user_prompt', f'Read world {world} records.')
    ddl = span('Prefill:ToolObs', 'tool_obs', '<tool_response>CREATE TABLE fees ("金額" INT, id INT);</tool_response>')
    paid = span('Prefill:ToolObs', 'tool_obs', '<tool_response>CREATE TABLE paid (id INT);</tool_response>')
    span('Base', 'think', '<think>確認</think>')
    orient = span('OrientTrunk', 'orient', '[MODE: READ]', 5)
    sql = 'SELECT f."金額" FROM fees AS f' + (' JOIN paid AS p ON p.id=f.id' if join else '') + ';'
    payload = span('ModePayload:Read', 'payload', '<sql>\n' + sql + '\n</sql')
    span('Base', 'close', '><|im_end|>\n')
    ref = {'expected_mode': 'Read', 'entry': 'warm', 'world_id': world, 'reference_step': 1, 'router_row': 0,
           'trajectory_id': f"world-{world}/join-{join}", 'tape': {'router': {'span': orient.id, 'token': 5}}}
    def locate(span, name, byte=0):
        start = span.text.encode().index(name.encode(), byte)
        end = start + len(name.encode())
        return {'bytes': [start, end],
                'tokens': [span.token_at_byte(start) - span.start, span.token_at_byte(end - 1) + 1 - span.start]}

    def named(span, name):
        spelling = '"金額"' if name == '金額' else name
        return dict(name=name, **locate(span, spelling))

    sql_ref = dict(tables=['fees', 'paid'] if join else ['fees'], columns=[['fees', '金額']],
                   select=[locate(payload, 'SELECT')], join=[locate(payload, 'JOIN')] if join else [],
                   identifiers=[named(payload, '金額')])
    if join:
        sql_ref['columns'].extend([['paid', 'id'], ['fees', 'id']])
        for qualifier in ('p.', 'f.'):
            at = payload.text.encode().index(qualifier.encode() + b'id') + len(qualifier)
            sql_ref['identifiers'].append(dict(name='id', **locate(payload, 'id', at)))
    ref['tape'].update(sql=sql_ref, payload=locate(payload, sql))
    observed = {1: {'ddl': [dict(table='fees', **locate(ddl, 'fees'), columns=[named(ddl, 'id'), named(ddl, '金額')])]},
                2: {'ddl': [dict(table='paid', **locate(paid, 'paid'), columns=[named(paid, 'id')])]}}
    return OperationalTape(ref, tuple(ids), tuple(spans), 3, observed)


class TestCompileV6CartridgeOrchestration(unittest.TestCase):
    def test_transport_receives_full_fit_router_prefix(self):
        tapes = [read_tape(0, False), read_tape(1, False)]
        model_id = 'Qwen/Qwen3.5-9B'
        meta = dict(model_family=model_id, _opened_sidecar_bytes_sha256='fixture', row_trajectory_ids=[0, 1],
                    obligations=[dict(layer=30)], checkpoint_revision='fixture')
        with ExitStack() as stack:
            for name, result in dict(load_capture_bundle=(meta, {}), freeze_plan=dict(aux_layer=23, d_model=32),
                                     load_qwen_for_mech_interp=(None, None, None), result_contract={}, result_rows={},
                                     calibration_audit=({}, {}), load_operational_tapes=tapes,
                                     _extract_top_vocab_basis=torch.zeros(0, 32)).items():
                stack.enter_context(patch.object(compiler, name, return_value=result))
            stack.enter_context(patch('transformers.utils.cached_file', return_value='fixture/config.json'))
            transport = stack.enter_context(patch.object(compiler, 'fit_laminar_transport_basis', side_effect=RuntimeError('transport input')))
            with self.assertRaisesRegex(RuntimeError, 'transport input'):
                compiler._run_v6_pipeline(SimpleNamespace(tag='9b', model=model_id, captures=None, out_root=Path('.'), plan_source='embedded'))
        fit, _ = tapes
        self.assertEqual(transport.call_args.args[3], [list(fit.ids[:fit.cursor('router') + 1])])

    def test_relational_rows_follow_bound_identifiers_and_recorded_banks(self):
        import types
        width = 4
        model = nn.Module()
        mlp = nn.Identity()
        model.linear = nn.Linear(1, 1)
        model.layers = [types.SimpleNamespace(mlp=mlp)]
        active = []
        class Mounter:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def mount(self, bank): active.append(bank)

        def forward(*, input_ids, past_key_values, use_cache, logits_to_keep):
            start = 0 if past_key_values is None else past_key_values
            locations = torch.arange(start, start + input_ids.numel()).view(1, -1)
            values = torch.stack((input_ids, locations, torch.full_like(input_ids, active[-1] == 'ModePayload:Read'),
                                  torch.full_like(input_ids, active[-1] == 'Prefill:ToolObs')), -1).float()
            mlp(values)
            return SimpleNamespace(past_key_values=start + input_ids.numel())
        model.forward = forward
        manifest = {'banks': {'Prefill:ToolObs': {}, 'ModePayload:Read': {}}}
        tapes = [read_tape(world, join) for world in (0, 1, 2, 3) for join in (False, True)]
        with patch.object(machine2, 'CartridgeBankMounter', Mounter), torch.no_grad():
            fit, guard = machine2._read_rows(model, manifest, 0, tapes, full_select=True, match_columns=True)
            join_fit, _ = machine2._read_rows(model, manifest, 0, tapes, full_select=False, match_columns=True)
        self.assertEqual(fit.worlds, {0, 2})
        self.assertEqual(guard.worlds, {1, 3})
        self.assertEqual((fit.single_reads, fit.join_reads, guard.single_reads, guard.join_reads), (2, 2, 2, 2))
        self.assertTrue((fit.ddl[:, 3] == 1).all())
        self.assertTrue((fit.query[:, 2] == 1).all())
        self.assertEqual(fit.select_ids, {300})
        self.assertIn(300, fit.query[:, 0])
        self.assertNotIn(300, join_fit.query[:, 0])
        self.assertIn(300, join_fit.query_off[:, 0])
        self.assertTrue(fit.edges)
        for source, cursor, decoys in fit.edges:
            self.assertEqual((source[3], cursor[2]), (1, 1))
            self.assertTrue((decoys[:, 3] == 1).all())
            self.assertNotIn(source[1], decoys[:, 1])

    def test_same_named_columns_require_a_bound_owner_and_exact_bpe(self):
        tape = read_tape(0, True)
        cur = machine2._read_cursors(tape)
        ddl = tape.spans[1]
        amount = ddl.token_at_byte(ddl.text.encode().index('"金額"'.encode()) + len('"金額"'.encode()) - 1)
        fee_id = ddl.token_at_byte(ddl.text.encode().index(b'id INT') + 1)
        names = [src for src, _, _ in cur.column_edges]
        self.assertEqual(names, [amount, fee_id])  # paid.id has no same-table decoy
        sql = "SELECT a.id AS id FROM fees a JOIN paid b ON a.id=b.id ORDER BY id"
        refs = machine2._column_occurrences(sql)
        self.assertEqual({name: owners for lo, n, _, owners in refs
                          if (name := sql[lo:lo+n]) in ('a.id', 'b.id', 'id')},
                         {'a.id': ('fees',), 'b.id': ('paid',), 'id': ()})
        broken = tape.decision['tape']['sql']['identifiers'][0]
        broken['tokens'][0] += 1
        with self.assertRaisesRegex(ValueError, 'byte range disagrees'):
            machine2._read_cursors(tape)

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

    def test_frozen_static_fusion_fails_on_held_out_cross_bank_write(self):
        base = dict(slot_lo=8, slot_hi=9, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        dynamic = dict(banks={'ModePayload:Read': {'0': [base]}})
        static = dict(permanent_static={'0': [base]})
        meta = dict(row_trajectory_ids=[0, 1], capture_row_banks=['Base', 'ModePayload:Read'])
        tensors = {'activations.0': torch.tensor([[999.], [1.]])}
        clean = {'0': compiler.SupplementalFusionRows(['Base'], torch.zeros(1, 1), (0,))}
        report = compiler._verify_static_guard(dynamic, static, tensors, meta, {1}, clean)
        self.assertEqual(report['layer_rows'], 2)
        self.assertEqual(report['max_cross_bank_leak_l2_f32'], 0.)
        contaminated = {'0': compiler.SupplementalFusionRows(['Base'], torch.ones(1, 1), (0,))}
        with self.assertRaisesRegex(ValueError, 'held-out static fusion exceeds tolerance'):
            compiler._verify_static_guard(dynamic, static, tensors, meta, {1}, contaminated)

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

        tapes = [read_tape(0, True), read_tape(2, False)]
        user_token, read_token = 301, 300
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
        supp = _capture_supplemental_bank_rows(model, manifest, [26, 29], tapes)
        self.assertEqual(sorted(supp), ["26", "29"])
        labels_26, act_26 = supp['26'].labels, supp['26'].activations
        self.assertFalse(any(lbl.startswith("ModePlan:") for lbl in labels_26))
        self.assertTrue({"Prefill:User", "Prefill:ToolObs", "Base", "OrientTrunk", "ModePayload:Read"} <= set(labels_26))
        order = sorted(tapes, key=lambda t: (len(t.ids), t.fixture))
        expected_ids = [token for tape in order for token in tape.ids]
        expected_labels = [span.bank for tape in order for span in tape.spans for _ in range(span.start, span.stop)]
        self.assertEqual(labels_26, expected_labels)
        self.assertEqual((act_26[:, 0] * 65536).round().int().tolist(), expected_ids)
        index = 0
        for tape in order:
            for span in tape.spans:
                if span.bank == 'ModePayload:Read':
                    history = tape.spans[:tape.spans.index(span)]
                    obs_size = sum(s.stop - s.start for s in history if s.bank == 'Prefill:ToolObs')
                    router_size = sum(s.stop - s.start for s in history if s.bank == 'OrientTrunk')
                    self.assertEqual(tuple(act_26[index + span.start, 1:3].int().tolist()), (obs_size, router_size))
            index += len(tape.ids)
        collision = act_26[:, 3:4]
        unit = dict(slot_lo=16, slot_hi=17, w_gate=[[1.]], w_up=[[1.]], w_down=[[1.]])
        read_manifest = dict(base_intermediate_size=16, widened_slots=2, banks={'ModePayload:Read': {'26': [unit]}})
        nonuser = [index for index, label in enumerate(labels_26) if label != 'Prefill:User']
        compiler.fuse_banks_into_static_manifest(read_manifest, {'activations.26': collision[nonuser]}, [labels_26[index] for index in nonuser])
        with self.assertRaisesRegex(ValueError, 'Cross-bank f32 leak|Deployed bf16 bisimulation error'):
            compiler.fuse_banks_into_static_manifest(read_manifest, {'activations.26': collision}, labels_26)
        expected_detach = []
        start = 0
        for tape in order:
            expected_detach += [start + s.start for s in tape.spans if s.role == 'close']
            start += len(tape.ids)
        self.assertEqual(list(supp['26'].sql_detach_rows), expected_detach)
        self.assertTrue(all(labels_26[i] == 'Base' for i in expected_detach))


if __name__ == "__main__":
    unittest.main()
