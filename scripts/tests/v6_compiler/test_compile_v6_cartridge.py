"""Offline unit tests for `v6_compiler.compile_v6_cartridge` orchestration helpers."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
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

        x_supp_18 = torch.zeros((10, d), dtype=torch.float32)
        supp_banks = ["Prefill:ToolObs"] * 5 + ["ModePayload:Read"] * 5
        x_supp_18[:5, 4] = 2.0
        x_supp_18[5:, 5] = 2.0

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
        fused = fuse_v6_manifest_two_tier(manifest, tensors, row_banks, {"18": (supp_banks, x_supp_18)})
        stat = fused["static_manifest"]
        self.assertEqual(stat["banks"], {})
        self.assertEqual(sorted(stat["permanent_static"], key=int), ["15", "18", "22"])
        self.assertEqual(stat['header']['bf16_guard_receipt']['total_columns_checked'], 12)
        self.assertFalse(stat['header']['bf16_guard_receipt']['unhooked_forward_verified'])
        for absent_header in ({}, {'header': None}):
            source = {key: value for key, value in manifest.items() if key != 'header'} | absent_header
            result = fuse_v6_manifest_two_tier(source, tensors, row_banks, {'18': (supp_banks, x_supp_18)})
            self.assertEqual(result['bf16_guard_receipt']['total_columns_checked'], 12)
            self.assertEqual('header' in result['static_manifest'], bool(absent_header))
            self.assertIsNone(result['static_manifest'].get('header'))
        with self.assertRaisesRegex(ValueError, 'supplemental.*18'):
            fuse_v6_manifest_two_tier(manifest, tensors, row_banks)
        self.assertLessEqual(fused["max_cross_bank_leak_l2_f32"], 0.03)
        self.assertLessEqual(fused["max_bisimulation_error_l2_bf16"], 0.08)
        # Verify disjoint slot packing on layer 18 and layer 22
        l18 = stat["permanent_static"]["18"]
        self.assertEqual([(e["slot_lo"], e["slot_hi"]) for e in l18], [(16, 18), (18, 20), (20, 22)])
        only_permanent = fuse_v6_manifest_two_tier(dict(manifest, banks={}), tensors, row_banks, {'18': (supp_banks, x_supp_18)})
        self.assertEqual(only_permanent['bf16_guard_receipt']['total_columns_checked'], 2)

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

        tokenizer = fixture_tokenizer()
        tokenizer.add_tokens([']\n', ';\n', '\n[MODE:', '<tool_response>', '</tool_response>'])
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
        labels_26, act_26 = supp["26"]
        self.assertEqual(len(labels_26), int(act_26.shape[0]))
        self.assertFalse(any(lbl.startswith("ModePlan:") for lbl in labels_26))
        self.assertTrue({"Prefill:ToolObs", "Base", "OrientTrunk", "ModePayload:Read"} <= set(labels_26))
        def captured_ids(bank):
            return [round(float(row[0]) * 65536) for label, row in zip(labels_26, act_26, strict=True) if label == bank]

        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        expected_obs, expected_reads, expected_prefix = [], [], []
        for schema in wire.CAL_JOIN_SYNTH_SCHEMAS[:3]:
            chat, _ = wire.machine2_wire(schema, wire_style=wire.POST_THINK_WIRE_STYLE)
            observations = [tok for body in chat.split(wire.OBS_OPEN)[1:]
                            for tok in encode(wire.OBS_OPEN + body.split(wire.OBS_CLOSE, 1)[0] + wire.OBS_CLOSE)]
            expected_obs.extend(observations)
            sql = chat.split('[MODE: READ]\n<sql>\n', 1)[1].split('\n</sql>', 1)[0]
            read_ids = encode('\n<sql>\n') + encode(sql) + encode('\n')
            expected_reads.extend(read_ids)
            expected_prefix.extend([(len(observations), 3 * len(encode('\n[MODE: PROBE]')) + len(encode('\n[MODE: READ]')))] * len(read_ids))
        self.assertEqual(captured_ids('Prefill:ToolObs'), expected_obs)
        self.assertEqual(captured_ids('ModePayload:Read'), expected_reads)
        close = encode('\n</sql>')[-1:] + encode('<|im_end|>\n')
        base = captured_ids('Base')
        self.assertEqual(sum(base[index:index + len(close)] == close for index in range(len(base))), 3)
        cursor = encode('\n[MODE:')
        self.assertEqual(len(cursor), 1)
        self.assertEqual(captured_ids('OrientTrunk'), (cursor + [18104, 60]) * 3 + cursor * 4)
        self.assertEqual(tokenizer.decode(expected_reads, clean_up_tokenization_spaces=False).count('\n<sql>\nSELECT '), 3)
        self.assertEqual([tuple(row[1:3].int().tolist()) for label, row in zip(labels_26, act_26, strict=True)
                          if label == 'ModePayload:Read'], expected_prefix)


if __name__ == "__main__":
    unittest.main()
