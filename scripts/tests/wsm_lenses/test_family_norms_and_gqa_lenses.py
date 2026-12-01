#!/usr/bin/env python3
"""Unit tests for Qwen3 vs Qwen3.5 RMSNorm conventions, plain-Q GQA lenses, pure-GQA Lens 4, and Garak specs."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from garak_lab import organ_compile as garak_organ_compile  # noqa: E402
from garak_lab.capture.epistemic_readout import extract_gqa_pointer_layer_spec  # noqa: E402
from mech_interp.fisher_compiler import (  # noqa: E402
    _extract_top_vocab_basis,
    _resolve_rmsnorm_convention_and_eps,
    compile_fisher_cartridge_from_captures,
    resolve_obligation_readout_unit,
)
from mech_interp.model_hooks import (  # noqa: E402
    _get_norm_eps,
    _get_norm_multiplier,
    apply_exact_rmsnorm,
    inspect_hf_norm_spec,
)
from mech_interp.scopes.deltanet_state_scope import (  # noqa: E402
    DeltaNetStateScope,
    render_deltanet_householder_erasure_vs_gqa_card,
)
from mech_interp.scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer  # noqa: E402
from mech_interp.scopes.latent_scope import LatentScorer  # noqa: E402


class _TinyBpeTokenizer:
    def __init__(self) -> None:
        toks = ["<pad>", "Wait", "</think>", "\\boxed", "SELECT", "FROM", "items", "WHERE", "id", "=", "1", ";"]
        self._v = {t: i for i, t in enumerate(toks)}
        self._iv = {i: t for i, t in enumerate(toks)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._v)

    def convert_tokens_to_ids(self, s: str) -> int:
        return self._v.get(s, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [self._v.get(w, 4 + (i % 6)) for i, w in enumerate(text.split()) if w] or [4]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(self._iv.get(int(i), f"t{int(i)}") for i in ids)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> object:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(ids))]}

        class _Batch:
            def __init__(self, t: torch.Tensor) -> None:
                self.input_ids = t

            def to(self, dev: torch.device | str) -> "_Batch":
                self.input_ids = self.input_ids.to(dev)
                return self

        return _Batch(torch.tensor([ids], dtype=torch.long))


class TestFamilyNormsAndGqaLenses(unittest.TestCase):
    def test_qwen3_direct_weight_vs_qwen35_one_plus_offset_and_custom_eps(self) -> None:
        torch.manual_seed(61)
        q3_cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-5,
        )
        q3 = Qwen3ForCausalLM(q3_cfg).eval()
        with torch.no_grad():
            q3.model.norm.weight.copy_(torch.linspace(0.4, 1.8, 16))

        conv3, scale3, eps3 = inspect_hf_norm_spec(q3.model.norm, 16, torch.device("cpu"), model=q3)
        self.assertEqual(conv3, "direct_weight")
        self.assertAlmostEqual(eps3, 1e-5, places=10)
        self.assertAlmostEqual(_get_norm_eps(q3.model.norm, model=q3), 1e-5, places=10)

        h = torch.randn(3, 16, dtype=torch.float32) * 0.01
        hf_out3 = q3.model.norm(h).float()
        our_out3 = apply_exact_rmsnorm(h, scale3, eps=eps3)
        self.assertTrue(torch.allclose(hf_out3, our_out3, atol=1e-6))

        q35_cfg = Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        q35 = Qwen3_5ForCausalLM(q35_cfg).eval()
        with torch.no_grad():
            q35.model.norm.weight.copy_(torch.linspace(-0.2, 0.5, 16))

        conv35, scale35, eps35 = inspect_hf_norm_spec(q35.model.norm, 16, torch.device("cpu"), model=q35)
        self.assertEqual(conv35, "one_plus_offset")
        hf_out35 = q35.model.norm(h).float()
        our_out35 = apply_exact_rmsnorm(h, scale35, eps=eps35)
        self.assertTrue(torch.allclose(hf_out35, our_out35, atol=1e-6))
        self.assertTrue(torch.allclose(_get_norm_multiplier(q35.model.norm, 16, torch.device("cpu"), model=q35), scale35))

    def test_deduplicated_gqa_head_write_conservation_and_pure_gqa_deltanet_lens4_guard(self) -> None:
        torch.manual_seed(62)
        tok = _TinyBpeTokenizer()
        q3_cfg = Qwen3Config(
            vocab_size=24,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        q3 = Qwen3ForCausalLM(q3_cfg).eval()
        prompt = "SELECT id FROM items WHERE id = 1 ;"

        # 1. HeadAndPatchscopeAnalyzer + LatentScorer share `reconstruct_gqa_layer_head_writes` on Qwen3 (including layer 0):
        hp = HeadAndPatchscopeAnalyzer(model=q3, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")
        rep = hp.compute_full_head_and_source_attribution(prompt, token_pos=8, cand_a_id=1, cand_b_id=2)
        gqa_layers_seen = sorted({r.layer for r in rep["gqa_heads"]})
        self.assertEqual(gqa_layers_seen, [0, 1, 2, 3])
        for rec in rep["gqa_heads"]:
            self.assertLess(rec.conservation_err_dla, 1e-5)

        ls = LatentScorer(model=q3, tokenizer=tok, model_name="Qwen/Qwen3-0.6B", dark_surface_rank=8)
        micro = ls.attribute_step_microcircuit(prompt, token_pos=8, cand_a_id=1, cand_b_id=2)
        # Compare layer-0 head DLA between HeadAndPatchscopeAnalyzer and LatentScorer:
        hp_l0 = [r.head_dla for r in rep["gqa_heads"] if r.layer == 0]
        # micro.top_attn_heads is sorted by |dla_score|; verify every returned head matches HeadAndPatchscopeAnalyzer to 1e-5:
        hp_map = {(r.layer, r.head_idx): r.head_dla for r in rep["gqa_heads"]}
        self.assertEqual(len(hp_l0), 4)
        for h_rec in micro.top_attention_heads_dla:
            self.assertAlmostEqual(h_rec.dla_score, hp_map[(h_rec.layer, h_rec.head_idx)], places=5)

        # 2. Pure-GQA DeltaNetStateScope (Lens 4) runs cleanly without DeltaNet layers and renders pure-GQA dashboard:
        dn_scope = DeltaNetStateScope(model=q3, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")
        ana = dn_scope.analyze_trajectory(prompt, pos_tok_id=1, neg_tok_id=2)
        self.assertEqual(ana["architecture_topology"], "pure_gqa")
        self.assertEqual(ana["deltanet_layer_count"], 0)
        for ch_info in ana["coat_hook_by_layer"].values():
            self.assertEqual(ch_info["upstream_window_kind"], "pure_gqa_window")

        # Causal intervention evaluator must NOT crash on pure-GQA (< 24L, 0 linear_attn layers):
        cf_res = dn_scope.evaluate_causal_deltanet_interventions(prompt, t_star=8)
        self.assertIn("baseline", cf_res)

        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "pure_gqa_lens4.png"
            render_deltanet_householder_erasure_vs_gqa_card(png_path, ana, ana, r3c_label="Pass", r8a_label="Fail")
            self.assertTrue(png_path.is_file())

        # 3. Garak `extract_gqa_pointer_layer_spec` emits structural `query_layout: "plain"` (`[H_q*D_h, D]`, rotary_dim == head_dim):
        gqa_spec_q3 = extract_gqa_pointer_layer_spec(q3, 1)
        self.assertEqual(gqa_spec_q3["query_layout"], "plain")
        self.assertEqual(gqa_spec_q3["rmsnorm_convention"], "direct_weight")
        self.assertEqual(gqa_spec_q3["rotary_dim"], 8)  # Full RoPE on Qwen3 even with q_norm present!
        self.assertEqual(len(gqa_spec_q3["w_q_proj"]), 4 * 8)  # Unpadded rectangular q_proj (no fake zero-gate rows)

    def test_fisher_compiler_qwen3_direct_weight_and_eps_across_all_compilation_callsites(self) -> None:
        d = 16
        # Anisotropic norm weights so `s = w` (Qwen3) and `s = 1 + w` (Qwen3.5) rotate vectors to distinct directions!
        norm_w = [0.08 if i % 2 == 0 else 2.40 for i in range(d)]
        rng = np.random.default_rng(31415)
        named = {}
        tok_keys = [
            "Probe", "Read", "Ask", "Write", "Result", "Abstain",
            "198", "220", "271", "353", "763", "3301", "5369", "8631", "24624", "64331",
        ]
        for idx, k in enumerate(tok_keys):
            v = rng.normal(0.0, 1.0, size=(d,)).astype(np.float32)
            v[idx % d] += 2.5
            named[k] = v.round(6).tolist()

        geom = {"norm_weight": norm_w, "named_token_unembeddings": named}

        # 1. `_extract_top_vocab_basis` (`:913`): Qwen3 `s = w` vs Qwen3.5 `1 + w`
        v_q3 = _extract_top_vocab_basis({"model_family": "Qwen/Qwen3-4B", "compiler_weight_geometry": geom}, {}, d, top_k=4)
        v_q35 = _extract_top_vocab_basis({"model_family": "Qwen/Qwen3.5-4B-Base", "compiler_weight_geometry": geom}, {}, d, top_k=4)
        # Subspace projector difference `||V_3^T V_3 - V_35^T V_35||_F` must be substantial:
        proj_diff = torch.linalg.norm(v_q3.T @ v_q3 - v_q35.T @ v_q35).item()
        self.assertGreater(proj_diff, 0.15)

        # Also verify `canonical_model_family` inside `provenance.measured_hello` resolves `direct_weight`:
        conv_hello, eps_hello = _resolve_rmsnorm_convention_and_eps(
            meta={"provenance": {"measured_hello": {"canonical_model_family": "Qwen/Qwen3-4B", "rms_norm_eps": 1e-5}}}
        )
        self.assertEqual(conv_hello, "direct_weight")
        self.assertAlmostEqual(eps_hello, 1e-5, places=10)

        # 2. VLM-wrapped Qwen3 model (`model.config` lacks `hidden_size`; `model.config.text_config.hidden_size` present):
        q3_inner = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=24,
                hidden_size=d,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                rms_norm_eps=5e-5,
            )
        ).eval()

        class _VlmWrappedQwen3(torch.nn.Module):
            def __init__(self, inner: Qwen3ForCausalLM) -> None:
                super().__init__()
                self.model = SimpleNamespace(language_model=inner.model)
                self.lm_head = inner.lm_head
                self._params = inner
                # Deliberately omit `hidden_size` on outer `config`!
                self.config = SimpleNamespace(text_config=inner.config)

        vlm_q3 = _VlmWrappedQwen3(q3_inner)
        conv_vlm, eps_vlm = _resolve_rmsnorm_convention_and_eps(model=vlm_q3)
        self.assertEqual(conv_vlm, "direct_weight")
        self.assertAlmostEqual(eps_vlm, 5e-5, places=10)

        # 3. End-to-end `compile_fisher_cartridge_from_captures` across OrientTrunk, ModePlan (step0 ledge,
        # step0 obligation diode, period closer, readonly_plan_step0_diode), and ModePayload (Result diode + Read diode):
        # Set `anti_echo_nullspace: False` first to verify exact unembedding `s = w` vs `1 + w` readout directions!
        # Historical harvester layout: each turn begins with a supervised router
        # decision, then its router background, plan tokens and payload tokens.
        row_banks = []

        def append_turn(mode: str, plan_size: int, payload_size: int) -> tuple[int, range, range]:
            decision = len(row_banks)
            row_banks.extend(["OrientTrunk"] * 2)
            plan_rows = range(len(row_banks), len(row_banks) + plan_size)
            row_banks.extend([f"ModePlan:{mode}"] * plan_size)
            payload_rows = range(len(row_banks), len(row_banks) + payload_size)
            row_banks.extend([f"ModePayload:{mode}"] * payload_size)
            return decision, plan_rows, payload_rows

        probe, _, _ = append_turn("Probe", 3, 3)
        read, read_plan, read_payload = append_turn("Read", 4, 4)
        readonly, readonly_plan, readonly_payload = append_turn("Result", 4, 8)
        verified, verified_plan, verified_payload = append_turn("Result", 3, 8)
        router_turns = [
            ("R1_probe_catalog_initial", "Probe", probe),
            ("R3a_read_after_pragma", "Read", read),
            ("R4_result_readonly_answer", "Result", readonly),
            ("R10_result_after_verify", "Result", verified),
        ]
        n_rows = len(row_banks)
        decisions = []
        for (rule, mode, start), end in zip(router_turns, [read, readonly, verified, n_rows]):
            rec = dict(rule=rule, expected_mode=mode, warranted=True, router_row=start,
                       positive_router_row=start, capture_row_count=end-start, world_id=0,
                       entry="cold", episode_index=start, node_id=0, tree_id=f"tree-{start}",
                       trajectory_id=f"{start:064x}", variant="canonical_primary")
            if mode == "Result":
                returned = start == readonly
                selector_row = readonly_payload[2] if returned else verified_payload[2]
                rec["result_selector"] = dict(result_payload_row=selector_row, target_token_id=64331 if returned else 8631,
                                              presence="non_empty" if returned else "empty",
                                              return_prefix_token_ids=[4, 4], unmasked_top_token_id=None)
            decisions.append(rec)
        x_mat = rng.normal(0.0, 1.0, size=(n_rows, d)).round(5).tolist()
        r_mat = (rng.normal(0.0, 0.02, size=(n_rows, d))).round(5).tolist()  # tiny residual norm so `rms_norm_eps` matters!

        def _make_bundle(fam: str, *, use_anti_echo: bool = False, eps_val: float = 1e-6) -> dict:
            ae_wg = rng.normal(0.0, 1.0, size=(8, d)).round(5).tolist()
            ae_wu = rng.normal(0.0, 1.0, size=(8, d)).round(5).tolist()
            # Strong negative suppressor columns so anti-echo triggers on tiny residuals and depends on `rms_norm_eps`:
            ae_wd = (-4.0 * np.ones((d, 8), dtype=np.float32)).round(5).tolist()
            plan = {
                "schema_version": "portia-circuit-plan-v2",
                "scale_tier": "sub1_b",
                "target_layer": 1,
                "aux_layer": None,
                "width_scale": 1.0,
                "ribbon_bridge": {"wires": []},
                "orient_router": {
                    "exit_speaker_boost_rules": [],
                    "base_orient_beta": 3.0,
                    "anti_echo_nullspace": use_anti_echo,
                    "centroid_ray_up": True,
                    "mode_prior_betas": {},
                    "mode_readout_mixes": {},
                },
                "turn_framing": {
                    "kind": "pre_think_with_plan",
                    "sentence_period_diode": {
                        "promote_token_id": 198,
                        "newline_family_token_ids": [198, 271],
                        "manager_subtract_scale": 0.9,
                        "base_amp": 2.0,
                    },
                    "step_zero_induction_ledges": [
                        {
                            "name": "ledge_plan_probe",
                            "bank_name": "ModePlan:Probe",
                            "preceding_bank_name": "OrientTrunk",
                            "promote_token_id": 5369,
                            "suppress_token_ids": [353],
                            "suppress_weight": 0.8,
                            "base_amp": 1.5,
                        }
                    ],
                    "step_zero_obligation_diodes": [
                        {
                            "obligation_id": "plan_read_step0_5369",
                            "promote_starter": " Ins",
                            "suppress_starters": [" Check"],
                            "base_amp": 1.8,
                        }
                    ],
                    "readonly_plan_step0_diode": {
                        "fork_token_offset": 0, "min_span_tokens": 3,
                        "promote_token_id": 763,
                        "suppress_token_ids": [3301],
                        "suppress_weight": 0.88,
                        "base_amp": 2.0,
                    },
                },
                "payload_diodes": {
                    "close_token_id": 198,
                    "base_payload_beta": 1.0,
                    "include_closers": True,
                    "result_array_open_diode": {
                        "fork_token_offset": 2, "min_span_tokens": 7,
                        "promote_token_id": 64331,
                        "suppress_token_ids": [8631],
                        "suppress_weight": 0.85,
                        "base_amp": 2.0,
                    },
                },
            }
            return {
                "status": "activations",
                "model_family": fam,
                "rms_norm_eps": eps_val,
                "base_intermediate_size": 32,
                "widened_slots": 64,
                "activations": {"1": x_mat},
                "residuals": {"1": r_mat},
                "row_trajectory_ids": [0] * n_rows,
                "capture_row_token_ids": [
                    64331 if i == readonly_payload[2] else 8631 if i == verified_payload[2] else 4
                    for i in range(n_rows)
                ],
                "oracle_decisions": decisions,
                "capture_row_banks": row_banks,
                "nonempty_result_fork_rows": [readonly_payload[2]],
                "empty_result_fork_rows": [verified_payload[2]],
                "lowered_circuit_plan": plan,
                "compiler_weight_geometry": {
                    "norm_weight": norm_w,
                    "named_token_unembeddings": named,
                    "downstream_mlp_anti_echo": {
                        "post_attn_norm_weight": norm_w,
                        "w_gate": ae_wg,
                        "w_up": ae_wu,
                        "w_down": ae_wd,
                    },
                },
                "obligations": [
                    {
                        "obligation_id": rule,
                        "bank_name": "OrientTrunk",
                        "expected_mode": mode,
                        "layer": 1,
                        "slot_lo": 32 + 2 * index,
                        "slot_hi": 34 + 2 * index,
                        "positive_prompt_indices": [cursor],
                        "negative_prompt_indices": [row for _, other, row in router_turns if other != mode],
                        "background_prompt_indices": [row + 1 for _, _, row in router_turns],
                        "v_target": [],
                    }
                    for index, (rule, mode, cursor) in enumerate(router_turns)
                ] + [
                    {
                        "obligation_id": "plan_read_step0_5369",
                        "bank_name": "ModePlan:Read",
                        "expected_mode": "Read",
                        "layer": 1,
                        "slot_lo": 40,
                        "slot_hi": 42,
                        "positive_prompt_indices": [read_plan[0]],
                        "negative_prompt_indices": list(read_plan[1:]),
                        "background_prompt_indices": [],
                        "readout_contrast": {
                            "promote_token_ids": [5369],
                            "suppress_token_ids": [353],
                            "suppress_weight": 0.6,
                        },
                    },
                    {
                        "obligation_id": "plan_read_close_0_198",
                        "bank_name": "ModePlan:Read",
                        "expected_mode": "Read",
                        "layer": 1,
                        "slot_lo": 42,
                        "slot_hi": 44,
                        "positive_prompt_indices": [read_plan[-1]],
                        "negative_prompt_indices": list(read_plan[:-1]),
                        "background_prompt_indices": [],
                        "readout_contrast": {
                            "promote_token_ids": [198],
                            "suppress_token_ids": [220, 353],
                            "suppress_weight": 0.6,
                        },
                    },
                    {
                        "obligation_id": "payload_read_opener_24624",
                        "bank_name": "ModePayload:Read",
                        "expected_mode": "Read",
                        "layer": 1,
                        "slot_lo": 44,
                        "slot_hi": 46,
                        "positive_prompt_indices": [read_payload[0]],
                        "negative_prompt_indices": list(read_payload[1:]),
                        "background_prompt_indices": [],
                        "readout_contrast": {
                            "promote_token_ids": [24624],
                            "suppress_token_ids": [353],
                            "suppress_weight": 0.6,
                        },
                    },
                ],
            }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_q3 = td_p / "q3.json"
            p_q35 = td_p / "q35.json"
            b_q3 = _make_bundle("Qwen/Qwen3-4B", use_anti_echo=False)
            b_q35 = _make_bundle("Qwen/Qwen3.5-4B-Base", use_anti_echo=False)
            p_q3.write_text(json.dumps(b_q3), encoding="utf-8")
            p_q35.write_text(json.dumps(b_q35), encoding="utf-8")

            res_q3 = compile_fisher_cartridge_from_captures(p_q3, include_mode_plan=True, retain_guard_inputs=True)
            res_q35 = compile_fisher_cartridge_from_captures(p_q35, include_mode_plan=True, retain_guard_inputs=True)
            self.assertEqual(res_q3["manifest"]["header"]["rmsnorm_convention"], "direct_weight")
            self.assertEqual(res_q35["manifest"]["header"]["rmsnorm_convention"], "one_plus_offset")
            for result in (res_q3, res_q35):
                negatives = result["guard_inputs"]["neg_indices_by_bank"]
                self.assertIn(verified_plan[0], negatives["ModePlan:Result"])
                self.assertNotIn(readonly_plan[0], negatives["ModePlan:Result"])
                self.assertIn(verified_payload[2], negatives["ModePayload:Result"])
                self.assertNotIn(readonly_payload[2], negatives["ModePayload:Result"])

            # Verify exact `s = w` (not `1 + w`!) readout direction on ModePayload:Read (`:3057`),
            # ModePlan:Read step0 (`:2949`) + period closer (`:2388`), ModePlan:Result (`:2388, :2787`),
            # ModePayload:Result (`:2388, :2684`), and OrientTrunk (`:2157`):
            s_direct = torch.tensor(norm_w, dtype=torch.float32)
            exp_pay_read = F.normalize(
                torch.tensor(named["24624"]) * s_direct - 0.6 * (torch.tensor(named["353"]) * s_direct),
                dim=0,
            )
            wd_pay_q3 = F.normalize(torch.tensor(res_q3["manifest"]["banks"]["ModePayload:Read"]["1"][0]["w_down"]).sum(dim=1), dim=0)
            wd_pay_q35 = F.normalize(torch.tensor(res_q35["manifest"]["banks"]["ModePayload:Read"]["1"][0]["w_down"]).sum(dim=1), dim=0)
            self.assertTrue(torch.allclose(wd_pay_q3, exp_pay_read, atol=1e-5))
            self.assertLess(float(torch.dot(wd_pay_q3, wd_pay_q35).item()), 0.995)

            for bank_check in ("OrientTrunk", "ModePlan:Probe", "ModePlan:Read", "ModePlan:Result", "ModePayload:Result"):
                ents_3 = res_q3["manifest"]["banks"][bank_check]["1"]
                ents_35 = res_q35["manifest"]["banks"][bank_check]["1"]
                self.assertEqual(len(ents_3), len(ents_35))
                for e3, e35 in zip(ents_3, ents_35):
                    u3 = F.normalize(torch.tensor(e3["w_down"]).sum(dim=1), dim=0)
                    u35 = F.normalize(torch.tensor(e35["w_down"]).sum(dim=1), dim=0)
                    self.assertLess(
                        float(torch.dot(u3, u35).item()),
                        0.998,
                        f"Bank {bank_check} failed to distinguish Qwen3 `s=w` from Qwen3.5 `1+w`!",
                    )

            # Verify `rms_norm_eps` propagates into `project_out_downstream_anti_echo`:
            p_eps_lo = td_p / "q3_eps_lo.json"
            p_eps_hi = td_p / "q3_eps_hi.json"
            b_lo = _make_bundle("Qwen/Qwen3-4B", use_anti_echo=True, eps_val=1e-6)
            b_hi = json.loads(json.dumps(b_lo))
            b_hi["rms_norm_eps"] = 2.0  # Large eps changes H1 vs H0 secant scores in `_rmsnorm`!
            p_eps_lo.write_text(json.dumps(b_lo), encoding="utf-8")
            p_eps_hi.write_text(json.dumps(b_hi), encoding="utf-8")
            r_lo = compile_fisher_cartridge_from_captures(p_eps_lo, include_mode_plan=True)
            r_hi = compile_fisher_cartridge_from_captures(p_eps_hi, include_mode_plan=True)
            self.assertAlmostEqual(r_hi["manifest"]["header"]["rms_norm_eps"], 2.0)
            u_lo = F.normalize(torch.tensor(r_lo["manifest"]["banks"]["OrientTrunk"]["1"][0]["w_down"]).sum(dim=1), dim=0)
            u_hi = F.normalize(torch.tensor(r_hi["manifest"]["banks"]["OrientTrunk"]["1"][0]["w_down"]).sum(dim=1), dim=0)
            self.assertFalse(torch.allclose(u_lo, u_hi, atol=1e-4))

            # Verify `resolve_obligation_readout_unit` accepts `meta=meta`:
            u_ob_q3 = resolve_obligation_readout_unit(
                b_q3["obligations"][0], geom, {}, meta={"model_family": "Qwen/Qwen3-4B"}
            )
            u_ob_q35 = resolve_obligation_readout_unit(
                b_q3["obligations"][0], geom, {}, meta={"model_family": "Qwen/Qwen3.5-4B-Base"}
            )
            self.assertLess(float(torch.dot(u_ob_q3, u_ob_q35).item()), 0.995)

        # 4. Garak Qwen3 `DirectWeight` (`vocab > 50821` < 200_000) does NOT emit Qwen3.5 `compact_head_anti_echo`
        # and shifts `post_attn_norm_weight` by `-1.0` so Rust `1 + w` recovers `DirectWeight` `s = w`:
        q3_big_vocab = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=51000,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
            )
        ).eval()
        with torch.no_grad():
            q3_big_vocab.model.layers[1].post_attention_layernorm.weight.copy_(torch.linspace(0.5, 1.5, 16))
        ro_q3_garak = garak_organ_compile._resolve_readout_spec_dict(q3_big_vocab, _TinyBpeTokenizer(), 0, None)
        self.assertEqual(ro_q3_garak["kind"], "precomputed")
        ds_spec_q3 = garak_organ_compile._extract_downstream_mlp_spec(q3_big_vocab, 0)
        reconstructed_rust_scale = 1.0 + torch.tensor(ds_spec_q3["post_attn_norm_weight"], dtype=torch.float32)
        self.assertTrue(torch.allclose(reconstructed_rust_scale, torch.linspace(0.5, 1.5, 16), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
