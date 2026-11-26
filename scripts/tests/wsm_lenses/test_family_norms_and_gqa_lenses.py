#!/usr/bin/env python3
"""Unit tests for Qwen3 vs Qwen3.5 RMSNorm conventions, plain-Q GQA lenses, pure-GQA Lens 4, and Garak specs."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from garak_lab.capture.epistemic_readout import extract_gqa_pointer_layer_spec  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
