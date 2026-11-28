#!/usr/bin/env python3
"""Unit tests for Batch-B v4 Fisher compiler upgrades:
  1. `solve_positive_neutral_carrier` (zero `(-SiLU_trough)*(-w_up) > 0` competitor inversion + `Xb` silence),
  2. `whiten_readout_vector` (`(V^T V + λ I)^{-1}` full-vocab `OnePlusOffset` outlier bystander suppression),
  3. `partition_stock_pass_plan_rows` (`Stock-PASS` calibration stem shield),
  4. `compile_orient_unblending_clutches` (`w_down = -s * w_down_base[:, c*]`, `0` `W_U` painted).
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.fisher_compiler import (  # noqa: E402
    compile_orient_unblending_clutches,
    partition_stock_pass_plan_rows,
    solve_positive_neutral_carrier,
    whiten_readout_vector,
)


class TestV4ProstheticsAndGramReadout(unittest.TestCase):
    def test_positive_neutral_carrier_eliminates_negative_competitor_and_bg_leak(self) -> None:
        torch.manual_seed(101)
        d = 32
        u0 = F.normalize(torch.randn(d), dim=0)
        u_bg = F.normalize(torch.randn(d), dim=0)
        Xp = 4.0 * u0.unsqueeze(0) + 0.25 * torch.randn(16, d)
        # Anti-correlated competitor that would have negative dot product with raw `mean(Xp)`:
        Xn = -3.5 * u0.unsqueeze(0) + 2.0 * F.normalize(torch.randn(d), dim=0).unsqueeze(0) + 0.25 * torch.randn(20, d)
        Xb = 3.0 * u_bg.unsqueeze(0) + 0.20 * torch.randn(24, d)

        wu = solve_positive_neutral_carrier(Xp, [Xn], Xb, u_pos=1.0)
        self.assertAlmostEqual(float((Xp @ wu).mean().item()), 1.0, places=2)
        self.assertGreaterEqual(float((Xn @ wu).min().item()), -0.05)
        self.assertLessEqual(float((Xb @ wu).abs().max().item()), 0.12)

    def test_full_vocab_gram_whitened_readout_suppresses_outlier_bystanders(self) -> None:
        torch.manual_seed(202)
        d = 16
        vocab = 1200  # >= max(1024, 4*d) triggers full-vocab Gram whitening
        cfg = Qwen3_5TextConfig(
            vocab_size=vocab,
            hidden_size=d,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        m = Qwen3_5ForCausalLM(cfg).eval()
        with torch.no_grad():
            # Create a massive `1 + w` outlier on channel 0 shared by 400 bystander glitch tokens:
            m.model.norm.weight.zero_()
            m.model.norm.weight[0] = 7.0  # `1 + w = 8.0` on channel 0!
            E = torch.randn(vocab, d) * 0.35
            E[:400, 0] += 3.0  # 400 glitch bystanders aligned with channel 0
            # Target token 500 has clean signal on channel 3 + partial contamination on channel 0:
            E[500] = 0.0
            E[500, 0] = 0.8
            E[500, 3] = 3.2
            E[501] = 0.0
            E[501, 2] = 2.5
            m.lm_head.weight.copy_(E)

        gamma = 1.0 + m.model.norm.weight.detach().float()
        V = E * gamma.unsqueeze(0)
        raw_diff = V[500] - V[501]
        u_raw = F.normalize(raw_diff, dim=0)
        u_gram = whiten_readout_vector(raw_diff, m, d, "one_plus_offset")

        bystander_mask = torch.ones(vocab, dtype=torch.bool)
        bystander_mask[500] = False
        bystander_mask[501] = False

        snr_raw = float((V[500] @ u_raw - V[501] @ u_raw) / (V[bystander_mask] @ u_raw).abs().max())
        snr_gram = float((V[500] @ u_gram - V[501] @ u_gram) / (V[bystander_mask] @ u_gram).abs().max())
        self.assertGreater(snr_gram, 2.2 * snr_raw)

    def test_stock_pass_shield_and_antiparallel_unblending_clutch(self) -> None:
        torch.manual_seed(303)
        d = 16
        base_m = 24
        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=d,
            intermediate_size=base_m,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        m = Qwen3_5ForCausalLM(cfg).eval()
        # 1. Test `partition_stock_pass_plan_rows`:
        v_prom = torch.zeros(d)
        v_prom[0] = 3.0
        v_supp = torch.zeros(d)
        v_supp[1] = 3.0
        R = torch.zeros(10, d)
        R[:5, 1] = 1.0  # Threatened by suppressor (`margin < 0`)
        R[5:, 0] = 2.0  # Stock-PASS (`margin >> 2.4`)
        act, sp = partition_stock_pass_plan_rows(
            list(range(10)), R, torch.ones(d), 1e-6, [v_prom], [v_supp], margin_thresh=2.4, min_active_pos=4
        )
        self.assertEqual(act, [0, 1, 2, 3, 4])
        self.assertEqual(sp, [5, 6, 7, 8, 9])

        # 2. Test `compile_orient_unblending_clutches` (`w_down = -s * w_down_base`, `0` `W_U` painted):
        named = {k: torch.zeros(d).tolist() for k in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")}
        named["Read"][2] = 4.0
        named["Probe"][2] = 3.0
        named["Result"][3] = 4.0
        named["Abstain"][4] = 4.0
        named["Write"][5] = 4.0
        named["Ask"][6] = 4.0

        with torch.no_grad():
            m.model.norm.weight.zero_()
            mlp = m.model.layers[1].mlp
            mlp.gate_proj.weight.zero_()
            mlp.up_proj.weight.zero_()
            mlp.down_proj.weight.zero_()
            # Columns 3 and 7 are `[Read-Conformity Overwriters]` active along axis 8 and pushing axis 2 (`+Read`):
            for col_c in (3, 7):
                mlp.gate_proj.weight[col_c, 8] = 2.5
                mlp.up_proj.weight[col_c, 8] = 1.5
                mlp.down_proj.weight[2, col_c] = 3.0

        X_eff = torch.randn(24, d) * 0.15
        X_eff[:8, 8] = 3.0    # Threatened Result rows (`0..7`)
        X_eff[8:16, 9] = 3.0  # Read rows (`8..15`, orthogonal)
        X_eff[16:, 10] = 3.0  # Background rows (`16..23`, orthogonal)
        R_all = torch.randn(24, d) * 0.1
        R_all[:8, 2] = 1.5    # Threatened by Read in `R_all`!

        meta = {
            "model_family": "Qwen/Qwen3.5-0.8B-Base",
            "compiler_weight_geometry": {"norm_weight": [0.0] * d, "named_token_unembeddings": named},
            "obligations": [
                {
                    "obligation_id": "R4_result_readonly_answer",
                    "bank_name": "OrientTrunk",
                    "expected_mode": "Result",
                    "positive_prompt_indices": list(range(8)),
                    "negative_prompt_indices": list(range(8, 16)),
                    "background_prompt_indices": list(range(16, 24)),
                },
                {
                    "obligation_id": "R3a_read_after_pragma",
                    "bank_name": "OrientTrunk",
                    "expected_mode": "Read",
                    "positive_prompt_indices": list(range(8, 16)),
                    "negative_prompt_indices": list(range(8)),
                    "background_prompt_indices": list(range(16, 24)),
                },
            ],
        }
        entries, metrics = compile_orient_unblending_clutches(
            meta, X_eff, R_all, X_eff[16:], None, [0] * 24, None,
            model=m, layer=1, base_m=base_m, slot_lo=base_m, max_slot_hi=base_m + 8, eff_scale=1.0,
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(set(metrics["clutch_columns"]), {3, 7})
        self.assertEqual(metrics["w_u_vectors_painted"], 0)
        wd_ent = torch.tensor(entries[0]["w_down"], dtype=torch.float32)
        # Verify exact anti-parallel alignment (`cos == -1.0`) with `mlp.down_proj.weight[:, c*]`:
        for k_i, c_star in enumerate(metrics["clutch_columns"]):
            cos_ap = float(F.cosine_similarity(wd_ent[:, k_i], mlp.down_proj.weight[:, c_star].detach().float(), dim=0).item())
            self.assertAlmostEqual(cos_ap, -1.0, places=5)

    def test_toolobs_decay_scrub_orthogonality_and_zero_hooks(self) -> None:
        import torch.nn as nn
        from scripts.mech_interp.fisher_compiler import _count_recursive_hooks, compile_toolobs_decay_scrub

        torch.manual_seed(77)
        d, base_m, n_h, d_v = 48, 32, 4, 8

        class _Norm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(d))
                self.eps = 1e-6

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        class _Mlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(d, base_m, bias=False)
                self.up_proj = nn.Linear(d, base_m, bias=False)
                self.down_proj = nn.Linear(base_m, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _DeltaNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_proj_a = nn.Linear(d, n_h, bias=False)
                self.in_proj_b = nn.Linear(d, n_h, bias=False)
                self.A_log = nn.Parameter(torch.zeros(n_h))
                self.dt_bias = nn.Parameter(torch.zeros(n_h))
                self.out_proj = nn.Linear(n_h * d_v, d, bias=False)

        class _Layer(nn.Module):
            def __init__(self, has_dn: bool) -> None:
                super().__init__()
                self.input_layernorm = _Norm()
                self.post_attention_layernorm = _Norm()
                self.mlp = _Mlp()
                if has_dn:
                    self.linear_attn = _DeltaNet()

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(64, d)
                self.layers = nn.ModuleList([_Layer(False), _Layer(True)])
                self.norm = _Norm()
                self.lm_head = nn.Linear(d, 64, bias=False)
                self.config = type("Cfg", (), {"model_type": "qwen3_5_text", "hidden_size": d})()

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> object:
                x = self.embed(input_ids)
                for lyr in self.layers:
                    x = x + lyr.mlp(lyr.post_attention_layernorm(x))
                return type("Out", (), {"logits": self.lm_head(self.norm(x))})()

        class _Tok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                out: list[int] = []
                i = 0
                while i < len(text):
                    if text.startswith("</tool_response>", i):
                        out.append(61)
                        i += len("</tool_response>")
                    elif text.startswith('"purpose":', i):
                        out.append(62)
                        i += len('"purpose":')
                    else:
                        out.append(1 + (ord(text[i]) % 55))
                        i += 1
                return out

        m = _Model()
        # Make token 61 (`</tool_response>`) after `"purpose":` distinct at layer 0 pre-MLP:
        with torch.no_grad():
            m.embed.weight[61] = 0.0
            m.embed.weight[61, 0] = 6.0
        V_top = F.normalize(torch.randn(4, d), dim=-1)
        tensors = {"activations.0": torch.randn(64, d) * 0.2, "geometry.vocab_top_k_eigvecs": V_top}
        meta = {"compiler_weight_geometry": {"norm_weight": [0.0] * d, "named_token_unembeddings": {
            "Read": torch.randn(d).tolist(), "Result": torch.randn(d).tolist(), "Abstain": torch.randn(d).tolist()
        }}}
        entries, metrics = compile_toolobs_decay_scrub(
            meta, tensors, model=m, tokenizer=_Tok(), aux_layer=0, base_m=base_m, eff_scale=1.0
        )
        self.assertEqual(_count_recursive_hooks(m), 0)
        self.assertEqual(len(entries), 1)
        self.assertEqual(metrics["deltanet_layer"], 1)
        wd = torch.tensor(entries[0]["w_down"], dtype=torch.float32)[:, 0]
        # Verify orthogonality to `in_proj_b` and `V_top` (`ker(W_U_top) ∩ ker(in_proj_b)`):
        wb_leak = float((m.layers[1].linear_attn.in_proj_b.weight.detach().float() @ wd).abs().max().item())
        vtop_leak = float((V_top @ wd).abs().max().item())
        self.assertLess(wb_leak, 1e-4)
        self.assertLess(vtop_leak, 1e-4)

    def test_pair2_anti_write_unblending_clutch_protects_legitimate_writes(self) -> None:
        import torch.nn as nn
        from scripts.mech_interp.fisher_compiler import evaluate_slot_entries_on_rows
        from scripts.mech_interp.fisher_compiler.capture import compile_orient_unblending_clutches

        torch.manual_seed(99)
        d, base_m = 48, 32

        class _Mlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(d, base_m, bias=False)
                self.up_proj = nn.Linear(d, base_m, bias=False)
                self.down_proj = nn.Linear(base_m, d, bias=False)

        class _Norm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(d))
                self.eps = 1e-6

        class _Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.post_attention_layernorm = _Norm()
                self.mlp = _Mlp()

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_Layer(), _Layer()])
                self.norm = _Norm()
                self.config = type("Cfg", (), {"model_type": "qwen3_5_text", "hidden_size": d})()

        m = _Model()
        mlp = m.layers[1].mlp
        named = {}
        for idx, name in enumerate(("Probe", "Read", "Ask", "Write", "Result", "Abstain")):
            v = torch.zeros(d)
            v[idx] = 1.0
            named[name] = v.tolist()
        with torch.no_grad():
            mlp.gate_proj.weight.zero_()
            mlp.up_proj.weight.zero_()
            mlp.down_proj.weight.zero_()
            for col_c in (2, 5):  # Pair #1 Read-habit columns -> +Read (axis 1)
                mlp.gate_proj.weight[col_c, 8] = 2.5
                mlp.up_proj.weight[col_c, 8] = 1.5
                mlp.down_proj.weight[1, col_c] = 3.0
            for col_w in (11, 14):  # Pair #2 Write-confabulation columns -> +Write (axis 3)
                mlp.gate_proj.weight[col_w, 8] = 2.4
                mlp.up_proj.weight[col_w, 8] = 1.5
                mlp.down_proj.weight[3, col_w] = 3.0

        X_eff = torch.randn(32, d) * 0.12
        X_eff[:8, 8] = 3.0     # Threatened Abstain/Ask rows (`0..7`)
        X_eff[8:16, 9] = 3.0   # Read rows (`8..15`)
        X_eff[16:24, 10] = 3.0 # Legitimate Write rows (`16..23`, must stay strictly off!)
        X_eff[24:, 11] = 3.0   # Background rows (`24..31`)
        R_all = torch.randn(32, d) * 0.1
        R_all[:8, 1] = 1.2     # Threatened by Read
        R_all[:8, 3] = 1.2     # AND threatened by Write!

        meta = {
            "model_family": "Qwen/Qwen3.5-4B-Base",
            "compiler_weight_geometry": {"norm_weight": [0.0] * d, "named_token_unembeddings": named},
            "obligations": [
                {
                    "obligation_id": "R5_abstain_zero_rows",
                    "bank_name": "OrientTrunk",
                    "expected_mode": "Abstain",
                    "positive_prompt_indices": list(range(8)),
                    "negative_prompt_indices": list(range(8, 24)),
                    "background_prompt_indices": list(range(24, 32)),
                },
                {
                    "obligation_id": "R3a_read_after_pragma",
                    "bank_name": "OrientTrunk",
                    "expected_mode": "Read",
                    "positive_prompt_indices": list(range(8, 16)),
                    "negative_prompt_indices": list(range(8)),
                    "background_prompt_indices": list(range(24, 32)),
                },
                {
                    "obligation_id": "R8a_write_target_row",
                    "bank_name": "OrientTrunk",
                    "expected_mode": "Write",
                    "positive_prompt_indices": list(range(16, 24)),
                    "negative_prompt_indices": list(range(16)),
                    "background_prompt_indices": list(range(24, 32)),
                },
            ],
        }
        entries, metrics = compile_orient_unblending_clutches(
            meta, X_eff, R_all, X_eff[24:], None, [0] * 32, None,
            model=m, layer=1, base_m=base_m, slot_lo=base_m, max_slot_hi=base_m + 4, eff_scale=1.0,
        )
        self.assertEqual(len(entries), 2)
        self.assertEqual(set(metrics["write_clutch_columns"]), {11, 14})
        self.assertEqual(metrics["w_u_vectors_painted"], 0)
        wr_ev = evaluate_slot_entries_on_rows(X_eff[16:24], [entries[1]])
        self.assertLess(float(wr_ev["gate_max"]), -5.0)
        self.assertLess(float(wr_ev["bf16_write_l2_max"]), 0.02)


if __name__ == "__main__":
    unittest.main()
