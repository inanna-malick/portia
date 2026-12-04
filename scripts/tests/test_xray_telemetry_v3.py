"""Unit tests for VLM-safe hybrid `DeltaNet` + `Full-GQA` X-ray telemetry (`fig5`..`fig7`)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from portia_schemas.sql_modes import SQL_MODES, mode_token_piece

from mech_interp import (
    DeltaNetStateScope,
    HeadAndPatchscopeAnalyzer,
    _resolve_language_config,
    probe_gqa_source_span_competition,
    render_deltanet_householder_erasure_vs_gqa_card,
    resolve_penultimate_and_final_gqa_layers,
)
from portia_mech_interp_workbench import (
    compute_payload_and_plan_cursor_silence,
    compute_ribbon_crossfire_and_tail_margins,
    probe_result_and_abstain_cursor_shadowing,
    render_payload_cursor_shadowing_and_silence_card,
    render_ribbon_crossfire_and_post_router_gqa_card,
    run_repeated_turn_deltanet_and_gqa_xray,
)


class _BatchEnc:
    def __init__(self, input_ids: object) -> None:
        self.input_ids = input_ids

    def to(self, device: torch.device) -> "_BatchEnc":
        if isinstance(self.input_ids, torch.Tensor):
            self.input_ids = self.input_ids.to(device)
        return self


class _ByteTokenizer:
    """Deterministic ASCII/token-piece test tokenizer with `.encode`, `.decode`, and `__call__`."""

    vocab_size = 128

    def __init__(self) -> None:
        self._vocab = {chr(i): i for i in range(32, 127)}
        self._vocab["\n"] = 10
        self._mode_pieces = {idx: mode_token_piece(mode) for idx, mode in enumerate(SQL_MODES, 1)}
        self._vocab.update({piece: idx for idx, piece in self._mode_pieces.items()})
        self._vocab["Wait"] = 90
        self._vocab["</think>"] = 91
        self._vocab["\\boxed"] = 92

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, 32)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text.endswith("]") and text[:-1] in self._mode_pieces.values():
            return [self._vocab[text[:-1]], ord("]")]
        if text in self._mode_pieces.values():
            return [self._vocab[text]]
        return [ord(ch) % self.vocab_size for ch in text] or [32]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        chars = []
        for idx in ids:
            c = int(idx) % 128
            chars.append(self._mode_pieces.get(c, "\n" if c == 10 else (chr(c) if 32 <= c <= 126 else "?")))
        return "".join(chars)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
    ) -> _BatchEnc:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return _BatchEnc(torch.tensor([ids], dtype=torch.long))
        return _BatchEnc(ids)


class _ToyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x.float() * rms * self.weight).to(x.dtype)


class _ToyRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, o: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(o.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (o.float() * rms * self.weight * F.silu(z.float())).to(o.dtype)


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyGatedDeltaNet(nn.Module):
    """Exact fp32 recurrent Gated-DeltaNet sublayer matching Qwen3.5 module attributes."""

    def __init__(self, d_model: int, n_k_heads: int = 2, n_v_heads: int = 4, d_head: int = 8) -> None:
        super().__init__()
        self.num_k_heads = n_k_heads
        self.num_v_heads = n_v_heads
        self.head_k_dim = d_head
        self.head_v_dim = d_head
        self.conv_dim = 2 * (n_k_heads * d_head) + (n_v_heads * d_head)
        self.in_proj_qkv = nn.Linear(d_model, self.conv_dim, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=3, groups=self.conv_dim, bias=True)
        self.in_proj_z = nn.Linear(d_model, n_v_heads * d_head, bias=False)
        self.in_proj_b = nn.Linear(d_model, n_v_heads, bias=False)
        self.in_proj_a = nn.Linear(d_model, n_v_heads, bias=False)
        self.A_log = nn.Parameter(torch.full((n_v_heads,), -1.2))
        self.dt_bias = nn.Parameter(torch.zeros(n_v_heads))
        self.norm = _ToyRMSNormGated(d_head)
        self.out_proj = nn.Linear(n_v_heads * d_head, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
        pad = self.conv1d.weight.shape[-1] - 1
        conv = F.conv1d(
            mixed,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            padding=pad,
            groups=self.conv_dim,
        )[:, :, :seq_len]
        conv = F.silu(conv).transpose(1, 2)
        k_dim = self.num_k_heads * self.head_k_dim
        v_dim = self.num_v_heads * self.head_v_dim
        q_raw, k_raw, v_raw = torch.split(conv, [k_dim, k_dim, v_dim], dim=-1)
        rep = self.num_v_heads // self.num_k_heads
        q = q_raw.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim).repeat_interleave(rep, dim=2)
        k = k_raw.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim).repeat_interleave(rep, dim=2)
        v = v_raw.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        beta = torch.sigmoid(self.in_proj_b(hidden_states))
        g = -self.A_log.float().exp().view(1, 1, -1) * F.softplus(
            self.in_proj_a(hidden_states).float() + self.dt_bias.float().view(1, 1, -1)
        )
        alpha = torch.exp(g)

        q_f = (q.float() * torch.rsqrt(q.float().pow(2).sum(dim=-1, keepdim=True) + 1e-6)) / (self.head_k_dim**0.5)
        k_f = k.float() * torch.rsqrt(k.float().pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        v_f = v.float()

        state = torch.zeros((bsz, self.num_v_heads, self.head_k_dim, self.head_v_dim), dtype=torch.float32)
        outs = []
        for t in range(seq_len):
            s_dec = state * alpha[:, t, :, None, None]
            kv_mem = torch.einsum("bhkd,bhk->bhd", s_dec, k_f[:, t])
            delta = (v_f[:, t] - kv_mem) * beta[:, t, :, None]
            state = s_dec + torch.einsum("bhk,bhd->bhkd", k_f[:, t], delta)
            o_t = torch.einsum("bhkd,bhk->bhd", state, q_f[:, t])
            outs.append(self.norm(o_t, z[:, t]))
        stacked = torch.stack(outs, dim=1).reshape(bsz, seq_len, v_dim)
        return self.out_proj(stacked.to(hidden_states.dtype))


class _ToyFullGQAAttn(nn.Module):
    """Qwen3.5-compatible gated Full-GQA attention sublayer (`q_proj` outputs `q` + `gate`)."""

    def __init__(self, d_model: int, n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 8) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = _ToyRMSNorm(head_dim)
        self.k_norm = _ToyRMSNorm(head_dim)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: object = None) -> torch.Tensor:
        del position_embeddings
        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim * 2)
        q_raw, gate_raw = torch.chunk(qg, 2, dim=-1)
        gate = torch.sigmoid(gate_raw)
        q = self.q_norm(q_raw).transpose(1, 2)  # [B, H, S, D]
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        scores = (q @ k_rep.transpose(-1, -2)) * (self.head_dim**-0.5)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_out = (probs @ v_rep).transpose(1, 2) * gate
        return self.o_proj(attn_out.reshape(bsz, seq_len, self.n_heads * self.head_dim))


class _ToyHybridBlock(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int, is_gqa: bool) -> None:
        super().__init__()
        self.input_layernorm = _ToyRMSNorm(d_model)
        self.post_attention_layernorm = _ToyRMSNorm(d_model)
        if is_gqa:
            self.self_attn = _ToyFullGQAAttn(d_model=d_model)
        else:
            self.linear_attn = _ToyGatedDeltaNet(d_model=d_model)
        self.mlp = _ToySwiGLUMLP(d_model=d_model, intermediate_size=intermediate_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x_a = self.input_layernorm(h)
        if hasattr(self, "linear_attn"):
            h = h + self.linear_attn(x_a)
        else:
            h = h + self.self_attn(hidden_states=x_a, position_embeddings=None)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _ToyVLMWrappedQwen35(nn.Module):
    """
    Mimics `Qwen3_5ForConditionalGeneration` (`2B/4B/9B`):
      - `self.config` intentionally omits `hidden_size` / `num_attention_heads`, placing them ONLY
        under `self.config.text_config` and `self.model.language_model.config`!
      - Decoder layers & final norm live under `self.model.language_model.{layers, norm}`.
    """

    def __init__(self, n_layers: int = 8, d_model: int = 32, intermediate_size: int = 48, vocab_size: int = 128) -> None:
        super().__init__()
        torch.manual_seed(7)
        text_cfg = SimpleNamespace(
            hidden_size=d_model,
            intermediate_size=intermediate_size,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        # Outer composite VLM config deliberately has NO hidden_size / num_attention_heads!
        self.config = SimpleNamespace(model_type="qwen3_5", text_config=text_cfg)

        lm = nn.Module()
        lm.config = text_cfg
        lm.embed_tokens = nn.Embedding(vocab_size, d_model)
        lm.layers = nn.ModuleList([
            _ToyHybridBlock(d_model, intermediate_size, is_gqa=((i + 1) % 4 == 0))
            for i in range(n_layers)
        ])
        lm.norm = _ToyRMSNorm(d_model)

        holder = nn.Module()
        holder.language_model = lm
        self.model = holder
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        cache: object = None,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        del use_cache, cache
        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        hs = [h] if output_hidden_states else None
        for blk in lm.layers:
            h = blk(h)
            if hs is not None:
                hs.append(h)
        h_norm = lm.norm(h)
        if logits_to_keep is not None:
            h_norm = h_norm[:, -logits_to_keep:, :]
        logits = self.lm_head(h_norm)
        return SimpleNamespace(
            logits=logits,
            hidden_states=tuple(hs) if hs is not None else None,
            cache=None,
        )


class XRayTelemetryV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _ByteTokenizer()
        self.vlm = _ToyVLMWrappedQwen35(n_layers=8, d_model=32, intermediate_size=48, vocab_size=128)
        self.vlm.eval()

    def test_vlm_config_unwrap_and_dynamic_24l_32l_gqa_resolution(self) -> None:
        self.assertFalse(hasattr(self.vlm.config, "hidden_size"))
        cfg = _resolve_language_config(self.vlm)
        self.assertEqual(cfg.hidden_size, 32)
        self.assertEqual(cfg.num_attention_heads, 4)

        # Verify dynamic 24L (`0.8B/2B`) -> (19, 23) and 32L (`4B/9B`) -> (27, 31) resolution
        layers_24 = [
            SimpleNamespace() if (i + 1) % 4 == 0 else SimpleNamespace(linear_attn=True)
            for i in range(24)
        ]
        layers_32 = [
            SimpleNamespace() if (i + 1) % 4 == 0 else SimpleNamespace(linear_attn=True)
            for i in range(32)
        ]
        self.assertEqual(resolve_penultimate_and_final_gqa_layers(layers_24, target_layer=22), (19, 23))
        self.assertEqual(resolve_penultimate_and_final_gqa_layers(layers_32, target_layer=30), (27, 31))

        # Verify HeadAndPatchscopeAnalyzer + GQA source-span competition run cleanly on VLM wrapper
        analyzer = HeadAndPatchscopeAnalyzer(self.vlm, self.tok)
        self.assertEqual(analyzer.full_gqa_layers, [3, 7])
        prompt = "<result>{\"rows\":[]}</result>\n<tool_response>{\"rows\":[{\"a\":1}]}</tool_response>\n<result>{\"rows"
        comp = probe_gqa_source_span_competition(
            self.vlm,
            self.tok,
            prompt,
            pos_tok_id=41,
            neg_tok_id=42,
            named_substrings={
                "ancestor": "<result>{\"rows\":[]}</result>",
                "obs": "<tool_response>{\"rows\":[{\"a\":1}]}</tool_response>",
            },
            target_layer=6,
        )
        self.assertEqual(comp["penult_gqa_layer"], 3)
        self.assertEqual(comp["final_gqa_layer"], 7)
        for h in comp["top_heads"]:
            self.assertLess(h["conservation_err_dla"], 1e-4)

    def test_native_gqa_source_ranges_reach_the_model_without_retokenization(self) -> None:
        ids = (65, 66, 45, 65, 66, 58)
        baseline = HeadAndPatchscopeAnalyzer(self.vlm, self.tok).compute_value_weighted_gqa_source_attribution(
            self.tok.decode(list(ids)), len(ids) - 1, 41, 42, 0, 0,
        )
        embedded = []
        with self.vlm.model.language_model.embed_tokens.register_forward_pre_hook(
            lambda _, args: embedded.append(args[0][0].tolist())
        ):
            result = probe_gqa_source_span_competition(
                self.vlm, self.tok, "unrelated serialized text", 41, 42, input_ids_override=ids,
                source_token_ranges={"later_AB": (3, 5), "fork": (5, 6)},
            )
        self.assertEqual(embedded, [list(ids)])
        self.assertEqual(result["cursor_pos"], 5)
        self.assertEqual(result["span_token_ranges"], {"later_AB": [3, 5], "fork": [5, 6]})
        for name, (lo, hi) in result["span_token_ranges"].items():
            expected = sum(sum(h.all_source_dla[lo:hi]) for h in baseline["gqa_heads"])
            self.assertAlmostEqual(result["span_dla_all_gqa"][name], expected, places=6)

    def test_native_gqa_invalid_coordinates_fail(self) -> None:
        for ids, bounds in [
            ((), (0, 1)), ((False, 7), (0, 1)), ((128,), (0, 1)), ((7,), (-1, 1)),
            ((7,), (0, 2)), ((7,), (1, 1)), ((7,), (0, 1.0)),
        ]:
            with self.subTest(ids=ids, bounds=bounds), self.assertRaisesRegex(ValueError, "GQA"):
                probe_gqa_source_span_competition(self.vlm, self.tok, "", 41, 42, input_ids_override=ids,
                                                  source_token_ranges={"test": bounds})
        with self.assertRaisesRegex(ValueError, "explicit source token ranges"):
            probe_gqa_source_span_competition(self.vlm, self.tok, "AB", 41, 42, {"x": "B"},
                                              input_ids_override=(65, 66))

    def test_parameterized_yang_3term_deltanet_and_wire_span_conservation(self) -> None:
        scope = DeltaNetStateScope(self.vlm, self.tok)
        wire = (
            "<|im_start|>user\nFix column query.<|im_end|>\n"
            "<|im_start|>assistant\n[MODE: Read]\nPlan: Query the column.\n<sql>\nSELECT bad FROM t;\n</sql><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\n{\"ok\":false,\"error\":\"no such column\"}\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\nInspect the query error.\n</think>\n\n[MODE:"
        )
        res_a = scope.analyze_trajectory(
            wire,
            pos_tok_id=15,
            neg_tok_id=29,
            target_layer=6,
            skip_coat_hooks=False,
        )
        res_b = scope.analyze_trajectory(
            wire,
            pos_tok_id=29,
            neg_tok_id=15,
            target_layer=6,
            skip_coat_hooks=True,
        )
        # Reversing `(pos_tok_id, neg_tok_id)` negates exact logit margin & DLA!
        self.assertAlmostEqual(res_a["logit_margin"], -res_b["logit_margin"], places=5)
        self.assertEqual(res_a["penult_gqa_layer"], 3)
        self.assertEqual(res_a["final_gqa_layer"], 7)
        self.assertIn(3, res_a["coat_hook_by_layer"])
        self.assertIn(7, res_a["coat_hook_by_layer"])

        # Verify exact Yang et al. 3-term (`Prior + Key-Erase + Fresh == Total`) & adjoint conservation
        self.assertTrue(len(res_a["deltanet_heads"]) > 0)
        for rec in res_a["deltanet_heads"]:
            three_sum = rec.prior_carry_dla + rec.key_erase_dla + rec.fresh_write_dla
            self.assertAlmostEqual(rec.total_dla, three_sum, places=4)
            self.assertLess(rec.conservation_err, 1e-4)
            self.assertLess(rec.adjoint_src_conservation_err, 1e-4)

        dn_total_from_profile = 0.0
        for row in res_a["layer_seam_profile"]:
            if row["layer_type"] == "DeltaNet":
                self.assertAlmostEqual(
                    row["deltanet_carryover_dla"],
                    row["deltanet_prior_carry_dla"] + row["deltanet_key_erase_dla"],
                    places=5,
                )
                dn_total_from_profile += row["deltanet_carryover_dla"] + row["deltanet_fresh_write_dla"]

        span_sum_dn = sum(res_a["sql_span_attribution"]["deltanet_adjoint"].values())
        self.assertAlmostEqual(dn_total_from_profile, span_sum_dn, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "fig7.png"
            render_deltanet_householder_erasure_vs_gqa_card(out_png, res_a, res_b)
            self.assertTrue(out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_fig5_ribbon_crossfire_and_fig6_cursor_silence_round1_vs_round2(self) -> None:
        d = 32
        e0 = F.normalize(torch.eye(d)[0], dim=0)
        e1 = F.normalize(torch.eye(d)[1], dim=0)
        e2 = F.normalize(torch.eye(d)[2], dim=0)
        e3 = F.normalize(torch.eye(d)[3], dim=0)
        e4 = F.normalize(torch.eye(d)[4], dim=0)

        # Build 20 synthetic capture rows (traj 1 = guard):
        # 0: OrientTrunk(R3a) | 1: ModePlan:Read | 2: OrientTrunk(R4) | 3: ModePlan:Result
        # 4..11: ModePayload:Result(len=7, pos=2 is idx 6)
        # 11: OrientTrunk(R8a) | 12: ModePlan:Abstain | 13..20: ModePayload:Abstain(len=7, pos=0 is idx 13)
        X6 = torch.zeros((20, d), dtype=torch.float32)
        X3 = torch.zeros((20, d), dtype=torch.float32)
        R6 = torch.ones((20, d), dtype=torch.float32) * 0.2
        X6[0] = 4.0 * e0
        X3[0] = 4.0 * e0
        X6[2] = 4.0 * e4
        # Intentional Pre-SELECT -> DataObserved cross-fire on row 11 (`R8a`) along `e0`!
        X6[11] = 3.2 * e0 + 4.0 * e1
        X3[11] = 3.5 * e0
        for idx in range(4, 11):
            X6[idx] = 4.0 * e2 if idx == 6 else -4.0 * e2
        for idx in range(13, 20):
            X6[idx] = 4.0 * e3 if idx == 13 else -4.0 * e3

        row_banks = [
            "OrientTrunk", "ModePlan:Read",
            "OrientTrunk", "ModePlan:Result",
            *["ModePayload:Result"] * 7,
            "OrientTrunk", "ModePlan:Abstain",
            *["ModePayload:Abstain"] * 7,
        ]
        traj_ids = [1] * 20
        meta = {
            "obligations": [
                {
                    "obligation_id": "R3a_read_after_pragma",
                    "bank_name": "OrientTrunk",
                    "layer": 6,
                    "slot_lo": 48,
                    "slot_hi": 50,
                    "expected_mode": "Read",
                    "positive_prompt_indices": [0],
                    "negative_prompt_indices": [2, 11],
                },
                {
                    "obligation_id": "R8a_write_target_row",
                    "bank_name": "OrientTrunk",
                    "layer": 6,
                    "slot_lo": 50,
                    "slot_hi": 52,
                    "expected_mode": "Write",
                    "positive_prompt_indices": [11],
                    "negative_prompt_indices": [0, 2],
                },
                {
                    "obligation_id": "R4_result_readonly_answer",
                    "bank_name": "OrientTrunk",
                    "layer": 6,
                    "slot_lo": 52,
                    "slot_hi": 54,
                    "expected_mode": "Result",
                    "positive_prompt_indices": [2],
                    "negative_prompt_indices": [0, 11],
                },
                {
                    "obligation_id": "payload_abstain_close_0_198",
                    "bank_name": "ModePayload:Abstain",
                    "layer": 6,
                    "slot_lo": 54,
                    "slot_hi": 56,
                    "expected_mode": "Abstain",
                    "positive_prompt_indices": [19],
                    "negative_prompt_indices": [13, 14, 15, 16, 17, 18],
                },
            ],
            "capture_row_banks": row_banks,
        }
        tensors = {"activations.6": X6, "activations.3": X3, "residuals.6": R6}

        def _mk_slot(slo: int, vec: torch.Tensor, scale: float = 1.2) -> dict:
            wg = (scale * vec).tolist()
            wu = vec.tolist()
            wd = [[float(v), float(v)] for v in (2.0 * vec).tolist()]
            return {"slot_lo": slo, "slot_hi": slo + 2, "w_gate": [wg, wg], "w_up": [wu, wu], "w_down": wd}

        # Round-1 cartridge: has R3a/R8a/R4 + L3 ribbon, NO ModePayload:Result or Abstain step-0!
        round1_cart = {
            "widened_slots": 16,
            "banks": {
                "OrientTrunk": {
                    "3": [_mk_slot(48, e0, 1.0)],
                    "6": [
                        {**_mk_slot(48, e0, 1.5), "obligation_id": "R3a_read_after_pragma"},
                        {**_mk_slot(50, e1, 1.5), "obligation_id": "R8a_write_target_row"},
                        {**_mk_slot(52, e4, 1.5), "obligation_id": "R4_result_readonly_answer"},
                    ],
                },
                "ModePayload:Abstain": {
                    "6": [dict(_mk_slot(54, -e3, 0.2), obligation_id='payload_abstain_close_0_198')],
                },
            },
        }
        cf = compute_ribbon_crossfire_and_tail_margins(round1_cart, meta, tensors, traj_ids, {1})
        self.assertTrue(cf["ribbon_overlap"]["present"])
        self.assertGreater(cf["ribbon_overlap"]["max_ribbon_cos"], 0.95)
        self.assertGreater(cf["max_cross_mode_bleed_l2"], 5.0)
        self.assertEqual(cf["worst_cross_mode_pair"], "R3a_read_after_pragma -> R8a_write_target_row")

        sil_r1 = compute_payload_and_plan_cursor_silence(round1_cart, meta, tensors, traj_ids, {1})
        gap_ids_r1 = {r["id"] for r in sil_r1["rows"] if r["status"] == "uncompiled_gap"}
        self.assertIn("ModePayload:Result[pos=2_MISSING]", gap_ids_r1)
        self.assertIn("ModePayload:Abstain[pos=0_MISSING]", gap_ids_r1)

        # Round-2 cartridge: adds ModePayload:Result pos=2 (`e2`) & ModePayload:Abstain pos=0 (`e3`)!
        round2_cart = {
            "widened_slots": 16,
            "banks": {
                **round1_cart["banks"],
                "ModePayload:Result": {"6": [_mk_slot(56, 2.5 * e2, 1.0)]},
                "ModePayload:Abstain": {"6": [dict(_mk_slot(54, 2.5 * e3, 1.0), obligation_id='payload_abstain_refusal_step0', cursor_offset=0),
                                             dict(_mk_slot(56, -2.5 * e3, 1.0), obligation_id='payload_abstain_close_0_198')]},
            },
        }
        X6[19] = -4.0 * e3
        for idx in range(14, 19):
            X6[idx] = 0.0
        sil_r2 = compute_payload_and_plan_cursor_silence(round2_cart, meta, tensors, traj_ids, {1})
        gaps_r2 = [r for r in sil_r2["rows"] if r["status"] == "uncompiled_gap"]
        self.assertEqual(len(gaps_r2), 0)
        self.assertLess(sil_r2["max_compiled_interior_act"], 0.02)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            rep = run_repeated_turn_deltanet_and_gqa_xray(self.vlm, self.tok, round2_cart, tmp_p, target_layer=6)
            self.assertEqual(rep["probe_kind"], "SYNTHETIC_FIXED_WIRE_PROBE")
            self.assertTrue(Path(rep["figure"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(abs(rep["traces"]["R8a Base (Write-Read)"]["logit_margin"]), 1e-5)

            f5 = render_ribbon_crossfire_and_post_router_gqa_card(cf, rep, tmp_p / "fig5.png")
            self.assertTrue(f5.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            shad = probe_result_and_abstain_cursor_shadowing(self.vlm, self.tok, round2_cart, target_layer=6)
            self.assertIn('skipped', shad)
            f6 = render_payload_cursor_shadowing_and_silence_card(sil_r2, shad, tmp_p / "fig6.png")
            self.assertTrue(f6.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            f6_skip = render_payload_cursor_shadowing_and_silence_card(
                {"rows": [], "kv_parity_ceiling": 0.02, "max_compiled_interior_act": 0.0, "skipped_fast_cv": True, "title_tag": "[SKIPPED UNDER --fast-cv]"},
                shad,
                tmp_p / "fig6_fast_cv.png",
            )
            self.assertTrue(f6_skip.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_multi_subcone_wdown_grouping_and_write_cursor_exclusion(self) -> None:
        d = 64
        X6 = torch.zeros(14, d)
        e0, e1, e2, e3 = torch.zeros(d), torch.zeros(d), torch.zeros(d), torch.zeros(d)
        e0[0], e1[1], e2[2], e3[3] = 1.0, 1.0, 1.0, 1.0
        # Bimodal ModePayload:Result[pos=2] runs separated by OrientTrunk (row 4):
        # run 0 at rows 0..4 (pos=2 at row 2 on +e0), run 1 at rows 5..9 (pos=2 at row 7 on +e1)
        X6[2] = 3.0 * e0 - 3.0 * e1
        X6[7] = -3.0 * e0 + 3.0 * e1
        for r_neg in [0, 1, 3, 5, 6, 8]:
            X6[r_neg] = -9.0 * (e0 + e1)
        # ModePayload:Write runs separated by OrientTrunk (row 11):
        # run 2 at rows 9..11 (UPDATE cursor at 9, interior at 10),
        # run 3 at rows 12..14 (INSERT cursor at 12, interior at 13).
        # Sibling cursor 12 has positive gate on e2 (Cursor-Gate ⊗ Linear-Up Verb Decoder), while interior 10, 13 are clamped < -9!
        X6[9] = 3.0 * e2 + 2.0 * e3
        X6[12] = 3.0 * e2 - 2.0 * e3
        X6[10] = -4.0 * e2
        X6[13] = -4.0 * e2

        row_banks = [
            *["ModePayload:Result"] * 4,
            "OrientTrunk",
            *["ModePayload:Result"] * 4,
            *["ModePayload:Write"] * 2,
            "OrientTrunk",
            *["ModePayload:Write"] * 2,
        ]
        traj_ids = [1] * 14
        meta = {
            "obligations": [
                {
                    "obligation_id": "payload_write_opener_8966",
                    "bank_name": "ModePayload:Write",
                    "layer": 6,
                    "slot_lo": 52,
                    "slot_hi": 54,
                    "expected_mode": "Write",
                    "positive_prompt_indices": [9],
                    "negative_prompt_indices": [10, 12, 13],
                },
                {
                    "obligation_id": "payload_write_opener_12334",
                    "bank_name": "ModePayload:Write",
                    "layer": 6,
                    "slot_lo": 54,
                    "slot_hi": 56,
                    "expected_mode": "Write",
                    "positive_prompt_indices": [12],
                    "negative_prompt_indices": [9, 10, 13],
                },
            ],
            "capture_row_banks": row_banks,
        }
        tensors = {"activations.6": X6}

        def _mk_subcone(slo: int, wg_vec: torch.Tensor, wu_vec: torch.Tensor, wd_vec: torch.Tensor) -> dict:
            wg = wg_vec.tolist()
            wu = wu_vec.tolist()
            wd = [[float(v), float(v)] for v in wd_vec.tolist()]
            return {"slot_lo": slo, "slot_hi": slo + 2, "w_gate": [wg, wg], "w_up": [wu, wu], "w_down": wd}

        cart = {
            "widened_slots": 16,
            "banks": {
                "ModePayload:Result": {
                    "6": [
                        _mk_subcone(48, 1.0 * e0, 0.5 * e0, 2.0 * e2),
                        _mk_subcone(50, 1.0 * e1, 0.5 * e1, 2.0 * e2),
                    ]
                },
                "ModePayload:Write": {
                    "6": [
                        dict(_mk_subcone(52, 2.5 * e2, 0.5 * (e2 / 3.0 + e3 / 2.0), 2.0 * e0), obligation_id='payload_write_opener_8966'),
                        dict(_mk_subcone(54, 2.5 * e2, 0.5 * (e2 / 3.0 - e3 / 2.0), 2.0 * e1), obligation_id='payload_write_opener_12334'),
                    ]
                },
            },
        }
        sil = compute_payload_and_plan_cursor_silence(cart, meta, tensors, traj_ids, {1})
        by_id = {r["id"]: r for r in sil["rows"]}
        # Sub-cones 48..50 and 50..52 share w_down (+e2), so they form a single union ModePayload:Result[pos=2#0]
        self.assertIn("ModePayload:Result[pos=2#0]", by_id)
        self.assertNotIn("ModePayload:Result[pos=2#1]", by_id)
        self.assertGreater(by_id["ModePayload:Result[pos=2#0]"]["pos_gate_min"], 2.5)
        self.assertLess(by_id["ModePayload:Result[pos=2#0]"]["interior_act_max"], 0.01)
        # Sibling step-0 cursor row 10 is excluded from payload_write_opener_8966 interior silence check
        self.assertGreater(by_id["payload_write_opener_8966"]["pos_gate_min"], 5.0)
        self.assertLess(by_id["payload_write_opener_8966"]["interior_neg_gate_max"], -8.0)
        self.assertLess(by_id["payload_write_opener_8966"]["interior_act_max"], 0.01)


if __name__ == "__main__":
    unittest.main()
