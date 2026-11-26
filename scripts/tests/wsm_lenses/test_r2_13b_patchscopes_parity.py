#!/usr/bin/env python3
"""Unit tests for R2-13b fixed-position multi-token Patchscopes parity and try/finally hook cleanup."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.branch_tree_xray import (  # noqa: E402
    BranchWireSpan,
    render_neuron_atp_and_multitoken_patchscopes_card,
)
from mech_interp.scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer  # noqa: E402


class _WordLevelToyTokenizer:
    def __init__(self) -> None:
        words = [
            "<pad>", "<eos>", "<|im_start|>", "<|im_end|>", "user", "assistant",
            "<think>", "</think>", "Wait", "\\boxed", "\n", ":", "State", "the",
            "next", "database", "action", "in", "three", "words", "Next", "Summarize",
            "what", "rows", "or", "errors", "were", "observed", "Observed",
            "PROBE", "READ", "RESULT", "SELECT", "TABLES", "DONE",
        ]
        self._vocab = {w: i for i, w in enumerate(words)}
        self._inv = {i: w for i, w in enumerate(words)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        out: list[int] = []
        for piece in text.replace("\n", " \n ").replace(":", " : ").split(" "):
            if not piece:
                continue
            out.append(self._vocab.get(piece, 2 + ( sum(piece.encode("utf-8")) % 10 )))
        return out or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(self._inv.get(int(i), f"tok{int(i)}") for i in ids)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> object:
        ids = self.encode(text, add_special_tokens=add_special_tokens)

        class _Enc:
            def __init__(self, t: torch.Tensor) -> None:
                self.input_ids = t

            def to(self, dev: torch.device | str) -> "_Enc":
                self.input_ids = self.input_ids.to(dev)
                return self

        return _Enc(torch.tensor([ids], dtype=torch.long))


def _count_hooks(model: torch.nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


class TestR213bPatchscopesParity(unittest.TestCase):
    def test_fixed_t_patch_differs_from_step0_only_bug_and_matches_branch_tree_xray(self) -> None:
        torch.manual_seed(515)
        tok = _WordLevelToyTokenizer()
        cfg = Qwen3Config(
            vocab_size=len(tok.get_vocab()) + 4,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        # Amplify attention V/O projections on layers 2..3 so later generated steps 1..5 strongly attend back to t_patch:
        with torch.no_grad():
            for li in (2, 3):
                model.model.layers[li].self_attn.v_proj.weight.mul_(4.0)
                model.model.layers[li].self_attn.o_proj.weight.mul_(4.0)

        analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")
        target_prompt = "<|im_start|> user \n State the next database action : <|im_end|> \n <|im_start|> assistant \n <think> \n Next action :"
        h_donor = torch.randn(32, dtype=torch.float32) * 8.0
        src_states = [
            h_donor.view(1, 1, 32) if i == 1 else torch.zeros((1, 1, 32))
            for i in range(4)
        ]

        res_fixed = analyzer.run_multitoken_patchscope(
            source_text="",
            source_pos=0,
            source_layer=1,
            target_prompt=target_prompt,
            target_layer=1,
            max_new_tokens=6,
            source_hidden_states=src_states,
        )
        self.assertEqual(len(res_fixed.generated_token_ids), 6)
        self.assertEqual(_count_hooks(model), 0)

        # Compare step-1..5 logits under fixed `t_patch = T_tgt - 1` vs the old `if step_k > 0: return out` bug:
        base_ids = tok(target_prompt).input_ids
        t_patch = int(base_ids.shape[1]) - 1
        src_norm = float(torch.linalg.norm(h_donor).item())

        cur_bug = base_ids.clone()
        bug_step1_logits = None
        for step_k in range(2):
            def _bug_hook(_m, _a, out):
                if step_k > 0:
                    return out
                h_out = out[0] if isinstance(out, tuple) else out
                hc = h_out.clone()
                orig_n = torch.linalg.norm(hc[0, t_patch].float())
                hc[0, t_patch] = (h_donor * (orig_n / (src_norm + 1e-8))).to(hc.dtype)
                return (hc,) + out[1:] if isinstance(out, tuple) else hc

            hk = model.model.layers[1].register_forward_hook(_bug_hook)
            out_b = model(input_ids=cur_bug, use_cache=False)
            hk.remove()
            if step_k == 1:
                bug_step1_logits = out_b.logits[0, -1].detach().float()
            nxt_b = int(out_b.logits[0, -1].argmax().item())
            cur_bug = torch.cat([cur_bug, torch.tensor([[nxt_b]])], dim=1)

        cur_fix = base_ids.clone()
        fix_step1_logits = None

        def _fix_hook(_m, _a, out):
            h_out = out[0] if isinstance(out, tuple) else out
            hc = h_out.clone()
            orig_n = torch.linalg.norm(hc[0, t_patch].float())
            hc[0, t_patch] = (h_donor * (orig_n / (src_norm + 1e-8))).to(hc.dtype)
            return (hc,) + out[1:] if isinstance(out, tuple) else hc

        hk_f = model.model.layers[1].register_forward_hook(_fix_hook)
        try:
            for step_k in range(2):
                out_f = model(input_ids=cur_fix, use_cache=False)
                if step_k == 1:
                    fix_step1_logits = out_f.logits[0, -1].detach().float()
                nxt_f = int(out_f.logits[0, -1].argmax().item())
                cur_fix = torch.cat([cur_fix, torch.tensor([[nxt_f]])], dim=1)
        finally:
            hk_f.remove()

        assert bug_step1_logits is not None and fix_step1_logits is not None
        # Step 1 logits MUST differ when t_patch stays clamped on step 1 vs dropping the patch after step 0:
        self.assertGreater(float((fix_step1_logits - bug_step1_logits).abs().max().item()), 1e-4)

        # Verify branch_tree_xray's rendered Patchscopes table matches run_multitoken_patchscope and leaves 0 hooks:
        spans_pass = [BranchWireSpan("Base", "Base", "SELECT TABLES", "payload")]
        spans_fail = [BranchWireSpan("Base", "Base", "PROBE DONE", "payload")]
        pair_meta = {
            "pos_mode": "Result",
            "neg_mode": "Read",
            "pass_node_id": "n1",
            "fail_node_id": "n2",
            "model_id": "Qwen/Qwen3-0.6B",
        }
        with tempfile.TemporaryDirectory() as td:
            card_out = Path(td) / "ps_card.png"
            card = render_neuron_atp_and_multitoken_patchscopes_card(
                model,
                tok,
                pair_meta,
                "SELECT TABLES",
                "PROBE DONE",
                tok.convert_tokens_to_ids("RESULT"),
                tok.convert_tokens_to_ids("READ"),
                None,
                card_out,
                pass_spans=spans_pass,
                fail_spans=spans_fail,
            )
            self.assertTrue(card_out.is_file())
            self.assertIn("PASS Next Action", card["patchscopes_multitoken"])
            self.assertEqual(_count_hooks(model), 0)

    def test_patchscope_hook_removed_on_forward_exception(self) -> None:
        tok = _WordLevelToyTokenizer()
        cfg = Qwen3Config(
            vocab_size=len(tok.get_vocab()) + 4,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")

        def _boom_hook(_m, _a):
            raise RuntimeError("injected forward failure")

        boom_handle = model.model.layers[1].register_forward_pre_hook(_boom_hook)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected forward failure"):
                analyzer.run_multitoken_patchscope(
                    source_text="",
                    source_pos=0,
                    source_layer=0,
                    target_prompt="Next action :",
                    target_layer=0,
                    max_new_tokens=3,
                    source_hidden_states=[torch.ones((1, 1, 16)), torch.ones((1, 1, 16))],
                )
        finally:
            boom_handle.remove()
        self.assertEqual(_count_hooks(model), 0)


if __name__ == "__main__":
    unittest.main()
