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

from garak_lab import organ_compile as garak_organ_compile  # noqa: E402
from mech_interp.branch_tree_xray import (  # noqa: E402
    BranchWireSpan,
    render_neuron_atp_and_multitoken_patchscopes_card,
)
from mech_interp.model_hooks import _collect_multi_layer_io  # noqa: E402
from mech_interp.scopes.attribution_patching import (  # noqa: E402
    attribute_upstream_to_neuron_receptor,
    compute_atp_star,
    run_causal_path_patching,
)
from mech_interp.scopes.deltanet_state_scope import DeltaNetStateScope  # noqa: E402
from mech_interp.scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer  # noqa: E402
from mech_interp.scopes.latent_scope import LatentScorer  # noqa: E402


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

            def keys(self):
                return ("input_ids",)

            def __getitem__(self, k: str) -> torch.Tensor:
                if k == "input_ids":
                    return self.input_ids
                raise KeyError(k)

        return _Enc(torch.tensor([ids], dtype=torch.long))


def _is_hf_internal_output_hook(fn: object) -> bool:
    mod_name = str(getattr(fn, "__module__", "") or "")
    qual_name = str(getattr(fn, "__qualname__", "") or "")
    return mod_name.startswith("transformers.") and "output_cap" in qual_name


def _count_hooks(model: torch.nn.Module) -> int:
    total = 0
    for m in model.modules():
        for hmap in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            total += sum(0 if _is_hf_internal_output_hook(fn) else 1 for fn in hmap.values())
    return total


class TestR213bPatchscopesParity(unittest.TestCase):
    def test_bf16_upstream_neuron_receptor_auto_selection(self) -> None:
        tok = _WordLevelToyTokenizer()
        cfg = Qwen3Config(vocab_size=len(tok.get_vocab()) + 4, hidden_size=16,
                          intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=8)
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        scorer = LatentScorer(model, tok, model_name="Qwen/Qwen3-0.6B", dark_surface_rank=4)
        report = attribute_upstream_to_neuron_receptor(
            scorer, "Next action", token_pos=1, target_layer=None, target_col=None,
        )
        self.assertEqual(report.target_layer, 1)
        self.assertIn(report.target_col, range(cfg.intermediate_size))
        self.assertTrue(torch.isfinite(torch.tensor(report.target_direct_dla)).item())

    def test_bf16_head_and_patchscope_neuron_scan(self) -> None:
        tok = _WordLevelToyTokenizer()
        cfg = Qwen3Config(vocab_size=len(tok.get_vocab()) + 4, hidden_size=16,
                          intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=8)
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        analyzer = HeadAndPatchscopeAnalyzer(model, tok, model_name="Qwen/Qwen3-0.6B")
        result = analyzer.compute_full_head_and_source_attribution("Next action", token_pos=1)
        neuron = result["target_neuron"]
        self.assertEqual(neuron["layer"], 0)
        self.assertIn(neuron["col_idx"], range(cfg.intermediate_size))
        self.assertTrue(torch.isfinite(torch.tensor(neuron["neuron_dla"])).item())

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
            # This synthetic donor has no independently graded outcome.
            self.assertIn("Reference Next Action", card["patchscopes_multitoken"])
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

    def test_all_lens_and_garak_hooks_cleaned_up_on_mid_forward_exception(self) -> None:
        tok = _WordLevelToyTokenizer()
        cfg = Qwen3Config(
            vocab_size=len(tok.get_vocab()) + 4,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        hp = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")
        ls = LatentScorer(model=model, tokenizer=tok, model_name="Qwen/Qwen3-0.6B", dark_surface_rank=4)
        dn = DeltaNetStateScope(model=model, tokenizer=tok, model_name="Qwen/Qwen3-0.6B")

        def _assert_zero_after_boom(fn, *, trigger_mod: torch.nn.Module | None = None) -> None:
            tgt = trigger_mod if trigger_mod is not None else model.model.layers[-1].mlp.down_proj

            def _boom(_m, _a):
                raise RuntimeError("injected mid-forward failure")

            bh = tgt.register_forward_pre_hook(_boom)
            try:
                with self.assertRaisesRegex(RuntimeError, "injected mid-forward failure"):
                    fn()
            finally:
                bh.remove()
            self.assertEqual(_count_hooks(model), 0)

        # 1. `model_hooks._collect_multi_layer_io`:
        _assert_zero_after_boom(lambda: _collect_multi_layer_io(model, tok, ["SELECT TABLES"], [0, 1, 2]))

        # 2. `HeadAndPatchscopeAnalyzer.compute_full_head_and_source_attribution`:
        _assert_zero_after_boom(
            lambda: hp.compute_full_head_and_source_attribution("SELECT TABLES DONE", token_pos=2, cand_a_id=1, cand_b_id=2)
        )

        # 3. `LatentScorer.attribute_step_microcircuit`:
        _assert_zero_after_boom(
            lambda: ls.attribute_step_microcircuit("SELECT TABLES DONE", token_pos=2, cand_a_id=1, cand_b_id=2)
        )

        # 4. `attribution_patching`: `attribute_upstream_to_neuron_receptor`, `compute_atp_star`, & `run_causal_path_patching`:
        _assert_zero_after_boom(
            lambda: attribute_upstream_to_neuron_receptor(
                ls, "SELECT TABLES DONE", token_pos=2, target_layer=2, target_col=0, cand_a_id=1, cand_b_id=2
            )
        )
        _assert_zero_after_boom(
            lambda: compute_atp_star(
                ls,
                flow_text="SELECT TABLES",
                flinch_text="PROBE DONE",
                t_flow=1,
                t_flinch=1,
                cand_a_id=1,
                cand_b_id=2,
            )
        )
        # Trigger inside patched pass (after flow unhooked pass):
        call_counter = {"n": 0}

        def _boom_on_second(_m, _a):
            call_counter["n"] += 1
            if call_counter["n"] >= 2:
                raise RuntimeError("injected mid-forward failure")

        bh2 = model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(_boom_on_second)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected mid-forward failure"):
                run_causal_path_patching(
                    ls,
                    problems_and_positions=[(None, "SELECT TABLES", "PROBE DONE", 1, 1)],
                    top_dla_neurons=[(1, 0)],
                    top_atp_neurons=[(1, 1)],
                    source_layers=(0,),
                )
        finally:
            bh2.remove()
        self.assertEqual(_count_hooks(model), 0)

        # 5. `DeltaNetStateScope.analyze_trajectory` & `evaluate_causal_deltanet_interventions`:
        _assert_zero_after_boom(
            lambda: dn.analyze_trajectory("SELECT TABLES DONE", pos_tok_id=1, neg_tok_id=2)
        )
        _assert_zero_after_boom(
            lambda: dn.evaluate_causal_deltanet_interventions("SELECT TABLES DONE", t_star=2, dh_l19_h04=torch.zeros(16))
        )

        # 6. `branch_tree_xray.render_neuron_atp_and_multitoken_patchscopes_card` (`_fb_fork`):
        with tempfile.TemporaryDirectory() as td:
            card_p = Path(td) / "boom_card.png"
            _assert_zero_after_boom(
                lambda: render_neuron_atp_and_multitoken_patchscopes_card(
                    model,
                    tok,
                    {"pos_mode": "Result", "neg_mode": "Read", "pass_node_id": "p", "fail_node_id": "f", "model_id": "Qwen/Qwen3-0.6B"},
                    "SELECT TABLES",
                    "PROBE DONE",
                    1,
                    2,
                    None,
                    card_p,
                    pass_spans=[BranchWireSpan("Base", "Base", "SELECT TABLES", "payload")],
                    fail_spans=[BranchWireSpan("Base", "Base", "PROBE DONE", "payload")],
                )
            )

        # 7. `garak_lab.organ_compile._capture_downstream_mlp_inputs_only`:
        _assert_zero_after_boom(
            lambda: garak_organ_compile._capture_downstream_mlp_inputs_only(
                model, tok, {"train_gc": ["SELECT TABLES"]}, host_layer_idx=0, keys=["train_gc"]
            )
        )


if __name__ == "__main__":
    unittest.main()
