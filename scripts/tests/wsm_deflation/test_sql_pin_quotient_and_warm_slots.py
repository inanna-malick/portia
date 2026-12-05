#!/usr/bin/env python3
"""Unit tests for fibered `V_pin^perp` zero-amnesia quotient deflation (`WILD_THEORIES_SHELF.md #11`),
SQL ChatML closing user-prompt pin resolution, warm `prefix_kv_slot` / multi-bank `prefix_spans` parity,
and `persist_lane_kv_slots` downstream continuation."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

from safetensors.torch import load_file
from tokenizers import Tokenizer, models
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.http_daemon.dispatch import slots_for  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from tests.wsm_deflation.test_qwen_siblings_and_causal_swap import _build_engine  # noqa: E402
from worker_common.deflation import (  # noqa: E402
    cgs2_append_column,
    extract_whitened_pin_subspace,
    fit_ledoit_wolf,
    project_columns_orthogonal_to_pin,
    project_whitened_deflation,
    save_deflation_safetensors_with_metadata,
)


def _chatml_word_tokenizer() -> PreTrainedTokenizerFast:
    vocab_words = [
        "<pad>", "<unk>", "env:", "sqlite3", "read-only", "Count", "active", "BGP",
        "peers", "in", "region", "west", "\n", "\n\n[MODE:", "Read", "]", "SELECT",
        "COUNT(*)", "FROM", "bgp_peers", ";", "</sql>", "user", "system", "assistant",
        "<think>", "<tool_response>", "</tool_response>", "rows", "ok", "extra1", "extra2",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "</think>", "<|endoftext|>"])
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", unk_token="<|unk|>")


class TestSqlPinQuotientAndWarmSlots(unittest.TestCase):
    def test_v_pin_perp_quotient_preserves_task_anchor_eigenvalue_one_across_k6_siblings(self) -> None:
        torch.manual_seed(20261205)
        fast_tok = _chatml_word_tokenizer()
        cfg = Qwen3_5TextConfig(
            vocab_size=len(fast_tok),
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=12,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=12,
            linear_value_head_dim=12,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "full_attention"],
        )
        model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        eng = _build_engine(model, "Qwen/Qwen3.5-0.8B", widen=0)
        eng.tokenizer = fast_tok
        eng.ensure_measured_hello()

        im_start = fast_tok.convert_tokens_to_ids("<|im_start|>")
        im_end = fast_tok.convert_tokens_to_ids("<|im_end|>")
        nl = fast_tok.convert_tokens_to_ids("\n")
        sys_ids = [im_start, fast_tok.convert_tokens_to_ids("system"), nl,
                   fast_tok.convert_tokens_to_ids("env:"), fast_tok.convert_tokens_to_ids("sqlite3"), im_end, nl]
        user_body = [
            fast_tok.convert_tokens_to_ids("Count"),
            fast_tok.convert_tokens_to_ids("active"),
            fast_tok.convert_tokens_to_ids("BGP"),
            fast_tok.convert_tokens_to_ids("peers"),
        ]
        user_ids = [im_start, fast_tok.convert_tokens_to_ids("user"), nl, *user_body, im_end, nl]
        open_ids = [im_start, fast_tok.convert_tokens_to_ids("assistant"), nl, fast_tok.convert_tokens_to_ids("<think>"), nl]
        full_prompt = sys_ids + user_ids + open_ids

        # Capture exact pre-MLP anchor vectors on the closing user-prompt tokens before `<|im_start|>assistant`:
        captured_seq: list[torch.Tensor] = []
        h_obs = model.model.layers[1].post_attention_layernorm.register_forward_hook(
            lambda _m, _i, o: captured_seq.append((o[0] if isinstance(o, tuple) else o)[0].detach().double())
        )
        try:
            with torch.no_grad():
                _ = model(input_ids=torch.tensor([full_prompt], dtype=torch.long), use_cache=False)
        finally:
            h_obs.remove()
        h_all = captured_seq[-1]

        expected_user_tail = tuple(range(len(sys_ids) + 3, len(sys_ids) + 3 + len(user_body)))

        with tempfile.TemporaryDirectory() as tmp:
            basis_path = Path(tmp) / "sql_pin_basis.safetensors"
            rep = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "arm": "deflated",
                    "k_siblings": 6,
                    "gamma": 1.0,
                    "include_unperturbed_reference": True,
                    "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 4, "hook_point": "pre_mlp_normalized"},
                    "basis_safetensors_out": str(basis_path),
                    "qwen_turn": {
                        "prompt_token_ids": full_prompt,
                        "max_new_tokens": 6,
                        "temperature": 0.8,
                        "seed": 42,
                        "stop_token_ids": [fast_tok.convert_tokens_to_ids("</think>")],
                        "bank": "ThinkingStance",
                        "capture_layers": [1],
                        "capture_residual": True,
                    },
                },
            )
            self.assertEqual(tuple(rep["pin_token_indices"]), expected_user_tail)
            self.assertGreater(rep["pin_subspace_rank"], 0)
            self.assertLess(rep["max_pin_basis_abs_cos"], 1e-6)

            st = load_file(str(basis_path))
            mask = [bool(x) for x in st["rank_valid_mask"].tolist()]
            valid_rows = [st["basis"][i].double() for i, ok in enumerate(mask) if ok]
            self.assertGreaterEqual(len(valid_rows), 1)
            q_mat = torch.stack(valid_rows, dim=1)  # [D, r]

            for pos in expected_user_tail:
                v_pin = h_all[pos]
                projected_keep = v_pin - q_mat @ (q_mat.T @ v_pin)
                err = float(torch.linalg.vector_norm(projected_keep - v_pin).item())
                self.assertLess(err, 1e-6, f"Task-anchor amnesia at token {pos}: ||(I - Q Q^T) v_pin - v_pin|| = {err}")
                deflated_v = project_whitened_deflation(v_pin, None, q_mat, gamma=1.0)
                self.assertLess(float(torch.linalg.vector_norm(deflated_v - v_pin).item()), 1e-6)

            # Also verify non-identity Sigma_bg whitener + degenerate direction inside V_pin:
            bg_samples = torch.randn((64, 24), dtype=torch.float64)
            ws = fit_ledoit_wolf(bg_samples)
            w_path = Path(tmp) / "whitener.safetensors"
            _, w_sha = save_deflation_safetensors_with_metadata(
                w_path,
                torch.empty((0, 24), dtype=torch.float64),
                d_model=24,
                mu_bg=ws.mu_bg,
                sigma_inv_sqrt=ws.sigma_inv_sqrt,
                sigma_sqrt=ws.sigma_sqrt,
            )
            b2_path = Path(tmp) / "whitened_pin_basis.safetensors"
            rep_w = handle_worker_request(
                eng,
                {
                    "op": "generate_deflated_siblings",
                    "arm": "deflated",
                    "k_siblings": 5,
                    "gamma": 1.0,
                    "whitener_ref": {"safetensors_path": str(w_path), "sha256": w_sha},
                    "pin_token_indices": list(expected_user_tail[-2:]),
                    "basis_safetensors_out": str(b2_path),
                    "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 4, "hook_point": "pre_mlp_normalized"},
                    "qwen_turn": {
                        "prompt_token_ids": full_prompt,
                        "max_new_tokens": 5,
                        "temperature": 0.8,
                        "seed": 99,
                        "stop_token_ids": [fast_tok.convert_tokens_to_ids("</think>")],
                        "bank": "ThinkingStance",
                    },
                },
            )
            self.assertLess(rep_w["max_pin_basis_abs_cos"], 1e-6)
            st_w = load_file(str(b2_path))
            valid_w = [st_w["basis"][i].double() for i, ok in enumerate(st_w["rank_valid_mask"].tolist()) if bool(ok)]
            q_w = torch.stack(valid_w, dim=1)
            for pos in expected_user_tail[-2:]:
                h_pin_row = h_all[pos]
                z_pin = (h_pin_row - ws.mu_bg) @ ws.sigma_inv_sqrt.T
                self.assertLess(float(torch.linalg.vector_norm((z_pin - q_w @ (q_w.T @ z_pin)) - z_pin).item()), 1e-6)
                h_after = project_whitened_deflation(
                    h_pin_row,
                    ws.mu_bg,
                    q_w,
                    gamma=1.0,
                    sigma_inv_sqrt=ws.sigma_inv_sqrt,
                    sigma_sqrt=ws.sigma_sqrt,
                    sigma_inv_is_identity=False,
                )
                self.assertLess(float(torch.linalg.vector_norm(h_after - h_pin_row).item()), 1e-6)

            # Pure algebra check when candidate lies strictly in span(V_pin):
            pin_q = extract_whitened_pin_subspace(
                h_all[list(expected_user_tail[:2])],
                mu_bg=torch.zeros(24, dtype=torch.float64),
                outlier_keep_mask=torch.ones(24, dtype=torch.float64),
                max_rank=2,
            )
            pure_pin_dir = 0.6 * pin_q[:, 0] - 0.8 * pin_q[:, 1]
            rem = project_columns_orthogonal_to_pin(pure_pin_dir, pin_q)
            _, ok = cgs2_append_column(torch.empty((24, 0), dtype=torch.float64), rem)
            self.assertFalse(ok)

    def test_warm_prefix_kv_slot_and_persisted_sibling_slots_continue_identically(self) -> None:
        torch.manual_seed(31415)
        cfg = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, head_dim=8,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        )
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
        eng = _build_engine(model, "Qwen/Qwen3-0.6B", widen=0)

        warm_prefix = [2, 4, 6, 8, 10]
        span_mid = [11, 12]
        opener = [13, 14]
        full_cold_prompt = warm_prefix + span_mid + opener

        handle_worker_request(
            eng,
            {"op": "prefill", "kv_slot": "room_root", "bank": "Base", "token_batches": [warm_prefix], "reset_kv": True},
        )
        cold = handle_worker_request(
            eng,
            {
                "op": "generate_deflated_siblings",
                "arm": "deflated",
                "k_siblings": 3,
                "gamma": 1.0,
                "include_unperturbed_reference": True,
                "pin_token_indices": [1, 3],
                "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 3, "hook_point": "pre_mlp_normalized"},
                "qwen_turn": {
                    "prompt_token_ids": full_cold_prompt,
                    "max_new_tokens": 4,
                    "temperature": 0.6,
                    "seed": 77,
                    "stop_token_ids": [31],
                    "bank": "Base",
                },
            },
        )

        persist_names = ["sib_lane_0", "sib_lane_1", "sib_lane_2", "sib_lane_3"]
        warm_req = {
            "op": "generate_deflated_siblings",
            "arm": "deflated",
            "k_siblings": 3,
            "gamma": 1.0,
            "include_unperturbed_reference": True,
            "pin_token_indices": [1, 3],
            "intervention_site": {"layer": 1, "stem_lo": 0, "stem_hi": 3, "hook_point": "pre_mlp_normalized"},
            "qwen_turn": {
                "prefix_kv_slot": "room_root",
                "prefix_spans": [{"bank": "Base", "token_ids": span_mid}],
                "prompt_token_ids": opener,
                "persist_lane_kv_slots": persist_names,
                "max_new_tokens": 4,
                "temperature": 0.6,
                "seed": 77,
                "stop_token_ids": [31],
                "bank": "Base",
            },
        }
        self.assertEqual(
            slots_for(warm_req),
            ["default", "room_root", "sib_lane_0", "sib_lane_1", "sib_lane_2", "sib_lane_3"],
        )
        warm = handle_worker_request(eng, warm_req)
        self.assertEqual(warm["shared_prefix_seq_len"], len(full_cold_prompt) - 1)
        self.assertEqual(warm["persisted_kv_slots"], persist_names)
        for c_lane, w_lane in zip(cold["qwen_siblings"], warm["qwen_siblings"], strict=True):
            self.assertEqual(c_lane["emitted_token_ids"], w_lane["emitted_token_ids"])
        self.assertEqual(cold["pairwise_cursors"], warm["pairwise_cursors"])

        # Verify persisted slot `sib_lane_1` matches fresh replay on next-token greedy sample:
        sib1_emitted = warm["qwen_siblings"][1]["emitted_token_ids"]
        raw_stop = warm["qwen_siblings"][1]["stop_reason"]
        content_1 = sib1_emitted[:-1] if raw_stop["kind"] == "stop_token" else sib1_emitted
        nxt_persisted = handle_worker_request(
            eng,
            {"op": "sample_token", "kv_slot": "sib_lane_1", "bank": "Base", "phase": "PayloadBody", "temperature": 0.0},
        )
        handle_worker_request(
            eng,
            {
                "op": "prefill",
                "kv_slot": "fresh_verify",
                "bank": "Base",
                "token_batches": [full_cold_prompt + content_1],
                "reset_kv": True,
            },
        )
        nxt_fresh = handle_worker_request(
            eng,
            {"op": "sample_token", "kv_slot": "fresh_verify", "bank": "Base", "phase": "PayloadBody", "temperature": 0.0},
        )
        self.assertEqual(nxt_persisted["token_id"], nxt_fresh["token_id"])


if __name__ == "__main__":
    unittest.main()
