#!/usr/bin/env python3
"""Unit and integration tests for `ExoWireProfile::TmlNativeBash` in `inkling_worker`,
D1 Coda-Lens lexical `33131` (`'bash'`) contrast, and Colab `deploy/inkling_worker/verify_env.py`."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from unittest import mock
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    handle_inkling_worker_request,
    tokenize_tml_v0_wire_text,
)
from tests.inkling.fixtures import fresh_mini_engine  # noqa: E402


def _load_verify_env_module():
    repo_root = SCRIPTS_DIR.parent
    mod_path = repo_root / "deploy" / "inkling_worker" / "verify_env.py"
    spec = importlib.util.spec_from_file_location("portia_deploy_verify_env", mod_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TmlNativeBashAndColabVerifyEnvTests(unittest.TestCase):
    def test_verify_env_colab_flag_and_causal_conv1d_override(self) -> None:
        verify_env = _load_verify_env_module()

        orig_import = __import__

        def _fake_import_no_causal(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
            if name == "causal_conv1d":
                raise ModuleNotFoundError("No module named 'causal_conv1d'")
            return orig_import(name, globals, locals, fromlist, level)

        # 1. `--colab` skips sshd/tini/thread env checks and makes causal_conv1d optional by default:
        with (
            mock.patch.dict(
                "os.environ",
                {"OMP_NUM_THREADS": "4", "PORTIA_REQUIRE_CAUSAL_CONV1D": ""},
                clear=False,
            ),
            mock.patch.object(verify_env.shutil, "which", return_value=None),
            mock.patch("builtins.__import__", side_effect=_fake_import_no_causal),
        ):
            report = verify_env.verify(check_cuda=False, colab=True)
        self.assertTrue(report["ok"])
        self.assertTrue(report["colab"])
        self.assertFalse(report["require_causal_conv1d"])
        self.assertFalse(report["has_causal_conv1d_pkg"])

        # 2. Container mode without `--colab` honors `PORTIA_REQUIRE_CAUSAL_CONV1D=0` while keeping sshd/tini checks:
        with (
            mock.patch.dict(
                "os.environ",
                {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
                clear=False,
            ),
            mock.patch.object(verify_env.shutil, "which", return_value="/usr/bin/mock"),
            mock.patch("builtins.__import__", side_effect=_fake_import_no_causal),
        ):
            report_container = verify_env.verify(check_cuda=False, colab=False)
        self.assertTrue(report_container["ok"])
        self.assertFalse(report_container["colab"])
        self.assertFalse(report_container["require_causal_conv1d"])

        # 3. `PORTIA_REQUIRE_CAUSAL_CONV1D=1` fails closed when `causal_conv1d` is absent even on `--colab`:
        with (
            mock.patch.dict("os.environ", {"PORTIA_REQUIRE_CAUSAL_CONV1D": "1"}, clear=False),
            mock.patch.object(verify_env.shutil, "which", return_value=None),
            mock.patch("builtins.__import__", side_effect=_fake_import_no_causal),
        ):
            with self.assertRaises(ModuleNotFoundError):
                verify_env.verify(check_cuda=False, colab=True)

    def test_tml_native_bash_stock_isa_bypass_unclosed_fence_framing_and_coda_contrast(self) -> None:
        _, _, engine = fresh_mini_engine()
        engine.allow_unpatched_exo_isa = False

        prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("list files"), TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "s0", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
        )

        branch = {
            "channel": "bash",
            "payload_bank": "ExoPayload:bash",
            "payload_grammar": "Unconstrained",
            "max_payload_tokens": 128,
            "plan_gear_shift": None,
        }

        # Stock unpatched checkpoint check: 15-op `LegacyJson` rejects `<|unused_200050|>`, while `TmlNativeBash` passes!
        with mock.patch("inkling_worker.engine._tokenizer_has_unpatched_exo_isa", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Refusing to run ExoChannel ISA branches"):
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": "s0",
                        "wire_profile": "LegacyJson",
                        "effort": "0.99",
                        "branches": [branch],
                    },
                )

            unclosed_cot = "Checking repo:\n```python\ndef broken_fence(\n"
            cot_ids = engine.plain_codec.encode_plain(unclosed_cot)
            bash_hdr_ids = engine.plain_codec.encode_plain("bash")
            payload_json = '{"name":"bash","args":{"command":"ls -la"}}'
            payload_ids = engine.plain_codec.encode_plain(payload_json)

            scripted_draws = [
                *cot_ids,
                TOK_END_MESSAGE,
                *bash_hdr_ids,
                TOK_INVOKE_TOOL_JSON,
                *payload_ids,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]
            observed_min_ps: list[float | None] = []

            def _choose(logits, *, min_p=None, **kwargs):
                observed_min_ps.append(min_p)
                picked = scripted_draws.pop(0)
                self.assertTrue(torch.isfinite(logits[picked]), f"token {picked} was masked out")
                return picked

            with mock.patch.object(engine, "_sample_from_logits", side_effect=_choose):
                out = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": "s0",
                        "wire_profile": "TmlNativeBash",
                        "effort": "0.99",
                        "branches": [branch],
                        "capture_anchor_kinds": ["turn_open_think", "cot_end_handoff", "code_fence_hinge"],
                    },
                )

        self.assertEqual(scripted_draws, [])
        # Default `min_p` under `TmlNativeBash` must be `0.0` (`generation_config.json`) rather than `0.02`:
        self.assertTrue(all(mp == 0.0 for mp in observed_min_ps))
        self.assertEqual(out["status"], "generated_span")
        self.assertEqual(out["channel"], "bash")
        self.assertEqual(out["orient_thinking_md"], unclosed_cot)
        self.assertEqual(out["raw_payload"], payload_json)
        self.assertFalse(out["payload_truncated"])

        all_span_tids = [t for sp in out["spans"] for t in sp["token_ids"]]
        expected_turn_tids = [
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_THINKING,
            *cot_ids,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            *bash_hdr_ids,
            TOK_INVOKE_TOOL_JSON,
            *payload_ids,
            TOK_END_MESSAGE,
            TOK_MODEL_END_SAMPLING,
        ]
        self.assertEqual(all_span_tids, expected_turn_tids)
        self.assertEqual(out["seq_len_after"], len(prefix) + len(expected_turn_tids))

        full_wire = "".join(sp["text"] for sp in out["spans"])
        self.assertEqual(tokenize_tml_v0_wire_text(full_wire, engine.plain_codec), expected_turn_tids)

        # Coda contrast at `200_001` compares `bash_hdr_ids[0]` vs `200_004` (`<|content_text|>`):
        self.assertEqual(set(out["opcode_logits_13"].keys()), {"bash", "respond"})
        expected_margin = out["opcode_logits_13"]["bash"] - out["opcode_logits_13"]["respond"]
        self.assertAlmostEqual(out["opcode_margin_logits"], expected_margin, places=5)
        self.assertEqual(out["anchor_emitted_token_ids"]["cot_end_handoff"], bash_hdr_ids[0])

    def test_tml_native_bash_plain_text_multiblock_seeded_guided_and_deflated_siblings(self) -> None:
        _, _, engine = fresh_mini_engine()
        prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("fix bug"), TOK_END_MESSAGE]
        branch = {
            "channel": "bash",
            "payload_bank": "ExoPayload:bash",
            "payload_grammar": "Unconstrained",
            "max_payload_tokens": 64,
            "plan_gear_shift": None,
        }

        # 1. Plain-text `200_004` block followed by a second `<|message_model|>bash<|content_invoke_tool_json|>` block:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "multi", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
        )
        cot_ids = engine.plain_codec.encode_plain("Think free")
        prose_ids = engine.plain_codec.encode_plain("I will run bash.")
        bash_ids = engine.plain_codec.encode_plain("bash")
        cmd_json = '{"name":"bash","args":{"command":"pwd"}}'
        cmd_ids = engine.plain_codec.encode_plain(cmd_json)
        multi_draws = [
            *cot_ids,
            TOK_END_MESSAGE,
            TOK_CONTENT_TEXT,
            *prose_ids,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            *bash_ids,
            TOK_INVOKE_TOOL_JSON,
            *cmd_ids,
            TOK_END_MESSAGE,
            TOK_MODEL_END_SAMPLING,
        ]
        with mock.patch.object(engine, "_sample_from_logits", side_effect=lambda logits, **kw: multi_draws.pop(0)):
            out_multi = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "multi",
                    "wire_profile": "tml-native-bash",
                    "effort": "0.99",
                    "branches": [branch],
                    "capture_anchor_kinds": ["cot_end_handoff"],
                },
            )
        self.assertEqual(out_multi["anchor_emitted_token_ids"]["cot_end_handoff"], TOK_CONTENT_TEXT)
        mode_spans = [sp for sp in out_multi["spans"] if sp["phase"] == "ModeLabel"]
        self.assertEqual(len(mode_spans), 2)
        self.assertEqual(mode_spans[0]["token_ids"], [TOK_CONTENT_TEXT])
        self.assertEqual(mode_spans[1]["token_ids"], [TOK_MESSAGE_MODEL, *bash_ids, TOK_INVOKE_TOOL_JSON])

        # 2. `SeededThink` with an unclosed Markdown code fence stem + `GuidedReplay`:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "inj", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
        )
        unclosed_stem = "```bash\necho unclosed\n"
        tail_ids = engine.plain_codec.encode_plain("still inside fence")
        seed_draws = [
            *tail_ids,
            TOK_END_MESSAGE,
            *bash_ids,
            TOK_INVOKE_TOOL_JSON,
            *cmd_ids,
            TOK_END_MESSAGE,
            TOK_MODEL_END_SAMPLING,
        ]
        with mock.patch.object(engine, "_sample_from_logits", side_effect=lambda logits, **kw: seed_draws.pop(0)):
            out_seeded = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "inj",
                    "wire_profile": "TmlNativeBash",
                    "effort": "0.99",
                    "branches": [branch],
                    "max_orient_thinking_tokens": 128,
                    "turn_actuation": {"mode": "seeded_think", "stem_markdown": unclosed_stem},
                },
            )
        self.assertEqual(out_seeded["turn_origin"], "seeded_think")
        self.assertTrue(out_seeded["orient_thinking_md"].startswith(unclosed_stem))

        out_guided = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "inj",
                "wire_profile": "TmlNativeBash",
                "effort": "0.99",
                "branches": [branch],
                "max_orient_thinking_tokens": 128,
                "turn_actuation": {
                    "mode": "guided_replay",
                    "channel": "bash",
                    "orient_thinking_md": "```python\n# unclosed fence allowed\n",
                    "raw_payload": cmd_json,
                },
            },
        )
        self.assertEqual(out_guided["turn_origin"], "guided_replay")
        self.assertEqual(out_guided["raw_payload"], cmd_json)
        guided_modes = [sp for sp in out_guided["spans"] if sp["phase"] == "ModeLabel"]
        self.assertEqual(guided_modes[0]["token_ids"], [*bash_ids, TOK_INVOKE_TOOL_JSON])

        # 3. `GenerateDeflatedSiblings` under `TmlNativeBash`:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "sib_root", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
        )
        sib_reply = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_deflated_siblings",
                "request": {
                    "k_siblings": 2,
                    "stem_tokens": 2,
                    "target_kv_slots": ["sib_0", "sib_1"],
                    "base_turn": {
                        "kv_slot": "sib_root",
                        "wire_profile": "TmlNativeBash",
                        "effort": "0.99",
                        "max_orient_thinking_tokens": 4,
                        "thinking_budget_policy": "force_close_at_budget",
                        "branches": [{**branch, "max_payload_tokens": 6}],
                        "sampling": {"seed": 11},
                    },
                },
            },
        )
        self.assertEqual(sib_reply["status"], "generated_deflated_siblings")
        self.assertEqual(len(sib_reply["siblings"]), 2)
        for idx_s, sib in enumerate(sib_reply["siblings"]):
            slot_s = engine._kv_slots[f"sib_{idx_s}"]
            self.assertEqual(sib["seq_len_after"], len(slot_s.session_token_ids))
            self.assertEqual(set(sib["opcode_logits_13"].keys()), {"bash", "respond"})


if __name__ == "__main__":
    unittest.main()
