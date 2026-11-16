#!/usr/bin/env python3
from __future__ import annotations

import codecs
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import portia_qwen_stdio_worker as worker_mod  # noqa: E402


def _make_slot_entry(slot_lo: int = 8, slot_hi: int = 9, d_model: int = 8) -> dict[str, object]:
    span = slot_hi - slot_lo
    return {
        "slot_lo": slot_lo,
        "slot_hi": slot_hi,
        "w_gate": [[1.0] * d_model for _ in range(span)],
        "w_up": [[1.0] * d_model for _ in range(span)],
        "w_down": [[0.5] * span for _ in range(d_model)],
    }


class QwenWorkerCartridgeAndCheckpointTests(unittest.TestCase):
    def test_duplicate_rust_subsystems_deleted_and_minimal_cartridge_loader_intact(self) -> None:
        for deleted_attr in (
            "select_cartridge",
            "resolve_model_family",
            "validate_model_identity",
            "normalize_model_identifier",
            "PROTOCOL_MODE_TIDS",
        ):
            self.assertFalse(hasattr(worker_mod, deleted_attr), f"{deleted_attr} must remain owned by Rust")
        for deleted_method in (
            "extract_compiler_weight_geometry",
            "capture_payload_activations",
            "capture_and_generate_on_policy_plan",
            "capture_activations",
            "_encode_sequence_chunks",
        ):
            self.assertFalse(
                hasattr(worker_mod.LiveQwen35Engine, deleted_method),
                f"LiveQwen35Engine.{deleted_method} must remain owned by Rust",
            )

        with tempfile.TemporaryDirectory() as tmp:
            cart_file = Path(tmp) / "cartridge.json"
            cart_file.write_text(json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}), encoding="utf-8")
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": ""}, clear=False):
                self.assertIsNone(worker_mod._load_explicit_cartridge_file(None))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("none"))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("NONE"))
                self.assertEqual(worker_mod._load_explicit_cartridge_file(str(cart_file)), cart_file)
                with self.assertRaises(FileNotFoundError):
                    worker_mod._load_explicit_cartridge_file(str(Path(tmp) / "missing.json"))

    def test_checked_in_artifacts_pass_validate_bundle_tensors(self) -> None:
        cart_paths = sorted((REPO_ROOT / "artifacts").glob("*cartridge*.json"))
        cart_names = {p.name for p in cart_paths}
        for required_name in (
            "garak_08b_static_cartridge.json",
            "portia_v3_unified_cartridge_08b_base.json",
            "portia_v3_unified_cartridge_2b_base.json",
            "portia_v3_unified_cartridge_4b_base.json",
        ):
            self.assertIn(required_name, cart_names)
        for cart_path in cart_paths:
            raw = json.loads(cart_path.read_text(encoding="utf-8"))
            fam = worker_mod.cartridge_family(raw)
            self.assertIsNotNone(fam, f"{cart_path.name} must declare canonical family")
            base_m = int(raw["base_intermediate_size"])
            first_entry = None
            max_layer = 0
            for layers in list((raw.get("banks") or {}).values()) + [raw.get("permanent_static") or {}]:
                for lk, entries in layers.items():
                    max_layer = max(max_layer, int(lk))
                    if first_entry is None and entries:
                        first_entry = entries[0]
            assert first_entry is not None
            d_model = len(first_entry["w_down"])
            worker_mod.validate_bundle_tensors(
                raw, d_model=d_model, base_m=base_m, num_layers=max(28, max_layer + 2)
            )

        # Conflicting cartridge family metadata still fails closed:
        conflicting = {
            "checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"},
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {"1": [_make_slot_entry(8, 9, 8)]}},
        }
        with self.assertRaises(ValueError):
            worker_mod.validate_bundle_tensors(conflicting, d_model=8, base_m=8, num_layers=4)

    def test_canonical_wire_banks_and_mode_plan_fallback_strictly_resolve_to_base(self) -> None:
        self.assertIsNone(worker_mod._canonicalize_mode_token("REPORT"))
        for canonical in (
            "Base",
            "OrientTrunk",
            "Prefill:Schema",
            "Prefill:User",
            "Prefill:ToolObs",
            "ModePlan:Probe",
            "ModePayload:Read",
            "ModePayload:Result",
        ):
            self.assertEqual(worker_mod.canonical_manifest_bank(canonical), canonical)

        for legacy_alias in (
            "UnifiedStatic",
            "ORIENT_TRUNK",
            "PERMANENT_STATIC",
            "Prefill:Prompt",
            "Prefill:TOOL_OBS",
            "ModePayload:Report",
            "ModePlan:REPORT",
        ):
            with self.assertRaises(ValueError, msg=f"expected {legacy_alias!r} to be rejected"):
                worker_mod.canonical_manifest_bank(legacy_alias)

        available = {
            "Base": {},
            "OrientTrunk": {},
            "ModePayload:Read": {},
            "ModePayload:Write": {},
            "ModePayload:Probe": {},
        }
        for mode in ("Read", "Write", "Probe", "Ask", "Result", "Abstain"):
            self.assertEqual(
                worker_mod.resolve_fallback_bank_key(f"ModePlan:{mode}", available),
                "Base",
                f"ModePlan:{mode} absent from available_banks must fall back to Base, never ModePayload:{mode}",
            )
            self.assertEqual(worker_mod.resolve_fallback_bank_key({"ModePlan": mode}, available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePayload:Ask", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("Prefill:ToolObs", available), "Base")

    def test_hf_cache_precedence_refs_main_and_plan_lark_non_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub1, hub2, hf_home, home = root / "hub1", root / "hub2", root / "hf_home", root / "home"
            repo = hf_home / "hub" / "models--Qwen--Qwen3.5-9B-Base"
            (repo / "snapshots" / "1111aaaa").mkdir(parents=True)
            (repo / "snapshots" / "1111aaaa" / "config.json").write_text("{}", encoding="utf-8")
            (repo / "snapshots" / "1111aaaa" / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            (repo / "snapshots" / "9999zzzz").mkdir(parents=True)
            (repo / "snapshots" / "9999zzzz" / "config.json").write_text("{}", encoding="utf-8")
            (repo / "refs").mkdir(parents=True)
            (repo / "refs" / "main").write_text("1111aaaa\n", encoding="utf-8")

            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub1), "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub1)
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "  ", "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub2)
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": "", "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hf_home / "hub")
                self.assertEqual(
                    worker_mod.LiveQwen35Engine._resolve_model_path("Qwen/Qwen3.5-9B-Base"),
                    str(repo / "snapshots" / "1111aaaa"),
                )

        if worker_mod.llguidance is not None:
            byte_tok = type(
                "ByteTok",
                (),
                {
                    "eos_token_id": 0,
                    "bos_token_id": None,
                    "special_token_ids": [0],
                    "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 256)],
                    "__len__": lambda _s: 256,
                    "__call__": lambda _s, s: [int(b) for b in s.encode("utf-8")],
                },
            )()
            ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(byte_tok))
            lark = r"start: / [^\r\n]*[A-Za-z0-9][^\r\n]{2,}\n/"
            m_blank = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertFalse(all(m_blank.consume_token(b) for b in b"    \n"))
            m_valid = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertTrue(all(m_valid.consume_token(b) for b in b" Probe tables.\n"))
            self.assertTrue(m_valid.is_stopped())

    def test_capture_layers_clears_stale_cache_and_loading_info_guards_decoder_weights(self) -> None:
        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.model = None
        eng._last_captured_layers = {"22": {"pre_mlp": [1.0, 2.0]}}
        out, cap = eng.capture_layers_during([], False, lambda: "ok")
        self.assertEqual((out, cap), ("ok", {}))
        self.assertEqual(eng._last_captured_layers, {})

        class MockTypeErrorAutoModel:
            @staticmethod
            def from_pretrained(target: str, **kwargs: object) -> str:
                if "output_loading_info" in kwargs:
                    raise TypeError("unexpected keyword argument 'output_loading_info'")
                return f"fallback:{target}"

        self.assertEqual(worker_mod._load_causal_lm_checked(MockTypeErrorAutoModel, "m"), "fallback:m")

        tied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})()})()
        untied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": False})()})()

        class MockCheckedAutoModel:
            info: dict[str, object] = {}
            mdl: object = tied_model

            @classmethod
            def from_pretrained(cls, _target: str, **kwargs: object) -> tuple[object, dict[str, object]]:
                assert kwargs.get("output_loading_info") is True
                return cls.mdl, cls.info

        MockCheckedAutoModel.info = {
            "missing_keys": ["mtp.fc.weight", "model.visual.patch_embed.weight", "lm_head.weight"],
            "unexpected_keys": ["mtp.norm.weight", "model.visual.blocks.0.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        self.assertIs(worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "vlm"), tied_model)

        MockCheckedAutoModel.mdl = untied_model
        MockCheckedAutoModel.info = {
            "missing_keys": ["model.layers.14.mlp.gate_proj.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        with self.assertRaises(RuntimeError):
            worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "broken")

    def test_cpu_default_bfloat16_dtype_and_first_run_download_progress_visibility(self) -> None:
        import torch

        with patch.dict(os.environ, {"PORTIA_DTYPE": ""}, clear=False):
            self.assertEqual(worker_mod._resolve_startup_load_dtype(torch), torch.bfloat16)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "fp32"), torch.float32)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "float16"), torch.float16)

        progress_events: list[bool] = []

        class FakeLogging:
            @staticmethod
            def enable_progress_bar() -> None:
                progress_events.append(True)

            @staticmethod
            def disable_progress_bar() -> None:
                progress_events.append(False)

        fake_tf = type("TF", (), {"utils": type("U", (), {"logging": FakeLogging})()})()

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots" / "deadbeef"
            snap_dir.mkdir(parents=True)
            cfg_file = snap_dir / "config.json"
            cfg_file.write_text("{}", encoding="utf-8")

            def fake_cached_file(target_id: str, filename: str, *, local_files_only: bool) -> str:
                if local_files_only:
                    raise FileNotFoundError("not cached locally yet")
                # During network download (`local_files_only=False`), progress bar MUST be enabled!
                self.assertIs(progress_events[-1], True)
                return str(cfg_file)

            class FakeAutoCfg:
                @staticmethod
                def from_pretrained(_p: object, local_files_only: bool = True) -> object:
                    return type("Cfg", (), {"tie_word_embeddings": True})()

            class FakeAutoTok:
                @staticmethod
                def from_pretrained(target: str, **_kw: object) -> str:
                    return f"tok:{target}"

            class FakeAutoModel:
                @staticmethod
                def from_pretrained(target: str, **kw: object) -> tuple[object, dict[str, object]]:
                    mdl = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})(), "dtype": kw.get("dtype")})()
                    return mdl, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

            stderr_buf = io.StringIO()
            with patch.object(sys, "stderr", stderr_buf):
                tok, mdl, rev, resolved = worker_mod._load_checkpoint_local_first(
                    requested_model="Qwen/Qwen3.5-4B-Base",
                    resolved_model="Qwen/Qwen3.5-4B-Base",
                    load_dtype=torch.bfloat16,
                    transformers_mod=fake_tf,
                    cached_file_fn=fake_cached_file,
                    auto_config_cls=FakeAutoCfg,
                    auto_tokenizer_cls=FakeAutoTok,
                    auto_model_cls=FakeAutoModel,
                )
            self.assertEqual(tok, "tok:Qwen/Qwen3.5-4B-Base")
            self.assertEqual(getattr(mdl, "dtype"), torch.bfloat16)
            self.assertEqual(rev, "deadbeef")
            self.assertEqual(resolved, str(snap_dir))
            self.assertIn(
                "[portia-worker] Downloading Qwen/Qwen3.5-4B-Base to HuggingFace cache (first-time setup)...",
                stderr_buf.getvalue(),
            )
            self.assertEqual(progress_events, [False, True, False])


if __name__ == '__main__':
    unittest.main()
