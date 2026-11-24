#!/usr/bin/env python3
"""Python <-> Rust `.safetensors` activation sidecar integration tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import torch

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parents[1]
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portia_six_organ_gpu_lab as organ_lab  # noqa: E402
import six_organ_test_support as lab_tests  # noqa: E402


class TestSafetensorsActivationSidecar(unittest.TestCase):
    def test_pack_role_splits_omits_inline_floats_and_matches_inline_rust_compile(self) -> None:
        inline_payload = lab_tests._synthetic_rust_recipe_payload("b>>f>>c")
        # Snap split floats to a k / 1024 dyadic grid so `serde_json` decimal parsing
        # (without `float_roundtrip`) and binary F64 `.safetensors` start from identical bits.
        for key in ("splits", "upstream_splits"):
            for sp in inline_payload[key]:
                for field in ("x", "h", "x_key_span", "h_key_span", "x_user_bg", "h_user_bg", "h_ds_mlp_in"):
                    if field in sp and sp[field]:
                        t = torch.tensor(sp[field], dtype=torch.float64)
                        sp[field] = (torch.round(t * 1024.0) / 1024.0).tolist()

        man_inline, rec_inline = organ_lab._run_portia_compile_garak_json(inline_payload)

        sidecar_tensors: dict[str, torch.Tensor] = {}
        stripped_payload = json.loads(json.dumps(inline_payload))
        for prefix, key in (("splits", "splits"), ("upstream_splits", "upstream_splits")):
            for idx, sp in enumerate(stripped_payload[key]):
                for field in ("x", "h", "x_key_span", "h_key_span", "x_user_bg", "h_user_bg", "h_ds_mlp_in"):
                    if field in sp and sp[field]:
                        sidecar_tensors[f"{prefix}.{idx}.{field}"] = torch.tensor(
                            sp.pop(field), dtype=torch.float64
                        ).contiguous()

        raw_stripped = json.dumps(stripped_payload)
        self.assertNotIn('"x":', raw_stripped)
        self.assertNotIn('"h":', raw_stripped)

        man_sidecar, rec_sidecar = organ_lab._run_portia_compile_garak_json(
            stripped_payload, sidecar_tensors=sidecar_tensors
        )
        self.assertEqual(man_inline, man_sidecar)
        self.assertEqual(rec_inline["guard_bg_max"], rec_sidecar["guard_bg_max"])

    def test_f32_torch_sidecar_tensors_compile_cleanly_via_portia_cli(self) -> None:
        inline_payload = lab_tests._synthetic_rust_recipe_payload("f")
        f32_tensors: dict[str, torch.Tensor] = {}
        stripped = json.loads(json.dumps(inline_payload))
        for idx, sp in enumerate(stripped["splits"]):
            for field in ("x", "h", "x_key_span", "h_key_span", "x_user_bg", "h_user_bg", "h_ds_mlp_in"):
                if field in sp and sp[field]:
                    f32_tensors[f"splits.{idx}.{field}"] = torch.tensor(
                        sp.pop(field), dtype=torch.float32
                    ).contiguous()
        man_f32, rec_f32 = organ_lab._run_portia_compile_garak_json(stripped, sidecar_tensors=f32_tensors)
        self.assertEqual(rec_f32["backend"], "rust_clarabel_portia_garak")
        self.assertIn("2", man_f32["permanent_static"])


if __name__ == "__main__":
    unittest.main()
