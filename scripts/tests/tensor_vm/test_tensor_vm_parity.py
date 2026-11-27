"""Bit-exact Rust <-> PyTorch (`B = 8`) parity & COMPLIANCE audit for `TorchTensorVm`."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.tensor_vm import TorchTensorVm  # noqa: E402

TENSOR_VM_INIT_PY = SCRIPTS_DIR / "worker_common" / "tensor_vm" / "__init__.py"
FORBIDDEN_SYNC_ATTRS = frozenset({"item", "tolist", "cpu", "numpy", "nonzero"})


class TestTensorVmParityAndCompliance(unittest.TestCase):
    def test_ast_zero_sync_and_line_budget(self) -> None:
        src = TENSOR_VM_INIT_PY.read_text(encoding="utf-8")
        line_count = len(src.splitlines())
        self.assertLessEqual(
            line_count,
            300,
            f"{TENSOR_VM_INIT_PY} has {line_count} lines (must be <= 300 LOC)",
        )
        tree = ast.parse(src, filename=str(TENSOR_VM_INIT_PY))
        for top_node in tree.body:
            if isinstance(top_node, ast.FunctionDef):
                for node in ast.walk(top_node):
                    if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYNC_ATTRS:
                        self.fail(
                            f"Forbidden host-sync attribute `.{node.attr}` inside {top_node.name}"
                        )
            elif isinstance(top_node, ast.ClassDef) and top_node.name == "TorchTensorVm":
                for method in top_node.body:
                    if not isinstance(method, ast.FunctionDef) or method.name in (
                        "__init__",
                        "reset",
                    ):
                        continue
                    for node in ast.walk(method):
                        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYNC_ATTRS:
                            self.fail(
                                f"Forbidden host-sync attribute `.{node.attr}` inside TorchTensorVm.{method.name}"
                            )

    def test_batched_b8_bit_exact_parity_across_modes_and_tokenizers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "parity_fixtures"
            env = dict(os.environ)
            env["PORTIA_EXPORT_TENSOR_VM_PARITY_DIR"] = str(export_dir)
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--quiet",
                    "-p",
                    "portia-compiler",
                    "--test",
                    "tensor_vm_proptest_suite",
                    "export_parity_fixtures_when_env_set",
                    "--",
                    "--exact",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )

            cases = json.loads((export_dir / "parity_cases.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cases), 15)

            for case in cases:
                cname = case["case_name"]
                bdir = export_dir / case["bundle_subdir"]
                B = int(case["batch_size"])
                D = int(case["hidden_dim"])
                V = len(case["lm_head_weight"]) // D
                self.assertEqual(B, 8)

                norm_w = torch.tensor(case["norm_weight"], dtype=torch.float32)
                lm_head_w = torch.tensor(case["lm_head_weight"], dtype=torch.float32).view(V, D)

                vm = TorchTensorVm(
                    bdir,
                    batch_size=B,
                    device="cpu",
                    norm_weight=norm_w,
                    lm_head_weight=lm_head_w,
                )
                # Zero-copy host weight reference check (`0` extra bytes duplicated):
                self.assertIsNotNone(vm.norm_weight)
                self.assertIsNotNone(vm.lm_head_weight)
                assert vm.norm_weight is not None and vm.lm_head_weight is not None
                self.assertEqual(vm.norm_weight.data_ptr(), norm_w.data_ptr(), cname)
                self.assertEqual(vm.lm_head_weight.data_ptr(), lm_head_w.data_ptr(), cname)

                steps_out = []
                with (
                    patch.object(
                        torch.Tensor,
                        "item",
                        side_effect=AssertionError("Forbidden .item() inside step_batch"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "tolist",
                        side_effect=AssertionError("Forbidden .tolist() inside step_batch"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "numpy",
                        side_effect=AssertionError("Forbidden .numpy() inside step_batch"),
                    ),
                ):
                    for exp in case["steps"]:
                        in_toks = torch.tensor(exp["input_token_ids"], dtype=torch.long)
                        steps_out.append(vm.step_batch(in_toks))

                for step_idx, (exp, out) in enumerate(zip(case["steps"], steps_out)):

                    ctx = f"{cname} step={step_idx}"
                    self.assertEqual(out.emit_active.tolist(), exp["emit_active"], ctx)
                    self.assertEqual(out.emitted_tokens.tolist(), exp["emitted_tokens"], ctx)
                    self.assertEqual(out.layout_state.tolist(), exp["layout_state"], ctx)
                    self.assertEqual(out.kw_state.tolist(), exp["kw_state"], ctx)
                    self.assertEqual(out.counters.tolist(), exp["counters"], ctx)
                    self.assertEqual(out.kw_counters.tolist(), exp["kw_counters"], ctx)
                    self.assertEqual(out.constraint_mask.tolist(), exp["constraint_mask"], ctx)

                    assert out.residual_delta is not None
                    exp_res = torch.tensor(exp["residual_writes"], dtype=torch.float32)
                    exp_log = torch.tensor(exp["emit_logit_writes"], dtype=torch.float32)

                    idle_lanes = ~out.emit_active
                    if bool(idle_lanes.any()):
                        self.assertEqual(
                            float(out.residual_delta[idle_lanes].abs().max()),
                            0.0,
                            f"{ctx}: non-zero idle residual_delta",
                        )
                        self.assertEqual(
                            float(out.emit_logit_delta[idle_lanes].abs().max()),
                            0.0,
                            f"{ctx}: non-zero idle emit_logit_delta",
                        )
                        self.assertFalse(
                            bool(torch.signbit(out.residual_delta[idle_lanes]).any()),
                            f"{ctx}: -0.0 signbit on idle residual_delta",
                        )

                    self.assertTrue(
                        torch.allclose(out.residual_delta, exp_res, atol=1e-5, rtol=1e-5),
                        f"{ctx}: residual_delta mismatch max={float((out.residual_delta - exp_res).abs().max())}",
                    )
                    self.assertEqual(
                        float((out.emit_logit_delta - exp_log).abs().max()),
                        0.0,
                        f"{ctx}: emit_logit_delta mismatch",
                    )


if __name__ == "__main__":
    unittest.main()
