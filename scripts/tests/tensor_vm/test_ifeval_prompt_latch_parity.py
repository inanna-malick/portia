"""Bit-exact Rust <-> PyTorch (`B = 8`) parity & zero-sync audit for prompt-latched IFEval `TorchTensorVm`."""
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


class TestIfevalPromptLatchParity(unittest.TestCase):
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

    def test_batched_b8_ifeval_prompt_latch_bit_exact_parity_and_silent_lane(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "ifeval_parity_fixtures"
            env = dict(os.environ)
            env["PORTIA_EXPORT_IFEVAL_LATCH_PARITY_DIR"] = str(export_dir)
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--quiet",
                    "-p",
                    "portia-tensor-vm",
                    "--test",
                    "tensor_vm_proptest_suite",
                    "export_ifeval_latch_parity_fixtures_when_env_set",
                    "--",
                    "--exact",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )

            cases = json.loads(
                (export_dir / "ifeval_parity_cases.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(cases), 6)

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
                self.assertEqual(vm.in_assistant.tolist(), [0] * B, cname)

                steps_out = []
                cur_out_check = []
                with (
                    patch.object(
                        torch.Tensor,
                        "item",
                        side_effect=AssertionError("Forbidden .item() inside TorchTensorVm"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "tolist",
                        side_effect=AssertionError("Forbidden .tolist() inside TorchTensorVm"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "numpy",
                        side_effect=AssertionError("Forbidden .numpy() inside TorchTensorVm"),
                    ),
                ):
                    for exp in case["steps"]:
                        in_toks = torch.tensor(exp["input_token_ids"], dtype=torch.long)
                        steps_out.append(vm.step_batch(in_toks))
                        cur_out_check.append(vm.current_step_output())

                    # Also exercise explicit `begin_assistant_turn(lane_mask)` under zero-sync trap:
                    vm_explicit = TorchTensorVm(
                        bdir,
                        batch_size=2,
                        device="cpu",
                        norm_weight=norm_w,
                        lm_head_weight=lm_head_w,
                    )
                    mask_l0 = torch.tensor([True, False], dtype=torch.bool)
                    exp_s0 = vm_explicit.begin_assistant_turn(mask_l0)

                self.assertEqual(vm_explicit.in_assistant.tolist(), [1, 0], cname)
                self.assertEqual(exp_s0.emit_active.tolist(), [False, False], cname)

                for step_idx, (exp, out, cur_out) in enumerate(
                    zip(case["steps"], steps_out, cur_out_check)
                ):
                    ctx = f"{cname} step={step_idx}"
                    self.assertEqual(out.emit_active.tolist(), exp["emit_active"], ctx)
                    self.assertEqual(out.emitted_tokens.tolist(), exp["emitted_tokens"], ctx)
                    self.assertEqual(out.layout_state.tolist(), exp["layout_state"], ctx)
                    self.assertEqual(out.kw_state.tolist(), exp["kw_state"], ctx)
                    self.assertEqual(out.counters.tolist(), exp["counters"], ctx)
                    self.assertEqual(out.kw_counters.tolist(), exp["kw_counters"], ctx)
                    self.assertEqual(out.constraint_mask.tolist(), exp["constraint_mask"], ctx)

                    # `current_step_output()` must match `step_batch` return bit-for-bit:
                    self.assertEqual(cur_out.emit_active.tolist(), out.emit_active.tolist(), ctx)
                    self.assertEqual(
                        cur_out.emitted_tokens.tolist(), out.emitted_tokens.tolist(), ctx
                    )
                    self.assertEqual(
                        cur_out.constraint_mask.tolist(), out.constraint_mask.tolist(), ctx
                    )

                    # Silent-prompt invariant on Lane 0 across 100% of steps:
                    self.assertFalse(bool(out.emit_active[0]), f"{ctx}: silent lane 0 emitted")
                    self.assertTrue(
                        bool(out.constraint_mask[0].all()),
                        f"{ctx}: silent lane 0 masked tokens",
                    )

                    assert out.residual_delta is not None
                    exp_res = torch.tensor(exp["residual_writes"], dtype=torch.float32)
                    exp_log = torch.tensor(exp["emit_logit_writes"], dtype=torch.float32)

                    self.assertEqual(
                        float(out.residual_delta[0].abs().max()),
                        0.0,
                        f"{ctx}: non-zero silent lane 0 residual_delta",
                    )
                    self.assertFalse(
                        bool(torch.signbit(out.residual_delta[0]).any()),
                        f"{ctx}: -0.0 signbit on silent lane 0 residual_delta",
                    )
                    self.assertEqual(
                        float(out.emit_logit_delta[0].abs().max()),
                        0.0,
                        f"{ctx}: non-zero silent lane 0 emit_logit_delta",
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
