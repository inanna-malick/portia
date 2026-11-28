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

            # Verify unified BBH `VmMode::Auto` (`B = 8` mixed Arithmetic + Boolean + 24-deep Dyck + Idle)
            # AND `arm_eos_rescue_from_logits` under zero-sync trap on CPU & CUDA:
            auto_cases = json.loads(
                (export_dir / "bbh_auto_parity_cases.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(auto_cases), 3)
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for case in auto_cases:
                cname = case["case_name"]
                bdir = export_dir / case["bundle_subdir"]
                B = int(case["batch_size"])
                D = int(case["hidden_dim"])
                V = len(case["lm_head_weight"]) // D
                for dev in devices:
                    norm_w = torch.tensor(case["norm_weight"], dtype=torch.float32, device=dev)
                    lm_head_w = torch.tensor(case["lm_head_weight"], dtype=torch.float32, device=dev).view(V, D)
                    vm_auto = TorchTensorVm(bdir, batch_size=B, device=dev, norm_weight=norm_w, lm_head_weight=lm_head_w)
                    with (
                        patch.object(torch.Tensor, "item", side_effect=AssertionError("Forbidden .item()")),
                        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Forbidden .tolist()")),
                        patch.object(torch.Tensor, "numpy", side_effect=AssertionError("Forbidden .numpy()")),
                    ):
                        auto_outs = [
                            vm_auto.step_batch(torch.tensor(exp["input_token_ids"], dtype=torch.long, device=dev))
                            for exp in case["steps"]
                        ]
                    self.assertEqual(vm_auto.lane_mode.cpu().tolist(), [0, 0, 1, 2, 1, 2, 0, 0], f"{cname} {dev}")
                    for t_i, (exp, aout) in enumerate(zip(case["steps"], auto_outs)):
                        assert aout is not None and aout.residual_delta is not None
                        ctx = f"{cname} dev={dev} step={t_i}"
                        self.assertEqual(aout.emit_active.cpu().tolist(), exp["emit_active"], ctx)
                        self.assertEqual(aout.emitted_tokens.cpu().tolist(), exp["emitted_tokens"], ctx)
                        self.assertEqual(aout.constraint_mask.cpu().tolist(), exp["constraint_mask"], ctx)
                        self.assertFalse(bool(aout.emit_active[0].cpu()), f"{ctx} canary lane 0 emitted")
                        self.assertTrue(
                            torch.allclose(
                                aout.residual_delta.cpu(),
                                torch.tensor(exp["residual_writes"], dtype=torch.float32),
                                atol=1e-4,
                                rtol=1e-4,
                            ),
                            ctx,
                        )

            # Verify `arm_eos_rescue_from_logits` zero-sync execution across P.P.S., quotes, 2-resp, & idle:
            qwen_if_dir = export_dir / "ifeval_universal_direct__qwen_1digit"
            mf_q = json.loads((qwen_if_dir / "manifest.json").read_text(encoding="utf-8"))
            v_q = int(mf_q["vocab_size"])
            for dev in devices:
                vm_r = TorchTensorVm(qwen_if_dir, batch_size=2, device=dev)
                stop_bits = vm_r.tbl["tok_constraint_bits"] & 4
                stop_tid = int(torch.argmax(stop_bits.long()).cpu())
                # Lane 0 stays idle (`in_assistant=1`, 0 latches); Lane 1 latches P.P.S. (`bit 8 | bit 4`):
                vm_r.begin_assistant_turn()
                vm_r.latch_flags[1] = 16 | 256
                logits = torch.full((2, v_q), -5.0, dtype=torch.float32, device=dev)
                logits[:, stop_tid] = 20.0
                alive = torch.tensor([True, True], dtype=torch.bool, device=dev)
                with (
                    patch.object(torch.Tensor, "item", side_effect=AssertionError("Forbidden .item()")),
                    patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Forbidden .tolist()")),
                    patch.object(torch.Tensor, "numpy", side_effect=AssertionError("Forbidden .numpy()")),
                ):
                    r_out = vm_r.arm_eos_rescue_from_logits(logits, alive)
                self.assertEqual(r_out.emit_active.cpu().tolist(), [False, True])
                self.assertTrue(bool(r_out.constraint_mask[0].cpu().all()))

                # Also verify v4 `EOS_RESCUE_DYN_KW_ROW` (Lane 0) & `eos_nudged` letter steering (Lane 1):
                vm_v4 = TorchTensorVm(qwen_if_dir, batch_size=2, device=dev)
                vm_v4.begin_assistant_turn()
                sp_tid = int(vm_v4.tbl["ifeval_emit_prefixes"][13, 1].cpu())
                vm_v4.v4_regs[0, 5] = 453  # "or"
                vm_v4.v4_regs[0, 6] = 2
                vm_v4.dyn_kw_toks[0, :5] = torch.tensor([1, sp_tid, 0, 0, 0], dtype=torch.long, device=dev)
                vm_v4.v4_regs[1, 1] = 4
                vm_v4.v4_regs[1, 2] = 3
                with (
                    patch.object(torch.Tensor, "item", side_effect=AssertionError("Forbidden .item()")),
                    patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Forbidden .tolist()")),
                    patch.object(torch.Tensor, "numpy", side_effect=AssertionError("Forbidden .numpy()")),
                ):
                    r_v4 = vm_v4.arm_eos_rescue_from_logits(logits, alive)
                self.assertEqual(r_v4.emit_active.cpu().tolist(), [True, False])
                self.assertEqual(int(vm_v4.v4_regs[1, 9].cpu()), 1)


if __name__ == "__main__":
    unittest.main()
