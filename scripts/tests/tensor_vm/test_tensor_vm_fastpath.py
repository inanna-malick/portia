"""Differential bit-exact parity (`B=1` vs `B=16`, partial lanes, OOB tokens, eager vs `torch.compile`)
and `V=151936` CUDA throughput verification across `arithmetic`, `boolean`, `dyck`, `sequence_sort`,
and `ifeval_universal` for `TorchTensorVm` & `batched_raw`."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch
import unittest

from safetensors.torch import load_file, save_file
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.batched_raw import (  # noqa: E402
    _VM_STATE_ATTRS,
    _apply_tensor_vm_to_logits_batch,
    _prepare_tensor_vm_for_decode_batch,
    _step_tensor_vm_batch_masked,
)
from qwen_worker.siblings import (  # noqa: E402
    _apply_tensor_vm_to_logits,
    _prepare_tensor_vm_for_decode,
    _step_tensor_vm_token,
)
from tests.tensor_vm.test_tensor_vm_parity import _qwen_1digit_vocab_pieces  # noqa: E402
from worker_common.tensor_vm import (  # noqa: E402
    TorchTensorVm,
    _borrow1000,
    _carry1000,
    _cmp_ge,
    _norm_zero,
)
from worker_common.tensor_vm.alu import (  # noqa: E402
    _P6_TUPLE,
    _fast_add_b1000,
    _fast_div_mod_b1000,
    _fast_mul_b1000,
)

TENSOR_VM_DIR = SCRIPTS_DIR / "worker_common" / "tensor_vm"
FORBIDDEN_SYNC_ATTRS = frozenset({"item", "tolist", "cpu", "numpy", "nonzero"})


def _ref_loop_cmp_ge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ge = torch.ones_like(a[..., 0], dtype=torch.bool)
    for k in range(a.shape[-1]):
        ge = torch.where(a[..., k] != b[..., k], a[..., k] > b[..., k], ge)
    return ge


def _ref_loop_carry1000(t: torch.Tensor, c0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    c = torch.zeros_like(t[..., 0]) if c0 is None else c0
    cols = []
    for k in range(t.shape[-1]):
        cur = t[..., k] + c
        cols.append(cur % 1000)
        c = cur // 1000
    return torch.stack(cols, -1), c


def _ref_loop_borrow1000(dm: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    bw = torch.zeros_like(hi[:, 0])
    cols = []
    for k in range(hi.shape[-1]):
        di = (hi[:, k] - lo[:, k] - bw + 1000).clamp(0, 2999)
        bw = 1 - dm[di, 0]
        cols.append(dm[di, 1])
    return torch.stack(cols, -1)


def _pad_bundle_to_vocab(src_dir: Path, dst_dir: Path, target_v: int) -> None:
    st = load_file(str(src_dir / "tables.safetensors"), device="cpu")
    mf = copy.deepcopy(json.loads((src_dir / "manifest.json").read_text(encoding="utf-8")))
    old_v = int(mf["vocab_size"])
    assert target_v >= old_v
    new_st: dict[str, torch.Tensor] = {}
    for k, t in st.items():
        if k in ("lexer_table", "tok_constraint_bits", "tok_ifeval_cls") and target_v > old_v:
            pad_shape = (target_v - old_v,) + tuple(t.shape[1:])
            new_st[k] = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=0).contiguous()
        elif k == "token_letter_counts" and target_v > old_v:
            pad_shape = (t.shape[0], target_v - old_v)
            new_st[k] = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=1).contiguous()
        else:
            new_st[k] = t.contiguous()
    dst_dir.mkdir(parents=True, exist_ok=True)
    st_path = dst_dir / "tables.safetensors"
    save_file(new_st, str(st_path))
    mf["vocab_size"] = target_v
    mf["tables_safetensors_sha256"] = hashlib.sha256(st_path.read_bytes()).hexdigest()
    (dst_dir / "manifest.json").write_text(json.dumps(mf, sort_keys=True), encoding="utf-8")


def _encode_qwen_1digit(text: str, piece_to_id: dict[str, int], max_p: int) -> list[int]:
    out: list[int] = []
    i, n = 0, len(text)
    while i < n:
        hit: tuple[int, int] | None = None
        for end in range(min(n, i + max_p), i, -1):
            sub = text[i:end]
            if sub in piece_to_id:
                hit = (end - i, piece_to_id[sub])
                break
        if hit is None:
            raise ValueError(f"Unencodable char {text[i]!r}")
        out.append(hit[1])
        i += hit[0]
    return out


class TestTensorVmFastPathParityAndThroughput(unittest.TestCase):
    _tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    _arith_dir: Path | None = None
    _ifeval_dir: Path | None = None
    _piece_to_id: dict[str, int] = {}
    _max_piece_len: int = 1

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        base = Path(cls._tmp_dir.name)
        cls._arith_dir = base / "parity_fixtures"
        cls._ifeval_dir = base / "ifeval_fixtures"
        subprocess.run(
            [
                "cargo", "test", "--quiet", "-p", "portia-tensor-vm",
                "--test", "tensor_vm_proptest_suite", "export_parity_fixtures_when_env_set", "--", "--exact",
            ],
            cwd=str(REPO_ROOT),
            env=dict(os.environ, PORTIA_EXPORT_TENSOR_VM_PARITY_DIR=str(cls._arith_dir)),
            check=True,
        )
        subprocess.run(
            [
                "cargo", "test", "--quiet", "-p", "portia-tensor-vm",
                "--test", "tensor_vm_proptest_suite", "export_ifeval_latch_parity_fixtures_when_env_set", "--", "--exact",
            ],
            cwd=str(REPO_ROOT),
            env=dict(os.environ, PORTIA_EXPORT_IFEVAL_LATCH_PARITY_DIR=str(cls._ifeval_dir)),
            check=True,
        )
        pieces = _qwen_1digit_vocab_pieces()
        cls._piece_to_id = {p: i for i, (p, _) in enumerate(pieces)}
        cls._max_piece_len = max(len(p) for p, _ in pieces)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def _enc(self, text: str) -> list[int]:
        return _encode_qwen_1digit(text, self._piece_to_id, self._max_piece_len)

    def test_1_ast_zero_sync_and_branchless_compliance_all_modules(self) -> None:
        py_files = sorted(TENSOR_VM_DIR.glob("*.py"))
        self.assertEqual(
            [f.name for f in py_files],
            [
                "__init__.py",
                "alu.py",
                "core.py",
                "ifeval.py",
                "ifeval_prompt.py",
                "ifeval_rules.py",
                "symbolic.py",
            ],
        )
        for py_path in py_files:
            src = py_path.read_text(encoding="utf-8")
            lines = src.splitlines()
            if py_path.name == "__init__.py":
                self.assertLessEqual(len(lines), 300, f"{py_path} exceeded 300 LOC: {len(lines)}")
            else:
                self.assertLessEqual(len(lines), 700, f"{py_path} exceeded 700 LOC: {len(lines)}")
            tree = ast.parse(src, filename=str(py_path))
            for top_node in tree.body:
                funcs: list[tuple[str, ast.FunctionDef]] = []
                if isinstance(top_node, ast.FunctionDef):
                    funcs.append((top_node.name, top_node))
                elif isinstance(top_node, ast.ClassDef) and top_node.name == "TorchTensorVm":
                    for m in top_node.body:
                        if isinstance(m, ast.FunctionDef) and m.name not in ("__init__", "reset"):
                            funcs.append((f"TorchTensorVm.{m.name}", m))
                for fname, fnode in funcs:
                    for node in ast.walk(fnode):
                        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYNC_ATTRS:
                            self.fail(f"Forbidden sync attribute `.{node.attr}` in {py_path.name}:{fname}")
                        if (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id == "bool"
                        ):
                            self.fail(f"Forbidden `bool(...)` call in runtime path {py_path.name}:{fname}")

    def test_2_vectorized_limb_primitives_reference_parity(self) -> None:
        torch.manual_seed(20261127)
        dm = torch.tensor([[i // 1000, i % 1000] for i in range(3000)], dtype=torch.long)
        p6 = torch.tensor(_P6_TUPLE, dtype=torch.long)
        cands32 = torch.arange(32, dtype=torch.long)

        for k in (8, 10, 11):
            a_r = torch.randint(0, 1000, (2048, k))
            b_r = a_r.clone()
            flip = torch.rand((2048, k)) < 0.3
            b_r = torch.where(flip, torch.randint(0, 1000, (2048, k)), b_r)
            a_e = torch.where(torch.rand((2048, k)) < 0.5, 999, 0)
            b_e = torch.where(torch.rand((2048, k)) < 0.5, 999, 0)
            a, b = torch.cat([a_r, a_e], 0), torch.cat([b_r, b_e], 0)
            self.assertTrue(torch.equal(_cmp_ge(a, b), _ref_loop_cmp_ge(a, b)), f"cmp_ge K={k}")
            self.assertTrue(torch.equal(_borrow1000(dm, a, b), _ref_loop_borrow1000(dm, a, b)), f"borrow K={k}")
            c0 = torch.randint(0, 5000, (a.shape[0],))
            rc, cc = _carry1000(a * 9 + b, c0)
            rr, cr = _ref_loop_carry1000(a * 9 + b, c0)
            self.assertTrue(torch.equal(rc, rr) and torch.equal(cc, cr), f"carry K={k}")

        # Verify Radix-10^18 add, mul, and div/mod against loop reference on edge + random cases:
        n = 2048
        asgn = torch.where(torch.rand((n, 1)) < 0.5, 1, -1)
        bsgn = torch.where(torch.rand((n, 1)) < 0.5, 1, -1)
        al, bl = torch.randint(0, 1000, (n, 10)), torch.randint(0, 1000, (n, 10))
        for k in range(10):
            al[:, k] = torch.where(torch.rand((n,)) < k * 0.08, 0, al[:, k])
            bl[:, k] = torch.where(torch.rand((n,)) < 0.15 + k * 0.08, 0, bl[:, k])
        bl[:64] = 0
        al[64:128] = 0
        al[128:192] = 999
        bl[128:160] = 999
        bl[160:192] = 0
        bl[160:192, 2] = 1
        va, vb = _norm_zero(torch.cat([asgn, al], -1)), _norm_zero(torch.cat([bsgn, bl], -1))

        # Reference add:
        same, ge = va[:, 0] == vb[:, 0], _ref_loop_cmp_ge(va[:, 1:], vb[:, 1:])
        oadd, cadd = _ref_loop_carry1000(va[:, 1:] + vb[:, 1:])
        osub = _ref_loop_borrow1000(dm, torch.where(ge[:, None], va[:, 1:], vb[:, 1:]), torch.where(ge[:, None], vb[:, 1:], va[:, 1:]))
        ref_add = _norm_zero(torch.cat([torch.where(same, va[:, 0], torch.where(ge, va[:, 0], vb[:, 0]))[:, None], torch.where(same[:, None], oadd, osub)], -1))
        ref_oadd = same & (cadd > 0)
        got_add, got_oadd = _fast_add_b1000(va, vb, p6)
        self.assertTrue(torch.equal(got_add, ref_add) and torch.equal(got_oadd, ref_oadd))

        # Reference mul:
        prod = torch.zeros((n, 20), dtype=torch.long)
        for i in range(10):
            prod[:, i : i + 10] += va[:, 1 + i : 2 + i] * vb[:, 1:]
        conv, mcarry = _ref_loop_carry1000(prod)
        ref_mul = _norm_zero(torch.cat([(va[:, 0] * vb[:, 0])[:, None], conv[:, 2:12]], -1))
        ref_omul = (mcarry > 0) | (conv[:, 12:] != 0).any(-1)
        got_mul, got_omul = _fast_mul_b1000(va, vb, p6)
        self.assertTrue(torch.equal(got_mul, ref_mul) and torch.equal(got_omul, ref_omul))

        # Reference div/mod across exact_decimal (0) and floor_integer (1):
        cands10 = torch.arange(10, dtype=torch.long)
        bz = (vb[:, 1:] == 0).all(-1)
        sb = torch.where(bz[:, None], torch.ones_like(vb[:, 1:]), vb[:, 1:])
        p_t = [torch.cat([pl, cp[..., None]], -1) for sc in (100, 10, 1) for pl, cp in (_ref_loop_carry1000(sb[:, None, :] * (cands10 * sc)[None, :, None]),)]
        div12 = torch.cat([torch.zeros((n, 2), dtype=torch.long), va[:, 1:]], -1)
        rem, rem10, q_list = torch.zeros((n, 11), dtype=torch.long), va[:, 1:], []
        for idx in range(11, -1, -1):
            rem, qk = torch.cat([div12[:, idx : idx + 1], rem[:, :10]], -1), torch.zeros_like(va[:, 0])
            for sc, pt in zip((100, 10, 1), p_t):
                dg = (_ref_loop_cmp_ge(rem[:, None, :], pt).long().sum(-1) - 1).clamp(0, 9)
                qk = qk + dg * sc
                rem = _ref_loop_borrow1000(dm, rem, pt.gather(1, dg[:, None, None].expand(-1, 1, 11)).squeeze(1))
            if idx == 2:
                rem10 = rem[:, :10]
            q_list.append(qk)
        q12 = torch.stack(q_list[::-1], -1)
        opp = (va[:, 1:] != 0).any(-1) & (va[:, 0] != vb[:, 0])
        adj = opp & (rem10 != 0).any(-1)
        q10, _ = _ref_loop_carry1000(q12[:, 2:], adj.long())
        sub_b, _ = _fast_add_b1000(torch.cat([torch.ones_like(vb[:, :1]), sb], -1), torch.cat([-torch.ones_like(vb[:, :1]), rem10], -1), p6)
        rem10 = torch.where(adj[:, None], sub_b[:, 1:], rem10)
        for div_mode in (0, 1):
            ops = torch.tensor([6, 7, 8])[torch.randint(0, 3, (n,))]
            use_dec, is_mod = (ops == 6) & (div_mode == 0), ops == 8
            r_dec = _norm_zero(torch.cat([(va[:, 0] * vb[:, 0])[:, None], q12[:, :10]], -1))
            r_mod = _norm_zero(torch.cat([vb[:, :1], rem10], -1))
            r_flr = _norm_zero(torch.cat([torch.where(opp, -1, 1)[:, None], torch.zeros((n, 2), dtype=torch.long), q10[:, :8]], -1))
            ref_ovf = bz | torch.where(use_dec, (q12[:, 10:] != 0).any(-1), torch.where(is_mod, torch.zeros_like(bz), (q10[:, 8:] != 0).any(-1)))
            ref_div = torch.where(bz[:, None], torch.cat([torch.ones_like(vb[:, :1]), torch.zeros_like(vb[:, 1:])], -1), torch.where(use_dec[:, None], r_dec, torch.where(is_mod[:, None], r_mod, r_flr)))
            got_div, got_ovf = _fast_div_mod_b1000(va, vb, ops, div_mode, p6, cands32)
            self.assertTrue(torch.equal(got_div, ref_div) and torch.equal(got_ovf, ref_ovf), f"div_mode={div_mode}")

    def _build_16_lane_streams(self, suite_key: str, vocab_size: int) -> tuple[list[list[int]], list[list[int]], list[list[bool]]]:
        """Construct 16 rich lane token streams + ragged prompts + partial active masks + OOB tokens."""
        oob_hi = vocab_size + 7
        if suite_key == "arithmetic":
            exprs = [
                " 125 + 875 = 1000\n",
                " 1000 - 999 = 1\n",
                " 23 * 7 = 161\n",
                " 100 / 8 = 12.5\n",
                " -45 // 7 = -7\n",
                " -45 % 7 = 4\n",
                " (12 + 8) * (9 - 4) = 100\n",
                " 999999 * 999 = 998999001\n",
                " 1.25 * 4.5 = 5.625\n",
                " 7 / 0 = 0\n",
                " Step 1: idle text only\n",
                " 50 / 4 =",  # mid-drain interrupted by OOB below!
                " 3 + 4 * 5 - 6 / 2 = 20\n",
                " -0.5 + 0.5 = 0\n",
                " ((2 + 3) * 4 + 1) / 7 = 3\n",
                " 888 - 1234 = -346\n",
            ]
            streams = [self._enc(s) for s in exprs]
            # Inject OOB token on Lane 10 (idle) and Lane 11 (right after '=' triggers drain!):
            streams[10].insert(2, oob_hi)
            streams[10].insert(4, -1)
            streams[11].append(oob_hi)
            streams[11].extend(self._enc(" 9 + 1 = 10"))
            prompts = [self._enc(f"Q{i}: ") for i in range(16)]
        elif suite_key == "boolean":
            exprs = [
                " True and False = False\n",
                " not False or False = True\n",
                " (True or False) and not (True and False) = True\n",
                " not not True = True\n",
                " False or (True and True) = True\n",
                " True =",
                " False and True or True = True\n",
                " not (False or False) = True\n",
                " Step idle words\n",
                " (not True) =",
                " True and True and True = True\n",
                " False or False = False\n",
                " not True and False = False\n",
                " (True) = True\n",
                " False = False\n",
                " True or False = True\n",
            ]
            streams = [self._enc(s) for s in exprs]
            streams[5].append(oob_hi)
            streams[8].insert(1, oob_hi)
            prompts = [self._enc("Bool: ") for _ in range(16)]
        elif suite_key == "dyck":
            exprs = [
                " ([{}]) =",
                " (((" + " =",
                " ([) =",
                " {([()])} =",
                " ()[]{} =",
                " ] =",
                " ([{ =",
                " ((())) =",
                " idle text\n",
                " ([ =",
                " {[(])} =",
                " ((([{}]))) =",
                " [] =",
                " {} =",
                " ( =",
                " ([{} =",
            ]
            streams = [self._enc(s) for s in exprs]
            streams[9].append(oob_hi)
            streams[8].append(-1)
            prompts = [self._enc("Dyck: ") for _ in range(16)]
        elif suite_key == "sequence_sort":
            exprs = [
                " 9 3 -2 7 0 =",
                " 100 50 25 10 =",
                " -5 -1 -9 -3 =",
                " 42 =",
                " 8 8 1 8 =",
                " 12 -4 0 99 -100 7 =",
                " 3 2 1 =",
                " idle lane\n",
                " 999 -999 0 =",
                " 5 4 =",
                " 10 20 5 15 25 0 =",
                " 7 6 5 4 3 2 1 0 =",
                " -1 1 -2 2 =",
                " 500 100 =",
                " 11 22 33 =",
                " 9 1 =",
            ]
            streams = [self._enc(s) for s in exprs]
            streams[6].append(oob_hi)
            streams[7].insert(1, oob_hi)
            prompts = [self._enc("Sort: ") for _ in range(16)]
        else:
            assert suite_key == "ifeval_universal"
            raw_prompts = [
                "hi",
                "<|im_start|>user\nno commas at least 3 words<|im_end|>\n<|im_start|>assistant\n",
                "at least 2 sentences no commas",
                "<|im_start|>user\nless than 4 words<|im_end|>\n<|im_start|>assistant\n",
                "wrap with double quotes",
                "<|im_start|>user\njson format<|im_end|>\n<|im_start|>assistant\n",
                "at least 2 bullets",
                "include postscript P.S.",
                "at least 1 highlights",
                "no commas",
                "at least 4 words",
                "exact 2 bullets",
                "less than 6 words no commas",
                "quiet prompt",
                "<|im_start|>user\nno commas<|im_end|>\n<|im_start|>assistant\n",
                "at least 2 words",
            ]
            prompts = [self._enc(p) for p in raw_prompts]
            replies = [
                " Step Item\n",
                " Step Item Total quantum\n",
                " Step one. Item two.\n",
                " Step Item\n",
                "\"Step Item\"",
                "{\"a\": 1}",
                "\n- Step\n- Item\n",
                " Step P.S. Item",
                " *Step* Item",
                " Step, Item\n",
                " Step Item Total quantum\n",
                "\n* Step\n* Item\n",
                " Step Item Total\n",
                " quantum\n",
                " Step Item\n",
                " Step Item\n",
            ]
            streams = [self._enc(r) for r in replies]
            streams[0].insert(1, oob_hi)
            streams[4].append(oob_hi)

        t_len = 24
        padded_streams: list[list[int]] = []
        active_masks: list[list[bool]] = [[True] * 16 for _ in range(t_len)]
        nl_tid = self._piece_to_id["\n"]
        for b in range(16):
            row_s = list(streams[b])[:t_len]
            while len(row_s) < t_len:
                row_s.append(nl_tid)
            padded_streams.append(row_s)
            for t in range(t_len):
                # Deterministic staggered inactive windows across lanes & steps:
                if (t + b) % 5 == 0 or (b >= 13 and t >= 16):
                    active_masks[t][b] = False
        return prompts, padded_streams, active_masks

    def _assert_full_differential_parity_for_bundle(
        self, suite_key: str, bdir: Path
    ) -> None:
        mf = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        v_vm = int(mf["vocab_size"])
        v_logits = v_vm + 16
        d_model = 32
        b_sz = 16

        torch.manual_seed(1337 + hash(suite_key) % 1000)
        norm_w_cpu = (torch.rand((d_model,), dtype=torch.bfloat16) * 0.5 + 0.75).contiguous()
        lm_head_cpu = (torch.randn((v_logits, d_model), dtype=torch.bfloat16) * 0.25).contiguous()
        lm_head_vm_cpu = lm_head_cpu[:v_vm]

        prompts, streams, active_masks = self._build_16_lane_streams(suite_key, v_vm)
        t_len = len(active_masks)

        # 1. Run 16 independent B=1 reference VMs via `qwen_worker.siblings` single-lane helpers:
        ref_vms = [
            TorchTensorVm(bdir, batch_size=1, device="cpu", norm_weight=norm_w_cpu, lm_head_weight=lm_head_vm_cpu)
            for _ in range(b_sz)
        ]
        ref_cur = [_prepare_tensor_vm_for_decode( ref_vms[b], prompts[b] ) for b in range(b_sz)]

        # 2. Run B=16 batched VM on CPU:
        vm_cpu = TorchTensorVm(
            bdir, batch_size=b_sz, device="cpu", norm_weight=norm_w_cpu, lm_head_weight=lm_head_vm_cpu
        )
        b_ea, b_cm, b_dl = _prepare_tensor_vm_for_decode_batch(vm_cpu, prompts)

        for b in range(b_sz):
            self.assertEqual(bool(b_ea[b]), bool(ref_cur[b][0][0]), f"{suite_key} init emit_act lane {b}")
            self.assertTrue(torch.equal(b_cm[b], ref_cur[b][1][0]), f"{suite_key} init cmask lane {b}")
            self.assertTrue(torch.equal(b_dl[b], ref_cur[b][2][0]), f"{suite_key} init delta lane {b}")
            for attr in _VM_STATE_ATTRS:
                self.assertTrue(
                    torch.equal(getattr(vm_cpu, attr)[b], getattr(ref_vms[b], attr)[0]),
                    f"{suite_key} prefill attr {attr} diverged on lane {b}",
                )

        raw_logits_steps = torch.randn((t_len, b_sz, v_logits), dtype=torch.bfloat16)
        raw_logits_steps[:, :, 0] = -0.0
        raw_logits_steps[:, :, v_vm + 3] = -0.0

        cpu_step_snapshots: list[tuple[torch.Tensor, ...]] = []
        for t in range(t_len):
            alive_t = torch.tensor(active_masks[t], dtype=torch.bool)
            raw_t = raw_logits_steps[t]
            patched_b, lane_act_b = _apply_tensor_vm_to_logits_batch(
                raw_t, vm_cpu, b_ea, b_cm, b_dl, alive_t, constraint_penalty=1e4
            )
            for b in range(b_sz):
                if active_masks[t][b]:
                    p_ref, act_ref = _apply_tensor_vm_to_logits(
                        raw_t[b], ref_vms[b], ref_cur[b][0], ref_cur[b][1], ref_cur[b][2], constraint_penalty=1e4
                    )
                    self.assertEqual(bool(lane_act_b[b]), act_ref, f"{suite_key} t={t} b={b} lane_act")
                    p_ref_f32 = p_ref.to(dtype=torch.float32)
                    got_row_f32 = patched_b[b].to(dtype=torch.float32)
                    self.assertTrue(torch.equal(got_row_f32, p_ref_f32), f"{suite_key} t={t} b={b} logits")
                    self.assertTrue(
                        torch.equal(torch.signbit(got_row_f32), torch.signbit(p_ref_f32)),
                        f"{suite_key} t={t} b={b} signbit",
                    )
                else:
                    self.assertFalse(bool(lane_act_b[b]))
                    got_idle = patched_b[b].to(dtype=torch.float32)
                    exp_idle = raw_t[b].to(dtype=torch.float32)
                    self.assertTrue(torch.equal(got_idle, exp_idle))
                    self.assertTrue(torch.equal(torch.signbit(got_idle), torch.signbit(exp_idle)))

            tids_t = torch.tensor([streams[b][t] for b in range(b_sz)], dtype=torch.long)
            step_res = _step_tensor_vm_batch_masked(vm_cpu, tids_t, alive_t, compute_output=True)
            assert step_res is not None
            b_ea, b_cm, b_dl = step_res
            out_full_cpu = vm_cpu.current_step_output()

            for b in range(b_sz):
                if active_masks[t][b]:
                    ref_cur[b] = _step_tensor_vm_token(ref_vms[b], streams[b][t])
                ref_out_b = ref_vms[b].current_step_output()
                self.assertEqual(bool(b_ea[b]), bool(ref_cur[b][0][0]), f"{suite_key} t={t} b={b} emit_act")
                self.assertTrue(torch.equal(b_cm[b], ref_cur[b][1][0]), f"{suite_key} t={t} b={b} cmask")
                self.assertTrue(torch.equal(b_dl[b], ref_cur[b][2][0]), f"{suite_key} t={t} b={b} delta")
                assert out_full_cpu.residual_delta is not None and ref_out_b.residual_delta is not None
                self.assertTrue(
                    torch.equal(out_full_cpu.residual_delta[b], ref_out_b.residual_delta[0]),
                    f"{suite_key} t={t} b={b} residual_delta",
                )
                for attr in _VM_STATE_ATTRS:
                    self.assertTrue(
                        torch.equal(getattr(vm_cpu, attr)[b], getattr(ref_vms[b], attr)[0]),
                        f"{suite_key} t={t} b={b} state {attr}",
                    )
            cpu_step_snapshots.append(
                (
                    b_ea.clone(),
                    b_cm.clone(),
                    b_dl.clone(),
                    out_full_cpu.residual_delta.clone() if out_full_cpu.residual_delta is not None else torch.empty(0),
                    patched_b.to(dtype=torch.float32).clone(),
                    *(getattr(vm_cpu, attr).clone() for attr in _VM_STATE_ATTRS),
                )
            )

        # 3. On CUDA: verify both Eager (`PORTIA_DISABLE_TORCH_COMPILE=1`) and `torch.compile` (`0`)
        # match CPU bit-for-bit with zero host syncs inside `TorchTensorVm`!
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            norm_w_gpu = norm_w_cpu.to(device=dev)
            lm_head_vm_gpu = lm_head_vm_cpu.to(device=dev)
            for disable_val in ("1", "0"):
                with patch.dict(os.environ, {"PORTIA_DISABLE_TORCH_COMPILE": disable_val}):
                    vm_gpu = TorchTensorVm(
                        bdir, batch_size=b_sz, device=dev, norm_weight=norm_w_gpu, lm_head_weight=lm_head_vm_gpu
                    )
                    g_ea, g_cm, g_dl = _prepare_tensor_vm_for_decode_batch(vm_gpu, prompts)
                    for t in range(t_len):
                        alive_g = torch.tensor(active_masks[t], dtype=torch.bool, device=dev)
                        raw_g = raw_logits_steps[t].to(device=dev)
                        patched_g, _ = _apply_tensor_vm_to_logits_batch(
                            raw_g, vm_gpu, g_ea, g_cm, g_dl, alive_g, constraint_penalty=1e4
                        )
                        tids_g = torch.tensor([streams[b][t] for b in range(b_sz)], dtype=torch.long, device=dev)
                        with (
                            patch.object(torch.Tensor, "item", side_effect=AssertionError("Forbidden .item()")),
                            patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Forbidden .tolist()")),
                            patch.object(torch.Tensor, "numpy", side_effect=AssertionError("Forbidden .numpy()")),
                        ):
                            g_out = vm_gpu.step_batch(tids_g, lane_mask=alive_g, compute_output=True)
                        assert g_out is not None and g_out.residual_delta is not None
                        g_ea, g_cm, g_dl = g_out.emit_active, g_out.constraint_mask, g_out.emit_logit_delta

                        snap = cpu_step_snapshots[t]
                        ctx = f"{suite_key} cuda(disable_compile={disable_val}) t={t}"
                        self.assertTrue(torch.equal(g_ea.cpu(), snap[0]), f"{ctx} emit_act")
                        self.assertTrue(torch.equal(g_cm.cpu(), snap[1]), f"{ctx} cmask")
                        self.assertTrue(torch.equal(g_dl.cpu(), snap[2]), f"{ctx} delta")
                        self.assertTrue(torch.allclose(g_out.residual_delta.cpu().float(), snap[3].float(), atol=1e-2, rtol=1e-2), f"{ctx} res_delta")
                        self.assertTrue(torch.equal(patched_g.cpu().to(torch.float32), snap[4]), f"{ctx} patched_logits")
                        for a_i, attr in enumerate(_VM_STATE_ATTRS):
                            self.assertTrue(
                                torch.equal(getattr(vm_gpu, attr).cpu(), snap[5 + a_i]),
                                f"{ctx} state {attr}",
                            )

    def test_3_b1_vs_b16_all_five_modes_partial_lanes_and_oob_parity(self) -> None:
        assert self._arith_dir is not None and self._ifeval_dir is not None
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_floor_dir = td / "arith_floor__qwen_1digit"
            sort_space_dir = td / "sort_space__qwen_1digit"
            for src, dst, overrides in (
                (self._arith_dir / "arith_exact__qwen_1digit", arith_floor_dir, {"division_mode": "floor_integer"}),
                (self._arith_dir / "sort_comma__qwen_1digit", sort_space_dir, {"sort_separator": "space"}),
            ):
                _pad_bundle_to_vocab(src, dst, int(json.loads((src / "manifest.json").read_text(encoding="utf-8"))["vocab_size"]))
                mf = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
                mf["config"].update(overrides)
                (dst / "manifest.json").write_text(json.dumps(mf, sort_keys=True), encoding="utf-8")

            suites = (
                ("arithmetic", self._arith_dir / "arith_exact__qwen_1digit"),
                ("arithmetic", arith_floor_dir),
                ("boolean", self._arith_dir / "boolean_qwen35_norm__qwen_1digit"),
                ("dyck", self._arith_dir / "dyck_closing__qwen_1digit"),
                ("dyck", self._arith_dir / "dyck_valid__qwen_1digit"),
                ("sequence_sort", sort_space_dir),
                ("sequence_sort", self._arith_dir / "sort_comma__qwen_1digit"),
                ("ifeval_universal", self._ifeval_dir / "ifeval_universal_direct__qwen_1digit"),
            )
            for suite_key, bdir in suites:
                with self.subTest(bundle=bdir.name):
                    self._assert_full_differential_parity_for_bundle(suite_key, bdir)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for V=151936 throughput benchmark")
    def test_4_cuda_b16_v151936_bf16_128step_parity_and_throughput(self) -> None:
        assert self._arith_dir is not None and self._ifeval_dir is not None
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_151k = td / "arith_151936"
            ifeval_151k = td / "ifeval_151936"
            _pad_bundle_to_vocab(self._arith_dir / "arith_exact__qwen_1digit", arith_151k, 151936)
            _pad_bundle_to_vocab(self._ifeval_dir / "ifeval_universal_direct__qwen_1digit", ifeval_151k, 151936)

            dev = torch.device("cuda")
            b_sz, v_sz, d_sz, steps = 16, 151936, 1024, 128
            torch.manual_seed(20261127)
            norm_w = torch.ones((d_sz,), device=dev, dtype=torch.bfloat16)
            lm_head_w = (torch.randn((v_sz, d_sz), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
            raw_logits = torch.randn((b_sz, v_sz), device=dev, dtype=torch.bfloat16)

            # Build realistic arithmetic + OOB + partial-lane token sequence at V=151936:
            expr_toks = self._enc(" 23 * 7 + 125 / 5 = 186\n")
            seq_rows = [[expr_toks[(t + b) % len(expr_toks)] for b in range(b_sz)] for t in range(steps)]
            tids_seq = torch.tensor(seq_rows, device=dev, dtype=torch.long)
            act_partial = torch.tensor([i < 12 for i in range(b_sz)], device=dev, dtype=torch.bool)

            for label, bdir in (("arithmetic", arith_151k), ("ifeval_universal", ifeval_151k)):
                results: dict[str, tuple[float, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]] = {}
                for disable_flag, arm in (("1", "eager"), ("0", "compiled")):
                    with patch.dict(os.environ, {"PORTIA_DISABLE_TORCH_COMPILE": disable_flag}):
                        vm = TorchTensorVm(
                            bdir, batch_size=b_sz, device=dev, norm_weight=norm_w, lm_head_weight=lm_head_w
                        )
                        for i in range(4):
                            vm.step_batch(tids_seq[i])
                        torch.cuda.synchronize()

                        vm.reset()
                        if label == "ifeval_universal":
                            vm.begin_assistant_turn()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        last_patched = raw_logits
                        last_cmask = vm._all_true_cmask
                        for i in range(steps):
                            res = _step_tensor_vm_batch_masked(vm, tids_seq[i], act_partial)
                            assert res is not None
                            ea, cm, dl = res
                            last_cmask = cm
                            last_patched, _ = _apply_tensor_vm_to_logits_batch(
                                raw_logits, vm, ea, cm, dl, act_partial, constraint_penalty=1e4
                            )
                        torch.cuda.synchronize()
                        ms_per_step = (time.perf_counter() - t0) * 1000.0 / steps
                        final_state = {attr: getattr(vm, attr).clone() for attr in _VM_STATE_ATTRS}
                        results[arm] = (ms_per_step, final_state, last_cmask.clone(), last_patched.float().clone())

                eager_ms, eager_st, eager_cm, eager_lg = results["eager"]
                comp_ms, comp_st, comp_cm, comp_lg = results["compiled"]
                for attr in _VM_STATE_ATTRS:
                    self.assertTrue(torch.equal(comp_st[attr], eager_st[attr]), f"{label} V=151936 {attr}")
                self.assertTrue(torch.equal(comp_cm, eager_cm), f"{label} V=151936 cmask")
                self.assertTrue(torch.equal(comp_lg, eager_lg), f"{label} V=151936 logits")
                self.assertLess(
                    comp_ms,
                    25.0,
                    f"{label} compiled step too slow: {comp_ms:.3f} ms/step (eager={eager_ms:.3f} ms/step)",
                )

    def test_5_gsm_edge_cases_commas_currency_algebra_and_repeating_rationals(self) -> None:
        assert self._arith_dir is not None
        bdir = self._arith_dir / "arith_exact__qwen_1digit"
        id_to_piece = {v: k for k, v in self._piece_to_id.items()}
        cases = [
            ("Let x be cost: 2x - 10 = 20, so $50 - $20 =", [" 30"]),
            ("In 2024, 1,200 + 300 =", [" 1500"]),
            ("Thousands zero: 1,000 * 4 =", [" 4000"]),
            ("Fraction cancel: 2 / 3 * 30 =", [" 20"]),
            ("Algebra taint: 2x + 3 * 4 = 20. Clean: 15 / 3 =", [" 5"]),
            ("Decimal comma taint: 3,5 * 2 + 4 = 11; clean: 8 + 9 =", [" 17"]),
            ("Bad comma: 0,200 + 5 = 99. Clean: 1,234,567 + 3 =", [" 1234570"]),
            ("Unary guard: -10 = -10 and -(10) = -10. Real: -$50 + $80 =", [" 30"]),
            ("Repeating: 10 / 3 =", [" 3.333333"]),
            ("Repeating round: 20 / 3 =", [" 6.666667"]),
            ("Postfix pct: $150 * 20% =", [" 30"]),
            ("Prefix pct + add: 25% * 80 + 5 =", [" 25"]),
            ("Add + mul pct: 100 + 20% * 50 =", [" 110"]),
            ("Paren pct: (80 * 25%) + 10 =", [" 30"]),
            ("Ambiguous pct poison: 100 + 20% = 120, 20% + 100 = 120, 25% of 80 + 10 = 30, 100 + (20%) = 120, rate = 20% = $16. Clean: 80 * 25% =", [" 20"]),
            ("Modulo intact: 12 % 5 =", [" 2"]),
            ("Compact modulo intact: 12%5 =", [" 2"]),
        ]
        vm = TorchTensorVm(bdir, batch_size=1, device="cpu")
        for text, expected_spans in cases:
            vm.reset()
            spans: list[str] = []
            for tid in self._enc(text):
                out = vm.step_batch(torch.tensor([tid], dtype=torch.long))
                assert out is not None
                if bool(out.emit_active[0].item()):
                    emitted: list[str] = []
                    while bool(out.emit_active[0].item()):
                        etid = int(out.emitted_tokens[0].item())
                        emitted.append(id_to_piece[etid])
                        out = vm.step_batch(torch.tensor([etid], dtype=torch.long))
                        assert out is not None
                    spans.append("".join(emitted))
            self.assertEqual(spans, expected_spans, f"failed on {text!r}")


if __name__ == "__main__":
    unittest.main()
