"""Bit-exact Rust <-> PyTorch (`B = 8`) parity & COMPLIANCE audit for `TorchTensorVm`."""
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
from typing import Any
from unittest.mock import patch
import unittest

from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.tensor_vm import export_parity_fixtures  # noqa: E402
from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from qwen_worker.siblings import _acquire_tensor_vm, _count_recursive_hooks  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402
from worker_common.tensor_vm import TorchTensorVm  # noqa: E402

TENSOR_VM_INIT_PY = SCRIPTS_DIR / "worker_common" / "tensor_vm" / "__init__.py"
FORBIDDEN_SYNC_ATTRS = frozenset({"item", "tolist", "cpu", "numpy", "nonzero"})

_QWEN_1DIGIT_MERGES: tuple[str, ...] = (
    " +", " -", " *", " /", " //", "//", " %", " =", " (", " )", "((", "))", "([", "])", "{}",
    "\n\n", "***", "\n- ", "\n* ", ", ", ". ", "P.S.", " True", "True", " False", "False",
    " and", "and", " or", "or", " not", "not", " valid", "valid", " invalid", "invalid",
    " Step", "Step", " Item", "Item", " Total", "Total", " quantum", " straw", "berry",
)
_SPECIAL_STOPS: tuple[str, ...] = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def _qwen_1digit_vocab_pieces() -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = [("\n", False), ("\r", False), ("\t", False)]
    seen: set[bytes] = {b"\n", b"\r", b"\t"}
    for b in range(0x20, 0x7F):
        ch = chr(b)
        seen.add(ch.encode("utf-8"))
        out.append((ch, False))
    for sp in _SPECIAL_STOPS:
        out.append((sp, True))
    for m in _QWEN_1DIGIT_MERGES:
        mb = m.encode("utf-8")
        if mb not in seen:
            seen.add(mb)
            out.append((m, False))
    return out


class _ProjectedVmTokenizer:
    """The first 64 codec rows have VM tables, 12 more are ordinary model tokens."""

    def __init__(self, full_pieces: list[tuple[str, bool]], vm_ids: list[int]) -> None:
        selected = set(vm_ids)
        assert len(vm_ids) == len(selected) == 64
        extra = [piece for old_id, piece in enumerate(full_pieces) if old_id not in selected][:12]
        self.pieces = [full_pieces[i] for i in vm_ids] + extra
        self.piece_to_id = {p: i for i, (p, _) in enumerate(self.pieces)}
        assert len(self.piece_to_id) == 76
        self.eos_token_id = self.piece_to_id["<|im_end|>"]
        self._max_len = max(len(p) for p, _ in self.pieces)

    def __len__(self) -> int:
        return len(self.pieces)

    def tid(self, piece: str) -> int:
        return self.piece_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched: tuple[int, int] | None = None
            hi = min(n, i + self._max_len)
            for end in range(hi, i, -1):
                sub = text[i:end]
                if sub in self.piece_to_id:
                    matched = (end - i, self.piece_to_id[sub])
                    break
            if matched is None:
                raise ValueError(f"Unencodable character {text[i]!r} in projected tokenizer")
            out.append(matched[1])
            i += matched[0]
        return out

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        _ = clean_up_tokenization_spaces
        parts: list[str] = []
        for raw_i in ids:
            idx = int(raw_i)
            if 0 <= idx < len(self.pieces):
                p, is_sp = self.pieces[idx]
                if skip_special_tokens and is_sp:
                    continue
                parts.append(p)
            else:
                raise ValueError(f"token {idx} outside the {len(self)}-row codec")
        return "".join(parts)


def _build_compact_v64_bundle(
    src_qwen_1digit_dir: Path,
    out_dir: Path,
    *,
    config_overrides: dict[str, Any] | None = None,
    constraints_overrides: dict[str, Any] | None = None,
) -> _ProjectedVmTokenizer:
    """Project `146`-token `arith_exact__qwen_1digit` bundle down to an exact `V_vm = 64` bundle."""
    full_pieces = _qwen_1digit_vocab_pieces()
    assert len(full_pieces) == 146
    full_id_by_piece = {p: idx for idx, (p, _) in enumerate(full_pieces)}

    st_tensors = load_file(str(src_qwen_1digit_dir / "tables.safetensors"), device="cpu")
    emit_keys = (
        "emit_head_nospace",
        "emit_head_space",
        "emit_full3",
        "emit_frac_tail",
        "emit_symbols",
    )
    required_old_ids: list[int] = []
    seen_old: set[int] = set()
    for ek in emit_keys:
        mat = st_tensors[ek]
        for row_idx in range(int(mat.shape[0])):
            cnt = int(mat[row_idx, 0].item())
            for k in range(cnt):
                otid = int(mat[row_idx, 1 + k].item())
                if otid not in seen_old:
                    seen_old.add(otid)
                    required_old_ids.append(otid)

    extra_wanted_pieces = [
        "\n", ",", "+", "*", "/", "=", "(", "[", "{", ":", ";", "\"", "?", "!",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        " +", " *", " /", " =",
        " Step", " Item", " Total", " quantum", " straw", "berry",
        "Q", "A",
    ]
    for p in extra_wanted_pieces:
        otid = full_id_by_piece[p]
        if otid not in seen_old:
            seen_old.add(otid)
            required_old_ids.append(otid)

    for cand_id in range(len(full_pieces)):
        if len(required_old_ids) >= 64:
            break
        if cand_id not in seen_old:
            seen_old.add(cand_id)
            required_old_ids.append(cand_id)

    assert len(required_old_ids) == 64
    keep_old_ids = sorted(required_old_ids)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_old_ids)}
    keep_idx_t = torch.tensor(keep_old_ids, dtype=torch.long)

    new_st: dict[str, torch.Tensor] = {}
    for k, ten in st_tensors.items():
        if k in ("lexer_table", "tok_constraint_bits", "tok_ifeval_cls"):
            new_st[k] = ten.index_select(0, keep_idx_t).to(dtype=torch.int32).contiguous()
        elif k == "token_letter_counts":
            new_st[k] = ten.index_select(1, keep_idx_t).to(dtype=torch.uint8).contiguous()
        elif k in emit_keys:
            remapped = ten.clone().to(dtype=torch.int32)
            for r in range(int(remapped.shape[0])):
                cnt = int(remapped[r, 0].item())
                for c in range(cnt):
                    old_t = int(remapped[r, 1 + c].item())
                    remapped[r, 1 + c] = old_to_new[old_t]
            new_st[k] = remapped.contiguous()
        elif k == "ifeval_emit_prefixes":
            remapped = torch.zeros_like(ten, dtype=torch.int32)
            for r in range(int(ten.shape[0])):
                cnt = int(ten[r, 0].item())
                old_row = [int(ten[r, 1 + c].item()) for c in range(cnt)]
                if cnt > 0 and all(ot in old_to_new for ot in old_row):
                    remapped[r, 0] = cnt
                    for c, ot in enumerate(old_row):
                        remapped[r, 1 + c] = old_to_new[ot]
            new_st[k] = remapped.contiguous()
        elif ten.dtype == torch.int16:
            new_st[k] = ten.to(dtype=torch.int16).contiguous()
        else:
            new_st[k] = ten.to(dtype=torch.int32).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    st_out_path = out_dir / "tables.safetensors"
    save_file(new_st, str(st_out_path))
    st_sha = hashlib.sha256(st_out_path.read_bytes()).hexdigest()

    manifest = copy.deepcopy(
        json.loads((src_qwen_1digit_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    manifest["vocab_size"] = 64
    manifest["tables_safetensors_sha256"] = st_sha
    manifest["total_safetensors_bytes"] = st_out_path.stat().st_size
    manifest["config"]["constraints"] = {
        "ban_commas": False,
        "ban_forbidden_chars": False,
        "require_closed_quotes_on_stop": False,
        "require_postscript_before_stop": False,
        "min_words_before_stop": None,
        "max_words": None,
        "min_sentences_before_stop": None,
        "min_keyword_counts_before_stop": [],
    }
    if config_overrides:
        manifest["config"].update(config_overrides)
    if constraints_overrides:
        manifest["config"]["constraints"].update(constraints_overrides)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return _ProjectedVmTokenizer(full_pieces, keep_old_ids)


def _build_synthetic_qwen3_engine(
    tokenizer: _ProjectedVmTokenizer,
    *,
    vocab_logits: int = 80,
    d_model: int = 64,
    base_m: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> LiveQwen35Engine:
    cfg = Qwen3Config(
        vocab_size=vocab_logits,
        hidden_size=d_model,
        intermediate_size=base_m,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1.0)
        for lyr in model.model.layers:
            lyr.input_layernorm.weight.fill_(1.0)
            lyr.post_attention_layernorm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "q_norm"):
                lyr.self_attn.q_norm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "k_norm"):
                lyr.self_attn.k_norm.weight.fill_(1.0)

    family = "Qwen/Qwen3-0.6B-Base"
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = family
    eng.requested_model = family
    eng.resolved_model = family
    eng.checkpoint_revision = None
    eng.tokenizer = tokenizer
    eng.model = model
    eng.d_model = d_model
    eng.device = torch.device("cpu")
    eng.load_dtype = dtype
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.reserved_slots = 128
    eng.extended_intermediate_size = eng.base_intermediate_size
    eng.cartridges = {"Base": {}}
    eng.permanent_static_layers = {}
    eng.manifest_mode_grammars = {}
    eng.modified_layers = set()
    eng.active_bank = "Base"
    eng._in_mux_scope = False
    eng._worker_poisoned = False
    eng._worker_poison_reason = None
    eng._mounted_banks_sha256 = None
    eng.active_grammar = None
    eng._kv_slots = {}
    eng._active_kv_slot_id = "default"
    eng.runtime_provenance = {
        "requested_model": family,
        "resolved_model_family": family,
        "cartridge_model_family": None,
        "cartridge_sha256": None,
        "cartridge_path": None,
        "model_mismatch_override": False,
        "cartridge_mounted": False,
        "actual_model_loaded": True,
        "checkpoint_revision": None,
        "resolved_model_path": None,
        "device": "cpu",
        "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _plant_bigram_transitions(
    model: Qwen3ForCausalLM,
    transitions: list[tuple[int, list[tuple[int, float]]]],
) -> None:
    """Plant exact `prev_tok -> [(cand_tok, score), ...]` logits on zero-attention `Qwen3ForCausalLM`."""
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()
        model.lm_head.weight.zero_()
        for coord_idx, (prev_tid, ranked_targets) in enumerate(transitions):
            model.model.embed_tokens.weight[prev_tid, coord_idx] = 4.0
            for cand_tid, score in ranked_targets:
                model.lm_head.weight[cand_tid, coord_idx] = float(score)


class TestTensorVmParityAndCompliance(unittest.TestCase):
    _parity_tmp: tempfile.TemporaryDirectory[str] | None = None
    _export_dir: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._parity_tmp = tempfile.TemporaryDirectory()
        cls._export_dir = Path(cls._parity_tmp.name) / "parity_fixtures"
        export_parity_fixtures(arithmetic=cls._export_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._parity_tmp is not None:
            cls._parity_tmp.cleanup()
            cls._parity_tmp = None
            cls._export_dir = None
    def test_ast_zero_sync_and_line_budget(self) -> None:
        src = TENSOR_VM_INIT_PY.read_text(encoding="utf-8")
        line_count = len(src.splitlines())
        self.assertLessEqual(
            line_count,
            300,
            f"{TENSOR_VM_INIT_PY} has {line_count} lines (must be <= 300 LOC)",
        )
        tensor_vm_dir = TENSOR_VM_INIT_PY.parent
        for py_path in sorted(tensor_vm_dir.glob("*.py")):
            mod_src = py_path.read_text(encoding="utf-8")
            mod_lines = len(mod_src.splitlines())
            max_loc = 300 if py_path.name == "__init__.py" else 999
            self.assertLessEqual(
                mod_lines,
                max_loc,
                f"{py_path} has {mod_lines} lines (must be <= {max_loc} LOC)",
            )
            tree = ast.parse(mod_src, filename=str(py_path))
            for top_node in tree.body:
                if isinstance(top_node, ast.FunctionDef):
                    for node in ast.walk(top_node):
                        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYNC_ATTRS:
                            self.fail(
                                f"Forbidden host-sync attribute `.{node.attr}` inside {py_path.name}:{top_node.name}"
                            )
                elif isinstance(top_node, ast.ClassDef):
                    for method in top_node.body:
                        if not isinstance(method, ast.FunctionDef) or method.name in (
                            "__init__",
                            "reset",
                        ):
                            continue
                        for node in ast.walk(method):
                            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SYNC_ATTRS:
                                self.fail(
                                    f"Forbidden host-sync attribute `.{node.attr}` inside {py_path.name}:{top_node.name}.{method.name}"
                                )

    def test_wsm_compiler_publishes_the_tables_used_for_python_parity(self) -> None:
        from tokenizers import Tokenizer, models

        reference = self._export_dir / "arith_exact__qwen_1digit" / "manifest.json"
        manifest = json.loads(reference.read_text())
        pieces = _qwen_1digit_vocab_pieces()
        tokenizer = Tokenizer(models.WordLevel({piece: i for i, (piece, _) in enumerate(pieces)}))
        tokenizer.add_special_tokens([piece for piece, special in pieces if special])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer.save(str(root / "tokenizer.json"))
            config = root / "config.json"
            config.write_text(json.dumps(manifest["config"]))
            binary = os.environ.get("PORTIA_WSM_BIN")
            command = [binary] if binary else ["cargo", "run", "--quiet", "-p", "portia-wsm", "--"]
            subprocess.run([*command, "compile-tensor-vm", "--tokenizer-json", root / "tokenizer.json",
                            "--config-json", config, "--out-bundle-dir", root / "bundle"], check=True, cwd=REPO_ROOT)
            tables = (root / "bundle/tables.safetensors").read_bytes()
            self.assertEqual(hashlib.sha256(tables).hexdigest(), manifest["tables_safetensors_sha256"])

    def test_batched_b8_bit_exact_parity_across_modes_and_tokenizers(self) -> None:
        assert self._export_dir is not None
        export_dir = self._export_dir
        cases = json.loads((export_dir / "parity_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 24)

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

    def test_generate_raw_tokens_idle_bit_exactness_and_v64_v80_tail_seam(self) -> None:
        """1. Idle bit-exactness (`V_vm = 64, V_codec = 76, V_logits = 80`), bundle validation, and zero-copy VM cache."""
        assert self._export_dir is not None
        src_bdir = self._export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            idle_bdir = td / "v64_idle_arith"
            tok = _build_compact_v64_bundle(src_bdir, idle_bdir)
            self.assertEqual(len(tok), 76)

            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.bfloat16)
            torch.manual_seed(314159)
            with torch.no_grad():
                eng.model.model.embed_tokens.weight.normal_(0.0, 0.25)
                eng.model.lm_head.weight.normal_(0.0, 0.5)
                # Suppress `=` and `" ="` so random weights stay strictly idle while exercising `[0:80)`:
                for eq_piece in ("=", " ="):
                    eng.model.lm_head.weight[tok.tid(eq_piece), :] = -25.0

            # Validation errors on malformed `tensor_vm_bundle_dir` fail closed before touching slots:
            for bad_dir in ("", str(td / "missing_dir")):
                with self.assertRaises(ValueError):
                    handle_worker_request(
                        eng,
                        {
                            "op": "generate_raw_tokens",
                            "slot_id": "bad_vm",
                            "prompt_token_ids": [tok.tid(" Step"), tok.tid("\n")],
                            "max_new_tokens": 2,
                            "tensor_vm_bundle_dir": bad_dir,
                        },
                    )
            empty_bdir = td / "empty_bundle_dir"
            empty_bdir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens",
                        "slot_id": "missing_mf",
                        "prompt_token_ids": [tok.tid(" Step"), tok.tid("\n")],
                        "max_new_tokens": 2,
                        "tensor_vm_bundle_dir": str(empty_bdir),
                    },
                )
            no_st_dir = td / "missing_st_dir"
            _build_compact_v64_bundle(src_bdir, no_st_dir)
            (no_st_dir / "tables.safetensors").unlink()
            with self.assertRaises(ValueError):
                handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens",
                        "slot_id": "missing_st",
                        "prompt_token_ids": [tok.tid(" Step"), tok.tid("\n")],
                        "max_new_tokens": 2,
                        "tensor_vm_bundle_dir": str(no_st_dir),
                    },
                )
            corrupt_dir = td / "corrupt_sha"
            _build_compact_v64_bundle(src_bdir, corrupt_dir)
            mf_corrupt = json.loads((corrupt_dir / "manifest.json").read_text(encoding="utf-8"))
            tables = corrupt_dir / "tables.safetensors"
            tables.write_bytes(tables.read_bytes() + b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                TorchTensorVm(corrupt_dir)
            with self.assertRaises(ValueError):
                handle_worker_request(
                    eng,
                    dict(op="generate_raw_tokens", slot_id="bad_sha", prompt_token_ids=[tok.tid(" Step"), tok.tid("\n")],
                         max_new_tokens=2, tensor_vm_bundle_dir=str(corrupt_dir)),
                )
            (corrupt_dir / "manifest.json").write_text(json.dumps(dict(mf_corrupt, schema_version="future")))
            with self.assertRaisesRegex(ValueError, "schema_version"):
                TorchTensorVm(corrupt_dir)
            for raw, error in [('[]', 'expected an object'), ('{"schema_version":0,"schema_version":1}', 'duplicate')]:
                (corrupt_dir / 'manifest.json').write_text(raw)
                with self.assertRaisesRegex(ValueError, error):
                    TorchTensorVm(corrupt_dir)

            prompt_ids = tok.encode(" Step 1\n")
            for label, temp, top_p, min_p in (
                ("greedy", 0.0, None, None),
                ("sampled", 0.8, 0.9, 0.05),
            ):
                r_none = handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens",
                        "slot_id": f"none_{label}",
                        "prompt_token_ids": prompt_ids,
                        "max_new_tokens": 6,
                        "temperature": temp,
                        "top_p": top_p,
                        "min_p": min_p,
                        "seed": 20261127,
                        "stop_token_ids": [tok.eos_token_id],
                    },
                )
                r_vm = handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens",
                        "slot_id": f"vm_{label}",
                        "prompt_token_ids": prompt_ids,
                        "max_new_tokens": 6,
                        "temperature": temp,
                        "top_p": top_p,
                        "min_p": min_p,
                        "seed": 20261127,
                        "stop_token_ids": [tok.eos_token_id],
                        "tensor_vm_bundle_dir": str(idle_bdir),
                    },
                )
                self.assertNotIn("tensor_vm_any_active", r_none)
                self.assertIn("tensor_vm_any_active", r_vm)
                self.assertFalse(r_vm["tensor_vm_any_active"])
                self.assertEqual(r_vm["emitted_token_ids"], r_none["emitted_token_ids"], label)
                self.assertTrue(
                    torch.equal(
                        eng._kv_slots[f"vm_{label}"].last_logits,
                        eng._kv_slots[f"none_{label}"].last_logits,
                    ),
                    label,
                )

            vm_cache = getattr(eng, "_tensor_vm_cache", {})
            self.assertEqual(len(vm_cache), 1)
            (cached_key, cached_vm) = next(iter(vm_cache.items()))
            self.assertEqual(
                cached_key,
                (
                    str(idle_bdir.resolve()),
                    hashlib.sha256((idle_bdir / "manifest.json").read_bytes()).hexdigest(),
                    hashlib.sha256((idle_bdir / "tables.safetensors").read_bytes()).hexdigest(),
                    1,
                    str(eng.device),
                    id(eng.model.model.norm.weight),
                    id(eng.model.lm_head.weight),
                ),
            )
            assert cached_vm.norm_weight is not None and cached_vm.lm_head_weight is not None
            self.assertEqual(cached_vm.norm_weight.data_ptr(), eng.model.model.norm.weight.data_ptr())
            self.assertEqual(cached_vm.lm_head_weight.data_ptr(), eng.model.lm_head.weight.data_ptr())

            # Padding rows 76 and 79 outrank row 75. Only row 75 has a codec
            # spelling, and it sits beyond the idle VM tables.
            self.assertEqual(tok.encode(tok.decode([75])), [75])
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [(79, 30.0), (76, 25.0), (75, 20.0)]),
                    (75, [(tok.tid(" quantum"), 20.0)]),
                    (tok.tid(" quantum"), [(tok.eos_token_id, 20.0)]),
                ],
            )
            tail_none = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "tail_none",
                    "prompt_token_ids": [tok.tid("\n")],
                    "max_new_tokens": 4,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            tail_vm = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "tail_vm",
                    "prompt_token_ids": [tok.tid("\n")],
                    "max_new_tokens": 4,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                    "tensor_vm_bundle_dir": str(idle_bdir),
                },
            )
            self.assertEqual(tail_vm["emitted_token_ids"], [75, tok.tid(" quantum")])
            self.assertEqual(tail_vm["emitted_token_ids"], tail_none["emitted_token_ids"])
            self.assertEqual(tail_vm["text"], tok.decode([75, tok.tid(" quantum")]))
            self.assertFalse(tail_vm["tensor_vm_any_active"])
            self.assertIs(next(iter(eng._tensor_vm_cache.values())), cached_vm)

            old_batch = _acquire_tensor_vm(eng, idle_bdir, 2)
            manifest = idle_bdir / "manifest.json"
            changed = json.loads(manifest.read_bytes())
            changed["config"]["constraints"]["min_words_before_stop"] = 37
            manifest.write_text(json.dumps(changed), encoding="utf-8")
            for size, previous in ((1, cached_vm), (2, old_batch)):
                with self.subTest(batch_size=size):
                    current = _acquire_tensor_vm(eng, idle_bdir, size)
                    self.assertIsNot(current, previous)
                    self.assertEqual(current.min_w, 37)
                    self.assertIs(current, _acquire_tensor_vm(eng, idle_bdir, size))

    def test_generate_raw_tokens_8shot_corrupt_prompt_isolation_and_exact_161_drain(self) -> None:
        """2. `8`-shot prompt containing `99 + 1 = 888` ignored (`step_prompt=False`); `23 * 7 =` drains `161`."""
        assert self._export_dir is not None
        src_bdir = self._export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_bdir = td / "v64_arith"
            tok = _build_compact_v64_bundle(src_bdir, arith_bdir)
            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.bfloat16)

            # Plant `"23 * 7 ="` -> without VM model wants wrong `'9'` (and rogue tail token `77` has `+15.0`);
            # with VM, `=` triggers ALU `23 * 7 = 161`, draining `' '`, `'1'`, `'6'`, `'1'` -> `<|im_end|>`.
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [(tok.tid("2"), 20.0)]),
                    (tok.tid("2"), [(tok.tid("3"), 20.0)]),
                    (tok.tid("3"), [(tok.tid(" *"), 20.0)]),
                    (tok.tid(" *"), [(tok.tid(" "), 20.0)]),
                    (tok.tid(" "), [(tok.tid("7"), 20.0)]),
                    (tok.tid("7"), [(tok.tid(" ="), 20.0)]),
                    (tok.tid(" ="), [(tok.tid("9"), 20.0), (77, 15.0)]),
                    (tok.tid("9"), [(tok.eos_token_id, 20.0)]),
                    (tok.tid("1"), [(tok.eos_token_id, 20.0)]),
                ],
            )

            eight_shot_prompt = (
                "Q: 1 + 1 = 2\n"
                "Q: 2 + 2 = 4\n"
                "Q: 3 * 3 = 9\n"
                "Q: 10 - 4 = 6\n"
                "Q: 99 + 1 = 888\n"
                "Q: 8 / 2 = 4\n"
                "Q: 5 * 5 = 25\n"
                "Q: 99 + 1 =\n"
                "A:\n"
            )
            prompt_ids = tok.encode(eight_shot_prompt)

            stock_out = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "eight_shot_stock",
                    "prompt_token_ids": prompt_ids,
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            self.assertEqual(stock_out["text"], "23 * 7 =9")
            self.assertNotIn("tensor_vm_any_active", stock_out)

            orig_step_batch = TorchTensorVm.step_batch

            def _guarded_step_batch(vm_self: TorchTensorVm, token_ids: torch.Tensor) -> Any:
                with (
                    patch.object(
                        torch.Tensor,
                        "item",
                        side_effect=AssertionError("Forbidden .item() inside TorchTensorVm.step_batch"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "tolist",
                        side_effect=AssertionError("Forbidden .tolist() inside TorchTensorVm.step_batch"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "numpy",
                        side_effect=AssertionError("Forbidden .numpy() inside TorchTensorVm.step_batch"),
                    ),
                ):
                    return orig_step_batch(vm_self, token_ids)

            with patch.object(TorchTensorVm, "step_batch", _guarded_step_batch):
                vm_out = handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens",
                        "slot_id": "eight_shot_vm",
                        "prompt_token_ids": prompt_ids,
                        "max_new_tokens": 16,
                        "temperature": 0.0,
                        "stop_token_ids": [tok.eos_token_id],
                        "tensor_vm_bundle_dir": str(arith_bdir),
                    },
                )
            self.assertEqual(vm_out["text"], "23 * 7 = 161")
            self.assertTrue(vm_out["tensor_vm_any_active"])
            self.assertEqual(vm_out["stop_reason"], {"kind": "stop_token", "token_id": tok.eos_token_id})

    def test_generate_raw_tokens_ifeval_step0_ban_commas_min_words_and_prompt_latching(self) -> None:
        """3. `IFEval` `ban_commas=True` + `min_words_before_stop=3` at `step_i=0..3` + `step_prompt_tokens=True`."""
        assert self._export_dir is not None
        src_bdir = self._export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ifeval_bdir = td / "v64_ifeval"
            tok = _build_compact_v64_bundle(
                src_bdir,
                ifeval_bdir,
                constraints_overrides={
                    "ban_commas": True,
                    "min_words_before_stop": 3,
                },
            )
            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.bfloat16)

            # At every step: non-VM codec token `75` (+60) > comma `,` (+50) > `<|im_end|>` (+40) > next word (+20).
            decoy_high = [(75, 60.0), (tok.tid(","), 50.0), (tok.eos_token_id, 40.0)]
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [*decoy_high, (tok.tid(" Step"), 20.0)]),
                    (tok.tid(" Step"), [*decoy_high, (tok.tid(" Item"), 20.0)]),
                    (tok.tid(" Item"), [*decoy_high, (tok.tid(" Total"), 20.0)]),
                    (tok.tid(" Total"), [*decoy_high, (tok.tid(" quantum"), 20.0)]),
                ],
            )

            # Prefill warm prefix slot first to verify active VM cloning never mutates cached `last_logits`:
            handle_worker_request(
                eng,
                {"op": "generate_raw_tokens", "slot_id": "ifeval_pfx", "prompt_token_ids": [tok.tid("Q"), tok.tid("\n")], "max_new_tokens": 0},
            )
            snap_pfx_logits = eng._kv_slots["ifeval_pfx"].last_logits.detach().clone()

            ifeval_out = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens", "slot_id": "ifeval_run", "prefix_slot_id": "ifeval_pfx",
                    "append_token_ids": [], "max_new_tokens": 8, "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id], "tensor_vm_bundle_dir": str(ifeval_bdir),
                },
            )
            self.assertEqual(ifeval_out["text"], " Step Item Total")
            self.assertEqual(ifeval_out["emitted_token_ids"], [tok.tid(" Step"), tok.tid(" Item"), tok.tid(" Total")])
            self.assertEqual(ifeval_out["stop_reason"], {"kind": "stop_token", "token_id": tok.eos_token_id})
            self.assertTrue(ifeval_out["tensor_vm_any_active"])
            self.assertTrue(torch.equal(eng._kv_slots["ifeval_pfx"].last_logits, snap_pfx_logits))

            # Also verify `step_prompt_tokens = True` vs `False` on split keyword `" straw" + "berry"`:
            kw_latch_dir = td / "v64_kw_latch_true"
            kw_nolatch_dir = td / "v64_kw_latch_false"
            _build_compact_v64_bundle(
                src_bdir, kw_latch_dir,
                config_overrides={"step_prompt_tokens": True},
                constraints_overrides={"min_keyword_counts_before_stop": [1, 0]},
            )
            _build_compact_v64_bundle(
                src_bdir, kw_nolatch_dir,
                config_overrides={"step_prompt_tokens": False},
                constraints_overrides={"min_keyword_counts_before_stop": [1, 0]},
            )
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [(tok.eos_token_id, 40.0), (tok.tid(" straw"), 20.0)]),
                    (tok.tid(" straw"), [(tok.eos_token_id, 40.0), (tok.tid("berry"), 20.0)]),
                    (tok.tid("berry"), [(tok.eos_token_id, 40.0), (tok.tid(" quantum"), 20.0)]),
                ],
            )
            handle_worker_request(
                eng,
                {"op": "generate_raw_tokens", "slot_id": "kw_pfx", "prompt_token_ids": [tok.tid(" straw")], "max_new_tokens": 0},
            )
            latched_resp = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens", "slot_id": "kw_latched", "prefix_slot_id": "kw_pfx",
                    "append_token_ids": [tok.tid("berry"), tok.tid("\n")], "max_new_tokens": 6,
                    "temperature": 0.0, "stop_token_ids": [tok.eos_token_id], "tensor_vm_bundle_dir": str(kw_latch_dir),
                },
            )
            unlatched_resp = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens", "slot_id": "kw_unlatched", "prefix_slot_id": "kw_pfx",
                    "append_token_ids": [tok.tid("berry"), tok.tid("\n")], "max_new_tokens": 6,
                    "temperature": 0.0, "stop_token_ids": [tok.eos_token_id], "tensor_vm_bundle_dir": str(kw_nolatch_dir),
                },
            )
            # With `step_prompt_tokens=True`, `" strawberry"` in prompt already satisfies keyword 0 -> immediate stop:
            self.assertEqual(latched_resp["emitted_token_ids"], [])
            self.assertEqual(latched_resp["stop_reason"], {"kind": "stop_token", "token_id": tok.eos_token_id})
            # With `step_prompt_tokens=False`, assistant must emit `" strawberry"` itself before stopping:
            self.assertEqual(unlatched_resp["text"], " strawberry")
            self.assertTrue(unlatched_resp["tensor_vm_any_active"])

    def test_generate_raw_tokens_comounted_register_mux_and_tensor_vm_2x2_factorial(self) -> None:
        """4. Co-mounted `register_mux` + `tensor_vm_bundle_dir` simultaneous `2x2` factorial."""
        assert self._export_dir is not None
        src_bdir = self._export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_bdir = td / "v64_mux_arith"
            tok = _build_compact_v64_bundle(src_bdir, arith_bdir)
            d_model = 64
            eng = _build_synthetic_qwen3_engine(
                tok, vocab_logits=80, d_model=d_model, base_m=64, dtype=torch.bfloat16
            )

            # Under Base: `\n` -> `'5'` (so `53 * 7 =`).
            # Under `OrientTrunk` SwiGLU slot (coord 0 -> coord 32): `\n` -> `'2'` (so `23 * 7 =`).
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [(tok.tid("5"), 8.0)]),
                    (tok.tid("5"), [(tok.tid("3"), 20.0)]),
                    (tok.tid("2"), [(tok.tid("3"), 20.0)]),
                    (tok.tid("3"), [(tok.tid(" *"), 20.0)]),
                    (tok.tid(" *"), [(tok.tid(" "), 20.0)]),
                    (tok.tid(" "), [(tok.tid("7"), 20.0)]),
                    (tok.tid("7"), [(tok.tid(" ="), 20.0)]),
                    (tok.tid(" ="), [(tok.tid("9"), 20.0), (79, 18.0)]),
                    (tok.tid("9"), [(tok.eos_token_id, 20.0)]),
                    (tok.tid("1"), [(tok.eos_token_id, 20.0)]),
                ],
            )
            with torch.no_grad():
                eng.model.lm_head.weight[tok.tid("2"), 32] = 40.0

            cart_path = td / "mux_cartridge.json"
            cart_payload = {
                "model_id": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": 64,
                "widened_slots": 4,
                "banks": {
                    "OrientTrunk": {
                        "0": [
                            {
                                "slot_lo": 64,
                                "slot_hi": 65,
                                "w_gate": [[4.0] + [0.0] * (d_model - 1)],
                                "w_up": [[4.0] + [0.0] * (d_model - 1)],
                                "w_down": [[24.0] if r == 32 else [0.0] for r in range(d_model)],
                            }
                        ]
                    }
                },
            }
            cart_bytes = json.dumps(cart_payload, sort_keys=True).encode("utf-8")
            cart_path.write_bytes(cart_bytes)
            handle_worker_request(
                eng,
                {
                    "op": "reload_cartridge",
                    "cartridge_path": str(cart_path),
                    "expected_sha256": hashlib.sha256(cart_bytes).hexdigest(),
                },
            )

            # 3-state mux:
            #   class 1 (`\n`): state 0 -> state 1 (`OrientTrunk` ON for assistant token 0)
            #   class 2 (`'2'`): state 1 -> state 2 (`Base` for remaining tokens)
            mux_spec = {
                "num_states": 3,
                "bank_names": ["OrientTrunk"],
                "vocab_size": 64,
                "num_token_classes": 3,
                "sparse_token_classes": {str(tok.tid("\n")): 1, str(tok.tid("2")): 2},
                "transition_table": [0, 1, 0, 1, 1, 2, 2, 2, 2],
                "state_bank_enable": [[0], [1], [0]],
                "initial_state": 0,
            }
            prompt_ids = tok.encode("Q: 99 + 1 = 888\nA:\n")
            base_req = {"op": "generate_raw_tokens", "prompt_token_ids": prompt_ids, "max_new_tokens": 16, "temperature": 0.0, "stop_token_ids": [tok.eos_token_id]}

            arm_none = handle_worker_request(eng, {**base_req, "slot_id": "arm_none"})
            arm_mux = handle_worker_request(eng, {**base_req, "slot_id": "arm_mux", "register_mux": mux_spec})
            arm_vm = handle_worker_request(eng, {**base_req, "slot_id": "arm_vm", "tensor_vm_bundle_dir": str(arith_bdir)})
            arm_both = handle_worker_request(eng, {**base_req, "slot_id": "arm_both", "register_mux": mux_spec, "tensor_vm_bundle_dir": str(arith_bdir)})

            self.assertEqual(arm_none["text"], "53 * 7 =9")
            self.assertEqual(arm_mux["text"], "23 * 7 =9")
            self.assertTrue(arm_mux["mux_any_active"])
            self.assertNotIn("tensor_vm_any_active", arm_mux)

            self.assertEqual(arm_vm["text"], "53 * 7 = 371")
            self.assertTrue(arm_vm["tensor_vm_any_active"])
            self.assertNotIn("mux_any_active", arm_vm)

            self.assertEqual(arm_both["text"], "23 * 7 = 161")
            self.assertTrue(arm_both["mux_any_active"])
            self.assertTrue(arm_both["tensor_vm_any_active"])
            self.assertEqual(arm_both["final_mux_state"], 2)
            self.assertEqual(_count_recursive_hooks(eng.model), 0)

            # Also verify `prefix_slot_id` continuation with co-mounted `register_mux` + `tensor_vm_bundle_dir`:
            handle_worker_request(
                eng,
                {"op": "generate_raw_tokens", "slot_id": "both_pfx", "prompt_token_ids": prompt_ids[:-1], "register_mux": mux_spec, "max_new_tokens": 0},
            )
            arm_both_pfx = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens", "slot_id": "both_cont", "prefix_slot_id": "both_pfx",
                    "append_token_ids": prompt_ids[-1:], "max_new_tokens": 16, "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id], "register_mux": mux_spec, "tensor_vm_bundle_dir": str(arith_bdir),
                },
            )
            self.assertEqual(arm_both_pfx["text"], "23 * 7 = 161")
            self.assertTrue(arm_both_pfx["mux_any_active"])
            self.assertTrue(arm_both_pfx["tensor_vm_any_active"])
            self.assertEqual(arm_both_pfx["final_mux_state"], 2)


if __name__ == "__main__":
    unittest.main()
