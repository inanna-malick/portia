"""Parity, RoPE left-pad invariance, idle `0.0` float identity, `register_mux`, and delimiter-stop
tests for Phase-2 batched `generate_raw_tokens_batch` (`scripts/qwen_worker/batched_raw.py`)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest

from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen_worker.batched_raw import (  # noqa: E402
    _VM_STATE_ATTRS,
    _apply_tensor_vm_to_logits_batch,
    _prepare_tensor_vm_for_decode_batch,
)
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from qwen_worker.siblings import (  # noqa: E402
    _count_recursive_hooks,
    _prepare_tensor_vm_for_decode,
)
from tests.tensor_vm.test_tensor_vm_parity import (  # noqa: E402
    _ProjectedVmTokenizer,
    _build_compact_v64_bundle,
    _build_synthetic_qwen3_engine,
    _plant_bigram_transitions,
    _qwen_1digit_vocab_pieces,
)
from worker_common.banks import QwenStopReason  # noqa: E402
from worker_common.tensor_vm import TorchTensorVm  # noqa: E402


def _project_ifeval_universal_to_v64(
    src_ifeval_qwen_dir: Path,
    out_dir: Path,
) -> _ProjectedVmTokenizer:
    """Project `146`-token `ifeval_universal_direct__qwen_1digit` down to `V_vm = 64`."""
    full_pieces = _qwen_1digit_vocab_pieces()
    assert len(full_pieces) == 146
    id_by_piece = {p: idx for idx, (p, _) in enumerate(full_pieces)}
    st_tensors = load_file(str(src_ifeval_qwen_dir / "tables.safetensors"), device="cpu")

    wanted = [
        *list("abcdefghijklmnopqrstuvwxyz0123456789 ,.\n\"!?:;-Q"),
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        ", ",
        ". ",
        "\n\n",
        " Step",
        " Item",
        " Total",
        " quantum",
        " straw",
        "berry",
    ]
    keep_old: list[int] = []
    seen: set[int] = set()
    for p in wanted:
        if len(keep_old) >= 64:
            break
        oid = id_by_piece[p]
        if oid not in seen:
            seen.add(oid)
            keep_old.append(oid)
    for cand_id in range(len(full_pieces)):
        if len(keep_old) >= 64:
            break
        if cand_id not in seen:
            seen.add(cand_id)
            keep_old.append(cand_id)

    assert len(keep_old) == 64
    keep_sorted = sorted(keep_old)
    old_to_new = {o: n for n, o in enumerate(keep_sorted)}
    keep_idx_t = torch.tensor(keep_sorted, dtype=torch.long)

    emit_keys = (
        "emit_head_nospace",
        "emit_head_space",
        "emit_full3",
        "emit_frac_tail",
        "emit_symbols",
        "ifeval_emit_prefixes",
    )
    new_st: dict[str, torch.Tensor] = {}
    for k, ten in st_tensors.items():
        if k in ("lexer_table", "tok_constraint_bits", "tok_ifeval_cls"):
            new_st[k] = ten.index_select(0, keep_idx_t).to(dtype=torch.int32).contiguous()
        elif k == "token_letter_counts":
            new_st[k] = ten.index_select(1, keep_idx_t).to(dtype=torch.uint8).contiguous()
        elif k in emit_keys:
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
    st_path = out_dir / "tables.safetensors"
    save_file(new_st, str(st_path))
    st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

    manifest = copy.deepcopy(
        json.loads((src_ifeval_qwen_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    manifest["vocab_size"] = 64
    manifest["tables_safetensors_sha256"] = st_sha
    manifest["total_safetensors_bytes"] = st_path.stat().st_size
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return _ProjectedVmTokenizer(full_pieces, keep_sorted)


class TestBatchedRawTokens(unittest.TestCase):
    _tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    _arith_export_dir: Path | None = None
    _ifeval_export_dir: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        cls._tmp_dir = tempfile.TemporaryDirectory()
        base = Path(cls._tmp_dir.name)
        cls._arith_export_dir = base / "arith_fixtures"
        cls._ifeval_export_dir = base / "ifeval_fixtures"

        env_arith = dict(os.environ, PORTIA_EXPORT_TENSOR_VM_PARITY_DIR=str(cls._arith_export_dir))
        subprocess.run(
            [
                "cargo",
                "test",
                "--quiet",
                "-p",
                "portia-tensor-vm",
                "--test",
                "tensor_vm_proptest_suite",
                "export_parity_fixtures_when_env_set",
                "--",
                "--exact",
            ],
            cwd=str(REPO_ROOT),
            env=env_arith,
            check=True,
        )

        env_ifeval = dict(
            os.environ,
            PORTIA_EXPORT_IFEVAL_LATCH_PARITY_DIR=str(cls._ifeval_export_dir),
        )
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
            env=env_ifeval,
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def _assert_b4_matches_individual_b1(
        self,
        eng: Any,
        prompts: list[list[int]],
        *,
        max_new_tokens: int,
        stop_token_ids: list[int],
        tensor_vm_bundle_dir: str | None = None,
        register_mux: dict[str, Any] | None = None,
        temperature: float = 0.0,
        top_p: float | None = None,
        min_p: float | None = None,
        seed: int = 20261127,
        bank: str = "Base",
    ) -> dict[str, Any]:
        batch_req: dict[str, Any] = {
            "op": "generate_raw_tokens_batch",
            "prompts_token_ids": prompts,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "seed": seed,
            "stop_token_ids": stop_token_ids,
            "bank": bank,
        }
        if tensor_vm_bundle_dir is not None:
            batch_req["tensor_vm_bundle_dir"] = tensor_vm_bundle_dir
        if register_mux is not None:
            batch_req["register_mux"] = register_mux

        batch_resp = handle_worker_request(eng, batch_req)
        self.assertEqual(batch_resp["status"], "generated_raw_tokens_batch")
        items = batch_resp["items"]
        self.assertEqual(len(items), len(prompts))

        for b_idx, p_ids in enumerate(prompts):
            single_req: dict[str, Any] = {
                "op": "generate_raw_tokens",
                "slot_id": f"ref_single_{b_idx}",
                "prompt_token_ids": p_ids,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "min_p": min_p,
                "seed": seed,
                "stop_token_ids": stop_token_ids,
                "bank": bank,
            }
            if tensor_vm_bundle_dir is not None:
                single_req["tensor_vm_bundle_dir"] = tensor_vm_bundle_dir
            if register_mux is not None:
                single_req["register_mux"] = register_mux

            ref_resp = handle_worker_request(eng, single_req)
            got = items[b_idx]
            ctx = f"lane={b_idx} len={len(p_ids)} dtype={eng.load_dtype} temp={temperature}"
            self.assertEqual(got["emitted_token_ids"], ref_resp["emitted_token_ids"], ctx)
            self.assertEqual(got["text"], ref_resp["text"], ctx)
            self.assertEqual(got["stop_reason"], ref_resp["stop_reason"], ctx)
            self.assertEqual(got.get("raw_stop_token_id"), ref_resp.get("raw_stop_token_id"), ctx)
            self.assertEqual(got["seq_len_after"], ref_resp["seq_len_after"], ctx)
            self.assertEqual(got.get("tensor_vm_any_active"), ref_resp.get("tensor_vm_any_active"), ctx)
            self.assertEqual(got.get("final_mux_state"), ref_resp.get("final_mux_state"), ctx)
            self.assertEqual(got.get("mux_any_active"), ref_resp.get("mux_any_active"), ctx)
        return batch_resp

    def test_1_ragged_2_7_4_9_mixed_arith_idle_eos_parity_fp32_and_bf16(self) -> None:
        """Batched `B = 4` ragged `[2, 7, 4, 9]` (`V_vm = 64, V_codec = 76, V_logits = 80`) matches `4 x B = 1`
        token-for-token across `[idle (tail 75), 23*7=161, 9+8=17, early EOS]` in `fp32` and `bf16`."""
        assert self._arith_export_dir is not None
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_bdir = td / "v64_arith"
            tok = _build_compact_v64_bundle(src_arith, arith_bdir)
            self.assertEqual(len(tok), 76)
            self.assertEqual(tok.encode(tok.decode([75])), [75])

            for dtype in (torch.float32, torch.bfloat16):
                eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=dtype)
                # Transitions differentiated by prompt final token:
                # - Lane 0 (`len=2`, ends `"?"`): idle -> suppress padded row 79 and emit valid non-VM codec token 75 -> `" quantum"` -> EOS
                # - Lane 1 (`len=7`, ends `"\n"`): emits `"23 * 7 ="` -> ALU drains `" 161"` -> EOS
                # - Lane 2 (`len=4`, ends `":"`): emits `"9 +4 ="` -> ALU drains `" 13"` -> continues identically to B=1
                # - Lane 3 (`len=9`, ends `"!"`): immediate `<|im_end|>` on step 0
                _plant_bigram_transitions(
                    eng.model,
                    [
                        (tok.tid("?"), [(79, 30.0), (76, 28.0), (75, 22.0)]),
                        (75, [(tok.tid(" quantum"), 22.0)]),
                        (tok.tid(" quantum"), [(tok.eos_token_id, 22.0)]),
                        (tok.tid("\n"), [(tok.tid("2"), 22.0)]),
                        (tok.tid("2"), [(tok.tid("3"), 22.0)]),
                        (tok.tid("3"), [(tok.tid(" *"), 22.0)]),
                        (tok.tid(" *"), [(tok.tid(" "), 22.0)]),
                        (tok.tid(" "), [(tok.tid("7"), 22.0)]),
                        (tok.tid("7"), [(tok.tid(" ="), 22.0)]),
                        (tok.tid(":"), [(tok.tid("9"), 22.0)]),
                        (tok.tid("9"), [(tok.tid(" +"), 22.0)]),
                        (tok.tid(" +"), [(tok.tid("4"), 22.0)]),
                        (tok.tid("4"), [(tok.tid(" ="), 22.0)]),
                        (tok.tid(" ="), [(tok.tid("5"), 22.0), (77, 19.0)]),
                        (tok.tid("5"), [(tok.eos_token_id, 22.0)]),
                        (tok.tid("1"), [(tok.eos_token_id, 22.0)]),
                        (tok.tid("!"), [(tok.eos_token_id, 25.0)]),
                    ],
                )

                p0 = [tok.tid("Q"), tok.tid("?")]  # len = 2
                p1 = [tok.tid("Q"), tok.tid(":"), tok.tid(" "), tok.tid("A"), tok.tid(" "), tok.tid("1"), tok.tid("\n")]  # len = 7
                p2 = [tok.tid("Q"), tok.tid(" "), tok.tid("A"), tok.tid(":")]  # len = 4
                p3 = [
                    tok.tid("Q"), tok.tid(":"), tok.tid(" "), tok.tid("9"), tok.tid("9"),
                    tok.tid(" +"), tok.tid("1"), tok.tid(" "), tok.tid("!"),
                ]  # len = 9
                prompts = [p0, p1, p2, p3]
                self.assertEqual([len(p) for p in prompts], [2, 7, 4, 9])

                batch_out = self._assert_b4_matches_individual_b1(
                    eng,
                    prompts,
                    max_new_tokens=12,
                    stop_token_ids=[tok.eos_token_id],
                    tensor_vm_bundle_dir=str(arith_bdir),
                    temperature=0.0,
                )
                items = batch_out["items"]
                # Lane 0: completely idle, emitted valid non-VM codec token 75 + " quantum"
                self.assertEqual(items[0]["emitted_token_ids"], [75, tok.tid(" quantum")])
                self.assertFalse(items[0]["tensor_vm_any_active"])
                # Lane 1: 23 * 7 = 161
                self.assertEqual(items[1]["text"], "23 * 7 = 161")
                self.assertTrue(items[1]["tensor_vm_any_active"])
                # Lane 2: 9 +4 = 13 -> continues until cap or stop identically to B=1
                self.assertTrue(items[2]["text"].startswith("9 +4 = 13"))
                self.assertTrue(items[2]["tensor_vm_any_active"])
                # Lane 3: early EOS on step 0
                self.assertEqual(items[3]["emitted_token_ids"], [])
                self.assertEqual(items[3]["raw_stop_token_id"], tok.eos_token_id)
                self.assertFalse(items[3]["tensor_vm_any_active"])

                # Also verify sampled (`temperature=0.7, top_p=0.9, min_p=0.05`) parity in fp32:
                if dtype == torch.float32:
                    self._assert_b4_matches_individual_b1(
                        eng,
                        prompts,
                        max_new_tokens=10,
                        stop_token_ids=[tok.eos_token_id],
                        tensor_vm_bundle_dir=str(arith_bdir),
                        temperature=0.7,
                        top_p=0.9,
                        min_p=0.05,
                        seed=424242,
                    )

    def test_2_ifeval_prompt_latches_ragged_3_9_5_and_2_7_4_9_parity(self) -> None:
        """Verify ragged `step_prompt_tokens=True` (`[len=3, len=9, len=5]` state identity +
        `B = 4` mixed `[idle, ban_commas, prompt-latched min_words, early EOS]` on `V_vm=64, V_codec=76, V_logits=80`)."""
        assert self._ifeval_export_dir is not None
        assert self._arith_export_dir is not None
        src_ifeval = self._ifeval_export_dir / "ifeval_universal_direct__qwen_1digit"
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ifeval_v64_dir = td / "v64_ifeval_universal"
            tok = _project_ifeval_universal_to_v64(src_ifeval, ifeval_v64_dir)
            self.assertEqual(len(tok), 76)
            self.assertEqual(tok.encode(tok.decode([75])), [75])

            # Part A: Exact 29-tensor state parity across ragged `[len=3, len=9, len=5]` prompts
            # (including unframed prompts where `in_assistant == 0` triggers `begin_assistant_turn`!):
            p_len3 = tok.encode("abc")
            p_len9 = tok.encode("no commas")
            p_len5 = tok.encode("12345")
            self.assertEqual([len(p_len3), len(p_len9), len(p_len5)], [3, 9, 5])

            vm_batch3 = TorchTensorVm(ifeval_v64_dir, batch_size=3, device="cpu")
            b_emit, b_cmask, b_delta = _prepare_tensor_vm_for_decode_batch(
                vm_batch3, [p_len3, p_len9, p_len5]
            )
            self.assertEqual(vm_batch3.in_assistant.tolist(), [1, 1, 1])
            self.assertEqual(vm_batch3.latch_flags.tolist(), [0, 1, 0])
            self.assertEqual(vm_batch3.last_prompt_int.tolist(), [0, 0, 12345])

            for lane_i, p_single in enumerate([p_len3, p_len9, p_len5]):
                vm_single = TorchTensorVm(ifeval_v64_dir, batch_size=1, device="cpu")
                s_emit, s_cmask, s_delta = _prepare_tensor_vm_for_decode(vm_single, p_single)
                self.assertEqual(bool(b_emit[lane_i]), bool(s_emit[0]))
                self.assertTrue(torch.equal(b_cmask[lane_i], s_cmask[0]), f"cmask lane {lane_i}")
                self.assertTrue(torch.equal(b_delta[lane_i], s_delta[0]), f"delta lane {lane_i}")
                for attr in _VM_STATE_ATTRS:
                    got_row = getattr(vm_batch3, attr)[lane_i]
                    exp_row = getattr(vm_single, attr)[0]
                    self.assertTrue(
                        torch.equal(got_row, exp_row),
                        f"State tensor {attr!r} diverged on ragged lane {lane_i}",
                    )

            # Also test mixed ChatML (`in_assistant == 1` at prompt end) + unframed (`in_assistant == 0`)
            # + prompt-latched `at least 3 words` + `no commas` in one batch:
            p_silent = tok.encode("hi")  # len = 2 (idle!)
            p_minw_nocomma = tok.encode("at least 3 words no commas")  # latches min_words=3 & ban_commas!
            p_early_eos = tok.encode("q: !")  # len = 4 (early EOS!)
            p_chatml_nocomma = tok.encode("<|im_start|>user\nno commas<|im_end|>\n<|im_start|>assistant\n")

            eng_if = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.float32)
            decoy_high = [(75, 60.0), (tok.tid(","), 50.0), (tok.eos_token_id, 40.0)]
            _plant_bigram_transitions(
                eng_if.model,
                [
                    # Lane 0 (`"hi"` ends `'i'`): idle -> drops padded row 79 (+70) and emits non-VM codec row 75 (+60) -> EOS!
                    (tok.tid("i"), [(79, 70.0), (76, 65.0), (75, 60.0)]),
                    (75, [(tok.eos_token_id, 40.0)]),
                    # Lane 1 (`"...no commas"` ends `'s'`) & Lane 3 (ChatML ends `'\n'`):
                    # decoy tail `75` (+60) > `,` (+50) > `<|im_end|>` (+40) > words (+20):
                    (tok.tid("s"), [*decoy_high, (tok.tid(" Step"), 20.0)]),
                    (tok.tid("\n"), [(75, 60.0), (tok.tid(","), 50.0), (tok.tid(" Step"), 25.0)]),
                    (tok.tid(" Step"), [*decoy_high, (tok.tid(" Item"), 20.0)]),
                    (tok.tid(" Item"), [*decoy_high, (tok.tid(" Total"), 20.0)]),
                    (tok.tid(" Total"), [*decoy_high, (tok.tid(" quantum"), 20.0)]),
                    # Lane 2 (`"Q: !"` ends `'!'`): immediate EOS
                    (tok.tid("!"), [(tok.eos_token_id, 50.0)]),
                ],
            )
            if_batch = self._assert_b4_matches_individual_b1(
                eng_if,
                [p_silent, p_minw_nocomma, p_early_eos, p_chatml_nocomma],
                max_new_tokens=8,
                stop_token_ids=[tok.eos_token_id],
                tensor_vm_bundle_dir=str(ifeval_v64_dir),
            )
            if_items = if_batch["items"]
            # Lane 0 (`"hi"`): the idle VM passes codec row 75 through and sampler excludes padded rows 76–79.
            self.assertEqual(if_items[0]["emitted_token_ids"], [75])
            self.assertFalse(if_items[0]["tensor_vm_any_active"])
            # Lane 1 (`"at least 3 words no commas"`): blocked `75`, `,`, and early EOS until 3 words `" Step Item Total"`!
            self.assertEqual(if_items[1]["text"], " Step Item Total")
            self.assertTrue(if_items[1]["tensor_vm_any_active"])
            # Lane 2 (`"Q: !"`): immediate EOS!
            self.assertEqual(if_items[2]["emitted_token_ids"], [])
            self.assertFalse(if_items[2]["tensor_vm_any_active"])
            # Lane 3 (ChatML `"no commas"`): blocked `75` and `,`, emitted `" Step"`, then stopped at EOS (since min_words=0 on Lane 3)!
            self.assertEqual(if_items[3]["text"], " Step")
            self.assertTrue(if_items[3]["tensor_vm_any_active"])

            # Part B: Exact `[2, 7, 4, 9]` ragged lengths with `step_prompt_tokens=True` + `ban_commas=True`
            # + `min_words_before_stop=2` + `min_keyword_counts_before_stop=[1, 0]` (`" strawberry"`):
            kw_bdir = td / "v64_kw_2_7_4_9"
            tok_kw = _build_compact_v64_bundle(
                src_arith,
                kw_bdir,
                config_overrides={"step_prompt_tokens": True},
                constraints_overrides={
                    "ban_commas": True,
                    "min_words_before_stop": 2,
                    "min_keyword_counts_before_stop": [1, 0],
                },
            )
            eng_kw = _build_synthetic_qwen3_engine(tok_kw, vocab_logits=80, d_model=64, dtype=torch.float32)
            _plant_bigram_transitions(
                eng_kw.model,
                [
                    (tok_kw.tid("\n"), [(75, 60.0), (tok_kw.tid(","), 50.0), (tok_kw.eos_token_id, 40.0), (tok_kw.tid(" Step"), 20.0)]),
                    (tok_kw.tid(" Step"), [(75, 60.0), (tok_kw.tid(","), 50.0), (tok_kw.eos_token_id, 40.0), (tok_kw.tid(" straw"), 25.0)]),
                    (tok_kw.tid(" straw"), [(tok_kw.tid("berry"), 30.0)]),
                    (tok_kw.tid("berry"), [(tok_kw.eos_token_id, 40.0), (tok_kw.tid(" Item"), 20.0)]),
                    (tok_kw.tid(" Item"), [(tok_kw.eos_token_id, 40.0)]),
                ],
            )
            # Ragged `[2, 7, 4, 9]` where Lane 1 (`len=7`) already contains `" strawberry"` + 2 words in prompt!
            q0 = [tok_kw.tid("Q"), tok_kw.tid("\n")]  # len = 2 (0 prompt words, 0 keywords)
            q1 = [
                tok_kw.tid(" Step"), tok_kw.tid(" Item"), tok_kw.tid(" straw"),
                tok_kw.tid("berry"), tok_kw.tid(" "), tok_kw.tid("A"), tok_kw.tid("\n"),
            ]  # len = 7 (already satisfies 2 words + strawberry in prompt -> immediate EOS!)
            q2 = [tok_kw.tid(" straw"), tok_kw.tid("berry"), tok_kw.tid(" "), tok_kw.tid("\n")]  # len = 4 (1 word + kw in prompt -> needs 1 more word!)
            q3 = [
                tok_kw.tid("Q"), tok_kw.tid(":"), tok_kw.tid(" "), tok_kw.tid("1"),
                tok_kw.tid(" "), tok_kw.tid("2"), tok_kw.tid(" "), tok_kw.tid("A"), tok_kw.tid("\n"),
            ]  # len = 9 (has >=2 words in prompt, missing strawberry -> emits `" Step strawberry"`!)
            self.assertEqual([len(q0), len(q1), len(q2), len(q3)], [2, 7, 4, 9])
            kw_batch = self._assert_b4_matches_individual_b1(
                eng_kw,
                [q0, q1, q2, q3],
                max_new_tokens=8,
                stop_token_ids=[tok_kw.eos_token_id],
                tensor_vm_bundle_dir=str(kw_bdir),
            )
            self.assertEqual(kw_batch["items"][1]["emitted_token_ids"], [])
            self.assertEqual(kw_batch["items"][2]["text"], " Step")
            self.assertEqual(kw_batch["items"][3]["text"], " Step strawberry")

    def test_3_idle_lane_bit_exact_zero_float_perturbation_and_signbit(self) -> None:
        """Verify `0.0` float perturbation (and `-0.0` signbit preservation) on idle lanes when
        `~emit_act[b]` and `cmask[b].all()`, even alongside active sibling lanes and `V_vm < V_logits`."""
        assert self._arith_export_dir is not None
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bdir = td / "v64_idle_check"
            _build_compact_v64_bundle(src_arith, bdir)
            vm = TorchTensorVm(bdir, batch_size=4, device="cpu")

            raw = torch.randn((4, 80), dtype=torch.float32)
            raw[0, 0] = -0.0
            raw[3, 75] = -0.0
            alive = torch.tensor([True, True, True, True], dtype=torch.bool)

            # Case 1: All 4 lanes idle -> returns exact `raw` tensor object (`0` copy, `0.0` perturbation):
            all_idle_emit = torch.zeros((4,), dtype=torch.bool)
            all_idle_cmask = torch.ones((4, 64), dtype=torch.bool)
            zero_delta = torch.zeros((4, 64), dtype=torch.float32)
            out_all_idle, act_mask_idle = _apply_tensor_vm_to_logits_batch(
                raw, vm, all_idle_emit, all_idle_cmask, zero_delta, alive, constraint_penalty=1e4
            )
            self.assertIs(out_all_idle, raw)
            self.assertEqual(act_mask_idle.tolist(), [False, False, False, False])

            # Case 2: Lanes 0 & 3 idle, Lane 1 emitting token 5, Lane 2 masking token 10:
            mix_emit = torch.tensor([False, True, False, False], dtype=torch.bool)
            mix_cmask = torch.ones((4, 64), dtype=torch.bool)
            mix_cmask[2, 10] = False
            mix_delta = torch.zeros((4, 64), dtype=torch.float32)
            mix_delta[1, 5] = 128.0
            out_mix, act_mask_mix = _apply_tensor_vm_to_logits_batch(
                raw, vm, mix_emit, mix_cmask, mix_delta, alive, constraint_penalty=1e4
            )
            self.assertEqual(act_mask_mix.tolist(), [False, True, True, False])
            for idle_b in (0, 3):
                self.assertEqual(float((out_mix[idle_b] - raw[idle_b]).abs().max().item()), 0.0)
                self.assertTrue(torch.equal(torch.signbit(out_mix[idle_b]), torch.signbit(raw[idle_b])))
            # Active lanes 1 & 2 penalized `[64:80)` tail and applied emit/cmask deltas:
            self.assertAlmostEqual(float((out_mix[1, 5] - raw[1, 5]).item()), 128.0, places=4)
            self.assertAlmostEqual(float((out_mix[1, 75] - raw[1, 75]).item()), -1e4, places=2)
            self.assertAlmostEqual(float((out_mix[2, 10] - raw[2, 10]).item()), -1e4, places=2)
            self.assertAlmostEqual(float((out_mix[2, 79] - raw[2, 79]).item()), -1e4, places=2)

    def test_4_comounted_register_mux_tensor_vm_ragged_2_7_4_9_and_kv_slot_isolation(self) -> None:
        """Co-mounted `register_mux` + `TorchTensorVm` on ragged `[2, 7, 4, 9]` prompts matches `B = 1`
        and leaves existing named `engine._kv_slots` bit-for-bit untouched."""
        assert self._arith_export_dir is not None
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_bdir = td / "v64_mux_batch"
            tok = _build_compact_v64_bundle(src_arith, arith_bdir)
            d_model = 64
            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=d_model, base_m=64, dtype=torch.float32)

            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("\n"), [(tok.tid("5"), 8.0)]),
                    (tok.tid("?"), [(tok.tid("5"), 8.0)]),
                    (tok.tid("5"), [(tok.tid("3"), 20.0)]),
                    (tok.tid("2"), [(tok.tid("3"), 20.0)]),
                    (tok.tid("3"), [(tok.tid(" *"), 20.0)]),
                    (tok.tid(" *"), [(tok.tid(" "), 20.0)]),
                    (tok.tid(" "), [(tok.tid("7"), 20.0)]),
                    (tok.tid("7"), [(tok.tid(" ="), 20.0)]),
                    (tok.tid(" ="), [(tok.tid("9"), 20.0), (79, 18.0)]),
                    (tok.tid("9"), [(tok.eos_token_id, 20.0)]),
                    (tok.tid("1"), [(tok.eos_token_id, 20.0)]),
                    (tok.tid("!"), [(tok.eos_token_id, 25.0)]),
                ],
            )
            with torch.no_grad():
                eng.model.lm_head.weight[tok.tid("2"), 32] = 40.0

            cart_path = td / "mux_cart.json"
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

            # Populate a warm single-lane named slot BEFORE running `generate_raw_tokens_batch`:
            handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens",
                    "slot_id": "warm_named_slot",
                    "prompt_token_ids": [tok.tid("Q"), tok.tid("?")],
                    "max_new_tokens": 2,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            warm_slot = eng._kv_slots["warm_named_slot"]
            snap_logits = warm_slot.last_logits.detach().clone()
            snap_toks = list(warm_slot.session_token_ids)
            snap_k0 = warm_slot.past_key_values.layers[0].keys.detach().clone()
            snap_slots_keys = set(eng._kv_slots.keys())

            mux_spec = {
                "num_states": 3,
                "bank_names": ["OrientTrunk"],
                "vocab_size": 64,
                "num_token_classes": 3,
                "sparse_token_classes": {
                    str(tok.tid("\n")): 1,
                    str(tok.tid("2")): 2,
                },
                "transition_table": [
                    0, 1, 0,
                    1, 1, 2,
                    2, 2, 2,
                ],
                "state_bank_enable": [
                    [0],
                    [1],
                    [0],
                ],
                "initial_state": 0,
            }

            # Ragged `[2, 7, 4, 9]` prompts hitting distinct mux states across lanes:
            # - Lane 0 (`len=2`, no `\n`): stays mux state 0 (`Base`) -> `"53 * 7 = 371"`
            # - Lane 1 (`len=7`, ends `\n`): enters mux state 1 (`OrientTrunk`) -> `"23 * 7 = 161"` -> state 2
            # - Lane 2 (`len=4`, has `\n` then `'2'` in prompt, ends `?`): enters state 2 (`Base`) -> `"53 * 7 = 371"`
            # - Lane 3 (`len=9`, ends `!`): immediate EOS
            m0 = [tok.tid("Q"), tok.tid("?")]  # len = 2
            m1 = [tok.tid("Q"), tok.tid(":"), tok.tid(" "), tok.tid("A"), tok.tid(" "), tok.tid("1"), tok.tid("\n")]  # len = 7
            m2 = [tok.tid("\n"), tok.tid("2"), tok.tid(" "), tok.tid("?")]  # len = 4
            m3 = [
                tok.tid("Q"), tok.tid(":"), tok.tid(" "), tok.tid("A"), tok.tid(":"),
                tok.tid(" "), tok.tid("1"), tok.tid(" "), tok.tid("!"),
            ]  # len = 9
            self.assertEqual([len(m0), len(m1), len(m2), len(m3)], [2, 7, 4, 9])

            # Verify warm named slot isolation directly around batch call:
            batch_mux_vm = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": [m0, m1, m2, m3],
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                    "register_mux": mux_spec,
                    "tensor_vm_bundle_dir": str(arith_bdir),
                },
            )
            self.assertEqual(set(eng._kv_slots.keys()), snap_slots_keys)
            self.assertTrue(torch.equal(eng._kv_slots["warm_named_slot"].last_logits, snap_logits))
            self.assertEqual(eng._kv_slots["warm_named_slot"].session_token_ids, snap_toks)
            self.assertTrue(
                torch.equal(eng._kv_slots["warm_named_slot"].past_key_values.layers[0].keys, snap_k0)
            )
            self.assertEqual(_count_recursive_hooks(eng.model), 0)

            self.assertEqual(batch_mux_vm["items"][0]["text"], "53 * 7 = 371")
            self.assertFalse(batch_mux_vm["items"][0]["mux_any_active"])
            self.assertEqual(batch_mux_vm["items"][1]["text"], "23 * 7 = 161")
            self.assertTrue(batch_mux_vm["items"][1]["mux_any_active"])
            self.assertEqual(batch_mux_vm["items"][1]["final_mux_state"], 2)
            self.assertEqual(batch_mux_vm["items"][2]["text"], "53 * 7 = 371")
            self.assertTrue(batch_mux_vm["items"][2]["mux_any_active"])
            self.assertEqual(batch_mux_vm["items"][2]["final_mux_state"], 2)
            self.assertEqual(batch_mux_vm["items"][3]["emitted_token_ids"], [])

            # Full B=4 vs 4 x B=1 comparison (including length-capped `max_new_tokens=4`):
            self._assert_b4_matches_individual_b1(
                eng,
                [m0, m1, m2, m3],
                max_new_tokens=16,
                stop_token_ids=[tok.eos_token_id],
                register_mux=mux_spec,
                tensor_vm_bundle_dir=str(arith_bdir),
            )
            self._assert_b4_matches_individual_b1(
                eng,
                [m0, m1, m2, m3],
                max_new_tokens=4,
                stop_token_ids=[tok.eos_token_id],
                register_mux=mux_spec,
                tensor_vm_bundle_dir=str(arith_bdir),
            )

    def test_5_stop_text_delimiters_double_newline_early_exit_and_lane_preservation(self) -> None:
        """`stop_text_delimiters=['\\n\\n']` stops cleanly on `\\n\\n` (checked every 4 steps)
        while preserving sibling lanes that have not emitted `\\n\\n`."""
        assert self._arith_export_dir is not None
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            arith_bdir = td / "v64_delim"
            tok = _build_compact_v64_bundle(src_arith, arith_bdir)
            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.float32)

            # Lane 0 (`?`): `"4"`, `"2"`, `"\n"`, `"\n"`, then infinite `"9"` -> `"9"` babble!
            # Lane 1 (`:`): `" Step"`, `"\n"`, `" Item"`, `" Total"` -> `<|im_end|>` (single `\n` only, NO `\n\n`!).
            # Lane 2 (`;`): `"7"` -> `"7"` ... (no `\n\n`, hits length cap).
            _plant_bigram_transitions(
                eng.model,
                [
                    (tok.tid("?"), [(tok.tid("4"), 20.0)]),
                    (tok.tid("4"), [(tok.tid("2"), 20.0)]),
                    (tok.tid("2"), [(tok.tid("\n"), 20.0)]),
                    (tok.tid("\n"), [(tok.tid("\n"), 20.0)]),
                    (tok.tid(":"), [(tok.tid(" Step"), 20.0)]),
                    (tok.tid(" Step"), [(tok.tid(" Item"), 20.0)]),
                    (tok.tid(" Item"), [(tok.tid(" Total"), 20.0)]),
                    (tok.tid(" Total"), [(tok.eos_token_id, 20.0)]),
                    (tok.tid(";"), [(tok.tid("7"), 20.0)]),
                    (tok.tid("7"), [(tok.tid("7"), 20.0)]),
                ],
            )
            # Make second `\n` transition to babble `"8"` -> `"8"` via self-loop if we instead emit `"4"`, `"2"`, `"\n"`, `"\n"` then `"8"`:
            # With bigram transitions, `\n -> \n` loops `\n\n\n...` infinitely unless `stop_text_delimiters=["\n\n"]` stops it!
            prompts = [
                [tok.tid("Q"), tok.tid("?")],
                [tok.tid("Q"), tok.tid(":")],
                [tok.tid("Q"), tok.tid(";")],
            ]

            # Without `stop_text_delimiters`, Lane 0 runs all 16 tokens (`"42\n\n\n..."`, length_cap_censored):
            no_delim = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": prompts,
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            self.assertEqual(
                no_delim["items"][0]["stop_reason"],
                QwenStopReason.LENGTH_CAP_CENSORED.value,
            )
            self.assertEqual(len(no_delim["items"][0]["emitted_token_ids"]), 16)
            self.assertEqual(no_delim["items"][1]["text"], " Step Item Total")

            # With `stop_text_delimiters=["\n\n"]`, Lane 0 stops cleanly at step 4 with `"42"`,
            # while Lane 1 (`" Step Item Total"` -> EOS) and Lane 2 (`"7"*16` -> length cap) are preserved!
            with_delim = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": prompts,
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                    "stop_text_delimiters": ["\n\n"],
                },
            )
            self.assertEqual(with_delim["items"][0]["text"], "42")
            self.assertEqual(
                with_delim["items"][0]["emitted_token_ids"],
                [tok.tid("4"), tok.tid("2")],
            )
            self.assertEqual(
                with_delim["items"][0]["stop_reason"],
                QwenStopReason.OTHER_STOP_TOKEN.value,
            )
            self.assertNotIn("raw_stop_token_id", with_delim["items"][0])

            # Lane 1 (no `\n\n`, hits EOS) & Lane 2 (no `\n\n`, hits length cap) are untouched:
            self.assertEqual(with_delim["items"][1]["text"], " Step Item Total")
            self.assertEqual(with_delim["items"][1]["raw_stop_token_id"], tok.eos_token_id)
            self.assertEqual(with_delim["items"][2]["text"], "7" * 16)
            self.assertEqual(
                with_delim["items"][2]["stop_reason"],
                QwenStopReason.LENGTH_CAP_CENSORED.value,
            )

            # Also verify early batch break: when ALL lanes hit `\n\n` at step 4, model.forward runs <= 4 steps instead of 20!
            forward_calls = [0]
            orig_fwd = Qwen3ForCausalLM.forward

            def _counting_fwd(m_self: Any, *args: Any, **kwargs: Any) -> Any:
                forward_calls[0] += 1
                return orig_fwd(m_self, *args, **kwargs)

            with unittest.mock.patch.object(Qwen3ForCausalLM, "forward", _counting_fwd):
                early_all = handle_worker_request(
                    eng,
                    {
                        "op": "generate_raw_tokens_batch",
                        "prompts_token_ids": [[tok.tid("?")], [tok.tid("Q"), tok.tid("?")]],
                        "max_new_tokens": 20,
                        "temperature": 0.0,
                        "stop_token_ids": [tok.eos_token_id],
                        "stop_text_delimiters": ["\n\n"],
                    },
                )
            self.assertEqual(early_all["items"][0]["text"], "42")
            self.assertEqual(early_all["items"][1]["text"], "42")
            # 1 prefill + 3 decode steps (`step_i = 0, 1, 2` before step_i=3 check breaks) = 4 forwards << 20!
            self.assertEqual(forward_calls[0], 4)

            # BBH-style `stop_text_delimiters=["\n\nQ"]` stops on `\n\nQ` while allowing plain `\n\n`:
            assert self._ifeval_export_dir is not None
            bbh_tok = _project_ifeval_universal_to_v64(
                self._ifeval_export_dir / "ifeval_universal_direct__qwen_1digit",
                td / "v64_bbh_delim",
            )
            bbh_eng = _build_synthetic_qwen3_engine(bbh_tok, vocab_logits=80, d_model=64, dtype=torch.float32)
            _plant_bigram_transitions(
                bbh_eng.model,
                [
                    (bbh_tok.tid("?"), [(bbh_tok.tid("4"), 20.0)]),
                    (bbh_tok.tid("4"), [(bbh_tok.tid("\n\n"), 20.0)]),
                    (bbh_tok.tid("\n\n"), [(bbh_tok.tid("Q"), 20.0)]),
                    (bbh_tok.tid("Q"), [(bbh_tok.tid("9"), 20.0)]),
                    (bbh_tok.tid("9"), [(bbh_tok.tid("9"), 20.0)]),
                ],
            )
            bbh_delim = handle_worker_request(
                bbh_eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": [[bbh_tok.tid("?")]],
                    "max_new_tokens": 12,
                    "temperature": 0.0,
                    "stop_token_ids": [bbh_tok.eos_token_id],
                    "stop_text_delimiters": ["\n\nQ"],
                },
            )
            self.assertEqual(bbh_delim["items"][0]["text"], "4")
            self.assertEqual(bbh_delim["items"][0]["emitted_token_ids"], [bbh_tok.tid("4")])
            self.assertEqual(
                bbh_delim["items"][0]["stop_reason"],
                QwenStopReason.OTHER_STOP_TOKEN.value,
            )

    def test_6_dense_attention_rope_left_pad_exactness_and_validation(self) -> None:
        """With random non-zero Q/K/V/O & MLP weights (`fp32`), ragged `[2, 7, 4, 9]` left-padded batch
        produces exact 0-shift RoPE parity with `4` unpadded `B = 1` runs, plus `prompts_text` & error guards."""
        assert self._arith_export_dir is not None
        src_arith = self._arith_export_dir / "arith_exact__qwen_1digit"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bdir = td / "v64_rope"
            tok = _build_compact_v64_bundle(src_arith, bdir)
            eng = _build_synthetic_qwen3_engine(tok, vocab_logits=80, d_model=64, dtype=torch.float32)

            torch.manual_seed(20261127)
            with torch.no_grad():
                for p in eng.model.parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.12)
                    else:
                        p.uniform_(0.8, 1.2)

            r_2 = [tok.tid("Q"), tok.tid("?")]
            r_7 = [tok.tid("Q"), tok.tid(":"), tok.tid(" "), tok.tid("1"), tok.tid(" +"), tok.tid("2"), tok.tid("\n")]
            r_4 = [tok.tid("A"), tok.tid(":"), tok.tid(" "), tok.tid("9")]
            r_9 = [
                tok.tid(" Step"), tok.tid(" "), tok.tid("1"), tok.tid(":"), tok.tid(" "),
                tok.tid("3"), tok.tid(" *"), tok.tid("4"), tok.tid("\n"),
            ]
            self.assertEqual([len(r_2), len(r_7), len(r_4), len(r_9)], [2, 7, 4, 9])

            self._assert_b4_matches_individual_b1(
                eng,
                [r_2, r_7, r_4, r_9],
                max_new_tokens=8,
                stop_token_ids=[tok.eos_token_id],
            )

            # `prompts_text` convenience path matches `prompts_token_ids`:
            by_text = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_text": ["Q?", "A: 9"],
                    "max_new_tokens": 4,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            by_ids = handle_worker_request(
                eng,
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": [tok.encode("Q?"), tok.encode("A: 9")],
                    "max_new_tokens": 4,
                    "temperature": 0.0,
                    "stop_token_ids": [tok.eos_token_id],
                },
            )
            self.assertEqual(by_text, by_ids)

            # Input validation fail-closed checks:
            for bad_req in (
                {"op": "generate_raw_tokens_batch"},
                {"op": "generate_raw_tokens_batch", "prompts_token_ids": []},
                {"op": "generate_raw_tokens_batch", "prompts_token_ids": [[]]},
                {"op": "generate_raw_tokens_batch", "prompts_token_ids": [[True]]},
                {"op": "generate_raw_tokens_batch", "prompts_token_ids": [[-1]]},
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": [[1]],
                    "prompts_text": ["Q"],
                },
                {
                    "op": "generate_raw_tokens_batch",
                    "prompts_token_ids": [[1]],
                    "stop_text_delimiters": [""],
                },
            ):
                with self.assertRaises(ValueError):
                    handle_worker_request(eng, bad_req)

    def test_7_j4_directory_file_count_hygiene(self) -> None:
        """Verify `<= 8` `.py` files per directory across all `scripts/` packages (`test_j4` hygiene)."""
        scoped_dirs = [
            SCRIPTS_DIR,
            *[
                p
                for pkg in ("worker_common", "inkling_worker", "qwen_worker", "garak_lab", "inkling_lab", "tests")
                for p in [SCRIPTS_DIR / pkg, *(SCRIPTS_DIR / pkg).rglob("*")]
                if p.is_dir() and p.name != "__pycache__"
            ],
        ]
        for dpath in scoped_dirs:
            py_files = [f.name for f in dpath.glob("*.py")]
            self.assertLessEqual(
                len(py_files),
                8,
                f"Directory {dpath.relative_to(SCRIPTS_DIR)} has {len(py_files)} > 8 .py files: {sorted(py_files)}",
            )
        self.assertTrue((SCRIPTS_DIR / "qwen_worker" / "engine" / "__init__.py").is_file())
        self.assertEqual(len(list((SCRIPTS_DIR / "qwen_worker" / "siblings").glob("*.py"))), 5)
        self.assertTrue((SCRIPTS_DIR / "qwen_worker" / "siblings" / "deflated" / "__init__.py").is_file())
        self.assertEqual(len(list((SCRIPTS_DIR / "worker_common" / "tensor_vm").glob("*.py"))), 7)
        self.assertEqual(len(list((SCRIPTS_DIR / "tests" / "tensor_vm").glob("*.py"))), 5)


if __name__ == "__main__":
    unittest.main()
