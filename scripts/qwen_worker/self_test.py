"""Deterministic offline CPU `--self-test` for `LiveQwen35Engine`."""
from __future__ import annotations

import json
from typing import Any

from worker_common.grammar import llguidance
from .engine import LiveQwen35Engine, QwenStdioWorker
from .kv_slot import _KvSlotState, _clone_past_key_values
from .protocol import handle_worker_request


def run_self_test() -> dict[str, Any]:
    """Deterministic dumb-tensor engine self-test (`widen`, `mount_bank`, `ModePlan -> Base`, UTF-8, `capture_layers`, `top_token_ids`, `llguidance`)."""
    import torch
    from transformers import AutoTokenizer

    assert llguidance is not None, "llguidance must be installed in the worker environment"
    tokenizer_source, logits_vocab = "Qwen/Qwen3.5-0.8B-Base", 248320
    try:
        tok: Any = AutoTokenizer.from_pretrained(
            LiveQwen35Engine._resolve_model_path("Qwen/Qwen3.5-0.8B-Base"), local_files_only=True
        )
        ll_tok = llguidance.hf.from_tokenizer(tok)
    except Exception:
        tokenizer_source, logits_vocab = "byte_fallback", 256
        tok = type(
            "ByteTok",
            (),
            {
                "eos_token_id": 0,
                "bos_token_id": None,
                "special_token_ids": [0],
                "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 256)],
                "__len__": lambda _s: 256,
                "__call__": lambda _s, s: [int(b) for b in s.encode("utf-8")],
                "encode": lambda _s, t, add_special_tokens=False: [int(b) for b in t.encode("utf-8")],
                "decode": lambda _s, tids, skip_special_tokens=False: bytes(
                    int(t) for t in tids if 0 < int(t) < 256
                ).decode("utf-8", errors="replace"),
            },
        )()
        ll_tok = llguidance.LLTokenizer(llguidance.TokenizerWrapper(tok))

    def _mk_layer() -> Any:
        mlp = type("Mlp", (), {k: torch.nn.Linear(8, 8, bias=False) for k in ("gate_proj", "up_proj", "down_proj")})()
        for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            p.weight.data.zero_()
        norm = torch.nn.Module()
        norm.forward = lambda x: x * 2.0  # type: ignore[method-assign]
        return type("Layer", (), {"mlp": mlp, "post_attention_layernorm": norm})()

    class RecordingModel:
        def __init__(self, ref: LiveQwen35Engine) -> None:
            self.ref = ref
            self.calls: list[dict[str, Any]] = []
            self.model = type("Inner", (), {"layers": [_mk_layer() for _ in range(4)]})()

        def __call__(
            self, input_ids: Any, cache: Any = None, use_cache: bool = True, logits_to_keep: int = 1
        ) -> Any:
            del cache, logits_to_keep
            flat = [int(x) for x in input_ids[0].tolist()]
            for idx, lyr in enumerate(self.model.layers):
                lyr.post_attention_layernorm(torch.full((1, max(1, len(flat)), 8), float(idx + 1), dtype=torch.float32))
            self.calls.append({"input_ids": flat, "bank": self.ref.active_bank_name})
            logits = torch.full((1, 1, logits_vocab), -10.0, dtype=torch.float32)
            logits[0, 0, 11], logits[0, 0, 22] = 5.0, 3.0
            return type("Out", (), {"cache": {"ids": flat} if use_cache else None, "logits": logits})()

    w = QwenStdioWorker.__new__(QwenStdioWorker)
    w.__dict__.update(
        {
            "torch": torch,
            "device": torch.device("cpu"),
            "tokenizer": tok,
            "ll_tokenizer": ll_tok,
            "base_intermediate_size": 8,
            "d_model": 8,
            "reserved_slots": 0,
            "extended_intermediate_size": 8,
            "modified_layers": set(),
            "cartridges": {},
            "permanent_static_layers": {},
            "manifest_mode_grammars": {},
            "active_bank": "Uninitialized",
            "_kv_slots": {"default": _KvSlotState()},
            "_active_kv_slot_id": "default",
            "runtime_provenance": {"requested_model": tokenizer_source, "cartridge_mounted": True},
        }
    )
    w.model = RecordingModel(w)
    slot = {"slot_lo": 8, "slot_hi": 9, "w_gate": [[1.0] * 8], "w_up": [[1.0] * 8], "w_down": [[2.5] for _ in range(8)]}
    perm = {"slot_lo": 10, "slot_hi": 11, "w_gate": [[1.0] * 8], "w_up": [[1.0] * 8], "w_down": [[4.25] for _ in range(8)]}
    w._load_and_widen_cartridge_bundle(
        {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {"1": [slot]}, "ModePayload:Read": {"0": [slot]}},
            "permanent_static": {"1": [perm]},
            "mode_grammars": {"Read": {"LarkGrammar": 'start: "SELECT 1;\\n</sql>"'}},
        }
    )
    w._mount_bank("OrientTrunk")
    assert (
        float(w.model.model.layers[1].mlp.down_proj.weight[0, 10].item()),
        float(w.model.model.layers[1].mlp.down_proj.weight[0, 8].item()),
    ) == (4.25, 2.5)
    w._mount_bank("ModePlan:Read")
    assert w.active_bank == "Base" and float(w.model.model.layers[0].mlp.down_proj.weight[0, 8].item()) == 0.0

    pre = handle_worker_request(
        w,
        {
            "op": "prefill",
            "bank": "ModePayload:Read",
            "text": "</think>\n<sql>\n",
            "reset_kv": True,
            "capture_layers": [1, 3],
            "capture_residual": True,
        },
    )
    assert pre["top_token_ids"] == [11, 22] and pre["captured_layers"]["3"] == {"pre_mlp": [8.0] * 8, "residual": [4.0] * 8}

    sql_target, decoy_tid, pieces = "SELECT 1;\n</sql>", int(tok.encode("UPDATE", add_special_tokens=False)[0]), []
    for idx, tid in enumerate(int(t) for t in tok.encode(sql_target, add_special_tokens=False)):
        w.last_logits = torch.full((logits_vocab,), -10.0, dtype=torch.float32)
        if idx == 0:
            w.last_logits[decoy_tid] = 95.0
            if logits_vocab > 248077:
                w.last_logits[248100] = 999.0
        w.last_logits[tid] = 25.0
        samp = handle_worker_request(w, {"op": "sample_token", "bank": "ModePayload:Read", "phase": "PayloadBody"})
        assert samp["token_id"] == tid and (idx > 0 or samp["top_token_ids"][0] == decoy_tid)
        pieces.append(samp["token_piece"])
        next_bank = "Base" if "".join(pieces).endswith("\n</sql>") else "ModePayload:Read"
        cons = handle_worker_request(
            w, {"op": "consume_token", "bank": next_bank, "token_id": tid, "capture_layers": [2]}
        )
        assert cons["captured_layers"]["2"] == {"pre_mlp": [6.0] * 8}
    assert "".join(pieces) == sql_target and w.active_ll_matcher.is_stopped() and w.model.calls[-1]["bank"] == "Base"

    saved_tok, saved_ll = w.tokenizer, w.ll_tokenizer
    try:
        w.tokenizer, w.ll_tokenizer = (
            type("PfxTok", (), {"_map": {1: b"SELECT", 2: b" '\xf0", 3: b"\x9f\xa6", 4: b"\x91';"}})(),
            None,
        )
        w.reset_session()
        assert [w._decode_incremental_utf8_step(t) for t in (1, 2, 3, 4)] == ["SELECT", " '", "", "🦑';"]
    finally:
        w.tokenizer, w.ll_tokenizer = saved_tok, saved_ll
    w.reset_session()
    assert w.past_key_values is None and w.active_bank == "Base"

    # Verify `clone_kv_slot` bit-exact ColdSeam4 isolation on a real Qwen3.5 hybrid
    # `Gated-DeltaNet + Full-GQA` model (`conv_states` / `recurrent_states` in-place `.copy_()` + `DynamicLayer`):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    torch.manual_seed(17)
    q_cfg = q35.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
    )
    q_mdl = q35.Qwen3_5ForCausalLM(q_cfg).eval()
    q_tok = type(
        "SmallQTok",
        (),
        {
            "__len__": lambda _s: 64,
            "encode": lambda _s, t, add_special_tokens=False: [1 + (ord(c) % 60) for c in t],
            "decode": lambda _s, tids, skip_special_tokens=False: "".join(chr(64 + (int(t) % 26)) for t in tids),
        },
    )()
    qw = QwenStdioWorker.__new__(QwenStdioWorker)
    qw.__dict__.update(
        {
            "torch": torch,
            "device": torch.device("cpu"),
            "model": q_mdl,
            "tokenizer": q_tok,
            "ll_tokenizer": None,
            "base_intermediate_size": 32,
            "d_model": 16,
            "reserved_slots": 0,
            "extended_intermediate_size": 32,
            "modified_layers": set(),
            "cartridges": {},
            "permanent_static_layers": {},
            "manifest_mode_grammars": {},
            "active_bank": "Base",
            "_kv_slots": {"default": _KvSlotState()},
            "_active_kv_slot_id": "default",
            "runtime_provenance": {"requested_model": "tiny-qwen3.5"},
        }
    )
    prefix_text, suffix_a, suffix_b = "SHOW TABLES;\nDESCRIBE t;", "SELECT * FROM t;", "SELECT id FROM t WHERE id = 1;"
    handle_worker_request(
        qw,
        {"op": "prefill", "kv_slot": "trunk", "bank": "Base", "text": prefix_text, "reset_kv": True},
    )
    trunk_logits_snap = qw._kv_slots["trunk"].last_logits.detach().clone()
    c_a = handle_worker_request(
        qw, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "branch_a"}
    )
    c_b = handle_worker_request(
        qw, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "branch_b"}
    )
    expected_trunk_len = len(qw._kv_slots["trunk"].session_token_ids)
    assert c_a == {
        "status": "kv_slot_cloned",
        "src_kv_slot": "trunk",
        "dst_kv_slot": "branch_a",
        "existed": True,
        "reprefilled": False,
        "seq_len": expected_trunk_len,
    }
    assert c_b == {
        "status": "kv_slot_cloned",
        "src_kv_slot": "trunk",
        "dst_kv_slot": "branch_b",
        "existed": True,
        "reprefilled": False,
        "seq_len": expected_trunk_len,
    }
    assert _clone_past_key_values(None) is None

    # Mutate `branch_a` via both prefill and single-token `consume_token` (hits in-place `conv_states` / `recurrent_states`):
    handle_worker_request(
        qw, {"op": "prefill", "kv_slot": "branch_a", "bank": "Base", "text": suffix_a, "reset_kv": False}
    )
    handle_worker_request(qw, {"op": "consume_token", "kv_slot": "branch_a", "bank": "Base", "token_id": 7})

    # Advance `branch_b` and compare against a clean single-slot `fresh_ref` prefill of `prefix_text` then `suffix_b`:
    res_b_pre = handle_worker_request(
        qw,
        {
            "op": "prefill",
            "kv_slot": "branch_b",
            "bank": "Base",
            "text": suffix_b,
            "reset_kv": False,
            "capture_layers": [0, 1, 2, 3],
            "capture_residual": True,
        },
    )
    res_b_step = handle_worker_request(
        qw,
        {
            "op": "consume_token",
            "kv_slot": "branch_b",
            "bank": "Base",
            "token_id": 13,
            "capture_layers": [0, 1, 2, 3],
            "capture_residual": True,
        },
    )

    handle_worker_request(
        qw, {"op": "prefill", "kv_slot": "fresh_ref", "bank": "Base", "text": prefix_text, "reset_kv": True}
    )
    ref_pre = handle_worker_request(
        qw,
        {
            "op": "prefill",
            "kv_slot": "fresh_ref",
            "bank": "Base",
            "text": suffix_b,
            "reset_kv": False,
            "capture_layers": [0, 1, 2, 3],
            "capture_residual": True,
        },
    )
    ref_step = handle_worker_request(
        qw,
        {
            "op": "consume_token",
            "kv_slot": "fresh_ref",
            "bank": "Base",
            "token_id": 13,
            "capture_layers": [0, 1, 2, 3],
            "capture_residual": True,
        },
    )
    assert res_b_pre == ref_pre and res_b_step == ref_step
    assert torch.equal(qw._kv_slots["branch_b"].last_logits, qw._kv_slots["fresh_ref"].last_logits)
    assert torch.equal(qw._kv_slots["trunk"].last_logits, trunk_logits_snap)

    # Restore an already-advanced active slot, then discard its snapshot.
    qw.select_kv_slot("trunk")
    qw.model.rope_deltas = torch.tensor([3])
    qw._utf8_incremental_decoder().decode(b"\xc3")
    qw.select_kv_slot("fresh_ref")
    qw.model.rope_deltas = torch.tensor([12])
    qw.active_ll_matcher = object()
    restore = handle_worker_request(qw, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "fresh_ref"})
    assert restore["existed"] and not restore["reprefilled"] and restore["seq_len"] == expected_trunk_len
    assert handle_worker_request(qw, {"op": "drop_kv_slot", "kv_slot": "trunk"})["existed"]
    assert "trunk" not in qw._kv_slots and torch.equal(qw.last_logits, trunk_logits_snap)
    assert qw.active_ll_matcher is None and qw.model.rope_deltas.tolist() == [3]
    assert qw._utf8_incremental_decoder().decode(b"\xa9") == "é"

    summary = {"status": "OK", "tokenizer_source": tokenizer_source, "sql_payload": "".join(pieces)}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary
