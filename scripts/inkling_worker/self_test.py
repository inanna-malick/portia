"""Offline miniature `Inkling2Loop` (`D = 64`, `24 -> 48` visits) self-test entry point (`ADR-08`, `ADR-10`)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

from mech_interp.inkling_xray import PORTIA_INKLING_VISIT48_SCHEMA_V1, load_visit48_sidecar
from worker_common.banks import visit_to_cache_idx

from .engine import (
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
)
from .kv_snapshots import create_inkling_loop_cache
from .protocol import handle_inkling_worker_request

_CACHED_MINI_FIXTURE: tuple[Any, Any, Any] | None = None


def build_miniature_inkling_components(*, seed: int = 17, vocab_full: bool = True) -> tuple[Any, Any, Any]:
    """Build deterministic miniature `D = 64`, `24 -> 48`-visit `Inkling2LoopForCausalLM` + `tml_v0` tokenizer."""
    global _CACHED_MINI_FIXTURE
    if vocab_full and seed == 17 and _CACHED_MINI_FIXTURE is not None:
        return _CACHED_MINI_FIXTURE

    import llguidance
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    import torch
    from transformers import PreTrainedTokenizerFast
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    torch.manual_seed(seed)
    vocab_sz = 201_024 if vocab_full else 512
    unpadded_sz = 200_058 if vocab_full else 500
    eos_id = TOK_MODEL_END_SAMPLING if vocab_full else 490

    cfg = Inkling2LoopTextConfig(
        vocab_size=vocab_sz,
        unpadded_vocab_size=unpadded_sz,
        hidden_size=64,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=8,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=16,
        n_layers_per_attn_res_block=6,
        eos_token_id=eos_id,
    )
    model = Inkling2LoopForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "static_weight" in name or name.endswith(".query"):
                torch.nn.init.normal_(p, mean=0.0, std=0.03)

    byte_alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok_dict = {ch: i for i, ch in enumerate(byte_alphabet)}
    natural_limit = 199_998 if vocab_full else 440
    for idx in range(len(byte_alphabet), natural_limit):
        tok_dict[f"¤{idx}"] = idx

    tk = Tokenizer(models.BPE(vocab=tok_dict, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()

    if vocab_full:
        specials = {
            199_998: "<|unused|>",
            199_999: "<|endoftext|>",
            200_000: "<|message_user|>",
            200_001: "<|message_model|>",
            200_002: "<|message_system|>",
            200_003: "<|message_tool|>",
            200_004: "<|content_text|>",
            200_005: "<|content_image|>",
            200_006: "<|content_model_end_sampling|>",
            200_008: "<|content_thinking|>",
            200_010: "<|end_message|>",
            200_022: "<|content_tool_error|>",
            200_024: "<|content_xml|>",
            200_049: "<|content_invoke_tool_json|>",
            200_054: "<|unused_200054|>",
            200_057: "<|content_invoke_tool_text|>",
        }
        added = [AddedToken(specials.get(i, f"<|unused_{i}|>"), special=True) for i in range(199_998, 200_058)]
        tk.add_special_tokens(added)

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token="<|content_model_end_sampling|>" if vocab_full else None,
        clean_up_tokenization_spaces=False,
    )
    ll_tok = llguidance.LLTokenizer(tk.to_str())
    if vocab_full and seed == 17:
        _CACHED_MINI_FIXTURE = (model, hf_tok, ll_tok)
    return model, hf_tok, ll_tok


def save_miniature_inkling_checkpoint(ckpt_dir: Path) -> Path:
    """Save miniature `D = 64` `Inkling2LoopForCausalLM` + tokenizer to `ckpt_dir` for subprocess stdio tests."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model, hf_tok, _ = build_miniature_inkling_components()
    model.save_pretrained(ckpt_dir)
    hf_tok.save_pretrained(ckpt_dir)
    return ckpt_dir


def run_self_test() -> dict[str, Any]:
    """Verify `Split-LSE` FP32 parity, post-conv sidecar `ColdSeam4`, `TurnBoundarySnapshot`, and `visit48` capture."""
    import torch

    model, hf_tok, ll_tok = build_miniature_inkling_components()
    cart_bundle = {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 32,
        "widened_slots": 4,
        "banks": {
            "OrientTrunk": {
                "12@1": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "w_gate": [[0.25] * 64],
                        "w_up": [[0.25] * 64],
                        "w_down": [[0.15] for _ in range(64)],
                    }
                ]
            },
            "ExoPayload:rg": {
                "17@2": [
                    {
                        "slot_lo": 33,
                        "slot_hi": 34,
                        "w_gate": [[0.2] * 64],
                        "w_up": [[0.3] * 64],
                        "w_down": [[0.1] for _ in range(64)],
                    }
                ]
            },
        },
    }
    engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
        model,
        hf_tok,
        ll_tokenizer=ll_tok,
        cartridge_bundle=cart_bundle,
        use_compile=True,
    )

    # 1. Verify Split-LSE FP32 parity on `"Base"` across SWA=8 and rel_extent=8 boundary (`S = 12`):
    seq = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("search foo in repo"), TOK_END_MESSAGE]
    ref_cache = create_inkling_loop_cache(engine.text_config)
    with torch.no_grad():
        ref_pre = model(
            input_ids=torch.tensor([seq[:-3]], dtype=torch.long),
            cache=ref_cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[0, -1, :]
    handle_inkling_worker_request(
        engine,
        {"op": "prefill", "bank": "Base", "token_batches": [seq[:-3]], "reset_kv": True},
    )
    assert float((engine._current_slot().last_logits - ref_pre).abs().max().item()) == 0.0

    max_step_diff = 0.0
    for tid in seq[-3:]:
        with torch.no_grad():
            ref_step = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long),
                cache=ref_cache,
                use_cache=True,
            ).logits[0, -1, :]
        handle_inkling_worker_request(engine, {"op": "consume_token", "bank": "Base", "token_id": tid})
        max_step_diff = max(
            max_step_diff,
            float((engine._current_slot().last_logits - ref_step).abs().max().item()),
        )
    assert max_step_diff < 1e-5, f"Expected Split-LSE FP32 diff < 1e-5, got {max_step_diff}"

    # 2. Verify `"12@1"` (`v_step = 24`) has exact 0.0 `conv_states[3]` bleed vs `"Base"` control:
    c_idx_24 = visit_to_cache_idx(24, engine.topology)
    handle_inkling_worker_request(
        engine,
        {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "base_ctrl"},
    )
    handle_inkling_worker_request(
        engine,
        {"op": "consume_token", "kv_slot": "base_ctrl", "bank": "Base", "token_id": 42},
    )
    handle_inkling_worker_request(
        engine,
        {"op": "consume_token", "kv_slot": "default", "bank": "OrientTrunk", "token_id": 42},
    )
    conv3_bleed = float(
        (
            engine._kv_slots["default"].cache.layers[c_idx_24].conv_states[3]
            - engine._kv_slots["base_ctrl"].cache.layers[c_idx_24].conv_states[3]
        )
        .abs()
        .max()
        .item()
    )
    assert conv3_bleed == 0.0, f"Expected exact 0.0 conv_states[3] bleed at 12@1, got {conv3_bleed}"
    handle_inkling_worker_request(engine, {"op": "drop_kv_slot", "kv_slot": "base_ctrl"})

    # 3. Verify 1-RTT `generate_span` with thinking rollback + `LLMatcher` fast-forward + `replay_from_snapshot`:
    handle_inkling_worker_request(
        engine,
        {"op": "prefill", "bank": "Base", "token_batches": [seq], "reset_kv": True},
    )
    rg_hdr = '{"name":"rg","args":'
    rg_lark = r'start: "{\"name\":\"rg\",\"args\":{\"pat\":\"foo\"}}"'
    gen = handle_inkling_worker_request(
        engine,
        {
            "op": "generate_span",
            "orient_bank": "OrientTrunk",
            "thinking_phase": {
                "bank": "Role:Implementer",
                "effort": 900,
                "max_tokens": 3,
                "strip_completed_thinking_from_kv": True,
            },
            "routed_branches": [
                {
                    "branch_id": "rg",
                    "route": "invoke_tool_json",
                    "header_prefix_text": rg_hdr,
                    "header_token_ids": engine.plain_codec.encode_plain(rg_hdr),
                    "payload_bank": "ExoPayload:rg",
                    "grammar_spec": {"kind": "lark_grammar", "spec": rg_lark},
                    "max_payload_tokens": 32,
                }
            ],
            "save_pre_turn_snapshot": "pre_t0",
            "save_post_turn_snapshot": "post_t0",
            "capture_sites": ["12@1", "17@2"],
            "capture_residual": True,
        },
    )
    assert gen["status"] == "generated_span"
    assert gen["selected_branch_id"] == "rg"
    assert gen["thinking_stripped_from_kv"] is True
    assert gen["payload_text"] == '{"name":"rg","args":{"pat":"foo"}}'
    assert gen["close_token_ids"] == [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
    assert "12@1" in gen["captured_sites"] and "17@2" in gen["captured_sites"]
    post_turn_logits = engine._current_slot().last_logits.clone()

    # Compare post-strip KV against fresh stripped-tape prefill on a second slot:
    stripped_spans = [
        {"bank": "Base", "pen": "HarnessPen", "token_ids": seq},
        *[
            {"bank": sp["consumer_bank"], "pen": sp["pen"], "token_ids": sp["token_ids"]}
            for sp in gen["spans"]
        ],
    ]
    engine.select_kv_slot("fresh_check")
    engine.reset_session()
    for sp in stripped_spans:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "fresh_check", "bank": sp["bank"], "token_batches": [sp["token_ids"]]},
        )
    fresh_logits = engine._kv_slots["fresh_check"].last_logits
    strip_diff = float((post_turn_logits - fresh_logits).abs().max().item())
    assert strip_diff < 1e-5, f"Expected thinking-strip parity < 1e-5, got {strip_diff}"

    rep = handle_inkling_worker_request(
        engine,
        {
            "op": "replay_from_snapshot",
            "kv_slot": "default",
            "snapshot_id": "pre_t0",
            "prefix_unchanged_tokens": len(seq),
            "suffix_spans": [
                {"bank": "Base", "pen": "HarnessPen", "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 65, TOK_END_MESSAGE]}
            ],
        },
    )
    assert rep["seq_len_after"] == len(seq) + 4

    with tempfile.TemporaryDirectory() as tmp:
        sc_path = Path(tmp) / "visit48.safetensors"
        sc_resp = handle_inkling_worker_request(
            engine,
            {
                "op": "capture_visit48_sidecar",
                "kv_slot": "default",
                "output_safetensors_path": str(sc_path),
                "top_k_coda_logits": 4,
            },
        )
        assert sc_resp["schema_version"] == PORTIA_INKLING_VISIT48_SCHEMA_V1
        bundle = load_visit48_sidecar(sc_path)
        assert len(bundle.visit_steps) == 48

    summary = {
        "status": "OK",
        "max_split_lse_fp32_diff": max_step_diff,
        "conv3_bleed": conv3_bleed,
        "thinking_strip_diff": strip_diff,
        "payload_text": gen["payload_text"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary
