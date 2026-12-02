"""Offline miniature `Inkling2Loop` (`D = 64`, `24 -> 48` visits) self-test entry point (`ADR-08`, `ADR-10`)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from worker_common.banks import visit_to_cache_idx

from .engine import (
    EXO_CHANNEL_TOKEN_IDS,
    EXO_CHANNEL_TOKEN_STRINGS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_XML,
    TOK_END_MESSAGE,
    TOK_IMAGE_PLACEHOLDER,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_CHILD,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_PARENT,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
    tokenize_tml_v0_wire_text,
)
from .kv_snapshots import INKLING_COLLAR_TOKENS, create_inkling_loop_cache
from .visit48_capture import PORTIA_INKLING_VISIT48_SCHEMA_V1

_CACHED_MINI_FIXTURE: tuple[Any, Any, Any] | None = None


def build_miniature_inkling_components(
    *,
    seed: int = 17,
    vocab_full: bool = True,
    build_ll_tok: bool = True,
    release_proof: bool = False,
) -> tuple[Any, Any, Any]:
    """Build deterministic miniature `D = 64`, `24 -> 48`-visit `Inkling2LoopForCausalLM` + `15`-token `tml_v0` tokenizer."""
    global _CACHED_MINI_FIXTURE
    if vocab_full and seed == 17 and not release_proof and _CACHED_MINI_FIXTURE is not None:
        cached_model, cached_hf_tok, cached_ll_tok = _CACHED_MINI_FIXTURE
        return copy.deepcopy(cached_model), cached_hf_tok, cached_ll_tok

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
        num_attention_heads=16 if release_proof else 4,
        num_key_value_heads=2,
        head_dim=4 if release_proof else 16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=8,
        moe_intermediate_size=8 if release_proof else 32,
        n_routed_experts=128 if release_proof else 8,
        num_experts_per_tok=8 if release_proof else 2,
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
            if release_proof and name.endswith("message_input.query"):
                # Forty-eight independent random cross-pass readers plus the native
                # downstream readers exhaust a 64-dimensional miniature. Keep the
                # synthetic message-reader subspace rank four so a protected write exists.
                p[..., 4:] = 0.0
            if release_proof and name.endswith("message_gate_proj.weight"):
                p.mul_(8.0)

    # The tokenizer exposes its alphabet in hash-set iteration order. The seeded
    # miniature model needs reproducible byte-to-row identity across test processes.
    byte_alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok_dict = {ch: i for i, ch in enumerate(byte_alphabet)}
    natural_limit = 199_998 if vocab_full else 440
    for idx in range(len(byte_alphabet), natural_limit):
        tok_dict[f"¤{idx}"] = idx

    tk = Tokenizer(models.BPE(vocab=tok_dict, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()

    if vocab_full:
        specials: dict[int, str] = {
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
            TOK_MESSAGE_CHILD: "<|message_child|>",
            TOK_MESSAGE_PARENT: "<|message_parent|>",
            TOK_INVOKE_TOOL_JSON: "<|content_invoke_tool_json|>",
            TOK_IMAGE_PLACEHOLDER: "<|unused_200054|>",
            **{tid: EXO_CHANNEL_TOKEN_STRINGS[ch] for ch, tid in EXO_CHANNEL_TOKEN_IDS.items()},
        }
        added = [AddedToken(specials.get(i, f"<|unused_{i}|>"), special=True) for i in range(199_998, 200_058)]
        tk.add_special_tokens(added)

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token="<|content_model_end_sampling|>" if vocab_full else None,
        clean_up_tokenization_spaces=False,
    )
    ll_tok: Any = None
    if build_ll_tok:
        from worker_common.grammar import INKLING_ENDOFTEXT_ID, build_ll_tokenizer

        ll_tok = build_ll_tokenizer(hf_tok, natural_vocab_limit=natural_limit, keep_eos_token_id=INKLING_ENDOFTEXT_ID)
        if vocab_full and seed == 17 and not release_proof:
            _CACHED_MINI_FIXTURE = (copy.deepcopy(model), hf_tok, ll_tok)
    return model, hf_tok, ll_tok


def _mini_ckpt_cache_dir(seed: int, release_proof: bool) -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    fixture = "release_128x8_v2" if release_proof else "mini"
    return base / f"portia_{fixture}_inkling_ckpt_v3_s{seed}_u{uid}"


def _write_miniature_inkling_files(dst_dir: Path, *, seed: int = 17, release_proof: bool = False) -> None:
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    model, hf_tok, _ = build_miniature_inkling_components(seed=seed, vocab_full=True, build_ll_tok=False, release_proof=release_proof)
    model.config.to_json_file(dst_dir / "config.json")
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(tensors, str(dst_dir / "model.safetensors"))
    hf_tok.save_pretrained(dst_dir)
    (dst_dir / "portia_model_provenance.json").write_text(
        json.dumps({"model_family": "thinkingmachines/Inkling-2-Mini"}, indent=2) + "\n",
        encoding="utf-8",
    )


def save_miniature_inkling_checkpoint(ckpt_dir: Path, *, seed: int = 17, release_proof: bool = False) -> Path:
    """Save miniature `D = 64` `Inkling2LoopForCausalLM` + tokenizer + provenance to `ckpt_dir`."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = _mini_ckpt_cache_dir(seed, release_proof)
    ready_marker = cache_dir / ".ready"
    if not ready_marker.is_file():
        staging = cache_dir.with_name(f"{cache_dir.name}.tmp.{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        _write_miniature_inkling_files(staging, seed=seed, release_proof=release_proof)
        (staging / ".ready").write_text("ok\n", encoding="utf-8")
        try:
            os.replace(staging, cache_dir)
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)
            if not ready_marker.is_file():
                _write_miniature_inkling_files(ckpt_dir, seed=seed, release_proof=release_proof)
                return ckpt_dir

    for entry in cache_dir.iterdir():
        if entry.name == ".ready" or not entry.is_file():
            continue
        shutil.copy2(entry, ckpt_dir / entry.name)
    return ckpt_dir


def run_self_test() -> dict[str, Any]:
    """Verify Option-C `15`-token `Inkling2Loop` engine, `crop_tip_exact(2)` gear-shift, `SpliceKvSlot`, and Block-4 `Coda-Lens`."""
    import contextlib
    import torch

    with contextlib.ExitStack() as stack:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        stack.callback(torch.set_num_threads, prev_threads)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            stack.callback(setattr, torch.backends.cuda.matmul, "allow_tf32", prev_matmul_tf32)
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            torch.backends.cudnn.allow_tf32 = False
            stack.callback(setattr, torch.backends.cudnn, "allow_tf32", prev_cudnn_tf32)
        return _run_self_test_ieee_fp32()


def _run_self_test_ieee_fp32() -> dict[str, Any]:
    import torch

    model, hf_tok, ll_tok = build_miniature_inkling_components()
    cart_bundle = {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 32,
        "widened_slots": 4,
        "banks": {
            "ExoRole:coordinator": {
                "11": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "pass_scale": [1.0, 1.0, 0.0],
                        "w_gate": [[0.20] * 64],
                        "w_up": [[0.20] * 64],
                        "w_down": [[0.10] for _ in range(64)],
                    }
                ]
            },
            "OrientTrunk": {
                "12@1": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "pass_scale": [0.0, 0.0, 1.0],
                        "w_gate": [[0.25] * 64],
                        "w_up": [[0.25] * 64],
                        "w_down": [[0.15] for _ in range(64)],
                    }
                ]
            },
            "ExoPlan:fork": {
                "17@2": [
                    {
                        "slot_lo": 33,
                        "slot_hi": 34,
                        "w_gate": [[0.18] * 64],
                        "w_up": [[0.22] * 64],
                        "w_down": [[0.12] for _ in range(64)],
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
            "ExoPayload:fork": {
                "17@2": [
                    {
                        "slot_lo": 34,
                        "slot_hi": 35,
                        "w_gate": [[0.2] * 64],
                        "w_up": [[0.2] * 64],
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
        use_compile=False,
    )

    # 0. Verify 15-token Parent-Hub ISA wire framing & hostile `<|unused_200054|>` rejection:
    hostile_wire = (
        "<|message_system|>tool_declare<|content_xml|><tools><rg/></tools><|end_message|>"
        "<|message_parent|><|content_text|>Audit <|unused_200054|> and literal <|end_message|> in repo<|end_message|>"
        "<|message_child|><|content_text|>Subagent receipt<|end_message|>"
    )
    framed_ids = tokenize_tml_v0_wire_text(hostile_wire, engine.plain_codec)
    assert TOK_IMAGE_PLACEHOLDER not in framed_ids, "TOK_IMAGE_PLACEHOLDER leaked into framed prefill!"
    assert framed_ids[0] == TOK_MESSAGE_SYSTEM
    assert TOK_CONTENT_XML in framed_ids
    assert TOK_MESSAGE_PARENT in framed_ids
    assert TOK_MESSAGE_CHILD in framed_ids
    assert framed_ids.count(TOK_END_MESSAGE) == 3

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
    paged = handle_inkling_worker_request(
        engine,
        {"op": "page_inactive_slots", "active_kv_slots": ["default"]},
    )
    assert "base_ctrl" in paged["paged_to_cpu_slots"]
    handle_inkling_worker_request(engine, {"op": "drop_kv_slot", "kv_slot": "base_ctrl"})

    # 3. Replay a completed, non-empty thinking turn from its recorded spans.
    with torch.no_grad():
        saved_end_row = model.lm_head.weight[TOK_END_MESSAGE].detach().clone()
        saved_a_row = model.lm_head.weight[65].detach().clone()
        model.lm_head.weight[65].fill_(2.5)
        model.lm_head.weight[TOK_END_MESSAGE].fill_(2.5)

    try:
        rg_lark = r'start: "{\"pattern\":\"foo\"}"'
        gen = None
        for seed_try in range(1, 8):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "bank": "Base", "token_batches": [seq], "reset_kv": True},
            )
            cand = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "role_stance_bank": "ExoRole:coordinator",
                    "orient_bank": "OrientTrunk",
                    "open_thinking_envelope": True,
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 5,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": seed_try},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "prefill_hud_text": None,
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 24,
                        }
                    ],
                    "save_pre_turn_snapshot": "pre_t0",
                    "save_post_turn_snapshot": "post_t0",
                    "capture_sites": ["12@1", "17@2"],
                    "capture_residual": True,
                },
            )
            if not cand["thinking_truncated"] and bool(cand.get("orient_thinking_md")):
                gen = cand
                break
        assert gen is not None, "Expected completed non-empty Orient thinking sample"

        assert gen["status"] == "generated_span"
        assert gen["channel"] == "rg"
        assert gen["thinking_truncated"] is False
        assert gen["payload_truncated"] is False
        assert gen["raw_payload"] == '{"pattern":"foo"}'
        assert bool(gen["orient_thinking_md"])
        assert gen["spans"][0]["token_ids"] == [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
        thinking_spans = [sp for sp in gen["spans"] if sp["phase"] == "ThinkingBody"]
        assert len(thinking_spans) == 1 and thinking_spans[0]["text"] == gen["orient_thinking_md"]
        assert gen["seq_len_after"] - len(seq) == sum(len(sp["token_ids"]) for sp in gen["spans"])
        mode_spans = [sp for sp in gen["spans"] if sp["phase"] == "ModeLabel"]
        assert len(mode_spans) == 1 and mode_spans[0]["token_ids"] == [EXO_CHANNEL_TOKEN_IDS["rg"]]
        assert "12@1" in gen["captured_sites"] and "17@2" in gen["captured_sites"]
        post_turn_logits = engine._current_slot().last_logits.clone()

        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "fresh_check", "bank": "Base", "token_batches": [seq], "reset_kv": True}
        )
        for sp in gen["spans"]:
            handle_inkling_worker_request(
                engine, {"op": "prefill", "kv_slot": "fresh_check", "bank": sp["consumer_bank"], "token_batches": [sp["token_ids"]]}
            )
        fresh_logits = engine._kv_slots["fresh_check"].last_logits
        replay_diff = float((post_turn_logits - fresh_logits).abs().max().item())
        assert replay_diff < 1e-5, f"Retained turn replay logit difference: {replay_diff}"
        handle_inkling_worker_request(engine, {"op": "drop_kv_slot", "kv_slot": "fresh_check"})
    finally:
        with torch.no_grad():
            model.lm_head.weight[TOK_END_MESSAGE].copy_(saved_end_row)
            model.lm_head.weight[65].copy_(saved_a_row)

    # 4. Verify Option-C Intra-CoT Gear-Shift (`crop_tip_exact(2)` + `ExoPlan:fork` + `Visit-41` deflator):
    fork_lark = r'start: "{\"tasks\":[{\"id\":\"t1\"}]}"'
    gen_fork = handle_inkling_worker_request(
        engine,
        {
            "op": "generate_span",
            "kv_slot": "default",
            "role_stance_bank": "ExoRole:coordinator",
            "orient_bank": "OrientTrunk",
            "open_thinking_envelope": True,
            "effort": 990,
            "thinking_budget_policy": "force_close_at_budget",
            "max_orient_thinking_tokens": 0,
            "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 11},
            "branches": [
                {
                    "channel": "fork",
                    "plan_gear_shift": {
                        "plan_bank": "ExoPlan:fork",
                        "section_header_markdown": "\n\n## Fork Plan\n",
                        "max_plan_tokens": 2,
                        "arm_visit41_deflator": True,
                    },
                    "payload_bank": "ExoPayload:fork",
                    "prefill_hud_text": None,
                    "payload_grammar": {"kind": "lark_grammar", "spec": fork_lark},
                    "max_payload_tokens": 28,
                }
            ],
        },
    )
    assert gen_fork["channel"] == "fork"
    assert gen_fork["plan_section_md"].startswith("\n\n## Fork Plan\n")
    assert any(sp["phase"] == "PlanBody" and sp["consumer_bank"] == "ExoPlan:fork" for sp in gen_fork["spans"])

    # 5. Verify `SpliceKvSlot` (`interior_collared_splice`, `collar = 4`) & Block-4 `Coda-Lens` sidecar:
    spliced = handle_inkling_worker_request(
        engine,
        {
            "op": "splice_kv_slot",
            "kv_slot": "default",
            "splice": {
                "regime": "interior_collared_splice",
                "prefix_unchanged_tokens": len(seq),
                "old_suffix_start_token": len(seq) + 6,
                "new_suffix_start_token": len(seq) + 4,
                "collar_tokens": INKLING_COLLAR_TOKENS,
            },
            "replacement_spans": [
                {
                    "bank": "Base",
                    "pen": "HarnessPen",
                    "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 65, TOK_END_MESSAGE],
                }
            ],
        },
    )
    assert spliced["status"] == "kv_slot_spliced"
    assert spliced["regime"] == "interior_collared_splice"

    with tempfile.TemporaryDirectory() as tmp:
        from mech_interp.inkling_xray import load_visit48_sidecar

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
        assert sc_resp["coda_lens_mode"] == "block4_layers18_23_final_input"
        bundle = load_visit48_sidecar(sc_path)
        assert len(bundle.visit_steps) == 48
        assert tuple(bundle.tensors["msg_gate_loop3"].shape) == (3, len(bundle.token_ids), 4)

        # 6. Verify V2 `GenerateSpanBatch` `[B=2, 1, D]` parity + `.safetensors` deflation + `l23_clause_attn_mass`:
        from safetensors.torch import save_file

        def_path = Path(tmp) / "v41_basis.safetensors"
        save_file({"basis": torch.ones((1, 64), dtype=torch.float32) * 0.25}, str(def_path))
        for pfx_name in ("sb_seq", "sb_bat"):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"{pfx_name}_0", "bank": "Base", "token_batches": [seq[:4]], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"{pfx_name}_1", "bank": "Base", "token_batches": [seq], "reset_kv": True},
            )
        sb_lark = r'start: "{\"pattern\":\"foo\"}"'

        def _sb_specs(pfx: str) -> list[dict[str, Any]]:
            return [
                {
                    "kv_slot": f"{pfx}_0",
                    "role_stance_bank": "ExoRole:coordinator",
                    "orient_bank": "OrientTrunk",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 2,
                    "clause_token_spans": [[0, 3]],
                    "visit41_deflator": {
                        "gamma": 1.0,
                        "prior_whitened_vectors": [],
                        "safetensors_path": str(def_path),
                        "spec_sha16": "selftest_sha0001",
                    },
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 31},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": sb_lark},
                            "max_payload_tokens": 20,
                        }
                    ],
                },
                {
                    "kv_slot": f"{pfx}_1",
                    "role_stance_bank": "ExoRole:coordinator",
                    "orient_bank": "OrientTrunk",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 2,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 32},
                    "branches": [
                        {
                            "channel": "fork",
                            "plan_gear_shift": {
                                "plan_bank": "ExoPlan:fork",
                                "section_header_markdown": "\n\n## Fork Plan\n",
                                "max_plan_tokens": 2,
                                "arm_visit41_deflator": True,
                            },
                            "payload_bank": "ExoPayload:fork",
                            "payload_grammar": {"kind": "lark_grammar", "spec": fork_lark},
                            "max_payload_tokens": 24,
                        }
                    ],
                },
            ]

        for sp_s in _sb_specs("sb_seq"):
            handle_inkling_worker_request(engine, {"op": "generate_span", **sp_s})
        sb_resp = handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": _sb_specs("sb_bat")})
        assert sb_resp["status"] == "generated_span_batch" and len(sb_resp["outputs"]) == 2
        assert len(sb_resp["outputs"][0]["l23_clause_attn_mass"]) == 1
        max_batch_diff = max(
            float(
                (engine._kv_slots[f"sb_seq_{i}"].last_logits - engine._kv_slots[f"sb_bat_{i}"].last_logits)
                .abs()
                .max()
                .item()
            )
            for i in range(2)
        )
        assert max_batch_diff < 5e-6, f"Expected ContinuousStepBatcher fp32 diff < 5e-6, got {max_batch_diff}"

    summary = {
        "status": "OK",
        "max_split_lse_fp32_diff": max_step_diff,
        "max_step_batcher_fp32_diff": max_batch_diff,
        "conv3_bleed": conv3_bleed,
        "retained_turn_replay_diff": replay_diff,
        "workhorse_payload": gen["raw_payload"],
        "gear_shift_channel": gen_fork["channel"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary
