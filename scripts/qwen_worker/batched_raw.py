"""Batched `[B, ...]` unframed raw BPE token decoder (`generate_raw_tokens_batch_qwen`)
with left-padded RoPE-exact prefill, lockstep `[B]` `TorchTensorVm`, and `[B, T, num_banks]` `register_mux`."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import math
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import token_or_length_stop
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.tensor_vm import TorchTensorVm
from worker_common.sampling import QwenSamplingVocabulary

from .siblings import (
    _Mux,
    _acquire_tensor_vm,
    _build_mux,
    _resolve_stop_ids,
    _sample_with_generator,
    _strict_nonbool_int,
)

_VM_STATE_ATTRS: tuple[str, ...] = (
    "lane_mode",
    "stack_ram",
    "regs",
    "emit_queue",
    "acc",
    "bool_kw",
    "emit_len",
    "emit_pos",
    "draining",
    "last_emit",
    "layout_state",
    "kw_state",
    "struct_state",
    "aux_state",
    "json_state",
    "cur_word_hash",
    "counters",
    "kw_counters",
    "turn_state",
    "in_assistant",
    "p_latch_st",
    "p_int_st",
    "p_dig_acc",
    "last_prompt_int",
    "latch_flags",
    "dyn_min_words",
    "dyn_max_words",
    "dyn_min_sentences",
    "dyn_max_sentences",
    "dyn_min_paragraphs",
    "dyn_max_paragraphs",
    "dyn_star_paragraphs",
    "dyn_cand_sections",
    "dyn_min_bullets",
    "dyn_max_bullets",
    "dyn_min_highlights",
    "dyn_min_placeholders",
    "dyn_min_cap_words",
    "dyn_max_cap_words",
    "dyn_ban_letter_mask",
    "forbid_hashes",
    "forbid_cnt",
    "p_layout_state",
    "p_word_idx",
    "p_num_word_idx",
    "p_cmp_kind",
    "in_cap_freq_clause",
    "in_highlight_clause",
    "p_forbid_mode",
    "p_cur_word_hash",
    "p_ban_letter_mode",
    "p_letter_hash",
    "p_letter_mask_acc",
    "v4_regs",
    "dyn_kw_toks",
)


def _step_tensor_vm_batch_masked(
    vm: TorchTensorVm,
    token_ids_1d: torch.Tensor,
    active_mask_1d: torch.Tensor,
    *,
    compute_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Step `vm` on lanes where `active_mask_1d` is True while freezing inactive lanes bit-for-bit."""
    cur_out = vm.step_batch(
        token_ids_1d,
        lane_mask=active_mask_1d,
        compute_output=compute_output,
    )
    if not compute_output or cur_out is None:
        return None
    return (
        cur_out.emit_active.to(device=vm.dev, dtype=torch.bool),
        cur_out.constraint_mask.to(device=vm.dev, dtype=torch.bool),
        cur_out.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
    )


def _prepare_tensor_vm_for_decode_batch(
    vm: TorchTensorVm,
    prompts_token_ids: Sequence[Sequence[int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Step ragged non-pad prompt tokens per lane when `step_prompt_tokens == True` so every lane
    reaches the exact same `TorchTensorVm` state as an individual `B = 1` run."""
    vm.reset()
    vm_cfg = vm.manifest.get("config") if isinstance(vm.manifest.get("config"), dict) else {}
    step_prompt = bool(vm_cfg.get("step_prompt_tokens", False))
    if step_prompt:
        batch_b = len(prompts_token_ids)
        l_max = max((len(p) for p in prompts_token_ids), default=0)
        if l_max > 0:
            prompt_mat = torch.zeros((l_max, batch_b), dtype=torch.long, device="cpu")
            valid_mat = torch.zeros((l_max, batch_b), dtype=torch.bool, device="cpu")
            for b_idx, p_ids in enumerate(prompts_token_ids):
                plen = len(p_ids)
                if plen > 0:
                    prompt_mat[:plen, b_idx] = torch.tensor(p_ids, dtype=torch.long, device="cpu")
                    valid_mat[:plen, b_idx] = True
            prompt_dev = prompt_mat.to(device=vm.dev)
            valid_dev = valid_mat.to(device=vm.dev)
            for col in range(l_max):
                _step_tensor_vm_batch_masked(
                    vm, prompt_dev[col], valid_dev[col], compute_output=False
                )
        still_in_prompt = (vm.tbl["turn_state_flags"][vm.turn_state] & 2) != 0
        if bool(still_in_prompt.any()):
            b_out = vm.begin_assistant_turn(still_in_prompt)
            return (
                b_out.emit_active.to(device=vm.dev, dtype=torch.bool),
                b_out.constraint_mask.to(device=vm.dev, dtype=torch.bool),
                b_out.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
            )
    cur_out = vm.current_step_output()
    return (
        cur_out.emit_active.to(device=vm.dev, dtype=torch.bool),
        cur_out.constraint_mask.to(device=vm.dev, dtype=torch.bool),
        cur_out.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
    )


def _apply_tensor_vm_to_logits_batch(
    raw_logits: torch.Tensor,
    vm: TorchTensorVm,
    cur_emit_act: torch.Tensor,
    cur_cmask: torch.Tensor,
    cur_emit_logit_delta: torch.Tensor,
    alive_mask: torch.Tensor,
    *,
    constraint_penalty: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply `TorchTensorVm` emit bias & constraint penalty onto `[B, V_logits]` `raw_logits` for active lanes.
    Preserves bit-exact `0.0` float perturbation (and signbit) on every lane where `~emit_act[b]` and `cmask[b].all()`."""
    dev_l = raw_logits.device
    alive_dev = alive_mask.to(device=dev_l, dtype=torch.bool)
    emit_dev = cur_emit_act.to(device=dev_l, dtype=torch.bool)
    is_static_all_true = cur_cmask is getattr(vm, "_all_true_cmask", None)
    cmask_dev = (
        cur_cmask
        if cur_cmask.device == dev_l and cur_cmask.dtype == torch.bool
        else cur_cmask.to(device=dev_l, dtype=torch.bool)
    )
    has_disallow = torch.zeros_like(emit_dev) if is_static_all_true else (~cmask_dev.all(dim=-1))
    lane_act = alive_dev & (emit_dev | has_disallow)
    if not bool(lane_act.any()):
        return raw_logits, lane_act

    if getattr(vm, "enable_latches", False):
        rescue_cand = alive_dev & has_disallow & (~emit_dev)
        if bool(rescue_cand.any()):
            r_out = vm.arm_eos_rescue_from_logits(raw_logits, rescue_cand)
            emit_dev = r_out.emit_active.to(device=dev_l, dtype=torch.bool)
            cmask_dev = r_out.constraint_mask.to(device=dev_l, dtype=torch.bool)
            cur_emit_logit_delta = r_out.emit_logit_delta
            has_disallow = ~cmask_dev.all(dim=-1)
            lane_act = alive_dev & (emit_dev | has_disallow)

    base_f32 = raw_logits.detach().to(dtype=torch.float32)
    patched = base_f32.clone()
    v_logits = int(patched.shape[-1])
    v_vm = int(vm.V)
    v_common = min(v_logits, v_vm)

    emit_rows = alive_dev & emit_dev
    mask_rows = alive_dev & has_disallow
    if v_common > 0:
        if bool(emit_rows.any()):
            delta_dev = cur_emit_logit_delta[:, :v_common].to(device=dev_l, dtype=torch.float32)
            patched[:, :v_common] = torch.where(
                emit_rows[:, None],
                patched[:, :v_common] + delta_dev,
                patched[:, :v_common],
            )
        if bool(mask_rows.any()):
            disallowed = mask_rows[:, None] & (~cmask_dev[:, :v_common])
            patched[:, :v_common] = torch.where(
                disallowed,
                patched[:, :v_common] - constraint_penalty,
                patched[:, :v_common],
            )
    if v_logits > v_vm:
        patched[:, v_vm:] = torch.where(
            lane_act[:, None],
            patched[:, v_vm:] - constraint_penalty,
            patched[:, v_vm:],
        )
    return patched, lane_act


@contextlib.contextmanager
def _batched_mux_scope(
    engine: Any,
    bank_names: Sequence[str],
    flags_box: list[torch.Tensor],
    *, physical: bool = False,
) -> Iterator[None]:
    """Mount `Base` and gate candidate SwiGLU bank MLP deltas per `(batch_lane, seq_pos, bank)` via `[B, T, num_banks]` bool flags."""
    if bool(getattr(engine, "_in_mux_scope", False)):
        raise RuntimeError("Nested mux_scope is forbidden; detach outer mux_scope first")
    bank_list = list(bank_names)
    num_banks = len(bank_list)
    if num_banks < 1:
        raise ValueError("register_mux requires at least one bank")

    engine._in_mux_scope = True
    handles: list[Any] = []
    try:
        engine._mount_bank("Base")
        layers = unwrap_text_backbone(engine.model).layers
        per_layer_banks: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for b_idx, b_name in enumerate(bank_list):
            if b_name == "Base":
                continue
            lmap = engine.cartridges.get(b_name)
            if not isinstance(lmap, dict):
                raise ValueError(f"register_mux bank {b_name!r} is not mounted on engine")
            for l_str, entries in lmap.items():
                l_idx = int(l_str)
                if not 0 <= l_idx < len(layers):
                    raise ValueError(f"register_mux bank {b_name!r} layer {l_idx} out of bounds")
                if physical:
                    from worker_common.banks import stage_qwen_mlp_slot_entries
                    projs = stage_qwen_mlp_slot_entries(layers[l_idx].mlp, entries, torch_mod=engine.torch, cache_in_dict=True)
                    per_layer_banks.setdefault(l_idx, []).append((b_idx, projs))
                else:
                    projs = engine._stage_candidate_bank_projections(layers[l_idx].mlp, entries)
                    if projs is not None:
                        per_layer_banks.setdefault(l_idx, []).append((b_idx, projs[0], projs[1], projs[2]))

        def _make_batched_mlp_hook(
            bank_specs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
        ) -> Any:
            def _hook(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
                if not args or not bank_specs:
                    return out
                x_in = args[0]
                out_t = out[0] if isinstance(out, tuple) else out
                cur_flags = flags_box[0].to(device=out_t.device, dtype=torch.bool)
                if x_in.ndim != 3 or cur_flags.ndim != 3:
                    raise ValueError(
                        f"Unsupported shapes in batched mux hook: x_in={tuple(x_in.shape)}, flags={tuple(cur_flags.shape)}"
                    )
                if (
                    int(cur_flags.shape[0]) != int(x_in.shape[0])
                    or int(cur_flags.shape[1]) != int(x_in.shape[1])
                    or int(cur_flags.shape[2]) != num_banks
                ):
                    raise ValueError(
                        f"Batched mux flags shape {tuple(cur_flags.shape)} != expected "
                        f"({int(x_in.shape[0])}, {int(x_in.shape[1])}, {num_banks})"
                    )
                acc = out_t
                zeros = torch.zeros_like(out_t)
                for b_idx, wg, wu, wd in bank_specs:
                    mask_b = cur_flags[:, :, b_idx].unsqueeze(-1)
                    x_cast = x_in.to(dtype=wg.dtype)
                    act = F.silu(F.linear(x_cast, wg)) * F.linear(x_cast, wu)
                    v_delta = F.linear(act, wd).to(dtype=out_t.dtype)
                    acc = acc + torch.where(mask_b, v_delta, zeros)
                return (acc,) + out[1:] if isinstance(out, tuple) else acc

            return _hook

        def physical_forward(mlp: Any, bank_specs: list[Any]) -> Any:
            def forward(hidden: torch.Tensor) -> torch.Tensor:
                flags = flags_box[0].to(device=hidden.device, dtype=torch.bool)
                if hidden.ndim != 3 or tuple(flags.shape) != (*hidden.shape[:2], num_banks):
                    raise ValueError(f"Batched mux flags shape {tuple(flags.shape)} incompatible with {tuple(hidden.shape)}")
                if bool((flags.sum(dim=-1) > 1).any()):
                    raise ValueError("physical bank routing requires at most one bank per position")
                flat = hidden.reshape(-1, hidden.shape[-1])
                gate, up = mlp.gate_proj(flat), mlp.up_proj(flat)
                output = torch.empty_like(flat)
                assigned = torch.zeros(flat.shape[0], device=flat.device, dtype=torch.bool)
                for bank_index, slots in bank_specs:
                    positions = flags[..., bank_index].reshape(-1).nonzero().flatten()
                    if positions.numel() == 0:
                        continue
                    assigned[positions] = True
                    active = flat.index_select(0, positions)
                    active_gate, active_up = gate.index_select(0, positions), up.index_select(0, positions)
                    for lo, hi, w_gate, w_up, _ in slots:
                        active_gate[:, lo:hi] = F.linear(active, w_gate)
                        active_up[:, lo:hi] = F.linear(active, w_up)
                    down = mlp.down_proj.weight
                    # Preserve the complete physical dot product and its single BF16
                    # rounding, while saving only the modified reserved columns.
                    saved = [(lo, hi, down[:, lo:hi].clone()) for lo, hi, _, _, _ in slots]
                    try:
                        with torch.no_grad():
                            for lo, hi, _, _, w_down in slots:
                                down[:, lo:hi].copy_(w_down)
                            act = mlp.act_fn(active_gate) * active_up
                            output.index_copy_(0, positions, F.linear(act, down, mlp.down_proj.bias))
                    finally:
                        try:
                            with torch.no_grad():
                                for lo, hi, original in saved:
                                    down[:, lo:hi].copy_(original)
                        except BaseException as exc:
                            engine._worker_poisoned = True
                            engine._worker_poison_reason = f"physical mux restoration failed: {exc}"
                            raise RuntimeError(f"worker_poisoned: {engine._worker_poison_reason}") from exc
                base = (~assigned).nonzero().flatten()
                if base.numel():
                    act = mlp.act_fn(gate.index_select(0, base)) * up.index_select(0, base)
                    output.index_copy_(0, base, mlp.down_proj(act))
                return output.view_as(hidden)
            return forward

        for l_idx in sorted(per_layer_banks):
            mlp_mod = layers[l_idx].mlp
            if physical:
                had_forward = "forward" in mlp_mod.__dict__
                original = mlp_mod.__dict__.get("forward")
                def restore(m=mlp_mod, had=had_forward, old=original):
                    if had:
                        m.forward = old
                    else:
                        delattr(m, "forward")
                handles.append(restore)
                mlp_mod.forward = physical_forward(mlp_mod, per_layer_banks[l_idx])
            else:
                if not hasattr(mlp_mod, "register_forward_hook"):
                    raise RuntimeError(f"Layer {l_idx} mlp does not support register_forward_hook for register_mux")
                handles.append(mlp_mod.register_forward_hook(_make_batched_mlp_hook(per_layer_banks[l_idx])))
        yield
    finally:
        engine._in_mux_scope = False
        restoration_error = None
        for h in reversed(handles):
            try:
                h() if physical else h.remove()
            except BaseException as exc:
                restoration_error = restoration_error or exc
        if restoration_error is not None:
            engine._worker_poisoned = True
            engine._worker_poison_reason = f"mux scope restoration failed: {restoration_error}"
            raise RuntimeError(f"worker_poisoned: {engine._worker_poison_reason}") from restoration_error


def _parse_prompts_batch(engine: Any, req: dict[str, Any]) -> list[list[int]]:
    raw_toks = req.get("prompts_token_ids")
    raw_texts = req.get("prompts_text")
    if raw_toks is not None and raw_texts is not None:
        raise ValueError("generate_raw_tokens_batch cannot specify both prompts_token_ids and prompts_text")
    if raw_toks is not None:
        if not isinstance(raw_toks, list) or len(raw_toks) < 1:
            raise ValueError("prompts_token_ids must be a non-empty list of non-empty token-ID lists")
        prompts: list[list[int]] = []
        for idx, row in enumerate(raw_toks):
            if not isinstance(row, list) or len(row) < 1:
                raise ValueError(f"prompts_token_ids[{idx}] must be a non-empty list of token IDs")
            parsed_row = [_strict_nonbool_int(t, f"prompts_token_ids[{idx}]") for t in row]
            if any(t < 0 for t in parsed_row):
                raise ValueError(f"prompts_token_ids[{idx}] contains negative token ID")
            prompts.append(parsed_row)
        return prompts
    if raw_texts is not None:
        if not isinstance(raw_texts, list) or len(raw_texts) < 1:
            raise ValueError("prompts_text must be a non-empty list of strings")
        prompts = []
        for idx, text in enumerate(raw_texts):
            if not isinstance(text, str):
                raise ValueError(f"prompts_text[{idx}] must be a string")
            encoded = [int(t) for t in engine.tokenizer.encode(text, add_special_tokens=False)]
            if len(encoded) < 1:
                raise ValueError(f"prompts_text[{idx}] encoded to 0 tokens")
            prompts.append(encoded)
        return prompts
    raise ValueError("generate_raw_tokens_batch requires non-empty prompts_token_ids or prompts_text")


def _parse_stop_text_delimiters(raw_delims: Any) -> tuple[str, ...]:
    if raw_delims is None:
        return ()
    if not isinstance(raw_delims, (list, tuple)):
        raise ValueError("stop_text_delimiters must be a list of non-empty strings")
    out: list[str] = []
    for idx, item in enumerate(raw_delims):
        if not isinstance(item, str) or len(item) == 0:
            raise ValueError(f"stop_text_delimiters[{idx}] must be a non-empty string")
        if item not in out:
            out.append(item)
    return tuple(out)


def _resolve_pad_token_id(engine: Any) -> int:
    raw_pad = getattr(getattr(engine, "tokenizer", None), "pad_token_id", None)
    pad_id = int(raw_pad) if isinstance(raw_pad, int) and not isinstance(raw_pad, bool) and raw_pad >= 0 else 0
    cfg = getattr(getattr(engine, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 0)
    if vocab_sz > 0 and pad_id >= vocab_sz:
        return 0
    return pad_id


def generate_raw_tokens_batch_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Execute lockstep `[B, ...]` unframed raw token generation across `B >= 1` ragged prompts
    without mutating named `engine._kv_slots`."""
    prompts_token_ids = _parse_prompts_batch(engine, req)
    batch_b = len(prompts_token_ids)
    vocabulary = QwenSamplingVocabulary.from_tokenizer(engine.tokenizer)

    bank = req.get("bank", "Base")
    max_new_tokens = _strict_nonbool_int(req.get("max_new_tokens", 64), "max_new_tokens")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be >= 0")
    temperature = float(req.get("temperature", 0.0))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature ({temperature}) must be finite and >= 0.0")
    raw_top_p = req.get("top_p")
    top_p = None if raw_top_p is None else float(raw_top_p)
    if top_p is not None and (not math.isfinite(top_p) or not (0.0 < top_p <= 1.0)):
        raise ValueError(f"top_p ({top_p}) must be finite and in (0.0, 1.0]")
    raw_min_p = req.get("min_p")
    min_p = None if raw_min_p is None else float(raw_min_p)
    if min_p is not None and (not math.isfinite(min_p) or not (0.0 <= min_p <= 1.0)):
        raise ValueError(f"min_p ({min_p}) must be finite and in [0.0, 1.0]")

    raw_seed = req.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 20261126
    seed_u63 = seed & 0x7FFF_FFFF_FFFF_FFFF
    consume_stop_token = bool(req.get("consume_stop_token", False))
    consume_final_token = bool(req.get("consume_final_token", True))

    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    stop_set = frozenset(stop_ids)
    stop_delims = _parse_stop_text_delimiters(req.get("stop_text_delimiters"))
    tail_tok_window = max(24, max((len(d) for d in stop_delims), default=0) + 16)

    raw_mux = req.get("register_mux")
    mux: _Mux | None = _build_mux(engine, raw_mux) if raw_mux is not None else None
    raw_vm_dir = req.get("tensor_vm_bundle_dir")
    vm: TorchTensorVm | None = (
        _acquire_tensor_vm(engine, raw_vm_dir, batch_b) if raw_vm_dir is not None else None
    )
    vm_constraint_penalty = (
        float((vm.manifest.get("config") or {}).get("constraint_logit_penalty", 1e4))
        if vm is not None
        else 1e4
    )

    dev = getattr(engine, "device", torch.device("cpu"))
    pad_id = _resolve_pad_token_id(engine)
    l_max = max(len(p) for p in prompts_token_ids)

    inp_cpu = torch.full((batch_b, l_max), pad_id, dtype=torch.long, device="cpu")
    amask_cpu = torch.zeros((batch_b, l_max), dtype=torch.long, device="cpu")
    for b_idx, p_ids in enumerate(prompts_token_ids):
        plen = len(p_ids)
        inp_cpu[b_idx, l_max - plen :] = torch.tensor(p_ids, dtype=torch.long, device="cpu")
        amask_cpu[b_idx, l_max - plen :] = 1

    inp_prefill = inp_cpu.to(device=dev)
    attention_mask = amask_cpu.to(device=dev)
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

    mux_init_state = int(raw_mux.get("initial_state", 0)) if isinstance(raw_mux, dict) else 0
    mux_states: list[int] = [mux_init_state for _ in range(batch_b)]
    mux_any_active: list[bool] = [False for _ in range(batch_b)]
    mux_non_base_cols: list[int] = (
        [bi for bi, bname in enumerate(mux.bank_names) if bname != "Base"] if mux is not None else []
    )
    mux_class_list: list[int] = mux.class_of_vocab.tolist() if mux is not None else []
    mux_trans_list: list[list[int]] = mux.transition_table.tolist() if mux is not None else []
    mux_enable_bool_cpu: torch.Tensor | None = (
        (mux.state_bank_enable.detach().to(device="cpu") >= 0.5) if mux is not None else None
    )
    mux_enable_list: list[list[bool]] = (
        mux_enable_bool_cpu.tolist() if mux_enable_bool_cpu is not None else []
    )
    mux_v_lim = len(mux_class_list)

    prefill_mux_flags: torch.Tensor | None = None
    if mux is not None and mux_enable_bool_cpu is not None:
        pf_cpu = torch.zeros((batch_b, l_max, mux.num_banks), dtype=torch.bool, device="cpu")
        for b_idx, p_ids in enumerate(prompts_token_ids):
            pad_len = l_max - len(p_ids)
            st = mux_init_state
            row_act = False
            for j_pos, tid in enumerate(p_ids):
                if not (0 <= tid < mux_v_lim):
                    raise ValueError(f"Token ID {tid} out of bounds for register_mux vocab ({mux_v_lim})")
                st = mux_trans_list[st][mux_class_list[tid]]
                pf_cpu[b_idx, pad_len + j_pos] = mux_enable_bool_cpu[st]
                if not row_act:
                    en_row = mux_enable_list[st]
                    if st != mux_init_state or any(en_row[bi] for bi in mux_non_base_cols):
                        row_act = True
            mux_states[b_idx] = st
            mux_any_active[b_idx] = row_act
        prefill_mux_flags = pf_cpu.to(device=dev)

    generators: list[torch.Generator] = []
    if temperature > 1e-8:
        for _ in range(batch_b):
            g = torch.Generator(device="cpu")
            g.manual_seed(seed_u63)
            generators.append(g)

    lane_emitted: list[list[int]] = [[] for _ in range(batch_b)]
    lane_raw_stop: list[int | None] = [None for _ in range(batch_b)]
    lane_delim_stopped: list[bool] = [False for _ in range(batch_b)]
    lane_delim_trimmed_ids: list[list[int] | None] = [None for _ in range(batch_b)]
    lane_delim_trimmed_text: list[str | None] = [None for _ in range(batch_b)]
    lane_consumed_generated: list[int] = [0 for _ in range(batch_b)]
    vm_ever_active_dev = torch.zeros((batch_b,), dtype=torch.bool, device=dev)

    def _step_mux_lanes(next_tids: list[int], consume_flags: list[bool]) -> torch.Tensor:
        assert mux is not None and mux_enable_bool_cpu is not None
        step_flags_cpu = torch.zeros((batch_b, 1, mux.num_banks), dtype=torch.bool, device="cpu")
        for b_idx in range(batch_b):
            if not consume_flags[b_idx]:
                continue
            tid = next_tids[b_idx]
            if not (0 <= tid < mux_v_lim):
                raise ValueError(f"Token ID {tid} out of bounds for register_mux vocab ({mux_v_lim})")
            st = mux_trans_list[mux_states[b_idx]][mux_class_list[tid]]
            mux_states[b_idx] = st
            step_flags_cpu[b_idx, 0] = mux_enable_bool_cpu[st]
            if not mux_any_active[b_idx]:
                en_row = mux_enable_list[st]
                if st != mux_init_state or any(en_row[bi] for bi in mux_non_base_cols):
                    mux_any_active[b_idx] = True
        return step_flags_cpu.to(device=dev)

    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        scope_ctx: contextlib.AbstractContextManager[None]
        flags_box: list[torch.Tensor] = []
        if mux is not None:
            assert prefill_mux_flags is not None
            flags_box.append(prefill_mux_flags)
            scope_ctx = _batched_mux_scope(engine, mux.bank_names, flags_box)
        else:
            engine._mount_bank(bank)
            scope_ctx = contextlib.nullcontext()

        with scope_ctx, torch.no_grad():
            pre_out = engine.model(
                input_ids=inp_prefill,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                use_cache=max_new_tokens > 0,
                logits_to_keep=1,
            )
            cur_logits = pre_out.logits[:, -1, :]
            if mux is not None and not bool(torch.isfinite(cur_logits).all()):
                raise RuntimeError("Enabled mux bank produced non-finite prefill logits")
            pkv = pre_out.cache

            cur_emit_act: torch.Tensor | None = None
            cur_cmask: torch.Tensor | None = None
            cur_emit_logit_delta: torch.Tensor | None = None
            if vm is not None:
                cur_emit_act, cur_cmask, cur_emit_logit_delta = _prepare_tensor_vm_for_decode_batch(
                    vm, prompts_token_ids
                )

            alive_list = [True for _ in range(batch_b)]
            cur_pos = position_ids[:, -1:]
            ones_col = torch.ones((batch_b, 1), dtype=torch.long, device=dev)

            for step_i in range(max_new_tokens):
                if not any(alive_list):
                    break
                alive_dev = torch.tensor(alive_list, dtype=torch.bool, device=dev)
                step_logits = cur_logits
                if vm is not None:
                    assert cur_emit_act is not None and cur_cmask is not None and cur_emit_logit_delta is not None
                    step_logits, lane_vm_act = _apply_tensor_vm_to_logits_batch(
                        step_logits,
                        vm,
                        cur_emit_act,
                        cur_cmask,
                        cur_emit_logit_delta,
                        alive_dev,
                        constraint_penalty=vm_constraint_penalty,
                    )
                    vm_ever_active_dev = vm_ever_active_dev | lane_vm_act

                if temperature <= 1e-8:
                    scores, indices = vocabulary.mask_logits(step_logits.detach()).max(dim=-1)
                    indices = indices.masked_fill(~torch.isfinite(scores), -1)
                    sampled_tids = indices.tolist()
                    if any(alive and tid < 0 for alive, tid in zip(alive_list, sampled_tids)):
                        raise RuntimeError("no finite legal token in active Qwen batch lane")
                else:
                    sampled_tids = [pad_id for _ in range(batch_b)]
                    for b_idx in range(batch_b):
                        if alive_list[b_idx]:
                            sampled_tids[b_idx] = _sample_with_generator(
                                step_logits[b_idx],
                                vocabulary=vocabulary,
                                temperature=temperature,
                                top_p=top_p,
                                min_p=min_p,
                                generator=generators[b_idx],
                            )

                just_hit_stop_tok = [False for _ in range(batch_b)]
                for b_idx in range(batch_b):
                    if not alive_list[b_idx]:
                        continue
                    ntid = sampled_tids[b_idx]
                    lane_emitted[b_idx].append(ntid)
                    if ntid in stop_set:
                        lane_raw_stop[b_idx] = ntid
                        alive_list[b_idx] = False
                        just_hit_stop_tok[b_idx] = True

                if stop_delims and (((step_i + 1) % 4 == 0) or (step_i + 1 == max_new_tokens)):
                    for b_idx in range(batch_b):
                        if not alive_list[b_idx]:
                            continue
                        em_b = lane_emitted[b_idx]
                        tail_ids = em_b[-tail_tok_window:]
                        tail_txt = engine._decode_token_ids(tail_ids)
                        if any(d in tail_txt for d in stop_delims):
                            full_txt = (
                                tail_txt if len(em_b) <= tail_tok_window else engine._decode_token_ids(em_b)
                            )
                            hit_positions = [pos for d in stop_delims if (pos := full_txt.find(d)) != -1]
                            if hit_positions:
                                cut_pos = min(hit_positions)
                                trimmed_txt = full_txt[:cut_pos]
                                keep_k = len(em_b)
                                while keep_k > 0:
                                    cand_txt = engine._decode_token_ids(em_b[: keep_k - 1])
                                    if len(cand_txt) >= len(trimmed_txt) and cand_txt.startswith(trimmed_txt):
                                        keep_k -= 1
                                    else:
                                        break
                                lane_delim_trimmed_ids[b_idx] = list(em_b[:keep_k])
                                lane_delim_trimmed_text[b_idx] = trimmed_txt
                                lane_delim_stopped[b_idx] = True
                                alive_list[b_idx] = False

                has_more_steps = (step_i + 1) < max_new_tokens
                consume_flags = [
                    (
                        (just_hit_stop_tok[b_idx] and consume_stop_token)
                        or (alive_list[b_idx] and (has_more_steps or consume_final_token))
                    )
                    for b_idx in range(batch_b)
                ]
                for b_idx in range(batch_b):
                    if consume_flags[b_idx]:
                        lane_consumed_generated[b_idx] += 1

                if vm is not None and any(consume_flags):
                    step_res = _step_tensor_vm_batch_masked(
                        vm,
                        torch.tensor(sampled_tids, dtype=torch.long, device=dev),
                        torch.tensor(consume_flags, dtype=torch.bool, device=dev),
                        compute_output=has_more_steps and any(alive_list),
                    )
                    if step_res is not None:
                        cur_emit_act, cur_cmask, cur_emit_logit_delta = step_res
                if mux is not None and any(consume_flags):
                    step_mux_flags = _step_mux_lanes(sampled_tids, consume_flags)
                    flags_box[0] = step_mux_flags

                if not has_more_steps or not any(alive_list):
                    break

                if mux is not None and not any(consume_flags):
                    flags_box[0] = torch.zeros((batch_b, 1, mux.num_banks), dtype=torch.bool, device=dev)

                fwd_ids = [
                    sampled_tids[b_idx] if alive_list[b_idx] else pad_id for b_idx in range(batch_b)
                ]
                inp_step = torch.tensor(fwd_ids, dtype=torch.long, device=dev).unsqueeze(-1)
                attention_mask = torch.cat([attention_mask, ones_col], dim=-1)
                cur_pos = cur_pos + 1
                step_out = engine.model(
                    input_ids=inp_step,
                    attention_mask=attention_mask,
                    position_ids=cur_pos,
                    cache=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                pkv = step_out.cache
                cur_logits = step_out.logits[:, -1, :]
                if mux is not None and not bool(torch.isfinite(cur_logits[torch.tensor(alive_list, device=dev)]).all()):
                    raise RuntimeError("Enabled mux bank produced non-finite decode logits")
    finally:
        engine._write_model_rope_deltas(saved_rope)

    vm_ever_active_list = [bool(x) for x in vm_ever_active_dev.tolist()]
    items_wire: list[dict[str, Any]] = []
    for b_idx in range(batch_b):
        raw_stop_b = lane_raw_stop[b_idx]
        if lane_delim_stopped[b_idx]:
            content_ids = lane_delim_trimmed_ids[b_idx] or []
            decoded_text = lane_delim_trimmed_text[b_idx] or ""
            stop_reason = {"kind": "stop_delimiter"}
            seq_len_after = len(prompts_token_ids[b_idx]) + len(content_ids)
        else:
            em_b = lane_emitted[b_idx]
            content_ids = em_b[:-1] if raw_stop_b is not None and em_b else list(em_b)
            decoded_text = engine._decode_token_ids(content_ids)
            stop_reason = token_or_length_stop(raw_stop_b)
            seq_len_after = len(prompts_token_ids[b_idx]) + lane_consumed_generated[b_idx]

        entry: dict[str, Any] = {
            "emitted_token_ids": content_ids,
            "text": decoded_text,
            "stop_reason": stop_reason,
            "seq_len_after": seq_len_after,
        }
        if mux is not None:
            entry["final_mux_state"] = int(mux_states[b_idx])
            entry["mux_any_active"] = bool(mux_any_active[b_idx])
        if vm is not None:
            entry["tensor_vm_any_active"] = bool(vm_ever_active_list[b_idx])
        items_wire.append(entry)

    return {
        "status": "generated_raw_tokens_batch",
        "items": items_wire,
    }
