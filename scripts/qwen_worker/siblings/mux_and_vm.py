"""`BranchlessBankMuxWireSpec` (`_Mux`) state-machine tensors and `TorchTensorVm` glue for `qwen_worker.siblings`."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from worker_common.banks import normalize_bank_key
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.tensor_vm import TorchTensorVm


@dataclass
class _Mux:
    """Materialized tensors and live register state for `BranchlessBankMuxWireSpec` (`Row A2`)."""

    bank_names: list[str]
    num_states: int
    num_banks: int
    num_token_classes: int
    vocab_size: int
    class_of_vocab: torch.Tensor
    transition_table: torch.Tensor
    state_bank_enable: torch.Tensor
    state: torch.Tensor
    flags_buf: torch.Tensor


def _strict_nonbool_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an integer, got {val!r}")
    return int(val)


def _flatten_2d_or_1d_ints(raw: Any, rows: int, cols: int, field_name: str) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list")
    expected = rows * cols
    if raw and isinstance(raw[0], (list, tuple)):
        if len(raw) != rows or any(not isinstance(r, (list, tuple)) or len(r) != cols for r in raw):
            raise ValueError(f"{field_name} 2D shape mismatch; expected [{rows}, {cols}]")
        return [_strict_nonbool_int(x, field_name) for r in raw for x in r]
    if len(raw) != expected:
        raise ValueError(f"{field_name} length ({len(raw)}) != {rows} * {cols} ({expected})")
    return [_strict_nonbool_int(x, field_name) for x in raw]


def _build_mux(eng: Any, spec: dict[str, Any]) -> _Mux:
    """Validate `BranchlessBankMuxWireSpec` against mounted banks and materialize fixed tensors once."""
    if not isinstance(spec, dict):
        raise ValueError("register_mux must be a JSON object")
    num_states = _strict_nonbool_int(spec.get("num_states"), "register_mux.num_states")
    num_classes = _strict_nonbool_int(spec.get("num_token_classes"), "register_mux.num_token_classes")
    vocab_size = _strict_nonbool_int(spec.get("vocab_size"), "register_mux.vocab_size")
    if num_states < 1 or num_classes < 1 or vocab_size < 1:
        raise ValueError("register_mux requires num_states, num_token_classes, and vocab_size >= 1")

    raw_banks = spec.get("bank_names")
    if not isinstance(raw_banks, list) or not raw_banks:
        raise ValueError("register_mux requires non-empty bank_names")
    carts = getattr(eng, "cartridges", {}) or {}
    resolved_banks: list[str] = []
    for raw_b in raw_banks:
        if not isinstance(raw_b, str) or not raw_b.strip():
            raise ValueError("register_mux.bank_names entries must be non-empty strings")
        stripped = raw_b.strip()
        if stripped == "Base":
            resolved_banks.append("Base")
        elif stripped in carts:
            resolved_banks.append(stripped)
        else:
            norm_b = normalize_bank_key(stripped)
            if norm_b == "Base":
                resolved_banks.append("Base")
            elif norm_b in carts:
                resolved_banks.append(norm_b)
            else:
                raise ValueError(
                    f"register_mux bank {raw_b!r} ({norm_b!r}) is not mounted on engine "
                    f"(available: {sorted(k for k in carts.keys() if k != 'Base')})"
                )
    num_banks = len(resolved_banks)

    raw_sparse = spec.get("sparse_token_classes") or {}
    if not isinstance(raw_sparse, dict):
        raise ValueError("register_mux.sparse_token_classes must be an object")
    sparse_toks: list[int] = []
    sparse_vals: list[int] = []
    for k_raw, v_raw in raw_sparse.items():
        if isinstance(k_raw, bool):
            raise ValueError("register_mux.sparse_token_classes key cannot be bool")
        try:
            tok_idx = int(k_raw) if isinstance(k_raw, int) else int(str(k_raw).strip(), 10)
        except ValueError as exc:
            raise ValueError(f"Invalid register_mux.sparse_token_classes token key {k_raw!r}") from exc
        cls_idx = _strict_nonbool_int(v_raw, "register_mux.sparse_token_classes value")
        if not (0 <= tok_idx < vocab_size) or not (0 <= cls_idx < num_classes):
            raise ValueError(
                f"register_mux sparse entry ({tok_idx} -> {cls_idx}) out of bounds "
                f"(vocab_size={vocab_size}, num_token_classes={num_classes})"
            )
        sparse_toks.append(tok_idx)
        sparse_vals.append(cls_idx)

    raw_dense = spec.get("dense_token_class_of_vocab") or []
    if not isinstance(raw_dense, list):
        raise ValueError("register_mux.dense_token_class_of_vocab must be a list")
    if raw_dense:
        if len(raw_dense) != vocab_size:
            raise ValueError(
                f"register_mux.dense_token_class_of_vocab len ({len(raw_dense)}) != vocab_size ({vocab_size})"
            )
        dense_vals = [_strict_nonbool_int(c, "register_mux.dense_token_class_of_vocab") for c in raw_dense]
        if any(c < 0 or c >= num_classes for c in dense_vals):
            raise ValueError("register_mux.dense_token_class_of_vocab entry out of range 0..num_token_classes")
    else:
        dense_vals = []

    flat_trans = _flatten_2d_or_1d_ints(
        spec.get("transition_table"), num_states, num_classes, "register_mux.transition_table"
    )
    if any(ns < 0 or ns >= num_states for ns in flat_trans):
        raise ValueError("register_mux.transition_table state index out of range 0..num_states")

    flat_enable = _flatten_2d_or_1d_ints(
        spec.get("state_bank_enable"), num_states, num_banks, "register_mux.state_bank_enable"
    )
    if any(en not in (0, 1) for en in flat_enable):
        raise ValueError("register_mux.state_bank_enable entries must be binary 0 or 1")

    init_state = _strict_nonbool_int(spec.get("initial_state", 0), "register_mux.initial_state")
    if not (0 <= init_state < num_states):
        raise ValueError(f"register_mux.initial_state ({init_state}) out of range 0..{num_states}")

    cfg = getattr(getattr(eng, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    model_vocab = int(getattr(text_cfg, "vocab_size", 0) or 0)
    alloc_vocab = max(vocab_size, model_vocab)
    class_of_vocab = torch.zeros((alloc_vocab,), dtype=torch.long, device="cpu")
    if dense_vals:
        class_of_vocab[:vocab_size] = torch.tensor(dense_vals, dtype=torch.long, device="cpu")
    elif sparse_toks:
        idx_t = torch.tensor(sparse_toks, dtype=torch.long, device="cpu")
        val_t = torch.tensor(sparse_vals, dtype=torch.long, device="cpu")
        class_of_vocab.index_put_((idx_t,), val_t)

    dev = getattr(eng, "device", torch.device("cpu"))
    transition_table = torch.tensor(flat_trans, dtype=torch.long, device="cpu").reshape(num_states, num_classes)
    state_bank_enable = (
        torch.tensor(flat_enable, dtype=torch.float32, device=dev).reshape(num_states, num_banks).contiguous()
    )
    state = torch.tensor(init_state, dtype=torch.long, device="cpu")
    flags_buf = state_bank_enable[state].unsqueeze(0).clone().contiguous()
    return _Mux(
        bank_names=resolved_banks,
        num_states=num_states,
        num_banks=num_banks,
        num_token_classes=num_classes,
        vocab_size=vocab_size,
        class_of_vocab=class_of_vocab,
        transition_table=transition_table,
        state_bank_enable=state_bank_enable,
        state=state,
        flags_buf=flags_buf,
    )


def _step_mux(mux: _Mux, tids: list[int], *, initial_state: int = 0) -> bool:
    """Advance `mux.state` over `tids` via tensor indexing, update `mux.flags_buf` (`[T, B]`) in-place,
    and return True iff any visited step entered `state != initial_state` or enabled a non-Base bank."""
    if not tids:
        return False
    rows: list[torch.Tensor] = []
    v_lim = int(mux.class_of_vocab.shape[0])
    non_base_cols = [bi for bi, bname in enumerate(mux.bank_names) if bname != "Base"]
    any_active = False
    for tid in tids:
        idx = int(tid)
        if not (0 <= idx < v_lim):
            raise ValueError(f"Token ID {idx} out of bounds for register_mux vocab ({v_lim})")
        c = mux.class_of_vocab[idx]
        mux.state = mux.transition_table[mux.state, c]
        row = mux.state_bank_enable[mux.state]
        rows.append(row)
        if not any_active:
            st_int = int(mux.state.item())
            if st_int != initial_state or any(float(row[bi].item()) >= 0.5 for bi in non_base_cols):
                any_active = True
    stacked = torch.stack(rows, dim=0).contiguous()
    with torch.no_grad():
        mux.flags_buf.resize_(stacked.shape)
        mux.flags_buf.copy_(stacked)
    return any_active


def _mux_effective_bank_label(mux: _Mux) -> str:
    row = mux.state_bank_enable[mux.state]
    active = [b for b, v in zip(mux.bank_names, row.tolist()) if v >= 0.5 and b != "Base"]
    if not active:
        return "Base"
    if len(active) == 1:
        return active[0]
    return "Mux:" + "+".join(sorted(active))


def _refresh_logits(eng: Any, slot: Any, bank: str, mux: _Mux | None = None) -> None:
    """Recompute `slot.last_logits` on `(kv_len - 1)` prefix + final token under `bank` or `mux`."""
    del slot
    if mux is None:
        eng.refresh_slot_last_logits(bank)
        return
    saved_row = mux.state_bank_enable[mux.state].unsqueeze(0).clone()
    with torch.no_grad():
        mux.flags_buf.resize_((1, mux.num_banks))
        mux.flags_buf.zero_()

    def _arm_final_mux_flags() -> None:
        with torch.no_grad():
            mux.flags_buf.resize_((1, mux.num_banks))
            mux.flags_buf.copy_(saved_row)

    eng.refresh_slot_last_logits(
        "Base",
        effective_logits_bank=_mux_effective_bank_label(mux),
        before_final_token_fn=_arm_final_mux_flags,
    )


def _resolve_tensor_vm_weights(engine: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    model = getattr(engine, "model", None)
    backbone = unwrap_text_backbone(model)
    norm_mod = getattr(backbone, "norm", None)
    raw_norm_w = getattr(norm_mod, "weight", None)
    norm_w = raw_norm_w if isinstance(raw_norm_w, torch.Tensor) else None

    lm_head_mod = getattr(model, "lm_head", None)
    if lm_head_mod is None and model is not None:
        lm_head_mod = getattr(getattr(model, "language_model", None), "lm_head", None)
    raw_lm_w = getattr(lm_head_mod, "weight", None)
    if not isinstance(raw_lm_w, torch.Tensor):
        embed_mod = getattr(backbone, "embed_tokens", None)
        raw_lm_w = getattr(embed_mod, "weight", None)
    lm_head_w = raw_lm_w if isinstance(raw_lm_w, torch.Tensor) else None
    return norm_w, lm_head_w


def _acquire_tensor_vm(engine: Any, raw_bundle_dir: Any, batch_size: int = 1) -> TorchTensorVm:
    if not isinstance(raw_bundle_dir, (str, Path)) or not str(raw_bundle_dir).strip():
        raise ValueError("tensor_vm_bundle_dir must be a non-empty directory path")
    resolved_dir = Path(str(raw_bundle_dir).strip()).expanduser().resolve()
    if not resolved_dir.is_dir():
        raise ValueError(f"tensor_vm_bundle_dir does not exist or is not a directory: {resolved_dir}")
    mf_path = resolved_dir / "manifest.json"
    st_path = resolved_dir / "tables.safetensors"
    if not mf_path.is_file():
        raise ValueError(f"tensor_vm_bundle_dir missing manifest.json: {mf_path}")
    if not st_path.is_file():
        raise ValueError(f"tensor_vm_bundle_dir missing tables.safetensors: {st_path}")

    tables_safetensors_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()
    manifest_bytes = mf_path.read_bytes()
    mf_obj = json.loads(manifest_bytes)
    if not isinstance(mf_obj, dict):
        raise ValueError(f"tensor_vm manifest.json must be a JSON object: {mf_path}")
    exp_st_sha = mf_obj.get("tables_safetensors_sha256")
    if isinstance(exp_st_sha, str) and exp_st_sha and exp_st_sha.lower() != tables_safetensors_sha256:
        raise ValueError(
            f"tensor_vm tables.safetensors SHA-256 mismatch: expected {exp_st_sha}, got {tables_safetensors_sha256}"
        )

    dev = getattr(engine, "device", torch.device("cpu"))
    norm_w, lm_head_w = _resolve_tensor_vm_weights(engine)
    cache_key = (
        str(resolved_dir),
        hashlib.sha256(manifest_bytes).hexdigest(),
        tables_safetensors_sha256,
        batch_size,
        str(dev),
        id(norm_w),
        id(lm_head_w),
    )
    cache = getattr(engine, "_tensor_vm_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(engine, "_tensor_vm_cache", cache)
    vm = cache.get(cache_key)
    if vm is None:
        if len(cache) >= 16:
            cache.pop(next(iter(cache)))
        vm = TorchTensorVm(
            resolved_dir,
            batch_size=batch_size,
            device=dev,
            norm_weight=norm_w,
            lm_head_weight=lm_head_w,
        )
        cache[cache_key] = vm
    vm.reset()
    return vm


def _eval_tensor_vm_state_mask(
    vm: TorchTensorVm,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(emit_act, cmask, emit_logit_delta)` on `vm`'s current state without mutating counters."""
    cur_fn = getattr(vm, "current_step_output", None)
    if callable(cur_fn):
        cur_out = cur_fn()
        return (
            cur_out.emit_active.to(device=vm.dev, dtype=torch.bool),
            cur_out.constraint_mask.to(device=vm.dev, dtype=torch.bool),
            cur_out.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
        )
    emit_act = torch.zeros((vm.B,), device=vm.dev, dtype=torch.bool)
    emit_l = torch.zeros((vm.B, vm.V), device=vm.dev, dtype=torch.float32)
    init_fn = getattr(vm, "initial_step_mask", None)
    if (
        callable(init_fn)
        and not bool((vm.counters != 0).any())
        and not bool((vm.layout_state != 0).any())
        and not bool((vm.kw_counters != 0).any())
    ):
        raw_init = init_fn()
        if isinstance(raw_init, torch.Tensor):
            cmask = raw_init.to(device=vm.dev, dtype=torch.bool).reshape(vm.B, vm.V)
            return emit_act, cmask, emit_l
        if hasattr(raw_init, "constraint_mask"):
            return (
                raw_init.emit_active.to(device=vm.dev, dtype=torch.bool),
                raw_init.constraint_mask.to(device=vm.dev, dtype=torch.bool),
                raw_init.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
            )

    z_b = torch.zeros((vm.B,), device=vm.dev, dtype=torch.bool)
    blk = (
        (((vm.counters[:, 5] & 1) != 0) if vm.c_spec.get("require_closed_quotes_on_stop", False) else z_b)
        | ((vm.counters[:, 6] <= 0) if vm.c_spec.get("require_postscript_before_stop", False) else z_b)
        | (vm.counters[:, 0] < vm.min_w)
        | ((vm.counters[:, 1] + vm.tbl["layout_stop_sentence_bonus"][vm.layout_state]) < vm.min_s)
        | (
            (vm.kw_counters[:, : vm.min_kw.numel()] < vm.min_kw[None, :]).any(-1)
            if vm.min_kw.numel() > 0
            else z_b
        )
    )
    forbid_bits = torch.where(
        blk,
        torch.full((vm.B,), vm.static_fb | 4, device=vm.dev, dtype=torch.long),
        torch.full((vm.B,), vm.static_fb, device=vm.dev, dtype=torch.long),
    )
    cmask = (vm.tbl["tok_constraint_bits"][None, :] & forbid_bits[:, None]) == 0
    if vm.c_spec.get("max_words") is not None:
        cmask = cmask & (
            (vm.counters[:, 0:1] + vm.tbl["layout_deltas"][vm.layout_state, :, 0])[
                :, vm.tbl["lexer_table"][:, 22]
            ]
            <= int(vm.c_spec["max_words"])
        )
    return emit_act, cmask, emit_l


def _step_tensor_vm_token(
    vm: TorchTensorVm,
    tid: int,
    *,
    compute_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = int(tid)
    if 0 <= idx < vm.V:
        t_in = torch.tensor([idx], device=vm.dev, dtype=torch.long)
        if compute_output:
            out = vm.step_batch(t_in)
            assert out is not None
            return out.emit_active, out.constraint_mask, out.emit_logit_delta
        vm.step_batch(t_in, compute_output=False)
        return vm._all_true_b[:0], vm._all_true_cmask[:0], vm._zero_f32[:0]
    if bool((vm.draining != 0).any()):
        vm.draining.zero_()
        vm.emit_pos.zero_()
        vm.emit_len.zero_()
        vm.last_emit.fill_(-1)
        vm._reset_lanes(torch.ones((vm.B,), device=vm.dev, dtype=torch.bool))
    if not compute_output:
        return vm._all_true_b[:0], vm._all_true_cmask[:0], vm._zero_f32[:0]
    return _eval_tensor_vm_state_mask(vm)


def _prepare_tensor_vm_for_decode(
    vm: TorchTensorVm,
    prompt_history_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vm.reset()
    vm_cfg = vm.manifest.get("config") if isinstance(vm.manifest.get("config"), dict) else {}
    step_prompt = bool(vm_cfg.get("step_prompt_tokens", False))
    if step_prompt:
        for p_tid in prompt_history_ids:
            _step_tensor_vm_token(vm, int(p_tid), compute_output=False)
        if hasattr(vm, "in_assistant") and hasattr(vm, "begin_assistant_turn"):
            still_in_prompt = (vm.tbl["turn_state_flags"][vm.turn_state] & 2) != 0
            if bool(still_in_prompt.any()):
                b_out = vm.begin_assistant_turn(still_in_prompt)
                return b_out.emit_active, b_out.constraint_mask, b_out.emit_logit_delta
    return _eval_tensor_vm_state_mask(vm)


def _apply_tensor_vm_to_logits(
    raw_logits: torch.Tensor,
    vm: TorchTensorVm,
    cur_emit_act: torch.Tensor,
    cur_cmask: torch.Tensor,
    cur_emit_logit_delta: torch.Tensor,
    *,
    constraint_penalty: float,
) -> tuple[torch.Tensor, bool]:
    """Apply `TorchTensorVm` emit bias & constraint penalty onto `raw_logits` when active.
    Leaves `raw_logits` untouched (`0.0` float perturbation) when completely idle."""
    is_emit = bool(cur_emit_act.any())
    all_allowed = bool(cur_cmask.all())
    if not is_emit and all_allowed:
        return raw_logits, False

    if getattr(vm, "enable_latches", False) and not is_emit and not all_allowed:
        r_out = vm.arm_eos_rescue_from_logits(raw_logits.unsqueeze(0))
        cur_emit_act = r_out.emit_active
        cur_cmask = r_out.constraint_mask
        cur_emit_logit_delta = r_out.emit_logit_delta
        is_emit = bool(cur_emit_act.any())
        all_allowed = bool(cur_cmask.all())

    step_logits = raw_logits.detach().to(dtype=torch.float32).clone()
    dev_l = step_logits.device
    v_logits = int(step_logits.shape[-1])
    v_vm = int(vm.V)
    v_common = min(v_logits, v_vm)
    if is_emit and v_common > 0:
        step_logits[:v_common] = step_logits[:v_common] + cur_emit_logit_delta[0, :v_common].to(
            device=dev_l, dtype=torch.float32
        )
    if not all_allowed and v_common > 0:
        disallowed = ~cur_cmask[0, :v_common].to(device=dev_l, dtype=torch.bool)
        step_logits[:v_common] = torch.where(
            disallowed,
            step_logits[:v_common] - constraint_penalty,
            step_logits[:v_common],
        )
    if v_logits > v_vm:
        step_logits[v_vm:] = step_logits[v_vm:] - constraint_penalty
    return step_logits, True
