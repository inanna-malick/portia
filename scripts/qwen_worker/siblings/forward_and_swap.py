"""Teacher-forced `bf16` layer/SwiGLU inspection (`inspect_bf16_forward_qwen`)
and causal donor swap dispatch (`verify_causal_fork_swap_qwen`)."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import os
from pathlib import Path
import threading
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.checkpoint import unwrap_text_backbone
from worker_common.deflation import run_bidirectional_donor_swap_verification

from worker_common.sampling import QwenSamplingVocabulary
from .common import _resolve_stop_ids


def inspect_bf16_forward_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Run a teacher-forced `bf16` forward pass, optionally restoring stock MLP inputs `x_0`
    at designated layers to separate `Delta W x_0` from `W_1(x_1 - x_0)` (`W4B` `bf16_gate`)."""
    raw_ids = req.get("token_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError("inspect_bf16_forward requires non-empty 'token_ids'")
    token_ids = [int(t) for t in raw_ids]
    vocabulary = QwenSamplingVocabulary.from_tokenizer(engine.tokenizer)
    if any(t < 0 or t >= vocabulary.effective_size for t in token_ids):
        raise ValueError("inspect_bf16_forward prefix contains an ID outside the effective tokenizer")
    bank = req.get("bank", "Base")
    layers = unwrap_text_backbone(engine.model).layers
    num_layers = len(layers)
    dev = engine.device

    if "inspect_layers" in req and req["inspect_layers"] is not None:
        raw_inspect = req["inspect_layers"]
        if not isinstance(raw_inspect, list):
            raise ValueError("inspect_layers must be a list of layer indices")
        inspect_layers = sorted(dict.fromkeys(int(l) for l in raw_inspect))
    elif getattr(engine, "modified_layers", None):
        inspect_layers = sorted(int(l) for l in engine.modified_layers)
    else:
        inspect_layers = sorted({0, max(0, num_layers - 1)})
    for l_idx in inspect_layers:
        if not 0 <= l_idx < num_layers:
            raise ValueError(f"inspect_layers index {l_idx} out of range 0..{num_layers}")

    base_m = int(getattr(engine, "base_intermediate_size", 0) or 0)
    raw_slot_range = req.get("slot_range")
    explicit_slot_range: tuple[int, int] | None = None
    if isinstance(raw_slot_range, (list, tuple)) and len(raw_slot_range) == 2:
        explicit_slot_range = (int(raw_slot_range[0]), int(raw_slot_range[1]))

    restore_map: dict[int, torch.Tensor] = {}
    raw_restore_inline = req.get("restore_layer_inputs")
    if isinstance(raw_restore_inline, dict):
        for lk, mat in raw_restore_inline.items():
            lid = int(lk)
            if not 0 <= lid < num_layers:
                raise ValueError(f"restore_layer_inputs layer ({lid}) out of range 0..{num_layers}")
            if not isinstance(mat, list) or len(mat) != len(token_ids):
                raise ValueError(
                    f"restore_layer_inputs[{lk}] row count ({len(mat) if isinstance(mat, list) else 'non-list'}) != token_ids.len() ({len(token_ids)})"
                )
            t_mat = torch.tensor(mat, dtype=torch.float32)
            if not bool(torch.isfinite(t_mat).all().item()):
                raise ValueError(f"restore_layer_inputs[{lk}] contains non-finite float")
            restore_map[lid] = t_mat.to(device=dev, dtype=torch.bfloat16)

    restore_st_path = req.get("restore_sidecar_path") or req.get("restore_layer_inputs_safetensors")
    if restore_st_path is not None and str(restore_st_path).strip():
        from safetensors.torch import load_file

        loaded_st = load_file(str(restore_st_path).strip(), device="cpu")
        for key, ten in loaded_st.items():
            lid_opt: int | None = None
            if key.startswith("mlp_input."):
                lid_opt = int(key.split(".", 1)[1])
            elif key.startswith("layer_input."):
                lid_opt = int(key.split(".", 1)[1])
            elif key.isdigit():
                lid_opt = int(key)
            if lid_opt is not None and 0 <= lid_opt < num_layers and lid_opt not in restore_map:
                if int(ten.shape[0]) != len(token_ids):
                    raise ValueError(
                        f"restore_sidecar_path tensor {key!r} row count ({int(ten.shape[0])}) != token_ids.len() ({len(token_ids)})"
                    )
                restore_map[lid_opt] = ten.to(device=dev, dtype=torch.bfloat16)

    record_sidecar_path = req.get("record_sidecar_out") or req.get("export_layer_inputs_safetensors")
    want_record_sidecar = record_sidecar_path is not None and bool(str(record_sidecar_path).strip())
    return_inputs_inline = bool(req.get("return_layer_inputs_inline", False))

    target_layers = sorted(set(inspect_layers) | set(restore_map.keys()))
    if want_record_sidecar and not target_layers:
        target_layers = list(range(num_layers))

    residuals_bf16: dict[int, torch.Tensor] = {}
    observed_x1_bf16: dict[int, torch.Tensor] = {}
    used_x_bf16: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    engine._mount_bank(bank)
    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        for l_idx in target_layers:
            mlp_mod = layers[l_idx].mlp

            def _make_mlp_pre(lid: int) -> Any:
                def _pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    if not args:
                        return None
                    x_in = args[0]
                    observed_x1_bf16[lid] = x_in[0].detach().to(dtype=torch.bfloat16)
                    if lid in restore_map:
                        x0 = restore_map[lid].to(device=x_in.device, dtype=x_in.dtype)
                        if x0.ndim == 2:
                            x0 = x0.unsqueeze(0)
                        used_x_bf16[lid] = x0[0].detach().to(dtype=torch.bfloat16)
                        return (x0,) + args[1:]
                    used_x_bf16[lid] = observed_x1_bf16[lid]
                    return None

                return _pre

            handles.append(mlp_mod.register_forward_pre_hook(_make_mlp_pre(l_idx)))
            if want_record_sidecar:
                def record_residual(_module, args, kwargs, *, layer=l_idx):
                    raw = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                    if raw is None:
                        raise ValueError(f"Missing physical pre-MLP residual at layer {layer}")
                    residuals_bf16[layer] = raw[0].detach().to(device="cpu", dtype=torch.bfloat16)

                handles.append(layers[l_idx].post_attention_layernorm.register_forward_pre_hook(
                    record_residual, with_kwargs=True
                ))

        with torch.no_grad():
            inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
            out = engine.model(input_ids=inp, use_cache=False)
            head_width = out.logits.shape[-1]
            if head_width < vocabulary.effective_size:
                raise ValueError(
                    f"LM head has {head_width} rows for {vocabulary.effective_size} effective tokens"
                )
            # Sidecars, hashes, norms and argmax share exactly the tokenizer's output alphabet.
            logits_seq = out.logits[0, :, :vocabulary.effective_size].detach()
    finally:
        for h in handles:
            h.remove()
        engine._write_model_rope_deltas(saved_rope)

    if want_record_sidecar:
        from safetensors.torch import save_file

        ei_p = Path(str(record_sidecar_path).strip()).resolve()
        ei_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_ei = ei_p.with_name(f".{ei_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        st_out: dict[str, torch.Tensor] = {
            f"mlp_input.{lid}": observed_x1_bf16[lid].cpu().contiguous()
            for lid in sorted(observed_x1_bf16)
        }
        st_out.update({f"residual.{lid}": rows.contiguous() for lid, rows in residuals_bf16.items()})
        st_out["logits"] = logits_seq.to(dtype=torch.bfloat16).cpu().contiguous()
        save_file(st_out, str(tmp_ei), metadata={"schema_version": "portia-bf16-inspect-sidecar-v1"})
        os.replace(tmp_ei, ei_p)

    export_logits_path = req.get("export_logits_safetensors")
    if export_logits_path is not None and str(export_logits_path).strip():
        from safetensors.torch import save_file

        el_p = Path(str(export_logits_path).strip()).resolve()
        el_p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"logits": logits_seq.to(dtype=torch.bfloat16).cpu().contiguous()}, str(el_p))

    per_layer_ranges = req.get("per_layer_slot_ranges") or {}
    layers_wire: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx in inspect_layers:
            mlp_mod = layers[l_idx].mlp
            m_width = int(mlp_mod.gate_proj.weight.shape[0])
            x_eval = used_x_bf16[l_idx]  # [T, D] in bf16

            if str(l_idx) in per_layer_ranges:
                lo = max(0, min(int(per_layer_ranges[str(l_idx)][0]), m_width))
                hi = max(lo, min(int(per_layer_ranges[str(l_idx)][1]), m_width))
            elif explicit_slot_range is not None:
                lo = max(0, min(explicit_slot_range[0], m_width))
                hi = max(lo, min(explicit_slot_range[1], m_width))
            else:
                lo, hi = 0, m_width

            if hi > lo:
                wg_bf16 = mlp_mod.gate_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wu_bf16 = mlp_mod.up_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wd_bf16 = mlp_mod.down_proj.weight[:, lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)

                gate_bf16 = F.linear(x_eval, wg_bf16)
                up_bf16 = F.linear(x_eval, wu_bf16)
                silu_g_bf16 = F.silu(gate_bf16)
                act_bf16 = silu_g_bf16 * up_bf16
                down_write_bf16 = F.linear(act_bf16, wd_bf16)

                is_zero = silu_g_bf16 == 0.0
                is_neg_zero = is_zero & torch.signbit(silu_g_bf16)
                write_l2_seq = down_write_bf16.float().norm(dim=-1)

                entry: dict[str, Any] = {
                    "gate_max": float(gate_bf16.float().max().item()),
                    "gate_min": float(gate_bf16.float().min().item()),
                    "up_l2": float(up_bf16.float().norm(dim=-1).mean().item()),
                    "down_write_l2": float(write_l2_seq.max().item()),
                    "exact_zero_fraction": float(is_zero.float().mean().item()),
                    "signed_neg_zero_fraction": float(is_neg_zero.float().mean().item()),
                }
            else:
                entry = {
                    "gate_max": 0.0,
                    "gate_min": 0.0,
                    "up_l2": 0.0,
                    "down_write_l2": 0.0,
                    "exact_zero_fraction": 1.0,
                    "signed_neg_zero_fraction": 0.0,
                }

            app_lo: int | None = None
            app_hi: int | None = None
            if str(l_idx) in per_layer_ranges:
                app_lo, app_hi = lo, hi
            elif explicit_slot_range is not None:
                app_lo, app_hi = lo, hi
            elif base_m > 0 and m_width > base_m:
                app_lo, app_hi = base_m, m_width

            if app_lo is not None and app_hi is not None and app_hi > app_lo:
                wg_app = mlp_mod.gate_proj.weight[app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wu_app = mlp_mod.up_proj.weight[app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wd_app = mlp_mod.down_proj.weight[:, app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                gate_app = F.linear(x_eval, wg_app)
                up_app = F.linear(x_eval, wu_app)
                act_app = F.silu(gate_app) * up_app
                down_app = F.linear(act_app, wd_app)
                entry["appended_slot_gate_max"] = float(gate_app.float().max().item())
                entry["appended_slot_down_write_l2"] = float(down_app.float().norm(dim=-1).max().item())

            if return_inputs_inline:
                x_inline = observed_x1_bf16[l_idx].detach().to(device="cpu", dtype=torch.float32)
                entry["layer_inputs_f32"] = [[float(v) for v in row] for row in x_inline.tolist()]

            layers_wire[str(l_idx)] = entry

    logits_f32 = logits_seq.to(device="cpu", dtype=torch.float32).contiguous()
    logits_canon = torch.where(logits_f32 == 0.0, torch.zeros_like(logits_f32), logits_f32)
    full_logits_sha = hashlib.sha256(logits_canon.numpy().tobytes()).hexdigest()
    full_logits_linf = float(logits_canon.abs().max().item())

    last_logits = logits_canon[-1]
    raw_top_k = int(req.get("top_k_logits", 16))
    if raw_top_k <= 0:
        top_logits_wire: list[dict[str, Any]] = []
    else:
        top_k = min(raw_top_k, int(last_logits.shape[0]))
        top_vals, top_idxs = torch.topk(last_logits, k=top_k)
        top_logits_wire = [
            {"token_id": int(tid), "logit": float(val)}
            for val, tid in zip(top_vals.tolist(), top_idxs.tolist(), strict=True)
        ]

    raw_dt = getattr(engine, "load_dtype", None)
    if raw_dt is None:
        try:
            raw_dt = next(engine.model.parameters()).dtype
        except StopIteration:
            raw_dt = torch.bfloat16
    dt_str = str(raw_dt).replace("torch.", "")
    return {
        "status": "inspected_bf16_forward",
        "layers": layers_wire,
        "next_token_top_logits": top_logits_wire,
        "full_logits_sha256": full_logits_sha,
        "full_logits_linf": full_logits_linf,
        "argmax_token_id": int(torch.argmax(last_logits).item()),
        "compute_dtype": dt_str,
        "native_bf16_supported": (
            bool(torch.cuda.is_bf16_supported(including_emulation=False))
            if getattr(dev, "type", "") == "cuda"
            else None
        ),
    }


def verify_causal_fork_swap_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """JSON-RPC entrypoint wrapping `run_bidirectional_donor_swap_verification` on `engine.model`."""
    bank = req.get("bank", "Base")
    donor_bank = req.get("donor_bank", bank)
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    raw_seed = req.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 20261126

    def _capture_with_bank(b_name: Any, ids: Sequence[int]) -> torch.Tensor:
        engine._mount_bank(b_name)
        from worker_common.deflation.causal_swap import _capture_layer_sequence

        dev = next(engine.model.parameters()).device
        seq, _, _ = _capture_layer_sequence(engine.model, ids, int(req["layer_idx"]), device=dev)
        return seq

    donor_a_seq = _capture_with_bank(donor_bank, req["prefix_a_ids"]) if donor_bank != bank else None
    donor_b_seq = _capture_with_bank(donor_bank, req["prefix_b_ids"]) if donor_bank != bank else None
    donor_same_a = _capture_with_bank(donor_bank, req["same_as_a_donor_ids"]) if donor_bank != bank else None
    donor_same_b = _capture_with_bank(donor_bank, req["same_as_b_donor_ids"]) if donor_bank != bank else None
    engine._mount_bank(bank)
    return run_bidirectional_donor_swap_verification(
        engine.model,
        vocabulary=QwenSamplingVocabulary.from_tokenizer(engine.tokenizer),
        layer_idx=int(req["layer_idx"]),
        prefix_a_ids=req["prefix_a_ids"],
        prefix_b_ids=req["prefix_b_ids"],
        same_as_a_donor_ids=req["same_as_a_donor_ids"],
        same_as_b_donor_ids=req["same_as_b_donor_ids"],
        action_a_token_ids=req["action_a_token_ids"],
        action_b_token_ids=req["action_b_token_ids"],
        action_window_len=int(req.get("action_window_len", 1)),
        filler_window_positions_a=req.get("filler_window_positions_a"),
        filler_window_positions_b=req.get("filler_window_positions_b"),
        max_continuation_tokens=int(req.get("max_continuation_tokens", 16)),
        stop_token_ids=stop_ids,
        temperature=float(req.get("temperature", 0.0)),
        seed=seed,
        alpha=float(req.get("alpha", 1.0)),
        precaptured_donor_a_seq=donor_a_seq,
        precaptured_donor_b_seq=donor_b_seq,
        precaptured_same_as_a_seq=donor_same_a,
        precaptured_same_as_b_seq=donor_same_b,
    )
