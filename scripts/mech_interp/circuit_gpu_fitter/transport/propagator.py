"""Station S1: Measured multi-layer Jacobian transport and laminar B_dark carrier selection.

Replaces the `R_dst + dh_aux` identity-skip approximation (`router.py:166`) by measuring actual
multi-layer transport across intervening `Gated-DeltaNet`, `Full-GQA`, `RMSNorm`, and `SwiGLU` blocks
on live prefix sequences and selecting orthonormal `B_dark` carriers in `ker(v_forb_basis)` with
maximal singular transmission gain to `dst_layer`.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...model_hooks import _get_layers
from .types import TransportBasisReceipt

_CANDIDATE_SEED: int = 0x5636_5331_4441_524B
_CANDIDATE_OVERSAMPLE: int = 16
_FORB_REL_SV_TOL: float = 1e-10
_MIN_CARRIER_GAIN: float = 1e-8
_MAX_FD_BATCH_SIZE: int = 64
_PROPAGATE_CHUNK_ROWS: int = 16384


def _slice_final_token(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 3:
        return tensor[:, -1, :]
    if tensor.ndim == 2:
        return tensor[-1:, :]
    raise ValueError(f"Expected 2D or 3D activation tensor, got shape {tuple(tensor.shape)}")


def _add_final_token_delta(tensor: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    delta_cast = delta.to(device=out.device, dtype=out.dtype)
    if out.ndim == 3:
        out[:, -1, :] = out[:, -1, :] + delta_cast
        return out
    if out.ndim == 2:
        out[-1:, :] = out[-1:, :] + delta_cast
        return out
    raise ValueError(f"Unsupported MLP output shape {tuple(out.shape)}")


def _build_model_forward_caller(model: nn.Module) -> Callable[[torch.Tensor], Any]:
    params = inspect.signature(model.forward).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pass_use_cache = has_var_kw or ("use_cache" in params)
    pass_logits_to_keep = "logits_to_keep" in params
    kw_only_ids = "input_ids" in params and params["input_ids"].kind == inspect.Parameter.KEYWORD_ONLY

    def _call(input_ids: torch.Tensor) -> Any:
        kwargs: dict[str, Any] = {"use_cache": False} if pass_use_cache else {}
        if pass_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        return model(input_ids=input_ids, **kwargs) if kw_only_ids else model(input_ids, **kwargs)

    return _call


def _orthonormalize_in_nullspace(mat_f64: torch.Tensor, v_act_f64: torch.Tensor) -> torch.Tensor:
    work = mat_f64.to(dtype=torch.float64)
    has_forb = v_act_f64.numel() > 0
    for _ in range(2):
        if has_forb:
            work = work - v_act_f64.T @ (v_act_f64 @ work)
            work = work - v_act_f64.T @ (v_act_f64 @ work)
        q_mat, r_mat = torch.linalg.qr(work, mode="reduced")
        work = q_mat * torch.where(torch.diag(r_mat) < 0.0, -1.0, 1.0).unsqueeze(0)
    return work


def _build_candidate_nullspace_basis(
    d: int,
    v_forb_basis: torch.Tensor,
    num_carriers: int,
    probe_subspace_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if v_forb_basis.shape[0] > 0:
        f_mat = v_forb_basis.detach().to(dtype=torch.float64)
        _, s_forb, vh_forb = torch.linalg.svd(f_mat, full_matrices=False)
        if s_forb.numel() > 0 and float(s_forb[0].item()) > 0.0:
            v_act = vh_forb[s_forb > (_FORB_REL_SV_TOL * s_forb[0])].contiguous()
        else:
            v_act = torch.zeros((0, d), dtype=torch.float64)
    else:
        v_act = torch.zeros((0, d), dtype=torch.float64)

    null_dim = d - int(v_act.shape[0])
    if null_dim < num_carriers:
        raise ValueError(f"Available nullspace dimension ({null_dim}) < num_carriers ({num_carriers})")
    r = min(int(probe_subspace_rank), null_dim)

    gen = torch.Generator(device=v_forb_basis.device)
    gen.manual_seed(_CANDIDATE_SEED)
    raw_probes = torch.randn((d, r + _CANDIDATE_OVERSAMPLE), generator=gen, dtype=torch.float64)
    if v_act.numel() > 0:
        raw_probes = raw_probes - v_act.T @ (v_act @ raw_probes)
        raw_probes = raw_probes - v_act.T @ (v_act @ raw_probes)

    u_cand, s_cand, _ = torch.linalg.svd(raw_probes, full_matrices=False)
    if int(s_cand.numel()) < r or float(s_cand[r - 1].item()) <= 1e-12:
        seed_mat = v_act if v_act.shape[0] > 0 else torch.zeros((1, d), dtype=torch.float64)
        _, _, vh_full = torch.linalg.svd(seed_mat, full_matrices=True)
        k_eff = int(v_act.shape[0])
        q_init = vh_full[k_eff : k_eff + r].T.contiguous()
    else:
        q_init = u_cand[:, :r].contiguous()

    return _orthonormalize_in_nullspace(q_init, v_act), v_act


def _normalize_probe_sequences(probe_sequences: Sequence[Sequence[int]]) -> list[list[int]]:
    if isinstance(probe_sequences, (str, bytes)) or not probe_sequences:
        raise ValueError("probe_sequences must be a non-empty sequence of non-empty token sequences")
    normalized: list[list[int]] = []
    for seq_idx, seq in enumerate(probe_sequences):
        if isinstance(seq, (str, bytes)):
            raise ValueError(f"probe_sequences[{seq_idx}] must be an integer sequence")
        if isinstance(seq, torch.Tensor):
            if seq.ndim != 1 or int(seq.numel()) < 1 or seq.dtype == torch.bool:
                raise ValueError(f"probe_sequences[{seq_idx}] must be a non-empty 1D integer tensor")
            normalized.append([int(tok) for tok in seq.tolist()])
            continue
        if len(seq) < 1 or any(isinstance(tok, bool) for tok in seq):
            raise ValueError(f"probe_sequences[{seq_idx}] must be a non-empty integer sequence")
        normalized.append([int(tok) for tok in seq])
    return normalized


@torch.no_grad()
def fit_laminar_transport_basis(
    model: nn.Module,
    src_layer: int,
    dst_layer: int,
    probe_sequences: Sequence[Sequence[int]],
    v_forb_basis: torch.Tensor,
    *,
    num_carriers: int,
    probe_subspace_rank: int = 48,
    fd_eps: float = 0.05,
    fixed_basis: torch.Tensor | None = None,
) -> TransportBasisReceipt:
    """Measure `src_layer -> dst_layer` transport at final sequence positions and extract `B_dark`."""
    try:
        layers = _get_layers(model)
    except AttributeError as exc:
        raise ValueError(f"Model {type(model).__name__} does not expose decoder layers") from exc

    n_layers = len(layers)
    if isinstance(src_layer, bool) or isinstance(dst_layer, bool) or not (0 <= src_layer < dst_layer < n_layers):
        raise ValueError(f"Expected 0 <= src_layer < dst_layer < {n_layers}, got {src_layer}, {dst_layer}")
    if isinstance(num_carriers, bool) or num_carriers < 1:
        raise ValueError(f"num_carriers must be >= 1, got {num_carriers}")
    if isinstance(probe_subspace_rank, bool) or probe_subspace_rank < num_carriers:
        raise ValueError(f"probe_subspace_rank ({probe_subspace_rank}) < num_carriers ({num_carriers})")
    if isinstance(fd_eps, bool) or not math.isfinite(fd_eps) or fd_eps <= 0.0:
        raise ValueError(f"fd_eps must be a finite positive float, got {fd_eps}")

    sequences = _normalize_probe_sequences(probe_sequences)
    src_layer_mod = layers[src_layer]
    src_mlp = getattr(src_layer_mod, "mlp", None)
    if src_mlp is None or not hasattr(src_mlp, "down_proj") or getattr(src_mlp.down_proj, "weight", None) is None:
        raise ValueError(f"layers[{src_layer}].mlp.down_proj.weight is required")
    down_w = src_mlp.down_proj.weight
    if down_w.ndim != 2 or int(down_w.shape[0]) < 1:
        raise ValueError(f"Invalid down_proj.weight shape: {tuple(down_w.shape)}")
    d = int(down_w.shape[0])

    if not isinstance(v_forb_basis, torch.Tensor) or v_forb_basis.ndim != 2 or int(v_forb_basis.shape[1]) != d:
        raise ValueError(f"v_forb_basis must be a Tensor of shape [K, {d}]")
    if v_forb_basis.numel() > 0 and not torch.isfinite(v_forb_basis).all():
        raise ValueError("v_forb_basis contains non-finite values")
    if num_carriers > d:
        raise ValueError(f"num_carriers ({num_carriers}) exceeds hidden size ({d})")

    if fixed_basis is None:
        q_cand, v_act = _build_candidate_nullspace_basis(d, v_forb_basis, num_carriers, probe_subspace_rank)
    else:
        q_cand = fixed_basis.double()
        if q_cand.shape != (d, num_carriers) or not torch.allclose(
            q_cand.T @ q_cand, torch.eye(num_carriers, dtype=q_cand.dtype, device=q_cand.device), atol=1e-5
        ):
            raise ValueError("invalid fixed transport basis")
        v_act = v_forb_basis.new_empty((0, d))
    r = int(q_cand.shape[1])
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else down_w.device
    call_model = _build_model_forward_caller(model)

    dst_layer_mod = layers[dst_layer]
    dst_hook_target = getattr(dst_layer_mod, "post_attention_layernorm", None)
    if dst_hook_target is None:
        dst_hook_target = getattr(dst_layer_mod, "mlp", None)
    if dst_hook_target is None:
        dst_hook_target = dst_layer_mod

    length_groups: dict[int, list[int]] = {}
    for idx, seq in enumerate(sequences):
        length_groups.setdefault(len(seq), []).append(idx)

    eff_fd_batch = min(_MAX_FD_BATCH_SIZE, max(16, (_MAX_FD_BATCH_SIZE * 1024) // max(1024, d)))
    sub_batches: list[tuple[list[int], torch.Tensor]] = []
    max_seq_sub = max(1, eff_fd_batch // 2)
    for group_indices in length_groups.values():
        for start in range(0, len(group_indices), max_seq_sub):
            chunk_idx = group_indices[start : start + max_seq_sub]
            ids_t = torch.tensor([sequences[i] for i in chunk_idx], dtype=torch.long, device=device)
            sub_batches.append((chunk_idx, ids_t))

    active_delta: list[torch.Tensor | None] = [None]
    capture_src_scale: list[bool] = [True]
    src_post_box: list[torch.Tensor] = []
    src_mlp_in_box: list[torch.Tensor] = []
    dst_pre_box: list[torch.Tensor] = []

    def _src_mlp_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if capture_src_scale[0]:
            inp = args[0] if args else next(iter(kwargs.values()))
            src_mlp_in_box.append(_slice_final_token(inp).detach().to(dtype=torch.float64))

    def _src_mlp_fwd_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        delta = active_delta[0]
        if delta is None:
            return output
        if isinstance(output, torch.Tensor):
            return _add_final_token_delta(output, delta)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            return (_add_final_token_delta(output[0], delta), *output[1:])
        raise ValueError(f"Unsupported MLP output type {type(output).__name__}")

    def _src_layer_fwd_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
        if capture_src_scale[0]:
            out_t = output if isinstance(output, torch.Tensor) else (
                output[0] if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor) else None
            )
            if out_t is not None and out_t.shape[-1] == d:
                src_post_box.append(_slice_final_token(out_t).detach().to(dtype=torch.float64))

    def _dst_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        inp = args[0] if args else next(iter(kwargs.values()))
        dst_pre_box.append(_slice_final_token(inp).detach().to(dtype=torch.float64))

    n_total = len(sequences)
    src_norms = torch.zeros((n_total,), dtype=torch.float64)
    plus_sum = torch.zeros((d, r), dtype=torch.float64)
    minus_sum = torch.zeros_like(plus_sum)
    was_training = model.training
    handles: list[Any] = []
    try:
        if was_training:
            model.eval()
        handles.append(src_mlp.register_forward_pre_hook(_src_mlp_pre_hook, with_kwargs=True))
        handles.append(src_mlp.register_forward_hook(_src_mlp_fwd_hook))
        handles.append(src_layer_mod.register_forward_hook(_src_layer_fwd_hook))
        handles.append(dst_hook_target.register_forward_pre_hook(_dst_pre_hook, with_kwargs=True))

        for chunk_idx, ids_t in sub_batches:
            src_post_box.clear()
            src_mlp_in_box.clear()
            dst_pre_box.clear()
            call_model(ids_t)
            if not dst_pre_box:
                raise ValueError(f"Destination hook at layer {dst_layer} did not fire")
            ref_src = src_post_box[-1] if src_post_box else (src_mlp_in_box[-1] if src_mlp_in_box else None)
            if ref_src is None or ref_src.shape != (len(chunk_idx), d):
                raise ValueError(f"Source scale hook at layer {src_layer} failed to capture ({len(chunk_idx)}, {d})")
            src_norms[chunk_idx] = torch.linalg.norm(ref_src, dim=-1)

        eps_eff = max(float(fd_eps), float(fd_eps) * float(src_norms.median().item()))
        capture_src_scale[0] = False
        q_cand_t = q_cand.T.contiguous()
        for _chunk_idx, ids_t in sub_batches:
            b_sub = int(ids_t.shape[0])
            dirs_per_call = max(1, eff_fd_batch // max(1, 2 * b_sub))
            for j_lo in range(0, r, dirs_per_call):
                j_hi = min(r, j_lo + dirs_per_call)
                c_step = j_hi - j_lo
                q_step = eps_eff * q_cand_t[j_lo:j_hi]
                active_delta[0] = torch.cat([q_step, -q_step], dim=0).repeat_interleave(b_sub, dim=0)
                dst_pre_box.clear()
                call_model(ids_t.repeat(2 * c_step, 1))
                if not dst_pre_box or dst_pre_box[-1].shape != (2 * c_step * b_sub, d):
                    raise ValueError(f"Perturbed destination hook shape mismatch at layer {dst_layer}")
                r_reshaped = dst_pre_box[-1].reshape(2, c_step, b_sub, d)
                plus_sum[:, j_lo:j_hi] += r_reshaped[0].sum(dim=1).T
                minus_sum[:, j_lo:j_hi] += r_reshaped[1].sum(dim=1).T
    finally:
        active_delta[0] = None
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    plus_mean = plus_sum / n_total
    minus_mean = minus_sum / n_total
    j_cand = (plus_mean - minus_mean) / (2.0 * eps_eff)
    if not torch.isfinite(j_cand).all():
        raise ValueError("Non-finite Jacobian entries encountered during transport probing")

    _, s_vals, vh = torch.linalg.svd(j_cand, full_matrices=False)
    if int(s_vals.numel()) < num_carriers or float(s_vals[num_carriers - 1].item()) <= _MIN_CARRIER_GAIN:
        raise ValueError(f"Insufficient laminar transport rank for num_carriers={num_carriers}")

    b_dark_f64 = q_cand if fixed_basis is not None else _orthonormalize_in_nullspace(q_cand @ vh[:num_carriers].T.contiguous(), v_act)
    transported_f64 = j_cand @ (q_cand.T @ b_dark_f64)
    b_dark = b_dark_f64.to(dtype=torch.float32).contiguous()
    transported = transported_f64.to(dtype=torch.float32).contiguous()

    if v_forb_basis.numel() > 0:
        forbidden = v_forb_basis.detach().to(dtype=torch.float64)
        forb_fro = float(torch.linalg.norm(forbidden @ b_dark.double(), ord="fro").item())
        act_fro = float(torch.linalg.norm(v_act @ b_dark.double(), ord="fro").item()) if v_act.numel() > 0 else 0.0
        max_forb_leak = max(forb_fro, act_fro)
    else:
        max_forb_leak = 0.0

    u_f64, t_f64 = b_dark.double(), transported.double()
    denoms = torch.linalg.norm(u_f64, dim=0) * torch.linalg.norm(t_f64, dim=0)
    dots = (u_f64 * t_f64).sum(dim=0)
    cos_vec = torch.where(denoms > 1e-12, (dots / denoms.clamp_min(1e-12)).clamp(-1.0, 1.0), torch.zeros_like(dots))

    return TransportBasisReceipt(
        probe_basis=q_cand.contiguous(),
        plus_means=plus_mean,
        minus_means=minus_mean,
        source_norms=src_norms,
        src_layer=int(src_layer),
        dst_layer=int(dst_layer),
        b_dark=b_dark,
        transported_b_dark=transported,
        singular_gains=tuple(float(s_vals[c].item()) for c in range(num_carriers)),
        max_forb_leak=max_forb_leak,
        identity_cos_by_carrier=tuple(float(v.item()) for v in cos_vec),
    )


@torch.no_grad()
def propagate_aux_entries_with_transport(
    R_dst: torch.Tensor,
    X_src: torch.Tensor,
    aux_entries: Sequence[dict[str, Any]],
    transport: TransportBasisReceipt,
    gamma_dst: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-6,
    weight_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Propagate `aux_entries` writes `dh_src(X_src)` to `dst_layer` post-norm activations `X_dst_eff`."""
    if not isinstance(R_dst, torch.Tensor) or not isinstance(X_src, torch.Tensor) or not isinstance(gamma_dst, torch.Tensor):
        raise ValueError("R_dst, X_src, and gamma_dst must be torch.Tensor instances")
    if R_dst.ndim != 2 or X_src.ndim != 2 or R_dst.shape != X_src.shape:
        raise ValueError(f"Expected matching 2D shapes for R_dst and X_src, got {tuple(R_dst.shape)} vs {tuple(X_src.shape)}")
    n_rows, d = int(R_dst.shape[0]), int(R_dst.shape[1])
    if d < 1 or gamma_dst.ndim != 1 or int(gamma_dst.shape[0]) != d:
        raise ValueError(f"Invalid hidden size d={d} or gamma_dst shape {tuple(gamma_dst.shape)}")
    if isinstance(rms_norm_eps, bool) or not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0.0:
        raise ValueError(f"rms_norm_eps must be a finite positive float, got {rms_norm_eps}")
    if (
        transport.b_dark.ndim != 2
        or transport.transported_b_dark.ndim != 2
        or transport.b_dark.shape != transport.transported_b_dark.shape
        or int(transport.b_dark.shape[0]) != d
    ):
        raise ValueError(f"Transport basis shape {tuple(transport.b_dark.shape)} does not match d={d}")

    dev = R_dst.device
    wg_list: list[torch.Tensor] = []
    wu_list: list[torch.Tensor] = []
    wd_list: list[torch.Tensor] = []
    for idx, entry in enumerate(aux_entries):
        if not isinstance(entry, dict) or not all(k in entry for k in ("w_gate", "w_up", "w_down")):
            raise ValueError(f"aux_entries[{idx}] must contain 'w_gate', 'w_up', and 'w_down'")
        wg = torch.as_tensor(entry["w_gate"], dtype=weight_dtype, device=dev).float()
        wu = torch.as_tensor(entry["w_up"], dtype=weight_dtype, device=dev).float()
        wd = torch.as_tensor(entry["w_down"], dtype=weight_dtype, device=dev).float()
        if wg.ndim != 2 or wu.ndim != 2 or wd.ndim != 2:
            raise ValueError(f"aux_entries[{idx}] weights must be 2D matrices")
        m_e = int(wg.shape[0])
        if wg.shape != (m_e, d) or wu.shape != (m_e, d) or wd.shape != (d, m_e):
            raise ValueError(f"aux_entries[{idx}] weight shape mismatch for d={d}")
        if m_e > 0:
            wg_list.append(wg)
            wu_list.append(wu)
            wd_list.append(wd)

    if n_rows == 0:
        return torch.empty((0, d), dtype=torch.float32, device=dev)

    gamma_f32 = gamma_dst.to(device=dev, dtype=torch.float32).unsqueeze(0)
    b_mat = transport.b_dark.to(device=dev, dtype=torch.float32)
    t_mat = transport.transported_b_dark.to(device=dev, dtype=torch.float32)
    has_aux = len(wg_list) > 0
    if has_aux:
        wg_cat = torch.cat(wg_list, dim=0)
        wu_cat = torch.cat(wu_list, dim=0)
        wd_cat = torch.cat(wd_list, dim=1)

    eps_f = float(rms_norm_eps)
    out_chunks: list[torch.Tensor] = []
    for row_lo in range(0, n_rows, _PROPAGATE_CHUNK_ROWS):
        row_hi = min(n_rows, row_lo + _PROPAGATE_CHUNK_ROWS)
        r_ch = R_dst[row_lo:row_hi].to(device=dev, dtype=torch.float32)
        if has_aux:
            x_ch = X_src[row_lo:row_hi].to(device=dev, dtype=torch.float32)
            dh_src = (F.silu(x_ch @ wg_cat.T) * (x_ch @ wu_cat.T)) @ wd_cat.T
            coords = dh_src @ b_mat
            h_post = r_ch + (coords @ t_mat.T) + (dh_src - coords @ b_mat.T)
        else:
            h_post = r_ch
        rms = torch.sqrt(h_post.pow(2).mean(dim=-1, keepdim=True) + eps_f)
        out_chunks.append((h_post / rms) * gamma_f32)

    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)
