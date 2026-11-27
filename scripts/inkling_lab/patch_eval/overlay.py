from __future__ import annotations

from .. import patch_eval as _pkg
from . import Any, Mapping, dataclass, hashlib, torch


def _bytes_view(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint8)


def _tensor_sha256_streaming_cpu(t: torch.Tensor, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute bit-exact SHA-256 over `t`'s raw bytes via bounded CPU chunks (`0` extra GPU memory!)."""
    hasher = hashlib.sha256()
    hasher.update(f"{t.dtype}:{tuple(int(x) for x in t.shape)}:".encode("ascii"))
    flat_u8 = _pkg._bytes_view(t).reshape(-1)
    total = int(flat_u8.numel())
    for start in range(0, total, chunk_bytes):
        chunk_cpu = flat_u8[start : start + chunk_bytes].to(device="cpu", non_blocking=False).numpy()
        hasher.update(memoryview(chunk_cpu))
    return hasher.hexdigest()


def _snapshot_model_state_digests(model: torch.nn.Module) -> dict[str, str]:
    """Capture streaming SHA-256 digests of all parameters and buffers with `0` GPU tensor cloning."""
    digests: dict[str, str] = {}
    for name, p in model.named_parameters():
        digests[f"param:{name}"] = _pkg._tensor_sha256_streaming_cpu(p)
    for name, b in model.named_buffers():
        digests[f"buf:{name}"] = _pkg._tensor_sha256_streaming_cpu(b)
    return digests


def _verify_model_state_digests(
    model: torch.nn.Module,
    baseline: Mapping[str, str],
    context: str,
) -> None:
    for name, p in model.named_parameters():
        k = f"param:{name}"
        if k in baseline and _pkg._tensor_sha256_streaming_cpu(p) != baseline[k]:
            raise RuntimeError(f"{context}: parameter drift detected on {name!r}")
    for name, b in model.named_buffers():
        k = f"buf:{name}"
        if k in baseline and _pkg._tensor_sha256_streaming_cpu(b) != baseline[k]:
            raise RuntimeError(f"{context}: buffer drift detected on {name!r}")


def _candidate_model_keys(overlay_key: str) -> list[tuple[str, bool]]:
    """Map an overlay `.safetensors` tensor key to `(candidate_param_name, needs_w13_gate_up_swap)`."""
    stripped = overlay_key
    for pfx in ("model.language_model.", "model.llm.", "model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break

    vocab_aliases: dict[str, list[str]] = {
        "embed.weight": [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
        ],
        "embed_tokens.weight": [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
        ],
        "unembed.weight": ["lm_head.weight", "model.llm.unembed.weight"],
        "lm_head.weight": ["lm_head.weight", "model.llm.unembed.weight"],
    }
    if stripped in vocab_aliases:
        return [(c, False) for c in vocab_aliases[stripped]]

    variants: list[tuple[str, bool]] = [(stripped, False)]
    if stripped.endswith(".mlp.gate.bias"):
        variants.append((stripped[: -len(".bias")] + ".e_score_correction_bias", False))
    elif stripped.endswith(".mlp.gate.e_score_correction_bias"):
        variants.append((stripped[: -len(".e_score_correction_bias")] + ".bias", False))

    if ".mlp.experts.w13_weight" in stripped:
        variants.append((stripped.replace(".mlp.experts.w13_weight", ".mlp.experts.gate_up_proj"), True))
    elif ".mlp.experts.gate_up_proj" in stripped:
        variants.append((stripped.replace(".mlp.experts.gate_up_proj", ".mlp.experts.w13_weight"), True))

    if ".mlp.experts.w2_weight" in stripped:
        variants.append((stripped.replace(".mlp.experts.w2_weight", ".mlp.experts.down_proj"), False))
    elif ".mlp.experts.down_proj" in stripped:
        variants.append((stripped.replace(".mlp.experts.down_proj", ".mlp.experts.w2_weight"), False))

    out: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for base, swap in variants:
        for prefix in ("", "model.", "model.language_model.", "model.llm."):
            cand = f"{prefix}{base}"
            if cand not in seen:
                seen.add(cand)
                out.append((cand, swap))
    if overlay_key not in seen:
        out.insert(0, (overlay_key, False))
    return out


@dataclass(slots=True)
class _SavedFullTensor:
    target: torch.Tensor
    orig: torch.Tensor
    name: str


@dataclass(slots=True)
class _SavedExpertSlice:
    target_3d: torch.Tensor
    expert_idx: int
    orig_2d: torch.Tensor
    name: str


@dataclass(slots=True)
class _SavedLazyExpertOverlay:
    exp_mod: Any
    expert_idx: int
    is_down: bool
    prev_overlay: torch.Tensor | None
    orig_effective_2d: torch.Tensor
    name: str
