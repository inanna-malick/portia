from __future__ import annotations

from .. import inkling_loop_pass as _pkg
from . import Any, Callable, Iterator, dataclass, nn, torch



VISIT_41_COMMITMENT_IDX: int = 41
_CUDA_SM_MAJOR_CACHE: dict[int, int] = {}


def _cuda_sm_major(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = 0 if device.index is None else int(device.index)
    cached = _pkg._CUDA_SM_MAJOR_CACHE.get(idx)
    if cached is None:
        try:
            major, _ = torch.cuda.get_device_capability(idx)
            cached = int(major)
        except Exception:
            cached = 0
        _pkg._CUDA_SM_MAJOR_CACHE[idx] = cached
    return cached


@dataclass(frozen=True, slots=True)
class UnwrappedInklingBackbone:
    """Normalized handles for `Inkling2LoopForCausalLM`, `Inkling2LoopForConditionalGeneration`, and text backbones."""

    text_model: nn.Module
    lm_head: nn.Module | None
    text_config: Any
    logit_softcap: Callable[[torch.Tensor], torch.Tensor] | nn.Module | None = None

    def __iter__(self) -> Iterator[Any]:
        yield self.text_model
        yield self.lm_head
        yield self.text_config

    def project_logits(
        self,
        normed_hidden_states: torch.Tensor,
        *,
        unembed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Project normalized hidden states through `lm_head`, apply optional non-mutating `unembed_overlay_fn`
        post-`lm_head` pre-`30*tanh`, and apply `final_logit_softcapping` in `fp32`."""
        if self.lm_head is None:
            raise ValueError("Cannot compute logits on an Inkling backbone without lm_head")
        raw_logits = self.lm_head(normed_hidden_states).float()
        if unembed_overlay_fn is not None:
            raw_logits = unembed_overlay_fn(normed_hidden_states, raw_logits)
        if self.logit_softcap is not None:
            return self.logit_softcap(raw_logits)
        cap = float(getattr(self.text_config, "final_logit_softcapping", 30.0))
        if cap > 0.0:
            return torch.tanh(raw_logits / cap) * cap
        return raw_logits


def lookup_inkling_inputs_embeds(
    text_model: nn.Module,
    input_ids: torch.Tensor,
    *,
    embed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Lookup `embed_tokens` + `embed_scale`, applying optional `embed_overlay_fn` pre-`embed_norm`
    without mutating `embed_tokens.weight` in HBM3e."""
    embed_mod = text_model.embed_tokens
    if embed_overlay_fn is None:
        inputs_embeds = embed_mod(input_ids)
    else:
        embed_norm = getattr(embed_mod, "embed_norm", None)
        if isinstance(embed_mod, nn.Embedding) and callable(embed_norm):
            raw_embeds = nn.Embedding.forward(embed_mod, input_ids)
            raw_embeds = embed_overlay_fn(input_ids, raw_embeds)
            inputs_embeds = embed_norm(raw_embeds)
        else:
            inputs_embeds = embed_overlay_fn(input_ids, embed_mod(input_ids))
    embed_scale = getattr(text_model, "embed_scale", None)
    if embed_scale is not None:
        inputs_embeds = inputs_embeds * embed_scale
    return inputs_embeds


def unwrap_inkling_text_backbone(model: Any) -> UnwrappedInklingBackbone:
    """Unwrap `Inkling2LoopForCausalLM`, VLM `Inkling2LoopForConditionalGeneration`, or bare `Inkling2LoopTextModel`."""
    if isinstance(model, _pkg.UnwrappedInklingBackbone):
        return model

    lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "llm", None), "unembed", None)
    logit_softcap = getattr(model, "logit_softcap", None)
    inner = getattr(model, "model", None)
    if lm_head is None and inner is not None and getattr(inner, "llm", None) is not None:
        lm_head = getattr(inner.llm, "unembed", None)

    text_model = _pkg.unwrap_text_backbone(model)
    if not hasattr(text_model, "layers"):
        raise TypeError(
            f"Expected Inkling2Loop model with .model, .language_model, or .layers; got {type(model).__name__}"
        )

    text_config = getattr(text_model, "config", None)
    if text_config is None:
        outer_cfg = getattr(model, "config", None)
        text_config = getattr(outer_cfg, "text_config", outer_cfg)
    if text_config is None:
        raise ValueError(f"Could not resolve Inkling2LoopTextConfig from {type(model).__name__}")

    return _pkg.UnwrappedInklingBackbone(
        text_model=text_model,
        lm_head=lm_head,
        text_config=text_config,
        logit_softcap=logit_softcap,
    )
