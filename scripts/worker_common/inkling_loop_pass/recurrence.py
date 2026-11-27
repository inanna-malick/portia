from __future__ import annotations

from .. import inkling_loop_pass as _pkg
from . import Any, Callable, dataclass, nn, torch


@dataclass(slots=True)
class VisitCallContext:
    """Per-visit execution context passed to custom `layer_executor` implementations."""

    visit_idx: int
    layer_idx: int
    pass_idx: int
    cache_layer_idx: int
    cache_offset: int
    decoder_layer: nn.Module
    hidden_states: torch.Tensor
    block_states: torch.Tensor
    messages: torch.Tensor | None
    position_ids: torch.Tensor
    position_embeddings: Any
    attention_mask: torch.Tensor | None
    relative_distance: torch.Tensor | None
    conv_mask: torch.Tensor | None
    cache: Any
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    capture_router: bool = False


@dataclass(slots=True)
class LayerVisitResult:
    """Output returned by `layer_executor` or `execute_visit_subblocks` for a single visit."""

    hidden_states: torch.Tensor
    block_states: torch.Tensor | None = None
    mlp_in: torch.Tensor | None = None
    h_m_pre: torch.Tensor | None = None
    attn_conv: torch.Tensor | None = None
    post_mlp: torch.Tensor | None = None
    q_in: torch.Tensor | None = None
    k_in: torch.Tensor | None = None
    v_in: torch.Tensor | None = None
    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    msg_gate_norms: torch.Tensor | None = None
    aux: Any = None


@dataclass(slots=True)
class VisitStepTrace:
    """Rich zero-hook visit telemetry exposed to `visit_observer(visit_idx, resid_post, trace)`."""

    visit_idx: int
    layer_idx: int
    pass_idx: int
    cache_layer_idx: int
    cache_offset: int
    block_states_before: torch.Tensor
    block_states_after: torch.Tensor
    messages: torch.Tensor | None
    position_ids: torch.Tensor
    mlp_in: torch.Tensor | None = None
    h_m_pre: torch.Tensor | None = None
    attn_conv: torch.Tensor | None = None
    post_mlp: torch.Tensor | None = None
    q_in: torch.Tensor | None = None
    k_in: torch.Tensor | None = None
    v_in: torch.Tensor | None = None
    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    msg_gate_norms: torch.Tensor | None = None
    aux: Any = None


@dataclass(slots=True)
class LoopPassOutput:
    """Result of `run_48_visit_pass`."""

    last_hidden_state: torch.Tensor
    logits: torch.Tensor | None
    cache: Any
    coda_block4_norm_input: torch.Tensor | None = None


def execute_visit_subblocks(
    ctx: VisitCallContext,
    *,
    attn_and_post_conv_fn: Callable[[VisitCallContext, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
    post_mlp_conv_fn: Callable[[VisitCallContext, torch.Tensor], torch.Tensor] | None = None,
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    capture_router: bool = False,
    capture_message_gate_norms: bool = False,
) -> LayerVisitResult:
    """Execute one `Inkling2Loop` visit using canonical `BlockAttnRes` + `MessageGate` + `MoE` sub-steps.

    Custom attention/cache backends (`SharedPrefixRadixBranchCache`, `InklingCompiledDecodeKernels`,
    `SelectiveGlobalRefresh`) supply `attn_and_post_conv_fn` and `post_mlp_conv_fn` without duplicating
    `BlockAttentionResidual`, `MessageGate`, `RMSNorm`, or `SparseMoeBlock`.
    """
    lyr = ctx.decoder_layer
    h_in = ctx.hidden_states
    b_states = ctx.block_states
    messages = ctx.messages
    dtype = h_in.dtype
    block_residual = h_in
    mlp_message: torch.Tensor | None = None
    msg_norms: torch.Tensor | None = None
    s_len = int(h_in.shape[1])

    if lyr.attention_type == "sliding_attention":
        h_attn = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
        if messages is None:
            q_in = k_in = v_in = lyr.input_layernorm(h_attn).to(dtype)
            if capture_message_gate_norms:
                msg_norms = torch.zeros((s_len, 4), dtype=torch.float32, device=h_in.device)
        else:
            qm, km, vm, mlp_message = messages.unbind(-2)
            qg = lyr.q_message_gate(h_attn, qm)
            kg = lyr.k_message_gate(h_attn, km)
            vg = lyr.v_message_gate(h_attn, vm)
            if capture_message_gate_norms:
                msg_norms = torch.stack(
                    [
                        (qg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        (kg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        (vg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        torch.zeros((s_len,), dtype=torch.float32, device=h_in.device),
                    ],
                    dim=-1,
                )
            q_in = lyr.input_layernorm(qg).to(dtype)
            k_in = lyr.input_layernorm(kg).to(dtype)
            v_in = lyr.input_layernorm(vg).to(dtype)
    else:
        if lyr.attention_input is None:
            qh = kh = vh = h_in
        else:
            qh, kh, vh = lyr.attention_input(b_states, h_in)
        if messages is None:
            if capture_message_gate_norms:
                msg_norms = torch.zeros((s_len, 4), dtype=torch.float32, device=h_in.device)
        else:
            qm, km, vm, mlp_message = messages.unbind(-2)
            qg = lyr.q_message_gate(qh, qm)
            kg = lyr.k_message_gate(kh, km)
            vg = lyr.v_message_gate(vh, vm)
            if capture_message_gate_norms:
                msg_norms = torch.stack(
                    [
                        (qg.detach().float() - qh.detach().float()).norm(dim=-1)[0],
                        (kg.detach().float() - kh.detach().float()).norm(dim=-1)[0],
                        (vg.detach().float() - vh.detach().float()).norm(dim=-1)[0],
                        torch.zeros((s_len,), dtype=torch.float32, device=h_in.device),
                    ],
                    dim=-1,
                )
            qh, kh, vh = qg, kg, vg
        q_in = lyr.q_input_layernorm(qh).to(dtype)
        k_in = lyr.k_input_layernorm(kh).to(dtype)
        v_in = lyr.v_input_layernorm(vh).to(dtype)

    if attn_and_post_conv_fn is not None:
        attn_conv = attn_and_post_conv_fn(ctx, q_in, k_in, v_in)
    else:
        attn_out, _ = lyr.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=ctx.attention_mask,
            relative_distance=ctx.relative_distance,
            conv_mask=ctx.conv_mask,
            cache=ctx.cache,
            cache_offset=ctx.cache_offset,
            position_ids=ctx.position_ids,
        )
        attn_conv = lyr.post_attention_convolution(
            attn_out,
            cache=ctx.cache,
            conv_mask=ctx.conv_mask,
            cache_offset=ctx.cache_offset,
        )

    residual = h_m = attn_conv.float()
    if lyr.is_block_boundary:
        next_block_states = torch.cat([b_states.to(h_in.device), block_residual.unsqueeze(-2)], dim=-2)
    else:
        next_block_states = b_states
        residual = h_m = block_residual.float() + h_m

    h_m_pre = lyr.mlp_input(next_block_states, h_m)[0]
    if mlp_message is not None:
        h_m_gated = lyr.mlp_message_gate(h_m_pre, mlp_message)
        if msg_norms is not None:
            msg_norms[:, 3] = (h_m_gated.detach().float() - h_m_pre.detach().float()).norm(dim=-1)[0]
        h_m_pre = h_m_gated
    mlp_in = lyr.post_attention_layernorm(h_m_pre).to(dtype)

    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    if capture_router or ctx.capture_router:
        d_model = int(mlp_in.shape[-1])
        flat_z = mlp_in.reshape(-1, d_model)
        _, router_weights, router_indices = lyr.mlp.gate(flat_z)
        mlp_raw = lyr.mlp.experts(flat_z, router_indices, router_weights).reshape_as(mlp_in)
    else:
        mlp_raw = lyr.mlp(mlp_in)

    if post_mlp_conv_fn is not None:
        post_mlp = post_mlp_conv_fn(ctx, mlp_raw)
    else:
        post_mlp = lyr.post_mlp_convolution(
            mlp_raw,
            cache=ctx.cache,
            conv_mask=ctx.conv_mask,
            cache_offset=ctx.cache_offset,
        )

    eff_post_mlp_hook = post_mlp_hook if post_mlp_hook is not None else ctx.post_mlp_hook
    if eff_post_mlp_hook is not None:
        post_mlp = eff_post_mlp_hook(ctx.visit_idx, ctx.layer_idx, post_mlp, mlp_in)

    resid_post = (residual + post_mlp).to(dtype)
    return _pkg.LayerVisitResult(
        hidden_states=resid_post,
        block_states=next_block_states,
        mlp_in=mlp_in,
        h_m_pre=h_m_pre,
        attn_conv=attn_conv,
        post_mlp=post_mlp,
        q_in=q_in,
        k_in=k_in,
        v_in=v_in,
        router_indices=router_indices,
        router_weights=router_weights,
        msg_gate_norms=msg_norms,
    )


def walk_48_visit_recurrence(
    text_model: nn.Module,
    text_config: Any,
    inputs_embeds: torch.Tensor,
    step_visit_fn: Callable[
        [
            int,
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            tuple[torch.Tensor, torch.Tensor, int] | None,
        ],
        tuple[torch.Tensor, torch.Tensor],
    ],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single canonical `4`-subblock `prelude -> pass0 -> middle_passes(message_input) -> coda` walker."""
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    n_layers = int(text_config.num_hidden_layers)
    num_passes = int(text_config.loop_num_passes)

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    visit_cursor = 0

    for layer_idx in range(loop_start):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
    num_pre_loop_blocks = int(pre_loop_block_states.shape[-2])

    for layer_idx in range(loop_start, loop_end):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    for pass_idx in range(1, num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        for loop_layer_idx, layer_idx in enumerate(range(loop_start, loop_end)):
            messages = text_model.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            hidden_states, block_states = step_visit_fn(
                visit_cursor,
                layer_idx,
                pass_idx,
                hidden_states,
                block_states,
                messages,
                (previous_block_states, previous_hidden_states, loop_layer_idx),
            )
            visit_cursor += 1

    for layer_idx in range(loop_end, n_layers):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    return hidden_states, block_states
