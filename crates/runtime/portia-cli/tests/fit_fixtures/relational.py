"""Capture matched, decoy, and OFF rows from a saved/reloaded two-layer Qwen3.5 fixture."""

import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import AutoModelForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.transport import RelationalMatchPair
from tests.circuit_gpu_fitter.test_relational_bridge import (
    BASE_M,
    D_MODEL,
    HEAD_DIM,
    NUM_Q_H,
    NUM_KV_H,
    PARTIAL_ROTARY_FACTOR,
    VOCAB_SIZE,
    _build_mini_model_and_fixture,
)

root = Path(sys.argv[1])
ck = root / "snapshots" / "relational"


def check_signed_margins():
    # Execute the released banks' BF16 operands, then use the stock HF Q/K
    # projectors and head RMSNorm modules to measure the signed NoPE edge score.
    manifest = json.loads((root / "manifest.json").read_bytes())
    model = AutoModelForCausalLM.from_pretrained(ck, local_files_only=True).eval()
    layer = model.model.layers[1]
    attn = layer.self_attn
    data = load_file(root / "rows.safetensors")

    def delta(pre, bank):
        x = pre.bfloat16().double()
        result = torch.zeros_like(x)
        for e in manifest["banks"][bank]["0"]:
            gate, up, down = [
                torch.tensor(e[k], dtype=torch.bfloat16).double() for k in ("w_gate", "w_up", "w_down")
            ]
            result += (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        return result

    def project(h, query):
        x = layer.input_layernorm(h.float())
        if query:
            q = attn.q_proj(x).reshape(-1, NUM_Q_H, 2 * HEAD_DIM)[:, :, :HEAD_DIM]
            z = attn.q_norm(q)
        else:
            k = attn.k_proj(x).reshape(-1, NUM_KV_H, HEAD_DIM)
            z = attn.k_norm(k).repeat_interleave(NUM_Q_H // NUM_KV_H, dim=1)
        return z[..., round(HEAD_DIM * PARTIAL_ROTARY_FACTOR) :]

    metrics = {}
    for side in ("before", "after"):

        def state(pre, raw, bank):
            return data[raw] + delta(data[pre], bank) if side == "after" else data[raw]

        key = project(state("ddl_positive", "ddl_residuals", sys.argv[2]), False)
        query = project(state("query_positive", "query_residuals", sys.argv[3]), True)
        decoy = project(state("decoys", "decoy_residuals", sys.argv[2]), False).reshape(
            len(key), 2, NUM_Q_H, -1
        )
        scores = (key * query).sum(-1).mean(-1) - (query[:, None] * decoy).sum(-1).mean((1, 2))
        metrics["fit_margin_" + side] = scores[:6].mean().item()
        metrics["guard_margin_" + side] = scores[6:].mean().item()
    (root / "hf-margins.json").write_text(json.dumps(metrics))


if len(sys.argv) > 2:
    with torch.inference_mode():
        check_signed_margins()
    raise SystemExit(0)

mini, pairs, ddl_off, query_off, bg, forbidden = _build_mini_model_and_fixture(interleaved_q_gate=True)
# Use both contexts of every relation during fitting. Each held-out world has
# its own nuisance residual, shared by its schema elements but distinct from
# its query, while retaining the analytical matched/decoy edge relation.
gen = torch.Generator().manual_seed(42)
for left, right in zip(pairs[:3], pairs[3:6], strict=True):
    key_context, query_context = 0.12 * torch.randn((2, D_MODEL), generator=gen)
    pairs.append(RelationalMatchPair(
        (left.x_ddl_pos + right.x_ddl_pos) / 2 + key_context,
        (left.x_qry_pos + right.x_qry_pos) / 2 + query_context,
        (left.x_ddl_decoys + right.x_ddl_decoys) / 2 + key_context,
    ))
# Break the source fixture's periodic OFF rows across independent worlds.
ddl_off = ddl_off + 0.03 * torch.randn(ddl_off.shape, generator=gen)
query_off = query_off + 0.03 * torch.randn(query_off.shape, generator=gen)
online = os.environ.get("PORTIA_TEST_JOINED_BANKS") == "1"
vocab_size = 256 if online else VOCAB_SIZE
cfg = Qwen3_5TextConfig(
    vocab_size=vocab_size,
    hidden_size=D_MODEL,
    intermediate_size=BASE_M,
    num_hidden_layers=2,
    num_attention_heads=NUM_Q_H,
    num_key_value_heads=NUM_KV_H,
    head_dim=HEAD_DIM,
    layer_types=["full_attention"] * 2,
    linear_num_key_heads=NUM_KV_H,
    linear_num_value_heads=NUM_Q_H,
    linear_key_head_dim=HEAD_DIM,
    linear_value_head_dim=HEAD_DIM,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
        "mrope_section": [1, 1, 0],
    },
    partial_rotary_factor=PARTIAL_ROTARY_FACTOR,
    tie_word_embeddings=False,
    dtype="float32",
    attn_implementation="eager",
)
model = Qwen3_5ForCausalLM(cfg).eval()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.zero_()
    # At layer zero all writers are inert. The next GQA consumes the exact raw
    # measured residual. Gate inputs pass through the real post-attention RMSNorm.
    src = mini.model.layers[1]
    dst = model.model.layers[1]
    dst.input_layernorm.weight.copy_(src.input_layernorm.weight)
    dst.self_attn.load_state_dict(src.self_attn.state_dict())
    model.lm_head.weight[:VOCAB_SIZE].copy_(mini.lm_head.weight)
    model.model.embed_tokens.weight[:VOCAB_SIZE].copy_(mini.model.embed_tokens.weight)
    if online:
        token = VOCAB_SIZE
        def put(row):
            global token
            i = token
            token += 1
            model.model.embed_tokens.weight[i].copy_(row)
            return i
        edges = []
        for i, pair in enumerate(pairs):
            edges.append(dict(key=put(pair.x_ddl_pos), query=put(pair.x_qry_pos),
                              decoys=[put(d) for d in pair.x_ddl_decoys],
                              key_off=put(ddl_off[i + 9]), query_off=put(query_off[i + 9]),
                              key_background=put(bg[(i + 21) * 7 % len(bg)]),
                              background=put(bg[(i + 21) * 7 % len(bg)])))
        (root / "tokens.json").write_text(json.dumps(edges))
model.save_pretrained(ck, max_shard_size="30KB")
Tokenizer(models.WordLevel({str(i): i for i in range(vocab_size)}, unk_token="0")).save(
    str(ck / "tokenizer.json")
)
model = AutoModelForCausalLM.from_pretrained(ck, local_files_only=True, attn_implementation="eager").eval()
measured = {}


def gate(_m, _args, out):
    measured["gate"] = out[:, 0].detach().double().contiguous()


def residual(_m, args):
    measured["raw"] = args[0][:, 0].detach().double().contiguous()


h1 = model.model.layers[0].post_attention_layernorm.register_forward_hook(gate)
h2 = model.model.layers[1].input_layernorm.register_forward_pre_hook(residual)
arrays = {}


def observe(name, raw, raw_name=None):
    with torch.inference_mode():
        model(inputs_embeds=raw[:, None, :], use_cache=False)
    arrays[name] = measured["gate"]
    if raw_name:
        arrays[raw_name] = measured["raw"]
        assert not torch.allclose(arrays[name], arrays[raw_name])


observe("ddl_positive", torch.stack([p.x_ddl_pos for p in pairs]), "ddl_residuals")
observe("query_positive", torch.stack([p.x_qry_pos for p in pairs]), "query_residuals")
decoys = torch.cat([p.x_ddl_decoys for p in pairs])
observe("decoys", decoys, "decoy_residuals")
observe("ddl_off", ddl_off)
observe("query_off", query_off)
# The toy background traces a full circle. Interleave its points before
# selecting folds so that fitting sees both signs of each nuisance coordinate.
observe("background", bg[torch.arange(len(bg)) * 7 % len(bg)])
h1.remove()
h2.remove()
arrays["forbidden"] = forbidden.double().contiguous()
save_file({"forbidden": arrays["forbidden"]} if online else arrays, str(root / "rows.safetensors"))
save_file(
    {
        "decoy_offsets": torch.tensor(
            [0, *torch.tensor([len(p.x_ddl_decoys) for p in pairs]).cumsum(0).tolist()]
        )
    },
    str(root / "offsets.safetensors"),
)
