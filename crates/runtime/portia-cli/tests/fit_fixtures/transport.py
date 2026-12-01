"""Emit measured hooks and a sharded tiny Qwen checkpoint for the two-layer transport replay test."""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import Qwen3Config, Qwen3ForCausalLM
from worker_common.checkpoint import compute_installed_substrate_sha256

root = Path(sys.argv[1])
checkpoint = root / "snapshots" / "transport"
checkpoint.mkdir(parents=True)
config = Qwen3Config(
    vocab_size=16,
    hidden_size=8,
    intermediate_size=12,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=4,
    tie_word_embeddings=True,
    attn_implementation="eager",
    dtype="float32",
)
model = Qwen3ForCausalLM(config).eval()
with torch.no_grad():
    for p in model.parameters():
        p.zero_()
    for layer in model.model.layers:
        layer.input_layernorm.weight.fill_(1.0)
        layer.post_attention_layernorm.weight.fill_(16.0)
    model.model.norm.weight.fill_(1.0)
    for token in range(16):
        model.model.embed_tokens.weight[token, 0] = (
            1.0 if token % 2 == 0 else -3.0
        ) * (1 + token / 16.0)
model.save_pretrained(checkpoint, max_shard_size="1KB")
Tokenizer(models.WordLevel({str(i): i for i in range(16)}, unk_token="0")).save(
    str(checkpoint / "tokenizer.json")
)
(root / "substrate.sha256").write_text(compute_installed_substrate_sha256(checkpoint))

states = {}
handles = []
for i, layer in enumerate(model.model.layers):

    def observed(_module, args, output, *, i=i):
        states[f"activations.{i}"] = output[:, -1].double().contiguous()
        states[f"residuals.{i}"] = args[0][:, -1].double().contiguous()

    handles.append(layer.post_attention_layernorm.register_forward_hook(observed))
with torch.no_grad():
    model(torch.tensor([[i] for i in range(2, 10)]), use_cache=False)
for hook in handles:
    hook.remove()
save_file(states, str(root / "hooks.safetensors"))
# The sole signed readout-null carrier is the last coordinate. The other seven
# coordinates are protected, including the actual gate's positive/negative token axis.
save_file(
    {
        "tokens": torch.tensor([2, 4, 6, 8]),
        "offsets": torch.arange(5),
        "readouts": torch.eye(8)[:7].contiguous(),
    },
    str(root / "probes.safetensors"),
)
