"""Capture independent histories at both physical hooks of a tiny stock Qwen3.5 DeltaNet."""

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

root = Path(sys.argv[1])
base = root / "snapshots" / "semantic"
installed = Path(sys.argv[2]) if len(sys.argv) > 2 else base
arm = "deployed" if len(sys.argv) > 2 else "base"
torch.manual_seed(2718)

# The sign coordinates have equal energy across event types. A fresh nuisance
# direction and prefix distinguish held-out histories with the same command.
events = ("latch", "read", "discharge", "idle", "close", "idle_close")
states = {"latch": (1, 1, -1), "discharge": (1, -1, -1), "close": (1, -1, -1),
          "read": (-1, 0, 1), "idle": (-1, 0, -1), "idle_close": (-1, 0, -1)}


def cursor(slot, fold, event):
    # Span-close and its idle twin belong to the whole clipboard.
    return 8 + 12 * fold + (0 if event >= 4 else 6 * slot) + event


if arm == "base":
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=1,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, tie_word_embeddings=True, eos_token_id=63,
        pad_token_id=None, dtype="bfloat16",
    )
    model = Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        embed = model.get_input_embeddings().weight
        # Reserve two separate readouts. All lexical rows share a positive rail.
        for s in range(2):
            embed[:, 3*s : 3*s+3] = torch.tensor([-1., 0., -1.])
            embed[:, 7+s] = 1.
        embed[:, 6] = 1.
        # The direct rail must also work on every ordinary effective token.
        embed[:, 9:] = torch.nn.functional.normalize(embed[:, 9:], dim=1)
        for fold in range(2):
            for slot in range(2):
                for event, name in enumerate(events):
                    token = cursor(slot, fold, event)
                    row = embed[token]
                    # A deterministic ordinary context coordinate keeps the input
                    # norm equal while varying lexical content between held-out roots.
                    row.zero_()
                    row[6] = 1
                    for s in range(2):
                        shared = event >= 4
                        w, latch, r = states[name if s == slot or shared else "idle"]
                        row[s * 3 : s * 3 + 3] = torch.tensor([w, latch, r])
                        row[7 + s] = float(latch == 0)
                    row[10 + (token % 12)] = 1
        # Quiet stock output writers preserve a genuine causal forward while keeping
        # the semantic sign control easy to measure on this bounded construction.
        model.model.layers[0].linear_attn.out_proj.weight.mul_(1e-4)
        model.model.layers[0].mlp.down_proj.weight.mul_(1e-4)
    model.bfloat16().save_pretrained(base)
    Tokenizer(models.WordLevel({f"token_{i}": i for i in range(64)}, unk_token="token_0")).save(
        str(base / "tokenizer.json")
    )
    (base / "tokenizer_config.json").write_text("{}")

model = Qwen3_5ForCausalLM.from_pretrained(
    installed, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
).eval()
layer = model.model.layers[0]
buffers = {}
layer.input_layernorm.register_forward_hook(
    lambda _m, _args, out: buffers.update(recurrent=out[:, -1].detach().double().contiguous())
)
layer.post_attention_layernorm.register_forward_pre_hook(
    lambda _m, args: buffers.update(residual=args[0][:, -1].detach().double().contiguous())
)
layer.post_attention_layernorm.register_forward_hook(
    lambda _m, _args, out: buffers.update(gate=out[:, -1].detach().double().contiguous())
)
measured = {}
operands = {}
facts = {}
for slot in range(2):
    observations = []
    for fold in range(2):
        for i, name in enumerate(events):
            owner = "common" if i >= 4 else str(slot)
            world = f"{owner}.fold{fold}.pair{i // 2}"
            tokens = [1 + fold, cursor(slot, fold, i)]
            observations.append({
                "world": world, "fit": not fold, "positive": i not in (3, 5),
                "event": name, "tokens": tokens, "twin": 3 * fold + i // 2,
            })
    facts[str(slot)] = observations
    with torch.inference_mode():
        model(torch.tensor([row["tokens"] for row in observations]), use_cache=False)
    for name, matrix in buffers.items():
        measured[f"{slot}.{name}"] = matrix
    if arm == "base":
        read_rows = buffers["residual"]
        # Every native readout cursor is represented in the physical archive.
        contrast = read_rows[:6][[0, 1, 2, 4]].mean(0) - read_rows[:6][[3, 5]].mean(0)
        operands[f"{slot}.readout"] = torch.nn.functional.normalize(contrast, dim=0)
        measured[f"{slot}.targets"] = torch.tensor(
            [[*states[row["event"]], 1] for row in observations], dtype=torch.double
        )
        measured[f"{slot}.frame"] = torch.eye(32, dtype=torch.double)[
            [3 * slot, 3 * slot + 1, 3 * slot + 2, 6]
        ]

save_file(measured, str(root / f"{arm}.safetensors"))
if arm == "base":
    (root / "events.json").write_text(json.dumps(facts))
    operands.update({f"{s}.twin_ids": torch.tensor([e["twin"] for e in obs]) for s, obs in facts.items()})
    save_file(operands, str(root / "operands.safetensors"))

# Independent ordinary stock forwards over the released artifact exercise the
# register across multiple token steps. Use prefixes from held-out worlds.
directions = operands if arm == "base" else load_file(root / "operands.safetensors")
behavior = {}
with torch.inference_mode():
    for written in range(2):
        for read in range(2):
            latch = cursor(written, 1, 0)
            clear = cursor(written, 1, 2)
            close = cursor(written, 1, 4)
            idle = cursor(written, 1, 3)
            probe = cursor(read, 1, 1)
            trajectories = [[2, token, transition, probe]
                            for transition in (idle, clear, close)
                            for token in (latch, idle)]
            model(torch.tensor(trajectories), use_cache=False)
            values = buffers["residual"] @ directions[f"{read}.readout"]
            behavior[f"{written}.{read}"] = (values[::2] - values[1::2]).tolist()
(root / f"{arm}-gains.json").write_text(json.dumps(behavior))
