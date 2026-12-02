"""Measure three conditional brakes and one neighboring writer on a tiny stock Qwen3."""

import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer, models
from transformers import Qwen3Config, Qwen3ForCausalLM

from mech_interp.circuit_gpu_fitter.stage_forward.mount import checked_stage_mount
from worker_common.checkpoint import compute_installed_substrate_sha256


FAMILY = "Qwen/Qwen3-0.6B"
REVISION = "conditional-four-leaf-v1"
HIDDEN = 24
NATIVE_WIDTH = 16
VOCAB = 160
PAIRS_PER_FOLD = 3
BANK = "ThinkingStance"


def histories():
    for duty in range(4):
        for fold_index, fold in enumerate(("fit", "guard")):
            for pair in range(PAIRS_PER_FOLD):
                world = (2 * duty + fold_index) * PAIRS_PER_FOLD + pair
                for role, kind in enumerate(("failed", "passed", "background")):
                    # Twins share a physical prefix. Controls have independent
                    # prefixes and worlds in each disjoint fold.
                    background = kind == "background"
                    # Signals occupy 1..72, output contrasts 96..103 and
                    # prefixes 104..151. IDs 0 and 159 frame the tiny model.
                    prefix = 104 + 2 * world + int(background)
                    signal = 1 + 3 * world + role
                    yield {
                        "duty": duty,
                        "fold": fold,
                        "kind": kind,
                        "world_id": f"{'control' if background else 'twin'}-{world}",
                        "tokens": [prefix, signal],
                        "requested_bank": BANK,
                    }


@torch.no_grad()
def prepare(checkpoint, rows, readout_tokens):
    config = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=NATIVE_WIDTH,
        num_hidden_layers=1, num_attention_heads=3, num_key_value_heads=3,
        head_dim=8, tie_word_embeddings=False, rms_norm_eps=1e-6,
        bos_token_id=0, eos_token_id=VOCAB - 1, dtype="bfloat16",
    )
    model = Qwen3ForCausalLM(config).eval().to(torch.bfloat16)
    for p in model.parameters():
        p.zero_()
    model.model.norm.weight.fill_(1)
    layer = model.model.layers[0]
    layer.input_layernorm.weight.fill_(1)
    layer.post_attention_layernorm.weight.fill_(1)
    layer.self_attn.q_norm.weight.fill_(1)
    layer.self_attn.k_norm.weight.fill_(1)

    embed = model.get_input_embeddings().weight
    for row in rows:
        duty = row["duty"]
        prefix, signal = row["tokens"]
        role = ("failed", "passed", "background").index(row["kind"])
        # A nonzero causal attention contribution distinguishes matched world
        # histories at the receiver. Calibration and guard use disjoint tokens.
        embed[prefix, 20 + duty] = 1 if (prefix // 2) % 2 == 0 else -1
        embed[signal, 3 * duty + role] = 4 + (signal % 4) / 16
        embed[signal, 16 + duty] = (signal % 7 - 3) / 256

    for duty, (plus, minus) in enumerate(readout_tokens):
        nuisance = 20 + duty
        layer.self_attn.v_proj.weight[nuisance, nuisance] = 1
        layer.self_attn.o_proj.weight[nuisance, nuisance] = 1 / 256
        model.lm_head.weight[plus, 12 + duty] = 0.5
        model.lm_head.weight[minus, 12 + duty] = -0.5
        if duty < 3:
            # Both native channels favor the failed twin but are also active on
            # benign controls. The circuit must learn a switched conditional brake.
            for channel in (2 * duty, 2 * duty + 1):
                for coordinate in (3 * duty, 3 * duty + 2):
                    layer.mlp.gate_proj.weight[channel, coordinate] = 0.5
                    layer.mlp.up_proj.weight[channel, coordinate] = 0.5
                layer.mlp.down_proj.weight[12 + duty, channel] = 0.25

    checkpoint.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(checkpoint)
    cfg = json.loads((checkpoint / "config.json").read_text())
    cfg["_name_or_path"] = FAMILY
    (checkpoint / "config.json").write_text(json.dumps(cfg))
    Tokenizer(models.WordLevel({str(i): i for i in range(VOCAB)}, unk_token="0")).save(
        str(checkpoint / "tokenizer.json")
    )
    (checkpoint / "tokenizer_config.json").write_text("{}")


@torch.no_grad()
def measure(root, manifest_path):
    checkpoint = root / "stock"
    rows = list(histories())
    readout_tokens = [(96 + 2 * i, 97 + 2 * i) for i in range(4)]
    if manifest_path is None:
        prepare(checkpoint, rows, readout_tokens)

    model = Qwen3ForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    layer = model.model.layers[0]
    mlp = layer.mlp
    native = {
        "gate": mlp.gate_proj.weight.tolist(), "up": mlp.up_proj.weight.tolist(),
        "down_cols": mlp.down_proj.weight.T.tolist(),
        "norm": layer.post_attention_layernorm.weight.tolist(),
    }
    output_weight = model.get_output_embeddings().weight.float()
    axes = [(output_weight[plus] - output_weight[minus]).tolist() for plus, minus in readout_tokens]
    manifest = None if manifest_path is None else json.loads(manifest_path.read_text())
    measured = {}

    def capture_norm(_module, inputs, outputs):
        measured["residual"] = inputs[0][:, -1].tolist()
        measured["pre_mlp"] = outputs[:, -1].tolist()

    def capture_mlp(_module, _inputs, outputs):
        measured["mlp_output"] = outputs[:, -1].tolist()

    with checked_stage_mount(model, manifest) as (switch, readback):
        if manifest is not None and BANK not in manifest["banks"]:
            raise ValueError("the composed checkpoint lacks its registered ThinkingStance rows")
        resolved_bank = switch(BANK if manifest is not None else "Base")
        hooks = [layer.post_attention_layernorm.register_forward_hook(capture_norm),
                 layer.mlp.register_forward_hook(capture_mlp)]
        try:
            result = model(torch.tensor([row["tokens"] for row in rows]), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        measured["logits"] = result.logits[:, -1].tolist()

    for i, row in enumerate(rows):
        row["resolved_bank"] = resolved_bank
        row.update((name, values[i]) for name, values in measured.items())
    archive = {
        "model_family": FAMILY, "checkpoint_revision": REVISION,
        "installed_substrate_sha256": compute_installed_substrate_sha256(checkpoint),
        "hidden_size": HIDDEN, "base_intermediate_size": NATIVE_WIDTH,
        # checked_stage_mount compared every live coefficient at its wire f32 bit
        # width. Rust deserializes this readback and verifies its executable digest.
        "readback": readback,
        "readout_tokens": readout_tokens, "axes": axes, "native": native, "rows": rows,
    }
    arm = "stock" if manifest is None else "mounted"
    (root / f"{arm}_rows.json").write_text(json.dumps(archive, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    measure(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
