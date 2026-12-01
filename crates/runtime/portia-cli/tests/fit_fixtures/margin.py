"""A tiny deterministic homogeneous-margin receiver with a stock Qwen3.5 forward."""
import json
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "foundation/safetensors-surgeon/tests"))
from hf_dark_pin import prepare_pin

@torch.no_grad()
def prepare(root):
    prepare_pin(root, transported=True)
    stock = root / "base"
    model = Qwen3_5ForCausalLM.from_pretrained(stock, local_files_only=True, dtype=torch.bfloat16)
    # All phases preserve the word residual, so the local readout and gold final
    # logit competition are observable independently at their stock modules.
    for block in model.model.layers:
        block.mlp.down_proj.weight.zero_()
        if hasattr(block, "self_attn"):
            block.self_attn.o_proj.weight.zero_()
        else:
            block.linear_attn.out_proj.weight.zero_()
    word = model.get_input_embeddings().weight
    word[:, :2].zero_()
    for i in range(12):
        row = word[28 + i]
        row.zero_()
        # Two fit/guard variants carry opposite ballast on a separate axis.
        row[2] = 0.03125 if i % 2 == 0 else -0.03125
        row[3 if (i // 2) % 3 != 2 else 4] = 0.03125
        row[5 if i < 6 else 6] = 0.03125 if i % 6 in [0, 1, 4] else -0.03125
    word[40].zero_()
    word[41].zero_()
    word[40, 2] = 0.0625
    word[41, 2] = -0.0625
    model.save_pretrained(stock)
    config = json.loads((stock / "config.json").read_bytes())
    config["_name_or_path"] = "custom/qwen3.5"
    (stock / "config.json").write_text(json.dumps(config))
    (root / "target.json").write_text(json.dumps((word[40].float()-word[41].float()).tolist()))

if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
