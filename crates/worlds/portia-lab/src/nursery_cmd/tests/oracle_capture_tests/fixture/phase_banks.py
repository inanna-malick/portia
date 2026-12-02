"""Make two distinguishable phase banks on a dense, tied, hybrid CPU checkpoint."""
import json
from pathlib import Path
import sys

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from tests.hf_release.sql_tokenizer import write_sql_tokenizer


def write_fixture(checkpoint, manifest):
    tokenizer, _ = write_sql_tokenizer(checkpoint)
    torch.manual_seed(354)
    config = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        layer_types=["full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen3_5ForCausalLM(config).to(torch.bfloat16).eval()
    words = model.get_input_embeddings().weight
    assert words.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    def token(text):
        token_id, = tokenizer.encode(text, add_special_tokens=False)
        return token_id

    banks, expected = {}, {}
    with torch.no_grad():
        words[token(";"), 0] = 1.
        for axis, label, name in [(3, "A", "ThinkingStance"), (4, "B", "ModePayload:Read")]:
            words[token(label), axis] = 2.
            reader = [float(index == 0) for index in range(config.hidden_size)]
            writer = [[float(index == axis)] for index in range(config.hidden_size)]
            banks[name] = {"0": [{"slot_lo": 64, "slot_hi": 65, "w_gate": [reader],
                                  "w_up": [reader], "w_down": writer}]}
            expected[name] = token(label)
    model.save_pretrained(checkpoint)
    manifest.write_text(json.dumps({
        "model_id": "Qwen/Qwen3.5-0.8B", "base_intermediate_size": 64, "widened_slots": 1,
        "banks": banks, "permanent_static": {}, "mode_grammars": {},
    }))
    print(json.dumps(expected))


if __name__ == "__main__":
    write_fixture(Path(sys.argv[1]), Path(sys.argv[2]))
