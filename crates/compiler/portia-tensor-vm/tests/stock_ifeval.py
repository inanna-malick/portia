"""Native CPU oracle. Generation uses the stock HF checkpoint with no processors or model hooks."""
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

torch.set_num_threads(1)
root = Path(sys.argv[2])
abi = json.loads((root / "abi.json").read_text())
base = root / "base"
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
readout = 1 + abi["num_classes"] + 2 * abi["state_wires"]


@torch.inference_mode()
def prepare():
    h = abi["width"]
    cfg = Qwen3_5TextConfig(
        vocab_size=len(abi["classes"]), hidden_size=h, intermediate_size=16, num_hidden_layers=abi["linear_layers"] + 1,
        layer_types=["linear_attention"] * abi["linear_layers"] + ["full_attention"], head_dim=16,
        num_attention_heads=2, num_key_value_heads=1, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        max_position_embeddings=abi["horizon"], tie_word_embeddings=False, pad_token_id=0, eos_token_id=tok.token_to_id("<|im_end|>"),
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    for param in model.parameters():
        param.zero_()
    for block in model.model.layers:
        if hasattr(block, "linear_attn"):
            block.linear_attn.norm.weight.fill_(1.)
    embed = model.get_input_embeddings().weight
    lm = model.get_output_embeddings().weight
    for t, c in enumerate(abi["classes"]):
        embed[t, 0] = abi["ports"]["ballast"]
        embed[t, 1 + c] = abi["ports"]["unit"]
        for bit in range(abi["readouts"]):
            lm[t, readout + bit] = -256 if abi["token_mask"][t] & (1 << bit) else 0
    for i, t in enumerate(abi["rescue_tokens"]):
        lm[t, readout + abi["readouts"] + i] = 4096
    for i, t in enumerate(abi["ranking"]):
        lm[t, 0] = (len(abi["ranking"]) - i) / (h**.5)
    model.save_pretrained(base)


@torch.inference_mode()
def verify():
    def load(path):
        model, diag = Qwen3_5ForCausalLM.from_pretrained(path, local_files_only=True, attn_implementation="eager", output_loading_info=True)
        assert not any(diag.values()), diag
        return model.eval()
    raw, patched = load(base), load(root / "wide")
    for case in json.loads((root / "cases.json").read_text()):
        ids = tok.encode(case["text"], add_special_tokens=False).ids
        assert ids == case["ids"], (case["text"], ids, case["ids"])
        x = torch.tensor([ids])
        base_logits = raw(x, use_cache=False).logits[0, -1]
        actual = patched(x, use_cache=False).logits[0, -1]
        allowed = torch.tensor(case["allowed"])
        for t in range(len(allowed)):
            if t == case["forced"]:
                assert actual[t] > base_logits.max() + 4., (case["text"], t, actual[t])
            elif allowed[t]:
                assert abs(actual[t] - base_logits[t]) < .03, (case["text"], t, actual[t], base_logits[t])
            else:
                assert actual[t] < base_logits[t] - 4., (case["text"], t, actual[t], base_logits[t])
        expected = case["expected"]
        if case["forced"] is None:
            assert expected[0] == base_logits.masked_fill(~allowed, -torch.inf).argmax().item()
        for use_cache in (True, False):
            generated = patched.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=case["budget"], use_cache=use_cache)[0, x.shape[1]:].tolist()
            assert generated == expected, (use_cache, case["text"], generated, expected)


if sys.argv[1] == "prepare":
    prepare()
elif sys.argv[1] == "verify":
    verify()
else:
    raise ValueError(sys.argv[1])
