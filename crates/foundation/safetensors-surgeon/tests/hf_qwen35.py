"""Stock Hugging Face CPU forward oracle for the native Rust widener."""

import copy
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

DTYPES = (torch.float32, torch.float16, torch.bfloat16)
PROMPT = torch.tensor([[2, 11, 7, 21, 65, 4, 13, 88]])


def prepare(folder):
    torch.manual_seed(3529)
    config = Qwen3_5TextConfig(
        vocab_size=192,
        hidden_size=128,
        # Match the 128 -> 256 inner dimensions of both attention output projections.
        # Other GEMM tilings can round zero-extended FP32 dot products differently.
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=True,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    for dtype in DTYPES:
        copy.deepcopy(model).to(dtype).save_pretrained(folder / str(dtype) / "base")


def reload(folder, dtype):
    model, diagnostics = Qwen3_5ForCausalLM.from_pretrained(
        folder,
        dtype=dtype,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(diagnostics.values()), diagnostics
    assert model.device.type == "cpu" and model.dtype == dtype
    return model.eval()


def check_cache(cache, config, length):
    assert cache.get_seq_length(1) == length
    conv = cache.get_conv_state(0)
    recurrent = cache.get_recurrent_state(0)
    qk = config.linear_num_key_heads * config.linear_key_head_dim
    value = config.linear_num_value_heads * config.linear_value_head_dim
    assert conv.shape == (1, 2 * qk + value, config.linear_conv_kernel_dim)
    assert recurrent.shape == (
        1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim
    )
    keys = cache.layers[1].keys
    values = cache.layers[1].values
    assert keys.shape == values.shape == (1, config.num_key_value_heads, length, config.head_dim)
    assert all(torch.count_nonzero(t) > 0 for t in (conv, recurrent, keys, values))


@torch.inference_mode()
def verify(folder, dtype):
    root = folder / str(dtype)
    base = reload(root / "base", dtype)
    wide = reload(root / "wide", dtype)
    for config, factor in [(base.config, 1), (wide.config, 2)]:
        assert config.layer_types == ["linear_attention", "full_attention"]
        assert config.linear_num_key_heads == config.num_key_value_heads == 2 * factor
        assert config.linear_num_value_heads == config.num_attention_heads == 4 * factor
        assert config.intermediate_size == 128 * factor

    prefill = base(PROMPT, use_cache=False).logits
    widened_prefill = wide(PROMPT, use_cache=False).logits
    assert prefill.shape == widened_prefill.shape == (1, PROMPT.shape[1], base.config.vocab_size)
    diff = (prefill.float() - widened_prefill.float()).abs().max().item()
    assert diff == 0.0, f"{dtype} uncached prefill max_abs_logit_diff={diff}"

    base_ids, wide_ids = PROMPT, PROMPT
    base_cache, wide_cache = None, None
    for step in range(5):
        a = base(base_ids, cache=base_cache, use_cache=True)
        b = wide(wide_ids, cache=wide_cache, use_cache=True)
        assert a.logits.shape == b.logits.shape == (1, base_ids.shape[1], base.config.vocab_size)
        assert a.logits.float().std().item() > 0.01
        diff = (a.logits.float() - b.logits.float()).abs().max().item()
        assert diff == 0.0, f"{dtype} step {step} max_abs_logit_diff={diff}"
        if step == 1:
            # The warm token must depend on the prompt carried in its cache.
            cold_logits = base(base_ids, use_cache=False).logits
            assert not torch.equal(a.logits, cold_logits)
        base_ids = a.logits[:, -1:].argmax(dim=-1)
        wide_ids = b.logits[:, -1:].argmax(dim=-1)
        assert torch.equal(base_ids, wide_ids)
        base_cache, wide_cache = a.cache, b.cache
        check_cache(base_cache, base.config, PROMPT.shape[1] + step)
        check_cache(wide_cache, wide.config, PROMPT.shape[1] + step)

    print(f"{dtype} prefill and 4 cached greedy steps: max_abs_logit_diff=0.0", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action, path = sys.argv[1:]
    if action == "prepare":
        prepare(Path(path))
    elif action == "verify":
        for test_dtype in DTYPES:
            verify(Path(path), test_dtype)
    else:
        raise ValueError(action)
