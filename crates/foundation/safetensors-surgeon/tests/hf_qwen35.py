"""Stock Hugging Face CPU forward oracle for the native Rust widener."""

import copy
import json
import math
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


# The synthetic checkpoint exposes orthogonal command inputs in residual coordinates
# 0..6 and reserves 7..9 for answers. Original attention, MLP and unembedding
# remain nontrivial on the rest of the residual. The Rust compiler only sees ports.
RAM_WRITE = ((0, 1, 2), (3, 4, 5))
RAM_READ = (6, 7)
RAM_HOLD = (8, 9)
RAM_ANSWER = (10, 11, 12)
RAM_WRITE_BACKGROUND = ((13, 14, 15), (16, 17, 18))


@torch.inference_mode()
def prepare_ram(folder, layer_types=None):
    torch.manual_seed(8721)
    layer_types = layer_types or ["linear_attention", "full_attention"]
    config = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=32,
        num_hidden_layers=len(layer_types), layer_types=layer_types,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, tie_word_embeddings=False,
        pad_token_id=30, eos_token_id=31,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    embed = model.get_input_embeddings().weight
    embed[:, :10].zero_()
    for a, row in enumerate(RAM_WRITE):
        for v, token in enumerate(row):
            embed[token].zero_()
            embed[token, a] = embed[token, 4 + v] = 1
    # Same logical inputs, independently varied residual energy at write time.
    for address, row in enumerate(RAM_WRITE_BACKGROUND):
        for value, token in enumerate(row):
            emb = embed[token]
            emb.copy_(embed[RAM_WRITE[address][value]])
            emb[15] = (1 + 2 * address + value) * 1.5
    embed[RAM_HOLD[0], 15] = 0.25
    embed[RAM_HOLD[1], 15] = 32
    for a, token in enumerate(RAM_READ):
        embed[token].zero_()
        embed[token, 2 + a] = embed[token, 15] = 1
    for block in model.model.layers:
        attn = block.linear_attn if hasattr(block, "linear_attn") else block.self_attn
        head_out = attn.out_proj if hasattr(attn, "out_proj") else attn.o_proj
        head_out.weight[:10].zero_()
        block.mlp.down_proj.weight[:10].zero_()
    lm_head = model.get_output_embeddings().weight
    lm_head[:, 7:10].zero_()
    for v, token in enumerate(RAM_ANSWER):
        lm_head[token].zero_()
        lm_head[token, 7 + v] = 4
    model.bfloat16().save_pretrained(folder / "base")


@torch.inference_mode()
def verify_ram(folder):
    base = reload(folder / "base", torch.bfloat16)
    patched = reload(folder / "ram", torch.bfloat16)
    holds = list(RAM_HOLD) * 500
    max_drift = 0.0
    max_leak = 0.0
    recoveries = 0
    group_start = base.config.linear_num_value_heads
    # Every class appears on both addresses. Identical reads after different
    # writes distinguish retrieved data from an instruction-specific answer.
    for first, sibling, replacement, table in ((0, 1, 2, RAM_WRITE), (1, 2, 0, RAM_WRITE),
            (2, 0, 1, RAM_WRITE), (0, 1, 2, RAM_WRITE_BACKGROUND)):
        writes = [table[0][first], table[1][sibling], table[0][replacement]]
        def tokens(seq):
            return torch.tensor([seq])
        first_write = patched(tokens(writes[:1]), use_cache=True).cache
        before = patched(tokens(writes), use_cache=True).cache
        stored = before.get_recurrent_state(0)[0, group_start].float().clone()
        assert first_write.get_recurrent_state(0)[0, group_start, 0, first] > 1
        for address, value in enumerate((replacement, sibling)):
            expected = torch.zeros_like(stored[address])
            expected[value] = expected[3] = stored[address, value]
            assert expected[value] > 0.3
            torch.testing.assert_close(stored[address], expected, rtol=0, atol=1e-4)
        if table == RAM_WRITE:
            torch.testing.assert_close(stored[0].norm(), stored[1].norm(), rtol=0, atol=1e-4)
        else:
            assert abs(stored[0].norm().item() - stored[1].norm().item()) > 0.2
        disarmed = tokens(writes + holds)
        # Exercise both stock kernels. A single warm token takes the recurrent path.
        if first == 0:
            cached = before
            for token in holds:
                cached = patched(tokens([token]), cache=cached, use_cache=True).cache
            live = cached.get_recurrent_state(0)[0, group_start].float()
            max_drift = max(max_drift, (stored - live).abs().max().item())
        result = patched(disarmed, use_cache=True)
        held = result.cache.get_recurrent_state(0)[0, group_start].float()
        drift = (stored - held).abs().max().item()
        leak = (result.logits.float() - base(disarmed, use_cache=False).logits.float()).abs().max().item()
        assert result.logits.float().std().item() > 0.01
        max_drift, max_leak = max(max_drift, drift), max(max_leak, leak)
        for address, value in enumerate((replacement, sibling)):
            prompt = tokens(writes + holds + [RAM_READ[address]])
            output = patched.generate(prompt, max_new_tokens=1, do_sample=False)
            assert output[0, -1].item() == RAM_ANSWER[value], (writes, address, value, output[0, -1])
            recoveries += 1
    assert max_drift < 1e-4 and max_leak < 1e-3, (max_drift, max_leak)
    print(f"bf16 stock generate recoveries={recoveries}/8 max_state_drift={max_drift:g} "
          f"after {len(holds)} holds, max_disarmed_logit_leak={max_leak:g}", flush=True)


@torch.inference_mode()
def prepare_pin(folder):
    prepare_ram(folder, ["linear_attention", "linear_attention", "full_attention"])
    base = folder / "base"
    model = reload(base, torch.bfloat16)
    embed = model.get_input_embeddings().weight
    # Keep unit residual input ports after the block's RMSNorm.
    embed[:, :6].zero_()
    commands = [(0, 2), (1,), (3,), (4,), (5,), (), (4,), (0,), (2,)]
    for tok, ports in enumerate(commands):
        embed[tok].zero_()
        for port in ports:
            embed[tok, port] = 1
        embed[tok, 15] = math.sqrt(embed.shape[1] - len(ports))
    model.save_pretrained(base)
    cfg = json.loads((base / "config.json").read_text())
    cfg["_name_or_path"] = "custom/qwen3.5"
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "tokenizer_config.json").write_text("{}")
    from tokenizers import Tokenizer, models
    pieces = ["open_both", "done_a", "done_b", "close", "read", "hold", "cancel", "open_a", "open_b"]
    pieces.extend(f"ordinary_{i}" for i in range(len(pieces), embed.shape[0]))
    Tokenizer(models.BPE({piece: i for i, piece in enumerate(pieces)}, [])).save(str(base / "tokenizer.json"))


@torch.inference_mode()
def verify_pin(folder):
    model = reload(folder / "pinned", torch.bfloat16)
    base = reload(folder / "base", torch.bfloat16)
    assert model.config.linear_num_key_heads == base.config.linear_num_key_heads + 2
    def run(sequence):
        return model(torch.tensor([sequence]), use_cache=True, output_hidden_states=True)
    # 0 sets both, 1/2 discharge one, 3 closes the statement, 4 reads and 5 holds.
    cases = [([4], [0, 0]), ([0, 4], [.125, -.25]),
             ([0, 1, 4], [0, -.25]), ([0, 2, 4], [.125, 0]),
             ([0, 3, 4], [0, 0]), ([0, 6, 4], [0, 0]),
             ([0, 1, 7, 4], [.125, -.25])]
    for commands, expected in cases:
        got = run(commands).hidden_states[1][0, -1, 8:10].float()
        torch.testing.assert_close(got, torch.tensor(expected, dtype=torch.float32), atol=.004, rtol=.01)
    group = base.config.linear_num_value_heads // base.config.linear_num_key_heads
    heads = [base.config.linear_num_value_heads + i * group for i in range(2)]
    def state(output):
        return output.cache.get_recurrent_state(0)[0, heads].float()
    active = state(run([0]))
    cleared = state(run([0, 3]))
    torch.testing.assert_close(active.norm(dim=(-1, -2)), cleared.norm(dim=(-1, -2)), atol=.008, rtol=.001)
    sequence = [0, 1] + [5] * 1000
    held = run(sequence)
    drift = (state(held) - state(run([0, 1]))).abs().max().item()
    leak = (held.logits.float() - base(torch.tensor([sequence]), use_cache=False).logits.float()).abs().max().item()
    assert drift < 1e-4 and leak < 1e-3, (drift, leak)
    got = run(sequence + [4]).hidden_states[1][0, -1, 8:10].float()
    torch.testing.assert_close(got, torch.tensor([0., -.25]), atol=.004, rtol=.01)
    # A small off-command K is normalized by the native kernel and can overwrite RAM.
    # Run the broken host directly to measure the failure excluded by export validation.
    model.get_input_embeddings().weight[5, 0] = 0.01
    contaminated = state(run([0] + [5] * 1000))
    contaminated_drift = (contaminated - active).abs().max().item()
    assert contaminated_drift > 0.1
    print(f"PinIntent 1000 holds: drift={drift:g} disarmed leak={leak:g} contaminated drift={contaminated_drift:g}", flush=True)


@torch.inference_mode()
def prepare_decimal(folder):
    import json
    ports = json.loads((folder / "ports.json").read_text())
    symbols = ports["symbols"]
    config = Qwen3_5TextConfig(vocab_size=len(symbols), hidden_size=ports.get("width", 256), intermediate_size=16,
        num_hidden_layers=ports.get("depth", 24), layer_types=(["linear_attention"]*3 + ["full_attention"])*(ports.get("depth", 24)//4),
        num_attention_heads=1, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=4,
        linear_value_head_dim=32, linear_conv_kernel_dim=4, tie_word_embeddings=False, rms_norm_eps=ports["epsilon"],
        eos_token_id=ports["stop"], pad_token_id=ports["stop"])
    model = Qwen3_5ForCausalLM(config).eval()
    if ports["depth"] == 24:
        model.save_pretrained(folder / "unprepared")
    # The synthetic base contributes a fixed stop preference. Only the four public
    # readout directions in its unembedding can override it. The full workspace
    # (including every arithmetic intermediate) is in the unembedding's kernel.
    for name, tensor in model.named_parameters():
        if name.endswith("linear_attn.norm.weight"):
            tensor.fill_(1)
        else:
            tensor.zero_()
    emb = model.get_input_embeddings().weight
    emb[:, 18] = ports["constant"]
    for token, symbol in enumerate(symbols):
        if symbol is not None:
            emb[token, symbol] = 1e-6
    out = model.get_output_embeddings().weight
    out[ports["stop"], 18] = 0.125/ports["constant"]
    for digit, tid in enumerate(ports["digits"]):
        out[tid,19] = 2*digit*1e6
        out[tid,20] = (1-digit*digit)*1e6
    out[ports["minus"],21] = out[ports["space"],22] = 1e6
    model.save_pretrained(folder / "base")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    vocab = {piece: i for i, piece in enumerate(ports["pieces"])}
    merges = [(" ", op) for op in "+-*/=" if " "+op in vocab]
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE(vocab, merges)),
        eos_token=ports["pieces"][ports["stop"]], additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    if ports["depth"] == 24:
        tok.save_pretrained(folder / "unprepared")
        model.to(torch.bfloat16).save_pretrained(folder / "bf16_source")
        tok.save_pretrained(folder / "bf16_source")
    tok.save_pretrained(folder / "base")


@torch.inference_mode()
def verify_decimal(folder):
    import json
    cases = json.loads((folder / "cases.json").read_text())
    base = reload(folder / "base", torch.float32)
    model = reload(folder / "alu", torch.float32)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder / "alu", local_files_only=True)
    for case in cases["valid"]:
        prompt = tokenizer(case["text"], add_special_tokens=False, return_tensors="pt").input_ids
        assert prompt[0].tolist() == case["prompt"]
        out = model.generate(prompt, max_new_tokens=len(case["answer"])+1, do_sample=False)
        got = out[0, prompt.shape[-1]:].tolist()
        expected = case["answer"]+[model.config.eos_token_id]
        assert got == expected, (case["text"], got, expected)
    leak = 0.0
    for seq in cases["disarmed"]:
        prompt=torch.tensor([seq])
        diff=(model(prompt).logits-base(prompt).logits).abs().max().item()
        leak=max(leak,diff)
    for seq in cases.get("wrong_prefixes", []):
        prompt = torch.tensor([seq])
        diff=(model(prompt).logits[:,-1]-base(prompt).logits[:,-1]).abs().max().item()
        leak=max(leak,diff)
    assert leak<1e-3, leak
    if "carry" in cases:
        proof=cases["carry"]
        for step in proof["steps"]:
            cache = model(torch.tensor([step["prefix"]]), use_cache=True).cache
            state = cache.get_recurrent_state(proof["layer"])[0, 1, 0]
            if proof.get("ballast"):
                assert abs(state[4].item() - torch.nn.functional.silu(torch.tensor(1.0)).item()) < 1e-5
                assert torch.sum(state.square()).item() == state[4].square().item()
            base_lane = 2 * step["parity"]
            value = (state[base_lane] - state[base_lane + 1]).item() * proof["sum_gain"]
            assert abs(round(value) - value) < 0.025 and round(value) % 99 == step["remainder"], (value, step)
        wrong = model(torch.tensor([proof["wrong"]]), use_cache=True)
        assert wrong.logits[0,-1].argmax().item() == base.config.eos_token_id
        assert wrong.cache.get_recurrent_state(proof["invalid_layer"])[0, 1, 0, 0].item() > 0.65
        # A fresh expression clears both reused native registers in the same KV.
        prompt = torch.tensor([proof["reset"]])
        expected = proof["reset_output"] + [model.config.eos_token_id]
        output = model.generate(prompt, max_new_tokens=len(expected), do_sample=False)
        assert output[0, prompt.shape[1]:].tolist() == expected
    # Precision diagnostics are independent of the FP32 backend's export gate.
    # Check stock lower-precision generation directly, including disarmed logits.
    import os
    if diagnostic := os.environ.get("PORTIA_DECIMAL_DIAGNOSTIC_DIR"):
        dtype = torch.bfloat16
        low_base = reload(folder / "base", dtype)
        low_model = reload(folder / "alu", dtype)
        samples = []
        for case in cases["valid"]:
            prompt = tokenizer(case["text"], add_special_tokens=False, return_tensors="pt").input_ids
            output = low_model.generate(prompt, max_new_tokens=len(case["answer"]) + 1, do_sample=False)
            got = output[0, prompt.shape[-1]:].tolist()
            expected = case["answer"] + [low_model.config.eos_token_id]
            samples.append(dict(text=case["text"], expected=expected, observed=got, matches=expected == got))
        leaks = [(low_model(torch.tensor([s])).logits - low_base(torch.tensor([s])).logits).abs().max().item()
                 for s in cases["disarmed"]]
        kind = "division" if "carry" in cases else "integer"
        report = dict(dtype="bfloat16", model="synthetic-stock-Qwen3_5ForCausalLM",
                      device="cpu", fp32_exact_count=len(cases["valid"]), fp32_disarmed_leak=leak,
                      bf16_exact_count=sum(s["matches"] for s in samples), cases=samples,
                      bf16_disarmed_leak=max(leaks))
        root = Path(diagnostic)
        root.mkdir(parents=True, exist_ok=True)
        (root / (kind + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(f"{kind} BF16 exact {report['bf16_exact_count']}/{len(samples)}; disarmed leak={max(leaks):g}", flush=True)
    print(f"stock generate {len(cases['valid'])} integer emissions and terminal EOS match ReferenceTensorVm; disarmed leak={leak:g}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action, path = sys.argv[1:]
    if action == "prepare":
        prepare(Path(path))
    elif action == "verify":
        for test_dtype in DTYPES:
            verify(Path(path), test_dtype)
    elif action == "prepare_pin":
        prepare_pin(Path(path))
    elif action == "verify_pin":
        verify_pin(Path(path))
    elif action == "prepare_ram":
        prepare_ram(Path(path))
    elif action == "verify_ram":
        verify_ram(Path(path))
    elif action == "prepare_decimal":
        prepare_decimal(Path(path))
    elif action == "verify_decimal":
        verify_decimal(Path(path))
    else:
        raise ValueError(action)
