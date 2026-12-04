"""Stock CPU Qwen3.5 oracle for installed private Householder registers."""

import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, models
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig


def prepare_pin(
    root,
    transported=False,
    *,
    linear_null=False,
    leaky_reader=False,
    spectral=False,
    shutter=False,
    teardown=False,
):
    torch.manual_seed(8721)
    config = Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=3 if teardown else 2,
        layer_types=["linear_attention", "full_attention", "linear_attention"] if teardown
        else ["full_attention", "linear_attention"] if transported
        else ["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
        pad_token_id=None,
        eos_token_id=95,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    embed = model.get_input_embeddings().weight
    # A dense common mean is the explicit precondition of this direct positive
    # rail. Every lexical coordinate and every backbone writer stays populated.
    # A second seed pairs two ordinary rows antipodally as a refusal control.
    layer = 2 if teardown else (1 if transported else 0)
    if transported:
        # Finite but weak rows in two residual directions model an observable,
        # low-energy subspace. The fixture declares their conditioning.
        embed[:, :2].mul_(1e-8 if shutter else 1e-5)
        for block in model.model.layers:
            attn = (
                block.linear_attn.out_proj
                if hasattr(block, "linear_attn")
                else block.self_attn.o_proj
            )
            attn.weight[:2].mul_(1e-5)
            block.mlp.down_proj.weight[:2].mul_(1e-5)
            for name, module in block.named_modules():
                if (
                    not leaky_reader
                    and isinstance(module, torch.nn.Linear)
                    and module.in_features == 32
                    and (
                        name.endswith(
                            (
                                "gate_proj",
                                "up_proj",
                                "q_proj",
                                "k_proj",
                                "v_proj",
                                "in_proj_qkv",
                                "in_proj_a",
                                "in_proj_b",
                                "in_proj_z",
                            )
                        )
                    )
                ):
                    module.weight[:, :2].mul_(1e-5)

        if spectral:
            # Rotate a low-amplitude, anisotropic two-dimensional word band.
            a, b = embed[:, 0].clone(), embed[:, 1].clone() * 0.25
            embed[:, 0].copy_(0.6 * a - 0.8 * b)
            embed[:, 1].copy_(0.8 * a + 0.6 * b)
        if linear_null:
            # Equal nonzero tied-word columns admit an exact opposite-direction
            # linear null; the nonlinear full-vocabulary guard remains mandatory.
            embed[:, 1].copy_(embed[:, 0])
        u = torch.zeros(32) if linear_null else torch.ones(32) * 1e-8
        u[0] = 1.0
        u[1] = -1.0
        u /= u.norm()
        frame = {
            "rail": u.tolist(),
            "wires": [],
            "claim": "exact_linear_null" if linear_null else "checked_low_leakage",
        }
        if not spectral:
            (root / "frame.json").write_text(json.dumps(frame))
    else:
        embed.add_(0.025 * torch.randn(1, 32))
    model.model.layers[layer].linear_attn.norm.weight.copy_(
        torch.linspace(0.85, 1.55, 8)
    )
    model.model.layers[layer].input_layernorm.weight.copy_(
        torch.linspace(-0.15, 0.25, 32)
    )
    model.bfloat16()
    assert torch.linalg.matrix_rank(embed.double()) == config.hidden_size - int(
        linear_null
    )
    assert model.get_output_embeddings().weight.data_ptr() == embed.data_ptr()
    base = root / "base"
    model.save_pretrained(base)
    cfg = json.loads((base / "config.json").read_text())
    cfg["_name_or_path"] = "custom/qwen3.5"
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "tokenizer_config.json").write_text("{}")
    names = [
        "open_both",
        "done_a",
        "done_b",
        "close",
        "read",
        "hold",
        "cancel",
        "open_a",
        "open_b",
        "read_b",
    ]
    names += [f"ordinary_{i}" for i in range(len(names), config.vocab_size)]
    if shutter:
        names[15:21] = ["<|im_start|>", "user", "<think>", "carry", "scratch", "</sql>"]
        names[54:64] = ["\n", "<tool_response>", "</tool_response>", "<|im_end|>", "status", "</to_user>", "unavailable", "RETURN empty", "Summary: ", "</result>"]
        # A sampled Result label straddles its route prefill; Hold can emit
        # either the fused closing tag or two distinct tokens with identical bytes.
        names[64:73] = ["assistant", "</think>", "[MODE:", " Hold]", " Result]\n",
                        "<to_user>", "<result>", "</to_", "user>"]
        names[73:75] = ["Plan:", " Summary."]
    tok = Tokenizer(models.BPE({s: i for i, s in enumerate(names)}, []))
    if shutter:
        from tokenizers import AddedToken, decoders
        tok.decoder = decoders.Fuse()
        tok.add_special_tokens([AddedToken(s, normalized=False, special=True) for s in
                                ("<|im_start|>", "<|im_end|>")])
        tok.add_tokens([AddedToken(s, normalized=False) for s in
                        ["user", "<think>", *names[54:57], *names[58:75]]])
    tok.save(str(base / "tokenizer.json"))
    directions = [
        (embed[a].float() - embed[b].float()).tolist() for a, b in [(10, 11), (12, 13)]
    ]
    (root / "readout.json").write_text(json.dumps(directions))
    if transported:
        return
    import shutil

    refusal = root / "antipodal"
    shutil.copytree(base, refusal)
    embed[17].copy_(-embed[16])
    model.save_pretrained(refusal)
    shutil.copyfile(base / "config.json", refusal / "config.json")


def load(path, dtype):
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert all(not v for v in info.values()), info
    model.eval()
    assert (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )
    return model


def verify_pin(root):
    base = load(root / "base", torch.bfloat16)
    live = load(root / "pinned", torch.bfloat16)
    fp = load(root / "pinned", torch.float32)
    from safetensors import safe_open

    with safe_open(root / "pinned/model.safetensors", framework="pt") as st:
        assert "lm_head.weight" not in st.keys()
    assert torch.equal(
        base.get_input_embeddings().weight, live.get_input_embeddings().weight
    )
    layer = base.config.layer_types.index("linear_attention")
    kbase = base.config.linear_num_value_heads
    group = kbase // base.config.linear_num_key_heads
    heads = [kbase, kbase + group]

    def state(output):
        # Never compare aliases of a cache that stock decode mutates in place.
        return (
            output.cache.get_recurrent_state(layer)[:, heads, 0, :]
            .detach()
            .float()
            .clone()
        )

    def forward(model, ids, cache=None):
        return model(torch.tensor([ids]), cache=cache, use_cache=True)

    start = time.perf_counter()
    holds = [5, 18, 32, 57, 73] * 200
    # Fresh BF16 real checkpoint, tied final logits at *every* disarmed position.
    physical = layer > 0
    both = [7, 8] if physical else [0]
    disarmed = both + [1, 7, 2] + holds
    actual = forward(live, disarmed).logits.float()
    reference = forward(base, disarmed).logits.float()
    disarmed_max = (actual - reference).abs().max().item()
    assert disarmed_max <= 1e-3, disarmed_max
    assert actual.std().item() > 0.01
    # Unequal per-channel gains, changing token energies, and crossed writes.
    opened = state(forward(fp, both))[0]
    closed = state(forward(fp, both + [3]))[0]
    assert torch.all(opened[:, 0] > 6) and torch.all(closed[:, 1] > 6), (opened, closed)
    assert torch.all(opened[:, 0] > opened[:, 1] + 5) and torch.all(
        closed[:, 1] > closed[:, 0] + 5
    )
    # Both symbols have the same signed class norm, with nonzero ballast.
    assert torch.equal(opened[:, :2], opened[:, 2:4]) and torch.equal(
        closed[:, :2], closed[:, 2:4]
    )
    # The +/- sign permutes the same duplex code; measured command amplitude
    # varies by at most the fitter's 5% BF16 latch tolerance.
    amplitudes = torch.cat((opened.norm(dim=-1), closed.norm(dim=-1)))
    code_error = (amplitudes / (2.0**0.5 * 16.0) - 1.0).abs().max().item()
    assert code_error < 0.051, code_error
    # Batch the two histories at each stock step. Each cache lane still receives
    # 1,000 individual one-token updates and an independent overwrite.
    prefixes = [both + [1], both + [2]]
    paired = fp(torch.tensor([both, both]), use_cache=True)
    paired_before = state(paired)
    initial = fp(torch.tensor([[1], [2]]), cache=paired.cache, use_cache=True)
    expected = state(initial)
    sibling = [
        (expected[i, 1 - i] - paired_before[i, 1 - i]).abs().max().item()
        for i in range(2)
    ]
    current = initial
    for token in holds:
        current = fp(torch.full((2, 1), token), cache=current.cache, use_cache=True)
    chunk_prefix = fp(torch.tensor(prefixes), use_cache=True)
    chunk_expected = state(chunk_prefix)
    chunked = fp(torch.tensor([holds, holds]), cache=chunk_prefix.cache, use_cache=True)
    relative = [
        ((state(out) - reference_state).norm(dim=-1) / reference_state.norm(dim=-1))
        .max()
        .item()
        for out, reference_state in [(current, expected), (chunked, chunk_expected)]
    ]
    assert max(relative) <= 1e-6 and max(sibling) <= 1e-6, (relative, sibling)
    # Group equally long histories without padding, so ordinary stock generate
    # sees the identical tokens and recurrent state as each standalone call.
    groups = {}
    for ops, targets in [
        ([], (10, 12)),
        ([1], (11, 12)),
        ([2], (10, 13)),
        ([3], (11, 13)),
        ([3, 7], (10, 13)),
        ([3 if physical else 6, 8], (11, 12)),
    ]:
        for read, target in zip([4, 9], targets):
            seq = both + ops + holds + [read]
            groups.setdefault(len(seq), []).append((seq, target))
    recoveries = 0
    for cases in groups.values():
        sequences, targets = zip(*cases)
        tokens = torch.tensor(sequences)
        out = live.generate(
            tokens,
            attention_mask=torch.ones_like(tokens),
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=95,
        )
        assert out[:, -1].tolist() == list(targets), (targets, out[:, -1].tolist())
        recoveries += len(cases)
    print(
        json.dumps(
            {
                "raw_code_norm_relative_error": code_error,
                "native_fp32_active_relative_drift": max(relative),
                "native_fp32_sibling_max_abs": max(sibling),
                "bf16_all_vocab_disarmed": disarmed_max,
                "stock_generate_recoveries": recoveries,
                "effective_vocab": base.config.vocab_size,
                "hold_tokens": len(holds),
                "forward_seconds": time.perf_counter() - start,
            }
        ),
        flush=True,
    )


def propose(root):
    from mech_interp.circuit_gpu_fitter.rail_capture.frame import propose_frame

    propose_frame(
        root / "spectral_request.json",
        root / "proposal.json",
        root / "base",
        device="cpu",
    )


def teardown_capture(root, producer, output):
    from mech_interp.circuit_gpu_fitter.rail_capture import capture_rail
    capture_rail(root / "request.json", root / output, baseline=root / "base",
                 producer=root / producer, device="cpu")
    from safetensors.torch import load_file
    witness = json.loads((root / output).read_text())
    raw = load_file(root / witness["capture_file"])
    drift = (raw["producer_guard_logits"].float() - raw["base_guard_logits"].float()).abs()
    print(json.dumps({"checkpoint": producer, "stock_max_logit_drift": drift.max().item(),
                      "output_cells": drift.numel()}))


def measure_teardown(root):
    axis = torch.tensor(json.loads((root / "frame.json").read_text())["rail"])
    # Full-vocabulary final logits are checked by the normal Rust verifier.
    # Independently measure the actual residual before/after the terminal native
    # operation; the checkpoint sees both cold and warm prefixes.
    rows = []
    for history in ([], [18, 21]):
        ids = torch.tensor([history + [i] for i in range(96)])
        records = []
        for name in ("base", "producer", "corrected"):
            model = load(root / name, torch.bfloat16)
            points = {}
            def observe(name):
                def record(module, inputs):
                    points[name] = inputs[0][:, -1].float().clone()
                return record
            layers = model.model.layers
            hooks = [layers[1].input_layernorm.register_forward_pre_hook(observe("consumer")),
                     layers[2].input_layernorm.register_forward_pre_hook(observe("exit")),
                     layers[2].post_attention_layernorm.register_forward_pre_hook(observe("after_exit"))]
            model(ids, use_cache=False)
            for hook in hooks:
                hook.remove()
            records.append(points)
        baseline, on, off = records
        for field in ("consumer", "exit"):
            torch.testing.assert_close(on[field], off[field], rtol=0, atol=0)
        at_consumer = (on["consumer"] - baseline["consumer"]) @ axis
        emitted = (off["after_exit"] - on["after_exit"]) @ axis
        before = (on["after_exit"] - baseline["after_exit"]) @ axis
        after = (off["after_exit"] - baseline["after_exit"]) @ axis
        assert at_consumer.min() > 0 and emitted.max() < 0
        assert after.abs().mean() < .5 * before.abs().mean(), (before, after)
        rows.append(dict(consumer_min=at_consumer.min().item(), emitted_max=emitted.max().item(),
                         before_mean_abs=before.abs().mean().item(), after_mean_abs=after.abs().mean().item()))
    print(json.dumps({"reference_teardown": rows}))


def capture_shutter(root):
    from mech_interp.circuit_gpu_fitter.rail_capture import capture_rail

    capture_rail(
        root / "phase-request.json",
        root / "phase-observed.json",
        baseline=root / "producer",
        producer=root / "active",
        device="cpu",
    )


def capture_rail(root):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from mech_interp.circuit_gpu_fitter.rail_capture import capture_rail as capture

    capture(
        root / "request.json",
        root / "consumer.json",
        baseline=root / "base",
        producer=root / "producer",
        device="cpu",
    )
    witness = json.loads((root / "consumer.json").read_text())
    file = root / witness["capture_file"]
    with safe_open(file, framework="pt") as archive:
        meta = archive.metadata()
    tensors = load_file(file)
    consumer = tensors["consumer"]
    plain = tensors["base_guard_logits"]
    altered = tensors["producer_guard_logits"]
    for name, indices in [
        ("short", [0, 1]),
        ("duplicate", [0] * len(plain)),
        ("reversed", range(len(plain) - 1, -1, -1)),
    ]:
        save_file(
            {
                **tensors,
                "base_guard_logits": plain[list(indices)],
                "producer_guard_logits": altered[list(indices)],
            },
            root / (name + ".safetensors"),
            metadata=meta,
        )
    save_file(
        {**tensors, "consumer": consumer.flip(1)},
        root / "reverse_inputs.safetensors",
        metadata=meta,
    )
    print(
        json.dumps(
            {
                "producer_all_vocab_max_logit": (plain.float() - altered.float())
                .abs()
                .amax()
                .item()
            }
        )
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        # The CLI integration fixture shares this stock source; Rust still owns
        # producer installation, sidecar binding and final checkpoint export.
        import importlib.util

        shpath = Path(__file__).with_name("shutter.py")
        shspec = importlib.util.spec_from_file_location("shutter_fixture", shpath)
        sh = importlib.util.module_from_spec(shspec)
        shspec.loader.exec_module(sh)
        actions = {
            "prepare_pin": prepare_pin,
            "prepare_intrinsic": sh.prepare,
            "verify_confounded": sh.verify_confounded,
            "capture_intrinsic": lambda root: sh.capture(
                root, root / "producer", "base"
            ),
            "fit_intrinsic": sh.fit_check,
            "prepare_rail": lambda root: prepare_pin(root, True),
            "prepare_rail_exact": lambda root: prepare_pin(
                root, True, linear_null=True
            ),
            "prepare_rail_leaky": lambda root: prepare_pin(
                root, True, leaky_reader=True
            ),
            "capture_rail": capture_rail,
            "prepare_teardown": lambda root: prepare_pin(root, True, teardown=True),
            "capture_exit": lambda root: teardown_capture(root, "producer", "exit.json"),
            "capture_corrected": lambda root: teardown_capture(root, "corrected", "interior.json"),
            "measure_teardown": measure_teardown,
            "capture_shutter": capture_shutter,
            "capture_overlay": sh.capture_overlay,
            "verify_pin": verify_pin,
            "propose": propose,
            "prepare_rail_spectral": lambda root: prepare_pin(
                root, True, spectral=True
            ),
        }
        if sys.argv[1] == "resident":
            from contextlib import redirect_stdout
            from mech_interp.circuit_gpu_fitter.stage_forward.shutter import run

            actions["replay_shutter"] = run
            for message in sys.stdin:
                action, paths = json.loads(message)
                with redirect_stdout(sys.stderr):
                    actions[action](*(Path(p) for p in paths))
                print("ok", flush=True)
        else:
            actions[sys.argv[1]](Path(sys.argv[2]))
