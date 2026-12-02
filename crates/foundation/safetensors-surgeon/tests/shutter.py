"""A stock two-layer fixture with independently identifiable phase and obligation signs."""

import importlib.util
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

EVENTS = ("latch", "read", "discharge", "idle", "close", "idle_close")
SIGN = {
    "latch": (1, 1, -1),
    "read": (-1, 0, 1),
    "discharge": (1, -1, -1),
    "idle": (-1, 0, -1),
    "close": (1, -1, -1),
    "idle_close": (-1, 0, -1),
}
AMPLITUDE = 1e-5


def calibration_token(slot, fold, event):
    return 26 + 12 * fold + (0 if event >= 4 else 6 * slot) + event


def facts(slot):
    records = []
    for fold in range(2):
        for i, name in enumerate(EVENTS):
            owner = "common" if i >= 4 else str(slot)
            records.append(
                {
                    "world": f"{owner}.fold{fold}.pair{i // 2}",
                    "fit": not fold,
                    "positive": i not in (3, 5),
                    "event": name,
                    "tokens": [21 + fold, calibration_token(slot, fold, i)],
                    "twin": 3 * fold + i // 2,
                }
            )
    return records


def prepare(root, *, bounded_nuisance=True):
    # The producer is subsequently exported by the Rust surgeon. At this point
    # the original tied table is the only source of intrinsic phase variation.
    root.mkdir(exist_ok=True, parents=True)
    helper = Path(__file__).with_name("hf_dark_pin.py")
    spec = importlib.util.spec_from_file_location("hf_dark_pin", helper)
    ports = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ports)
    ports.prepare_pin(root, True, shutter=True)
    from transformers import Qwen3_5ForCausalLM

    path = root / "base"
    model = Qwen3_5ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    emb = model.get_input_embeddings().weight
    # Equal-energy ballast and a weak but nonzero ordinary writer make the
    # stock normalization measurable without turning this into a lookup table.
    scale = 0.012
    rows = emb.clone()
    rows[:, 2:10] *= 1e-3
    lexical_noise = rows.clone()
    noise = torch.nn.functional.normalize(rows[:, 12:], dim=1)
    v = torch.tensor([2**-0.5, 2**-0.5])

    def row(token, states, intrinsic, calibrating):
        row = rows[token]
        row[:2] = lexical_noise[token, :2] + v * (AMPLITUDE * intrinsic)
        for slot, (w, l, r) in enumerate(states):
            if slot == 0:
                # Operational examples are classified after the real bank adds
                # the phase signal. Source examples carry it in distinct words.
                phase = intrinsic if calibrating else 1
                w -= 2 * phase
                r -= 2 * phase
                # The clear-only phase admits just the structural cursors.
                if not calibrating and token in (15, 60):
                    w = -0.32
            row[2 + 3 * slot : 5 + 3 * slot] = (
                scale * torch.tensor([w, l, r])
                + lexical_noise[token, 2 + 3 * slot : 5 + 3 * slot]
            )
            row[8 + slot] = (
                scale * (1 if states[slot] != (-1, 0, -1) else -1)
                + lexical_noise[token, 8 + slot]
            )
        if calibrating and bounded_nuisance:
            row[10:12] = 0.1 * lexical_noise[token, 10:12]
        remaining = 0.115**2 - row[:12].square().sum()
        assert remaining > 0
        if calibrating and bounded_nuisance:
            # Hold the ballast direction nearly fixed across semantic contrasts.
            # Each token keeps its own ordinary residual components and prefix;
            # the signed readout must continue to point the same way on new words.
            ballast = 0.1 * noise[token]
            ballast[0] += 1
            row[12:] = remaining.sqrt() * torch.nn.functional.normalize(ballast, dim=0)
        else:
            row[12:] = remaining.sqrt() * noise[token]

    for t in range(len(rows)):
        names = (
            {7: "latch", 1: "discharge", 4: "read", 3: "close", 15:"close", 60:"close"},
            {8: "latch", 2: "discharge", 9: "read", 3: "close"},
        )
        row(t, [SIGN[n.get(t, "idle")] for n in names], 0, False)
    for fold in range(2):
        for s in range(2):
            for i, name in enumerate(EVENTS):
                t = calibration_token(s, fold, i)
                states = [SIGN[name if j == s or i >= 4 else "idle"] for j in range(2)]
                row(t, states, (0, 1, 1, 0, 0, 1)[i], True)
    for slot, (pos, neg) in enumerate(((10, 11), (12, 13))):
        training = [row["tokens"][-1] for row in facts(slot)[:6]]
        contrast = rows[[training[k] for k in (0, 1, 2, 4)]].mean(0) - rows[
            [training[k] for k in (3, 5)]
        ].mean(0)
        # Output words furnish opposing observations, independently measured
        # again by comparing the actual tied logits after stock forward.
        contrast[:2] = 0
        contrast = torch.nn.functional.normalize(contrast, dim=0) * 0.115
        rows[pos, 2:] = contrast[2:]
        rows[neg, 2:] = -contrast[2:]
    emb.copy_(rows)
    for block in model.model.layers:
        writer = (
            block.linear_attn.out_proj
            if hasattr(block, "linear_attn")
            else block.self_attn.o_proj
        )
        writer.weight.mul_(1e-4)
        block.mlp.down_proj.weight.mul_(1e-4)
    model.bfloat16()
    assert torch.linalg.matrix_rank(emb.double()) == model.config.hidden_size
    # Keep the tiny calibration vocabulary and its normal checkpoint provenance.
    config = (path / "config.json").read_bytes()
    model.save_pretrained(path)
    (path / "config.json").write_bytes(config)


class HeldOutReadoutReversal(ValueError):
    """A fit residual direction reverses on independent physical guards."""


def capture(root, installed, arm):
    from transformers import Qwen3_5ForCausalLM

    model = Qwen3_5ForCausalLM.from_pretrained(
        installed,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    layer = model.model.layers[1]
    observed = {}

    def save(name, x):
        observed[name] = x[:, -1].detach().double().contiguous()

    layer.input_layernorm.register_forward_hook(
        lambda m, ins, out: save("recurrent", out)
    )
    layer.post_attention_layernorm.register_forward_pre_hook(
        lambda m, ins: save("residual", ins[0])
    )
    layer.post_attention_layernorm.register_forward_hook(
        lambda m, ins, out: save("gate", out)
    )
    tensors, operands = {}, {}
    records = {str(s): facts(s) for s in range(2)}
    for s in range(2):
        rows = records[str(s)]
        model(torch.tensor([event["tokens"] for event in rows]), use_cache=False)
        tensors.update({f"{s}.{hook}": v for hook, v in observed.items()})
        if arm == "base":
            y = torch.tensor([[*SIGN[e["event"]], 1] for e in rows], dtype=torch.double)
            # Source control features are measured before the register; readout
            # is the independent pre-MLP post-attention residue at the same sites.
            tensors[f"{s}.targets"] = y
            tensors[f"{s}.frame"] = torch.eye(
                model.config.hidden_size, dtype=torch.double
            )[[0, 1, 2 + 3 * s, 3 + 3 * s, 4 + 3 * s]]
            def readout_contrast(residual):
                return residual[[0, 1, 2, 4]].mean(0) - residual[[3, 5]].mean(0)

            fit, held_out = observed["residual"].split(6)
            direction = torch.nn.functional.normalize(readout_contrast(fit), dim=0)
            guard_dot = readout_contrast(held_out).dot(direction).item()
            if guard_dot <= 0:
                raise HeldOutReadoutReversal(f"slot {s} held-out projection {guard_dot:.7f}")
            operands[f"{s}.readout"] = direction
            operands[f"{s}.twin_ids"] = torch.tensor([e["twin"] for e in rows])
    save_file(tensors, str(root / f"{arm}.safetensors"))
    if arm == "base":
        (root / "events.json").write_text(json.dumps(records))
        save_file(operands, str(root / "operands.safetensors"))


def verify_confounded(root):
    # Preserve the original arbitrary token-dependent ballast as a regression.
    # Full column rank and a fitted signed control do not establish a readout.
    prepare(root, bounded_nuisance=False)
    try:
        capture(root, root / "base", "base")
    except HeldOutReadoutReversal as failure:
        print(json.dumps({"confounded_full_rank_readout_rejected": str(failure)}))
    else:
        raise AssertionError("confounded control unexpectedly generalized to held-out words")


def capture_overlay(root, installed, manifest):
    """Measure the mounted carrier and its causal Delta input at the same cursor."""
    from transformers import Qwen3_5ForCausalLM
    from mech_interp.circuit_gpu_fitter.stage_forward.mount import checked_stage_mount

    capsule = json.loads(manifest.read_bytes())
    (active,) = [bank for bank, layers in capsule["banks"].items() if layers]
    assert active == "ModePayload:Read"
    model = Qwen3_5ForCausalLM.from_pretrained(
        installed,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    layer = model.model.layers[0]
    observed = {}

    def save(name, x):
        observed[name] = x[0, -1].detach().double().contiguous()

    layer.post_attention_layernorm.register_forward_pre_hook(
        lambda m, ins: save("residual", ins[0])
    )
    layer.post_attention_layernorm.register_forward_hook(
        lambda m, ins, out: save("gate", out)
    )
    model.model.layers[1].input_layernorm.register_forward_hook(
        lambda m, ins, out: save("receiver", out)
    )
    rows = []
    # The same final BPE ID in each pair tests the external phase selector.
    # Both folds also carry distinct upstream tokens for independent histories.
    for fold in range(2):
        for pair, token in enumerate((7, 1, 4)):
            for positive in (True, False):
                route = active if positive else "ThinkingStance"
                spans = [
                    {
                        "requested_bank": "Base",
                        "bank": "Base",
                        "token_ids": [15, 21 + fold],
                    },
                    {
                        "requested_bank": route,
                        "bank": active if positive else "Base",
                        # Exercise an earlier cursor in the same physical bank so
                        # the replay must measure its possible effect through the cache.
                        "token_ids": [23, token],
                    },
                ]
                rows.append(
                    {
                        "world": f"carrier.fold{fold}.pair{pair}",
                        "fit": not fold,
                        "positive": positive,
                        "spans": spans,
                    }
                )
    measured = {}
    with checked_stage_mount(model, capsule) as (mount, _):
        for arm in ("predecessor", "deployed"):
            output = {k: [] for k in ("gate", "residual", "receiver")}
            for event in rows:
                cache = None
                for span in event["spans"]:
                    mount(span["bank"] if arm == "deployed" else "Base")
                    for token in span["token_ids"]:
                        cache = model(
                            torch.tensor([[token]]), cache=cache, use_cache=True
                        ).cache
                for key in output:
                    output[key].append(observed[key])
            measured[arm] = {key: torch.stack(v) for key, v in output.items()}
            save_file(measured[arm], str(root / f"overlay_{arm}.safetensors"))
    difference = measured["deployed"]["receiver"] - measured["predecessor"]["receiver"]
    assert (
        difference[::2].abs().amax(dim=1).min() > 0
        and difference[1::2].abs().max() == 0
    )
    assert torch.equal(
        measured["predecessor"]["residual"], measured["deployed"]["residual"]
    )
    (root / "overlay_events.json").write_text(json.dumps(rows))


def fit_check(root):
    """Exercise the same numerical routine that consumes Rust's eventual registration."""
    from mech_interp.circuit_gpu_fitter.dark_control import fit_dark_control
    from mech_interp.circuit_gpu_fitter.wire import Stage
    from portia_schemas._json import Field

    tables = load_file(root / "base.safetensors")
    operands = load_file(root / "operands.safetensors")
    controls = {}
    registrations = []
    results = {}
    for s in range(2):
        rows = facts(s)
        selectors = {
            f"{fold}_{role}": [
                i
                for i, r in enumerate(rows)
                if r["fit"] == (fold == "fit") and r["positive"] == (role == "positive")
            ]
            for fold in ("fit", "guard")
            for role in ("positive", "negative")
        }
        selectors.update(fit_background=[], guard_background=[])
        registration = {
            "key": f"control{s}",
            "layer": 1,
            "kernel": {"kind": "semantic_dark_control", "ridge": 1e-12, "margin": 2.0},
            "inputs": {
                "activations": "recurrent",
                "frame": "frame",
                "targets": "targets",
                "twin_ids": "twin_ids",
            },
            "outputs": {"controls": "controls"},
            "selectors": selectors,
        }
        registrations.append(registration)
        stage = Stage.read(Field(registration))
        data = {
            "activations": tables[f"{s}.recurrent"],
            "frame": tables[f"{s}.frame"],
            "targets": tables[f"{s}.targets"],
            "twin_ids": operands[f"{s}.twin_ids"],
        }
        coef, metrics = fit_dark_control(stage, data)
        for fold in ("fit", "guard"):
            assert (
                min(
                    metrics[f"{fold}_write_signed_min_bf16"],
                    metrics[f"{fold}_read_signed_min_bf16"],
                )
                >= 1.0
            ), metrics
            assert 0.25 <= metrics[f"{fold}_rail_min_bf16"] <= 4.0, metrics
            assert metrics[f"{fold}_latch_max_abs_error_bf16"] <= 0.05, metrics
        results[str(s)] = metrics
        controls[f"{s}.controls"] = coef["controls"]
        print(json.dumps({"slot": s, **metrics}))
    save_file(controls, str(root / "numeric-controls.safetensors"))
    (root / "bounded-stock-fit.json").write_text(json.dumps(registrations))
    (root / "bounded-stock-measurements.json").write_text(json.dumps(results))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        if sys.argv[1] == "prepare":
            prepare(Path(sys.argv[2]))
        elif sys.argv[1] == "capture-overlay":
            capture_overlay(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        elif sys.argv[1] == "fit-check":
            fit_check(Path(sys.argv[2]))
        elif sys.argv[1] == "capture":
            capture(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
        else:
            raise ValueError("expected prepare ROOT or capture ROOT CHECKPOINT ARM")
