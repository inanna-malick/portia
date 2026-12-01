"""Replay registered phase switches against an installed stock recurrent host."""

import contextlib
import json
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM

from .mount import checked_stage_mount


@contextlib.contextmanager
def _suppress_output(model, slot):
    """Remove only this private value head's output; every other mounted row survives."""
    norm = model.model.layers[slot["layer"]].linear_attn
    width = model.config.linear_value_head_dim
    lo = slot["value_head"] * width
    cols = norm.out_proj.weight[:, lo : lo + width]
    if cols.shape[1] != width:
        raise ValueError("private head outside installed output projection")
    original = cols.clone()
    try:
        cols.zero_()
        yield
    finally:
        cols.copy_(original)


class StockReplay:
    def __init__(self, model, switch, host):
        self.model = model
        self.switch = switch
        self.host = host

    def step(self, bank, tokens, cache=None):
        self.switch(bank)
        out = None
        for token in tokens:
            token = torch.tensor([[token]], device=self.model.device)
            out = self.model(token, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
        if out is None:
            raise ValueError("empty phase span")
        return out

    def prime(self, spans):
        cache = None
        for span in spans:
            cache = self.step(span["bank"], span["tokens"], cache).cache
        return cache

    def states(self, cache, slot):
        target = None
        others = []
        for other in self.host["slots"]:
            state = cache.get_recurrent_state(other["layer"])
            row = (
                state[0, other["value_head"], other["address"], :]
                .detach()
                .float()
                .cpu()
                .tolist()
            )
            if other["slot"] == slot["slot"]:
                target = row
            else:
                others.append(row)
        if target is None:
            raise ValueError("missing physical target state")
        return target, others

    def transition(self, prime, case, slot, key):
        cache = self.prime(prime)
        before, siblings_before = self.states(cache, slot)
        cache = self.step(case["bank"], case[key], cache).cache
        after, siblings_after = self.states(cache, slot)
        return {
            "before": before,
            "after": after,
            "siblings_before": siblings_before,
            "siblings_after": siblings_after,
        }

    def effect(self, prime, case, slot, tokens):
        # On the exact final token compare actual tied logits with a selective
        # ablation. Both branches consume identical tokens, mounted banks and KV.
        seen = []
        for ablated in (False, True):
            cache = self.prime(prime)
            if len(tokens) > 1:
                cache = self.step(case["bank"], tokens[:-1], cache).cache
            guard = (
                _suppress_output(self.model, slot)
                if ablated
                else contextlib.nullcontext()
            )
            with guard:
                out = self.step(case["bank"], tokens[-1:], cache)
                seen.append(out.logits[0, -1].float().cpu())
        return (seen[0] - seen[1]).tolist()


def run(checkpoint, manifest_path, request_path, output):
    request = json.loads(request_path.read_bytes())
    config = json.loads((checkpoint / "config.json").read_bytes())
    host = config["portia_recurrent_host"]
    slots = {s["slot"]: s for s in host["slots"]}
    manifest = json.loads(manifest_path.read_bytes())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    with torch.inference_mode():
        # Run separately to keep only one copy of the stock checkpoint resident.
        with contextlib.ExitStack() as stack:
            import tempfile

            temporary = tempfile.TemporaryDirectory(dir=output.parent)
            stack.callback(temporary.cleanup)
            scratch = Path(temporary.name)
            for floating in (torch.float32, torch.bfloat16):
                model, info = Qwen3_5ForCausalLM.from_pretrained(
                    checkpoint,
                    local_files_only=True,
                    dtype=floating,
                    device_map=device,
                    attn_implementation="eager",
                    output_loading_info=True,
                )
                if (
                    any(info.values())
                    or model.get_input_embeddings().weight.data_ptr()
                    != model.get_output_embeddings().weight.data_ptr()
                ):
                    raise ValueError(
                        "native recurrent shutter requires a complete tied checkpoint"
                    )
                model.eval()
                with checked_stage_mount(model, manifest) as (activate, _):
                    runner = StockReplay(model, activate, host)
                    for i, c in enumerate(request["cases"]):
                        slot = slots[c["slot"]]
                        path = scratch / f"{i}.json"
                        if floating == torch.float32:
                            data = {
                                "slot": c["slot"],
                                "bank": c["bank"],
                                "latch": runner.transition(
                                    c["prime_clear"], c, slot, "latch"
                                ),
                                "clear": runner.transition(
                                    c["prime_open"], c, slot, "clear"
                                ),
                            }
                        else:
                            data = json.loads(path.read_bytes())
                            data.update(
                                read_open_effect=runner.effect(
                                    c["prime_open"], c, slot, c["read"]
                                ),
                                read_clear_effect=runner.effect(
                                    c["prime_clear"], c, slot, c["read"]
                                ),
                            )
                            # The stock first token with the true Base mount must
                            # be quiescent even when the encoded token is a command.
                            cold = dict(c, bank="Base")
                            data["cold_effect"] = runner.effect(
                                [], cold, slot, c["read"][:1]
                            )
                        path.write_text(
                            json.dumps(data, allow_nan=False, separators=(",", ":"))
                        )
                    del runner
                del model
            with output.open("xb") as dest:
                for i in range(len(request["cases"])):
                    dest.write((scratch / f"{i}.json").read_bytes() + b"\n")


if __name__ == "__main__":
    run(*(Path(v) for v in sys.argv[1:]))
