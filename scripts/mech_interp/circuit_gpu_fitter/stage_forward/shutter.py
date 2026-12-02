"""Replay registered phase switches against an installed stock recurrent host."""

import contextlib
from collections import OrderedDict
from copy import deepcopy
from time import perf_counter
import json
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForCausalLM

from worker_common.checkpoint import unwrap_text_backbone

from .mount import checked_stage_mount


@contextlib.contextmanager
def suppress_recurrent_output(model, slot):
    """Remove only this private value head's output; every other mounted row survives."""
    norm = unwrap_text_backbone(model).layers[slot["layer"]].linear_attn
    cfg = getattr(model.config, "text_config", model.config)
    width = cfg.linear_value_head_dim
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
        self._primes = OrderedDict()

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
        if not spans:
            return None
        key = tuple((span["bank"], tuple(span["tokens"])) for span in spans)
        if key not in self._primes:
            cache = None
            for span in spans:
                cache = self.step(span["bank"], span["tokens"], cache).cache
            if len(self._primes) == 2:
                self._primes.popitem(last=False)
            self._primes[key] = cache
        self._primes.move_to_end(key)
        return deepcopy(self._primes[key])

    def states(self, cache, slot):
        target = None
        others = []
        for other in [*self.host["slots"], *self.host.get("protected_siblings", ())]:
            state = cache.get_recurrent_state(other["layer"])
            row = (
                state[0, other["value_head"], other["address"], :]
                .detach()
                .float()
                .cpu()
                .tolist()
            )
            if other.get("slot", other.get("id")) == slot["slot"]:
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

    def measure_token(self, bank, token, cache, slot):
        """Advance the original cache and measure this slot's full-vocabulary influence."""
        with suppress_recurrent_output(self.model, slot):
            off = self.step(bank, [token], deepcopy(cache)).logits[0, -1].float()
        out = self.step(bank, [token], cache)
        return out.cache, out.logits[0, -1].float() - off

    def read_effect(self, case, slot, tokens, cache):
        if len(tokens) > 1:
            cache = self.step(case["bank"], tokens[:-1], cache).cache
        _, effect = self.measure_token(case["bank"], tokens[-1], cache, slot)
        return effect.cpu().tolist()

    def effect(self, prime, case, slot, tokens):
        return self.read_effect(case, slot, tokens, self.prime(prime))

    def anchor(self, case, trial, slot, state_run):
        result = {"case": trial["case"], "first_tokens": {}, "terminals": {}}
        arms = [(result, key, [], trial[key]) for key in ("operator", "tool")]
        arms.extend(
            (result["terminals"], mode, terminal["before_payload"], terminal["payload_and_seal"])
            for mode, terminal in trial["terminals"].items()
        )
        for destination, key, prefix, spans in arms:
            if not spans or any(not span["tokens"] for span in spans):
                raise ValueError("empty turn anchor span")
            if destination is result:
                # Each speaker trial is one registered span; keep the same cache across its cuts.
                span, = spans
                tokens = span["tokens"]
                cuts = [[(span["bank"], tokens[:1])]]
                if len(tokens) > 1:
                    cuts.append([(span["bank"], tokens[1:])])
            else:
                cuts = [[(span["bank"], span["tokens"]) for span in spans]]

            cache = self.prime(case["prime_open"])
            for span in prefix:
                cache = self.step(span["bank"], span["tokens"], cache).cache
            muted = None
            if state_run:
                before, siblings_before = self.states(cache, slot)
            for index, cut in enumerate(cuts):
                for bank, tokens in cut:
                    if state_run:
                        cache = self.step(bank, tokens, cache).cache
                    else:
                        for token in tokens:
                            cache, influence = self.measure_token(bank, token, cache, slot)
                            effect = influence.abs()
                            muted = effect if muted is None else torch.maximum(effect, muted)
                if state_run:
                    after, siblings_after = self.states(cache, slot)
                    arm = {"state": {
                        "before": before, "after": after,
                        "siblings_before": siblings_before, "siblings_after": siblings_after,
                    }}
                else:
                    # Reading the first cut consumes tokens. Preserve the continuing trial's cache.
                    read_cache = deepcopy(cache) if index + 1 < len(cuts) else cache
                    arm = {
                        "muted_logits": muted.cpu().tolist(),
                        "read_effect": self.read_effect(case, slot, case["read"], read_cache),
                    }
                if destination is result and index == 0:
                    result["first_tokens"][key] = arm
            destination[key] = arm
        return result

    def timeline(self, cursors, case, slot, state_run):
        """Advance one stock cache; fork only the measured token's private output."""
        spans = case["prime_open" if cursors[0]["open"] else "prime_clear"]
        registered = {(c["span"], c["offset"]): c for c in cursors}
        cache = None
        for i, span in enumerate(spans):
            bank = span["bank"]
            for j, token in enumerate(span["tokens"]):
                cursor = registered.get((i, j))
                before = None
                if cursor is not None:
                    if cursor["token"] != token:
                        raise ValueError("registered token differs from stock history")
                    if state_run:
                        if cache is not None:
                            before = self.states(cache, slot)[0]
                    else:
                        with suppress_recurrent_output(self.model, slot):
                            off = (
                                self.step(bank, [token], deepcopy(cache))
                                .logits[0, -1]
                                .float()
                            )
                out = self.step(bank, [token], cache)
                cache = out.cache
                if cursor is not None:
                    if state_run:
                        after = self.states(cache, slot)[0]
                        yield {
                            "cursor": cursor,
                            "before": before
                            if before is not None
                            else [0.0] * len(after),
                            "after": after,
                        }
                    else:
                        yield {
                            "logits_effect": (out.logits[0, -1].float() - off)
                            .cpu()
                            .tolist()
                        }


def run(checkpoint, manifest_path, request_path, timing_path, output):
    from itertools import groupby

    started = perf_counter()
    timing = json.loads(timing_path.read_bytes())
    cursors, anchors = timing["timing"], timing["turn_anchors"]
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
                    offset = len(request["cases"])
                    for (index, _), group in groupby(
                        cursors, key=lambda c: (c["case"], c["open"])
                    ):
                        case = request["cases"][index]
                        for part in runner.timeline(
                            list(group),
                            case,
                            slots[case["slot"]],
                            floating == torch.float32,
                        ):
                            path = scratch / f"{offset}.json"
                            row = (
                                part
                                if floating == torch.float32
                                else {**json.loads(path.read_bytes()), **part}
                            )
                            path.write_text(
                                json.dumps(row, allow_nan=False, separators=(",", ":"))
                            )
                            offset += 1
                    for trial in anchors:
                        case = request["cases"][trial["case"]]
                        row = runner.anchor(case, trial, slots[case["slot"]], floating == torch.float32)
                        path = scratch / f"{offset}.json"
                        if floating == torch.bfloat16:
                            earlier = json.loads(path.read_bytes())
                            for kind in ("operator", "tool"):
                                row[kind].update(earlier[kind])
                            for group in ("terminals", "first_tokens"):
                                for key, arm in row[group].items():
                                    arm.update(earlier[group][key])
                        path.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")))
                        offset += 1
                    del runner
                del model
            with output.open("xb") as dest:
                for i in range(len(request["cases"]) + len(cursors) + len(anchors)):
                    dest.write((scratch / f"{i}.json").read_bytes() + b"\n")

    print(
        json.dumps(
            {
                "stock_shutter_replay_seconds": perf_counter() - started,
                "timing_cursors": len(cursors),
            }
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    run(*(Path(v) for v in sys.argv[1:]))
