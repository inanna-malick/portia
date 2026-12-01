"""Paired mode-entry CPU intervention pilot for the Rust capture stages."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from worker_common.checkpoint.loading import _load_causal_lm_checked, unwrap_text_backbone

SITES = (15, 16, 17, 18)
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
REGISTRATION = {
    "sites": SITES,
    "hook": "post_attention_layernorm output, final decision cursor only",
    "target": "unmasked first-token logit( AB)-logit( WRITE)",
    "partition": "even operational world folds fit; odd folds guard; 12 physical worlds each",
    "readability": "leave-one-fit-world-out diagonal within-class whitened d-prime; guard uses fit discriminator",
    "causality": "mean bilateral donor-signed shift minus abs matched-norm sham shift and abs background shift",
    "selection": "argmax fit R and C separately; lower layer breaks ties",
    "guard_gate": "selected C site has median net bilateral benefit >= 0.25, positive on >= 10 of 12 and positive mean shift in each direction",
}


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def tokens(tokenizer, segments, recorded):
    if not segments or not segments[-1]["text"].endswith("[MODE:"):
        raise ValueError("prefix must end at the mode-entry decision boundary")
    # Each span was passed to a separate tokenizer prefill on the real relay.
    ids = []
    for span in segments:
        piece = tokenizer.encode(span["text"], add_special_tokens=False)
        if span["bank"] != "Base" or piece != span["token_ids"]:
            raise ValueError("checkpoint token IDs or unpatched bank differ from recorded public wire")
        ids.extend(piece)
    if ids != recorded:
        raise ValueError("segmented prefill differs from flattened recorded token IDs")
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def project(closed, opened, idx, train):
    closed, opened = closed.double(), opened.double()
    a, b = closed[train], opened[train]
    variance = (a.var(dim=0) + b.var(dim=0)) / 2
    # Diagonal pooled covariance with fixed 10% shrinkage toward isotropic covariance.
    direction = (a.mean(0) - b.mean(0)) / (0.9 * variance + 0.1 * variance.mean()).clamp_min(1e-12)
    pooled = ((a @ direction).var() + (b @ direction).var()) / 2
    if pooled <= 1e-12:
        raise ValueError("degenerate fit discriminator")
    return float(((closed[idx] - opened[idx]) @ direction) / pooled.sqrt())


class Pilot:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.layers = unwrap_text_backbone(model).layers
        self.tokenizer = tokenizer
        self.labels = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in ("ABSTAIN", "WRITE")}
        if any(tokenizer.decode(ids) != " " + name for name, ids in self.labels.items()):
            raise ValueError("checkpoint mode BPE roundtrip failed")
        self.pos = self.labels["ABSTAIN"][0]
        self.neg = self.labels["WRITE"][0]
        if self.pos == self.neg:
            raise ValueError("target and competitor have the same first token")

    def last(self, prepared, edits=None, record=None):
        cursor, prefix_cache = prepared
        with ExitStack() as scope:
            for site in SITES:
                if record is None and (edits is None or site not in edits):
                    continue
                def hook(_module, _args, out, site=site):
                    if out.shape[:2] != (1, 1):
                        raise ValueError("intervention was not at a single-token continuation")
                    if record is not None:
                        record[site] = out[0, 0].float().clone()
                    if edits is not None and site in edits:
                        return out + edits[site].to(out).view(1, 1, -1)
                scope.enter_context(self.layers[site].post_attention_layernorm.register_forward_hook(hook))
            output = self.model(input_ids=cursor, past_key_values=copy.deepcopy(prefix_cache),
                                use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            return float(logits[self.pos] - logits[self.neg])

    def prepare(self, spans, recorded):
        ids = tokens(self.tokenizer, spans, recorded)
        output = self.model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1)
        return (ids[:, -1:], output.past_key_values), int(ids.shape[1])

    def world(self, row):
        vectors, base, cache, lengths = {}, {}, {}, {}
        if (row["closed_expected_mode"], row["open_expected_mode"]) != ("ABSTAIN", "WRITE"):
            raise ValueError("live reference disagrees with registered donor relation")
        if any(row["mode_first_token_ids"][name] != ids[0] for name, ids in self.labels.items()):
            raise ValueError("disputed mode-entry token alignment")
        for arm in ("closed", "open", "background"):
            cache[arm], lengths[arm] = self.prepare(row[arm + "_segments"], row[arm + "_token_ids"])
            vectors[arm] = {}
            base[arm] = self.last(cache[arm], record=vectors[arm])
        measures = {}
        for site in SITES:
            delta = vectors["closed"][site] - vectors["open"][site]
            generator = torch.Generator().manual_seed((int(row["world_id"]) + site) % (2**63))
            sham = torch.randn(delta.shape, generator=generator)
            if delta.norm() > 0:
                sham -= (sham @ delta) / (delta @ delta) * delta
            sham *= delta.norm() / sham.norm().clamp_min(1e-12)
            effect = {}
            for arm, sign in (("closed", -1), ("open", 1)):
                for name, vector in (("swap", delta), ("sham", sham)):
                    intervention = self.last(cache[arm], {site: sign * vector})
                    effect[f"{arm}_{name}"] = sign * (intervention - base[arm])
            for sign in (-1, 1):
                intervention = self.last(cache["background"], {site: sign * delta})
                effect[f"background_{sign}"] = intervention - base["background"]
            effect["net"] = (effect["open_swap"] + effect["closed_swap"]
                             - abs(effect["open_sham"]) - abs(effect["closed_sham"])
                             - abs(effect["background_-1"]) - abs(effect["background_1"])) / 2
            measures[str(site)] = effect
        return {"world_id": row["world_id"], "fold": row["fold"], "token_lengths": lengths,
                "w0": base, "stages": measures}, torch.stack([
                    torch.stack([vectors[arm][site] for arm in ("closed", "open")]) for site in SITES
                ])


def summarize(rows, vectors):
    fit = [i for i, r in enumerate(rows) if r["fold"] % 2 == 0]
    guard = [i for i, r in enumerate(rows) if r["fold"] % 2 == 1]
    if len({r["world_id"] for r in rows}) != 24 or len(fit) != 12 or len(guard) != 12:
        raise ValueError("pilot requires 12 independent worlds per split")
    curves = {}
    for j, site in enumerate(SITES):
        a, b = vectors[:, j, 0], vectors[:, j, 1]
        for idx in range(len(rows)):
            train = [i for i in fit if i != idx]
            rows[idx]["stages"][str(site)]["R"] = project(a, b, idx, train)
        curves[site] = {}
        for name, indices in (("fit", fit), ("guard", guard)):
            values = [rows[i]["stages"][str(site)] for i in indices]
            curves[site][name] = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
            curves[site][name]["median_net"] = float(np.median([v["net"] for v in values]))
            curves[site][name]["positive_net"] = sum(v["net"] > 0 for v in values)
    read = max(SITES, key=lambda s: curves[s]["fit"]["R"])
    causal = max(SITES, key=lambda s: curves[s]["fit"]["net"])
    control = curves[causal]["guard"]
    return {"curves": curves, "readability_site": read, "causal_site": causal,
            "guard_pass": control["median_net"] >= .25 and control["positive_net"] >= 10
                          and min(control["closed_swap"], control["open_swap"]) > 0}


@torch.inference_mode()
def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint.name != REVISION:
        raise ValueError("pilot requires registered local Qwen3.5-0.8B-Base revision")
    torch.set_num_threads(args.threads)
    registration = dict(REGISTRATION, worlds_sha256=hashlib.sha256(args.worlds.read_bytes()).hexdigest(),
                        revision=REVISION, dtype="float32", device="cpu")
    write(args.out_dir / "registration.json", registration)
    worlds = json.loads(args.worlds.read_text())
    if len(worlds) != 24 or len({w["world_id"] for w in worlds}) != 24 or sum(w["fold"] % 2 == 0 for w in worlds) != 12:
        raise ValueError("input must contain the registered 12+12 worlds")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = _load_causal_lm_checked(AutoModelForCausalLM, args.checkpoint, dtype=torch.float32,
                                    local_files_only=True, low_cpu_mem_usage=True)
    pilot = Pilot(model, tokenizer)
    rows, vectors = [], []
    for idx, world in enumerate(worlds):
        row, h = pilot.world(world)
        rows.append(row)
        vectors.append(h)
        write(args.out_dir / "world_scores.json", rows)
        print(f"world {idx + 1}/24, tokens {row['token_lengths']}", flush=True)
    vectors = torch.stack(vectors)
    torch.save(vectors, args.out_dir / "pre_mlp.pt")
    result = summarize(rows, vectors)
    write(args.out_dir / "world_scores.json", rows)
    write(args.out_dir / "placement_measurements.json", {
        "topology": {"prelude_layers": len(pilot.layers), "loop_layers": 0, "loop_passes": 1, "coda_layers": 0},
        "curves": {"conditional_mutation": [{"site": str(s), "readability": result["curves"][s]["fit"]["R"],
                                              "causal_leverage": result["curves"][s]["fit"]["net"]} for s in SITES]},
    })
    write(args.out_dir / "summary.json", dict(registration=registration, mode_token_ids=pilot.labels, **result))
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, label in zip(axes, ("R", "net"), ("Whitened paired separation", "Net causal logit shift")):
        for split in ("fit", "guard"):
            ax.plot(SITES, [result["curves"][site][split][metric] for site in SITES], marker="o", label=split)
        ax.set(xticks=SITES, xlabel="Layer", ylabel=label)
        ax.legend()
        ax.axhline(0, color="0.7", lw=0.8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "placement.png", dpi=160)
    plt.close(fig)
