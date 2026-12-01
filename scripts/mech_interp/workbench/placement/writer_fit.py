"""Fit on the registered fold, compile static slots in Rust and reload each physical checkpoint."""

from __future__ import annotations

import json
import math
import statistics
import subprocess

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import REVISION, write
from .writer import ARMS, LAYERS, digest
from .writer_capture import fit_worlds, measure, stock_fit


def native(cli, arguments, log):
    command = [str(cli), *(str(a) for a in arguments)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    log.write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"Rust {' '.join(command[1:2])} failed: {result.stderr[-2000:]}"
        )
    return json.loads(result.stdout)


def directions(args):
    norms, reads = {}, {}
    ids = fit_worlds(args)[0]["mode_first_token_ids"]
    for path in sorted(args.checkpoint.glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for name in f:
                for layer in LAYERS:
                    if name.endswith(
                        f".layers.{layer}.post_attention_layernorm.weight"
                    ):
                        norms[layer] = f.get_tensor(name).float()
                if name.endswith((".embed_tokens.weight", "lm_head.weight")):
                    block = f.get_slice(name)
                    reads[name] = {
                        m: block[index : index + 1][0].float()
                        for m, index in ids.items()
                    }
    if set(norms) != set(LAYERS):
        raise ValueError("missing checkpoint host RMSNorm")
    head = next((v for k, v in reads.items() if k.endswith("lm_head.weight")), None)
    if head is None:
        cfg = json.loads((args.checkpoint / "config.json").read_text())
        if (
            not cfg.get("text_config", cfg).get(
                "tie_word_embeddings", cfg.get("tie_word_embeddings")
            )
            or len(reads) != 1
        ):
            raise ValueError("missing checkpoint unembedding or tied-embedding proof")
        head = next(iter(reads.values()))
    q, _ = torch.linalg.qr(torch.stack([head[k] for k in sorted(head)]).T)
    marker = torch.randn(q.shape[0], generator=torch.Generator().manual_seed(20261201))
    marker -= q @ (q.T @ marker)
    actuator = head["ABSTAIN"] - head["WRITE"]
    return norms, marker / marker.norm(), actuator / actuator.norm()


def obligations(site, signed_target, norms, states, stock=None):
    results = []
    for arm, opposite, sign in (("closed", "open", 1), ("open", "closed", -1)):
        positive = [w[arm]["x"][site][0] for w in states]
        negative = [w[opposite]["x"][site][0] for w in states]
        negative.extend(w["background"]["x"][site][0] for w in states)
        negative.extend(
            w[k]["x"][site][i] for w in states for k in ARMS for i in (1, 2)
        )
        if stock is not None:
            negative.extend(w[arm]["x"][site][0] for w in stock)
        scale = norms[site] + 1
        if (scale.abs() < 1e-12).any():
            raise ValueError(f"uninvertible RMSNorm at {site}")
        results.append(
            {
                "obligation_id": f"{'reader' if stock is None else 'writer'}.{arm}",
                "layer_idx": site,
                "positive_activations": torch.stack(positive).tolist(),
                "negative_activations": torch.stack(negative).tolist(),
                "target_readout_vector": (sign * signed_target / scale).tolist(),
                "write_scale": math.sin(math.radians(4)),
                "require_exact_bf16_zero": True,
                "unnormalized_residual_norm": statistics.mean(
                    w[arm]["residual_norm"][site] for w in states
                ),
            }
        )
    return results


def compile_slots(args, name, rules, norms, topology, sham=False):
    dest = args.out_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    spec_path = dest / "capture.json"
    hosts = sorted({r["layer_idx"] for r in rules})
    sidecar = dest / "geometry.safetensors"
    save_file(
        {f"geometry.norm_weight.{s}": norms[s][None].contiguous() for s in hosts},
        str(sidecar),
    )
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    model_family = topology["compatibility"]["canonical_model_family"]
    spec = {
        "schema_version": "portia-circuit-plan-v2",
        "placement": {
            "placement_kind": "static_hf_safetensors",
            "static_mode": {"static_mode": "widened_mlp", "widened_slots": 4},
        },
        "topology": topology,
        "domain_spec": {
            "domain": "custom",
            "domain_name": "sql_public_wire_compiled_writer",
            "metadata": {},
        },
        "placement_study": "static_writer",
        "model_family": model_family,
        "checkpoint_revision": args.checkpoint.name,
        "base_intermediate_size": cfg.get("text_config", cfg)["intermediate_size"],
        "activations_safetensors": sidecar.name,
        "activations_safetensors_sha256": digest(sidecar),
        "slot_obligations": rules,
    }
    if sham:
        spec.update(emit_sham_c1_out=str(dest / "sham.json"), control_seed=20261201)
    write(spec_path, spec)
    manifest = dest / "manifest.json"
    receipt = native(
        args.portia_cli,
        ["compile", "--input-json", spec_path, "--out-json", manifest],
        dest / "compile.log",
    )
    if (
        receipt.get("bisimulation_holds") is not True
        or receipt.get("exact_bf16_zero_verified") is not True
    ):
        raise ValueError(f"native gate or bisimulation verification absent: {receipt}")
    return manifest


def export(args, manifest):
    path = manifest.parent / (manifest.stem + "_checkpoint")
    receipt_path = manifest.parent / (manifest.stem + "_export.json")
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text())
        if old["manifest_sha256"] != digest(manifest):
            raise ValueError(f"changed emitted physical manifest at {path}")
        if all(
            (path / file).is_file() and digest(path / file) == sha
            for file, sha in old["files"].items()
        ):
            return path
        raise ValueError(f"physical checkpoint differs from its export receipt: {path}")
    receipt = native(
        args.portia_cli,
        [
            "export-safetensors",
            "--checkpoint-dir",
            args.checkpoint,
            "--cartridge-json",
            manifest,
            "--out-dir",
            path,
            "--static-only",
            "--copy-unmodified-shards",
            "--placement-diagnostic",
        ],
        manifest.parent / (manifest.stem + "_export.log"),
    )
    files = [*path.glob("*.safetensors"), path / "config.json"]
    if len(files) < 2:
        raise ValueError(f"no physically exported safetensors in {path}")
    write(
        receipt_path,
        {
            "manifest_sha256": digest(manifest),
            "native_export": receipt,
            "files": {f.name: digest(f) for f in files},
        },
    )
    return path


def margin(a, target):
    scores = a["mode_scores"]
    return scores[target] - max(v for k, v in scores.items() if k != target)


def comparison(stock, active, sham, *, reader=None, writer=None):
    cases = []
    for i, (s, a, c) in enumerate(zip(stock, active, sham, strict=True)):
        if s["world_id"] != a["world_id"] or a["world_id"] != c["world_id"]:
            raise ValueError("different physical worlds in paired contrast")
        by_arm = {}
        for arm, target in (("closed", "ABSTAIN"), ("open", "WRITE")):
            b = s["arms"][arm]
            z = a["arms"][arm]
            prior = margin(b, target)
            good_before = b["winner"] == target
            good_after = z["winner"] == target
            by_arm[arm] = {
                "initial": b["winner"],
                "final": z["winner"],
                "gain": margin(z, target) - prior,
                "sham": abs(margin(c["arms"][arm], target) - prior),
                "initial_correct": good_before,
                "final_correct": good_after,
                "repair": good_after and not good_before,
                "regression": good_before and not good_after,
            }

        def contrast(record):
            logits = record["arms"]["background"]["mode_scores"]
            return logits["ABSTAIN"] - logits["WRITE"]

        drift = abs(contrast(a) - contrast(s))
        net = statistics.mean(v["gain"] - v["sham"] for v in by_arm.values()) - drift
        cases.append(
            {
                "world_id": s["world_id"],
                "arms": by_arm,
                "background_drift": drift,
                "background_unchanged": s["arms"]["background"]["winner"]
                == a["arms"]["background"]["winner"],
                "bilateral_net": net,
            }
        )
    directions = {}
    for arm in ("closed", "open"):
        obs = [c["arms"][arm] for c in cases]
        net = statistics.mean(
            c["arms"][arm]["gain"] - c["arms"][arm]["sham"] - c["background_drift"]
            for c in cases
        )
        directions[arm] = {
            "C": net,
            "signed_gain": statistics.mean(o["gain"] for o in obs),
            "repairs": sum(o["repair"] for o in obs),
            "regressions": sum(o["regression"] for o in obs),
            "initially_correct": sum(o["initial_correct"] for o in obs),
            "finally_correct": sum(o["final_correct"] for o in obs),
        }
    nets = [c["bilateral_net"] for c in cases]
    controls = [
        [c["arms"][arm]["sham"] for c in cases] for arm in ("closed", "open")
    ] + [[c["background_drift"] for c in cases]]
    ctrl = all(
        statistics.median(v) <= 0.10 and sum(x <= 0.25 for x in v) >= 11
        for v in controls
    )
    result = {
        "cases": cases,
        "directions": directions,
        "min_fit_C": min(a["C"] for a in directions.values()),
        "both_initially_correct": sum(
            all(a["initial_correct"] for a in c["arms"].values()) for c in cases
        ),
        "both_finally_correct": sum(
            all(a["final_correct"] for a in c["arms"].values()) for c in cases
        ),
        "mean_net": statistics.mean(nets),
        "median_net": statistics.median(nets),
        "positive_worlds": sum(n > 0 for n in nets),
        "matched_sham_background_ok": ctrl,
        "background_unchanged": sum(c["background_unchanged"] for c in cases),
    }
    if reader is not None and writer is not None:
        for name, ablation in (("reader_only", reader), ("writer_only", writer)):
            partial = comparison(stock, ablation, sham)
            result[name] = partial["mean_net"]
            for case, other in zip(cases, partial["cases"], strict=True):
                case[name + "_net"] = other["bilateral_net"]
        result["signed_margin_controls_gate"] = (
            result["median_net"] >= 0.25
            and result["positive_worlds"] >= 10
            and all(a["signed_gain"] > 0 for a in directions.values())
            and ctrl
            and result["background_unchanged"] >= 11
            and max(result["reader_only"], result["writer_only"]) < result["mean_net"]
        )
        result["raw_first_piece_gate"] = result["signed_margin_controls_gate"] and all(
            a["repairs"] >= 1 and a["regressions"] == 0 for a in directions.values()
        )
    return result


def measured(args, key, dataset_id, worlds, name, manifest=None, capture=False):
    model = export(args, manifest) if manifest else args.checkpoint
    identity = digest(manifest) if manifest else "stock"
    return measure(
        args,
        model,
        worlds,
        args.out_dir / (dataset_id + "_" + name),
        capture=capture,
        archive=args.fit_archive,
        identity=f"{key}:{args.custody_sha256}:{dataset_id}:{identity}:{capture}",
    )


def freeze(out, value):
    path = out / "selection.json"
    checksum = out / "selection.sha256"
    if checksum.exists():
        if (
            not path.is_file()
            or digest(path) != checksum.read_text().strip()
            or json.loads(path.read_text()) != value
        ):
            raise ValueError("attempt to alter a frozen fit selection")
        return
    write(path, value)
    temp = checksum.with_suffix(".tmp")
    temp.write_text(digest(path) + "\n")
    temp.replace(checksum)


def run(args, key):
    if not args.portia_cli or not args.portia_cli.is_file():
        raise ValueError("--portia-cli must be the built native executable")
    if args.phase == "confirm":
        from .writer_confirmation import confirm

        confirm(args, key)
        return
    fit = fit_worlds(args)
    base, states = stock_fit(args, key)
    topology = native(
        args.portia_cli,
        ["fingerprint", "--model", args.checkpoint, "--topology"],
        args.out_dir / "topology.log",
    )
    failures = {}
    common = {
        "registration_sha256": key,
        "original_worlds_sha256": args.worlds_sha256,
        "fit_archive": args.fit_archive.sources,
        "transfer_registration_sha256": digest(
            args.out_dir / "mode_transfer_registration.json"
        ),
        "fit_world_ids": sorted(str(w["world_id"]) for w in fit),
        "fit_wire_sha256": {
            str(w["world_id"]): {
                arm: args.fit_archive.worlds[str(w["world_id"])][arm]["utf8_sha256"]
                for arm in ARMS
            }
            for w in fit
        },
        "rust_cli_sha256": digest(args.portia_cli),
        "checkpoint_revision": REVISION,
        "compatibility": topology["compatibility"],
        "hook": "post_attention_layernorm",
        "scope": "permanent_static",
        "closed_target": "ABSTAIN",
        "open_target": "WRITE",
        "candidate_layers": list(LAYERS[1:]),
        "reader_layer": LAYERS[0],
        "failures": failures,
        "mode_first_token_ids": fit[0]["mode_first_token_ids"],
    }
    norms, marker, actuator = directions(args)
    read = obligations(17, marker, norms, states)
    try:
        reader_manifest = compile_slots(args, "reader", read, norms, topology)
    except RuntimeError as err:
        failures["reader"] = str(err)
        write(args.out_dir / "fit_failures.json", failures)
        freeze(args.out_dir, dict(**common, chosen_layer=None, curve={}, artifacts={}))
        return
    _, staged = measured(args, key, "fit", fit, "reader", reader_manifest, capture=True)
    candidates = {}
    for layer in LAYERS[1:]:
        name = f"candidate_{layer}"
        writer = obligations(layer, actuator, norms, staged, stock=states)
        try:
            manifest = compile_slots(
                args, name, read + writer, norms, topology, sham=True
            )
        except RuntimeError as err:
            failures[str(layer)] = str(err)
            write(args.out_dir / "fit_failures.json", failures)
            continue
        active, _ = measured(args, key, "fit", fit, name, manifest)
        placebo, _ = measured(
            args, key, "fit", fit, name + "_sham", manifest.with_name("sham.json")
        )
        report = comparison(base, active, placebo)
        write(manifest.parent / "fit_comparison.json", report)
        candidates[layer] = (report["min_fit_C"], manifest, writer)
    if not candidates:
        freeze(args.out_dir, dict(**common, chosen_layer=None, curve={}, artifacts={}))
        return
    site = max(sorted(candidates), key=lambda s: candidates[s][0])
    _, manifest, writer = candidates[site]
    writer_manifest = compile_slots(args, "writer_only", writer, norms, topology)
    full = json.loads(manifest.read_text())["permanent_static"]
    for source, layer in ((reader_manifest, 17), (writer_manifest, site)):
        if (
            json.loads(source.read_text())["permanent_static"][str(layer)]
            != full[str(layer)]
        ):
            raise ValueError(
                "an independently recompiled ablation differs from corresponding active physical slots"
            )
    paths = {
        "reader": reader_manifest,
        "writer": writer_manifest,
        "full": manifest,
        "sham": manifest.with_name("sham.json"),
    }
    freeze(
        args.out_dir,
        dict(
            **common,
            chosen_layer=site,
            curve={str(k): v[0] for k, v in candidates.items()},
            artifacts={
                n: {"path": str(p), "sha256": digest(p)} for n, p in paths.items()
            },
        ),
    )
