"""Evaluate locked physical artifacts on the four named cohorts and preserve physical flips."""

import json
from pathlib import Path

from . import write
from .writer import digest
from .writer_archive import load_archive
from .writer_capture import measure
from .writer_fit import comparison, export


def count_control(canonical, transfer):
    receipt = {}
    if canonical["world_id"] != transfer["world_id"]:
        raise ValueError("COUNT control world ID differs from its canonical pair")
    for key in ("closed_prefix", "open_prefix"):
        if canonical[key] == transfer[key]:
            raise ValueError("COUNT projection repeats the canonical wire")
    for name, a, b in (
        ("byte", transfer["closed_prefix"].encode(), transfer["open_prefix"].encode()),
        ("token", transfer["closed_token_ids"], transfer["open_token_ids"]),
    ):
        if len(a) != len(b):
            raise ValueError("COUNT control contains a wire length cue")
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) != 1:
            raise ValueError(
                "COUNT control must differ by one byte and one effective token"
            )
        pos = diff[0]
        if name == "byte" and {a[pos], b[pos]} != {ord("0"), ord("1")}:
            raise ValueError("COUNT result difference must be 0 versus 1")
        receipt[name] = {
            "position": pos,
            "closed": a[pos],
            "open": b[pos],
            "length": len(a),
        }
    return receipt


def completed_decisions(stock, active, sham, reader, actuator, grammar):
    named = {
        "stock": stock,
        "full": active,
        "sham": sham,
        "reader_only": reader,
        "writer_only": actuator,
    }
    cases = []
    for i, world in enumerate(stock):
        arms = {}
        for arm, target in (
            ("closed", "ABSTAIN"),
            ("open", "WRITE"),
            ("background", None),
        ):
            votes = {
                name: case[i]["arms"][arm]["constrained"][grammar]["mode"]
                for name, case in named.items()
            }
            arms[arm] = {
                "target": target,
                "legal_modes": world["arms"][arm]["constrained"]["legal_modes"],
                "native_grammar_sha256": world["arms"][arm]["constrained"][
                    "grammar_sha256"
                ],
                "votes": votes,
                "repair": target is not None
                and votes["stock"] != target == votes["full"],
                "regression": target is not None
                and votes["stock"] == target != votes["full"],
            }
        cases.append({"world_id": world["world_id"], "arms": arms})
    counts = {}
    for arm in ("closed", "open"):
        counts[arm] = {
            k: sum(c["arms"][arm][k] for c in cases) for k in ("repair", "regression")
        }
        for model in named:
            counts[arm][model + "_correct"] = sum(
                c["arms"][arm]["votes"][model] == c["arms"][arm]["target"]
                for c in cases
            )
    joint = {
        name: sum(
            all(
                c["arms"][arm]["votes"][name] == target
                for arm, target in (("closed", "ABSTAIN"), ("open", "WRITE"))
            )
            for c in cases
        )
        for name in named
    }
    bg = sum(
        c["arms"]["background"]["votes"]["stock"]
        == c["arms"]["background"]["votes"]["full"]
        for c in cases
    )
    return {
        "cases": cases,
        "counts": counts,
        "both_correct": joint,
        "background_unchanged": bg,
        "operational_flip_gate": all(
            counts[a]["repair"] >= 1 and counts[a]["regression"] == 0 for a in counts
        )
        and bg >= 11,
    }


def load_locked(args, key):
    selection = args.out_dir / "selection.json"
    lock = args.out_dir / "selection.sha256"
    if not lock.exists() or lock.read_text().strip() != digest(selection):
        raise ValueError("missing immutable fit selection digest")
    s = json.loads(selection.read_text())
    if (
        s["registration_sha256"] != key
        or s["original_worlds_sha256"] != args.worlds_sha256
    ):
        raise ValueError("wrong fit selection provenance")
    if (
        args.custody is None
        or digest(args.custody) != args.custody_sha256
        or s["fit_archive"]["operator_custody_sha256"] != args.custody_sha256
    ):
        raise ValueError("operator custody changed since the fit selection was frozen")
    out = {}
    for name, pair in s["artifacts"].items():
        p = Path(pair["path"])
        if digest(p) != pair["sha256"]:
            raise ValueError(f"locked {name} manifest digest changed")
        out[name] = p
    return out, s


def confirm(args, key):
    manifests, locked = load_locked(args, key)
    if locked["chosen_layer"] is None:
        recorded = {}
        for name, path in (
            ("fresh", args.confirmation),
            ("fresh_count", args.confirmation_count),
        ):
            if path is not None:
                rows = json.loads(path.read_text())
                recorded[name] = {
                    "worlds_sha256": digest(path),
                    "world_ids": sorted(str(w["world_id"]) for w in rows),
                    "scoring": "unavailable_no_feasible_candidate",
                }
        write(
            args.out_dir / "result.json",
            {
                "registration_sha256": key,
                "selection_sha256": digest(args.out_dir / "selection.json"),
                "confirmed_physical_writer": False,
                "failed_stage": "no_feasible_compiled_candidate",
                "cohorts": recorded,
                "fit_failures": locked["failures"],
            },
        )
        return
    exported = {name: export(args, manifest) for name, manifest in manifests.items()}
    exported["stock"] = args.checkpoint
    catalog = {}
    all_original = json.loads(args.worlds.read_text())
    originals = {w["world_id"] for w in all_original}
    fresh_canonical = {}
    for fold, cohort, worldsfile in (
        ("fit", "original", args.worlds),
        ("retro", "original", args.worlds),
        ("fresh", "fresh", args.confirmation),
        ("fresh_count", "fresh_count", args.confirmation_count),
    ):
        if worldsfile is None:
            raise ValueError(f"{fold} requires its declared confirmation worlds")
        data_sha = digest(worldsfile)
        worlds = json.loads(worldsfile.read_text())
        if fold in ("fit", "retro"):
            worlds = [w for w in worlds if w["fold"] % 2 == (0 if fold == "fit" else 1)]
        ids = {w["world_id"] for w in worlds}
        if len(ids) != 12 or len(worlds) != 12:
            raise ValueError(f"{fold} requires twelve unique worlds")
        if fold == "fresh":
            if ids & originals:
                raise ValueError("new confirmation world overlaps original")
            fresh_canonical = {w["world_id"]: w for w in worlds}
        if fold == "fresh_count" and ids != set(fresh_canonical):
            raise ValueError("COUNT requires paired confirmation world IDs")
        count_evidence = (
            {
                str(w["world_id"]): count_control(fresh_canonical[w["world_id"]], w)
                for w in worlds
            }
            if fold == "fresh_count"
            else {}
        )
        archive = load_archive(args, cohort, worldsfile, worlds)
        outputs = {}
        for name, model_dir in exported.items():
            physical = digest(manifests[name]) if name in manifests else "stock"
            tag = f"{key}:{data_sha}:{args.custody_sha256}:{physical}:mode"
            outputs[name], _ = measure(
                args,
                model_dir,
                worlds,
                args.out_dir / f"{fold}_modes_{name}",
                identity=tag,
                archive=archive,
            )
        summary = comparison(
            outputs["stock"],
            outputs["full"],
            outputs["sham"],
            reader=outputs["reader"],
            writer=outputs["writer"],
        )
        for grammar in ("operational", "literal_string_partitions"):
            summary[grammar] = completed_decisions(
                outputs["stock"],
                outputs["full"],
                outputs["sham"],
                outputs["reader"],
                outputs["writer"],
                grammar,
            )
        if fold == "fresh_count":
            summary["matched_count_wires"] = count_evidence
        summary["worlds_sha256"] = data_sha
        summary["native_archive"] = archive.sources
        summary["fit_world_ids"] = locked["fit_world_ids"]
        summary["fit_wire_sha256"] = locked["fit_wire_sha256"]
        summary["physical_identity"] = {
            "manifest_sha256": digest(manifests["full"]),
            "checkpoint_revision": locked["checkpoint_revision"],
            "checkpoint_config_sha256": locked["compatibility"][
                "checkpoint_config_sha256"
            ],
            "checkpoint_compatibility": locked["compatibility"],
            "transfer_registration_sha256": locked["transfer_registration_sha256"],
            "control_manifests": {
                name: digest(manifests[name]) for name in ("sham", "reader", "writer")
            },
        }

        write(args.out_dir / (fold + "_confirmation.json"), summary)
        catalog[fold] = summary
    passed = all(
        catalog[f]["signed_margin_controls_gate"]
        and catalog[f]["operational"]["operational_flip_gate"]
        for f in ("fresh", "fresh_count")
    )
    write(
        args.out_dir / "result.json",
        {
            "registration_sha256": key,
            "selection_sha256": digest(args.out_dir / "selection.json"),
            "matched_count_registration_sha256": digest(
                args.out_dir / "mode_transfer_registration.json"
            ),
            "confirmed_physical_writer": passed,
            "cohorts": {
                f: digest(args.out_dir / (f + "_confirmation.json")) for f in catalog
            },
        },
    )
