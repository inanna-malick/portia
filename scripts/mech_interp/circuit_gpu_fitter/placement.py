"""Reduce same-cursor measurements for the allocations enumerated by the Rust placement solver."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load
from portia_schemas._json import Field, parse_json

from .wire import members
from .worker import _atomic_write, _load_model


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _bound(root, binding):
    path = (root / binding["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("physical placement input escapes its capture directory")
    raw = path.read_bytes()
    if _digest(raw) != binding["sha256"]:
        raise ValueError(f"physical placement input digest mismatch: {path}")
    return raw


def _reference_paths(root, value):
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield (root / value["path"]).resolve()
        else:
            for entry in value.values():
                yield from _reference_paths(root, entry)
    elif isinstance(value, list):
        for entry in value:
            yield from _reference_paths(root, entry)


def _matrix(tensors, name, count, device):
    matrix = tensors[name].to(device=device, dtype=torch.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != count
        or matrix.shape[1] == 0
        or not torch.isfinite(matrix).all()
    ):
        raise ValueError(f"expected one finite physical vector per world at {name!r}")
    return matrix


def _hash_string(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("expected SHA-256 of a physical input")
    return value


def _direction_digest(direction):
    return _digest(direction.cpu().numpy().astype("<f8").tobytes())


def _signed_unembedding(table, promote, suppress):
    if promote == suppress or any(type(i) is not int or not 0 <= i < table.shape[0] for i in (promote, suppress)):
        raise ValueError("invalid signed token contrast on the installed checkpoint")
    direction = table[promote].detach().double() - table[suppress].detach().double()
    norm = direction.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("physical unembedding contrast is degenerate")
    return direction / norm


class DegenerateSensorReadout(ValueError):
    """The registered physical site provides no identifiable Fit direction."""


def _sensor(fit_pos, fit_neg, pos, neg, world_ids):
    if pos.shape != neg.shape or fit_pos.shape[1] != fit_neg.shape[1] or pos.shape[1] != fit_pos.shape[1]:
        raise ValueError("paired sensor captures do not share a residual width")
    mean_pos, mean_neg = fit_pos.mean(0), fit_neg.mean(0)
    center = torch.cat((fit_pos - mean_pos, fit_neg - mean_neg))
    # The pseudoinverse of the fit-only within-class covariance acts in its measured row span.
    # SVD of the rectangular fit matrix avoids a residual-width squared allocation.
    _, singular, vh = torch.linalg.svd(center, full_matrices=False)
    tol = singular.max() * torch.finfo(center.dtype).eps * max(center.shape)
    keep = singular > tol
    if not torch.any(keep):
        raise DegenerateSensorReadout("fit worlds have no within-class sensor variation")
    basis = vh[keep]
    readout = ((basis @ (mean_pos - mean_neg)) / singular[keep].square()) @ basis
    norm = readout.norm()
    if not torch.isfinite(norm):
        raise ValueError("nonfinite signed sensor readout")
    if norm <= 0:
        raise DegenerateSensorReadout("fit worlds have no identifiable signed sensor readout")
    readout = readout / norm
    positive, negative = (pos @ readout).tolist(), (neg @ readout).tolist()
    return {
        "kind": "readability",
        "readout_sha256": _direction_digest(readout),
        "worlds": {
            w: {"positive_projection": p, "negative_projection": n}
            for w, p, n in zip(world_ids, positive, negative, strict=True)
        },
    }


def _motor(root, tensors, captured, world_ids, device, unembedding):
    angle = captured["angle_rad"]
    promote, suppress = captured["promote_token"], captured["suppress_token"]
    if not math.isclose(angle, math.radians(4), rel_tol=0, abs_tol=1e-8):
        raise ValueError("invalid physical actuator angle")
    readout_sha = _direction_digest(_signed_unembedding(unembedding, promote, suppress))
    if readout_sha != captured["readout_sha256"]:
        raise ValueError("compiled actuator targets a different signed checkpoint readout")
    outputs = {}
    artifacts = set()
    cursors = None
    for arm in ("stock", "turn", "sham"):
        observed = captured[arm]
        arm_cursors = [_hash_string(value) for value in observed["cursor_sha256"]]
        if (
            len(arm_cursors) != len(world_ids)
            or len(set(arm_cursors)) != len(world_ids)
            or cursors is not None
            and arm_cursors != cursors
        ):
            raise ValueError("physical actuator controls used different world cursors")
        cursors = arm_cursors
        identity = _bound(root, observed["executable"])
        artifact_hash = _digest(identity)
        if artifact_hash in artifacts:
            raise ValueError(
                "stock, compiled actuator and matched sham must be distinct executables"
            )
        artifacts.add(artifact_hash)
        if arm == "turn":
            motor_sha = artifact_hash
        logits = _matrix(tensors, observed["logits"], len(world_ids), device)
        if logits.shape[1] != unembedding.shape[0]:
            raise ValueError(
                "captured logits differ from the installed word table width"
            )
        outputs[arm + "_margin"] = (logits[:, promote] - logits[:, suppress]).tolist()
    return {
        "kind": "actuator_transmission",
        "angle_rad": angle,
        "promote_token": promote,
        "suppress_token": suppress,
        "readout_sha256": readout_sha,
        "motor_executable_sha256": motor_sha,
        "worlds": {
            world: {key: values[i] for key, values in outputs.items()}
            for i, world in enumerate(world_ids)
        },
    }


def _placement_cohorts(root, observed, checkpoint, probes):
    source = Field(observed["source"])
    if source.get("checkpoint_revision").text() != checkpoint["revision"]:
        source.fail("placement checkpoint revision mismatch")
    hook = source.get("hook").one_of({"resid_pre", "resid_post", "pre_mlp_normalized"})
    rules = {probe["rule"] for probe in probes}
    fields = {"worlds_sha256", "registration_sha256", "fit_worlds", "guard_worlds"}
    scoped = "rule_cohorts" in source.obj()
    members(source, {"checkpoint_revision", "hook"} | ({"rule_cohorts"} if scoped else fields))
    registrations = observed["registration"]
    corpora = observed["worlds"]
    if scoped:
        cohorts = source.get("rule_cohorts").obj()
        if not rules or cohorts.keys() != rules or Field(registrations).obj().keys() != rules or Field(corpora).obj().keys() != rules:
            source.fail("placement cohorts, registrations and corpora must cover exactly the requested rules")
    else:
        cohorts = {None: source.obj()}

    folds = {}
    sampled = {}
    for rule, cohort in cohorts.items():
        if scoped:
            members(Field(cohort), fields)
        registered = _bound(root, registrations[rule] if scoped else registrations)
        corpus = _bound(root, corpora[rule] if scoped else corpora)
        if _digest(registered) != cohort["registration_sha256"] or _digest(corpus) != cohort["worlds_sha256"]:
            raise ValueError("placement registration or corpus bytes differ from the operator capture")
        fit, guard = cohort["fit_worlds"], cohort["guard_worlds"]
        if any(not isinstance(side, list) or not side or any(not isinstance(w, str) or not w.strip() for w in side)
               for side in (fit, guard)) or len(set(fit + guard)) != len(fit) + len(guard):
            raise ValueError("invalid or overlapping physical world folds")
        required = {"schema": "portia.placement.registration.v2", "hook": hook, "checkpoint_revision": checkpoint["revision"],
                    "checkpoint_compatibility": checkpoint["compatibility"], "worlds_sha256": cohort["worlds_sha256"]}
        if scoped:
            required.update(rule=rule, fit_worlds=fit, guard_worlds=guard)
        registration = Field(parse_json(registered, f"placement registration {rule!r}")).obj()
        if any(registration.get(key) != value for key, value in required.items()):
            raise ValueError("registered rule, folds, hook, checkpoint or world archive differs from measurements")
        for fold, ids in (("fit", fit), ("guard", guard)):
            if any(folds.setdefault(world, fold) != fold for world in ids):
                raise ValueError("a placement world crosses folds between rules")
        sampled[rule] = (fit, set(fit + guard))
    return sampled if scoped else dict.fromkeys(rules, sampled[None])


def measure_placement(
    request_path: Path,
    response_path: Path,
    capture_path: Path,
    *,
    checkpoint_path=None,
    device=None,
):
    """Emit PlacementMeasurements for Rust replay using a signed sidecar of installed-arm captures."""
    request_path, response_path, capture_path = map(
        Path, (request_path, response_path, capture_path)
    )
    if response_path.exists():
        raise ValueError(
            "measurement output already exists; choose a fresh destination"
        )
    req_raw = request_path.read_bytes()
    req = parse_json(req_raw, request_path)
    observed = parse_json(capture_path.read_bytes(), capture_path)
    protected = {
        request_path.resolve(),
        capture_path.resolve(),
        *_reference_paths(capture_path.parent, observed),
    }
    for run in observed.get("runs", {}).values():
        protected.update(
            _reference_paths(
                capture_path.parent, json.loads(_bound(capture_path.parent, run))
            )
        )
    if response_path.resolve() in protected:
        raise ValueError("measurement output aliases its request or physical inputs")
    if (
        req["schema_version"] != "portia-placement-measurement-request-v1"
        or observed["request_sha256"] != _digest(req_raw)
        or observed["checkpoint"] != req["checkpoint"]
    ):
        raise ValueError(
            "capture belongs to a different checkpoint or Rust placement request"
        )
    if observed["schema_version"] == "portia-placement-installed-guards-v2":
        result = confirmation_from_runs(capture_path)
        if (
            result["checkpoint_compatibility"] != req["checkpoint"]["compatibility"]
            or result["checkpoint_revision"] != req["checkpoint"]["revision"]
        ):
            raise ValueError(
                "installed confirmation checkpoint differs from the Rust request"
            )
        _atomic_write(
            Path(response_path),
            json.dumps(result, allow_nan=False, separators=(",", ":")).encode(),
        )
        return result
    if observed["schema_version"] != "portia-placement-capture-v1":
        raise ValueError("unknown physical placement capture schema")
    root = capture_path.parent
    probes = req["candidates"]["probes"]
    cohorts = _placement_cohorts(root, observed, req["checkpoint"], probes)
    tensors = load(_bound(root, observed["sidecar"]))
    observations = []
    unembedding = None
    for probe, sample in zip(probes, observed["probes"], strict=True):
        if sample["probe"] != probe:
            raise ValueError(
                "captured measurement differs from its allocated site, role or predecessors"
            )
        upstream = sample["upstream_executable"]
        if bool(probe["predecessor_groups"]) != (upstream is not None):
            raise ValueError("placement capture lacks its exact causal precursor")
        upstream_hash = (
            _digest(_bound(root, upstream)) if upstream is not None else None
        )
        ids = sample["world_ids"]
        fit, worlds = cohorts[probe["rule"]]
        if len(ids) != len(worlds) or set(ids) != worlds:
            raise ValueError("physical rows do not match registered world IDs")
        data = sample["measurement"]
        if probe["role"] == "readability" and data["kind"] == "readability":
            pos, neg = (
                _matrix(tensors, data[key], len(ids), device)
                for key in ("positive", "negative")
            )
            index = {world: i for i, world in enumerate(ids)}
            fit_indices = [index[w] for w in fit]
            measured = _sensor(pos[fit_indices], neg[fit_indices], pos, neg, ids)
        elif (
            probe["role"] == "actuator_transmission"
            and data["kind"] == "actuator_transmission"
        ):
            if unembedding is None:
                model = _load_model(
                    checkpoint_path, req["checkpoint"], torch.device(device or "cpu")
                )
                unembedding = model.get_output_embeddings().weight
            measured = _motor(root, tensors, data, ids, device, unembedding)
        else:
            raise ValueError("physical probe context has no matching measurement")
        observations.append(
            {
                "probe": probe,
                "upstream_executable_sha256": upstream_hash,
                "measurement": measured,
            }
        )
    result = {
        "source": observed["source"],
        "topology": req["topology"],
        "observations": observations,
    }
    _atomic_write(
        Path(response_path),
        json.dumps(result, allow_nan=False, separators=(",", ":")).encode(),
    )
    return result


def confirmation_from_runs(capture_path):
    """Join four independently recorded installed-arm executions at identical native guard cursors."""
    root = Path(capture_path).parent
    capture = json.loads(Path(capture_path).read_bytes())
    if capture["schema_version"] != "portia-placement-installed-guards-v2":
        raise ValueError("unknown installed-arm capture")
    roles = ("stock", "installed", "sham", "ablated")
    registration_bytes = _bound(root, capture["registration"])
    registered = json.loads(registration_bytes)
    runs = {key: json.loads(_bound(root, capture["runs"][key])) for key in roles}
    identities = {}
    for key, run in runs.items():
        if key == "stock":
            # Stock has no cartridge. Its native run identifies the complete installed base.
            identities[key] = _hash_string(run["installed_substrate_sha256"])
        else:
            raw = _bound(root, run["manifest"])
            identities[key] = _digest(raw)
            cartridge = json.loads(raw)
            if (
                run["manifest_sha256"] != identities[key]
                or cartridge["checkpoint_compatibility"]
                != run["checkpoint_compatibility"]
                or cartridge["header"]["checkpoint_revision"]
                != run["checkpoint_revision"]
            ):
                raise ValueError("physical arm uses a different installed cartridge")
            mount = run["mount"]
            if (
                mount["kind"] == "dynamic_banks"
                and mount["replay_sha256"] != cartridge["bank_release"]["replay_sha256"]
            ):
                raise ValueError(
                    "physical dynamic arm uses a different routing executable"
                )
            active = runs["installed"]["mount"]
            if mount["kind"] != active["kind"] or set(mount["banks"]) != set(
                active["banks"]
            ):
                raise ValueError(
                    "physical arm was executed under a different mounting policy"
                )
        if (
            run["schema_version"] != "portia-placement-native-run-v2"
            or run["arm"] != key
            or run["registration_sha256"] != _digest(registration_bytes)
        ):
            raise ValueError("unbound physical control execution")
        for field in (
            "checkpoint_compatibility",
            "checkpoint_revision",
            "installed_substrate_sha256",
        ):
            if run[field] != runs["installed"][field]:
                raise ValueError(
                    "control execution differs from the installed source checkpoint"
                )
        if set(run["stages"]) != set(registered["stages"]):
            raise ValueError("native execution did not grade every registered stage")
    if len(set(identities.values())) != len(identities):
        raise ValueError("physical controls reuse a manifest")
    installed = runs["installed"]
    if (
        registered["schema"] != "portia.placement.registration.v2"
        or registered["checkpoint_compatibility"]
        != installed["checkpoint_compatibility"]
        or registered["checkpoint_revision"] != installed["checkpoint_revision"]
    ):
        raise ValueError("native guards differ from the registered checkpoint")
    manifest = json.loads(_bound(root, installed["manifest"]))
    profile = manifest["placement_profile"]
    selection = profile["feasible"][profile["selected"]]
    stages = {}
    for stage in registered["stages"]:
        rows = {key: runs[key]["stages"][stage] for key in roles}
        worlds = rows["installed"]
        if not worlds or any(set(row) != set(worlds) for row in rows.values()):
            raise ValueError("physical control does not cover the same guard worlds")
        stages[stage] = {}
        for world in worlds:
            observations = {key: rows[key][world] for key in roles}
            b = [observations[key]["background"] for key in roles]
            if len({v["cursor_sha256"] for v in b}) != 1:
                raise ValueError("controls used different background cursors")
            trials = []
            for samples in zip(
                *(observations[key]["trials"] for key in roles), strict=True
            ):
                stock, active, sham, ablation = samples
                if len({item["cursor_sha256"] for item in samples}) != 1 or any(
                    item["target"] != active["target"]
                    or item["grader"] != active["grader"]
                    for item in samples
                ):
                    raise ValueError(
                        "native controls used different target, grade or cursor"
                    )
                kind = active["target"]["kind"]
                if kind != active["grader"]["kind"]:
                    raise ValueError("native scoring method differs from its target")
                if kind == "habit":
                    verdicts = {
                        "stock_pass": stock["outcome"],
                        "installed_pass": active["outcome"],
                    }
                else:
                    verdicts = {
                        "stock": stock["outcome"],
                        "installed": active["outcome"],
                    }
                trials.append(
                    {
                        "cursor_sha256": active["cursor_sha256"],
                        "target": active["target"],
                        "grade": {**active["grader"], **verdicts},
                        **{
                            key + "_margin": row["margin"]
                            for key, row in zip(
                                ("stock", "installed", "sham", "ablated"),
                                samples,
                                strict=True,
                            )
                        },
                    }
                )
            stages[stage][world] = {
                "background": {
                    "cursor_sha256": b[1]["cursor_sha256"],
                    "stock": b[0]["margin"],
                    "installed": b[1]["margin"],
                    "stock_outcome": b[0]["outcome"],
                    "installed_outcome": b[1]["outcome"],
                },
                "trials": trials,
            }
    if selection["allocation_sha256"] != installed["allocation_sha256"]:
        raise ValueError(
            "guard execution was measured on a different physical allocation"
        )
    return {
        "schema": "portia.placement.confirmation.v2",
        "candidate_sha256": identities["installed"],
        "sham_manifest_sha256": identities["sham"],
        "ablated_manifest_sha256": identities["ablated"],
        "registration_sha256": _digest(registration_bytes),
        "stages": stages,
        "plan_sha256": manifest["compilation"]["plan_sha256"],
        "request_sha256": manifest["compilation"]["numerical"]["request_sha256"],
        **{
            k: installed[k]
            for k in (
                "checkpoint_revision",
                "checkpoint_compatibility",
                "installed_substrate_sha256",
                "allocation_sha256",
                "mount",
            )
        },
    }
