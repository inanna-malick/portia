"""Measure a Rust-allocated placement probe at the observed final cursor of each signed tape."""
from functools import partial
import hashlib
import math
import struct

import torch
from worker_common.banks import _clone_past_key_values

from ...model_hooks import _get_layers
from ..placement import DegenerateSensorReadout, _direction_digest, _sensor, _signed_unembedding
from ..wire import identifier, members, sha256
from .batch import resolve_stage_batch_size
from .hooks import capture_actuator_arms, capture_receivers, forkable_text_model, observed_prefix
from .suffix_replay import ACTUATOR_ARMS, ActuatorTurns


def _paired_sensor(residual, histories, pairs):
    """Match the staged semantic reader's equal-world direction and per-pair Guard."""
    if len(set(pairs)) != len(pairs) or set().union(*map(set, pairs)) != set(range(len(histories))):
        raise ValueError("incomplete or duplicate semantic sensor pairs")
    residual = residual.double()
    if not torch.isfinite(residual).all():
        raise ValueError("nonfinite semantic sensor residual")
    by_world = {}
    for p, n in pairs:
        positive, negative = histories[p], histories[n]
        identity = (positive["fold"], positive["world_id"], positive["pack"])
        if (positive["role"], negative["role"]) != ("positive", "negative") or identity != (
            negative["fold"], negative["world_id"], negative["pack"]
        ):
            raise ValueError("semantic sensor pair crosses a role, fold, pack or world")
        by_world.setdefault(identity, []).append(residual[p] - residual[n])
    fit = [torch.stack(deltas).mean(0) for (fold, _, _), deltas in sorted(by_world.items()) if fold == "fit"]
    direction = torch.stack(fit).mean(0)
    norm = direction.norm()
    if not torch.isfinite(norm):
        raise ValueError("nonfinite paired sensor readout")
    if norm <= 0:
        return {"kind": "degenerate_readability"}
    direction /= norm
    worlds = {}
    for (fold, world, _), deltas in by_world.items():
        values = torch.stack(deltas) @ direction
        projection = (values.min() if fold == "guard" else values.mean()).item()
        if world in worlds or not math.isfinite(projection):
            raise ValueError("invalid paired sensor world projection")
        worlds[world] = {"positive_projection": projection, "negative_projection": 0.0}
    return {"kind": "paired_readability", "readout_sha256": _direction_digest(direction), "worlds": worlds}


def _readability(capture, histories, layer, pairs):
    ordinals = list(range(len(histories)))
    hook = "residual_after_attention" if pairs else "resid_post"
    observed, rows = capture([{"tensor": "residual", "layer": layer, "hook": hook,
                               "history_indices": ordinals}])
    residual = rows["residual"]
    if pairs:
        return observed, _paired_sensor(residual, histories, pairs)
    roles = {"positive", "negative"}
    by_world = {}
    for i, history in enumerate(histories):
        role = history["role"]
        if role not in roles:
            raise ValueError("sensor placement requires signed positive and negative cursors")
        by_world.setdefault(history["world_id"], {}).setdefault(role, []).append(i)
    if any(indices.keys() != roles for indices in by_world.values()):
        raise ValueError("sensor placement lacks a paired contrast on a registered world")

    def fit(role):
        return residual[[i for i, h in enumerate(histories) if h["fold"] == "fit" and h["role"] == role]]

    def paired(role):
        return torch.stack([residual[labels[role]].mean(0) for labels in by_world.values()])

    try:
        return observed, _sensor(fit("positive"), fit("negative"), paired("positive"), paired("negative"), by_world)
    except DegenerateSensorReadout:
        return observed, {"kind": "degenerate_readability"}


def _unit(vector):
    norm = vector.norm()
    if not torch.isfinite(norm) or norm <= 1e-12:
        raise ValueError("the registered placement direction or residual is degenerate")
    return vector / norm


def _actuator(capture, model, activate, histories, layer, contrast, *, capture_suffix=None):
    members(contrast, {"promote", "suppress"})
    table = model.get_output_embeddings().weight
    promote, suppress = (contrast.get(side).uint(table.shape[0] - 1) for side in ("promote", "suppress"))
    if any(h["role"] != "positive" for h in histories):
        raise ValueError("actuator placement requires positive target cursors")
    direction = _signed_unembedding(table, promote, suppress)
    angle = math.radians(4)
    readout = _direction_digest(direction)
    program = b"portia.placement.resid_post.signed_tangent.v1\0" + struct.pack("<Qd", layer, angle)
    motor_sha = hashlib.sha256(program + bytes.fromhex(readout)).hexdigest()

    def rotated(row, sham):
        residual = row.double()
        axis = _unit(residual)
        tangent = _unit(direction - direction.dot(axis) * axis)
        if sham:
            # Pick the coordinate furthest from the residual/target plane, then remove both
            # components. This has the same angle and norm as the signed turn at this cursor.
            seed = torch.zeros_like(axis)
            seed[(axis.square() + tangent.square()).argmin()] = 1
            tangent = _unit(seed - seed.dot(axis) * axis - seed.dot(tangent) * tangent)
        return (math.cos(angle) * residual + math.sin(angle) * residual.norm() * tangent).to(row.dtype)

    observed, samples = [], {}
    forkable = forkable_text_model(model)
    if forkable:
        resolve_stage_batch_size(next(model.parameters()).device)
        field_all = {
            "tensor": "margin",
            "promote": [promote],
            "suppress": [suppress],
            "history_indices": list(range(len(histories))),
        }
        measured = capture_suffix(field_all, ActuatorTurns(layer, rotated)) if capture_suffix is not None else None
        if measured is None:
            control, by_arm = None, {}
            for arm in ACTUATOR_ARMS:
                edit = None if arm == "stock" else (layer, lambda state, sham=(arm == "sham"): rotated(state, sham))
                replay, rows = capture([], histories, logit_contrasts=[field_all], residual_turn=edit)
                if control is not None and control != replay:
                    raise ValueError("placement controls were measured under different banks or cursors")
                control = replay
                by_arm[arm] = rows["margin"]
            measured = control, by_arm
        observed, by_arm = measured
        for arm, margins in by_arm.items():
            for i, history in enumerate(histories):
                samples.setdefault(history["world_id"], {}).setdefault(arm + "_margin", []).append(margins[i])
    else:
        field = {"tensor": "margin", "promote": [promote], "suppress": [suppress], "history_indices": [0]}
        for history in histories:
            tail, prefix, cache = history, [], None
            spans = history["spans"]
            if forkable and history.get("intervention") is None and len(spans) > 1:
                prefix, cache = observed_prefix(model, activate, spans[:-1])
                tail = {**history, "spans": spans[-1:]}
            world = samples.setdefault(history["world_id"], {})
            control = None
            for arm in ACTUATOR_ARMS:
                edit = None if arm == "stock" else (layer, lambda state, sham=(arm == "sham"): rotated(state, sham))
                initial = cache if arm == "sham" else _clone_past_key_values(cache)
                (replay,), rows = capture([], [tail], logit_contrasts=[field], residual_turn=edit, initial_cache=initial)
                del initial
                if control is not None and control != replay:
                    raise ValueError("placement controls were measured under different banks or cursors")
                control = replay
                world.setdefault(arm + "_margin", []).append(rows["margin"][0])
            observed.append({**control, "spans": prefix + control["spans"]})
    worlds = {world: {arm: torch.stack(rows).mean().item() for arm, rows in controls.items()}
              for world, controls in samples.items()}
    return observed, {"kind": "actuator_transmission", "readout_sha256": readout,
                      "motor_executable_sha256": motor_sha, "angle_rad": angle,
                      "promote_token": promote, "suppress_token": suppress, "worlds": worlds}


def measure_probe(envelope, model, activate, forward, bases, mount):
    probe = envelope.get("probe")
    members(probe, {"rule", "site", "role", "allocation_sha256", "predecessor_groups"})
    identifier(probe.get("rule"))
    sha256(probe.get("allocation_sha256"))
    role = probe.get("role").one_of({"readability", "actuator_transmission"})
    fields = {"schema_version", "probe", "forward", "history_indices"}
    if role == "actuator_transmission":
        members(envelope, fields | {"contrast"})
    else:
        members(envelope, fields, {"semantic_pairs"})
    groups = [i.uint() for i in probe.get("predecessor_groups").items()]
    site = probe.get("site").text()
    if groups != mount.get("groups", []) or forward["pass"] != "predecessors":
        raise ValueError("placement probe differs from the mounted causal predecessor groups")
    if not site.isascii() or not site.isdecimal() or str(int(site)) != site or int(site) >= len(_get_layers(model)):
        raise ValueError("placement probe must name a physical layer on the resident checkpoint")
    indices = [i.uint(len(forward["histories"]) - 1) for i in envelope.get("history_indices").items()]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("placement requires distinct registered history ordinals")
    histories = [forward["histories"][i] for i in indices]
    folds = {fold: {h["world_id"] for h in histories if h["fold"] == fold} for fold in ("fit", "guard")}
    if not all(folds.values()) or folds["fit"] & folds["guard"]:
        raise ValueError("placement requires disjoint inhabited fit and guard worlds")

    def capture(inputs, selected=histories, **kwargs):
        return capture_receivers(model, activate, inputs, selected, bases=bases,
                                 family=forward["checkpoint"]["compatibility"]["canonical_model_family"], **kwargs)

    if role == "readability":
        pairs = [tuple(i.uint(len(histories) - 1) for i in pair.items())
                 for pair in envelope.get("semantic_pairs", []).items()]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("semantic sensor requires pairs of signed cursors")
        observed, measurement = _readability(capture, histories, int(site), pairs)
    else:
        observed, measurement = _actuator(
            capture, model, activate, histories, int(site), envelope.get("contrast"),
            capture_suffix=partial(capture_actuator_arms, model, activate, histories),
        )
    return observed, {"probe": probe.obj(), "upstream_executable_sha256": mount.get("executable_sha256"),
                      "measurement": measurement}
