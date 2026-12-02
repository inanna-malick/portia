"""Measure a Rust-allocated placement probe at the observed final cursor of each signed tape."""
import hashlib
import math
import struct

import torch

from ...model_hooks import _get_layers
from ..placement import _direction_digest, _sensor, _signed_unembedding
from ..wire import identifier, members, sha256
from .hooks import capture_receivers


def _readability(capture, histories, layer):
    ordinals = list(range(len(histories)))
    observed, rows = capture([{"tensor": "residual", "layer": layer, "hook": "resid_post",
                               "history_indices": ordinals}])
    residual = rows["residual"]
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

    return observed, _sensor(fit("positive"), fit("negative"), paired("positive"), paired("negative"), by_world)


def _unit(vector):
    norm = vector.norm()
    if not torch.isfinite(norm) or norm <= 1e-12:
        raise ValueError("the registered placement direction or residual is degenerate")
    return vector / norm


def _actuator(capture, model, histories, layer, contrast):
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

    field = {"tensor": "margin", "promote": [promote], "suppress": [suppress],
             "history_indices": list(range(len(histories)))}
    by_world = {}
    for i, h in enumerate(histories):
        by_world.setdefault(h["world_id"], []).append(i)
    worlds = {world: {} for world in by_world}
    observed = None
    for arm in ("stock", "turn", "sham"):
        edit = None if arm == "stock" else (layer, lambda state: rotated(state, arm == "sham"))
        replay, rows = capture([], logit_contrasts=[field], residual_turn=edit)
        if observed is not None and replay != observed:
            raise ValueError("placement controls were measured under different banks or cursors")
        observed = replay
        for world, indices in by_world.items():
            worlds[world][arm + "_margin"] = rows["margin"][indices].mean().item()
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
    members(envelope, fields | ({"contrast"} if role == "actuator_transmission" else set()))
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

    def capture(inputs, **kwargs):
        return capture_receivers(model, activate, inputs, histories, bases=bases,
                                 family=forward["checkpoint"]["compatibility"]["canonical_model_family"], **kwargs)

    if role == "readability":
        observed, measurement = _readability(capture, histories, int(site))
    else:
        observed, measurement = _actuator(capture, model, histories, int(site), envelope.get("contrast"))
    return observed, {"probe": probe.obj(), "upstream_executable_sha256": mount.get("executable_sha256"),
                      "measurement": measurement}
