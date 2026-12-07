"""Measure a Rust-selected stage on a locally installed stock model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save

from portia_schemas._json import Field, parse_json
from worker_common.banks import canonical_manifest_bank, resolve_declared_bank, resolve_fallback_bank_key
from worker_common.checkpoint.cli_binary import resolve_portia_cli_binary

from ..wire import identifier, members, sha256
from ..worker import ResidentCheckpoint, _atomic_write
from .batch import STAGE_BANK_ARITHMETIC
from .hooks import HOOKS, capture_receivers
from .intervention import load_bases, read_deflation_bases
from .mount import (StageBankSwitch, InstalledNative, Overlay, Substrate, acquisition_resolver,
                    apply_layer_a_dense_deltas, checked_exported_stage_mount, checked_stage_mount,
                    read_layer_a_dense_deltas, read_mount)
from .placement import measure_probe


def _read_request(path, checkpoint_path=None, *, placement_probe=False):
    raw = path.read_bytes()
    document = Field(parse_json(raw, path))
    if placement_probe:
        document.get("schema_version").one_of({"portia-stage-placement-probe-v1"})
        req = document.get("forward")
    else:
        req = document
    members(req, {"schema_version", "plan_sha256", "allocation_sha256", "checkpoint_config_sha256",
                  "installed_substrate_sha256", "stage_index", "pass", "mount", "placement",
                  "histories", "inputs", "checkpoint"},
            {"acquisition", "deflation_bases", "logit_contrasts", "layer_a_dense_deltas"})
    req.get("schema_version").one_of({"portia-stage-forward-v2"})
    for name in ("plan_sha256", "allocation_sha256", "checkpoint_config_sha256", "installed_substrate_sha256"):
        sha256(req.get(name))
    req.get("stage_index").uint()
    req.get("pass").one_of({"predecessors", "deployed"})
    mount = read_mount(req.get("mount"))
    resolve_bank = _projected_resolver(mount.manifest if isinstance(mount, Overlay) else None, req.get("placement"))
    checkpoint = req.get("checkpoint")
    members(checkpoint, {"compatibility", "revision"})
    identifier(checkpoint.get("revision"))
    compat = checkpoint.get("compatibility")
    sha256(compat.get("tokenizer_sha256"))
    if sha256(compat.get("checkpoint_config_sha256")) != req.get("checkpoint_config_sha256").value:
        raise ValueError("stage and fit checkpoint identities differ")
    compat.get("compute_dtype").one_of({"bfloat16", "float32", "float16"})
    resolve_origin = acquisition_resolver(req, checkpoint_path)
    for h in req.get("histories").items():
        members(h, {"world_id", "pack", "fold", "role", "spans"}, {"intervention"})
        identifier(h.get("world_id"))
        identifier(h.get("pack"))
        h.get("fold").one_of({"fit", "guard"})
        h.get("role").one_of({"positive", "negative", "background"})
        spans = list(h.get("spans").items())
        if not spans:
            h.fail("empty consumed history")
        previous = None
        for s in spans:
            members(s, {"requested_bank", "bank", "token_ids"})
            requested = canonical_manifest_bank(s.get("requested_bank").text())
            bank = canonical_manifest_bank(s.get("bank").text())
            if resolve_origin(requested) != bank:
                source = "acquisition" if "acquisition" in req.obj() else "stock"
                s.fail(f"registered source bank differs from the {source} worker resolver")
            if (requested, bank) == previous:
                s.fail("adjacent spans with the same request and effective bank must be coalesced")
            previous = (requested, bank)
            if not [i.uint(2**32 - 1) for i in s.get("token_ids").items()]:
                s.fail("empty token span")
    read_deflation_bases(req)
    read_layer_a_dense_deltas(req)
    count = len(req.get("histories").value)
    names = set()
    def register_output(field):
        name = identifier(field.get("tensor"))
        if name in names or name == "__metadata__":
            field.fail("invalid or duplicate stage tensor")
        names.add(name)
        if not [i.uint(count - 1) for i in field.get("history_indices").items()]:
            field.fail("stage output has no cursor histories")

    for field in req.get("inputs").items():
        members(field, {"tensor", "layer", "hook", "history_indices"})
        register_output(field)
        field.get("layer").uint()
        field.get("hook").one_of(HOOKS)
    for field in req.get("logit_contrasts", []).items():
        members(field, {"tensor", "promote", "suppress", "history_indices"}, {"target_margin"})
        if field.get("target_margin", 0).number() < 0:
            field.fail("native logit margin floor must be nonnegative")
        register_output(field)
        tokens = set()
        for side in ("promote", "suppress"):
            ids = [tid.uint(2**32 - 1) for tid in field.get(side).items()]
            if not ids or len(set(ids)) != len(ids) or tokens.intersection(ids):
                field.fail("logit contrast requires two nonempty, distinct, disjoint token lists")
            tokens.update(ids)
    if not names:
        req.fail("no stage outputs")
    return hashlib.sha256(raw).hexdigest(), document.obj(), mount, resolve_bank


def _projected_resolver(manifest, placement: Field):
    # An empty layer map is valid padding in a projection and mounts no hardware.
    bank_layers = (manifest or {}).get("banks", {})
    rec_layers = (manifest or {}).get("recurrent_span_gates", {})
    mlp_available = {bank for bank, layers in bank_layers.items() if any(layers.values())}
    rec_available = {
        bank for bank, layers in rec_layers.items() if isinstance(layers, dict) and any(layers.values())
    }
    available = mlp_available | rec_available
    kind = placement.get("kind").one_of({"permanent_static", "routed"})
    if kind == "permanent_static":
        members(placement, {"kind"})
        if available:
            placement.fail("permanent static placement cannot contain switched bank rows")
        return lambda requested: resolve_fallback_bank_key(requested, {})

    members(placement, {"kind", "bank_routing_plan"})
    route = placement.get("bank_routing_plan")
    members(route, {"protocol", "steered_banks", "declared_base_passthrough_banks"})
    route.get("protocol").one_of({"qwen_post_think_direct"})
    def banks(key):
        entries = [canonical_manifest_bank(item.text()) for item in route.get(key).items()]
        if len(set(entries)) != len(entries):
            route.get(key).fail("duplicate bank declaration")
        return frozenset(entries)
    steered, passthrough = banks("steered_banks"), banks("declared_base_passthrough_banks")
    if steered & passthrough or "Base" not in passthrough or not available <= steered:
        raise ValueError("stage rows and declared bank routing partition disagree")
    # The Rust planner authorizes a subset of the final groups for each intervention.
    # A bank whose groups are all absent in this arm physically resolves to stock.
    projected_passthrough = passthrough | (steered - available)
    return lambda requested: resolve_declared_bank(requested, available, steered, projected_passthrough)


def _rust_fingerprint(argv):
    call = subprocess.run([str(resolve_portia_cli_binary()), "fingerprint", *argv],
                          capture_output=True, text=True, check=False)
    if call.returncode:
        raise ValueError(f"physical stage fingerprint failed: {call.stderr.strip()}")
    return json.loads(call.stdout)


def _write_readback(directory, manifest):
    path = Path(directory) / "readback.json"
    path.write_text(json.dumps(manifest, allow_nan=False, separators=(",", ":")))
    return str(path)


def _fingerprint(checkpoint, manifest, native_path):
    # Rust is authoritative for float serde, shard selection and exported native provenance.
    with TemporaryDirectory(prefix="portia-stage-readback-") as tmp:
        argv = ["--stage-forward-checkpoint", str(checkpoint)]
        if manifest is not None:
            argv.extend(("--stage-forward-manifest", _write_readback(tmp, manifest)))
        if native_path is not None:
            argv.extend(("--stage-forward-native-checkpoint", str(native_path)))
        return _rust_fingerprint(argv)


def _executable_fingerprint(manifest):
    with TemporaryDirectory(prefix="portia-stage-readback-") as tmp:
        return sha256(Field(_rust_fingerprint(["--stage-executable", _write_readback(tmp, manifest)])))


def _observed_mount(receipt, mount: Substrate | Overlay, source_sha: str, source: Path):
    """Match the independent fingerprint against this arm before returning its observed identity."""
    fingerprint = Field(receipt)
    members(fingerprint, {"source_substrate_sha256", "source_config_sha256", "installed_substrate_sha256",
                          "checkpoint_config_sha256", "executable_sha256"})
    observed = sha256(fingerprint.get("installed_substrate_sha256"))
    source_config_sha = hashlib.sha256((source / "config.json").read_bytes()).hexdigest()
    if (sha256(fingerprint.get("source_substrate_sha256")) != source_sha
            or sha256(fingerprint.get("source_config_sha256")) != source_config_sha):
        raise ValueError("actual source checkpoint differs from the Rust allocation")
    realization = mount.realization if isinstance(mount, Overlay) else None
    if isinstance(realization, InstalledNative):
        expected_sha = realization.installed_substrate_sha256
        installed_config_sha = hashlib.sha256((realization.path / "config.json").read_bytes()).hexdigest()
    else:
        expected_sha = source_sha
        installed_config_sha = source_config_sha
    if observed != expected_sha or sha256(fingerprint.get("checkpoint_config_sha256")) != installed_config_sha:
        raise ValueError("actual installed checkpoint differs from the Rust allocation")
    executable = fingerprint.get("executable_sha256")
    return _mount_observation(mount, observed, None if executable.value is None else sha256(executable))


def _mount_observation(mount, installed_sha, executable_sha):
    if isinstance(mount, Substrate):
        if executable_sha is not None:
            raise ValueError("substrate observation unexpectedly reports a mounted executable")
        return {"kind": "substrate", "installed_substrate_sha256": installed_sha}
    if executable_sha != mount.executable_sha256:
        raise ValueError("mounted stage executable differs from the Rust allocation")
    return {"kind": "overlay", "groups": list(mount.groups), "executable_sha256": executable_sha,
            "installed_substrate_sha256": installed_sha}


def measure_stage(request_path, response_path, *, checkpoint_path, device=None, resident=None, placement_probe=False):
    request_path, response_path = Path(request_path).resolve(), Path(response_path).resolve()
    if checkpoint_path is None:
        raise ValueError("stage measurement requires a local checkpoint")
    checkpoint_path = Path(checkpoint_path).resolve(strict=True)
    digest, document, mount, resolve = _read_request(request_path, checkpoint_path, placement_probe=placement_probe)
    request = document["forward"] if placement_probe else document
    manifest = mount.manifest if isinstance(mount, Overlay) else None
    realization = mount.realization if isinstance(mount, Overlay) else None
    native_path = realization.path.resolve(strict=True) if isinstance(realization, InstalledNative) else None
    basis_paths = {Path(path).resolve(strict=True) for path in request.get("deflation_bases", {}).values()}
    if response_path in {request_path, *basis_paths} or any(response_path.is_relative_to(p) for p in (checkpoint_path, native_path) if p):
        raise ValueError("measurement output would overwrite a request operand or checkpoint")
    expected_source = request["installed_substrate_sha256"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models = resident if resident is not None else ResidentCheckpoint()
    source = models.authenticate_source(checkpoint_path, expected_source)
    pin_record = native_path.parent / "portia_stage_pin_projection.json" if native_path is not None else None
    private_pin = pin_record is not None and pin_record.exists()
    native_files = None
    installed_sha = realization.installed_substrate_sha256 if native_path is not None else expected_source

    def verify_export(executable):
        return _observed_mount(_fingerprint(source.root, executable, native_path), mount, expected_source, source.root)

    if private_pin:
        # Rust reopens the private capture and fit operands. Their transitive
        # inputs are not represented by the export directory's file inventory.
        observed = verify_export(manifest)
    elif manifest is not None:
        if native_path is None and any(manifest.get(key) for key in ("pin_intents", "vocab_patches", "softcapped_swiglu")):
            raise ValueError("stock native export required to realize recurrent or vocabulary operands")
        observed = _mount_observation(mount, installed_sha, _executable_fingerprint(manifest))
        if native_path is not None:
            native_files = models.authenticate_native(
                native_path, installed_sha, mount.executable_sha256, pin_record, lambda: verify_export(manifest),
            )
    else:
        observed = _mount_observation(mount, installed_sha, None)

    def check_files(moment):
        models.check_files(source, f"complete installed checkpoint changed {moment}")
        if native_files is not None:
            models.check_files(native_files, f"installed native checkpoint changed {moment}")

    model = models.acquire(source.root, request["checkpoint"], installed_sha,
                           device, native_path=native_path)
    check_files("during model load")
    from mech_interp.model_hooks import _get_layers

    dense_deltas = request.get("layer_a_dense_deltas", ())
    if dense_deltas and manifest is not None and manifest.get("native_slot_replacements"):
        native_layers = {int(rep["layer_index"]) for rep in manifest["native_slot_replacements"]}
        for d_spec in dense_deltas:
            tname = d_spec["tensor_name"]
            if ".mlp." in tname and any(f".layers.{l}.mlp." in tname for l in native_layers):
                raise ValueError("layer_a_dense_deltas cannot overlap native_slot_replacements on the same MLP")
    apply_mount = checked_exported_stage_mount if native_path is not None else checked_stage_mount
    with torch.inference_mode(), apply_layer_a_dense_deltas(model, dense_deltas), apply_mount(model, manifest) as (activate, readback):
        bases = load_bases(request, model.get_input_embeddings().weight.shape[1])
        mounted = StageBankSwitch.projected(activate, resolve, manifest, layers=_get_layers(model))

        if placement_probe:
            histories, observation = measure_probe(Field(document), model, mounted, request, bases, observed)
        else:
            histories, rows = capture_receivers(model, mounted, request["inputs"], request["histories"], bases=bases,
                                               family=request["checkpoint"]["compatibility"]["canonical_model_family"],
                                               logit_contrasts=request.get("logit_contrasts", []))
        if private_pin:
            observed_mount = verify_export(readback)
        else:
            observed_mount = _mount_observation(mount, installed_sha,
                                                _executable_fingerprint(readback) if readback is not None else None)
    result = dict(request_sha256=digest, mount=observed_mount, histories=histories,
                  bank_arithmetic=STAGE_BANK_ARITHMETIC)
    sidecar = None
    if placement_probe:
        result.update(schema_version="portia-stage-placement-result-v1", observation=observation)
    else:
        encoded = save(rows)
        sidecar_sha = hashlib.sha256(encoded).hexdigest()
        sidecar = response_path.with_name(f"{sidecar_sha}.stage.safetensors")
        if sidecar in {request_path, response_path, *basis_paths}:
            raise ValueError("receiver sidecar aliases the request or response")
        result.update(schema_version="portia-stage-forward-result-v2", sidecar={"path": sidecar.name, "sha256": sidecar_sha})

    def before_publish():
        check_files("during stage measurement")

    response = json.dumps(result, allow_nan=False).encode()
    if sidecar is not None:
        _atomic_write(sidecar, encoded, before_publish=before_publish)
    _atomic_write(response_path, response, before_publish=before_publish)
    return result
