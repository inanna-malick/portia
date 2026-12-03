"""Execute a Rust-issued fit against the bytes named in its request."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors.torch import save

from .stages import fit_stage
from .wire import FitRequest
from ..activation_sidecar import read_fit_inputs


def _verify_checkpoint_identity(checkpoint: Path | None, identity: dict):
    from worker_common.checkpoint import (
        compute_framed_tokenizer_sha256,
        compute_rust_parity_checkpoint_config_sha256,
    )

    if checkpoint is None or not checkpoint.is_dir():
        raise ValueError("physical attention/transport fits require a local checkpoint directory")
    checkpoint = checkpoint.resolve()
    compat = identity["compatibility"]
    if compute_rust_parity_checkpoint_config_sha256(checkpoint) != compat["checkpoint_config_sha256"]:
        raise ValueError("local checkpoint bytes do not match the fit request")
    if compute_framed_tokenizer_sha256(checkpoint) != compat["tokenizer_sha256"]:
        raise ValueError("local checkpoint tokenizer does not match the fit request")
    if checkpoint.parent.name == "snapshots" and checkpoint.name != identity["revision"]:
        raise ValueError("local snapshot revision does not match the fit request")


def _load_model(checkpoint: Path | None, identity: dict, device: torch.device):
    _verify_checkpoint_identity(checkpoint, identity)
    model = _load_local_model(checkpoint, identity["compatibility"]["compute_dtype"], device)
    revision = getattr(model.config, "_commit_hash", None)
    if revision is not None and revision != identity["revision"]:
        raise ValueError("loaded checkpoint revision does not match the fit request")
    return model


def _load_local_model(checkpoint: Path, compute_dtype: str, device: torch.device):
    from transformers import AutoModelForCausalLM
    from worker_common.checkpoint import _verify_pretrained_loading_info
    from worker_common.checkpoint.loading import _install_fast_qwen35_kernels_if_available

    _install_fast_qwen35_kernels_if_available()
    model, diagnostics = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=getattr(torch, compute_dtype),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
    )
    _verify_pretrained_loading_info(model, diagnostics)
    return model.eval().to(device)


@dataclass
class _LoadedCheckpoint:
    substrate_sha256: str
    identity: dict
    device: torch.device
    model: torch.nn.Module


class ResidentCheckpoint:
    """A serial fitter owns one physical model. Each forward scopes its overlay separately."""

    def __init__(self):
        self._loaded: _LoadedCheckpoint | None = None

    def acquire(self, source, identity, substrate_sha256, device, *, native_path=None):
        if self._loaded is not None:
            if (self._loaded.substrate_sha256 == substrate_sha256
                    and self._loaded.identity == identity and self._loaded.device == device):
                _verify_checkpoint_identity(source, identity)
                return self._loaded.model
            # Release all references, including cyclic HF modules, before loading the next host.
            old_device = self._loaded.device
            self._loaded = None
            gc.collect()
            if old_device.type == "cuda":
                with torch.cuda.device(old_device):
                    torch.cuda.empty_cache()
        if native_path is None:
            model = _load_model(source, identity, device)
        else:
            _verify_checkpoint_identity(source, identity)
            model = _load_local_model(native_path, identity["compatibility"]["compute_dtype"], device)
        self._loaded = _LoadedCheckpoint(substrate_sha256, identity, device, model)
        return model


def _atomic_write(path: Path, contents: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
        temp = Path(sink.name)
        try:
            sink.write(contents)
            sink.flush()
            os.fsync(sink.fileno())
            sink.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def fit_request(request_path: Path, response_path: Path, *, checkpoint_path=None, device=None, resident=None):
    request_path, response_path = Path(request_path).resolve(), Path(response_path).resolve()
    request = FitRequest.open(request_path)
    files = [f for f in (request.capture, request.supplemental, request.operands) if f is not None]
    protected = {request_path, *(file.path.resolve() for file in files)}
    if response_path in protected:
        raise ValueError("a fitter output path aliases the request or a measured sidecar")
    available = {}
    requested = {name for stage in request.stages for name in stage.inputs.values()}
    names = set()
    for file in files:
        source_names, tensors = read_fit_inputs(file.path, file.digest, requested)
        duplicate = source_names & names
        if duplicate:
            raise ValueError(f"duplicate input keys across measured archives: {sorted(duplicate)}")
        available.update(tensors)
        names.update(source_names)
    for stage in request.stages:
        missing, overlap = set(stage.inputs.values()) - names, set(stage.outputs.values()) & names
        if missing or overlap:
            raise ValueError(
                f"{stage.key}: unresolved inputs {sorted(missing)}, overwritten keys {sorted(overlap)}"
            )
        names.update(stage.outputs.values())

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    physical = any(
        s.kernel.get("kind").value in {"laminar_transport", "nope_relational_bridge"} for s in request.stages
    )
    model = None
    if physical:
        from worker_common.checkpoint import compute_installed_substrate_sha256

        if (
            checkpoint_path is None
            or compute_installed_substrate_sha256(checkpoint_path) != request.installed_substrate_sha256
        ):
            raise ValueError("complete installed checkpoint differs from the physical fit request")
        models = resident if resident is not None else ResidentCheckpoint()
        model = models.acquire(checkpoint_path, request.checkpoint, request.installed_substrate_sha256, device)
    coefficients, measurements = {}, {}
    with torch.no_grad(), torch.device(device):
        for stage in request.stages:
            inputs = {role: available[name].to(device) for role, name in stage.inputs.items()}
            if any(t.is_floating_point() and not torch.isfinite(t).all() for t in inputs.values()):
                raise ValueError(f"{stage.key}: nonfinite physical input")
            output, metrics = fit_stage(stage, inputs, model)
            if output.keys() != stage.outputs.keys():
                raise ValueError(f"{stage.key}: planned output roles differ from fitted tensor roles")
            if not metrics or not all(math.isfinite(float(value)) for value in metrics.values()):
                raise ValueError(f"{stage.key}: missing or nonfinite numerical measurements")
            for role, tensor in output.items():
                if not tensor.numel() or not torch.isfinite(tensor).all():
                    raise ValueError(f"{stage.key}/{role}: empty or nonfinite fitted tensor")
                name = stage.outputs[role]
                available[name] = tensor.detach()
                coefficients[name] = tensor.detach().to(device="cpu").contiguous().clone()
            measurements[stage.key] = {name: float(value) for name, value in metrics.items()}

    if physical and compute_installed_substrate_sha256(checkpoint_path) != request.installed_substrate_sha256:
        raise ValueError("complete installed checkpoint changed during physical fitting")
    binary = save(coefficients)
    digest = hashlib.sha256(binary).hexdigest()
    path = response_path.parent / f"coefficients-{digest}.safetensors"
    if path.resolve() in protected | {response_path}:
        raise ValueError("coefficient archive aliases another request path")
    result = {
        "schema_version": "portia-circuit-fit-response-v1",
        "request_sha256": request.raw_sha256,
        "coefficients": {"path": path.name, "sha256": digest},
        "measurements": measurements,
    }
    _atomic_write(path, binary)
    _atomic_write(response_path, json.dumps(result, allow_nan=False, sort_keys=True).encode("utf-8"))
    return result
