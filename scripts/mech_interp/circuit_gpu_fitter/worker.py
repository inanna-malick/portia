"""Execute a Rust-issued fit against the bytes named in its request."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISLNK
from tempfile import NamedTemporaryFile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from safetensors.torch import save

from .stages import fit_stage
from .wire import FitRequest
from ..activation_sidecar import read_fit_inputs
from worker_common.checkpoint.digests import compute_installed_substrate_sha256, installed_substrate_stamp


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
    vram_probes: OrderedDict[str, dict[str, torch.Tensor]] = field(default_factory=OrderedDict)
    w_u_top_cache: dict[int, torch.Tensor] = field(default_factory=dict)


def _entry_stamp(path, *, directory=False):
    def identity(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns

    try:
        link = path.lstat()
    except FileNotFoundError:
        return None
    symlink = S_ISLNK(link.st_mode)
    target = identity(path.stat() if symlink else link)
    return target[:2] if directory else target, identity(link) if symlink else None


@dataclass(frozen=True)
class _CheckpointFiles:
    root: Path
    stamp: tuple
    extra: tuple[Path, ...]

    @staticmethod
    def inventory(root, extra):
        return (
            _entry_stamp(root, directory=True), _entry_stamp(root / "chat_templates", directory=True),
            installed_substrate_stamp(root, bind_links=True), tuple(_entry_stamp(path) for path in extra),
        )

    @classmethod
    def bind(cls, root, extra=()):
        return cls(root, cls.inventory(root, extra), extra)

    def current(self):
        return self.stamp == self.inventory(self.root, self.extra)


class ResidentCheckpoint:
    """A serial fitter owns one physical model. Each forward scopes its overlay separately."""

    def __init__(self):
        self._loaded: _LoadedCheckpoint | None = None
        self._source: tuple[str, _CheckpointFiles] | None = None
        self._native: dict[tuple[Path, str, str], _CheckpointFiles] = {}

    def check_files(self, files, message):
        try:
            if files.current():
                return
        except (OSError, ValueError):
            pass
        self._source = None
        self._native.clear()
        self._loaded = None
        raise ValueError(message)

    def authenticate_source(self, source, expected_sha):
        """One full content proof per source root; stamps guard its resident lifetime."""
        if source is None:
            raise ValueError("complete installed checkpoint differs from the physical request")
        source = Path(source).resolve(strict=True)
        if self._source is not None and self._source[1].root == source:
            digest, files = self._source
            self.check_files(files, "complete installed checkpoint changed while resident")
            if digest != expected_sha:
                raise ValueError("complete installed checkpoint differs from the physical request")
            return files
        files = _CheckpointFiles.bind(source)
        digest = compute_installed_substrate_sha256(source)
        self.check_files(files, "complete installed checkpoint changed during authentication")
        if digest != expected_sha:
            raise ValueError("complete installed checkpoint differs from the physical request")
        self._native.clear()
        self._source = digest, files
        return files

    def authenticate_native(self, root, substrate_sha, executable_sha, pin_record, verify):
        """Bind one independent export proof to its source, executable and installed files."""
        key = root, substrate_sha, executable_sha
        if (files := self._native.get(key)) is None:
            files = _CheckpointFiles.bind(root, (root / "portia_export_receipt.json", pin_record))
            verify()
            self.check_files(files, "installed native checkpoint changed during authentication")
            self._native[key] = files
        else:
            self.check_files(files, "installed native checkpoint changed while resident")
        return files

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

    def w_u_top_cache(self) -> dict[int, torch.Tensor] | None:
        return None if self._loaded is None else self._loaded.w_u_top_cache

    def put_vram_probe(self, probe_sha256: str, tensors: dict[str, torch.Tensor], *, max_entries: int = 4) -> None:
        if self._loaded is None:
            raise ValueError("cannot cache VRAM micro_probe without a resident checkpoint")
        cache = self._loaded.vram_probes
        cache[probe_sha256] = {k: v.detach() for k, v in tensors.items()}
        cache.move_to_end(probe_sha256)
        while len(cache) > max_entries:
            cache.popitem(last=False)

    def get_vram_probe(self, probe_sha256: str) -> dict[str, torch.Tensor]:
        if self._loaded is None or probe_sha256 not in self._loaded.vram_probes:
            raise ValueError(f"resident checkpoint lacks cached VRAM micro_probe {probe_sha256!r}")
        self._loaded.vram_probes.move_to_end(probe_sha256)
        return self._loaded.vram_probes[probe_sha256]


def _atomic_write(path: Path, contents: bytes, *, before_publish=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
        temp = Path(sink.name)
        try:
            sink.write(contents)
            sink.flush()
            os.fsync(sink.fileno())
            sink.close()
            if before_publish is not None:
                before_publish()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _verify_json_sidecar_digest(sidecar) -> None:
    with sidecar.path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        raw = handle.read()
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns
    ):
        raise ValueError(f"sidecar changed during numerical fit: {sidecar.path}")
    if hashlib.sha256(raw).hexdigest() != sidecar.digest:
        raise ValueError(f"sidecar SHA-256 mismatch: {sidecar.path}")


def fit_request(request_path: Path, response_path: Path, *, checkpoint_path=None, device=None, resident=None):
    request_path, response_path = Path(request_path).resolve(), Path(response_path).resolve()
    request = FitRequest.open(request_path)
    tensor_files = [f for f in (request.capture, request.supplemental, request.operands) if f is not None]
    all_sidecars = [*tensor_files]
    if request.recurrent_shutter_request is not None:
        _verify_json_sidecar_digest(request.recurrent_shutter_request)
        all_sidecars.append(request.recurrent_shutter_request)
    protected = {request_path, *(file.path.resolve() for file in all_sidecars)}
    if response_path in protected:
        raise ValueError("a fitter output path aliases the request or a measured sidecar")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    physical = request.requires_model
    model = None
    models = None
    source = None
    if physical:
        models = resident if resident is not None else ResidentCheckpoint()
        source = models.authenticate_source(checkpoint_path, request.installed_substrate_sha256)
        if response_path.is_relative_to(source.root):
            raise ValueError("measurement output would overwrite a checkpoint")
        model = models.acquire(source.root, request.checkpoint, request.installed_substrate_sha256, device)
        models.check_files(source, "complete installed checkpoint changed during model load")

    available = {}
    requested = {name for stage in request.stages for name in stage.inputs.values()}
    names = set()
    for file in tensor_files:
        source_names, tensors = read_fit_inputs(file.path, file.digest, requested)
        duplicate = source_names & names
        if duplicate:
            raise ValueError(f"duplicate input keys across measured archives: {sorted(duplicate)}")
        available.update(tensors)
        names.update(source_names)

    if request.vram_probe_sha256 is not None:
        vram_tensors = models.get_vram_probe(request.vram_probe_sha256)
        duplicate = set(vram_tensors) & names
        if duplicate:
            raise ValueError(f"duplicate input keys across VRAM probe and measured archives: {sorted(duplicate)}")
        available.update({k: v for k, v in vram_tensors.items() if k in requested})
        names.update(vram_tensors.keys())

    if request.micro_probe is not None:
        from .stage_forward.micro_probe import execute_micro_probe_vram

        probe_tensors, _ = execute_micro_probe_vram(
            model, request.micro_probe, device=device, cached_w_u_top=models.w_u_top_cache()
        )
        duplicate = set(probe_tensors) & names
        if duplicate:
            raise ValueError(f"duplicate input keys across inline micro_probe and measured archives: {sorted(duplicate)}")
        available.update(probe_tensors)
        names.update(probe_tensors.keys())

    for stage in request.stages:
        missing, overlap = set(stage.inputs.values()) - names, set(stage.outputs.values()) & names
        if missing or overlap:
            raise ValueError(
                f"{stage.key}: unresolved inputs {sorted(missing)}, overwritten keys {sorted(overlap)}"
            )
        names.update(stage.outputs.values())

    coefficients, measurements = {}, {}
    wu_cache = models.w_u_top_cache() if models is not None else None
    if model is not None and wu_cache is not None:
        try:
            object.__setattr__(model, "_portia_w_u_top_cache", wu_cache)
        except Exception:
            pass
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
            export_stage = (
                stage.kernel.get("export_coefficients").boolean()
                if (stage.kernel.get("kind").text() == "micro_probe" and "export_coefficients" in stage.kernel.obj())
                else (stage.kernel.get("kind").text() != "micro_probe")
            )
            for role, tensor in output.items():
                if not tensor.numel() or (tensor.is_floating_point() and not torch.isfinite(tensor).all()):
                    raise ValueError(f"{stage.key}/{role}: empty or nonfinite fitted tensor")
                name = stage.outputs[role]
                available[name] = tensor.detach()
                if export_stage:
                    coefficients[name] = tensor.detach().to(device="cpu").contiguous().clone()
            measurements[stage.key] = {name: float(value) for name, value in metrics.items()}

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
    def verify_source():
        models.check_files(source, "complete installed checkpoint changed during physical fitting")

    response = json.dumps(result, allow_nan=False, sort_keys=True).encode("utf-8")
    before_publish = verify_source if physical else None
    _atomic_write(path, binary, before_publish=before_publish)
    _atomic_write(response_path, response, before_publish=before_publish)
    return result
