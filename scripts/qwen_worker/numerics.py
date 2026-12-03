"""Identify the loaded numerical producer without including host or process identity."""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

from worker_common.checkpoint import unwrap_text_backbone


_RECURRENT_OPS = (
    "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update",
)
_SDPA_SWITCHES = ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")


def _installed_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def _callable_chain(fn, device_type):
    """Follow Portia's device dispatch and HF's bound installed fallback."""
    chain = []
    seen = set()
    while callable(fn) and id(fn) not in seen:
        seen.add(id(fn))
        module = getattr(fn, "__module__", None) or type(fn).__module__
        name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
        entry = {"module": module, "symbol": name}
        if (code := getattr(fn, "__code__", None)) is not None:
            try:
                source = inspect.getsource(code)
            except (OSError, TypeError):
                pass
            else:
                entry["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        chain.append(entry)
        if isinstance(routes := getattr(fn, "_portia_numerical_dispatch", None), dict):
            fn = routes.get(device_type, routes["default"])
            continue
        # Transformers' installed-kernel decorator captures the implementation
        # it actually invokes. A distribution can be installed but not bound.
        cells = getattr(fn, "__closure__", None)
        if cells is not None and code is not None and "implementation" in code.co_freevars:
            fn = cells[code.co_freevars.index("implementation")].cell_contents
        else:
            fn = getattr(fn, "__wrapped__", None)
    return chain


def _cpu_hardware():
    fields = {"vendor_id", "cpu family", "model", "model name", "stepping", "CPU implementer",
              "CPU architecture", "CPU variant", "CPU part", "CPU revision"}
    try:
        info = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    except OSError:
        # An ISA such as arm64 without a processor model is not sufficient
        # evidence for sharing captures between machines.
        raise ValueError("CPU model unavailable")
    model = {}
    for line in info.splitlines():
        field, sep, val = line.partition(":")
        if sep and field.strip() in fields:
            model[field.strip()] = val.strip()
    if not model:
        raise ValueError("CPU model unavailable")
    return model


def _hardware(torch, device):
    if device.type == "cpu":
        return {
            "machine": platform.machine(), "cpu": _cpu_hardware(),
            "isa": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "mkldnn_deterministic": torch.backends.mkldnn.deterministic,
        }
    props = torch.cuda.get_device_properties(device)
    cuda, cudnn = torch.backends.cuda, torch.backends.cudnn
    return {
        "name": props.name, "compute_capability": [props.major, props.minor], "sms": props.multi_processor_count,
        "rocm_arch": getattr(props, "gcnArchName", None),
        "cuda": torch.version.cuda, "hip": torch.version.hip,
        "cudnn": {"version": cudnn.version(), "enabled": cudnn.enabled, "deterministic": cudnn.deterministic,
                  "benchmark": cudnn.benchmark, "tf32": cudnn.allow_tf32},
        "sdpa": {name: getattr(cuda, name)() for name in _SDPA_SWITCHES if callable(getattr(cuda, name, None))},
        "matmul": {name: getattr(cuda.matmul, name) for name in (
            "allow_tf32", "allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction",
        )},
    }


def _bound_flash2_callables(device, dtype):
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
    from .frontier.cache import native_flash2_supported

    if not native_flash2_supported(device, dtype):
        return None
    (dense, varlen, _, pad, unpad), _ = lazy_import_flash_attention("flash_attention_2")
    callables = {"dense": dense, "varlen": varlen, "pad": pad, "unpad": unpad}
    return callables if all(callable(fn) for fn in callables.values()) else None


def _numerical_backend(engine: Any) -> dict[str, Any] | None:
    model = getattr(engine, "model", None)
    torch = getattr(engine, "torch", None)
    device = getattr(engine, "device", None)
    if model is None or torch is None or getattr(device, "type", None) not in ("cpu", "cuda"):
        return None
    backbone = unwrap_text_backbone(model)
    config = getattr(backbone, "config", None)
    implementation = getattr(config, "_attn_implementation", None)
    hf = sys.modules.get(type(backbone).__module__)
    # Hub-kernel overrides can select a remote binary without distribution
    # metadata. Do not advertise a reusable identity for that case.
    if hf is None or not implementation or getattr(model, "_use_kernels", False):
        return None
    attention = hf.ALL_ATTENTION_FUNCTIONS.get_interface(implementation, hf.eager_attention_forward)
    recurrent = {}
    if "linear_attention" in (getattr(config, "layer_types", None) or ()):
        recurrent = {name: _callable_chain(getattr(hf, name, None), device.type) for name in _RECURRENT_OPS}
        if not all(recurrent.values()):
            return None
    attention_chain = _callable_chain(attention, device.type)
    actual_attention = {"implementation": implementation, "callable": attention_chain}
    if implementation == "flash_attention_2":
        dtype = backbone.embed_tokens.weight.dtype
        if (fa2 := _bound_flash2_callables(device, dtype)) is None:
            return None
        actual_attention["deterministic"] = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"
        actual_attention["bottom_right_causal"] = {
            name: _callable_chain(fn, device.type) for name, fn in fa2.items()
        }
    providers = {entry["module"].split(".", 1)[0] for chain in [attention_chain, *recurrent.values()] for entry in chain}
    packages = {"transformers"}
    if "fla" in providers:
        packages.update(("flash-linear-attention", "fla-core", "triton"))
    if "causal_conv1d" in providers:
        packages.add("causal-conv1d")
    if implementation.startswith("flash_attention") or providers & {"flash_attn", "flash_attn_interface"}:
        packages.update(("flash-attn", "flash-attn-3", "flash-attn-4"))
    return {
        "schema": "portia-qwen-numerical-backend-v1",
        "device": device.type, "hardware": _hardware(torch, device),
        "dtype": str(getattr(engine, "load_dtype", None)),
        "torch": str(torch.__version__), "torch_revision": torch.version.git_version,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "attention": actual_attention,
        "recurrent": recurrent, "packages": _installed_versions(packages),
    }


def numerical_backend_sha256(engine: Any) -> str | None:
    """Return a canonical physical fingerprint, or no shared identity if unmeasurable."""
    try:
        backend = _numerical_backend(engine)
        if backend is None:
            return None
        encoded = json.dumps(backend, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()
