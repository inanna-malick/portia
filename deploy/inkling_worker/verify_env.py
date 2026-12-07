#!/usr/bin/env python3
"""Build-time and boot-time environment verifier for the immutable `portia-inkling-worker` image."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
import shutil
import sys


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}={raw!r}")


def verify(*, check_cuda: bool = False, colab: bool = False) -> dict[str, object]:
    for mod in (
        "cachetools",
        "duckdb",
        "einops",
        "fastapi",
        "httpx",
        "huggingface_hub",
        "llguidance",
        "pyarrow",
        "safetensors",
        "transformers",
        "uvicorn",
    ):
        import_module(mod)

    import torch

    require_causal_conv1d = _env_flag("PORTIA_REQUIRE_CAUSAL_CONV1D", default=not colab)
    has_causal_conv1d_pkg = False
    try:
        import causal_conv1d  # noqa: F401

        has_causal_conv1d_pkg = True
    except ModuleNotFoundError:
        if require_causal_conv1d:
            raise

    from transformers.models.inkling2_loop import (  # noqa: F401
        Inkling2LoopForCausalLM,
        modeling_inkling2_loop as m_ink,
    )

    if not hasattr(torch, "_grouped_mm"):
        raise RuntimeError(f"torch {torch.__version__} lacks torch._grouped_mm")
    if not colab:
        if shutil.which("sshd") is None:
            raise RuntimeError("sshd binary missing from image (required for zero-apt dstack boot)")
        if shutil.which("tini") is None:
            raise RuntimeError("tini binary missing from image (required for PID-1 signal reaping)")
        for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            if os.environ.get(env_key) != "1":
                raise RuntimeError(f"Expected {env_key}=1, got {os.environ.get(env_key)!r}")

    causal_conv1d_fn = getattr(m_ink, "causal_conv1d_fn", None)
    has_causal_conv1d_fn = callable(causal_conv1d_fn)
    if require_causal_conv1d and not has_causal_conv1d_fn:
        raise RuntimeError("PORTIA_REQUIRE_CAUSAL_CONV1D=1 but modeling_inkling2_loop.causal_conv1d_fn is unavailable")

    report: dict[str, object] = {
        "ok": True,
        "colab": colab,
        "require_causal_conv1d": require_causal_conv1d,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "has_grouped_mm": True,
        "has_causal_conv1d_pkg": has_causal_conv1d_pkg,
        "has_causal_conv1d_fn": has_causal_conv1d_fn,
        "sshd": shutil.which("sshd"),
        "tini": shutil.which("tini"),
    }

    if check_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--cuda) but torch.cuda.is_available() is False")
        dev = torch.device("cuda:0")
        x = torch.arange(64, device=dev, dtype=torch.float32).reshape(1, 8, 8) / 64.0
        w = torch.arange(32, device=dev, dtype=torch.float32).reshape(8, 4) / 32.0
        expected = torch.nn.functional.conv1d(
            torch.nn.functional.pad(x, (3, 0)), w[:, None, :], groups=8
        )
        if has_causal_conv1d_fn:
            got = causal_conv1d_fn(x, w)
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["gpu_capability"] = list(torch.cuda.get_device_capability(0))

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imports", action="store_true", help="Verify imports & ABI at docker build time")
    parser.add_argument("--cuda", action="store_true", help="Verify live CUDA + causal-conv1d kernel on cuda:0")
    parser.add_argument(
        "--colab",
        action="store_true",
        help="Skip container-only sshd/tini/thread-env checks and make causal_conv1d optional unless PORTIA_REQUIRE_CAUSAL_CONV1D=1",
    )
    args = parser.parse_args(argv)
    report = verify(check_cuda=args.cuda and not args.imports, colab=args.colab)
    print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
