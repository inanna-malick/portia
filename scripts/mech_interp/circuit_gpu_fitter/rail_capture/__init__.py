"""Measure a Rust-issued rail grid on its stock baseline and installed producer."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import fcntl
import struct
from tempfile import TemporaryDirectory

import numpy as np
import torch
from portia_schemas._json import Field, parse_json
from worker_common.checkpoint import _verify_pretrained_loading_info, unwrap_text_backbone
from worker_common.checkpoint.digests import compute_installed_substrate

from ..wire import members


def _json(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _checked_request(raw: bytes, path: Path) -> dict:
    f = Field(parse_json(raw, path))
    members(f, {
        "schema_version", "baseline", "producer", "layer", "effective_vocab", "physical_vocab",
        "hidden_size", "guard_input_ids", "consumer_prefixes", "frame", "producer_slot_lo",
        "probe_count", "amplitude", "guard",
    })
    f.get("schema_version").one_of(["portia-rail-capture-v1"])
    vocab = f.get("effective_vocab").uint(2**32)
    if vocab < 2 or f.get("physical_vocab").uint() < vocab or not f.get("hidden_size").uint():
        raise ValueError("invalid physical/effective vocabulary or hidden size")
    if not f.get("layer").uint() or not f.get("probe_count").uint() or f.get("amplitude").number() <= 0:
        raise ValueError("invalid rail layer, probe count or gain")
    f.get("producer_slot_lo").uint()
    guard = f.get("guard")
    kind = guard.get("kind").one_of(["whole_model", "disarm_installed_readout"])
    members(guard, {"kind"} if kind == "whole_model" else {"kind", "slot"})
    if kind == "disarm_installed_readout":
        guard.get("slot").text()
    f.get("frame").obj()
    prefixes = [tuple(t.uint(vocab - 1) for t in p.items()) for p in f.get("consumer_prefixes").items()]
    if len(prefixes) < 2 or prefixes[0] or len(set(prefixes)) != len(prefixes):
        raise ValueError("rail grid requires a cold prefix and distinct warm prefixes")
    guards = [t.uint(vocab - 1) for t in f.get("guard_input_ids").items()]
    if not 0 < len(guards) <= 256 or guards != sorted(set(guards)):
        raise ValueError("invalid registered output guard cursors")
    if f.get("baseline").obj() == f.get("producer").obj():
        raise ValueError("the rail baseline and producer have the same inventory")
    return f.obj()


def _header(metadata, shapes):
    info = {"__metadata__": metadata}
    offsets = {}
    end = 0
    for name, shape in shapes.items():
        offsets[name] = end
        end += 2 * math.prod(shape)
        info[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offsets[name], end]}
    encoded = _json(info).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded, offsets, end


def _bf16_rows(tensor: torch.Tensor, count: int, width: int):
    if tensor.shape != (count, width) or tensor.dtype != torch.bfloat16:
        raise ValueError(f"expected stock BF16 rows [{count},{width}], got {tensor.dtype} {tensor.shape}")
    if not torch.isfinite(tensor).all().item():
        raise ValueError("nonfinite stock capture")
    return tensor.detach().contiguous().cpu().view(torch.uint16).numpy()


@torch.inference_mode()
def _measure(checkpoint, device, request, arrays, *, producer):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=False, local_files_only=True)
    loader = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model, diagnostics = loader.from_pretrained(
        checkpoint, config=config, dtype=torch.bfloat16, output_loading_info=True,
        trust_remote_code=False, local_files_only=True, use_safetensors=True,
    )
    _verify_pretrained_loading_info(model, diagnostics)
    model.eval().to(device)
    vocab, hidden = request["physical_vocab"], request["hidden_size"]
    if tuple(model.get_input_embeddings().weight.shape) != (vocab, hidden):
        raise ValueError("stock embedding geometry differs from the rail request")
    receiver = unwrap_text_backbone(model).layers[request["layer"]].input_layernorm
    captured = []
    def capture_last(_module, _inputs, out):
        captured.append(out[:, -1, :])

    hook = receiver.register_forward_hook(capture_last) if producer else None
    guard = request["guard"]
    disarmed = None
    if guard["kind"] == "disarm_installed_readout":
        host = request["baseline"].get("recurrent_host")
        if not host or host != request["producer"].get("recurrent_host"):
            raise ValueError("rail control lacks the same installed native host on both arms")
        slots = [s for s in host["slots"] if s["slot"] == guard["slot"] and s["layer"] == request["layer"]]
        if len(slots) != 1:
            raise ValueError("rail control requires exactly the nominated private readout")
        disarmed = slots[0]
    guards = request["guard_input_ids"]
    registered = set(guards)
    # Run identical guard batches on both models; other IDs only supply the
    # consumer table. Each row starts with the complete registered prefix.
    groups = [(guards, True)]
    if producer:
        groups.append(([t for t in range(request["effective_vocab"]) if t not in registered], False))
    logits = arrays["producer_guard_logits" if producer else "base_guard_logits"]
    try:
        for prefix_index, prefix in enumerate(request["consumer_prefixes"]):
            for ids, is_guard in groups:
                for start in range(0, len(ids), 16):
                    batch = ids[start:start + 16]
                    tokens = torch.tensor([prefix + [t] for t in batch], dtype=torch.long, device=device)
                    captured.clear()
                    if producer or disarmed is None:
                        output = model(input_ids=tokens, use_cache=False, logits_to_keep=1)
                    if producer:
                        if len(captured) != 1:
                            raise ValueError("stock consumer normalization did not fire exactly once")
                        arrays["consumer"][prefix_index, batch] = _bf16_rows(captured[0], len(batch), hidden)
                    if is_guard:
                        if disarmed is not None:
                            from ..stage_forward.shutter import suppress_recurrent_output
                            # Measure the carrier's unintended output on both arms.
                            # Full control activations above and sealed signed
                            # shutter responses use the unmodified target head.
                            with suppress_recurrent_output(model, disarmed):
                                output = model(input_ids=tokens, use_cache=False, logits_to_keep=1)
                        row = prefix_index * len(guards) + start
                        logits[row:row + len(batch)] = _bf16_rows(output.logits[:, -1, :], len(batch), vocab)
                    del output
    finally:
        if hook is not None:
            hook.remove()


def _ordered_guard(request, arrays):
    digest = hashlib.sha256(b"portia.rail.guard.bf16.v1")
    guards = request["guard_input_ids"]
    for p, prefix in enumerate(request["consumer_prefixes"]):
        prefix_bytes = struct.pack("<Q", len(prefix)) + np.asarray(prefix, dtype="<u4").tobytes()
        for g, token in enumerate(guards):
            row = p * len(guards) + g
            digest.update(prefix_bytes)
            digest.update(struct.pack("<I", token))
            digest.update(arrays["consumer"][p, token])
            digest.update(arrays["base_guard_logits"][row])
            digest.update(arrays["producer_guard_logits"][row])
    return digest.hexdigest()


def capture_rail(request_path: Path, response_path: Path, *, baseline: Path, producer: Path, device=None):
    if producer is None:
        raise ValueError("--rail-baseline requires an installed producer --checkpoint")
    raw = request_path.read_bytes()
    request = _checked_request(raw, request_path)
    for role, checkpoint in [("baseline", baseline), ("producer", producer)]:
        if compute_installed_substrate(checkpoint) != request[role]:
            raise ValueError(f"local {role} checkpoint inventory differs from the rail request")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("rail capture requires native BF16 support")
    prefixes, guards = request["consumer_prefixes"], request["guard_input_ids"]
    guard_shape = [len(prefixes) * len(guards), request["physical_vocab"]]
    shapes = {
        "consumer": [len(prefixes), request["effective_vocab"], request["hidden_size"]],
        "base_guard_logits": guard_shape, "producer_guard_logits": guard_shape,
    }
    request_sha = hashlib.sha256(raw).hexdigest()
    metadata = {
        "guard": _json(request["guard"]),
        "producer_sha256": request["producer"]["sha256"],
        "baseline_sha256": request["baseline"]["sha256"],
        "prefixes": _json(prefixes), "consumer_layer": str(request["layer"]),
        "guard_input_ids": _json(guards), "request_sha256": request_sha,
        "ordered_guard_sha256": "0" * 64,
    }
    header, offsets, size = _header(metadata, shapes)
    if response_path.exists():
        raise FileExistsError(response_path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=response_path.parent) as temp:
        payload = Path(temp) / "capture"
        with payload.open("w+b") as stream:
            stream.write(header)
            stream.truncate(len(header) + size)
            stream.flush()
            with mmap.mmap(stream.fileno(), 0) as mapped:
                arrays = {
                    key: np.ndarray(shape, dtype="<u2", buffer=mapped, offset=len(header) + offsets[key])
                    for key, shape in shapes.items()
                }
                for role, checkpoint in [("baseline", baseline), ("producer", producer)]:
                    _measure(checkpoint, device, request, arrays, producer=role == "producer")
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if compute_installed_substrate(checkpoint) != request[role]:
                        raise ValueError(f"{role} checkpoint changed during capture")
                metadata["ordered_guard_sha256"] = _ordered_guard(request, arrays)
                mapped[:len(header)] = _header(metadata, shapes)[0]
                arrays.clear()
                mapped.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            capture_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        sidecar = response_path.with_name(f"{response_path.stem}.{capture_sha}.safetensors")
        witness = {key: request[key] for key in ("guard", "frame", "producer_slot_lo", "probe_count", "amplitude", "consumer_prefixes")}
        witness.update(producer=request["producer"], baseline=request["baseline"], request_sha256=request_sha,
                       capture_file=sidecar.name, capture_sha256=capture_sha)
        receipt = Path(temp) / "receipt"
        with receipt.open("wb") as stream:
            stream.write(_json(witness).encode())
            stream.flush()
            os.fsync(stream.fileno())
        # Publish immutable capture bytes first. A retry can reuse a fully
        # written capture left between the two links by a process interruption.
        directory = os.open(response_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            if response_path.exists():
                raise FileExistsError(response_path)
            try:
                os.link(payload, sidecar)
                created = True
            except FileExistsError:
                if sidecar.is_symlink() or not sidecar.is_file():
                    raise ValueError("rail capture path must name an immutable regular file")
                with sidecar.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != capture_sha:
                        raise ValueError("existing rail capture contradicts its content address")
                created = False
            try:
                os.link(receipt, response_path)
            except OSError:
                if created:
                    sidecar.unlink()
                raise
            os.fsync(directory)
        finally:
            os.close(directory)
