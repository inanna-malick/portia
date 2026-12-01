"""Hydrate and verify the exact bytes of a Fisher activation sidecar on CPU."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load as safetensors_load_bytes
from safetensors.torch import _getdtype as storage_torch_dtype
import torch

from portia_schemas._json import Field, parse_json


def _digest_tensor_header(digest, name, shape, dtype):
    for field in (name, str(tuple(shape)), str(dtype)):
        digest.update(field.encode() + b"\x00")


def tensors_content_sha256(tensors: dict[str, torch.Tensor]) -> str:
    """Bind the names, shapes, dtypes and exact bytes of the hydrated tensors."""
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        _digest_tensor_header(h, k, t.shape, t.dtype)
        h.update(t.numpy())
    return h.hexdigest()


def _tensor_blocks(source, start, end):
    """Yield original payload bytes in bounded positional reads from the verified descriptor."""
    for offset in range(start, end, 1 << 22):
        size = min(1 << 22, end - offset)
        block = os.pread(source.fileno(), size, offset)
        if len(block) != size:
            raise ValueError(f"Sidecar shortened while reading {source.name}")
        yield block


def _read_positional_sidecar(archive, source, before, prefix, header, expected_sha, keep_tensors, native_keys):
    """Decode exact positional reads, verifying the raw byte ranges behind the logical digest."""
    fields = {key: value for key, value in header.items() if key != "__metadata__"}
    keys = sorted(archive.keys())
    if set(fields) != set(keys):
        raise ValueError(f"Sidecar header changed while reading {source.name}")
    disk_order = sorted(keys, key=lambda key: fields[key]["data_offsets"])
    raw = hashlib.sha256(prefix)
    checkpoints = {}
    # Native F64 sidecars are already in logical name order and need only one pass.
    # For other layouts, save the running SHA at each range. Verify the *decoded*
    # bytes against that same range when visiting tensors in logical name order.
    shuffled = disk_order != keys
    cursor = 0
    for key in disk_order:
        start, end = fields[key]["data_offsets"]
        if start != cursor or not start <= end <= before.st_size - len(prefix):
            raise ValueError(f"Invalid sidecar offsets for {key}")
        cursor = end
        if shuffled:
            checkpoint = raw.copy()
            while source.tell() < len(prefix) + end:
                chunk = source.read(min(1 << 22, len(prefix) + end - source.tell()))
                if not chunk:
                    raise ValueError(f"Sidecar shortened while reading {source.name}")
                raw.update(chunk)
            checkpoints[key] = (checkpoint, raw.digest())
    if len(prefix) + cursor != before.st_size:
        raise ValueError(f"Sidecar data length changed while reading {source.name}")

    tensors = {}
    logical = hashlib.sha256()
    for key in keys:
        view = archive.get_slice(key)
        shape = tuple(view.get_shape())
        if list(shape) != fields[key]["shape"] or view.get_dtype() != fields[key]["dtype"]:
            raise ValueError(f"Sidecar header changed for {key}")
        start, end = fields[key]["data_offsets"]
        storage = storage_torch_dtype(view.get_dtype())
        if end - start != math.prod(shape) * storage.itemsize:
            raise ValueError(f"Sidecar byte range disagrees with the shape or dtype for {key}")
        target = storage if key in native_keys else torch.float32
        _digest_tensor_header(logical, key, shape, target)
        output = None
        if keep_tensors or key in native_keys:
            tensors[key] = torch.empty(shape, dtype=target)
            output = tensors[key].numpy().reshape(-1)
        try:
            numpy_storage = torch.empty(0, dtype=storage).numpy().dtype.newbyteorder("<")
        except TypeError:
            numpy_storage = None  # Torch-only source types such as BF16.
        numpy_target = torch.empty(0, dtype=target).numpy().dtype
        digest = checkpoints[key][0] if checkpoints else raw
        pos = 0
        for block in _tensor_blocks(source, len(prefix) + start, len(prefix) + end):
            digest.update(block)
            if numpy_storage is not None:
                # Match the original NumPy promotions, including float16 NaN payloads.
                values = np.asarray(np.frombuffer(block, dtype=numpy_storage), dtype=numpy_target)
            else:
                if sys.byteorder == "big" and storage.itemsize > 1:
                    block = np.frombuffer(block, f"<u{storage.itemsize}").byteswap().tobytes()
                values = torch.frombuffer(bytearray(block), dtype=storage).to(target).numpy()
            logical.update(values)
            if output is not None:
                output[pos:pos + len(values)] = values
            pos += len(values)
        if checkpoints and digest.digest() != checkpoints[key][1]:
            raise ValueError(f"Sidecar bytes changed while reading {key}")
    raw_hash = raw.hexdigest()
    if expected_sha and str(expected_sha).strip().lower() != raw_hash:
        raise ValueError(f"Sidecar SHA-256 mismatch for {source.name}: expected {expected_sha}, got {raw_hash}")
    return tensors, raw_hash, logical.hexdigest()


def read_activation_sidecar(path: Path, expected_sha, *, keep_tensors, native_keys):
    """Bind both digests to one open file. Returned tensors own their storage."""
    tensors = {}
    logical_hash = hashlib.sha256()
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        length = source.read(8)
        header_bytes = int.from_bytes(length, "little")
        if header_bytes > min(before.st_size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length for {path}")
        encoded = source.read(header_bytes)
        header = Field(parse_json(encoded, "safetensors header")).obj()

        # A concurrent path replacement must never put a different inode under the tensor decoder.
        fd_path = Path("/dev/fd") / str(source.fileno())
        archive = None
        if fd_path.exists():
            try:
                archive = safe_open(fd_path, framework="pt", device="cpu", backend="pread")
            except TypeError:
                pass  # Older safetensors releases have no positional backend.
        if archive is not None:
            with archive as reader:
                tensors, raw_hash, tensor_digest = _read_positional_sidecar(
                    reader, source, before, length + encoded, header, expected_sha, keep_tensors, native_keys)
        else:
            # Older decoders and platforms without fd paths share one immutable byte snapshot.
            source.seek(0)
            snapshot = source.read()
            raw_hash = hashlib.sha256(snapshot).hexdigest()
            if expected_sha and str(expected_sha).strip().lower() != raw_hash:
                raise ValueError(f"Sidecar SHA-256 mismatch for {path}: expected {expected_sha}, got {raw_hash}")
            if snapshot[:8 + header_bytes] != length + encoded:
                raise ValueError(f"Sidecar header changed while reading {path}")
            for key, arr in sorted(safetensors_load_bytes(snapshot).items()):
                dtype = None if key in native_keys else np.float32
                tensor = torch.from_numpy(np.asarray(arr, dtype=dtype))
                _digest_tensor_header(logical_hash, key, tensor.shape, tensor.dtype)
                logical_hash.update(tensor.numpy())
                if keep_tensors or key in native_keys:
                    tensors[key] = tensor
            tensor_digest = logical_hash.hexdigest()
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f"Sidecar changed while reading {path}")
    return tensors, header.get("__metadata__"), raw_hash, tensor_digest

def read_fit_inputs(path: Path, expected_sha: str, requested: set[str]):
    """Hash one open file and copy only named kernel operands, preserving their physical dtype."""
    from safetensors.torch import load

    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        descriptor = Path("/dev/fd") / str(source.fileno())
        if descriptor.exists():
            if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha:
                raise ValueError(f"input safetensors digest mismatch: {path}")
            with safe_open(descriptor, framework="pt", device="cpu") as reader:
                names = set(reader.keys())
                inputs = {name: reader.get_tensor(name).clone() for name in requested & names}
        else:
            raw = source.read()
            if hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ValueError(f"input safetensors digest mismatch: {path}")
            tensors = load(raw)
            names = set(tensors)
            inputs = {name: tensors[name] for name in requested & names}
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f"physical sidecar changed during numerical fit: {path}")
    return names, inputs
