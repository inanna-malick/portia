"""Bounded checkpoint shard and tokenizer fingerprints."""
from __future__ import annotations

from pathlib import Path
from stat import S_ISLNK
from typing import Any

from .. import checkpoint as _pkg


_SHARD_SAMPLE_WINDOW_BYTES: int = 64 * 1024

def _read_validated_safetensors_header_bytes(path: Path) -> tuple[int, bytes]:
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (hdr_len,) = _pkg.struct.unpack("<Q", prefix)
        if hdr_len == 0 or hdr_len > 100 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header payload in {path}")
    parsed = _pkg.json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")
    return 8 + int(hdr_len), hdr_bytes


def _hash_safetensors_payload_window(hasher: Any, shard_name: str, path: Path) -> None:
    payload_offset, hdr = _pkg._read_validated_safetensors_header_bytes(path)
    file_len = int(path.stat().st_size)
    sample_len = min(max(0, file_len - payload_offset), _pkg._SHARD_SAMPLE_WINDOW_BYTES)
    with path.open("rb") as fh:
        fh.seek(payload_offset)
        head_buf = fh.read(sample_len)
        fh.seek(max(0, file_len - sample_len))
        tail_buf = fh.read(sample_len)
    if len(head_buf) != sample_len or len(tail_buf) != sample_len:
        raise ValueError(f"Short read while sampling safetensors shard {path}")
    hasher.update(b"\0shard_sample\0")
    hasher.update(shard_name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(file_len.to_bytes(8, "little", signed=False))
    hasher.update(hdr)
    hasher.update(head_buf)
    hasher.update(tail_buf)


def compute_config_json_sha256(snapshot_dir: Path | str | None) -> str:
    """Raw lowercase hex SHA-256 of `config.json` bytes (`phase2_coupler_lock.md` §2.1)."""
    if snapshot_dir is None:
        return ""
    cfg_path = _pkg.Path(snapshot_dir) / "config.json"
    if not cfg_path.is_file():
        return ""
    return _pkg.hashlib.sha256(cfg_path.read_bytes()).hexdigest()


def compute_framed_tokenizer_sha256(snapshot_dir: Path | str | None) -> str:
    """Lowercase hex SHA-256 over framed `<filename>\\0<raw_bytes>\\0` across
    the tokenizer files followed by standalone Jinja templates (`shard_hash.rs` parity)."""
    if snapshot_dir is None:
        return ""
    sdir = _pkg.Path(snapshot_dir)
    if not sdir.is_dir():
        return ""
    tok_hasher = _pkg.hashlib.sha256()
    found_tok = False
    named = sorted(p.relative_to(sdir).as_posix() for p in (sdir / "chat_templates").glob("*.jinja") if p.is_file())
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", *named):
        p = sdir / name
        if p.is_file():
            found_tok |= name in ("tokenizer.json", "tokenizer_config.json")
            tok_hasher.update(name.encode("utf-8"))
            tok_hasher.update(b"\0")
            tok_hasher.update(p.read_bytes())
            tok_hasher.update(b"\0")
    return tok_hasher.hexdigest() if found_tok else ""


def indexed_shards(index_path: Path, index_bytes: bytes) -> set[str]:
    index = _pkg.json.loads(index_bytes.decode("utf-8"))
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights or not isinstance(index.get("metadata", {}), dict):
        raise ValueError(f"Invalid weight index in {index_path}")
    names = set()
    for name in weights.values():
        if not isinstance(name, str) or not name.endswith(".safetensors") or any(
            char in name for char in ("/", "\\", "\0", ":", "..")
        ):
            raise ValueError(f"Invalid safetensors shard filename {name!r} in {index_path}")
        names.add(name)
    for name in names:
        if not (index_path.parent / name).is_file():
            raise FileNotFoundError(f"Missing safetensors weight shard {name!r} referenced by {index_path}")
    return names


def compute_rust_parity_checkpoint_config_sha256(snapshot_dir: Path | str | None) -> str:
    """Exact byte-for-byte parity with Rust `shard_hash.rs::compute_snapshot_compatibility_key`."""
    if snapshot_dir is None:
        return ""
    sdir = _pkg.Path(snapshot_dir)
    cfg_path = sdir / "config.json"
    if not sdir.is_dir() or not cfg_path.is_file():
        return ""
    cfg_hasher = _pkg.hashlib.sha256()
    cfg_hasher.update(b"config.json\0")
    cfg_hasher.update(cfg_path.read_bytes())

    index_path = sdir / "model.safetensors.index.json"
    single_shard = sdir / "model.safetensors"
    required_shards: set[str] = set()
    if index_path.is_file():
        index_bytes = index_path.read_bytes()
        required_shards = indexed_shards(index_path, index_bytes)
        cfg_hasher.update(b"\0model.safetensors.index.json\0")
        cfg_hasher.update(index_bytes)
    elif single_shard.is_file():
        _, hdr_bytes = _pkg._read_validated_safetensors_header_bytes(single_shard)
        cfg_hasher.update(b"\0model.safetensors:header\0")
        cfg_hasher.update(hdr_bytes)
    else:
        return ""

    shard_names = sorted(
        {p.name for p in sdir.iterdir() if p.is_file() and p.name.endswith(".safetensors")} | required_shards
    )
    for shard_name in shard_names:
        _pkg._hash_safetensors_payload_window(cfg_hasher, shard_name, sdir / shard_name)
    return cfg_hasher.hexdigest()


def _installed_substrate_names(root: Path) -> set[str]:
    index = root / "model.safetensors.index.json"
    if index.exists():
        if (root / "model.safetensors").exists():
            raise ValueError("ambiguous single-shard and indexed checkpoint for HF loading")
        names = indexed_shards(index, index.read_bytes()) | {index.name}
    else:
        names = {"model.safetensors"}
    names.update(("config.json", "tokenizer.json"))
    for name in (
        "generation_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "portia_model_provenance.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
    ):
        if (root / name).exists():
            names.add(name)
    return names


def installed_substrate_stamp(root: Path, *, bind_links: bool = False) -> dict:
    """Identify the files behind the live model without reading the shard payloads."""
    names = _installed_substrate_names(root)
    names.update(
        p.relative_to(root).as_posix() for p in (root / "chat_templates").glob("*.jinja") if p.is_file()
    )
    stamps = {}
    def identity(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns

    for name in names:
        path = root / name
        entry = path.lstat() if bind_links else path.stat()
        stamp = identity(entry)
        # Inspect an ordinary file just once. A link has both custody of
        # its own directory entry and an independently identified target.
        stamps[name] = (*identity(path.stat()), stamp) if bind_links and S_ISLNK(entry.st_mode) else stamp
    return stamps


def compute_installed_substrate(snapshot_dir: Path | str) -> dict:
    """Full streamed inventory and record digest for Rust InstalledSubstrate::read."""
    root = Path(snapshot_dir)
    cfg_bytes = (root / "config.json").read_bytes()
    cfg = _pkg.json.loads(cfg_bytes)
    text = cfg.get("text_config", cfg)
    width = text.get("moe_intermediate_size", text.get("intermediate_size"))
    if type(width) is not int or width <= 0:
        raise ValueError("installed checkpoint lacks a physical intermediate size")
    names = _installed_substrate_names(root)
    files = {}
    for name in sorted(names):
        with (root / name).open("rb") as source:
            files[name] = _pkg.hashlib.file_digest(source, "sha256").hexdigest()
    if files["config.json"] != _pkg.hashlib.sha256(cfg_bytes).hexdigest():
        raise ValueError("checkpoint config changed during substrate inspection")
    domain = b"portia.installed_substrate.v2\0"
    tokenizer_sha = compute_framed_tokenizer_sha256(root)
    identity = {"base_intermediate_size": width, "files": files, "worker_tokenizer_sha256": tokenizer_sha}
    parts = [width, files, tokenizer_sha]
    if "portia_recurrent_host" in cfg:
        marker = cfg["portia_recurrent_host"]
        pin = marker.get("pin_executable_sha256") if isinstance(marker, dict) else None
        if not isinstance(pin, str) or len(pin) != 64 or any(ch not in "0123456789abcdef" for ch in pin):
            raise ValueError("recurrent host requires a lowercase pin_executable_sha256")
        identity["recurrent_host"] = marker
        parts.append(pin)
        domain = b"portia.installed_substrate.recurrent.v1\0"
    record = _pkg.json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    identity["sha256"] = _pkg.hashlib.sha256(domain + record).hexdigest()
    return identity


def compute_installed_substrate_sha256(snapshot_dir: Path | str) -> str:
    return compute_installed_substrate(snapshot_dir)["sha256"]


def _hash_file_bounded(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = _pkg.hashlib.sha256()
    with path.open("rb") as fh:
        remaining = max_bytes
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    h.update(f":{path.stat().st_size}".encode("ascii"))
    return h.hexdigest()


def _compute_dir_digests(resolved_dir: Path) -> tuple[str, str]:
    try:
        ckpt_sha = _pkg.compute_rust_parity_checkpoint_config_sha256(resolved_dir)
    except Exception:
        ckpt_sha = ""
    if not ckpt_sha:
        ckpt_sha = _pkg.compute_config_json_sha256(resolved_dir)
    tok_sha = _pkg.compute_framed_tokenizer_sha256(resolved_dir)
    return ckpt_sha, tok_sha
