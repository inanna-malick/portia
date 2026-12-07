"""Content-addressable SHA-256 blob store (`/blobs/{sha256}`) with atomic streaming ingestion,
local-file commit, and age-guarded bounded LRU eviction."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable
import dataclasses
import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import BinaryIO

DEFAULT_BLOB_DIR: str = "/tmp/portia_blobs"
DEFAULT_BLOB_MAX_TOTAL_BYTES: int = 8 * (1024**3)
LARGE_DISK_BLOB_MAX_TOTAL_BYTES: int = 64 * (1024**3)
LARGE_DISK_THRESHOLD_BYTES: int = 100 * (1000**3)
DEFAULT_BLOB_MIN_RETAIN_AGE_S: float = 600.0
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_STALE_TEMP_PREFIXES: tuple[str, ...] = (".put_", ".stage_", ".xdev_")


def _resolve_default_max_total_bytes(blob_dir: Path) -> int:
    if env_raw := os.environ.get("PORTIA_BLOB_MAX_BYTES", "").strip():
        return max(0, int(env_raw))
    try:
        if int(shutil.disk_usage(blob_dir).total) > LARGE_DISK_THRESHOLD_BYTES:
            return LARGE_DISK_BLOB_MAX_TOTAL_BYTES
    except OSError:
        pass
    return DEFAULT_BLOB_MAX_TOTAL_BYTES


def _write_and_hash_chunk(output: BinaryIO, hasher: hashlib._Hash, data: bytes) -> None:
    output.write(data)
    hasher.update(data)


def _flush_and_fsync(fh: BinaryIO) -> None:
    fh.flush()
    os.fsync(fh.fileno())


class BlobDigestMismatchError(ValueError):
    """Raised when streamed bytes do not match the declared 64-hex SHA-256 digest."""


class BlobQuotaError(ValueError):
    """An upload cannot fit within the configured store capacity."""


class BlobNotFoundError(FileNotFoundError):
    """Raised when a requested SHA-256 blob does not exist in `BlobStore`."""


@dataclasses.dataclass(slots=True)
class _BlobEntry:
    size_bytes: int
    last_touched_monotonic: float


def validate_sha256_hex(sha256: str) -> str:
    """Validate that `sha256` is an exact lowercase 64-char hex SHA-256 string."""
    if not isinstance(sha256, str) or SHA256_HEX_RE.fullmatch(sha256) is None:
        raise ValueError(f"Invalid sha256 digest {sha256!r}; expected 64 lowercase hex chars")
    return sha256


class BlobStore:
    """Thread-safe content-addressable SHA-256 blob store backed by atomic `os.replace` files."""

    def __init__(
        self, blob_dir: Path | str | None = None, *,
        max_total_bytes: int | None = None, min_retain_age_s: float = DEFAULT_BLOB_MIN_RETAIN_AGE_S,
    ) -> None:
        resolved_raw = (
            str(blob_dir).strip() if blob_dir is not None and str(blob_dir).strip()
            else (os.environ.get("PORTIA_BLOB_DIR", "").strip() or DEFAULT_BLOB_DIR)
        )
        self.blob_dir: Path = Path(resolved_raw)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.max_total_bytes: int = (
            _resolve_default_max_total_bytes(self.blob_dir) if max_total_bytes is None else max(0, int(max_total_bytes))
        )
        self.min_retain_age_s: float = max(0.0, float(min_retain_age_s))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _BlobEntry] = OrderedDict()
        self._pinned_sha256s: set[str] = set()
        self._category_pins: dict[str, set[str]] = {}
        self._staging_bytes = 0
        self._total_bytes: int = 0
        self._scan_existing_blobs()

    def _scan_existing_blobs(self) -> None:
        now_wall, now_mono = time.time(), time.monotonic()
        stale_temp_cutoff_s = max(self.min_retain_age_s, 300.0)
        discovered: list[tuple[float, str, int]] = []
        try:
            for item in self.blob_dir.iterdir():
                name = item.name
                if name.startswith(_STALE_TEMP_PREFIXES):
                    try:
                        st = item.lstat()
                        if (now_wall - float(st.st_mtime)) >= stale_temp_cutoff_s and (item.is_file() or item.is_symlink()):
                            item.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                if SHA256_HEX_RE.fullmatch(name) is None or not item.is_file():
                    continue
                try:
                    st = item.stat()
                except OSError:
                    continue
                discovered.append((now_mono - max(0.0, now_wall - float(st.st_mtime)), name, int(st.st_size)))
        except OSError:
            return
        discovered.sort(key=lambda t: (t[0], t[1]))
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0
            for touched_mono, sha, sz in discovered:
                self._entries[sha] = _BlobEntry(size_bytes=sz, last_touched_monotonic=touched_mono)
                self._total_bytes += sz

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return int(self._total_bytes)

    def _is_pinned_locked(self, sha256: str) -> bool:
        return sha256 in self._pinned_sha256s or any(sha256 in group for group in self._category_pins.values())

    @property
    def pinned_sha256s(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._pinned_sha256s.union(*self._category_pins.values()))

    def is_pinned(self, sha256: str) -> bool:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            return self._is_pinned_locked(valid)

    def pin(self, sha256: str) -> None:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            self._pinned_sha256s.add(valid)

    def unpin(self, sha256: str) -> None:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            self._pinned_sha256s.discard(valid)

    def set_category_pins(self, category: str, sha256s: Iterable[str]) -> None:
        cat = str(category).strip()
        if not cat:
            raise ValueError("category must be non-empty")
        validated = {validate_sha256_hex(s) for s in sha256s if s and str(s).strip()}
        with self._lock:
            if validated:
                self._category_pins[cat] = validated
            else:
                self._category_pins.pop(cat, None)

    def blob_path(self, sha256: str) -> Path:
        return self.blob_dir / validate_sha256_hex(sha256)

    def _open_temp_writer(self, *, prefix: str = ".stage_", suffix: str = ".tmp") -> tuple[Path, BinaryIO]:
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        fd, raw_path = tempfile.mkstemp(dir=self.blob_dir, prefix=prefix, suffix=suffix)
        return Path(raw_path), os.fdopen(fd, "wb")

    def new_temp_path(self, *, prefix: str = ".stage_", suffix: str = ".tmp") -> Path:
        path, fh = self._open_temp_writer(prefix=prefix, suffix=suffix)
        fh.close()
        return path

    def _stage_temp_file(self, prefix: str, write_fn: Callable[[BinaryIO], None]) -> Path:
        path, fh = self._open_temp_writer(prefix=prefix)
        try:
            with fh:
                write_fn(fh)
                _flush_and_fsync(fh)
            return path
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def _drop_entry_locked(self, sha256: str) -> None:
        if (prev := self._entries.pop(sha256, None)) is not None:
            self._total_bytes = max(0, self._total_bytes - prev.size_bytes)

    def _record_committed_locked(self, sha256: str, size_bytes: int, *, touched_mono: float | None = None) -> None:
        now = time.monotonic() if touched_mono is None else float(touched_mono)
        self._drop_entry_locked(sha256)
        self._entries[sha256] = _BlobEntry(size_bytes=int(size_bytes), last_touched_monotonic=now)
        self._total_bytes += int(size_bytes)
        self._evict_if_needed_locked(exclude={sha256}, now_mono=now)

    def _sync_entry_from_disk_locked(self, sha256: str) -> tuple[Path, int] | None:
        path = self.blob_dir / sha256
        try:
            st = path.stat()
        except OSError:
            self._drop_entry_locked(sha256)
            return None
        if not path.is_file():
            return None
        sz, now = int(st.st_size), time.monotonic()
        self._drop_entry_locked(sha256)
        self._entries[sha256] = _BlobEntry(size_bytes=sz, last_touched_monotonic=now)
        self._total_bytes += sz
        try:
            os.utime(path, None)
        except OSError:
            pass
        return path, sz

    def _evict_if_needed_locked(
        self, *, exclude: set[str], now_mono: float | None = None, incoming_bytes: int = 0
    ) -> list[str]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        evicted: list[str] = []
        if self._total_bytes + incoming_bytes <= self.max_total_bytes:
            return evicted
        for cand_sha, entry in list(self._entries.items()):
            if self._total_bytes + incoming_bytes <= self.max_total_bytes:
                break
            if cand_sha in exclude or self._is_pinned_locked(cand_sha):
                continue
            if (now - entry.last_touched_monotonic) < self.min_retain_age_s:
                continue
            try:
                (self.blob_dir / cand_sha).unlink(missing_ok=True)
            except OSError:
                continue
            self._drop_entry_locked(cand_sha)
            evicted.append(cand_sha)
        return evicted

    def head(self, sha256: str) -> tuple[Path, int] | None:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            return self._sync_entry_from_disk_locked(valid)

    def require_path(self, sha256: str) -> Path:
        if (hit := self.head(sha256)) is None:
            raise BlobNotFoundError(f"Blob {sha256} not found in {self.blob_dir}")
        return hit[0]

    async def put_stream(
        self, sha256: str, async_chunk_iter: AsyncIterator[bytes], *, strict_quota: bool = False
    ) -> int:
        """Verify and atomically commit a stream, optionally reserving capacity while staging."""
        valid = validate_sha256_hex(sha256)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        if strict_quota and self.head(valid) is not None:
            incoming, size = hashlib.sha256(), 0
            async for data in async_chunk_iter:
                if len(data) >= 65536:
                    await asyncio.to_thread(incoming.update, data)
                else:
                    incoming.update(data)
                size += len(data)
            if incoming.hexdigest() != valid:
                raise BlobDigestMismatchError(f"Blob SHA-256 mismatch: expected {valid}, computed {incoming.hexdigest()}")
            await asyncio.to_thread(self._verify_existing, valid, size)
            return size

        staged, output = self._open_temp_writer(prefix=f".put_{valid[:12]}_")
        hasher, total, reserved = hashlib.sha256(), 0, 0
        try:
            try:
                async for data in async_chunk_iter:
                    if not data:
                        continue
                    total += len(data)
                    if strict_quota:
                        with self._lock:
                            self._reserve_capacity_locked(valid, self._staging_bytes + len(data))
                            self._staging_bytes += len(data)
                            reserved += len(data)
                    await asyncio.to_thread(_write_and_hash_chunk, output, hasher, data)
                await asyncio.to_thread(_flush_and_fsync, output)
            finally:
                output.close()
            if (actual := hasher.hexdigest()) != valid:
                raise BlobDigestMismatchError(f"Blob SHA-256 mismatch: expected {valid}, computed {actual}")
            with self._lock:
                if strict_quota:
                    self._reserve_capacity_locked(valid, self._staging_bytes)
                os.replace(staged, self.blob_dir / valid)
                self._staging_bytes -= reserved
                reserved = 0
                self._record_committed_locked(valid, total)
            return total
        finally:
            staged.unlink(missing_ok=True)
            with self._lock:
                self._staging_bytes -= reserved

    def _verify_existing(self, sha256: str, size: int) -> None:
        with self._lock:
            hit = self._sync_entry_from_disk_locked(sha256)
        if hit is None:
            raise BlobNotFoundError(f"Blob {sha256} disappeared during upload")
        path, stored_size = hit
        if stored_size != size:
            raise BlobDigestMismatchError(f"Stored blob differs from verified upload {sha256}")
        try:
            with path.open("rb") as stored:
                actual = hashlib.file_digest(stored, "sha256").hexdigest()
        except FileNotFoundError as exc:
            raise BlobNotFoundError(f"Blob {sha256} disappeared during upload") from exc
        if actual != sha256:
            raise BlobDigestMismatchError(f"Stored blob differs from verified upload {sha256}")
        with self._lock:
            if self._sync_entry_from_disk_locked(sha256) is None:
                raise BlobNotFoundError(f"Blob {sha256} disappeared during upload")

    def _reserve_capacity_locked(self, sha256: str, incoming_bytes: int) -> None:
        if self._total_bytes + incoming_bytes > self.max_total_bytes:
            self._evict_if_needed_locked(exclude={sha256}, incoming_bytes=incoming_bytes)
        if self._total_bytes + incoming_bytes > self.max_total_bytes:
            raise BlobQuotaError("blob store capacity exceeded")

    def put_bytes(self, payload: bytes, *, expected_sha256: str | None = None) -> tuple[str, int]:
        actual = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and actual != validate_sha256_hex(expected_sha256):
            raise BlobDigestMismatchError(f"Blob SHA-256 mismatch: expected {expected_sha256}, computed {actual}")
        tmp_path = self._stage_temp_file(f".put_{actual[:12]}_", lambda fh: fh.write(payload))
        try:
            with self._lock:
                os.replace(tmp_path, self.blob_dir / actual)
                self._record_committed_locked(actual, len(payload))
        finally:
            tmp_path.unlink(missing_ok=True)
        return actual, len(payload)

    def commit_local_file(self, path: Path | str) -> tuple[str, int]:
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot commit missing local file to BlobStore: {src}")
        with src.open("rb") as fh:
            sha256 = hashlib.file_digest(fh, "sha256").hexdigest()
            size = int(os.fstat(fh.fileno()).st_size)
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.blob_dir / sha256
        tmp_dst: Path | None = None
        try:
            if src.resolve() != final_path.resolve():
                try:
                    with self._lock:
                        os.replace(src, final_path)
                        self._record_committed_locked(sha256, size)
                    return sha256, size
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                with src.open("rb") as src_fh:
                    tmp_dst = self._stage_temp_file(f".xdev_{sha256[:12]}_", lambda dst: shutil.copyfileobj(src_fh, dst))
            with self._lock:
                if tmp_dst is not None:
                    os.replace(tmp_dst, final_path)
                self._record_committed_locked(sha256, size)
            if tmp_dst is not None:
                src.unlink(missing_ok=True)
        finally:
            if tmp_dst is not None:
                tmp_dst.unlink(missing_ok=True)
        return sha256, size

    def delete(self, sha256: str) -> bool:
        valid = validate_sha256_hex(sha256)
        path = self.blob_dir / valid
        with self._lock:
            existed = path.is_file()
            try:
                path.unlink(missing_ok=True)
            except OSError:
                existed = False
            self._drop_entry_locked(valid)
        return existed


__all__ = [
    "BlobDigestMismatchError", "BlobNotFoundError", "BlobQuotaError", "BlobStore",
    "DEFAULT_BLOB_DIR", "DEFAULT_BLOB_MAX_TOTAL_BYTES", "DEFAULT_BLOB_MIN_RETAIN_AGE_S",
    "SHA256_HEX_RE", "validate_sha256_hex",
]
