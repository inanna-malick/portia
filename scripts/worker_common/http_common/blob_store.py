"""Content-addressable SHA-256 blob store (`/blobs/{sha256}`) with atomic streaming ingestion,
local-file commit, and age-guarded bounded LRU eviction."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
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

DEFAULT_BLOB_DIR: str = "/tmp/portia_blobs"
DEFAULT_BLOB_MAX_TOTAL_BYTES: int = 8 * (1024**3)
LARGE_DISK_BLOB_MAX_TOTAL_BYTES: int = 64 * (1024**3)
LARGE_DISK_THRESHOLD_BYTES: int = 100 * (1000**3)
DEFAULT_BLOB_MIN_RETAIN_AGE_S: float = 600.0
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_BYTES: int = 1024 * 1024


def _resolve_default_max_total_bytes(blob_dir: Path) -> int:
    env_raw = os.environ.get("PORTIA_BLOB_MAX_BYTES", "").strip()
    if env_raw:
        return max(0, int(env_raw))
    try:
        usage = shutil.disk_usage(blob_dir)
        if int(usage.total) > LARGE_DISK_THRESHOLD_BYTES:
            return LARGE_DISK_BLOB_MAX_TOTAL_BYTES
    except OSError:
        pass
    return DEFAULT_BLOB_MAX_TOTAL_BYTES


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
        self,
        blob_dir: Path | str | None = None,
        *,
        max_total_bytes: int | None = None,
        min_retain_age_s: float = DEFAULT_BLOB_MIN_RETAIN_AGE_S,
    ) -> None:
        resolved_raw = (
            str(blob_dir).strip()
            if blob_dir is not None and str(blob_dir).strip()
            else (os.environ.get("PORTIA_BLOB_DIR", "").strip() or DEFAULT_BLOB_DIR)
        )
        self.blob_dir: Path = Path(resolved_raw)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        resolved_cap = (
            _resolve_default_max_total_bytes(self.blob_dir)
            if max_total_bytes is None
            else max(0, int(max_total_bytes))
        )
        self.max_total_bytes: int = resolved_cap
        self.min_retain_age_s: float = max(0.0, float(min_retain_age_s))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _BlobEntry] = OrderedDict()
        self._pinned_sha256s: set[str] = set()
        self._category_pins: dict[str, set[str]] = {}
        self._staging_bytes = 0
        self._total_bytes: int = 0
        self._scan_existing_blobs()

    def _scan_existing_blobs(self) -> None:
        now_wall = time.time()
        now_mono = time.monotonic()
        discovered: list[tuple[float, str, int]] = []
        try:
            for item in self.blob_dir.iterdir():
                name = item.name
                if SHA256_HEX_RE.fullmatch(name) is None or not item.is_file():
                    continue
                try:
                    st = item.stat()
                except OSError:
                    continue
                age_s = max(0.0, now_wall - float(st.st_mtime))
                touched_mono = now_mono - age_s
                discovered.append((touched_mono, name, int(st.st_size)))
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
        if sha256 in self._pinned_sha256s:
            return True
        return any(sha256 in group for group in self._category_pins.values())

    @property
    def pinned_sha256s(self) -> frozenset[str]:
        with self._lock:
            merged = set(self._pinned_sha256s)
            for group in self._category_pins.values():
                merged.update(group)
            return frozenset(merged)

    def is_pinned(self, sha256: str) -> bool:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            return self._is_pinned_locked(valid)

    def pin(self, sha256: str) -> None:
        """Protect `sha256` against bounded LRU eviction."""
        valid = validate_sha256_hex(sha256)
        with self._lock:
            self._pinned_sha256s.add(valid)

    def unpin(self, sha256: str) -> None:
        """Remove a direct pin on `sha256`."""
        valid = validate_sha256_hex(sha256)
        with self._lock:
            self._pinned_sha256s.discard(valid)

    def set_category_pins(self, category: str, sha256s: Iterable[str]) -> None:
        """Atomically replace the pinned SHA-256 set for `category` (e.g. `'cartridge'`, `'deflation'`)."""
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
        valid = validate_sha256_hex(sha256)
        return self.blob_dir / valid

    def new_temp_path(self, *, prefix: str = ".stage_", suffix: str = ".tmp") -> Path:
        """Allocate a unique staging path inside `blob_dir` for zero-copy `os.replace` commit."""
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        fd, raw_path = tempfile.mkstemp(dir=self.blob_dir, prefix=prefix, suffix=suffix)
        os.close(fd)
        return Path(raw_path)

    def _record_committed_locked(self, sha256: str, size_bytes: int, *, touched_mono: float | None = None) -> None:
        now = time.monotonic() if touched_mono is None else float(touched_mono)
        prev = self._entries.pop(sha256, None)
        if prev is not None:
            self._total_bytes = max(0, self._total_bytes - prev.size_bytes)
        self._entries[sha256] = _BlobEntry(size_bytes=int(size_bytes), last_touched_monotonic=now)
        self._total_bytes += int(size_bytes)
        self._evict_if_needed_locked(exclude={sha256}, now_mono=now)

    def _sync_entry_from_disk_locked(self, sha256: str) -> tuple[Path, int] | None:
        path = self.blob_dir / sha256
        try:
            st = path.stat()
        except OSError:
            prev = self._entries.pop(sha256, None)
            if prev is not None:
                self._total_bytes = max(0, self._total_bytes - prev.size_bytes)
            return None
        if not path.is_file():
            return None
        sz = int(st.st_size)
        now = time.monotonic()
        prev = self._entries.pop(sha256, None)
        if prev is not None:
            self._total_bytes = max(0, self._total_bytes - prev.size_bytes)
        self._entries[sha256] = _BlobEntry(size_bytes=sz, last_touched_monotonic=now)
        self._total_bytes += sz
        try:
            os.utime(path, None)
        except OSError:
            pass
        return path, sz

    def _evict_if_needed_locked(self, *, exclude: set[str], now_mono: float | None = None, incoming_bytes: int = 0) -> list[str]:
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
            cand_path = self.blob_dir / cand_sha
            try:
                cand_path.unlink(missing_ok=True)
            except OSError:
                continue
            removed = self._entries.pop(cand_sha, None)
            if removed is not None:
                self._total_bytes = max(0, self._total_bytes - removed.size_bytes)
            evicted.append(cand_sha)
        return evicted

    def head(self, sha256: str) -> tuple[Path, int] | None:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            return self._sync_entry_from_disk_locked(valid)

    def require_path(self, sha256: str) -> Path:
        valid = validate_sha256_hex(sha256)
        with self._lock:
            hit = self._sync_entry_from_disk_locked(valid)
        if hit is None:
            raise BlobNotFoundError(f"Blob {valid} not found in {self.blob_dir}")
        return hit[0]

    async def put_stream(self, sha256: str, async_chunk_iter: AsyncIterator[bytes], *,
                         strict_quota: bool = False) -> int:
        """Verify and atomically commit a stream, optionally reserving capacity while staging."""
        valid = validate_sha256_hex(sha256)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        if strict_quota and self.head(valid) is not None:
            # An existing CAS object needs no second physical copy. Verify both
            # streams and recheck presence after an overlapping DELETE or eviction.
            incoming = hashlib.sha256()
            size = 0
            async for data in async_chunk_iter:
                incoming.update(data)
                size += len(data)
            if incoming.hexdigest() != valid:
                raise BlobDigestMismatchError(f"Blob SHA-256 mismatch: expected {valid}, computed {incoming.hexdigest()}")
            await asyncio.to_thread(self._verify_existing, valid, size)
            return size
        staged = self.new_temp_path(prefix=f".put_{valid[:12]}_")
        hasher = hashlib.sha256()
        total = reserved = 0
        try:
            with staged.open("wb") as output:
                async for data in async_chunk_iter:
                    if not data:
                        continue
                    total += len(data)
                    if strict_quota:
                        with self._lock:
                            self._reserve_capacity_locked(valid, self._staging_bytes + len(data))
                            self._staging_bytes += len(data)
                            reserved += len(data)
                    output.write(data)
                    hasher.update(data)
            actual = hasher.hexdigest()
            if actual != valid:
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
            if stored_size == size:
                with path.open("rb") as stored:
                    if hashlib.file_digest(stored, "sha256").hexdigest() == sha256:
                        return
            raise BlobDigestMismatchError(f"Stored blob differs from verified upload {sha256}")

    def _reserve_capacity_locked(self, sha256: str, incoming_bytes: int) -> None:
        if self._total_bytes + incoming_bytes > self.max_total_bytes:
            self._evict_if_needed_locked(exclude={sha256}, incoming_bytes=incoming_bytes)
        if self._total_bytes + incoming_bytes > self.max_total_bytes:
            raise BlobQuotaError("blob store capacity exceeded")

    def put_bytes(self, payload: bytes, *, expected_sha256: str | None = None) -> tuple[str, int]:
        """Store in-memory `payload` atomically into `blob_dir`, optionally verifying `expected_sha256`."""
        actual = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None:
            valid_expected = validate_sha256_hex(expected_sha256)
            if actual != valid_expected:
                raise BlobDigestMismatchError(
                    f"Blob SHA-256 mismatch: expected {valid_expected}, computed {actual}"
                )
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        tmp_fh = tempfile.NamedTemporaryFile(
            dir=self.blob_dir,
            prefix=f".put_{actual[:12]}_",
            delete=False,
        )
        tmp_path = Path(tmp_fh.name)
        try:
            tmp_fh.write(payload)
            tmp_fh.flush()
            tmp_fh.close()
            final_path = self.blob_dir / actual
            with self._lock:
                os.replace(tmp_path, final_path)
                self._record_committed_locked(actual, len(payload))
        except BaseException:
            try:
                tmp_fh.close()
            finally:
                tmp_path.unlink(missing_ok=True)
            raise
        return actual, len(payload)

    def commit_local_file(self, path: Path | str) -> tuple[str, int]:
        """Hash a worker-generated file and move/copy it atomically into `blob_dir / sha256`."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot commit missing local file to BlobStore: {src}")

        hasher = hashlib.sha256()
        size = 0
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                size += len(chunk)
        sha256 = hasher.hexdigest()
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.blob_dir / sha256

        with self._lock:
            if src.resolve() != final_path.resolve():
                try:
                    os.replace(src, final_path)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    tmp_fh = tempfile.NamedTemporaryFile(
                        dir=self.blob_dir,
                        prefix=f".xdev_{sha256[:12]}_",
                        delete=False,
                    )
                    tmp_dst = Path(tmp_fh.name)
                    tmp_fh.close()
                    try:
                        shutil.copy2(src, tmp_dst)
                        os.replace(tmp_dst, final_path)
                        src.unlink(missing_ok=True)
                    except BaseException:
                        tmp_dst.unlink(missing_ok=True)
                        raise
            self._record_committed_locked(sha256, size)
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
            prev = self._entries.pop(valid, None)
            if prev is not None:
                self._total_bytes = max(0, self._total_bytes - prev.size_bytes)
        return existed


__all__ = [
    "BlobDigestMismatchError",
    "BlobNotFoundError",
    "BlobStore",
    "DEFAULT_BLOB_DIR",
    "DEFAULT_BLOB_MAX_TOTAL_BYTES",
    "DEFAULT_BLOB_MIN_RETAIN_AGE_S",
    "SHA256_HEX_RE",
    "validate_sha256_hex",
]
