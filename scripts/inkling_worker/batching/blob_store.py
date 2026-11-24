"""Content-addressable SHA-256 blob store (`/blobs/{sha256}`) with atomic streaming ingestion,
local-file commit, and age-guarded bounded LRU eviction."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncIterator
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
DEFAULT_BLOB_MIN_RETAIN_AGE_S: float = 600.0
SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_BYTES: int = 1024 * 1024


class BlobDigestMismatchError(ValueError):
    """Raised when streamed bytes do not match the declared 64-hex SHA-256 digest."""


class BlobNotFoundError(FileNotFoundError):
    """Raised when a requested SHA-256 blob does not exist in `BlobStore`."""


@dataclasses.dataclass(slots=True)
class _BlobEntry:
    size_bytes: int
    last_touched_monotonic: float


def validate_sha256_hex(sha256: str) -> str:
    """Validate that `sha256` is an exact lowercase 64-char hex SHA-256 string."""
    if not isinstance(sha256, str) or SHA256_HEX_RE.match(sha256) is None:
        raise ValueError(f"Invalid sha256 digest {sha256!r}; expected 64 lowercase hex chars")
    return sha256


class BlobStore:
    """Thread-safe content-addressable SHA-256 blob store backed by atomic `os.replace` files."""

    def __init__(
        self,
        blob_dir: Path | str | None = None,
        *,
        max_total_bytes: int = DEFAULT_BLOB_MAX_TOTAL_BYTES,
        min_retain_age_s: float = DEFAULT_BLOB_MIN_RETAIN_AGE_S,
    ) -> None:
        resolved_raw = (
            str(blob_dir).strip()
            if blob_dir is not None and str(blob_dir).strip()
            else (os.environ.get("PORTIA_BLOB_DIR", "").strip() or DEFAULT_BLOB_DIR)
        )
        self.blob_dir: Path = Path(resolved_raw)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.max_total_bytes: int = max(0, int(max_total_bytes))
        self.min_retain_age_s: float = max(0.0, float(min_retain_age_s))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _BlobEntry] = OrderedDict()
        self._total_bytes: int = 0
        self._scan_existing_blobs()

    def _scan_existing_blobs(self) -> None:
        now_wall = time.time()
        now_mono = time.monotonic()
        discovered: list[tuple[float, str, int]] = []
        try:
            for item in self.blob_dir.iterdir():
                name = item.name
                if SHA256_HEX_RE.match(name) is None or not item.is_file():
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

    def _evict_if_needed_locked(self, *, exclude: set[str], now_mono: float | None = None) -> list[str]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        evicted: list[str] = []
        if self._total_bytes <= self.max_total_bytes:
            return evicted
        for cand_sha, entry in list(self._entries.items()):
            if self._total_bytes <= self.max_total_bytes:
                break
            if cand_sha in exclude:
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

    async def put_stream(self, sha256: str, async_chunk_iter: AsyncIterator[bytes]) -> int:
        """Stream `async_chunk_iter` to a temporary file in `blob_dir`, verify SHA-256, and `os.replace`."""
        valid = validate_sha256_hex(sha256)
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        tmp_fh = tempfile.NamedTemporaryFile(
            dir=self.blob_dir,
            prefix=f".put_{valid[:12]}_",
            delete=False,
        )
        tmp_path = Path(tmp_fh.name)
        hasher = hashlib.sha256()
        total = 0
        try:
            async for chunk in async_chunk_iter:
                if not chunk:
                    continue
                data = bytes(chunk)
                tmp_fh.write(data)
                hasher.update(data)
                total += len(data)
            tmp_fh.flush()
            tmp_fh.close()
        except BaseException:
            try:
                tmp_fh.close()
            finally:
                tmp_path.unlink(missing_ok=True)
            raise

        actual = hasher.hexdigest()
        if actual != valid:
            tmp_path.unlink(missing_ok=True)
            raise BlobDigestMismatchError(
                f"Blob SHA-256 mismatch: expected {valid}, computed {actual}"
            )

        final_path = self.blob_dir / valid
        with self._lock:
            os.replace(tmp_path, final_path)
            self._record_committed_locked(valid, total)
        return total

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
