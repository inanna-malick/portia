"""GitHub Release weight-cartridge bundle fetching & in-repo `.jsonl.zst` helpers (`scripts.wsm_notebooks.release_assets`).

Separates concerns cleanly with zero Git LFS:
- **GitHub Releases (`releases/download/<tag>/...`):** Hosts compiled weight-cartridge & `.safetensors`
  surgery bundles (`99 KB` – few `MB`) verified against SHA-256 digests on download.
- **In-repo (`eval_transcript.jsonl.zst` + `SHA256SUMS`):** Compact Zstandard-compressed evaluation
  transcripts (`~6-10x` smaller, `< 1 MB` per suite) stay self-contained in standard git so `--no-net`
  cleanroom audits and Colab notebooks inspect every row offline without touching Releases or LFS.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import urllib.parse
import urllib.request

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SAFE_ASSET_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class ReleaseAssetVerificationError(RuntimeError):
    """Raised when `.zst` decompression or GitHub Release cartridge-bundle SHA-256 verification fails."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compress_zstd_bytes(data: bytes, level: int = 9) -> bytes:
    """Compress `data` with Zstandard (`compression.zstd`, `zstandard`, or `zstd` CLI)."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return bytes(stdlib_zstd.compress(data, level=level))
    except ImportError:
        pass
    try:
        import zstandard as zstd_mod  # type: ignore[import-not-found]

        return bytes(zstd_mod.ZstdCompressor(level=level).compress(data))
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        proc = subprocess.run(
            [zstd_bin, f"-{level}", "-q", "-c"],
            input=data,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    raise ReleaseAssetVerificationError(
        "Zstandard compression requires Python >= 3.14 (`compression.zstd`), `pip install zstandard`, or `zstd` CLI"
    )


def decompress_zstd_bytes(data: bytes) -> bytes:
    """Decompress Zstandard `data` (`compression.zstd`, `zstandard`, or `zstd` CLI)."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return bytes(stdlib_zstd.decompress(data))
    except ImportError:
        pass
    try:
        import zstandard as zstd_mod  # type: ignore[import-not-found]

        dctx = zstd_mod.ZstdDecompressor()
        with dctx.stream_reader(data) as reader:
            return bytes(reader.read())
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        proc = subprocess.run(
            [zstd_bin, "-d", "-q", "-c"],
            input=data,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    raise ReleaseAssetVerificationError(
        "Zstandard decompression requires Python >= 3.14 (`compression.zstd`), `pip install zstandard`, or `zstd` CLI"
    )


def build_github_release_cartridge_url(repo: str, tag: str, bundle_filename: str) -> str:
    """Construct a validated `https://github.com/<owner>/<repo>/releases/download/<tag>/<bundle>` URL."""
    if not _SAFE_REPO_RE.match(repo):
        raise ValueError(f"Invalid GitHub repo slug: {repo!r}")
    if not _SAFE_TAG_RE.match(tag) or ".." in tag:
        raise ValueError(f"Invalid GitHub release tag: {tag!r}")
    if not _SAFE_ASSET_RE.match(bundle_filename) or ".." in bundle_filename:
        raise ValueError(f"Invalid GitHub release cartridge filename: {bundle_filename!r}")
    return (
        f"https://github.com/{repo}/releases/download/"
        f"{urllib.parse.quote(tag, safe='')}/{urllib.parse.quote(bundle_filename, safe='')}"
    )


def fetch_verified_github_release_cartridge(
    *,
    repo: str,
    tag: str,
    bundle_filename: str,
    dest_dir: str | Path,
    expected_sha256: str,
    opener: urllib.request.OpenerDirector | None = None,
    timeout_sec: float = 120.0,
) -> Path:
    """Download a compiled weight-cartridge bundle from GitHub Releases and verify `expected_sha256`."""
    exp = expected_sha256.strip().lower()
    if not _SHA256_HEX_RE.match(exp):
        raise ValueError(f"Invalid expected_sha256 hex digest: {expected_sha256!r}")
    url = build_github_release_cartridge_url(repo, tag, bundle_filename)
    out_dir = Path(dest_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = (out_dir / bundle_filename).resolve()
    if target.parent != out_dir:
        raise ValueError(f"Refusing path traversal in bundle_filename: {bundle_filename!r}")

    if target.is_file() and sha256_file(target) == exp:
        return target

    part = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "portia-cartridge-fetcher/1.0"})
    active_opener = opener if opener is not None else urllib.request.build_opener()
    with active_opener.open(req, timeout=timeout_sec) as resp, part.open("wb") as out_f:
        while chunk := resp.read(1 << 20):
            out_f.write(chunk)

    actual = sha256_file(part)
    if actual != exp:
        part.unlink(missing_ok=True)
        raise ReleaseAssetVerificationError(
            f"SHA-256 mismatch for downloaded GitHub Release cartridge {bundle_filename!r} from {url}: "
            f"expected {exp}, got {actual}"
        )
    part.replace(target)
    return target
