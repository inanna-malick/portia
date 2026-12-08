"""Pure-Python ~350 KB script bundle builder and 192 KB chunked MCP file staging."""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any
import uuid

if __package__ in (None, ""):
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from colab_appliance.http_bridge import CHUNK_THRESHOLD_BYTES
    from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    from .http_bridge import CHUNK_THRESHOLD_BYTES
    from .mcp_client import ColabMcpClient, ColabMcpError

PURE_PYTHON_BUNDLE_ITEMS: tuple[str, ...] = (
    "portia_qwen_http_worker.py",
    "qwen_worker",
    "worker_common",
    "portia_schemas",
    "portia_mech_interp_workbench.py",
    "mech_interp",
)
INKLING_PYTHON_BUNDLE_ITEMS: tuple[str, ...] = (
    "portia_inkling_stdio_worker.py",
    "inkling_worker",
    "inkling_lab",
    "worker_common",
    "portia_schemas",
    "portia_mech_interp_workbench.py",
    "mech_interp",
)
_REQUIRED_WHEELS: tuple[tuple[str, str], ...] = (
    ("llguidance", "llguidance"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("cachetools", "cachetools"),
    ("safetensors", "safetensors"),
    ("jaxtyping", "jaxtyping"),
    ("einops", "einops"),
)
_INKLING_EXTRA_WHEELS: tuple[tuple[str, str], ...] = (
    ("accelerate", "accelerate>=1.15.0"),
    ("duckdb", "duckdb"),
    ("pyarrow", "pyarrow"),
    ("httpx", "httpx"),
    ("transformers.models.inkling2_loop", "transformers>=5.24.0"),
)
_OPTIONAL_WHEELS: tuple[tuple[str, str], ...] = (("fla", "fla-core"),)
JSON_MARKER = "__PORTIA_APPLIANCE_JSON__:"
_SLICE_MARKER = "__PORTIA_APPLIANCE_SLICE__:"


def normalize_worker_kind(worker_kind: str) -> str:
    """Normalize worker kind identifier to canonical `'qwen'` or `'inkling'`."""
    if not isinstance(worker_kind, str):
        raise ValueError(f"unsupported worker_kind: {worker_kind!r}")
    cleaned = worker_kind.strip().lower()
    if cleaned in ("qwen", "qwen_http"):
        return "qwen"
    if cleaned in ("inkling", "inkling_http"):
        return "inkling"
    raise ValueError(f"unsupported worker_kind: {worker_kind!r} (expected 'qwen' or 'inkling')")


def run_marked_json(client: ColabMcpClient, session_name: str, body_code: str) -> dict[str, Any]:
    res = client.execute_code(body_code, session_name=session_name, raise_on_error=True)
    stdout = str(res.get("stdout") or "")
    for line in reversed(stdout.splitlines()):
        idx = line.find(JSON_MARKER)
        if idx != -1:
            parsed = json.loads(line[idx + len(JSON_MARKER) :].strip())
            if not isinstance(parsed, dict):
                raise ColabMcpError("expected JSON dict from remote appliance helper")
            return parsed
    raise ColabMcpError(f"remote appliance helper emitted no JSON marker: {stdout[-300:]}")


def _should_skip_bundle_path(rel: Path) -> bool:
    for part in rel.parts:
        if part in ("__pycache__", "tests") or part.startswith("."):
            return True
    return rel.name.endswith((".pyc", ".pyo", ".so")) or rel.name.startswith("test_")


def build_pure_python_bundle_bytes(scripts_dir: Path | None = None, *, worker_kind: str = "qwen") -> bytes:
    """Pack pure-Python Qwen or Inkling worker + mech_interp modules into a deterministic .tar.gz."""
    kind = normalize_worker_kind(worker_kind)
    bundle_items = INKLING_PYTHON_BUNDLE_ITEMS if kind == "inkling" else PURE_PYTHON_BUNDLE_ITEMS
    root = (scripts_dir or _SCRIPTS_DIR).resolve()
    files: list[tuple[str, Path]] = []
    for item in bundle_items:
        target = root / item
        if not target.exists():
            raise FileNotFoundError(f"missing required script bundle entry: {target}")
        if target.is_file():
            files.append((item, target))
        else:
            for child in sorted(target.rglob("*")):
                if child.is_file():
                    rel = child.relative_to(root)
                    if not _should_skip_bundle_path(rel):
                        files.append((rel.as_posix(), child))

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arcname, src_path in sorted(files, key=lambda pair: pair[0]):
                data = src_path.read_bytes()
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o755 if arcname.endswith(("_worker.py", "_workbench.py")) else 0o644
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def upload_bytes_chunked(
    client: ColabMcpClient,
    session_name: str,
    payload: bytes,
    remote_dest_path: str,
    *,
    chunk_bytes: int = CHUNK_THRESHOLD_BYTES,
) -> str:
    """Upload arbitrary binary bytes in 192 KB base64 chunks and verify SHA-256 remotely."""
    expected_sha = hashlib.sha256(payload).hexdigest()
    step = max(1024, int(chunk_bytes))
    init_code = (
        "import pathlib\n"
        f"_p = pathlib.Path({remote_dest_path!r})\n"
        "_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "_p.write_bytes(b'')\n"
    )
    client.execute_code(init_code, session_name=session_name, raise_on_error=True)
    for offset in range(0, len(payload), step):
        b64 = base64.b64encode(payload[offset : offset + step]).decode("ascii")
        append_code = f"import base64\nwith open({remote_dest_path!r}, 'ab') as _f:\n    _f.write(base64.b64decode({b64!r}))\n"
        client.execute_code(append_code, session_name=session_name, raise_on_error=True)

    verify_code = (
        "import hashlib, json, pathlib\n"
        f"_b = pathlib.Path({remote_dest_path!r}).read_bytes()\n"
        f"print({JSON_MARKER!r} + json.dumps({{'sha256': hashlib.sha256(_b).hexdigest(), 'size': len(_b)}}))\n"
    )
    meta = run_marked_json(client, session_name, verify_code)
    if meta.get("sha256") != expected_sha:
        raise ColabMcpError(f"SHA-256 mismatch uploading {remote_dest_path}: {meta.get('sha256')} != {expected_sha}")
    return expected_sha


def upload_file_chunked(
    client: ColabMcpClient,
    session_name: str,
    local_path: Path,
    remote_dest_path: str,
    *,
    chunk_bytes: int = CHUNK_THRESHOLD_BYTES,
) -> str:
    return upload_bytes_chunked(client, session_name, Path(local_path).read_bytes(), remote_dest_path, chunk_bytes=chunk_bytes)


def download_file_chunked(
    client: ColabMcpClient,
    session_name: str,
    remote_path: str,
    local_dest_path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
    chunk_bytes: int = CHUNK_THRESHOLD_BYTES,
) -> Path:
    dest = Path(local_dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    step = max(1024, int(chunk_bytes))
    hasher = hashlib.sha256()
    with dest.open("wb") as out_f:
        for offset in range(0, expected_size, step):
            want = min(step, expected_size - offset)
            code = (
                "import base64\n"
                f"with open({remote_path!r}, 'rb') as _f:\n"
                f"    _f.seek({offset}); _d = _f.read({want})\n"
                f"print({_SLICE_MARKER!r} + base64.b64encode(_d).decode('ascii'))\n"
            )
            res = client.execute_code(code, session_name=session_name, raise_on_error=True)
            b64_line = next(
                (
                    ln[ln.find(_SLICE_MARKER) + len(_SLICE_MARKER) :].strip()
                    for ln in reversed(str(res.get("stdout") or "").splitlines())
                    if _SLICE_MARKER in ln
                ),
                None,
            )
            if b64_line is None:
                raise ColabMcpError(f"missing slice marker downloading {remote_path}@{offset}")
            piece = base64.b64decode(b64_line)
            if len(piece) != want:
                raise ColabMcpError(f"short read downloading {remote_path}@{offset}: {len(piece)} != {want}")
            hasher.update(piece)
            out_f.write(piece)
    if hasher.hexdigest() != expected_sha256:
        raise ColabMcpError(f"downloaded artifact SHA-256 mismatch for {dest}")
    return dest


def bootstrap_remote_scripts(
    client: ColabMcpClient,
    session_name: str,
    *,
    scripts_dir: Path | None = None,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    install_wheels: bool = True,
    chunk_bytes: int = CHUNK_THRESHOLD_BYTES,
    worker_kind: str = "qwen",
) -> dict[str, Any]:
    """Pack pure-Python worker/X-ray scripts (.tar.gz), upload in 192 KB chunks, and install wheels."""
    kind = normalize_worker_kind(worker_kind)
    bundle = build_pure_python_bundle_bytes(scripts_dir, worker_kind=kind)
    bundle_sha = hashlib.sha256(bundle).hexdigest()
    stamp_check = run_marked_json(
        client,
        session_name,
        "import json, pathlib\n"
        f"_st = pathlib.Path({remote_scripts_dir!r}) / '.bundle_sha256'\n"
        "_cur = _st.read_text(encoding='utf-8').strip() if _st.is_file() else ''\n"
        f"print({JSON_MARKER!r} + json.dumps({{'current_sha256': _cur}}))\n",
    )
    uploaded = False
    if stamp_check.get("current_sha256") != bundle_sha:
        tmp_tar = f"/tmp/portia_py_bundle_{uuid.uuid4().hex}.tar.gz"
        try:
            upload_bytes_chunked(client, session_name, bundle, tmp_tar, chunk_bytes=chunk_bytes)
            extract_code = (
                "import json, os, pathlib, shutil, tarfile\n"
                f"_dst = {remote_scripts_dir!r}\n"
                "_stage = _dst + '.staging'\n"
                "shutil.rmtree(_stage, ignore_errors=True)\n"
                "os.makedirs(_stage, exist_ok=True)\n"
                f"with tarfile.open({tmp_tar!r}, 'r:gz') as _tf:\n"
                "    try: _tf.extractall(_stage, filter='data')\n"
                "    except TypeError: _tf.extractall(_stage)\n"
                f"(pathlib.Path(_stage) / '.bundle_sha256').write_text({bundle_sha!r}, encoding='utf-8')\n"
                "os.makedirs(os.path.dirname(_dst), exist_ok=True)\n"
                "shutil.rmtree(_dst, ignore_errors=True)\n"
                "os.replace(_stage, _dst)\n"
                f"print({JSON_MARKER!r} + json.dumps({{'extracted': True}}))\n"
            )
            run_marked_json(client, session_name, extract_code)
            uploaded = True
        finally:
            client.execute_code(
                f"import os\ntry:\n    os.unlink({tmp_tar!r})\nexcept FileNotFoundError:\n    pass\n",
                session_name=session_name,
            )

    installed_wheels: list[str] = []
    optional_failed: list[str] = []
    if install_wheels:
        required_wheels = _REQUIRED_WHEELS + (_INKLING_EXTRA_WHEELS if kind == "inkling" else ())
        wheel_code = (
            "import importlib.util, json, subprocess, sys\n"
            "def _spec_missing(mod):\n"
            "    try:\n"
            "        return importlib.util.find_spec(mod) is None\n"
            "    except ModuleNotFoundError:\n"
            "        return True\n"
            f"_missing = [pkg for mod, pkg in {list(required_wheels)!r} if _spec_missing(mod)]\n"
            "if _missing:\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *_missing])\n"
            "_opt_failed = []\n"
            f"for mod, pkg in {list(_OPTIONAL_WHEELS)!r}:\n"
            "    if _spec_missing(mod):\n"
            "        if subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', pkg]) == 0:\n"
            "            _missing.append(pkg)\n"
            "        else:\n"
            "            _opt_failed.append(pkg)\n"
            f"print({JSON_MARKER!r} + json.dumps({{'installed': _missing, 'optional_failed': _opt_failed}}))\n"
        )
        wheel_res = run_marked_json(client, session_name, wheel_code)
        installed_wheels = list(wheel_res.get("installed") or ())
        optional_failed = list(wheel_res.get("optional_failed") or ())

    return {
        "worker_kind": kind,
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": len(bundle),
        "uploaded": uploaded,
        "remote_scripts_dir": remote_scripts_dir,
        "installed_wheels": installed_wheels,
        "optional_wheels_skipped": optional_failed,
    }
