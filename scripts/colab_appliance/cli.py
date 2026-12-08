"""CLI and remote Qwen / Inkling worker and branch-xray lifecycle over the pure-MCP Colab GPU appliance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence
import uuid

if __package__ in (None, ""):
    _SCRIPTS_DIR = Path(__file__).resolve().parents[1]
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from colab_appliance.bundle import (
        INKLING_PYTHON_BUNDLE_ITEMS,
        JSON_MARKER,
        PURE_PYTHON_BUNDLE_ITEMS,
        bootstrap_remote_scripts,
        build_pure_python_bundle_bytes,
        download_file_chunked,
        normalize_worker_kind,
        resolve_target_runtime,
        run_marked_json,
        run_remote_repl,
        upload_file_chunked,
    )
    from colab_appliance.http_bridge import CHUNK_THRESHOLD_BYTES, ColabHttpBridgeServer
    from colab_appliance.mcp_client import ColabMcpClient, ColabMcpError, DEFAULT_GPU_ACCELERATORS
    from colab_appliance.mcp_wire import normalize_runtime_name
else:
    from .bundle import (
        INKLING_PYTHON_BUNDLE_ITEMS,
        JSON_MARKER,
        PURE_PYTHON_BUNDLE_ITEMS,
        bootstrap_remote_scripts,
        build_pure_python_bundle_bytes,
        download_file_chunked,
        normalize_worker_kind,
        resolve_target_runtime,
        run_marked_json,
        run_remote_repl,
        upload_file_chunked,
    )
    from .http_bridge import CHUNK_THRESHOLD_BYTES, ColabHttpBridgeServer
    from .mcp_client import ColabMcpClient, ColabMcpError, DEFAULT_GPU_ACCELERATORS
    from .mcp_wire import normalize_runtime_name


def resolve_worker_kind(worker_kind: str | None, model_path: str | None = None) -> str:
    """Resolve `'auto'` / omitted worker kind from `model_path`, or normalize an explicit kind."""
    if worker_kind is None or str(worker_kind).strip().lower() in ("", "auto"):
        if model_path is not None and "inkling" in str(model_path).lower():
            return "inkling"
        return "qwen"
    return normalize_worker_kind(worker_kind)


def stop_remote_qwen_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    remote_port: int = 18882,
    max_vram_mib: int = 600,
    drain_timeout_secs: float = 30.0,
    proc_root: str = "/proc",
    pid_file_override: str | None = None,
) -> dict[str, Any]:
    """Terminate remote Qwen or Inkling HTTP worker on `remote_port` and verify GPU VRAM drains below 600 MiB."""
    port_int = int(remote_port)
    pid_paths = (
        [pid_file_override]
        if pid_file_override is not None
        else [
            f"/tmp/portia_qwen_worker_{port_int}.pid",
            f"/tmp/portia_inkling_worker_{port_int}.pid",
        ]
    )
    code = (
        "import json, os, pathlib, shutil, signal, subprocess, time\n"
        f"_port, _max_vram = {port_int}, {int(max_vram_mib)}\n"
        f"_proc_root = {proc_root!r}\n"
        f"_deadline = time.monotonic() + {float(drain_timeout_secs)}\n"
        f"_pid_files = [pathlib.Path(p) for p in {pid_paths!r}]\n"
        "_pstr = str(_port)\n"
        "_worker_markers = ('portia_qwen_http_worker.py', 'qwen_worker', 'portia_inkling_stdio_worker.py', 'inkling_worker')\n"
        "def _matches_worker_pid(_pid):\n"
        "    try: _raw = pathlib.Path(f'{_proc_root}/{_pid}/cmdline').read_bytes()\n"
        "    except OSError: return False\n"
        "    _argv = [t for t in _raw.decode('utf-8', 'ignore').split('\\x00') if t]\n"
        "    if any('ipykernel_launcher' in t for t in _argv):\n"
        "        return False\n"
        "    if not any(any(m in t for m in _worker_markers) for t in _argv):\n"
        "        return False\n"
        "    if any(t in (f'--port={_pstr}', f'--http-port={_pstr}') for t in _argv):\n"
        "        return True\n"
        "    return any(_argv[i] in ('--port', '--http-port') and _argv[i + 1] == _pstr for i in range(len(_argv) - 1))\n"
        "_pids = set()\n"
        "for _pf in _pid_files:\n"
        "    if _pf.is_file():\n"
        "        try:\n"
        "            _cand = int(_pf.read_text(encoding='utf-8').strip())\n"
        "            if _matches_worker_pid(_cand): _pids.add(_cand)\n"
        "        except ValueError: pass\n"
        "for _entry in os.listdir(_proc_root) if os.path.isdir(_proc_root) else ():\n"
        "    if _entry.isdigit() and _matches_worker_pid(_entry):\n"
        "        _pids.add(int(_entry))\n"
        "for _sig in (signal.SIGTERM, signal.SIGKILL):\n"
        "    _alive = []\n"
        "    for _pid in sorted(_pids):\n"
        "        if not os.path.exists(f'{_proc_root}/{_pid}'): continue\n"
        "        try: os.kill(_pid, _sig); _alive.append(_pid)\n"
        "        except ProcessLookupError: pass\n"
        "    if not _alive: break\n"
        "    for _ in range(25):\n"
        "        time.sleep(0.2)\n"
        "        if not any(os.path.exists(f'{_proc_root}/{p}') for p in _alive): break\n"
        "for _pf in _pid_files:\n"
        "    _pf.unlink(missing_ok=True)\n"
        "_vram = None\n"
        "if shutil.which('nvidia-smi'):\n"
        "    while True:\n"
        "        _out = subprocess.check_output(\n"
        "            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True\n"
        "        ).strip()\n"
        "        _vals = [int(x.strip()) for x in _out.splitlines() if x.strip()]\n"
        "        _vram = max(_vals) if _vals else 0\n"
        "        if _vram < _max_vram or time.monotonic() >= _deadline: break\n"
        "        time.sleep(0.5)\n"
        f"print({JSON_MARKER!r} + json.dumps({{'killed_pids': sorted(_pids), 'vram_used_mib': _vram}}))\n"
    )
    info = run_marked_json(client, session_name, code)
    vram = info.get("vram_used_mib")
    if isinstance(vram, int) and vram >= max_vram_mib:
        raise ColabMcpError(
            f"remote GPU VRAM failed to drain below {max_vram_mib} MiB after stopping worker ({vram} MiB used)"
        )
    return info


_DEFAULT_STOP_REMOTE_WORKER = stop_remote_qwen_worker
stop_remote_worker = stop_remote_qwen_worker


def start_remote_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    worker_kind: str = "auto",
    model_path: str = "Qwen/Qwen3.5-2B",
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    cartridge_json: str | None = None,
    model_family: str | None = None,
    attn_implementation: str | None = None,
    warmup_batches: str | None = None,
    startup_timeout_secs: float | None = None,
) -> dict[str, Any]:
    """Stop any prior worker on `remote_port`, launch Qwen or Inkling HTTP worker, and await `/health`."""
    kind = resolve_worker_kind(worker_kind, model_path)
    port_int = int(remote_port)
    timeout_secs = (
        float(startup_timeout_secs)
        if startup_timeout_secs is not None
        else (600.0 if kind == "inkling" else 360.0)
    )
    stop_fn = (
        stop_remote_worker
        if stop_remote_worker is not _DEFAULT_STOP_REMOTE_WORKER
        else stop_remote_qwen_worker
    )
    stop_fn(client, session_name, remote_port=port_int)

    entry_script = "portia_inkling_stdio_worker.py" if kind == "inkling" else "portia_qwen_http_worker.py"
    worker_label = "inkling_worker" if kind == "inkling" else "qwen_worker"
    log_path_str = f"/tmp/portia_{kind}_worker_{port_int}.log"
    pid_path_str = f"/tmp/portia_{kind}_worker_{port_int}.pid"
    blob_dir_str = f"/tmp/portia_{kind}_blobs_{port_int}"

    spec_json = json.dumps({
        "worker_kind": kind,
        "model_path": model_path,
        "port": port_int,
        "scripts_dir": remote_scripts_dir,
        "cartridge_json": cartridge_json,
        "model_family": model_family,
        "attn": attn_implementation,
        "warmup_batches": warmup_batches if kind == "inkling" else None,
        "timeout": timeout_secs,
    })
    inkling_env_block = (
        "_env.setdefault('OMP_NUM_THREADS', '1')\n"
        "_env.setdefault('MKL_NUM_THREADS', '1')\n"
        "_env.setdefault('OPENBLAS_NUM_THREADS', '1')\n"
        "_env.setdefault('PORTIA_LAZY_EXPERTS', '1')\n"
        "_env.setdefault('PORTIA_PIN_COMPRESSED_GPU', '1')\n"
        "_env.setdefault('PORTIA_EXPERT_GPU_CACHE_MB', '4096')\n"
        "_env.setdefault('PORTIA_REQUIRE_CAUSAL_CONV1D', '0')\n"
        if kind == "inkling"
        else ""
    )
    warmup_block = (
        "if _s['warmup_batches'] is not None: _cmd.extend(['--warmup-batches', str(_s['warmup_batches'])])\n"
        if kind == "inkling"
        else ""
    )
    code = (
        "import http.client, json, os, pathlib, subprocess, sys, time\n"
        f"_s = json.loads({spec_json!r})\n"
        "_port = _s['port']\n"
        f"_log_path = pathlib.Path({log_path_str!r})\n"
        f"_pid_path = pathlib.Path({pid_path_str!r})\n"
        f"_blob_dir = {blob_dir_str!r}\n"
        "os.makedirs(_blob_dir, exist_ok=True)\n"
        "_cmd = [\n"
        f"    sys.executable, '-u', os.path.join(_s['scripts_dir'], {entry_script!r}),\n"
        "    '--model-path', _s['model_path'], '--http-host', '127.0.0.1',\n"
        "    '--http-port', str(_port), '--blob-dir', _blob_dir,\n"
        "]\n"
        "if _s['cartridge_json']: _cmd.extend(['--cartridge-json', _s['cartridge_json']])\n"
        "if _s['model_family']: _cmd.extend(['--model-family', _s['model_family']])\n"
        + warmup_block
        + "_env = dict(os.environ)\n"
        "_env['PYTHONPATH'] = _s['scripts_dir'] + (':' + _env['PYTHONPATH'] if _env.get('PYTHONPATH') else '')\n"
        "if _s['attn']: _env['PORTIA_ATTN_IMPLEMENTATION'] = _s['attn']\n"
        + inkling_env_block
        + "with _log_path.open('wb') as _log_f:\n"
        "    _proc = subprocess.Popen(_cmd, stdout=_log_f, stderr=subprocess.STDOUT, env=_env, start_new_session=True)\n"
        "_pid_path.write_text(str(_proc.pid), encoding='utf-8')\n"
        "_deadline, _health = time.monotonic() + _s['timeout'], None\n"
        "while time.monotonic() < _deadline:\n"
        "    if _proc.poll() is not None:\n"
        "        _tail = _log_path.read_bytes()[-2000:].decode('utf-8', 'replace')\n"
        "        _pid_path.unlink(missing_ok=True)\n"
        f"        raise RuntimeError(f'{worker_label} exited with {{_proc.returncode}}: {{_tail}}')\n"
        "    try:\n"
        "        _c = http.client.HTTPConnection('127.0.0.1', _port, timeout=3)\n"
        "        _c.request('GET', '/health'); _r = _c.getresponse(); _body = _r.read(); _c.close()\n"
        "        if _r.status == 200:\n"
        "            _h = json.loads(_body.decode('utf-8'))\n"
        "            if isinstance(_h, dict) and _h.get('status') == 'ok':\n"
        "                _health = _h; break\n"
        "    except Exception: pass\n"
        "    time.sleep(0.5)\n"
        "if _health is None:\n"
        "    _tail = _log_path.read_bytes()[-2000:].decode('utf-8', 'replace') if _log_path.is_file() else ''\n"
        "    if _proc.poll() is None:\n"
        "        try: _proc.terminate()\n"
        "        except OSError: pass\n"
        "        try: _proc.wait(timeout=5.0)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            try: _proc.kill()\n"
        "            except OSError: pass\n"
        "            try: _proc.wait(timeout=5.0)\n"
        "            except subprocess.TimeoutExpired: pass\n"
        "    _pid_path.unlink(missing_ok=True)\n"
        f"    raise TimeoutError(f'{worker_label} /health timed out: {{_tail}}')\n"
        f"print({JSON_MARKER!r} + json.dumps({{'worker_kind': {kind!r}, 'pid': _proc.pid, 'port': _port, 'health': _health}}))\n"
    )
    res = dict(run_marked_json(client, session_name, code))
    res.setdefault("worker_kind", kind)
    return res


def start_remote_qwen_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    model_path: str = "Qwen/Qwen3.5-2B",
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    cartridge_json: str | None = None,
    model_family: str | None = None,
    attn_implementation: str | None = None,
    startup_timeout_secs: float = 360.0,
) -> dict[str, Any]:
    """Stop any prior worker on `remote_port`, launch `portia_qwen_http_worker.py`, and await `/health`."""
    return start_remote_worker(
        client,
        session_name,
        worker_kind="qwen",
        model_path=model_path,
        remote_port=remote_port,
        remote_scripts_dir=remote_scripts_dir,
        cartridge_json=cartridge_json,
        model_family=model_family,
        attn_implementation=attn_implementation,
        startup_timeout_secs=startup_timeout_secs,
    )


def start_remote_inkling_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    model_path: str = "thinkingmachines/Inkling-2-Mini",
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    cartridge_json: str | None = None,
    model_family: str | None = None,
    attn_implementation: str | None = None,
    warmup_batches: str | None = None,
    startup_timeout_secs: float = 600.0,
) -> dict[str, Any]:
    """Stop any prior worker on `remote_port`, launch `portia_inkling_stdio_worker.py` HTTP daemon, and await `/health`."""
    return start_remote_worker(
        client,
        session_name,
        worker_kind="inkling",
        model_path=model_path,
        remote_port=remote_port,
        remote_scripts_dir=remote_scripts_dir,
        cartridge_json=cartridge_json,
        model_family=model_family,
        attn_implementation=attn_implementation,
        warmup_batches=warmup_batches,
        startup_timeout_secs=startup_timeout_secs,
    )


def swap_remote_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    model_path: str,
    worker_kind: str = "auto",
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    cartridge_json: str | None = None,
    model_family: str | None = None,
    attn_implementation: str | None = None,
    warmup_batches: str | None = None,
    startup_timeout_secs: float | None = None,
) -> dict[str, Any]:
    """Hot-swap the remote Qwen or Inkling checkpoint without deallocating the Colab runtime."""
    return start_remote_worker(
        client,
        session_name,
        worker_kind=worker_kind,
        model_path=model_path,
        remote_port=remote_port,
        remote_scripts_dir=remote_scripts_dir,
        cartridge_json=cartridge_json,
        model_family=model_family,
        attn_implementation=attn_implementation,
        warmup_batches=warmup_batches,
        startup_timeout_secs=startup_timeout_secs,
    )


def swap_remote_qwen_worker(
    client: ColabMcpClient,
    session_name: str,
    *,
    model_path: str,
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    cartridge_json: str | None = None,
    model_family: str | None = None,
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Hot-swap the remote Qwen checkpoint without deallocating the Colab runtime."""
    return swap_remote_worker(
        client,
        session_name,
        model_path=model_path,
        worker_kind="qwen",
        remote_port=remote_port,
        remote_scripts_dir=remote_scripts_dir,
        cartridge_json=cartridge_json,
        model_family=model_family,
        attn_implementation=attn_implementation,
    )


def run_remote_branch_xray(
    client: ColabMcpClient,
    session_name: str,
    *,
    eval_json_path: Path,
    out_dir: Path,
    bank_json_path: Path | None = None,
    cartridge_path: Path | str | None = None,
    counterfactual_cartridge_path: Path | str | None = None,
    model: str = "",
    lenses: str = "all",
    top_k: int = 4,
    extra_args: Sequence[str] = (),
    remote_port: int = 18882,
    remote_scripts_dir: str = "/content/portia_py/scripts",
    remote_in_root: str = "/content/portia_xray_in",
    restart_worker_model: str | None = None,
    chunk_bytes: int = CHUNK_THRESHOLD_BYTES,
) -> dict[str, Any]:
    """Stop `qwen_worker`, upload rollout/bank JSONs to `{run_dir}/in_{idx}/`, run `branch-xray`, and pull `.png`+`.json`."""
    stop_remote_qwen_worker(client, session_name, remote_port=remote_port)
    run_dir = f"{remote_in_root.rstrip('/')}/run_{uuid.uuid4().hex[:12]}"
    remote_out = f"{run_dir}/out"
    local_out = Path(out_dir)
    local_out.mkdir(parents=True, exist_ok=True)
    slot_idx = 0

    def _stage_slot(src_path: Path) -> str:
        nonlocal slot_idx
        p = Path(src_path)
        rp = f"{run_dir}/in_{slot_idx}/{p.name}"
        slot_idx += 1
        upload_file_chunked(client, session_name, p, rp, chunk_bytes=chunk_bytes)
        return rp

    try:
        remote_eval = _stage_slot(Path(eval_json_path))
        if bank_json_path is not None:
            _stage_slot(Path(bank_json_path))

        bx_argv = ["branch-xray", "--eval-json", remote_eval, "--out-dir", remote_out, "--lenses", lenses, "--top-k", str(top_k)]
        if model:
            bx_argv.extend(["--model", model])
        for flag, arg_val in (("--cartridge", cartridge_path), ("--counterfactual-cartridge", counterfactual_cartridge_path)):
            if arg_val is None:
                continue
            if str(arg_val).strip().lower() == "none":
                bx_argv.extend([flag, "none"])
            else:
                bx_argv.extend([flag, _stage_slot(Path(arg_val))])
        bx_argv.extend(str(a) for a in extra_args)

        run_code = (
            "import hashlib, json, os, pathlib, subprocess, sys\n"
            f"_scripts, _out = {remote_scripts_dir!r}, pathlib.Path({remote_out!r})\n"
            "_out.mkdir(parents=True, exist_ok=True)\n"
            "_env = dict(os.environ)\n"
            "_env['PYTHONPATH'] = _scripts + (':' + _env['PYTHONPATH'] if _env.get('PYTHONPATH') else '')\n"
            f"_cmd = [sys.executable, '-u', os.path.join(_scripts, 'portia_mech_interp_workbench.py'), *{list(bx_argv)!r}]\n"
            "_proc = subprocess.run(_cmd, env=_env, capture_output=True, text=True)\n"
            "if _proc.returncode != 0:\n"
            "    raise RuntimeError(f'branch-xray failed ({_proc.returncode}):\\n{_proc.stdout}\\n{_proc.stderr}')\n"
            "_files = []\n"
            "for _p in sorted(_out.rglob('*')):\n"
            "    if _p.is_file() and _p.suffix.lower() in ('.png', '.json'):\n"
            "        _b = _p.read_bytes()\n"
            "        _files.append({'rel': _p.relative_to(_out).as_posix(), 'remote': str(_p), 'size': len(_b), 'sha256': hashlib.sha256(_b).hexdigest()})\n"
            f"print({JSON_MARKER!r} + json.dumps({{'files': _files}}))\n"
        )
        manifest = run_marked_json(client, session_name, run_code)
        downloaded: list[str] = []
        for entry in manifest.get("files") or ():
            dest = local_out / str(entry["rel"])
            download_file_chunked(
                client, session_name, str(entry["remote"]), dest,
                expected_size=int(entry["size"]), expected_sha256=str(entry["sha256"]), chunk_bytes=chunk_bytes,
            )
            downloaded.append(str(dest))
        return {"out_dir": str(local_out), "downloaded_files": downloaded}
    finally:
        client.execute_code(f"import shutil\nshutil.rmtree({run_dir!r}, ignore_errors=True)\n", session_name=session_name)
        if restart_worker_model:
            start_remote_qwen_worker(
                client, session_name, model_path=restart_worker_model,
                remote_port=remote_port, remote_scripts_dir=remote_scripts_dir,
            )


def down_runtimes(client: ColabMcpClient, *, runtime_name: str | None = None) -> dict[str, Any]:
    """Delete target (or all active) Colab runtimes and assert 0 remaining target/all runtimes."""
    if runtime_name is not None and runtime_name.strip():
        target = normalize_runtime_name(runtime_name)
        client.delete_runtime(target, allow_missing=True)
        remaining = [rt.get("name") for rt in client.list_runtimes()]
        if target in remaining:
            raise ColabMcpError(f"runtime {target} still present in list_runtimes() after delete_runtime")
        return {"deleted": [target], "remaining_runtimes": remaining}

    active = [str(rt["name"]) for rt in client.list_runtimes() if rt.get("name")]
    for name in active:
        client.delete_runtime(name, allow_missing=True)
    remaining = [rt.get("name") for rt in client.list_runtimes()]
    if remaining:
        raise ColabMcpError(f"expected 0 remaining runtimes after down, found {remaining}")
    return {"deleted": active, "remaining_runtimes": remaining}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stateless pure-MCP Colab GPU appliance & localhost:18882 bridge")
    sub = p.add_subparsers(dest="subcommand", required=True)

    up = sub.add_parser("up", help="Provision/reuse runtime, upload scripts, boot worker, and serve local HTTP bridge")
    up.add_argument("--runtime-id", default="portia-gpu")
    up.add_argument("--variant", default="VARIANT_GPU", choices=("VARIANT_GPU", "VARIANT_CPU", "VARIANT_TPU"))
    up.add_argument("--accelerators", default=",".join(DEFAULT_GPU_ACCELERATORS))
    up.add_argument("--shape", default="SHAPE_STANDARD")
    up.add_argument("--worker-kind", default="auto", choices=("auto", "qwen", "inkling"))
    up.add_argument("--model", "--model-path", dest="model", default="Qwen/Qwen3.5-2B")
    up.add_argument("--cartridge-json")
    up.add_argument("--model-family")
    up.add_argument("--attn-implementation")
    up.add_argument("--warmup-batches", default=None)
    up.add_argument("--no-worker", action="store_true")
    up.add_argument("--no-wheel-install", action="store_true")
    up.add_argument("--local-host", default="127.0.0.1")
    up.add_argument("--local-port", type=int, default=18882)
    up.add_argument("--remote-port", type=int, default=18882)

    swap = sub.add_parser("swap-model", help="Restart remote worker on a new checkpoint without tearing down runtime")
    swap.add_argument("--runtime-name", required=True)
    swap.add_argument("--worker-kind", default="auto", choices=("auto", "qwen", "inkling"))
    swap.add_argument("--model", "--model-path", dest="model", required=True)
    swap.add_argument("--cartridge-json")
    swap.add_argument("--model-family")
    swap.add_argument("--attn-implementation")
    swap.add_argument("--warmup-batches", default=None)
    swap.add_argument("--no-wheel-install", action="store_true")
    swap.add_argument("--remote-port", type=int, default=18882)

    stop_w = sub.add_parser("stop-worker", help="Stop remote worker and verify < 600 MiB VRAM drain")
    stop_w.add_argument("--runtime-name", required=True)
    stop_w.add_argument("--remote-port", type=int, default=18882)

    xr = sub.add_parser("xray", help="Run branch-xray on remote Colab GPU and download .png + .json artifacts locally")
    xr.add_argument("--runtime-name", required=True)
    xr.add_argument("--eval-json", required=True, type=Path)
    xr.add_argument("--out-dir", required=True, type=Path)
    xr.add_argument("--bank-json", type=Path)
    xr.add_argument("--cartridge")
    xr.add_argument("--counterfactual-cartridge")
    xr.add_argument("--model", default="")
    xr.add_argument("--lenses", default="all")
    xr.add_argument("--top-k", type=int, default=4)
    xr.add_argument("--remote-port", type=int, default=18882)
    xr.add_argument("--restart-worker-model")

    rp = sub.add_parser("repl", help="Execute Python snippets or an interactive REPL in persistent sessions/repl")
    rp.add_argument("--runtime-name", help="Target runtime (auto-selects when 1 active runtime exists)")
    rp.add_argument("--session-id", default="repl")
    rp_src = rp.add_mutually_exclusive_group()
    rp_src.add_argument("-c", "--code", help="Inline Python snippet to evaluate in sessions/repl")
    rp_src.add_argument("-f", "--file", type=Path, help="Local Python file to evaluate in sessions/repl")
    rp.add_argument("--bootstrap", action="store_true", help="Stage scripts bundle and add /content/portia_py/scripts to sys.path")
    rp.add_argument("--worker-kind", default="auto", choices=("auto", "qwen", "inkling"))
    rp.add_argument("--no-wheel-install", action="store_true")
    rp.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("status", help="List active Colab runtimes")
    dn = sub.add_parser("down", help="Delete Colab runtime(s) and verify 0 remaining")
    dn.add_argument("--runtime-name", help="Specific runtime to delete (deletes all active runtimes when omitted)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    client = ColabMcpClient()
    try:
        if args.subcommand == "status":
            print(json.dumps({"runtimes": client.list_runtimes()}, indent=2))
            return 0
        if args.subcommand == "repl":
            return run_remote_repl(
                client, runtime_name=args.runtime_name, session_id=args.session_id,
                code=args.code, file_path=args.file, bootstrap=args.bootstrap,
                worker_kind=resolve_worker_kind(args.worker_kind),
                install_wheels=not args.no_wheel_install, as_json=args.as_json,
            )
        if args.subcommand == "down":
            print(json.dumps(down_runtimes(client, runtime_name=args.runtime_name), indent=2))
            return 0
        if args.subcommand == "stop-worker":
            sess = client.create_session(args.runtime_name, "ctrl")["name"]
            print(json.dumps(stop_remote_worker(client, sess, remote_port=args.remote_port), indent=2))
            return 0
        if args.subcommand == "swap-model":
            resolved_kind = resolve_worker_kind(args.worker_kind, args.model)
            sess = client.create_session(args.runtime_name, "ctrl")["name"]
            bootstrap_remote_scripts(
                client,
                sess,
                install_wheels=not args.no_wheel_install,
                worker_kind=resolved_kind,
            )
            res = swap_remote_worker(
                client,
                sess,
                model_path=args.model,
                worker_kind=resolved_kind,
                remote_port=args.remote_port,
                cartridge_json=args.cartridge_json,
                model_family=args.model_family,
                attn_implementation=args.attn_implementation,
                warmup_batches=args.warmup_batches,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.subcommand == "xray":
            sess = client.create_session(args.runtime_name, "rpc")["name"]
            bootstrap_remote_scripts(client, sess)
            res = run_remote_branch_xray(
                client, sess, eval_json_path=args.eval_json, out_dir=args.out_dir,
                bank_json_path=args.bank_json, cartridge_path=args.cartridge,
                counterfactual_cartridge_path=args.counterfactual_cartridge, model=args.model,
                lenses=args.lenses, top_k=args.top_k, remote_port=args.remote_port,
                restart_worker_model=args.restart_worker_model,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.subcommand == "up":
            resolved_kind = resolve_worker_kind(args.worker_kind, args.model)
            accels = [a.strip() for a in args.accelerators.split(",") if a.strip()]
            rt = client.create_runtime(args.runtime_id, accelerators=accels, variant=args.variant, shape=args.shape)
            rt_name = rt["name"]
            ctrl_sess = client.create_session(rt_name, "ctrl")["name"]
            rpc_sess = client.create_session(rt_name, "rpc")["name"]
            boot = None if args.no_worker else bootstrap_remote_scripts(
                client,
                ctrl_sess,
                install_wheels=not args.no_wheel_install,
                worker_kind=resolved_kind,
            )
            worker_info = None if args.no_worker else start_remote_worker(
                client,
                ctrl_sess,
                worker_kind=resolved_kind,
                model_path=args.model,
                remote_port=args.remote_port,
                cartridge_json=args.cartridge_json,
                model_family=args.model_family,
                attn_implementation=args.attn_implementation,
                warmup_batches=args.warmup_batches,
            )
            server = ColabHttpBridgeServer(
                (args.local_host, args.local_port), mcp_client=client,
                ctrl_session=ctrl_sess, rpc_session=rpc_sess, remote_port=args.remote_port,
            )
            print(json.dumps({
                "runtime": rt_name, "runtime_spec": rt.get("runtimeSpec"),
                "local_url": f"http://{args.local_host}:{server.server_address[1]}",
                "bootstrap": boot, "worker": worker_info,
            }), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
