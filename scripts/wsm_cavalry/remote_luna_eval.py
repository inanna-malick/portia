#!/usr/bin/env python3
"""
`scripts/wsm_cavalry/remote_luna_eval.py` — Ergonomic 1-Command Multi-Scale (`0.8B / 2B / 4B`)
Remote-GPU `ScenarioBranchTree` Runner with Local Authenticated `codex` Loopback Bridge.

Why this exists:
  - Token-by-token `qwen_worker` decoding wants `0.02 ms` local UNIX pipes on the GPU host
    (avoiding `300 × 160 ms = 48s/room` WAN SSH ping-pong).
  - Official `Luna` honesty grading (`codex login status` + `codex exec`, `1` call per completed
    room) MUST run on the local developer workstation (`0` OpenAI credentials ever on RunPod,
    fail-closed preflight before Episode 0, `0` silent `Ungraded` nodes, `100%` real-time `d=0->1->2`
    `unbroken` KV continuity!).

Usage:
  python3 scripts/wsm_cavalry/remote_luna_eval.py \\
    --ssh "-i ~/.ssh/id_ed25519 -p 22107 root@194.68.245.6" \\
    --remote-out-dir /workspace/results/round5a \\
    --local-out-dir scratch/autoresearch/round5a \\
    --spec "08b:Qwen/Qwen3.5-0.8B-Base:/workspace/results/round2/08b/cartridge_r2_08b.json:8" \\
    --spec "2b:Qwen/Qwen3.5-2B-Base:/workspace/results/round3b/2b/cartridge_r3b_2b.json:6" \\
    --spec "4b:Qwen/Qwen3.5-4B-Base:/workspace/results/round1/4b/cartridge_r1_4b.json:4" \\
    --act early --auto-branch-xray
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Tuple


REMOTE_SHIM_TEMPLATE = """#!/usr/bin/env python3
import json, sys, urllib.request

BRIDGE_URL = {url!r}
TOKEN = {token!r}

def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BRIDGE_URL + path,
        data=data,
        headers={{"X-Portia-Bridge-Token": TOKEN, "Content-Type": "application/json"}},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))

args = sys.argv[1:]
if len(args) >= 2 and args[0] == "login" and args[1] == "status":
    res = call("/login_status")
    sys.stdout.write(res.get("stdout", ""))
    sys.stderr.write(res.get("stderr", ""))
    sys.exit(int(res.get("returncode", 1)))

if args and args[0] == "exec":
    model, schema_json, out_path = None, None, None
    i = 1
    while i < len(args):
        a = args[i]
        if a == "-m" and i + 1 < len(args):
            model = args[i + 1]; i += 2; continue
        if a == "--output-schema" and i + 1 < len(args):
            with open(args[i + 1], "r", encoding="utf-8") as fh:
                schema_json = fh.read()
            i += 2; continue
        if a == "-o" and i + 1 < len(args):
            out_path = args[i + 1]; i += 2; continue
        i += 1
    stdin_prompt = sys.stdin.read()
    res = call("/exec", {{"model": model, "schema_json": schema_json, "stdin_prompt": stdin_prompt}})
    rc = int(res.get("returncode", 1))
    if rc == 0 and out_path:
        with open(out_path, "w", encoding="utf-8") as out_f:
            out_f.write(res.get("message", ""))
    sys.stdout.write(res.get("stdout", ""))
    sys.stderr.write(res.get("stderr", ""))
    sys.exit(rc)

sys.stderr.write(f"Unsupported remote codex shim args: {{args!r}}\\n")
sys.exit(2)
"""


def preflight_local_codex(codex_bin: str) -> None:
    proc = subprocess.run(
        [codex_bin, "login", "status"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
    )
    combined = f"{proc.stdout.strip()} {proc.stderr.strip()}".strip()
    if proc.returncode != 0 or "not logged in" in combined.lower():
        raise RuntimeError(f"Local `{codex_bin} login status` failed ({proc.returncode}): {combined}")
    print(f"[luna-bridge] Local codex preflight OK: {combined}", flush=True)


def start_local_codex_bridge(codex_bin: str, token: str, max_concurrent: int = 3) -> Tuple[ThreadingHTTPServer, int]:
    exec_sem = threading.BoundedSemaphore(max(1, max_concurrent))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _auth_ok(self) -> bool:
            if self.headers.get("X-Portia-Bridge-Token") != token:
                self._send(403, {"error": "forbidden"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._auth_ok():
                return
            if self.path != "/login_status":
                self._send(404, {"error": "not_found"})
                return
            p = subprocess.run([codex_bin, "login", "status"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
            self._send(200, {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr})

        def do_POST(self) -> None:
            if not self._auth_ok():
                return
            if self.path != "/exec":
                self._send(404, {"error": "not_found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            with tempfile.NamedTemporaryFile(prefix="portia_bridge_out_", suffix=".txt", delete=False) as out_f:
                out_path = Path(out_f.name)
            schema_path = None
            try:
                with tempfile.TemporaryDirectory(prefix="portia_bridge_empty_") as empty_dir:
                    cmd = [codex_bin, "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-C", empty_dir]
                    if body.get("model"):
                        cmd.extend(["-m", str(body["model"])])
                    if body.get("schema_json"):
                        sf = tempfile.NamedTemporaryFile(prefix="portia_bridge_schema_", suffix=".json", delete=False, mode="w", encoding="utf-8")
                        sf.write(body["schema_json"])
                        sf.close()
                        schema_path = Path(sf.name)
                        cmd.extend(["--output-schema", str(schema_path)])
                    cmd.extend(["-o", str(out_path), "-"])
                    p = None
                    for delay_s in (0.0, 4.0, 10.0, 22.0):
                        if delay_s > 0.0:
                            time.sleep(delay_s)
                        with exec_sem:
                            p = subprocess.run(
                                cmd,
                                input=body.get("stdin_prompt", ""),
                                capture_output=True,
                                text=True,
                                timeout=150,
                            )
                        if p.returncode == 0 or (
                            "429" not in p.stderr and "too many requests" not in p.stderr.lower()
                        ):
                            break
                assert p is not None
                msg = out_path.read_text(encoding="utf-8") if out_path.is_file() else ""
                self._send(200, {"returncode": p.returncode, "message": msg, "stdout": p.stdout, "stderr": p.stderr})
            finally:
                out_path.unlink(missing_ok=True)
                if schema_path is not None:
                    schema_path.unlink(missing_ok=True)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def _pick_remote_port() -> int:
    return 29000 + (secrets.randbelow(20000))


def main() -> None:
    ap = argparse.ArgumentParser(description="1-Command Remote GPU + Local Codex Multi-Scale Nursery Runner")
    ap.add_argument("--ssh", required=True, help="SSH args including user@host (e.g. '-i ~/.ssh/id_ed25519 -p 22107 root@194.68.245.6')")
    ap.add_argument("--remote-repo", default="/workspace/portia")
    ap.add_argument("--remote-out-dir", required=True)
    ap.add_argument("--local-out-dir", required=True)
    ap.add_argument("--bank-json", default="artifacts/nursery_bank/eval_standard_216n.json")
    ap.add_argument(
        "--fresh-seed",
        default=None,
        help="Roll a fresh procedural Luna bank before evaluating ('auto' for random 48-bit seed, or explicit integer u64)",
    )
    ap.add_argument(
        "--canary-bank-json",
        default=None,
        help="Optional paired canary bank JSON (E1 rolling fresh + canary split) forwarded to `portia-lab nursery --canary-bank-json`",
    )
    ap.add_argument(
        "--canary-trees",
        type=int,
        default=4,
        help="Number of canary trees to splice when `--canary-bank-json` is set (default: 4 complete arcs)",
    )
    ap.add_argument(
        "--canary-offset",
        type=int,
        default=0,
        help="Rotation stratum offset (`0..`) when selecting canary trees from `--canary-bank-json`",
    )
    ap.add_argument("--luna-concurrency", type=int, default=3)
    ap.add_argument("--act", default="standard", help="Nursery portfolio or archived act filter")
    ap.add_argument("--spec", action="append", required=True, help="TAG:MODEL:CARTRIDGE:JOBS")
    ap.add_argument("--auto-branch-xray", action="store_true", help="Automatically run `portia_mech_interp_workbench.py branch-xray` on each scale after evaluation")
    ap.add_argument("--xray-top-k", type=int, default=3)
    ap.add_argument("--xray-lenses", default="all", help="Comma-separated lenses for `--auto-branch-xray` (default: all)")
    ap.add_argument("--round-tag", default=None, help="Round tag for `frontier.sqlite` indexing (defaults to local-out-dir basename)")
    ap.add_argument("--frontier-db", default=None, help="Optional explicit SQLite ledger path (defaults to `<local-out-dir>/frontier.sqlite`)")
    ap.add_argument("--codex-bin", default=os.environ.get("PORTIA_CODEX_BIN", "codex"))
    args = ap.parse_args()

    preflight_local_codex(args.codex_bin)
    token = secrets.token_hex(32)
    srv, local_port = start_local_codex_bridge(
        args.codex_bin, token, max_concurrent=min(4, max(1, int(args.luna_concurrency)))
    )
    remote_port = _pick_remote_port()
    ssh_parts = shlex.split(args.ssh)
    base_ssh = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=20"]

    shim_code = REMOTE_SHIM_TEMPLATE.format(url=f"http://127.0.0.1:{remote_port}", token=token)
    remote_shim = f"/tmp/portia_codex_shim_{remote_port}.py"

    remote_cmds: List[str] = [
        "set -euo pipefail",
        f"cat > {remote_shim} <<'PYSHIM'\n{shim_code}\nPYSHIM",
        f"chmod 700 {remote_shim}",
        f"trap 'rm -f {remote_shim}' EXIT",
        f"export PORTIA_CODEX_BIN={remote_shim}",
        'export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:$PATH"',
        "export HF_HOME=/workspace/hf_cache HF_HUB_CACHE=/workspace/hf_cache/hub",
        "export PORTIA_PYTHON=\"$(which python3)\" TRANSFORMERS_NO_TORCHVISION=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4",
        f"cd {shlex.quote(args.remote_repo)}",
        "test -x ./target/release/portia-lab || { echo 'ERROR: pre-built ./target/release/portia-lab missing on remote host; build on Rust host first.' >&2; exit 2; }",
    ]

    fresh_bank_basename = None
    effective_bank_json = args.bank_json
    if args.fresh_seed is not None:
        raw_seed = str(args.fresh_seed).strip().lower()
        resolved_seed = (1 << 47) | secrets.randbits(47) if raw_seed == "auto" else int(raw_seed, 0)
        fresh_bank_basename = f"fresh_bank_{args.act}_{resolved_seed}.json"
        effective_bank_json = f"{args.remote_out_dir.rstrip('/')}/{fresh_bank_basename}"
        canary_flags = ""
        if args.canary_bank_json:
            canary_flags = (
                f" --canary-bank-json {shlex.quote(args.canary_bank_json)}"
                f" --canary-trees {int(args.canary_trees)}"
                f" --canary-offset {int(args.canary_offset)}"
            )
        print(f"[luna-bridge] Rolling fresh H=0-verified `{args.act}` Luna bank (seed={resolved_seed}) -> {effective_bank_json}", flush=True)
        remote_cmds.append(f"mkdir -p {shlex.quote(args.remote_out_dir)}")
        remote_cmds.append(
            f"if [ ! -f {shlex.quote(effective_bank_json)} ]; then\n"
            f"  ./target/release/portia-lab nursery "
            f"--act {shlex.quote(args.act)} "
            f"--seed {resolved_seed} "
            f"--synth-user luna "
            f"--luna-concurrency {int(args.luna_concurrency)}"
            f"{canary_flags} "
            f"--save-bank-json {shlex.quote(effective_bank_json)} "
            f"--bank-only\n"
            f"fi"
        )

    parsed_specs = []
    for sp in args.spec:
        tag, model, cart, jobs = sp.split(":", 3)
        parsed_specs.append((tag, model, cart, jobs))
        r_out = f"{args.remote_out_dir}/{tag}"
        eval_json = f"{r_out}/eval_{args.act}_{tag}.json"
        fail_jsonl = f"{r_out}/failures_{args.act}_{tag}.jsonl"
        defect_jsonl = f"{r_out}/spec_defects_{args.act}_{tag}.jsonl"
        remote_cmds.append(f"mkdir -p {shlex.quote(r_out)}")
        remote_cmds.append(
            f"if [ ! -s {shlex.quote(eval_json)} ] || [ ! -f {shlex.quote(r_out + '/EVAL_DONE')} ]; then\n"
            f"  ./target/release/portia-lab nursery "
            f"--load-bank-json {shlex.quote(effective_bank_json)} "
            f"--act {shlex.quote(args.act)} "
            f"--model {shlex.quote(model)} "
            f"--cartridge {shlex.quote(cart)} "
            f"--jobs {shlex.quote(jobs)} "
            f"--out-json {shlex.quote(eval_json)} "
            f"--failures-jsonl {shlex.quote(fail_jsonl)} "
            f"--spec-defects-jsonl {shlex.quote(defect_jsonl)}\n"
            f"  touch {shlex.quote(r_out + '/EVAL_DONE')}\n"
            f"fi"
        )
        if args.auto_branch_xray:
            remote_cmds.append(
                f"if [ ! -f {shlex.quote(r_out + '/xrays/branch_xray_summary.json')} ]; then "
                f"python3 -u scripts/portia_mech_interp_workbench.py branch-xray "
                f"--eval-json {shlex.quote(eval_json)} "
                f"--model {shlex.quote(model)} "
                f"--cartridge {shlex.quote(cart)} "
                f"--top-k {int(args.xray_top_k)} "
                f"--lenses {shlex.quote(args.xray_lenses)} "
                f"--out-dir {shlex.quote(r_out + '/xrays')}; fi"
            )

    full_remote_script = "\n".join(remote_cmds)
    ssh_cmd = (
        base_ssh
        + ["-o", "ExitOnForwardFailure=yes", "-R", f"127.0.0.1:{remote_port}:127.0.0.1:{local_port}"]
        + ssh_parts
        + [full_remote_script]
    )
    try:
        print(f"[luna-bridge] Tunneling 127.0.0.1:{remote_port} -> local codex ({len(parsed_specs)} scales)...", flush=True)
        subprocess.run(ssh_cmd, check=True)
    finally:
        srv.shutdown()

    local_root = Path(args.local_out_dir)
    local_root.mkdir(parents=True, exist_ok=True)
    host_target = ssh_parts[-1]
    ssh_opts = " ".join(shlex.quote(x) for x in (base_ssh + ssh_parts[:-1]))
    subprocess.run(
        ["rsync", "-az", "-e", ssh_opts, f"{host_target}:{args.remote_out_dir.rstrip('/')}/", f"{str(local_root)}/"],
        check=True,
    )
    print(f"[luna-bridge] Synced all evaluation receipts & X-ray .pngs -> {local_root}", flush=True)

    # Fail-fast index of all completed scales into `<local_out_dir>/frontier.sqlite` (zero silent swallows):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mech_interp.frontier_db import index_eval_report_into_db

    db_out = Path(args.frontier_db) if args.frontier_db else (local_root / "frontier.sqlite")
    round_name = args.round_tag or (local_root.parent.name if local_root.name == "eval" else local_root.name)
    repo_root = Path(__file__).resolve().parents[2]
    local_bank = (
        (local_root / fresh_bank_basename)
        if fresh_bank_basename is not None
        else (repo_root / args.bank_json)
    )
    for tag, _model, _cart, _jobs in parsed_specs:
        ev_local = local_root / tag / f"eval_{args.act}_{tag}.json"
        fl_local = local_root / tag / f"failures_{args.act}_{tag}.jsonl"
        if not ev_local.is_file():
            raise RuntimeError(f"Expected synced evaluation report missing at {ev_local}")
        idx_res = index_eval_report_into_db(
            db_out,
            round_tag=round_name,
            scale_tag=tag,
            eval_json_path=ev_local,
            failures_jsonl_path=fl_local if fl_local.is_file() else None,
            bank_json_path=local_bank if local_bank.is_file() else None,
        )
        print(f"[frontier-db] Indexed {idx_res['run_id']} ({idx_res['rooms_indexed']} rooms) -> {db_out}", flush=True)


if __name__ == "__main__":
    main()
