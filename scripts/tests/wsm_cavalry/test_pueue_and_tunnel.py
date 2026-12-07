"""Offline unit tests for `ControlMaster` SSH, warn-over-teardown `tunnel.py`/`lease.py`, and `pueue_lane.py`."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import wsm_cavalry
from wsm_cavalry import fleet
from wsm_cavalry.fleet import (
    AF_UNIX_SUN_PATH_LIMIT,
    ColabCavalryError,
    ColabCommandError,
    ColabTunnelError,
    ColabTunnelPool,
    ColabWorkerLease,
    CommandResult,
    bootstrap_pueue,
    build_rsync_ssh_transport,
    build_ssh_tunnel_argv,
    classify_pueue_task,
    ensure_control_socket_path,
    pueue_lane,
    run_gpu_stage,
    sync_outbox,
    tunnel as tun,
    wait_stage,
)


class _HostCrash(RuntimeError):
    pass


class _FakeProc:
    def __init__(self, argv: Sequence[str], **kwargs: object) -> None:
        self.argv = list(argv)
        self.kwargs = dict(kwargs)
        self.returncode: int | None = None
        self.terminations = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminations += 1
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int | None:
        del timeout
        return self.returncode

    def kill(self) -> None:
        self.terminations += 1
        self.returncode = -9


class ControlMasterAndWarnPolicyTests(unittest.TestCase):
    def test_pep562_exports_pueue_and_control_master_symbols(self) -> None:
        self.assertIs(wsm_cavalry.bootstrap_pueue, bootstrap_pueue)
        self.assertIs(wsm_cavalry.run_gpu_stage, run_gpu_stage)
        self.assertIs(wsm_cavalry.wait_stage, wait_stage)
        self.assertIs(wsm_cavalry.sync_outbox, sync_outbox)
        self.assertIs(wsm_cavalry.ensure_control_socket_path, ensure_control_socket_path)

    def test_control_master_socket_is_0700_isolated_per_session_and_under_108_bytes(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptcm_") as tmp_base:
            s0 = ensure_control_socket_path("portia-very-long-session-name-gpu0-canary-4b", base_tmp_dir=tmp_base)
            s1 = ensure_control_socket_path("portia-very-long-session-name-gpu1-canary-4b", base_tmp_dir=tmp_base)
            self.assertNotEqual(s0, s1)
            self.assertTrue(str(s0).endswith("/ctrl-%C"))
            expanded_s0 = str(s0).replace("%C", "a" * 40)
            self.assertLess(len(expanded_s0.encode("utf-8")), AF_UNIX_SUN_PATH_LIMIT)
            self.assertEqual(s0.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(s0.parent.parent.stat().st_mode & 0o777, 0o700)

            lease = ColabWorkerLease(
                session_name="wsm-l4",
                colab_bin="/usr/bin/colab",
                config_state_path=Path(tmp_base) / "wsm-l4.sessions.json",
                control_tmp_dir=tmp_base,
            )
            argv = build_ssh_tunnel_argv(lease, local_port=18880, remote_port=18880, control_socket=s0)
            self.assertIn("-M", argv)
            self.assertIn("-S", argv)
            self.assertIn(str(s0), argv)
            self.assertIn("ControlPersist=yes", argv)
            self.assertIn("ServerAliveInterval=15", argv)
            self.assertIn("ServerAliveCountMax=3", argv)
            rsync_e = build_rsync_ssh_transport(lease, control_socket=s0)
            self.assertIn(str(s0), rsync_e)
            self.assertIn("ControlMaster=auto", rsync_e)

    def test_lease_use_control_master_and_keep_warm_exception_preserves_remote(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptls_") as tmp:
            tmp_p = Path(tmp)
            recorded: list[tuple[str, ...]] = []
            warnings: list[str] = []
            drained: list[str] = []

            def runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                recorded.append(t)
                return CommandResult(t, 0, "ok\n", "", 0.01)

            lease = ColabWorkerLease(
                session_name="wsm-l4-warm",
                keep_warm=True,
                use_control_master=True,
                colab_bin="/usr/bin/colab",
                config_state_path=tmp_p / "warm.sessions.json",
                control_tmp_dir=tmp_p,
                runner=runner,
                warn_logger=warnings.append,
            )
            lease.register_outbox_drain_hook(lambda: drained.append("rsync_drained"))
            with self.assertRaises(_HostCrash):
                with lease:
                    lease.ssh_argv(["echo", "fast"])
                    raise _HostCrash("local parser hiccup")

            self.assertEqual(drained, ["rsync_drained"])
            self.assertTrue(any("ssh" == c[0] and "ControlMaster=auto" in c for c in recorded))
            self.assertTrue(any(c[:3] == ("ssh", "-O", "exit") for c in recorded))
            self.assertFalse(any("stop" in c for c in recorded))
            self.assertTrue(any("wsm-l4-warm" in w and "[WARN]" in w for w in warnings))

            # Explicit force=True stop still releases the Colab VM:
            self.assertTrue(lease.stop(force=True))
            self.assertTrue(any("stop" in c and "wsm-l4-warm" in c for c in recorded))

    def test_tunnel_pool_exit_honors_keep_warm_on_exception_while_teardown_all_enforces_zero(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="pttp_") as tmp:
            tmp_p = Path(tmp)
            colab_calls: list[tuple[str, ...]] = []
            ctl_calls: list[tuple[str, ...]] = []
            procs: list[_FakeProc] = []
            warnings: list[str] = []
            events: list[str] = []
            active_box = [1]

            def colab_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                colab_calls.append(t)
                if "stop" in t:
                    events.append("colab_stop")
                    active_box[0] = 0
                if "usage" in t:
                    return CommandResult(t, 0, f"Active assignments: {active_box[0]}\n", "", 0.01)
                if "sessions" in t:
                    body = "name: warm-gpu0\nstate: running\n" if active_box[0] > 0 else ""
                    return CommandResult(t, 0, body, "", 0.01)
                return CommandResult(t, 0, "ok\n", "", 0.01)

            def ctl_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                ctl_calls.append(t)
                events.append("ssh_ctl_exit")
                return CommandResult(t, 0, "", "", 0.005)

            tunnels = ColabTunnelPool.from_single_account(
                state_root=tmp_p,
                session_names=("warm-gpu0",),
                gpu_tiers=("L4",),
                keep_warm=True,
                colab_bin="/usr/bin/colab",
                runner=colab_runner,
                popen_factory=lambda argv, **kw: procs.append(_FakeProc(argv, **kw)) or procs[-1],
                control_tmp_dir=tmp_p,
                ssh_control_runner=ctl_runner,
                warn_logger=warnings.append,
            )
            tunnels.register_outbox_drain_hook(lambda: events.append("outbox_drain"))

            with patch.object(tun, "probe_local_tunnel_health", return_value={"ok": True}), patch.object(
                tun, "post_tunnel_heartbeat", return_value=True
            ):
                with self.assertRaises(_HostCrash):
                    with tunnels:
                        tunnels.open_tunnels()
                        raise _HostCrash("client disconnected")

            # Drain hook ran BEFORE ssh -O exit, local tunnel closed, ZERO remote colab stop calls!
            self.assertEqual(events, ["outbox_drain", "ssh_ctl_exit"])
            self.assertEqual(len(ctl_calls), 1)
            self.assertEqual(ctl_calls[0][:3], ("ssh", "-O", "exit"))
            self.assertTrue(all(p.terminations >= 1 for p in procs))
            self.assertFalse(any("stop" in c for c in colab_calls))
            self.assertEqual(active_box[0], 1)
            self.assertIsNone(tunnels._atexit_cb)
            self.assertTrue(any("warm-gpu0" in w and "[WARN]" in w for w in warnings))

            # Explicit teardown_all(verify_zero_active=True) MUST still force-stop & verify active == 0:
            stuck_runner = lambda argv, _e, _t=None: CommandResult(tuple(argv), 0, "Active assignments: 1\n", "", 0.01)  # noqa: E731
            tunnels.leases[0].runner = stuck_runner
            tunnels.assign_settle_timeout_secs = 0.0
            tunnels.assign_settle_poll_secs = 0.0
            with self.assertRaises(ColabTunnelError):
                tunnels.teardown_all(verify_zero_active=True)

            # Once stop succeeds and usage drops to 0, teardown_all verifies zero_active_verified=True:
            tunnels.leases[0].runner = colab_runner
            tunnels.leases[0]._active = True
            tunnels.leases[0]._stopped = False
            receipt = tunnels.teardown_all(verify_zero_active=True)
            self.assertEqual(receipt["stopped_sessions"], ["warm-gpu0"])
            self.assertEqual(receipt["active_assignments"], 0)
            self.assertIs(receipt["zero_active_verified"], True)


class PueueLaneTests(unittest.TestCase):
    def test_classify_pueue_task_handles_v3_and_v4_json_variants(self) -> None:
        self.assertEqual(classify_pueue_task({"status": "Queued"}), ("active", "Queued"))
        self.assertEqual(classify_pueue_task({"status": {"Running": {"start": "now"}}}), ("active", "Running"))
        self.assertEqual(classify_pueue_task({"status": {"Done": "Success"}}), ("success", "Success"))
        self.assertEqual(
            classify_pueue_task({"status": {"Done": {"result": "Success", "end": "t"}}}),
            ("success", "Success"),
        )
        kind, detail = classify_pueue_task({"status": {"Done": {"result": {"Failed": 2}}}})
        self.assertEqual(kind, "failed")
        self.assertIn("Failed", detail)

    def test_bootstrap_pueue_and_idle_fuse_never_kills_running_tasks(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptpf_") as tmp:
            tmp_p = Path(tmp)
            ssh_scripts: list[str] = []

            def runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                ssh_scripts.append(t[-1])
                return CommandResult(t, 0, "", "", 0.01)

            lease = ColabWorkerLease(
                session_name="wsm-l4",
                colab_bin="/usr/bin/colab",
                config_state_path=tmp_p / "s.json",
                control_tmp_dir=tmp_p,
                runner=runner,
            )
            meta = bootstrap_pueue(lease, remote_root="/content/wt", idle_fuse_s=1800)
            self.assertEqual(meta["groups"], {"daemon": 2, "gpu0": 1})
            self.assertEqual(len(ssh_scripts), 1)
            self.assertIn("pueued", ssh_scripts[0])
            self.assertIn("parallel 2 --group daemon", ssh_scripts[0])
            self.assertIn("parallel 1 --group gpu0", ssh_scripts[0])
            self.assertNotIn("pueue kill", ssh_scripts[0])

            # Execute the generated idle-fuse script against fake `pueue` + `nvidia-smi` binaries:
            fake_bin = tmp_p / "bin"
            fake_bin.mkdir()
            state_file = tmp_p / "pueue_state.json"
            shutdown_called = tmp_p / "shutdown_called"
            fake_pueue = fake_bin / "pueue"
            fake_pueue.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "if sys.argv[1] == 'status':\n"
                f"    print(pathlib.Path({str(state_file)!r}).read_text())\n"
                "elif sys.argv[1] == 'shutdown':\n"
                f"    pathlib.Path({str(shutdown_called)!r}).write_text('yes')\n",
                encoding="utf-8",
            )
            fake_pueue.chmod(0o755)
            fake_smi = fake_bin / "nvidia-smi"
            fake_smi.write_text("#!/bin/sh\necho 0\n", encoding="utf-8")
            fake_smi.chmod(0o755)

            hb = tmp_p / ".hb"
            hb.write_text("", encoding="utf-8")
            os.utime(hb, (1.0, 1.0))  # stale heartbeat
            marker = tmp_p / "marker.json"

            # 1) While a Running task exists, fuse resets idle timer; once Done + stale HB + 0% GPU, shuts down cleanly:
            state_file.write_text(json.dumps({"tasks": {"0": {"status": {"Running": {}}}}}), encoding="utf-8")
            fuse_code = pueue_lane._build_idle_fuse_script(str(fake_pueue), str(hb), str(marker), idle_fuse_s=1, check_s=1)
            # Replace sleep/time loop deterministically with a 3-tick simulated clock:
            driver = (
                "import pathlib\n"
                "ticks = iter([100.0, 105.0, 107.0, 109.0])\n"
                f"state_p = pathlib.Path({str(state_file)!r})\n"
                "calls = [0]\n"
                "def fake_sleep(_s):\n"
                "    calls[0] += 1\n"
                "    if calls[0] == 2:\n"
                "        state_p.write_text('{\"tasks\": {\"0\": {\"status\": {\"Done\": {\"result\": \"Success\"}}}}}')\n"
                + fuse_code.replace("time.time()", "next(ticks)").replace("time.sleep(STEP)", "fake_sleep(STEP)")
            )
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
            subprocess.run([sys.executable, "-c", driver], env=env, check=True, timeout=10.0)
            self.assertTrue(shutdown_called.is_file())
            self.assertEqual(json.loads(marker.read_text(encoding="utf-8"))["event"], "pueue_idle_fuse_shutdown")

    def test_run_gpu_stage_warns_without_sigkill_and_syncs_outbox_periodically_and_in_finally(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptrg_") as tmp:
            tmp_p = Path(tmp)
            now_box = [0.0]
            ssh_cmds: list[str] = []
            rsync_calls: list[tuple[str, ...]] = []
            warnings: list[str] = []

            # Poll 1 (t=60): Running, mtime=100
            # Poll 2 (t=400): Running, mtime=100 -> stall=340s >= 300s [WARN], sync #1 (>=120s)
            # Poll 3 (t=1300): Running, mtime=100 -> elapsed=1300s >= 1200s [WARN] + stall [WARN], sync #2
            # Poll 4 (t=1360): Done: Success -> finally sync #3!
            polls = [
                (60.0, 100, {"tasks": {"7": {"status": {"Running": {}}}}}),
                (400.0, 100, {"tasks": {"7": {"status": {"Running": {}}}}}),
                (1300.0, 100, {"tasks": {"7": {"status": {"Running": {}}}}}),
                (1360.0, 200, {"tasks": {"7": {"status": {"Done": {"result": "Success"}}}}}),
            ]

            def ssh_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                script = t[-1]
                ssh_cmds.append(script)
                if "--print-task-id" in script:
                    return CommandResult(t, 0, "7\n", "", 0.01)
                nxt_t, mtime, payload = polls.pop(0)
                now_box[0] = nxt_t
                return CommandResult(t, 0, f"{mtime}\n{json.dumps(payload)}\n", "", 0.01)

            def host_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                rsync_calls.append(t)
                return CommandResult(t, 0, "", "", 0.01)

            lease = ColabWorkerLease(
                session_name="wsm-l4",
                colab_bin="/usr/bin/colab",
                config_state_path=tmp_p / "s.json",
                control_tmp_dir=tmp_p,
                runner=ssh_runner,
            )
            local_outbox = tmp_p / "local_outbox"
            res = run_gpu_stage(
                lease,
                ["/content/wt/bin/portia-lab", "nursery", "--jobs", "4"],
                stage_name="exp0_4b",
                remote_root="/content/wt",
                local_outbox=local_outbox,
                progress_json="/content/wt/outbox/progress.json",
                poll_interval_s=60.0,
                warn_after_s=1200.0,
                stall_warn_s=300.0,
                sync_interval_s=120.0,
                host_runner=host_runner,
                warn_fn=warnings.append,
                clock=lambda: now_box[0],
                sleeper=lambda _s: None,
            )
            self.assertEqual(res["task_id"], 7)
            self.assertFalse(any("kill" in cmd or "timeout" in cmd for cmd in ssh_cmds))
            self.assertTrue(any("exceeds stall_warn_s=300.0 (no SIGKILL)" in w for w in warnings))
            self.assertTrue(any("exceeds warn_after_s=1200.0 (no SIGKILL)" in w for w in warnings))
            self.assertEqual(len(rsync_calls), 3)  # 2 periodic + 1 unconditional finally
            for rc in rsync_calls:
                self.assertEqual(rc[:4], ("rsync", "--archive", "--partial", "--delay-updates"))
                self.assertEqual(rc[4], "-e")
                self.assertIn("ctrl-%C", rc[5])

            # Verify `finally:` rsync STILL executes when a stage fails:
            rsync_calls.clear()

            def fail_ssh(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                if " log " in t[-1]:
                    return CommandResult(t, 0, "CUDA error details\n", "", 0.01)
                bad = {"tasks": {"9": {"status": {"Done": {"result": {"Failed": 1}}}}}}
                return CommandResult(t, 0, f"-1\n{json.dumps(bad)}\n", "", 0.01)

            lease.runner = fail_ssh
            with self.assertRaisesRegex(ColabCavalryError, "CUDA error details"):
                wait_stage(
                    lease,
                    9,
                    stage_name="failed_stage",
                    remote_root="/content/wt",
                    local_outbox=local_outbox,
                    host_runner=host_runner,
                    clock=lambda: 10.0,
                    sleeper=lambda _s: None,
                )
            self.assertEqual(len(rsync_calls), 1)

    def test_sync_outbox_raises_on_nonzero_rsync_and_finally_drain_warns_without_masking(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptrs_") as tmp:
            tmp_p = Path(tmp)
            warnings: list[str] = []

            def failing_rsync(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                return CommandResult(tuple(str(x) for x in argv), 23, "", "rsync: connection unexpectedly closed\n", 0.01)

            lease = ColabWorkerLease(
                session_name="wsm-l4-rsync",
                colab_bin="/usr/bin/colab",
                config_state_path=tmp_p / "s.json",
                control_tmp_dir=tmp_p,
                ssh_bin="/usr/bin/ssh-custom",
                warn_logger=warnings.append,
            )
            with self.assertRaises(ColabCommandError) as ctx:
                sync_outbox(
                    lease,
                    remote_outbox="/content/wt/outbox",
                    local_outbox=tmp_p / "out",
                    host_runner=failing_rsync,
                )
            self.assertEqual(ctx.exception.returncode, 23)
            self.assertIn("connection unexpectedly closed", str(ctx.exception))
            self.assertIsNotNone(lease._control_socket)
            self.assertIn("/usr/bin/ssh-custom", " ".join(ctx.exception.argv))

            def fail_stage_ssh(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                if " log " in t[-1]:
                    return CommandResult(t, 0, "stage exploded with OOM\n", "", 0.01)
                bad = {"tasks": {"3": {"status": {"Done": {"result": {"Failed": 1}}}}}}
                return CommandResult(t, 0, f"-1\n{json.dumps(bad)}\n", "", 0.01)

            lease.runner = fail_stage_ssh
            with self.assertRaisesRegex(ColabCavalryError, "stage exploded with OOM"):
                wait_stage(
                    lease,
                    3,
                    stage_name="oom_stage",
                    remote_root="/content/wt",
                    local_outbox=tmp_p / "out",
                    host_runner=failing_rsync,
                    warn_fn=warnings.append,
                    clock=lambda: 5.0,
                    sleeper=lambda _s: None,
                )
            self.assertTrue(
                any("[WARN]" in w and "rc=23" in w and "connection unexpectedly closed" in w for w in warnings),
                warnings,
            )

    def test_control_socket_200_char_session_mux_sun_path_budget_and_lstat_guards(self) -> None:
        long_session = "portia-cavalry-session-" + ("x" * 200)
        with TemporaryDirectory(dir="/tmp", prefix="p_") as tmp_base:
            sock = ensure_control_socket_path(long_session, base_tmp_dir=tmp_base)
            expanded = str(sock).replace("%C", "f" * 40).encode("utf-8")
            # OpenSSH muxserver_listen() appends `.XXXXXXXXXXXXXXXX` (17 bytes) + trailing `\0` (1 byte).
            self.assertLessEqual(len(expanded) + 17 + 1, AF_UNIX_SUN_PATH_LIMIT)

        # Symlink at `/tmp/.../ptssh-<uid>` (both live target and dangling target) must fail closed before chmod:
        uid = os.getuid()
        with TemporaryDirectory(dir="/tmp", prefix="psym_") as tmp_sym:
            sym_base = Path(tmp_sym)
            real_target = sym_base / "target_dir"
            real_target.mkdir()
            os.chmod(real_target, 0o755)
            (sym_base / f"ptssh-{uid}").symlink_to(real_target)
            with self.assertRaises(ColabCavalryError):
                ensure_control_socket_path("wsm-l4", base_tmp_dir=sym_base)
            self.assertEqual(real_target.stat().st_mode & 0o777, 0o755)

            (sym_base / f"ptssh-{uid}").unlink()
            (sym_base / f"ptssh-{uid}").symlink_to(sym_base / "dangling_nonexistent")
            with self.assertRaises(ColabCavalryError):
                ensure_control_socket_path("wsm-l4", base_tmp_dir=sym_base)

        # Symlink at `<sid_hash>` directory must also fail closed before chmod:
        with TemporaryDirectory(dir="/tmp", prefix="psid_") as tmp_sid:
            sid_base = Path(tmp_sid)
            first_sock = ensure_control_socket_path("wsm-l4", base_tmp_dir=sid_base)
            sid_dir = first_sock.parent
            sid_dir.rmdir()
            other_dir = sid_base / "other"
            other_dir.mkdir()
            os.chmod(other_dir, 0o755)
            sid_dir.symlink_to(other_dir)
            with self.assertRaises(ColabCavalryError):
                ensure_control_socket_path("wsm-l4", base_tmp_dir=sid_base)
            self.assertEqual(other_dir.stat().st_mode & 0o777, 0o755)

        # Wrong-UID directory must be rejected via os.lstat before os.chmod:
        with TemporaryDirectory(dir="/tmp", prefix="puid_") as tmp_uid:
            real_lstat = os.lstat

            def fake_wrong_uid_lstat(p: str | os.PathLike[str]) -> object:
                st = real_lstat(p)
                if f"ptssh-{uid}" in str(p):
                    return SimpleNamespace(st_mode=st.st_mode, st_uid=uid + 1)
                return st

            with patch.object(fleet.os, "lstat", side_effect=fake_wrong_uid_lstat), patch.object(
                fleet.os, "chmod"
            ) as mocked_chmod:
                with self.assertRaises(ColabCavalryError):
                    ensure_control_socket_path("wsm-l4", base_tmp_dir=tmp_uid)
                mocked_chmod.assert_not_called()

    def test_tunnel_pool_error_exit_teardown_false_disarms_lease_atexit_and_closes_mux(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="ptte_") as tmp:
            tmp_p = Path(tmp)
            colab_calls: list[tuple[str, ...]] = []
            ctl_calls: list[tuple[str, ...]] = []
            rsync_calls: list[tuple[str, ...]] = []
            warnings: list[str] = []
            active_box = [0]

            def colab_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                colab_calls.append(t)
                if "new" in t:
                    active_box[0] += 1
                elif "stop" in t:
                    active_box[0] = max(0, active_box[0] - 1)
                elif "usage" in t:
                    return CommandResult(t, 0, f"Active assignments: {active_box[0]}\n", "", 0.01)
                elif "sessions" in t:
                    body = "name: cold-gpu0\nname: cold-gpu1\n" if active_box[0] > 0 else ""
                    return CommandResult(t, 0, body, "", 0.01)
                return CommandResult(t, 0, "ok\n", "", 0.01)

            def ctl_runner(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                ctl_calls.append(t)
                return CommandResult(t, 0, "", "", 0.005)

            def host_rsync(argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None) -> CommandResult:
                t = tuple(str(x) for x in argv)
                rsync_calls.append(t)
                return CommandResult(t, 0, "", "", 0.005)

            tunnels = ColabTunnelPool.from_single_account(
                state_root=tmp_p,
                session_names=("cold-gpu0", "cold-gpu1"),
                gpu_tiers=("L4",),
                keep_warm=False,
                teardown_on_error=False,
                colab_bin="/usr/bin/colab",
                ssh_bin="/usr/bin/ssh-mux",
                runner=colab_runner,
                control_tmp_dir=tmp_p,
                ssh_control_runner=ctl_runner,
                warn_logger=warnings.append,
            )
            for ln in tunnels.leases:
                self.assertEqual(Path(ln.control_tmp_dir), tmp_p)
                self.assertEqual(ln.ssh_bin, "/usr/bin/ssh-mux")

            with self.assertRaises(_HostCrash):
                with tunnels:
                    # Leases provisioned with keep_warm=False -> per-lease atexit guards are armed here:
                    self.assertTrue(all(ln._atexit_cb is not None and ln._atexit_registered for ln in tunnels.leases))
                    # Exercise sync_outbox WITHOUT open_tunnels() so lease._control_socket is the sole mux tracker:
                    for ln in tunnels.leases:
                        sync_outbox(ln, remote_outbox="/content/wt/outbox", local_outbox=tmp_p / ln.session_name, host_runner=host_rsync)
                        self.assertIsNotNone(ln._control_socket)
                    raise _HostCrash("transient driver assertion")

            # Remote VMs preserved, ZERO armed atexit callbacks on pool or leases, and BOTH mux sockets closed:
            self.assertEqual(active_box[0], 2)
            self.assertFalse(any("stop" in c for c in colab_calls))
            self.assertIsNone(tunnels._atexit_cb)
            for ln in tunnels.leases:
                self.assertIsNone(ln._atexit_cb)
                self.assertFalse(ln._atexit_registered)
                self.assertIsNone(ln._control_socket)
            self.assertEqual(len(ctl_calls), 2)
            self.assertTrue(all(c[:3] == ("/usr/bin/ssh-mux", "-O", "exit") for c in ctl_calls))

            # Explicit teardown_all(verify_zero_active=True) STILL stops all preserved leases and verifies active == 0:
            receipt = tunnels.teardown_all(verify_zero_active=True)
            self.assertEqual(sorted(receipt["stopped_sessions"]), ["cold-gpu0", "cold-gpu1"])
            self.assertEqual(receipt["active_assignments"], 0)
            self.assertIs(receipt["zero_active_verified"], True)


def _locate_real_pueue_dir() -> Path | None:
    env_dir = os.environ.get("PORTIA_STATIC_PUEUE_DIR", "").strip()
    if env_dir and (Path(env_dir) / "pueue").is_file() and (Path(env_dir) / "pueued").is_file():
        return Path(env_dir)
    which_p, which_d = shutil.which("pueue"), shutil.which("pueued")
    if which_p and which_d and Path(which_p).parent == Path(which_d).parent:
        return Path(which_p).parent
    nix_store = Path("/nix/store")
    if nix_store.is_dir():
        for cand in sorted(nix_store.glob("*pueue*/bin/pueue"), reverse=True):
            if (cand.parent / "pueued").is_file():
                return cand.parent
    return None


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash") and shutil.which("flock"), "Linux bash + flock required")
class LiveBashAndRealPueuedIntegrationTests(unittest.TestCase):
    def _make_local_bash_lease(
        self,
        tmp_p: Path,
        env_overrides: Mapping[str, str],
        *,
        use_control_master: bool = True,
    ) -> ColabWorkerLease:
        bash_bin = shutil.which("bash")
        assert bash_bin is not None
        home_dir = tmp_p / ("home_rfc4254_mux" if use_control_master else "home_colab_ssh")
        home_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        exec_env = {**os.environ, **dict(env_overrides), "HOME": str(home_dir)}
        # Login `bash -lc` sources `/etc/profile` then `$HOME/.bash_profile`; exporting `PATH` and
        # arming `set -euo pipefail` here preserves NixOS/Buck2 sandbox `PATH` and strict bash flags
        # while letting `sshd`'s outer `/bin/sh -c "<space-joined RFC 4254 command>"` execute unshimmed.
        (home_dir / ".bash_profile").write_text(
            f"export PATH={shlex.quote(exec_env['PATH'])}\nset -euo pipefail\n",
            encoding="utf-8",
        )
        ssh_bin = "/usr/bin/ssh-rfc4254-fake"

        def rfc4254_openssh_runner(
            argv: Sequence[str], _env: Mapping[str, str], timeout: float | None = None
        ) -> CommandResult:
            # Emulate OpenSSH `ssh` + remote `sshd` (RFC 4254 `exec` / `man 1 ssh`):
            # extract all command tokens after `"--"` (or after destination host), join with `" "`,
            # and execute `["/bin/sh", "-c", " ".join(remote_tokens)]`.
            t = tuple(str(x) for x in argv)
            self.assertEqual(t[0], ssh_bin)
            if "-O" in t:
                return CommandResult(t, 0, "", "", 0.005)
            self.assertIn("ControlMaster=auto", t)
            if "--" in t:
                remote_tokens = t[t.index("--") + 1 :]
            else:
                remote_tokens = t[t.index("root@localhost") + 1 :]
            self.assertGreaterEqual(len(remote_tokens), 1)
            rfc4254_wire_cmd = " ".join(remote_tokens)
            proc = subprocess.run(
                ["/bin/sh", "-c", rfc4254_wire_cmd],
                env=exec_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout or 15.0,
                check=False,
            )
            return CommandResult(t, proc.returncode, proc.stdout, proc.stderr, 0.01)

        def local_colab_ssh_runner(
            argv: Sequence[str], _env: Mapping[str, str], timeout: float | None = None
        ) -> CommandResult:
            # Intercept `colab ... ssh -s <name> -- bash -lc <script>` and run against real `bash -euo pipefail`.
            t = tuple(str(x) for x in argv)
            sep = t.index("--")
            remote_argv = t[sep + 1 :]
            self.assertEqual(remote_argv[:2], ("bash", "-lc"))
            proc = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", remote_argv[2]],
                env=exec_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout or 15.0,
                check=False,
            )
            return CommandResult(t, proc.returncode, proc.stdout, proc.stderr, 0.01)

        return ColabWorkerLease(
            session_name="live-pueue-local",
            use_control_master=use_control_master,
            colab_bin="/usr/bin/colab",
            ssh_bin=ssh_bin,
            config_state_path=tmp_p / "live.sessions.json",
            control_tmp_dir=tmp_p,
            runner=rfc4254_openssh_runner if use_control_master else local_colab_ssh_runner,
        )

    @staticmethod
    def _kill_pid_file(pid_file: Path) -> None:
        if pid_file.is_file():
            try:
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except (OSError, ValueError):
                pass

    @staticmethod
    def _install_posix_sh_pueue_harness(bin_dir: Path, state_json: Path) -> None:
        """Hermetic `pueue`/`pueued` binaries executing queued commands via real `/bin/sh -c` like `pueued 4.0.1`."""
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "pueued").write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib\n"
            f"p = pathlib.Path({str(state_json)!r})\n"
            "if not p.exists(): p.write_text(json.dumps({'tasks': {}}))\n",
            encoding="utf-8",
        )
        (bin_dir / "pueue").write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, subprocess, sys\n"
            f"p = pathlib.Path({str(state_json)!r})\n"
            "cmd = sys.argv[1] if len(sys.argv) > 1 else ''\n"
            "if cmd == 'status':\n"
            "    if not p.exists(): sys.exit(1)\n"
            "    print(p.read_text())\n"
            "elif cmd in ('group', 'parallel', 'shutdown'):\n"
            "    sys.exit(0)\n"
            "elif cmd == 'log':\n"
            "    print('ok')\n"
            "elif cmd == 'add':\n"
            "    sep = sys.argv.index('--')\n"
            "    cwd = sys.argv[sys.argv.index('-w') + 1] if '-w' in sys.argv[:sep] else None\n"
            "    shell_str = ' '.join(sys.argv[sep + 1:])\n"
            "    rc = subprocess.run(['/bin/sh', '-c', shell_str], cwd=cwd).returncode\n"
            "    st = json.loads(p.read_text()) if p.exists() else {'tasks': {}}\n"
            "    tid = str(len(st['tasks']))\n"
            "    res = 'Success' if rc == 0 else {'Failed': rc}\n"
            "    st['tasks'][tid] = {'status': {'Done': {'result': res}}}\n"
            "    p.write_text(json.dumps(st))\n"
            "    print(tid)\n",
            encoding="utf-8",
        )
        (bin_dir / "pueued").chmod(0o755)
        (bin_dir / "pueue").chmod(0o755)

    @staticmethod
    def _read_proc_cmdline(pid: int) -> list[str]:
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        for _ in range(50):
            raw = cmdline_path.read_bytes()
            if raw and b"python" in raw:
                return raw.decode("utf-8", errors="replace").split("\0")
            time.sleep(0.01)
        return cmdline_path.read_bytes().decode("utf-8", errors="replace").split("\0")

    def _exercise_bootstrap_and_stage(
        self, pueue_bin_dir: Path, tmp_p: Path, *, use_control_master: bool = True
    ) -> None:
        tmp_p.mkdir(mode=0o700, parents=True, exist_ok=True)
        pueue_cfg_dir, xdg_data, xdg_run = tmp_p / "pueue_cfg", tmp_p / "xdg_data", tmp_p / "xdg_run"
        for d in (pueue_cfg_dir, xdg_data, xdg_run):
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
        remote_root_path_fallback = tmp_p / "wt_path_fallback"
        remote_root_bundled = tmp_p / "wt_bundled"
        env_vars = {
            "PATH": f"{pueue_bin_dir}:{os.environ.get('PATH', '')}",
            "PUEUE_CONFIG_DIR": str(pueue_cfg_dir),
            "XDG_CONFIG_HOME": str(pueue_cfg_dir),
            "XDG_DATA_HOME": str(xdg_data),
            "XDG_RUNTIME_DIR": str(xdg_run),
            "LITERAL": "EXPANDED_BUG_IF_SEEN",
        }
        lease = self._make_local_bash_lease(tmp_p, env_vars, use_control_master=use_control_master)
        pid_file_1 = remote_root_path_fallback / ".pueue_idle_fuse.pid"
        pid_file_2 = remote_root_bundled / ".pueue_idle_fuse.pid"
        try:
            # 1) `$PATH` fallback + double bootstrap under `bash -euo pipefail` + single flock fuse PID:
            meta1 = bootstrap_pueue(lease, remote_root=str(remote_root_path_fallback), idle_fuse_s=1800, fuse_check_interval_s=30)
            pid1 = int(pid_file_1.read_text(encoding="utf-8").strip())
            os.kill(pid1, 0)
            self.assertIn(str(pueue_bin_dir / "pueue"), self._read_proc_cmdline(pid1))

            bootstrap_pueue(lease, remote_root=str(remote_root_path_fallback), idle_fuse_s=1800, fuse_check_interval_s=30)
            self.assertEqual(int(pid_file_1.read_text(encoding="utf-8").strip()), pid1)
            os.kill(pid1, 0)
            self.assertTrue(Path(meta1["lock_path"]).is_file())

            # 1b) `ssh_bash("mkdir -p ...")` + direct `ssh_argv` across RFC 4254 OpenSSH `" ".join(...)` -> `/bin/sh -c`:
            mkdir_target = tmp_p / "dir with spaces; & $LITERAL" / "nested"
            lease.ssh_bash(
                f"mkdir -p {shlex.quote(str(mkdir_target))} && printf '%s' '$LITERAL' > {shlex.quote(str(mkdir_target / 'probe.txt'))}"
            )
            self.assertEqual((mkdir_target / "probe.txt").read_text(encoding="utf-8"), "$LITERAL")
            if use_control_master:
                direct_res = lease.ssh_argv(
                    [sys.executable, "-c", "import json, sys; print(json.dumps(sys.argv[1:]))", "a b", "$LITERAL", "x;y"]
                )
                self.assertEqual(json.loads(direct_res.stdout.strip()), ["a b", "$LITERAL", "x;y"])

            # 2) Pre-add heartbeat touch + metacharacter quoting across `bash -lc` -> `pueue add` -> `sh -c`:
            hb_file = Path(meta1["heartbeat_path"])
            os.utime(hb_file, (1.0, 1.0))
            t_before = time.time() - 1.0
            argv_out = tmp_p / "captured_argv.json"
            tricky_args = [
                "arg with spaces",
                "$LITERAL",
                "$(echo subshell_bug)",
                "`echo backtick_bug`",
                "semi;colon|pipe&amp",
                '"double_quoted"',
                "'single_quoted'",
                "",
                "*.nonexistent_glob_*",
            ]
            res = run_gpu_stage(
                lease,
                [
                    sys.executable,
                    "-c",
                    f"import json, pathlib, sys; pathlib.Path({str(argv_out)!r}).write_text(json.dumps(sys.argv[1:]))",
                    *tricky_args,
                ],
                stage_name="metachar_live",
                remote_root=str(remote_root_path_fallback),
                poll_interval_s=0.05,
            )
            self.assertGreaterEqual(hb_file.stat().st_mtime, t_before)
            self.assertEqual(res["stage_name"], "metachar_live")
            self.assertEqual(json.loads(argv_out.read_text(encoding="utf-8")), tricky_args)

            # 2b) Standalone `wait_stage` over `use_control_master` + outbox drain:
            wait_marker = remote_root_path_fallback / "outbox" / "wait_stage_done.txt"
            inner_wait_cmd = " ".join(
                shlex.quote(a)
                for a in [
                    sys.executable,
                    "-c",
                    f"import pathlib, sys; pathlib.Path({str(wait_marker)!r}).write_text(sys.argv[1])",
                    "waited: $LITERAL; 'quoted'",
                ]
            )
            enq_res = lease.ssh_bash(
                f"{pueue_lane._resolve_pueue_sh(str(remote_root_path_fallback), 'P', 'pueue')}; "
                f"\"$P\" add --group gpu0 --label direct_wait --print-task-id -- {shlex.quote(inner_wait_cmd)}"
            )
            direct_tid = int(enq_res.stdout.strip().splitlines()[-1].strip())
            synced_outbox = tmp_p / "waited_local_outbox"
            rsync_seen: list[tuple[str, ...]] = []

            def fake_outbox_rsync(
                argv: Sequence[str], _env: Mapping[str, str], _timeout: float | None = None
            ) -> CommandResult:
                t = tuple(str(x) for x in argv)
                rsync_seen.append(t)
                if wait_marker.is_file():
                    synced_outbox.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(wait_marker, synced_outbox / wait_marker.name)
                return CommandResult(t, 0, "", "", 0.01)

            wait_res = wait_stage(
                lease,
                direct_tid,
                stage_name="direct_wait",
                remote_root=str(remote_root_path_fallback),
                local_outbox=synced_outbox,
                host_runner=fake_outbox_rsync,
                poll_interval_s=0.05,
            )
            self.assertEqual(wait_res["task_id"], direct_tid)
            self.assertEqual(
                (synced_outbox / "wait_stage_done.txt").read_text(encoding="utf-8"),
                "waited: $LITERAL; 'quoted'",
            )
            self.assertGreaterEqual(len(rsync_seen), 1)

            # 3) `<root>/bin/pueue` resolution precedence over `$PATH`:
            bundled_bin = remote_root_bundled / "bin"
            bundled_bin.mkdir(parents=True)
            shutil.copy2(pueue_bin_dir / "pueue", bundled_bin / "pueue")
            shutil.copy2(pueue_bin_dir / "pueued", bundled_bin / "pueued")

            bootstrap_pueue(lease, remote_root=str(remote_root_bundled), idle_fuse_s=1800, fuse_check_interval_s=30)
            bundled_pid = int(pid_file_2.read_text(encoding="utf-8").strip())
            bootstrap_pueue(lease, remote_root=str(remote_root_bundled), idle_fuse_s=1800, fuse_check_interval_s=30)
            self.assertEqual(int(pid_file_2.read_text(encoding="utf-8").strip()), bundled_pid)
            self.assertIn(str(bundled_bin / "pueue"), self._read_proc_cmdline(bundled_pid))
        finally:
            lease.close_control_master()
            self._kill_pid_file(pid_file_1)
            self._kill_pid_file(pid_file_2)
            if (pueue_bin_dir / "pueue").is_file():
                subprocess.run(
                    [str(pueue_bin_dir / "pueue"), "shutdown"],
                    env={**os.environ, **env_vars},
                    capture_output=True,
                    check=False,
                    timeout=5.0,
                )
            for daemon_pid_file in xdg_data.rglob("*.pid"):
                self._kill_pid_file(daemon_pid_file)

    def test_live_bash_euo_pipefail_flock_and_sh_quoting_hermetic(self) -> None:
        with TemporaryDirectory(dir="/tmp", prefix="pm_") as tmp:
            tmp_p = Path(tmp)
            stub_bin = tmp_p / "sb"
            self._install_posix_sh_pueue_harness(stub_bin, tmp_p / "st.json")
            self._exercise_bootstrap_and_stage(stub_bin, tmp_p / "m", use_control_master=True)
            (tmp_p / "st.json").unlink(missing_ok=True)
            self._exercise_bootstrap_and_stage(stub_bin, tmp_p / "c", use_control_master=False)

    @unittest.skipUnless(_locate_real_pueue_dir() is not None, "real pueue/pueued binary not on PATH or /nix/store")
    def test_bootstrap_pueue_and_run_gpu_stage_against_real_pueued_rfc4254_mux(self) -> None:
        real_pueue_dir = _locate_real_pueue_dir()
        assert real_pueue_dir is not None
        with TemporaryDirectory(dir="/tmp", prefix="pr_") as tmp:
            self._exercise_bootstrap_and_stage(real_pueue_dir, Path(tmp), use_control_master=True)


if __name__ == "__main__":
    unittest.main()
