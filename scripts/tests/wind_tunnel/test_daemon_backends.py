"""Tests for `WorkerBackendSpec` (`QWEN_HTTP_BACKEND` & `INKLING_HTTP_BACKEND`) in `core.daemon_supervisor`."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from wsm_cavalry import wind_tunnel
from wsm_cavalry.wind_tunnel import (
    INKLING_HTTP_BACKEND,
    QWEN_HTTP_BACKEND,
    WORKER_BACKENDS,
    DaemonSupervisor,
    WorkerBackendSpec,
    _proc_matches_model_path,
    post_daemon_heartbeat,
    verify_worker_proc_cmdline,
)

_INKLING_CMD = (
    b"/usr/bin/python3\x00-u\x00/content/wt/scripts/portia_inkling_stdio_worker.py\x00"
    b"--model-path\x00Inkling-2-Mini\x00--http-host\x00127.0.0.1\x00--http-port\x0018880\x00"
)
_QWEN_CMD = (
    b"/usr/bin/python3\x00-u\x00/content/wt/scripts/portia_qwen_http_worker.py\x00"
    b"--model-path\x00Qwen/Qwen3.5-0.8B\x00--http-host\x00127.0.0.1\x00--http-port\x0018880\x00"
)


def _fake_proc_root(tmp: str, pids: dict[int, bytes]) -> Path:
    proc_root = Path(tmp) / "proc"
    for pid, cmdline in pids.items():
        (proc_root / str(pid)).mkdir(parents=True, exist_ok=True)
        (proc_root / str(pid) / "cmdline").write_bytes(cmdline)
    proc_root.mkdir(parents=True, exist_ok=True)
    return proc_root


class _FakeResponse:
    """Minimal `urlopen` context manager returning one JSON body and status code."""

    def __init__(self, payload: object, status: int = 200) -> None:
        self._body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


class WorkerBackendSpecTests(unittest.TestCase):
    def test_inkling_backend_budget_fits_22_5_gib_l4_and_40_gb_tiers(self) -> None:
        self.assertIsInstance(QWEN_HTTP_BACKEND, WorkerBackendSpec)
        self.assertIsInstance(INKLING_HTTP_BACKEND, WorkerBackendSpec)
        self.assertEqual(QWEN_HTTP_BACKEND.worker_script, "portia_qwen_http_worker.py")
        self.assertEqual(INKLING_HTTP_BACKEND.worker_script, "portia_inkling_stdio_worker.py")
        self.assertEqual(INKLING_HTTP_BACKEND.min_free_vram_mib, 18432)
        self.assertEqual(INKLING_HTTP_BACKEND.health_path, "/health")
        self.assertEqual(INKLING_HTTP_BACKEND.heartbeat_path, "/lease/heartbeat")
        self.assertEqual(
            INKLING_HTTP_BACKEND.default_env,
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PORTIA_LAZY_EXPERTS": "auto",
                "PORTIA_PIN_COMPRESSED_GPU": "1",
            },
        )
        self.assertNotIn("PORTIA_EXPERT_GPU_CACHE_MB", INKLING_HTTP_BACKEND.default_env)
        # `14.59 GiB` compressed experts + activations must clear both `22.5 GiB` L4 and `40 GB` A100/H100.
        self.assertLess(18432, 21000)  # 22.5 GiB L4 advertises ~21000 MiB free
        self.assertLess(18432, 40960)
        self.assertEqual(
            QWEN_HTTP_BACKEND.default_env,
            {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        self.assertIs(WORKER_BACKENDS["inkling"], INKLING_HTTP_BACKEND)
        self.assertIs(WORKER_BACKENDS["qwen"], QWEN_HTTP_BACKEND)
        with self.assertRaises(ValueError):
            WorkerBackendSpec(name="", worker_script="w.py", min_free_vram_mib=1024)
        with self.assertRaises(ValueError):
            WorkerBackendSpec(name="x", worker_script="nested/w.py", min_free_vram_mib=1024)
        with self.assertRaises(ValueError):
            WorkerBackendSpec(name="x", worker_script="w.py", min_free_vram_mib=-1)


class ProcCmdlineAcrossBackendsTests(unittest.TestCase):
    def test_cmdline_control_vs_witness_across_qwen_and_inkling(self) -> None:
        with TemporaryDirectory() as tmp:
            proc_root = _fake_proc_root(tmp, {3131: _INKLING_CMD, 4141: _QWEN_CMD, 5151: b"/sbin/init\x00"})
            # Control: each backend matches only its own worker script on the matching port.
            self.assertTrue(verify_worker_proc_cmdline(4141, 18880, proc_root=proc_root, backend=QWEN_HTTP_BACKEND))
            self.assertTrue(verify_worker_proc_cmdline(3131, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            # Witness: cross-backend acceptance and port/pid mismatches must fail closed.
            self.assertFalse(verify_worker_proc_cmdline(3131, 18880, proc_root=proc_root, backend=QWEN_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline(4141, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline(3131, 18881, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline(5151, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline(99999, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline(0, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND))
            self.assertFalse(verify_worker_proc_cmdline("pid", 18880, proc_root=proc_root))  # type: ignore[arg-type]

    def test_proc_matches_model_path_control_vs_witness(self) -> None:
        with TemporaryDirectory() as tmp:
            proc_root = _fake_proc_root(tmp, {3131: _INKLING_CMD, 4141: _QWEN_CMD})
            # Control: exact `--model-path` reuse hit for the co-resident warm worker.
            self.assertTrue(
                _proc_matches_model_path(3131, 18880, "Inkling-2-Mini", proc_root=proc_root, backend=INKLING_HTTP_BACKEND)
            )
            self.assertTrue(
                _proc_matches_model_path(4141, 18880, "Qwen/Qwen3.5-0.8B", proc_root=proc_root, backend=QWEN_HTTP_BACKEND)
            )
            # Witness: wrong model, wrong backend and wrong port all reject the warm process.
            self.assertFalse(
                _proc_matches_model_path(3131, 18880, "Inkling-2-Small", proc_root=proc_root, backend=INKLING_HTTP_BACKEND)
            )
            self.assertFalse(
                _proc_matches_model_path(3131, 18880, "Inkling-2-Mini", proc_root=proc_root, backend=QWEN_HTTP_BACKEND)
            )
            self.assertFalse(
                _proc_matches_model_path(3131, 18881, "Inkling-2-Mini", proc_root=proc_root, backend=INKLING_HTTP_BACKEND)
            )
            self.assertFalse(
                _proc_matches_model_path(4141, 18880, "Inkling-2-Mini", proc_root=proc_root, backend=QWEN_HTTP_BACKEND)
            )


class DrainBudgetTests(unittest.TestCase):
    def _supervisor(self, tmp: str, backend: WorkerBackendSpec, port_map: dict[str, int] | None = None) -> DaemonSupervisor:
        return DaemonSupervisor(
            Path(tmp) / "ws",
            backend=backend,
            port_map=port_map if port_map is not None else {"mini": 18880, "small": 18881},
            proc_root=Path(tmp) / "proc",
        )

    def test_l4_21000_mib_free_does_not_drain_inkling(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = self._supervisor(tmp, INKLING_HTTP_BACKEND)
            with (
                patch.object(wind_tunnel, "query_free_vram_mib", return_value=21000),
                patch.object(sup, "stop_port") as stop,
            ):
                self.assertEqual(sup.drain_for_scale("mini"), [])
            stop.assert_not_called()

    def test_below_18432_mib_free_drains_other_inkling_ports(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = self._supervisor(tmp, INKLING_HTTP_BACKEND)
            with (
                patch.object(wind_tunnel, "query_free_vram_mib", return_value=18431),
                patch.object(sup, "stop_port", return_value=True) as stop,
            ):
                self.assertEqual(sup.drain_for_scale("mini"), [18881])
            stop.assert_called_once_with(18881)

    def test_a100_and_h100_never_drain_inkling(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = self._supervisor(tmp, INKLING_HTTP_BACKEND)
            for free_mib in (40000, 40960, 80000):
                with (
                    patch.object(wind_tunnel, "query_free_vram_mib", return_value=free_mib),
                    patch.object(sup, "stop_port") as stop,
                ):
                    self.assertEqual(sup.drain_for_scale("mini"), [], free_mib)
                stop.assert_not_called()

    def test_inkling_scale_tag_drains_co_resident_ports_below_own_budget(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = self._supervisor(tmp, INKLING_HTTP_BACKEND, port_map={"mini": 18880, "small": 18881})
            with (
                patch.object(wind_tunnel, "query_free_vram_mib", return_value=18431),
                patch.object(sup, "stop_port", return_value=True) as stop,
            ):
                # `Inkling-2-Mini` gates on its own `18432 MiB` compressed budget; `mini` itself is spared.
                self.assertEqual(sup.drain_for_scale("mini"), [18881])
            stop.assert_called_once_with(18881)

    def test_qwen_scale_tags_keep_their_legacy_budgets(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = self._supervisor(tmp, QWEN_HTTP_BACKEND, port_map={"4b_post": 18880, "small": 18881})
            with (
                patch.object(wind_tunnel, "query_free_vram_mib", return_value=21000),
                patch.object(sup, "stop_port", return_value=True) as stop,
            ):
                # `Qwen3.5-4B` still needs `32768 MiB`, so the co-resident `small` port drains.
                self.assertEqual(sup.drain_for_scale("4b_post"), [18881])
            stop.assert_called_once_with(18881)


class SpawnAndHeartbeatTests(unittest.TestCase):
    def _spawn(self, tmp: str, backend: WorkerBackendSpec, scale_tag: str, model_id: str) -> tuple[list[str], dict]:
        ws = Path(tmp) / "ws"
        scripts_dir = ws / "scripts"
        scripts_dir.mkdir(parents=True)
        sup = DaemonSupervisor(ws, backend=backend, scripts_dir=scripts_dir, port_map={scale_tag: 18880}, proc_root=Path(tmp) / "prock")
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        calls: list[tuple[list[str], dict]] = []

        def fake_popen(cmd: list[str], **kwargs: object) -> MagicMock:
            calls.append((list(cmd), dict(kwargs)))
            return fake_proc

        def fake_health(port: int, **_kw: object) -> dict[str, object] | None:
            if calls:
                return {"status": "ok", "executable_ready": True, "worker_pid": 4242}
            return None

        with (
            patch.object(wind_tunnel, "query_free_vram_mib", return_value=21000),
            patch.object(wind_tunnel, "probe_daemon_health", side_effect=fake_health),
            patch.object(wind_tunnel.subprocess, "Popen", side_effect=fake_popen),
            patch.dict("os.environ", {"PORTIA_EXPERT_GPU_CACHE_MB": "8192"}, clear=False),
        ):
            self.assertEqual(sup.ensure_daemon(scale_tag, model_id), "http://127.0.0.1:18880")
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_inkling_spawn_argv_env_and_no_drain(self) -> None:
        with TemporaryDirectory() as tmp:
            argv, kwargs = self._spawn(tmp, INKLING_HTTP_BACKEND, "mini", "Inkling-2-Mini")
            scripts_dir = Path(tmp) / "ws" / "scripts"
            self.assertEqual(
                argv,
                [
                    sys.executable, "-u", str(scripts_dir / "portia_inkling_stdio_worker.py"),
                    "--model-path", "Inkling-2-Mini", "--http-host", "127.0.0.1",
                    "--http-port", "18880", "--blob-dir", str(Path(tmp) / "ws" / "daemon_blobs" / "mini"),
                ],
            )
            env = kwargs["env"]
            self.assertEqual(env["PORTIA_LAZY_EXPERTS"], "auto")
            self.assertEqual(env["PORTIA_PIN_COMPRESSED_GPU"], "1")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertEqual(env["MKL_NUM_THREADS"], "1")
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
            # An explicit caller override passes straight through while no default LRU cap is injected.
            self.assertEqual(env["PORTIA_EXPERT_GPU_CACHE_MB"], "8192")
            self.assertEqual(env["PORTIA_ALLOW_WIND_TUNNEL"], "1")
            self.assertIs(kwargs["start_new_session"], True)
            self.assertIs(kwargs["shell"], False)

    def test_qwen_spawn_keeps_model_path_reuse_argv(self) -> None:
        with TemporaryDirectory() as tmp:
            argv, kwargs = self._spawn(tmp, QWEN_HTTP_BACKEND, "08b_post", "Qwen/Qwen3.5-0.8B")
            self.assertEqual(argv[2], str(Path(tmp) / "ws" / "scripts" / "portia_qwen_http_worker.py"))
            self.assertEqual(argv[3:5], ["--model-path", "Qwen/Qwen3.5-0.8B"])
            self.assertNotIn("--model-family", argv)
            self.assertNotIn("PORTIA_PIN_COMPRESSED_GPU", kwargs["env"])

    def test_post_daemon_heartbeat_control_and_witnesses(self) -> None:
        with patch.object(
            wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse({"status": "ok", "idle_secs": 0.0})
        ) as urlopen:
            self.assertTrue(post_daemon_heartbeat(18880))
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:18880/lease/heartbeat")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.data, b"{}")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 3.0)

        # Custom host/path/timeout are honoured and `{}` bodies reach the worker.
        with patch.object(wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse({})) as urlopen:
            self.assertFalse(post_daemon_heartbeat(18881, host="10.0.0.5", heartbeat_path="lease/heartbeat", timeout=1.5))
        self.assertEqual(urlopen.call_args.args[0].full_url, "http://10.0.0.5:18881/lease/heartbeat")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 1.5)

        truthy = {"draining": False, "uptime_secs": 12.5}
        with patch.object(wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse(truthy)):
            self.assertTrue(post_daemon_heartbeat(18880))
        with patch.object(wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse({"status": "draining"})):
            self.assertTrue(post_daemon_heartbeat(18880))
        with patch.object(wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse(["ok"])):
            self.assertFalse(post_daemon_heartbeat(18880))
        with patch.object(
            wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse(b"not json", status=200)
        ):
            self.assertFalse(post_daemon_heartbeat(18880))
        with patch.object(wind_tunnel.urllib.request, "urlopen", return_value=_FakeResponse({"status": "ok"}, status=503)):
            self.assertFalse(post_daemon_heartbeat(18880))

    def test_post_daemon_heartbeat_fails_closed_on_network_errors(self) -> None:
        for exc in (
            urllib.error.URLError("connection refused"),
            urllib.error.HTTPError("http://127.0.0.1:18880/lease/heartbeat", 500, "boom", {}, None),
            socket.timeout("timed out"),
            ValueError("bad port"),
        ):
            with self.subTest(exc=type(exc).__name__), patch.object(
                wind_tunnel.urllib.request, "urlopen", side_effect=exc
            ):
                self.assertFalse(post_daemon_heartbeat(18880))

    def test_send_heartbeat_uses_backend_path_and_scale_port(self) -> None:
        with TemporaryDirectory() as tmp:
            sup = DaemonSupervisor(
                Path(tmp) / "ws", backend=INKLING_HTTP_BACKEND, port_map={"mini": 18880}, proc_root=Path(tmp) / "proc"
            )
            with patch.object(wind_tunnel, "post_daemon_heartbeat", return_value=True) as post:
                self.assertTrue(sup.send_heartbeat("mini"))
            post.assert_called_once_with(18880, host="127.0.0.1", heartbeat_path="/lease/heartbeat", timeout=3.0)

            with patch.object(wind_tunnel, "post_daemon_heartbeat", return_value=False) as post:
                self.assertFalse(sup.send_heartbeat("mini", timeout=0.5))
            post.assert_called_once_with(18880, host="127.0.0.1", heartbeat_path="/lease/heartbeat", timeout=0.5)

            with self.assertRaises(wind_tunnel.DaemonSupervisionError):
                sup.send_heartbeat("unknown")

            lease_free = WorkerBackendSpec(name="nolease", worker_script="w.py", min_free_vram_mib=0, heartbeat_path=None)
            sup_free = DaemonSupervisor(
                Path(tmp) / "ws", backend=lease_free, port_map={"mini": 18880}, proc_root=Path(tmp) / "proc"
            )
            with patch.object(wind_tunnel, "post_daemon_heartbeat") as post:
                self.assertTrue(sup_free.send_heartbeat("mini"))
            post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
