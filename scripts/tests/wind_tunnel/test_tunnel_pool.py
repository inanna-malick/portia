"""Brick C2: sequential provisioning, `/tun/m/assign` reconcile, SSH tunnels and `0.00/hr` teardown."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from wsm_cavalry import fleet
from wsm_cavalry.fleet import tunnel as tun


class _Boom(RuntimeError):
    pass


class _ProvErr(fleet.ColabCavalryError):
    def __init__(self, msg: str, tier_errors: dict[str, object] | None = None) -> None:
        super().__init__(msg)
        self.tier_errors = dict(tier_errors or {})
        self.stderr = msg
        self.stdout = ""


class _Recorder:
    """Detects overlapping `colab new` calls across leases."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.overlaps = 0
        self.calls: list[tuple[str, str]] = []

    def enter(self, name: str) -> None:
        with self.lock:
            self.active += 1
            self.overlaps += int(self.active > 1)
            self.calls.append(("start", name))

    def exit(self, name: str) -> None:
        with self.lock:
            self.active -= 1
            self.calls.append(("done", name))


class _FakeLease:
    def __init__(
        self,
        name: str,
        *,
        tier: str = "A100",
        recorder: _Recorder | None = None,
        provision_errors: list[BaseException] | None = None,
        usage_counts: list[int] | None = None,
    ) -> None:
        self.session_name = name
        self.candidate_gpu_tiers = (tier,)
        self.allocated_gpu_tier = tier
        self.high_mem = False
        self.base_env: dict[str, str] = {}
        self.reuse_existing = False
        self.is_active = False
        self.recorder = recorder or _Recorder()
        self.provision_errors = list(provision_errors or [])
        self.usage_counts = list(usage_counts or [0])
        self.sessions_output = ""
        self.colab_calls: list[tuple[str, ...]] = []
        self.ssh_calls: list[tuple[str, ...]] = []
        self.uploads: list[tuple[str, str]] = []
        self.stopped: list[str] = []
        self.barrier: threading.Barrier | None = None

    # -- provisioning -------------------------------------------------------------------------
    def provision(self, *, timeout: float | None = None) -> None:
        self.recorder.enter(self.session_name)
        try:
            if self.provision_errors:
                raise self.provision_errors.pop(0)
        finally:
            self.recorder.exit(self.session_name)

    def stop(self, *, force: bool = False, suppress_errors: bool = False) -> str:
        self.stopped.append(self.session_name)
        self.is_active = False
        return self.session_name

    # -- CLI / SSH ----------------------------------------------------------------------------
    def run_colab(self, *argv: str, timeout: float | None = None, check: bool = True) -> SimpleNamespace:
        self.colab_calls.append(tuple(argv))
        if argv and argv[0] == "usage":
            value = self.usage_counts.pop(0) if len(self.usage_counts) > 1 else self.usage_counts[0]
            return SimpleNamespace(stdout=f"Assignments for account\nActive assignments: {value}\n", stderr="")
        if argv and argv[0] == "sessions":
            return SimpleNamespace(stdout=self.sessions_output, stderr="")
        return SimpleNamespace(stdout="", stderr="")

    def _sync(self) -> None:
        if self.barrier is not None:
            self.barrier.wait(timeout=3.0)

    def ssh_argv(self, argv: list[str], *, timeout: float | None = None, check: bool = True) -> SimpleNamespace:
        self._sync()
        self.ssh_calls.append(tuple(str(a) for a in argv))
        return SimpleNamespace(stdout="", stderr="")

    def ssh_stream_tar_extract(self, tarball: Path, dest: str, *, timeout: float | None = None) -> None:
        self._sync()
        self.uploads.append((str(tarball), dest))

    def upload(self, local: Path, remote: str, *, timeout: float | None = None) -> str:
        self._sync()
        self.uploads.append((str(local), remote))
        return remote

    def build_argv(self, *args: str) -> list[str]:
        return ["/home/inanna/.local/bin/colab", "--auth=adc", "--config", f"/tmp/{self.session_name}.json", *args]

    def build_env(self) -> dict[str, str]:
        return {**self.base_env, "TUNNEL_TEST": "1"}


class _FakeProc:
    def __init__(self, argv: list[str], **kwargs: object) -> None:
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
        return self.returncode

    def kill(self) -> None:
        self.terminations += 1
        self.returncode = -9


class _FakePool:
    def __init__(self, leases: list[_FakeLease]) -> None:
        self.leases = tuple(leases)
        self._provision_parallelism = 2
        self._entered = False
        self.stop_all_calls: list[tuple[bool, bool]] = []

    def stop_all(self, *, force: bool = False, suppress_errors: bool = False) -> list[str]:
        self.stop_all_calls.append((force, suppress_errors))
        return [ln.session_name for ln in self.leases if ln.stop(force=force, suppress_errors=suppress_errors)]


class ColabTunnelPoolSequentialProvisionTests(unittest.TestCase):
    def _tunnels(self, leases: list[_FakeLease], **kwargs: object) -> tuple[tun.ColabTunnelPool, _FakePool, list[_FakeProc]]:
        pool = _FakePool(leases)
        procs: list[_FakeProc] = []

        def factory(argv: list[str], **kw: object) -> _FakeProc:
            procs.append(_FakeProc(argv, **kw))
            return procs[-1]

        tunnels = tun.ColabTunnelPool(pool, popen_factory=factory, **kwargs)
        return tunnels, pool, procs

    def test_provision_all_is_strictly_sequential_gpu0_then_gpu1(self) -> None:
        rec = _Recorder()
        gpu0 = _FakeLease("portia-inkling-gpu0", recorder=rec)
        gpu1 = _FakeLease("portia-inkling-gpu1", tier="H100", recorder=rec)
        tunnels, pool, _ = self._tunnels([gpu0, gpu1])

        self.assertEqual(
            [le.session_name for le in tunnels.provision_all()], ["portia-inkling-gpu0", "portia-inkling-gpu1"]
        )
        self.assertEqual(rec.overlaps, 0)
        self.assertEqual(
            rec.calls,
            [
                ("start", "portia-inkling-gpu0"),
                ("done", "portia-inkling-gpu0"),
                ("start", "portia-inkling-gpu1"),
                ("done", "portia-inkling-gpu1"),
            ],
        )
        self.assertEqual(pool._provision_parallelism, 1)
        self.assertEqual(gpu0.base_env["COLAB_CLI_ASSIGN_RETRIES"], "0")
        self.assertEqual(gpu0.base_env["COLAB_CLI_REQUEST_TIMEOUT"], "90")
        self.assertFalse(gpu0.high_mem or gpu1.high_mem)
        self.assertEqual(gpu0.colab_calls + gpu1.colab_calls, [])
        # Idempotent: a second call issues zero further `colab new` invocations.
        tunnels.provision_all()
        self.assertEqual(rec.calls.count(("start", "portia-inkling-gpu0")), 1)

    def test_transient_503_settles_active_assignments_before_retrying_new(self) -> None:
        rec = _Recorder()
        # `Active assignments: 2` (1 ours + 1 unnamed ghost) settles back to 1 while gpu1 retries.
        gpu0 = _FakeLease("portia-inkling-gpu0", recorder=rec, usage_counts=[2, 2, 1])
        gpu1 = _FakeLease(
            "portia-inkling-gpu1",
            recorder=rec,
            provision_errors=[_ProvErr("HTTP 503 from https://colab.research.google.com/tun/m/assign")],
        )
        tunnels, _, _ = self._tunnels([gpu0, gpu1], assign_settle_poll_secs=0.0, assign_settle_timeout_secs=10.0)

        tunnels.provision_all()
        starts = [c[1] for c in rec.calls if c[0] == "start"]
        self.assertEqual(starts[:2], ["portia-inkling-gpu0", "portia-inkling-gpu1"])
        self.assertEqual(starts[2:], ["portia-inkling-gpu1"])  # single retry after the settled 503
        self.assertEqual(rec.overlaps, 0)
        usage_calls = [c for c in gpu0.colab_calls if c[0] == "usage"]
        self.assertEqual(len(usage_calls), 3)  # 2 > expected 1, then 2 again, then settled at 1
        self.assertNotIn(("stop", "--all"), gpu0.colab_calls)
        self.assertEqual(gpu1.provision_errors, [])

    def test_ghost_reservation_with_zero_expected_is_flushed_via_stop_all(self) -> None:
        gpu0 = _FakeLease("portia-inkling-gpu0", usage_counts=[1, 1, 0])
        tunnels, _, _ = self._tunnels([gpu0], assign_settle_poll_secs=0.0, assign_settle_timeout_secs=10.0)

        self.assertEqual(tunnels.reconcile_backend_assignments(expected_active=0), 0)
        self.assertEqual([c for c in gpu0.colab_calls if c[0] == "stop"], [("stop", "--all")])
        self.assertEqual(gpu0.usage_counts, [0])

    def test_unsettled_reservation_fails_closed_instead_of_racing_new(self) -> None:
        gpu0 = _FakeLease("portia-inkling-gpu0", usage_counts=[2])
        tunnels, _, _ = self._tunnels([gpu0], assign_settle_poll_secs=0.0, assign_settle_timeout_secs=0.0)

        with self.assertRaises(tun.ColabTunnelError) as ctx:
            tunnels.reconcile_backend_assignments(expected_active=1)
        self.assertIn("Active assignments=2", str(ctx.exception))

    def test_named_session_left_server_side_is_adopted_not_duplicated(self) -> None:
        gpu0 = _FakeLease("portia-inkling-gpu0")
        gpu1 = _FakeLease("portia-inkling-gpu1", usage_counts=[1])
        gpu0.sessions_output = "name: portia-inkling-gpu1\nstate: idle\n"
        tunnels, _, _ = self._tunnels([gpu0, gpu1], assign_settle_poll_secs=0.0, assign_settle_timeout_secs=10.0)

        tunnels.reconcile_backend_assignments(expected_active=1)
        self.assertTrue(gpu1.reuse_existing)
        self.assertFalse(gpu0.reuse_existing)

    def test_gpu1_failure_rolls_back_provisioned_gpu0(self) -> None:
        rec = _Recorder()
        gpu0 = _FakeLease("portia-inkling-gpu0", recorder=rec)
        gpu1 = _FakeLease(
            "portia-inkling-gpu1", recorder=rec, provision_errors=[_ProvErr("no A100/H100/L4 capacity")]
        )
        tunnels, pool, _ = self._tunnels([gpu0, gpu1])

        with self.assertRaises(_ProvErr):
            tunnels.provision_all()
        self.assertEqual(gpu0.stopped, ["portia-inkling-gpu0"])
        self.assertEqual(gpu1.stopped, [])
        self.assertTrue([c for c in gpu0.colab_calls if c[0] in {"usage", "sessions"}])

    def test_high_mem_lease_is_rejected_fail_closed(self) -> None:
        lease = _FakeLease("portia-inkling-gpu0")
        lease.high_mem = True
        with self.assertRaises(ValueError):
            tun.ColabTunnelPool(_FakePool([lease]))

    def test_tunnel_session_names_and_endpoint_validation(self) -> None:
        self.assertEqual(tun.tunnel_session_names(2), ("portia-inkling-gpu0", "portia-inkling-gpu1"))
        with self.assertRaises(fleet.SingleAccountPolicyError):
            tun.tunnel_session_names(3)
        with self.assertRaises(ValueError):
            tun.TunnelledWorkerEndpoint(session_name="", local_port=1, remote_port=2, allocated_gpu_tier="A100")
        with self.assertRaises(ValueError):
            tun.TunnelledWorkerEndpoint(session_name="gpu0", local_port=0, remote_port=2, allocated_gpu_tier="A100")
        self.assertEqual(
            tun.parse_active_assignments_count("Active assignments: 2\n"), 2
        )
        self.assertIsNone(tun.parse_active_assignments_count("no assignments here"))


class ColabTunnelPoolParallelRuntimeTests(unittest.TestCase):
    def _provisioned(self, **kwargs: object) -> tuple[tun.ColabTunnelPool, _FakePool, list[_FakeProc], _FakeLease, _FakeLease]:
        rec = _Recorder()
        gpu0 = _FakeLease("portia-inkling-gpu0", recorder=rec)
        gpu1 = _FakeLease("portia-inkling-gpu1", tier="L4", recorder=rec)
        pool = _FakePool([gpu0, gpu1])
        procs: list[_FakeProc] = []
        tunnels = tun.ColabTunnelPool(
            pool, popen_factory=lambda argv, **kw: procs.append(_FakeProc(argv, **kw)) or procs[-1], **kwargs
        )
        tunnels.provision_all()
        return tunnels, pool, procs, gpu0, gpu1

    def test_parallel_hydration_and_daemons_across_leases(self) -> None:
        tunnels, _, _, gpu0, gpu1 = self._provisioned()
        barrier = threading.Barrier(2, timeout=3.0)
        gpu0.barrier = gpu1.barrier = barrier
        with patch.object(tun, "probe_local_tunnel_health", return_value={}), \
                patch.object(tun, "post_tunnel_heartbeat", return_value=True), \
                patch.object(fleet, "hydrate_worker_from_binary_relay") as relay:
            tunnels.hydrate_all(bundle_tarball="/tmp/bundle.tar.gz", wheelhouse_bundle="/tmp/wheelhouse.zip")
            self.assertEqual(relay.call_count, 0)
            barrier.reset()
            tunnels.start_remote_daemons(model_id="Qwen/Qwen3.5-0.8B")
            tunnels.open_tunnels()
            tunnels.teardown(suppress_errors=True)

        for lease in (gpu0, gpu1):
            restore = [c for c in lease.ssh_calls if any("gpu_wheelhouse_overlay.py" in tok for tok in c)]
            self.assertEqual(len(restore), 1)
            self.assertIn("restore", restore[0])
            self.assertIn("--verify-imports", restore[0])
            self.assertTrue(any(list(c[:3]) == ["env", "-C", "/content/portia_wind_tunnel"] and "SHA256SUMS" in c for c in lease.ssh_calls))
            self.assertTrue(any(c[0] == "env" and c[1].startswith("PYTHONPATH=") for c in lease.ssh_calls))
            self.assertTrue(any("-u" in c and "-m" in c for c in lease.ssh_calls))
            self.assertTrue(any("daemons" in c and "start" in c for c in lease.ssh_calls))
            self.assertFalse(any("--high-mem" in c for c in lease.ssh_calls))
            self.assertTrue(any(str(dst).startswith("/content/portia_wind_tunnel") for _, dst in lease.uploads))

    def test_open_tunnels_spawns_supervised_openssh_local_forwards_and_probes_health(self) -> None:
        tunnels, _, procs, gpu0, gpu1 = self._provisioned()
        probed: list[int] = []

        def _health(port: int, **_: object) -> dict[str, object]:
            probed.append(port)
            return {"ok": True}

        with patch.object(tun, "probe_local_tunnel_health", side_effect=_health), \
                patch.object(tun, "post_tunnel_heartbeat", return_value=True):
            endpoints = tunnels.open_tunnels()
            tunnels.teardown(suppress_errors=True)

        self.assertEqual([ep.session_name for ep in endpoints], ["portia-inkling-gpu0", "portia-inkling-gpu1"])
        self.assertEqual([ep.local_port for ep in endpoints], [18880, 18881])
        self.assertEqual([ep.worker_url for ep in endpoints], ["http://127.0.0.1:18880", "http://127.0.0.1:18881"])
        self.assertEqual(len(procs), 2)
        for proc, port in zip(procs, (18880, 18881)):
            self.assertEqual(proc.argv[0], "ssh")
            self.assertEqual(proc.argv[1], "-N")
            self.assertEqual(proc.argv[2:4], ["-L", f"{port}:127.0.0.1:18880"])
            self.assertIs(proc.kwargs["shell"], False)
            self.assertIs(proc.kwargs["start_new_session"], True)
            self.assertIn("--proxy-mode", " ".join(proc.argv))
            self.assertIn("-s portia-inkling-gpu", " ".join(proc.argv))
            self.assertEqual(proc.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")
            self.assertGreaterEqual(proc.terminations, 1)  # torn down, `0.00/hr`
        self.assertTrue(probed)

    def test_keepalive_heartbeats_hit_forwarded_lease_path(self) -> None:
        tunnels, _, _, _, _ = self._provisioned(heartbeat_interval_secs=0.02)
        beats: list[tuple[int, str]] = []
        delivered = threading.Event()

        def _beat(port: int, **kwargs: object) -> bool:
            beats.append((port, str(kwargs.get("heartbeat_path"))))
            if len(beats) >= 4:
                delivered.set()
            return True

        with patch.object(tun, "probe_local_tunnel_health", return_value={}), \
                patch.object(tun, "post_tunnel_heartbeat", side_effect=_beat):
            tunnels.open_tunnels()
            self.assertTrue(delivered.wait(timeout=5.0), "background /lease/heartbeat keepalive never fired")
            once = tunnels.send_heartbeats_once()
            tunnels.teardown(suppress_errors=True)

        self.assertEqual(once, {"portia-inkling-gpu0": True, "portia-inkling-gpu1": True})
        self.assertEqual({port for port, _ in beats}, {18880, 18881})
        self.assertEqual({path for _, path in beats}, {"/lease/heartbeat"})

    def test_teardown_verifies_zero_active_assignments_on_clean_exit(self) -> None:
        tunnels, pool, procs, gpu0, gpu1 = self._provisioned()
        with patch.object(tun, "probe_local_tunnel_health", return_value={}), \
                patch.object(tun, "post_tunnel_heartbeat", return_value=True):
            tunnels.open_tunnels()
            with tunnels as entered:
                self.assertIs(entered, tunnels)
            receipt = entered.teardown(suppress_errors=True)

        self.assertEqual(receipt["hourly_rate"], "0.00/hr")
        self.assertEqual(receipt["active_assignments"], 0)
        self.assertIs(receipt["zero_active_verified"], True)
        self.assertEqual(receipt["terminated_tunnels"], ["portia-inkling-gpu0", "portia-inkling-gpu1"])
        self.assertEqual(receipt["stopped_sessions"], ["portia-inkling-gpu0", "portia-inkling-gpu1"])
        self.assertEqual(pool.stop_all_calls[-1], (True, True))
        self.assertEqual(gpu0.stopped, ["portia-inkling-gpu0"])
        self.assertEqual(gpu1.stopped, ["portia-inkling-gpu1"])
        self.assertTrue(all(proc.terminations >= 1 for proc in procs))

    def test_teardown_verifies_zero_active_assignments_on_exception(self) -> None:
        tunnels, pool, procs, _, _ = self._provisioned()
        with patch.object(tun, "probe_local_tunnel_health", return_value={}), \
                patch.object(tun, "post_tunnel_heartbeat", return_value=True):
            tunnels.open_tunnels()
            with self.assertRaises(_Boom):
                with tunnels:
                    raise _Boom("gpu1 daemon died")
            receipt = tunnels.teardown(suppress_errors=True)

        self.assertEqual(receipt["active_assignments"], 0)
        self.assertIs(receipt["zero_active_verified"], True)
        self.assertEqual(receipt["hourly_rate"], "0.00/hr")
        self.assertEqual(pool.stop_all_calls[-1], (True, True))
        self.assertTrue(all(proc.terminations >= 1 for proc in procs))
        self.assertNotIn("errors", receipt)

    def test_teardown_fails_closed_when_assignments_never_reach_zero(self) -> None:
        tunnels, _, _, gpu0, _ = self._provisioned(
            assign_settle_timeout_secs=0.0, assign_settle_poll_secs=0.0
        )
        self.assertIsNotNone(tunnels._atexit_cb)
        gpu0.usage_counts = [1]
        with self.assertRaises(tun.ColabTunnelError) as ctx:
            tunnels.teardown()
        self.assertIn("Active assignments: 1", str(ctx.exception))
        self.assertIn(("stop", "--all"), gpu0.colab_calls)
        # `atexit` safety net stays armed until `zero_active_verified` succeeds (including unparseable usage).
        self.assertIsNotNone(tunnels._atexit_cb)
        with patch.object(tunnels, "_active_assignments", return_value=None):
            with self.assertRaisesRegex(tun.ColabTunnelError, "teardown unverified"):
                tunnels.teardown()
        self.assertIsNone(tunnels._teardown_receipt)
        self.assertIsNotNone(tunnels._atexit_cb)
        gpu0.usage_counts = [0]
        receipt = tunnels.teardown()
        self.assertIs(receipt["zero_active_verified"], True)
        self.assertIsNone(tunnels._atexit_cb)

    def test_atexit_lifecycle_exact_session_tokens_killpg_and_reopen_guard(self) -> None:
        import signal

        self.assertTrue(tun._listing_mentions("name: x-gpu1\nstate: idle\n", "x-gpu1"))
        self.assertFalse(tun._listing_mentions("name: x-gpu10\nstate: idle\n", "x-gpu1"))
        self.assertFalse(tun._listing_mentions("name: wsm-l4-2\n", "wsm-l4"))
        tunnels, _, procs, _, _ = self._provisioned(heartbeat_path=None)
        self.assertIsNotNone(tunnels._atexit_cb)
        with patch.object(tun, "probe_local_tunnel_health", return_value={}):
            tunnels.open_tunnels()
            first_procs = list(procs)
            tunnels.open_tunnels()
            self.assertTrue(all(p.terminations >= 1 for p in first_procs))
        tunnels.teardown()
        self.assertIsNone(tunnels._atexit_cb)
        with self.assertRaises(tun.ColabTunnelError):
            tunnels.open_tunnels()

        signals_sent: list[tuple[int, int]] = []
        alive = [True]
        stubborn = SimpleNamespace(
            pid=42424, poll=lambda: None if alive[0] else -9,
            wait=lambda timeout=None: (_ for _ in ()).throw(TimeoutError()) if alive[0] else -9,
        )
        with patch.object(tun.os, "killpg", side_effect=lambda pg, s: (signals_sent.append((pg, int(s))), alive.__setitem__(0, s != signal.SIGKILL))):
            tun._terminate_process(stubborn)
        self.assertEqual(signals_sent, [(42424, int(signal.SIGTERM)), (42424, int(signal.SIGKILL))])


if __name__ == "__main__":
    unittest.main()
