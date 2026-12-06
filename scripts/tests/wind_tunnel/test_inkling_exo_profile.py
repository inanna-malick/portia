"""Tests for the `inkling_exo` Star-DAG Wind-Tunnel profile (`InklingTunnelRunSpec` & HippocraticPreflightSpec)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import wsm_cavalry
from wsm_cavalry.fleet import TunnelledWorkerEndpoint
from wsm_cavalry.wind_tunnel import (
    INKLING_DEFAULT_GPU_TIERS,
    HippocraticPreflightSpec,
    InklingTunnelRunSpec,
    build_arg_parser,
    build_local_gym_argv,
    build_visit48_xray_argv,
    execute_inkling_tunnel_run,
    run_remote_hippocratic_preflight,
)
from wsm_cavalry.wind_tunnel.inkling_exo.runner import (
    HippocraticPreflightError,
    build_hippocratic_argv,
    local_gym_env,
    validate_hippocratic_report,
)

_HABITATS = ("WarmConv", "Literary", "TechProse", "Math", "SQL", "Python", "Rust", "TypeScript", "Go", "Shell")


def _report(*, passed: bool) -> dict:
    return {
        "habitats": [{"habitat": name, "passed": passed, "mean_weighted_kl_nats": 1e-5} for name in _HABITATS],
        "ordinary_vocab_kl_h": 1e-5,
        "full_vocab_kl_h": 1e-5,
        "max_weighted_kl_nats": 1e-5 if passed else 0.42,
        "cot_truncated_pct": 0.0,
        "deepswe_firewall_clean": True,
        "stock_canary_cache_hit": False,
        "passed": passed,
    }


class _CommandResult:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode, self.stdout, self.stderr, self.argv = returncode, stdout, "", []


class _FakeLease:
    def __init__(self, session_name: str, report: dict | None) -> None:
        self.session_name = session_name
        self.report = report
        self.calls: list[list[str]] = []

    def ssh_argv(self, argv, **_: object) -> _CommandResult:
        self.calls.append([str(a) for a in argv])
        return _CommandResult(0 if (self.report or {}).get("passed") else 1)

    def download(self, remote_path: str, local_path) -> Path:
        if self.report is None:
            raise OSError("no remote report")
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_text(__import__("json").dumps(self.report), encoding="utf-8")
        return Path(local_path)


class _FakePool:
    def __init__(self, reports: list[dict], *, n_gpus: int = 2) -> None:
        self.leases = [_FakeLease(f"portia-inkling-gpu{idx}", reports[idx]) for idx in range(n_gpus)]
        self.calls: list[str] = []
        self.teardowns: list[dict] = []
        self._endpoints = tuple(
            TunnelledWorkerEndpoint(
                session_name=lease.session_name,
                local_port=18880 + idx,
                remote_port=18880,
                allocated_gpu_tier="A100",
            )
            for idx, lease in enumerate(self.leases)
        )

    def provision_all(self, **_: object):
        self.calls.append("provision_all")
        return tuple(self.leases)

    def hydrate_all(self, **_: object) -> None:
        self.calls.append("hydrate_all")

    def start_remote_daemons(self, **kwargs: object) -> None:
        self.calls.append(f"start_remote_daemons:{kwargs.get('backend_name')}")

    def open_tunnels(self, **_: object):
        self.calls.append("open_tunnels")
        return self._endpoints

    def teardown(self, *, suppress_errors: bool = False, verify_zero_active: bool = True) -> dict:
        self.calls.append("teardown")
        receipt = {"verified_zero_active": verify_zero_active, "active_assignments": 0, "hourly_cost": "0.00/hr"}
        self.teardowns.append(receipt)
        return receipt


class _FakeProc:
    def __init__(self, argv, returncode: int = 0) -> None:
        self.argv, self.returncode = list(argv), returncode

    def wait(self) -> int:
        return self.returncode


def _spec(**overrides: object) -> InklingTunnelRunSpec:
    base: dict = {"manifest_json": "/tmp/deepswe_canary5.json", "concurrency_per_gpu": 5}
    base.update(overrides)
    return InklingTunnelRunSpec(**base)


class InklingExoProfileTests(unittest.TestCase):
    def test_spec_roundtrip_and_validation(self) -> None:
        self.assertIs(wsm_cavalry.InklingTunnelRunSpec, InklingTunnelRunSpec)
        spec = _spec(with_visit48_xray=True)
        self.assertEqual(spec.gpu_tiers, INKLING_DEFAULT_GPU_TIERS)
        self.assertEqual(spec.hippocratic_preflight.habitats_count, 10)
        self.assertEqual(InklingTunnelRunSpec.from_json(spec.to_json()), spec)

        with self.assertRaises(ValueError):
            HippocraticPreflightSpec(habitats_count=9)
        with self.assertRaises(ValueError):
            HippocraticPreflightSpec(effort=1.0)
        with self.assertRaises(ValueError):
            InklingTunnelRunSpec(manifest_json="m.json", patch_eval_spec="p.json")
        with self.assertRaises(ValueError):
            InklingTunnelRunSpec(session_names=("same", "same"))

    def test_hippocratic_pass_vs_fail_closed_abort(self) -> None:
        spec = _spec()
        with tempfile.TemporaryDirectory() as out:
            ok = run_remote_hippocratic_preflight(
                _FakeLease("gpu0", _report(passed=True)), spec, local_out_dir=Path(out) / "ok"
            )
            self.assertTrue(ok["passed"])
            self.assertEqual(len(ok["habitats"]), 10)
            argv = ok["remote_argv"]
            self.assertEqual(argv[:5], ["env", f"PYTHONPATH={spec.remote_workspace_root}/py_overlay:{spec.remote_workspace_root}/scripts",
                                        f"PORTIA_SCRIPTS_DIR={spec.remote_workspace_root}/scripts", "python3", "-u"])
            self.assertEqual(argv[5:8], ["-m", "inkling_lab", "hippocratic"])
            self.assertIn("--out-json", argv)
            self.assertIn("--kl-budget-nats", argv)

            bad = _FakeLease("gpu1", _report(passed=False))
            with self.assertRaises(HippocraticPreflightError) as ctx:
                run_remote_hippocratic_preflight(bad, spec, local_out_dir=Path(out) / "fail")
            self.assertIn("FAILED", str(ctx.exception))
            with self.assertRaises(HippocraticPreflightError):
                run_remote_hippocratic_preflight(_FakeLease("gpu2", None), spec, local_out_dir=Path(out) / "missing")
            with self.assertRaises(HippocraticPreflightError):
                validate_hippocratic_report({"habitats": [], "passed": True}, session_name="x")
            skipped = run_remote_hippocratic_preflight(
                _FakeLease("gpu3", None),
                _spec(hippocratic_preflight=HippocraticPreflightSpec(enabled=False)),
                local_out_dir=Path(out) / "skip",
            )
            self.assertTrue(skipped["skipped"])
        patch_spec = _spec(hippocratic_preflight=HippocraticPreflightSpec(patch_safetensors="/tmp/p.safetensors", is_delta=True))
        self.assertIn("--is-delta", build_hippocratic_argv(patch_spec, session_name="gpu0"))

    def test_two_gpu_gym_and_visit48_xray_dispatch(self) -> None:
        spec = _spec(with_visit48_xray=True, exo_bins_dir="/opt/exo/static", docker_host="unix:///run/docker.sock")
        self.assertEqual(local_gym_env(spec, base_env={})["DOCKER_HOST"], "unix:///run/docker.sock")
        self.assertEqual(local_gym_env(spec, base_env={})["PORTIA_EXO_BINS_DIR"], "/opt/exo/static")
        endpoint = TunnelledWorkerEndpoint("portia-inkling-gpu1", 18881, 18880, "H100")
        argv = build_local_gym_argv(
            spec, endpoint=endpoint, portia_lab_bin=Path("/bin/portia-lab"), shard_out_dir=Path("/tmp/shard")
        )
        self.assertEqual(argv[:2], ["/bin/portia-lab", "gym"])
        self.assertEqual(argv[argv.index("--worker-url") + 1], "http://127.0.0.1:18881")
        self.assertEqual(argv[argv.index("--jobs") + 1], "5")
        self.assertIn("--manifest-json", argv)
        self.assertIn("--visit48-sidecar-dir", argv)
        self.assertIn("--capture-bundle-dir", argv)
        with self.assertRaises(ValueError):
            build_local_gym_argv(
                _spec(concurrency_per_gpu=9), endpoint=endpoint, portia_lab_bin=Path("/bin/portia-lab"),
                shard_out_dir=Path("/tmp/shard"),
            )
        xray = build_visit48_xray_argv(_spec(skeleton_safetensors="/tmp/sk.safetensors"), sidecar_or_bundle=Path("/tmp/sc"), out_dir=Path("/tmp/x"))
        self.assertEqual(xray[1].split("/")[-1], "portia_mech_interp_workbench.py")
        self.assertEqual(xray[2], "visit48-xray")
        self.assertEqual(xray[xray.index("--skeleton") + 1], "/tmp/sk.safetensors")

        pool, launched = _FakePool([_report(passed=True), _report(passed=True)]), []

        def fake_popen(argv, *, cwd=None, env=None):
            launched.append(list(argv))
            return _FakeProc(argv)

        with tempfile.TemporaryDirectory() as out:
            receipt = execute_inkling_tunnel_run(
                spec, local_out_dir=Path(out) / "run", pool=pool, popen_factory=fake_popen,
                portia_lab_bin="/bin/portia-lab",
            )
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(pool.calls[:3], ["provision_all", "hydrate_all", f"start_remote_daemons:inkling"])
        self.assertEqual([row["jobs"] for row in receipt["gym"]], [5, 5])
        self.assertEqual(len({row["worker_url"] for row in receipt["gym"]}), 2)
        self.assertEqual(len(receipt["xray"]), 2)
        self.assertIn("visit48-xray", launched[-1])
        self.assertEqual(receipt["teardown"]["active_assignments"], 0)
        self.assertEqual(receipt["teardown"]["hourly_cost"], "0.00/hr")

    def test_failure_still_tears_down_zero_dollars(self) -> None:
        spec = _spec()
        with tempfile.TemporaryDirectory() as out:
            pool = _FakePool([_report(passed=False), _report(passed=True)])
            with self.assertRaises(HippocraticPreflightError):
                execute_inkling_tunnel_run(spec, local_out_dir=Path(out) / "fail", pool=pool)
            self.assertEqual(pool.teardowns[-1]["active_assignments"], 0)
            self.assertTrue(pool.teardowns[-1]["verified_zero_active"])
            self.assertNotIn("provision_all", pool.calls[1:2])
            gym_pool = _FakePool([_report(passed=True), _report(passed=True)])
            with self.assertRaises(Exception):
                execute_inkling_tunnel_run(
                    spec, local_out_dir=Path(out) / "gymfail", pool=gym_pool,
                    popen_factory=lambda argv, **_: _FakeProc(argv, returncode=1),
                )
            self.assertEqual(gym_pool.teardowns[-1]["hourly_cost"], "0.00/hr")

    def test_cli_inkling_exo_and_qwen_backward_compatibility(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([
            "inkling-exo", "--suite", "canary5", "--out-dir", "/tmp/ink_out", "--exo-bins-dir", "/opt/exo",
            "--docker-host", "unix:///run/docker.sock", "--tokenizer-json", "/tmp/tokenizer.json",
            "--skeleton", "/tmp/sk.safetensors", "--portable-bins-dir", "/tmp/bins", "--resume",
            "--wheelhouse-bundle", "/tmp/wheel", "--with-visit48-xray",
        ])
        self.assertEqual(args.subcommand, "inkling-exo")
        self.assertEqual(args.gpu_tiers, "A100,H100,L4")
        self.assertEqual((args.exo_bins_dir, args.docker_host, args.tokenizer_json), ("/opt/exo", "unix:///run/docker.sock", "/tmp/tokenizer.json"))
        self.assertEqual((args.skeleton, args.portable_bins_dir, args.resume), ("/tmp/sk.safetensors", "/tmp/bins", True))

        qwen = parser.parse_args(["uplift", "--out-dir", "/tmp/q", "--models", "08b_post", "--with-xray", "--rung", "r1:a,b", "--include-stock"])
        self.assertEqual((qwen.subcommand, qwen.models, qwen.with_xray, qwen.include_stock), ("uplift", "08b_post", True, True))
        self.assertEqual(qwen.suites, "dev12_luna")
        self.assertIsNone(qwen.jobs)


if __name__ == "__main__":
    unittest.main()
