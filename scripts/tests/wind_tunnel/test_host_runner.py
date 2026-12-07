"""Tests for Layer 1a (`daemon_supervisor`) and Layer 1b (`host_runner`, `specs`) of `wsm_cavalry.wind_tunnel`."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from wsm_cavalry import wind_tunnel
from wsm_cavalry.wind_tunnel import (
    CompileRungSpec,
    DaemonSupervisionError,
    DaemonSupervisor,
    EvalSuiteRunSpec,
    HostPipelineSpec,
    PreflightOmissionError,
    PreflightSmokeSpec,
    pack_compact_results_archive,
    resolve_cached_hf_snapshot,
    resolve_repo_root,
    run_host_pipeline,
    verify_no_expected_omissions,
    verify_worker_proc_cmdline,
)


def _wind_tunnel_pkg_dir() -> Path:
    return resolve_repo_root() / "scripts" / "wsm_cavalry" / "wind_tunnel"


class HostLayerStaticHygieneTests(unittest.TestCase):
    def test_layer1_has_zero_colab_imports_and_zero_hardcoded_host_paths(self) -> None:
        pkg_dir = _wind_tunnel_pkg_dir()
        py_files = sorted(pkg_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for sub_dir in {p.parent for p in py_files}:
            self.assertLessEqual(len(list(sub_dir.glob("*.py"))), 8, str(sub_dir))

        forbidden_path_prefixes = ("/" + "home/", "/" + "srv/")
        forbidden_tokens = ("pk" + "ill", "pg" + "rep", "bash -lc")
        host_only_rel = {
            "core/specs.py",
            "core/daemon_supervisor.py",
            "core/host_common.py",
            "qwen_sql/specs.py",
            "qwen_sql/host_runner.py",
        }

        for py_path in py_files:
            rel_str = py_path.relative_to(pkg_dir).as_posix()
            source = py_path.read_text(encoding="utf-8")
            lines = source.splitlines()
            self.assertLessEqual(len(lines), 600, f"{rel_str} exceeded <= 600 LOC budget ({len(lines)})")
            if py_path.name == "remote_driver.py":
                self.assertLessEqual(len(lines), 200, f"{rel_str} exceeded <= 200 LOC ({len(lines)})")
            for needle in forbidden_path_prefixes + forbidden_tokens:
                self.assertNotIn(needle, source, f"Forbidden token {needle!r} in {rel_str}")

            tree = ast.parse(source, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                            self.assertIs(kw.value.value, False, f"shell=True forbidden in {rel_str}")
                mod_names = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module]
                    if isinstance(node, ast.ImportFrom) and node.module
                    else []
                )
                for mname in mod_names:
                    low = mname.lower()
                    if rel_str in host_only_rel:
                        self.assertNotIn("colab", low, rel_str)
                        self.assertNotIn("fleet", low, rel_str)
                    if rel_str.startswith("core/"):
                        self.assertNotIn("qwen_sql", low, rel_str)
                        self.assertNotIn("inkling_exo", low, rel_str)
                    elif rel_str.startswith("qwen_sql/"):
                        self.assertNotIn("inkling_exo", low, rel_str)
                    elif rel_str.startswith("inkling_exo/"):
                        self.assertNotIn("qwen_sql", low, rel_str)


class ProcCmdlineAndSupervisorTests(unittest.TestCase):
    def test_verify_worker_proc_cmdline_accepts_matching_worker_and_rejects_unrelated(self) -> None:
        with TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            (proc_root / "4242").mkdir(parents=True)
            (proc_root / "4242" / "cmdline").write_bytes(
                b"/usr/bin/python3\x00-u\x00/content/portia_wt/scripts/portia_qwen_http_worker.py\x00"
                b"--model-path\x00Qwen/Qwen3.5-0.8B\x00--http-host\x00127.0.0.1\x00--http-port\x0018880\x00"
            )
            (proc_root / "9999").mkdir(parents=True)
            (proc_root / "9999" / "cmdline").write_bytes(
                b"/usr/bin/python3\x00-m\x00http.server\x00--http-port\x0018880\x00"
            )
            (proc_root / "7777").mkdir(parents=True)
            (proc_root / "7777" / "cmdline").write_bytes(
                b"/usr/bin/python3\x00/content/portia_wt/scripts/portia_qwen_http_worker.py\x00--http-port\x00188801\x00"
            )

            self.assertTrue(verify_worker_proc_cmdline(4242, 18880, proc_root=proc_root))
            self.assertFalse(verify_worker_proc_cmdline(4242, 18881, proc_root=proc_root))
            self.assertFalse(verify_worker_proc_cmdline(9999, 18880, proc_root=proc_root))
            self.assertFalse(verify_worker_proc_cmdline(7777, 18880, proc_root=proc_root))
            self.assertFalse(verify_worker_proc_cmdline(123456, 18880, proc_root=proc_root))

    def test_stop_port_terminates_verified_warm_worker_and_rejects_unverified_pid(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            proc_root = Path(tmp) / "proc"
            (proc_root / "5150").mkdir(parents=True)
            (proc_root / "5150" / "cmdline").write_bytes(
                b"python3\x00-u\x00/opt/scripts/portia_qwen_http_worker.py\x00--http-port\x0018881\x00"
            )
            (proc_root / "6160").mkdir(parents=True)
            (proc_root / "6160" / "cmdline").write_bytes(b"/sbin/init\x00")

            sup = DaemonSupervisor(ws, proc_root=proc_root)

            # Control: verified worker PID receives SIGTERM cleanly.
            health_seq = [{"status": "ok", "executable_ready": True, "worker_pid": 5150}, None]
            with (
                patch.object(wind_tunnel, "probe_daemon_health", side_effect=health_seq),
                patch.object(wind_tunnel.os, "kill") as kill_mock,
            ):
                self.assertTrue(sup.stop_port(18881, wait_timeout=1.0))
                kill_mock.assert_called_once_with(5150, signal.SIGTERM)

            # Witness: unverified PID raises DaemonSupervisionError and NEVER calls os.kill.
            with (
                patch.object(
                    wind_tunnel,
                    "probe_daemon_health",
                    return_value={"status": "ok", "executable_ready": True, "worker_pid": 6160},
                ),
                patch.object(wind_tunnel.os, "kill") as kill_mock,
            ):
                with self.assertRaises(DaemonSupervisionError):
                    sup.stop_port(18881, wait_timeout=0.5)
                kill_mock.assert_not_called()

    def test_ensure_daemon_spawns_exact_argv_and_drains_vram_for_4b(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            scripts_dir = ws / "scripts"
            scripts_dir.mkdir(parents=True)
            sup = DaemonSupervisor(ws, scripts_dir=scripts_dir)

            fake_proc = MagicMock()
            fake_proc.poll.return_value = None

            popen_calls: list[tuple[list[str], dict[str, object]]] = []

            def fake_popen(cmd: list[str], **kwargs: object) -> MagicMock:
                popen_calls.append((list(cmd), dict(kwargs)))
                return fake_proc

            def fake_health(port: int, **_kw: object) -> dict[str, object] | None:
                if port == 18882 and popen_calls:
                    return {"status": "ok", "executable_ready": True, "worker_pid": 8080}
                return None

            owned_08b = MagicMock()
            owned_08b.poll.return_value = None
            owned_08b.wait.side_effect = [subprocess.TimeoutExpired(cmd="worker", timeout=15.0), 0]
            sup._owned_procs[18880] = owned_08b

            with (
                patch.object(wind_tunnel, "query_free_vram_mib", return_value=24000),
                patch.object(wind_tunnel, "probe_daemon_health", side_effect=fake_health),
                patch.object(wind_tunnel.subprocess, "Popen", side_effect=fake_popen),
            ):
                url = sup.ensure_daemon(
                    "4b_post",
                    "Qwen/Qwen3.5-4B",
                    eff_model="/cache/snapshots/qwen4b",
                    has_custom_path=True,
                )

            self.assertEqual(url, "http://127.0.0.1:18882")
            owned_08b.terminate.assert_called_once()
            owned_08b.kill.assert_called_once()
            self.assertEqual(len(popen_calls), 1)
            spawn_argv, spawn_kw = popen_calls[0]
            self.assertEqual(
                spawn_argv,
                [
                    sys.executable,
                    "-u",
                    str(scripts_dir / "portia_qwen_http_worker.py"),
                    "--model-path",
                    "/cache/snapshots/qwen4b",
                    "--http-host",
                    "127.0.0.1",
                    "--http-port",
                    "18882",
                    "--blob-dir",
                    str(ws / "daemon_blobs" / "4b_post"),
                    "--model-family",
                    "Qwen/Qwen3.5-4B",
                ],
            )
            self.assertIs(spawn_kw.get("start_new_session"), True)
            self.assertIs(spawn_kw.get("shell"), False)


class PreflightAndPipelineTests(unittest.TestCase):
    def test_resolve_cached_hf_snapshot_prefers_local_files_only(self) -> None:
        with TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snap_rev1"
            snap.mkdir()
            with patch.object(wind_tunnel, "_snapshot_download", return_value=str(snap)) as dl:
                resolved = resolve_cached_hf_snapshot("Qwen/Qwen3.5-0.8B")
                self.assertEqual(resolved, snap.resolve())
                dl.assert_called_once_with("Qwen/Qwen3.5-0.8B", local_files_only=True)

            calls: list[bool] = []

            def miss_then_hit(_repo: str, *, local_files_only: bool = False) -> str:
                calls.append(local_files_only)
                if local_files_only:
                    raise FileNotFoundError("not cached yet")
                return str(snap)

            with patch.object(wind_tunnel, "_snapshot_download", side_effect=miss_then_hit):
                resolved2 = resolve_cached_hf_snapshot("Qwen/Qwen3.5-2B")
                self.assertEqual(resolved2, snap.resolve())
                self.assertEqual(calls, [True, False])

    def test_preflight_omission_control_vs_witnesses(self) -> None:
        control_scorecard = {
            "schema_version": "portia-compile-scorecard-v1",
            "stages": {
                "OrientTrunk": {
                    "disposition": "fitted",
                    "receiver_groups": {"orient_leaf": 0},
                },
                "OptionalStage": {
                    "disposition": "omitted",
                    "receiver_groups": {"opt_leaf": 1},
                },
            },
        }
        control_cartridge = {
            "compilation": {
                "interference": {
                    "allocated_groups": 2,
                    "omitted_groups": [1],
                }
            }
        }
        # [control]: OrientTrunk is fitted and group 0 is disjoint from omitted_groups=[1].
        verify_no_expected_omissions(
            control_scorecard,
            control_cartridge,
            expected_stages=("OrientTrunk",),
        )

        # [witness 1]: expected stage itself has disposition == "omitted".
        with self.assertRaises(PreflightOmissionError) as ctx_stage:
            verify_no_expected_omissions(
                control_scorecard,
                control_cartridge,
                expected_stages=("OrientTrunk", "OptionalStage"),
            )
        self.assertIn("OptionalStage", ctx_stage.exception.omitted_stages)

        # [witness 2]: stage marked fitted in scorecard, but its receiver group intersects cartridge omitted_groups.
        witness_cartridge = {
            "compilation": {
                "interference": {
                    "allocated_groups": 2,
                    "omitted_groups": [0, 1],
                }
            }
        }
        with self.assertRaises(PreflightOmissionError) as ctx_group:
            verify_no_expected_omissions(
                control_scorecard,
                witness_cartridge,
                expected_stages=("OrientTrunk",),
            )
        self.assertEqual(ctx_group.exception.intersecting_groups, {"OrientTrunk": (0,)})

    def test_run_host_pipeline_and_compact_archive_excludes_safetensors_and_stage_cache(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            snap_dir = Path(tmp) / "hf_snap_08b"
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.json").write_text("{}", encoding="utf-8")

            recorded_runs: list[tuple[list[str], dict[str, object]]] = []

            def fake_subproc_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                self.assertIs(kwargs.get("shell"), False)
                for forbidden in ("bash", "sh", "pk" + "ill", "pg" + "rep"):
                    self.assertNotEqual(Path(argv[0]).name, forbidden)
                recorded_runs.append((list(argv), dict(kwargs)))

                if argv[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(argv, 0, stdout="10240\n", stderr="")

                if "--oracle-capture-out" in argv:
                    cap_out = Path(argv[argv.index("--oracle-capture-out") + 1])
                    cap_out.parent.mkdir(parents=True, exist_ok=True)
                    cap_out.write_text('{"schema":"capture"}', encoding="utf-8")
                    # Multi-GB capture sidecars and stage_cache tensors on NVMe that MUST NOT enter archive:
                    (cap_out.parent / "cap.activations.safetensors").write_bytes(b"ACT_TENSORS")
                    (cap_out.parent / "cap.operands.safetensors").write_bytes(b"OP_TENSORS")
                    return subprocess.CompletedProcess(argv, 0, stdout="harvest ok", stderr="")

                if len(argv) >= 2 and argv[1] == "compile":
                    cart_out = Path(argv[argv.index("--out-json") + 1])
                    sc_out = Path(argv[argv.index("--scorecard-out-json") + 1])
                    cache_dir = Path(argv[argv.index("--stage-observation-cache") + 1])
                    (cache_dir / "obs_0.safetensors").write_bytes(b"STAGE_CACHE")
                    # Also plant a stray .safetensors inside cartridges/ to prove explicit exclusion:
                    (cart_out.parent / "stray_weights.safetensors").write_bytes(b"STRAY")
                    cart_out.write_text(
                        json.dumps({"compilation": {"interference": {"allocated_groups": 1, "omitted_groups": []}}}),
                        encoding="utf-8",
                    )
                    sc_out.write_text(
                        json.dumps({
                            "stages": {"OrientTrunk": {"disposition": "fitted", "receiver_groups": {"leaf": 0}}}
                        }),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(argv, 0, stdout="compile ok", stderr="")

                if "--out-json" in argv and "nursery" in argv:
                    rep_out = Path(argv[argv.index("--out-json") + 1])
                    fail_out = Path(argv[argv.index("--failures-jsonl") + 1])
                    rep_out.write_text(json.dumps({"overall": {"passed": 12, "nodes": 12}}), encoding="utf-8")
                    fail_out.write_text("", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="eval ok", stderr="")

                if "branch-xray" in argv:
                    out_d = Path(argv[argv.index("--out-dir") + 1])
                    (out_d / "overview.png").write_bytes(b"\x89PNG_MOCK")
                    return subprocess.CompletedProcess(argv, 0, stdout="xray ok", stderr="")

                raise AssertionError(f"Unexpected subprocess argv: {argv!r}")

            spec = HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                workspace_root=str(ws),
                worker_transport="resident-http",
                keep_daemons=False,
                harvest_cal_bank="cal_24w.json",
                compile_rungs=(
                    CompileRungSpec(
                        rung_tag="r1_orient",
                        enable_stages=("OrientTrunk",),
                        preflight_smoke=PreflightSmokeSpec(expected_stages=("OrientTrunk",)),
                    ),
                ),
                eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),),
                with_xray=True,
                model_path_override=str(snap_dir),
            )
            archive_a = Path(tmp) / "out_a.tar.gz"
            archive_b = Path(tmp) / "out_b.tar.gz"

            with (
                patch.object(wind_tunnel.subprocess, "run", side_effect=fake_subproc_run),
                patch.object(
                    wind_tunnel,
                    "probe_daemon_health",
                    return_value={"status": "ok", "executable_ready": True, "worker_pid": 4000},
                ),
                patch.object(wind_tunnel, "verify_worker_proc_cmdline", return_value=True),
                patch.object(wind_tunnel.os, "kill"),
            ):
                manifest = run_host_pipeline(spec, out_archive=archive_a)
                pack_compact_results_archive(ws, archive_b, manifest_extra={
                    "scale_tag": spec.scale_tag,
                    "model_id": spec.model_id,
                    "resolved_checkpoint_dir": str(snap_dir.resolve()),
                    "runs": manifest["runs"],
                })

            # Deterministic byte-identical archives:
            self.assertEqual(archive_a.read_bytes(), archive_b.read_bytes())

            with tarfile.open(archive_a, "r:gz") as tf:
                names = tf.getnames()
            self.assertIn("host_run_manifest.json", names)
            self.assertIn("cartridges/cartridge_r1_orient_08b_post.json", names)
            self.assertIn("scorecards/scorecard_r1_orient_08b_post.json", names)
            self.assertIn("reports/r1_orient_dev12_luna_08b_post.json", names)
            self.assertIn("xrays/r1_orient_dev12_luna_08b_post/overview.png", names)
            for name in names:
                self.assertFalse(name.endswith(".safetensors"), f"Forbidden safetensors in archive: {name}")
                self.assertNotIn("stage_cache", name)
                self.assertNotIn("captures/", name)

            for rel_p, exp_digest in manifest["files_sha256"].items():
                actual = hashlib.sha256((ws / rel_p).read_bytes()).hexdigest()
                self.assertEqual(actual, exp_digest)

    def test_spec_rebind_validation_and_roundtrip(self) -> None:
        spec = HostPipelineSpec(
            scale_tag="08b_post",
            model_id="Qwen/Qwen3.5-0.8B",
            rebind_source_rel_path="rebind_src/08b_post/captures_cal_24w_08b_post.json",
            include_stock_baseline=True,
            compile_rungs=(CompileRungSpec(rung_tag="r1", enable_stages=("OrientTrunk",)),),
            eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),),
        )
        self.assertFalse(spec.has_harvest)
        self.assertTrue(spec.has_capture_input)
        self.assertEqual(HostPipelineSpec.from_json(spec.to_json()), spec)

        with self.assertRaises(ValueError):
            HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                compile_rungs=(CompileRungSpec(rung_tag="r1", enable_stages=("OrientTrunk",)),),
            )
        with self.assertRaises(ValueError):
            HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                harvest_cal_worlds=4,
                rebind_source_rel_path="rebind_src/08b_post/captures_cal.json",
            )
        with self.assertRaises(ValueError):
            HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                rebind_source_rel_path="../escape.json",
            )

    def test_rebind_capture_and_co_resident_stock_baseline_pipeline(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            snap_dir = Path(tmp) / "hf_snap_08b"
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.json").write_text("{}", encoding="utf-8")
            src_rel = "rebind_src/08b_post/captures_cal_24w_08b_post.json"
            src_cap = ws / src_rel
            src_cap.parent.mkdir(parents=True)
            src_cap.write_text('{"schema":"portable_capture"}', encoding="utf-8")

            recorded_argvs: list[list[str]] = []

            def fake_subproc_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                self.assertIs(kwargs.get("shell"), False)
                recorded_argvs.append(list(argv))
                if argv[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(argv, 0, stdout="18000\n", stderr="")
                if "--rebind-capture-from" in argv:
                    cap_out = Path(argv[argv.index("--oracle-capture-out") + 1])
                    cap_out.parent.mkdir(parents=True, exist_ok=True)
                    cap_out.write_text('{"schema":"rebound_capture"}', encoding="utf-8")
                    (cap_out.parent / "captures_rebound_08b_post.operands.safetensors").write_bytes(b"OPS")
                    return subprocess.CompletedProcess(argv, 0, stdout="rebind ok", stderr="")
                if len(argv) >= 2 and argv[1] == "compile":
                    cart_out = Path(argv[argv.index("--out-json") + 1])
                    sc_out = Path(argv[argv.index("--scorecard-out-json") + 1])
                    cart_out.write_text(
                        json.dumps({"compilation": {"interference": {"allocated_groups": 1, "omitted_groups": []}}}),
                        encoding="utf-8",
                    )
                    sc_out.write_text(
                        json.dumps({"stages": {"OrientTrunk": {"disposition": "fitted", "receiver_groups": {"l": 0}}}}),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(argv, 0, stdout="compile ok", stderr="")
                if "--out-json" in argv and "nursery" in argv:
                    rep_out = Path(argv[argv.index("--out-json") + 1])
                    fail_out = Path(argv[argv.index("--failures-jsonl") + 1])
                    rep_out.write_text(json.dumps({"overall": {"passed": 10, "nodes": 12}}), encoding="utf-8")
                    fail_out.write_text("", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="eval ok", stderr="")
                raise AssertionError(f"Unexpected subprocess argv: {argv!r}")

            spec = HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                workspace_root=str(ws),
                arm_prefix="wt_stock",
                rebind_source_rel_path=src_rel,
                include_stock_baseline=True,
                compile_rungs=(
                    CompileRungSpec(rung_tag="r1_orient", enable_stages=("OrientTrunk",)),
                    CompileRungSpec(rung_tag="r1_thinking_3subcone", enable_stages=("ThinkingStance",)),
                ),
                eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),),
                model_path_override=str(snap_dir),
            )
            archive = Path(tmp) / "rebind_stock_results.tar.gz"
            fake_daemon = MagicMock()
            fake_daemon.poll.return_value = None
            popen_calls: list[list[str]] = []

            def fake_popen(cmd: list[str], **_kw: object) -> MagicMock:
                popen_calls.append(list(cmd))
                return fake_daemon

            def fake_health(port: int, **_kw: object) -> dict[str, object] | None:
                if port == 18880 and popen_calls:
                    return {"status": "ok", "executable_ready": True, "worker_pid": 99_999_999}
                return None

            with (
                patch.object(wind_tunnel.subprocess, "run", side_effect=fake_subproc_run),
                patch.object(wind_tunnel.subprocess, "Popen", side_effect=fake_popen),
                patch.object(wind_tunnel, "probe_daemon_health", side_effect=fake_health),
            ):
                manifest = run_host_pipeline(spec, out_archive=archive)

            # Resident HTTP daemon spawned ONCE and reused across Stock + Rung 1 + Rung 2!
            self.assertEqual(len(popen_calls), 1)

            # 1. Rebind ran first without any live harvest flags (--calibration-worlds / --load-bank-json on capture)
            rebind_idx = next(i for i, cmd in enumerate(recorded_argvs) if "--rebind-capture-from" in cmd)
            compile_indices = [i for i, cmd in enumerate(recorded_argvs) if len(cmd) >= 2 and cmd[1] == "compile"]
            self.assertEqual(len(compile_indices), 2)
            self.assertLess(rebind_idx, compile_indices[0])
            rebind_cmd = recorded_argvs[rebind_idx]
            expected_rebound = str(ws.resolve() / "captures" / "08b_post" / "captures_rebound_08b_post.json")
            self.assertEqual(
                rebind_cmd,
                [
                    str(ws.resolve() / "bin" / "portia-lab"),
                    "nursery",
                    "--app",
                    "sql",
                    "--rebind-capture-from",
                    str(ws.resolve() / src_rel),
                    "--model",
                    str(snap_dir.resolve()),
                    "--model-family",
                    "Qwen/Qwen3.5-0.8B",
                    "--oracle-capture-out",
                    expected_rebound,
                ],
            )
            for cmd in recorded_argvs:
                if "--oracle-capture-out" in cmd:
                    self.assertIn("--rebind-capture-from", cmd)
            for comp_i in compile_indices:
                comp_cmd = recorded_argvs[comp_i]
                self.assertEqual(comp_cmd[comp_cmd.index("--input-json") + 1], expected_rebound)

            # 2. Stock + Rung 1 + Rung 2 evaluated in one pipeline call on resident HTTP worker
            eval_cmds = [cmd for cmd in recorded_argvs if "nursery" in cmd and "--out-json" in cmd]
            cart_args = [cmd[cmd.index("--cartridge") + 1] for cmd in eval_cmds]
            self.assertEqual(
                cart_args,
                [
                    "none",
                    str(ws.resolve() / "cartridges" / "cartridge_r1_orient_08b_post.json"),
                    str(ws.resolve() / "cartridges" / "cartridge_r1_thinking_3subcone_08b_post.json"),
                ],
            )
            self.assertEqual(
                [r["round_tag"] for r in manifest["runs"]],
                ["wt_stock_dev12_luna", "r1_orient_dev12_luna", "r1_thinking_3subcone_dev12_luna"],
            )


if __name__ == "__main__":
    unittest.main()
