"""Tests for Layer 2 (`remote_driver`, `cli`, PEP 562 `wsm_cavalry` exports, and `0.00/hr` teardown)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import wsm_cavalry
from wsm_cavalry import wind_tunnel
from wsm_cavalry.fleet import ColabCommandError, ColabWorkerLease, CommandResult
from wsm_cavalry.wind_tunnel import (
    EvalSuiteRunSpec,
    HostPipelineSpec,
    execute_remote_wind_tunnel,
    pack_compact_results_archive,
    resolve_repo_root,
    stage_portable_bundle_tarball,
)


class RemoteDriverTests(unittest.TestCase):
    def test_pep562_lazy_exports_on_wsm_cavalry(self) -> None:
        self.assertIs(wsm_cavalry.HostPipelineSpec, HostPipelineSpec)
        self.assertIs(wsm_cavalry.PreflightOmissionError, wind_tunnel.PreflightOmissionError)
        self.assertIs(wsm_cavalry.execute_remote_wind_tunnel, execute_remote_wind_tunnel)

    def test_stage_portable_bundle_tarball_scripts_only_keeps_out_dir_clean(self) -> None:
        import shutil
        import subprocess

        real_packager = resolve_repo_root() / "scripts" / "package_portable_linux_bins.sh"
        with TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            (fake_repo / "scripts" / "wsm_cavalry").mkdir(parents=True)
            (fake_repo / "grammars").mkdir(parents=True)
            (fake_repo / "banks").mkdir(parents=True)
            shutil.copy2(real_packager, fake_repo / "scripts" / "package_portable_linux_bins.sh")
            (fake_repo / "scripts" / "wsm_cavalry" / "sample.py").write_text("X = 1\n", encoding="utf-8")
            (fake_repo / "grammars" / "sample.lark").write_text("start: \"ok\"\n", encoding="utf-8")
            (fake_repo / "banks" / "eval_dev.json").write_text("{}", encoding="utf-8")

            subprocess.run(["git", "init", "-q"], cwd=fake_repo, check=True, shell=False)
            subprocess.run(["git", "add", "."], cwd=fake_repo, check=True, shell=False)

            out_tar = Path(tmp) / "scripts_bundle.tar.gz"
            built = stage_portable_bundle_tarball(out_tar, repo_root=fake_repo, scripts_only=True)
            self.assertEqual(built, out_tar.resolve())
            self.assertTrue(built.is_file())
            with tarfile.open(built, "r:gz") as tf:
                top_entries = {name.split("/", 1)[0] for name in tf.getnames() if name}
            self.assertEqual(top_entries, {"grammars", "scripts", "SHA256SUMS"})
            self.assertNotIn("banks", top_entries)

    def test_remote_driver_teardown_on_exit_runs_on_success_and_on_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            banks_dir = tmp_path / "banks"
            banks_dir.mkdir()
            (banks_dir / "eval_controls_15n.json").write_text(
                json.dumps({"trees": [], "channel": "human_colleague"}),
                encoding="utf-8",
            )
            fake_bundle = tmp_path / "prebuilt_bundle.tar.gz"
            with tarfile.open(fake_bundle, "w:gz") as tf:
                sums = tmp_path / "SHA256SUMS"
                sums.write_text("", encoding="utf-8")
                tf.add(sums, arcname="SHA256SUMS")

            # Prepare a valid compact archive that simulated `colab download` will write locally:
            remote_ws_mock = tmp_path / "remote_ws_mock"
            (remote_ws_mock / "reports").mkdir(parents=True)
            sample_report = {
                "schema_version": "portia-nursery-report-v3",
                "self_check": False,
                "model_id": "Qwen/Qwen3.5-0.8B",
                "overall": {"nodes": 1, "passed": 1, "perfect": 1, "cleared": 0, "unbroken_passed": 1},
                "episodes": [],
            }
            (remote_ws_mock / "reports" / "wt_stock_controls15_08b_post.json").write_text(
                json.dumps(sample_report), encoding="utf-8"
            )
            sample_archive = tmp_path / "sample_results.tar.gz"
            pack_compact_results_archive(
                remote_ws_mock,
                sample_archive,
                manifest_extra={
                    "scale_tag": "08b_post",
                    "model_id": "Qwen/Qwen3.5-0.8B",
                    "runs": [
                        {
                            "round_tag": "wt_stock_controls15",
                            "scale_tag": "08b_post",
                            "report_rel_path": "reports/wt_stock_controls15_08b_post.json",
                        }
                    ],
                },
            )

            spec = HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                workspace_root="/content/portia_wt",
                eval_suites=(EvalSuiteRunSpec.parse("controls15"),),
            )

            # Case 1: Success path with teardown_on_exit=True
            colab_calls_ok: list[tuple[str, ...]] = []

            def runner_ok(
                argv: Sequence[str],
                _env: Mapping[str, str],
                _timeout: float | None = None,
                **_kw: object,
            ) -> CommandResult:
                t_argv = tuple(str(x) for x in argv)
                colab_calls_ok.append(t_argv)
                if "download" in t_argv:
                    dst = Path(t_argv[-1])
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(sample_archive.read_bytes())
                return CommandResult(t_argv, 0, "ok\n", "", 0.01)

            lease_ok = ColabWorkerLease(
                session_name="wt-test-ok",
                gpu_tier="L4",
                config_state_path=tmp_path / "ok.sessions.json",
                colab_bin="/usr/bin/colab",
                runner=runner_ok,
            )
            out_ok = tmp_path / "local_out_ok"
            db_ok = tmp_path / "frontier_ok.sqlite"

            with patch.object(wind_tunnel, "stage_portable_bundle_tarball", return_value=fake_bundle):
                manifest = execute_remote_wind_tunnel(
                    lease_ok,
                    spec,
                    local_out_dir=out_ok,
                    scripts_only=True,
                    banks_dir=banks_dir,
                    frontier_db_path=db_ok,
                    teardown_on_exit=True,
                )

            self.assertEqual(manifest["scale_tag"], "08b_post")
            self.assertTrue((out_ok / "reports" / "wt_stock_controls15_08b_post.json").is_file())
            self.assertTrue(db_ok.is_file())

            # Verify host-run invoked via ssh_argv without bash -lc, followed by stop + sessions check:
            host_run_calls = [c for c in colab_calls_ok if "host-run" in c]
            self.assertEqual(len(host_run_calls), 1)
            self.assertNotIn("bash", host_run_calls[0])
            self.assertIn("wsm_cavalry.wind_tunnel", host_run_calls[0])
            self.assertTrue(any("stop" in c and "wt-test-ok" in c for c in colab_calls_ok[-2:]))
            self.assertIn("sessions", colab_calls_ok[-1])

            # Case 2: Remote failure on host-run STILL executes stop(force=True) + colab sessions!
            colab_calls_fail: list[tuple[str, ...]] = []

            def runner_fail(
                argv: Sequence[str],
                _env: Mapping[str, str],
                _timeout: float | None = None,
                **_kw: object,
            ) -> CommandResult:
                t_argv = tuple(str(x) for x in argv)
                colab_calls_fail.append(t_argv)
                if "host-run" in t_argv:
                    return CommandResult(t_argv, 1, "", "PreflightOmissionError", 0.05)
                return CommandResult(t_argv, 0, "ok\n", "", 0.01)

            lease_fail = ColabWorkerLease(
                session_name="wt-test-fail",
                gpu_tier="L4",
                keep_warm=True,  # Even when keep_warm=True, teardown_on_exit forces stop(force=True)!
                config_state_path=tmp_path / "fail.sessions.json",
                colab_bin="/usr/bin/colab",
                runner=runner_fail,
            )
            with patch.object(wind_tunnel, "stage_portable_bundle_tarball", return_value=fake_bundle):
                with self.assertRaises(ColabCommandError):
                    execute_remote_wind_tunnel(
                        lease_fail,
                        spec,
                        local_out_dir=tmp_path / "local_out_fail",
                        scripts_only=True,
                        banks_dir=banks_dir,
                        teardown_on_exit=True,
                    )

            self.assertTrue(any("stop" in c and "wt-test-fail" in c for c in colab_calls_fail[-2:]))
            self.assertIn("sessions", colab_calls_fail[-1])


if __name__ == "__main__":
    unittest.main()
