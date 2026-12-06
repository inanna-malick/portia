"""Tests for Layer 2 (`remote_driver`, `cli`, PEP 562 `wsm_cavalry` exports, and `0.00/hr` teardown)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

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

    def test_rebind_source_dir_streams_capture_and_tokenizer_excluding_safetensors(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rebind_dir = tmp_path / "portable_captures"
            scale_src = rebind_dir / "08b_post"
            scale_src.mkdir(parents=True)
            (scale_src / "captures_cal_24w_08b_post.json").write_text('{"schema":"capture"}', encoding="utf-8")
            (scale_src / "captures_cal_24w_08b_post.rebound.json").write_text('{"schema":"old_rebound"}', encoding="utf-8")
            (scale_src / "effective_tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            (scale_src / "captures_cal_24w_08b_post.activations.safetensors").write_bytes(b"HUGE_ACT_TENSORS")
            (scale_src / "captures_cal_24w_08b_post.operands.safetensors").write_bytes(b"HUGE_OP_TENSORS")

            banks_dir = tmp_path / "banks"
            banks_dir.mkdir()
            (banks_dir / "eval_development_12n.json").write_text(
                json.dumps({"trees": [], "channel": "human_colleague"}), encoding="utf-8"
            )
            fake_bundle = tmp_path / "prebuilt_bundle.tar.gz"
            with tarfile.open(fake_bundle, "w:gz") as tf:
                sums = tmp_path / "SHA256SUMS"
                sums.write_text("", encoding="utf-8")
                tf.add(sums, arcname="SHA256SUMS")

            remote_ws_mock = tmp_path / "remote_ws_mock"
            (remote_ws_mock / "reports").mkdir(parents=True)
            for stem in ("wt_stock_dev12_luna_08b_post", "r1_orient_dev12_luna_08b_post"):
                (remote_ws_mock / "reports" / f"{stem}.json").write_text(
                    json.dumps({"schema_version": "portia-nursery-report-v3", "episodes": []}), encoding="utf-8"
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
                            "round_tag": "wt_stock_dev12_luna",
                            "scale_tag": "08b_post",
                            "report_rel_path": "reports/wt_stock_dev12_luna_08b_post.json",
                        },
                        {
                            "round_tag": "r1_orient_dev12_luna",
                            "scale_tag": "08b_post",
                            "report_rel_path": "reports/r1_orient_dev12_luna_08b_post.json",
                        },
                    ],
                },
            )

            streamed_rebind_members: list[str] = []
            uploaded_spec_json: list[str] = []

            def runner_rebind(
                argv: Sequence[str],
                _env: Mapping[str, str],
                _timeout: float | None = None,
                **kw: object,
            ) -> CommandResult:
                t_argv = tuple(str(x) for x in argv)
                stdin_file = kw.get("stdin_file")
                if t_argv[-4:] == ("-xzf", "-", "-C", "/content/portia_wt/rebind_src/08b_post"):
                    self.assertIsInstance(stdin_file, Path)
                    assert isinstance(stdin_file, Path)
                    with tarfile.open(stdin_file, "r:gz") as tf:
                        streamed_rebind_members.extend(tf.getnames())
                if "upload" in t_argv and t_argv[-1] == "/content/portia_wt/spec_08b_post.json":
                    uploaded_spec_json.append(Path(t_argv[-2]).read_text(encoding="utf-8"))
                if "download" in t_argv:
                    dst = Path(t_argv[-1])
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(sample_archive.read_bytes())
                return CommandResult(t_argv, 0, "ok\n", "", 0.01)

            lease = ColabWorkerLease(
                session_name="wt-rebind",
                gpu_tier="L4",
                config_state_path=tmp_path / "rebind.sessions.json",
                colab_bin="/usr/bin/colab",
                runner=runner_rebind,
            )
            spec = HostPipelineSpec(
                scale_tag="08b_post",
                model_id="Qwen/Qwen3.5-0.8B",
                workspace_root="/content/portia_wt",
                rebind_source_rel_path="rebind_src/08b_post",
                include_stock_baseline=True,
                compile_rungs=(wind_tunnel.CompileRungSpec(rung_tag="r1_orient", enable_stages=("OrientTrunk",)),),
                eval_suites=(EvalSuiteRunSpec.parse("dev12_luna"),),
            )
            out_dir = tmp_path / "out_rebind"
            with patch.object(wind_tunnel, "stage_portable_bundle_tarball", return_value=fake_bundle):
                manifest = execute_remote_wind_tunnel(
                    lease,
                    spec,
                    local_out_dir=out_dir,
                    scripts_only=True,
                    banks_dir=banks_dir,
                    rebind_source_dir=rebind_dir,
                )

            self.assertEqual(
                set(streamed_rebind_members),
                {"captures_cal_24w_08b_post.json", "effective_tokenizer.json"},
            )
            for member in streamed_rebind_members:
                self.assertFalse(member.endswith(".safetensors"))
                self.assertFalse(member.endswith(".rebound.json"))
            self.assertEqual(len(uploaded_spec_json), 1)
            sent_spec = HostPipelineSpec.from_json(uploaded_spec_json[0])
            self.assertEqual(
                sent_spec.rebind_source_rel_path,
                "rebind_src/08b_post/captures_cal_24w_08b_post.json",
            )
            self.assertTrue(sent_spec.include_stock_baseline)
            self.assertEqual(len(manifest["runs"]), 2)

            # Also verify CLI `uplift --rebind-source-dir --include-stock --arm-prefix` end-to-end dispatch:
            cli_out_dir = tmp_path / "out_cli_rebind"
            fake_pool = MagicMock()
            fake_pool.leases = (lease,)
            streamed_rebind_members.clear()
            uploaded_spec_json.clear()
            with (
                patch("wsm_cavalry.wind_tunnel.cli._build_pool_from_args", return_value=fake_pool),
                patch.object(wind_tunnel, "stage_portable_bundle_tarball", return_value=fake_bundle),
            ):
                rc = wind_tunnel.main([
                    "uplift",
                    "--models", "08b_post",
                    "--remote-root", "/content/portia_wt",
                    "--banks-dir", str(banks_dir),
                    "--rebind-source-dir", str(rebind_dir),
                    "--include-stock",
                    "--arm-prefix", "wt_stock",
                    "--rung", "r1_orient:OrientTrunk",
                    "--out-dir", str(cli_out_dir),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(
                set(streamed_rebind_members),
                {"captures_cal_24w_08b_post.json", "effective_tokenizer.json"},
            )
            cli_sent = HostPipelineSpec.from_json(uploaded_spec_json[0])
            self.assertEqual(
                cli_sent.rebind_source_rel_path,
                "rebind_src/08b_post/captures_cal_24w_08b_post.json",
            )
            self.assertTrue(cli_sent.include_stock_baseline)
            self.assertEqual(cli_sent.arm_prefix, "wt_stock")


if __name__ == "__main__":
    unittest.main()
