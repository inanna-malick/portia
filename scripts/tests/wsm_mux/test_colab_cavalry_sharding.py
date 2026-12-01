#!/usr/bin/env python3
"""Offline unit tests for `scripts.wsm_cavalry` (`fleet.py` & `bench_driver.py`).

All `colab` subprocess invocations are mocked and `_default_subprocess_runner` is fenced so
live active Colab sessions (e.g. `wsm-l4`, `wsm-l4-2`) are NEVER touched during unit tests.
"""
from __future__ import annotations

import atexit
from collections.abc import Mapping, Sequence
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wsm_cavalry import fleet as cavalry_fleet  # noqa: E402
from wsm_cavalry.bench_driver import (  # noqa: E402
    WSM_ARMS,
    WSM_MODEL_HOSTS,
    WSM_SUITES,
    BenchmarkCampaignConfig,
    CustodyFirewallViolationError,
    build_benchmark_jobs,
    build_custody_eval_argv,
    build_remote_row_a2_batch_script,
    dispatch_cavalry_campaign,
    invoke_generate_raw_tokens_batch,
    main as bench_driver_main,
    validate_downloaded_aggregate_report,
)
from wsm_cavalry.fleet import (  # noqa: E402
    MAX_CONCURRENT_COLAB_SESSIONS,
    ColabAccountSlot,
    ColabCavalryError,
    ColabCavalryPool,
    ColabProvisionError,
    ColabWorkerLease,
    CommandResult,
    SingleAccountPolicyError,
    build_colab_subprocess_env,
    default_session_names,
    fan_out_binary_relay_to_workers,
    hydrate_worker_from_binary_relay,
    stage_binary_relay_from_builder,
    verify_local_binary_relay_tarball,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_valid_aggregate_report(
    suite: str,
    row_kind: str,
    arm_slug: str,
    *,
    with_stock_comparison: bool = False,
) -> dict[str, Any]:
    paired = []
    if with_stock_comparison:
        paired.append(
            {
                "control_arm": "stock",
                "treatment_arm": arm_slug,
                "n_11_both_pass": 20,
                "n_10_treatment_only": 10,
                "n_01_control_only": 2,
                "n_00_both_fail": 13,
                "delta_pp": 17.7777777778,
                "ci95_lo_pp": 3.5,
                "ci95_hi_pp": 32.0,
                "paired_bootstrap_ci95_pct": [4.44, 31.11],
                "exact_response_hash_match_fraction": 0.4,
            }
        )
    return {
        "suite": suite,
        "row_kind": row_kind,
        "arm_slug": arm_slug,
        "expected_item_count": 45,
        "observed_item_count": 45,
        "primary_score_pct": 66.6666666667 if with_stock_comparison else 48.8888888889,
        "strata_scores_pct": {"compose": 66.6666666667},
        "paired_comparisons": paired,
        "elapsed_gpu_seconds": 12.5,
    }


def _make_mock_relay_tarball_bytes(builder_session: str = "wsm-l4") -> tuple[bytes, dict[str, str]]:
    cli_bytes = b"\x7fELF_mock_portia_cli_release_binary"
    lab_bytes = b"\x7fELF_mock_portia_lab_release_binary_" + (b"X" * 4096)
    src_bytes = b"mock_portia_src_tar_gz_bytes"
    vm_manifest_bytes = json.dumps({"vocab_size": 151936, "config": {"mode": "arithmetic"}}).encode("utf-8")
    vm_tables_bytes = b"mock_safetensors_tables_payload"

    files_map: dict[str, bytes] = {
        "target/release/portia-cli": cli_bytes,
        "target/release/portia-lab": lab_bytes,
        "portia_src.tar.gz": src_bytes,
        "tensor_vm_bundles/qwen3_0_6b_base__gsm_test/manifest.json": vm_manifest_bytes,
        "tensor_vm_bundles/qwen3_0_6b_base__gsm_test/tables.safetensors": vm_tables_bytes,
    }
    files_sha = {rel: _sha256_bytes(blob) for rel, blob in files_map.items()}
    manifest = {
        "schema": "portia-cavalry-binary-relay-v1",
        "builder_session": builder_session,
        "remote_portia_dir": "/content/portia",
        "files_sha256": files_sha,
        "tensor_vm_bundles": {
            "qwen3_0_6b_base__gsm_test": {
                "manifest_sha256": files_sha["tensor_vm_bundles/qwen3_0_6b_base__gsm_test/manifest.json"],
                "tables_safetensors_sha256": files_sha[
                    "tensor_vm_bundles/qwen3_0_6b_base__gsm_test/tables.safetensors"
                ],
            }
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, blob in (*files_map.items(), ("relay_manifest.json", manifest_bytes)):
            info = tarfile.TarInfo(name=rel)
            info.size = len(blob)
            info.mode = 0o755 if rel.startswith("target/release/") else 0o644
            tf.addfile(info, io.BytesIO(blob))
    return buf.getvalue(), files_sha


class ColabCavalryShardingTests(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        # Hard safety rail: fail closed if any test forgets to supply a mock `runner`.
        def _forbid_live_colab(*args: Any, **kwargs: Any) -> CommandResult:
            raise AssertionError(f"Forbidden unmocked live subprocess call in unit test: {args!r}")

        patcher = mock.patch.object(cavalry_fleet, "_default_subprocess_runner", side_effect=_forbid_live_colab)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nixos_ssl_cert_file_injection_and_adc_env_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            fake_ca = tmp / "ca-bundle.crt"
            fake_ca.write_text("-----BEGIN CERTIFICATE-----\nMOCK\n-----END CERTIFICATE-----\n", encoding="utf-8")
            fake_adc = tmp / "adc_single_account.json"
            fake_adc.write_text('{"type":"authorized_user"}', encoding="utf-8")

            # [witness] Existing NixOS CA bundle overrides broken / missing SSL_CERT_FILE.
            env_with_ca = build_colab_subprocess_env(
                base_env={"PATH": "/usr/bin", "SSL_CERT_FILE": "/no-cert-file.crt"},
                adc_credentials_path=fake_adc,
                ca_bundle_path=fake_ca,
            )
            self.assertEqual(env_with_ca["SSL_CERT_FILE"], str(fake_ca))
            self.assertEqual(env_with_ca["GOOGLE_APPLICATION_CREDENTIALS"], str(fake_adc.resolve()))

            # [control] Absent NixOS CA bundle preserves ambient SSL_CERT_FILE untouched.
            missing_ca = tmp / "nonexistent-ca.crt"
            env_without_ca = build_colab_subprocess_env(
                base_env={"PATH": "/usr/bin", "SSL_CERT_FILE": "/custom/ambient.pem"},
                adc_credentials_path=None,
                ca_bundle_path=missing_ca,
            )
            self.assertEqual(env_without_ca["SSL_CERT_FILE"], "/custom/ambient.pem")
            self.assertNotIn("GOOGLE_APPLICATION_CREDENTIALS", env_without_ca)

    def test_single_account_two_session_policy_and_isolated_config_flags(self) -> None:
        self.assertEqual(MAX_CONCURRENT_COLAB_SESSIONS, 2)
        self.assertEqual(default_session_names(1), ("wsm-l4",))
        self.assertEqual(default_session_names(2), ("wsm-l4", "wsm-l4-2"))
        with self.assertRaises(SingleAccountPolicyError):
            default_session_names(3)

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            adc_path = tmp / "single_adc.json"
            adc_path.write_text("{}", encoding="utf-8")
            fake_ca = tmp / "ca-bundle.crt"
            fake_ca.write_text("CERT", encoding="utf-8")

            recorded_calls: list[tuple[tuple[str, ...], dict[str, str]]] = []
            lock = threading.Lock()

            def _mock_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
            ) -> CommandResult:
                with lock:
                    recorded_calls.append((tuple(argv), dict(env)))
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            pool = ColabCavalryPool.from_single_account(
                state_root=tmp / "state",
                adc_credentials_path=adc_path,
                colab_bin="/mock/bin/colab",
                ca_bundle_path=fake_ca,
                runner=_mock_runner,
            )
            self.assertEqual(len(pool), 2)
            s0, s1 = pool.leases
            self.assertEqual((s0.session_name, s1.session_name), ("wsm-l4", "wsm-l4-2"))
            self.assertNotEqual(s0.config_state_path, s1.config_state_path)

            with pool:
                pass

            # Verify `--auth adc --config <isolated>` precedes `new`/`stop` on every call.
            self.assertEqual(len(recorded_calls), 4)  # 2 `new` + 2 `stop`
            for argv, env in recorded_calls:
                self.assertEqual(argv[0], "/mock/bin/colab")
                self.assertEqual(argv[1:3], ("--auth", "adc"))
                self.assertEqual(argv[3], "--config")
                self.assertTrue(argv[4].endswith(".sessions.json"))
                self.assertIn(argv[5], ("new", "stop"))
                self.assertEqual(env["SSL_CERT_FILE"], str(fake_ca))
                self.assertEqual(env["GOOGLE_APPLICATION_CREDENTIALS"], str(adc_path.resolve()))

            # Reject > 2 sessions, multi-account slots, or distinct ADC credentials from 1 IP.
            with self.assertRaises(SingleAccountPolicyError):
                ColabAccountSlot(max_concurrent_sessions=3)
            with self.assertRaises(SingleAccountPolicyError):
                ColabCavalryPool.from_account_slots(
                    [ColabAccountSlot(account_id="acc0"), ColabAccountSlot(account_id="acc1")],
                    state_root=tmp / "bad",
                    runner=_mock_runner,
                )
            adc_other = tmp / "second_account_adc.json"
            adc_other.write_text("{}", encoding="utf-8")
            with self.assertRaises(SingleAccountPolicyError):
                ColabCavalryPool(
                    [
                        ColabWorkerLease(
                            "wsm-l4",
                            adc_credentials_path=adc_path,
                            config_state_path=tmp / "c0.json",
                            runner=_mock_runner,
                        ),
                        ColabWorkerLease(
                            "wsm-l4-2",
                            adc_credentials_path=adc_other,
                            config_state_path=tmp / "c1.json",
                            runner=_mock_runner,
                        ),
                    ]
                )
            # Reject invalid GPU tier strings before `colab` silently falls back to A100.
            with self.assertRaises(ValueError):
                ColabWorkerLease("wsm-bad-gpu", gpu_tier="V100", runner=_mock_runner)

    def test_gpu_tier_fallback_and_fail_safe_stop_keep_warm_and_atexit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            commands: list[tuple[str, ...]] = []

            def _fallback_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
            ) -> CommandResult:
                commands.append(tuple(argv))
                if "new" in argv and "--gpu" in argv:
                    gpu = argv[list(argv).index("--gpu") + 1]
                    if gpu == "A100":
                        return CommandResult(tuple(argv), 1, "", "HTTP 400: A100 quota unavailable", 0.01)
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            # 1. `["A100", "L4"]` falls back to `"L4"`, and exception with `keep_warm=False` triggers `colab stop` ONCE.
            atexit_funcs: list[Any] = []
            with mock.patch.object(atexit, "register", side_effect=lambda cb: atexit_funcs.append(cb)):
                lease = ColabWorkerLease(
                    "wsm-l4-2",
                    gpu_tier="A100",
                    gpu_fallback_tiers=("A100", "L4"),
                    config_state_path=tmp / "s2.sessions.json",
                    keep_warm=False,
                    colab_bin="colab",
                    runner=_fallback_runner,
                )
                with self.assertRaisesRegex(RuntimeError, "simulated benchmark crash"):
                    with lease:
                        self.assertEqual(lease.allocated_gpu_tier, "L4")
                        self.assertEqual(len(atexit_funcs), 1)
                        raise RuntimeError("simulated benchmark crash")

                # Even if `atexit` callback also fires later, `stop()` is idempotent (`0` duplicate `colab stop`).
                for cb in atexit_funcs:
                    cb()

            stop_calls = [c for c in commands if "stop" in c]
            self.assertEqual(len(stop_calls), 1)
            self.assertEqual(stop_calls[0][-2:], ("-s", "wsm-l4-2"))

            # 2. `keep_warm=True` NEVER calls `colab stop` even on exception.
            commands.clear()
            warm_lease = ColabWorkerLease(
                "wsm-l4",
                gpu_tier="L4",
                config_state_path=tmp / "s1.sessions.json",
                keep_warm=True,
                reuse_existing=True,
                colab_bin="colab",
                runner=_fallback_runner,
            )
            with self.assertRaisesRegex(ValueError, "warm node user error"):
                with warm_lease:
                    raise ValueError("warm node user error")
            self.assertEqual([c for c in commands if "stop" in c], [])
            self.assertEqual([c for c in commands if "new" in c], [])
            self.assertEqual(len([c for c in commands if "status" in c]), 1)

            # 3. Partial `ColabCavalryPool` boot failure stops newly provisioned sibling immediately.
            commands.clear()

            def _partial_fail_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
            ) -> CommandResult:
                commands.append(tuple(argv))
                if "new" in argv and "wsm-l4-2" in argv:
                    return CommandResult(tuple(argv), 1, "", "HTTP 400: out of L4 capacity", 0.01)
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            pool_fail = ColabCavalryPool.from_single_account(
                state_root=tmp / "partial_fail",
                keep_warm=False,
                colab_bin="colab",
                runner=_partial_fail_runner,
            )
            with self.assertRaises(ColabProvisionError):
                with pool_fail:
                    pass
            rollback_stops = [c for c in commands if "stop" in c]
            self.assertEqual(len(rollback_stops), 1)
            self.assertIn("wsm-l4", rollback_stops[0])

            # 4. Unclosed lease (`keep_warm=False`) stops cleanly when `atexit` fires.
            commands.clear()
            captured_atexit: list[Any] = []
            with mock.patch.object(atexit, "register", side_effect=lambda cb: captured_atexit.append(cb)):
                unclosed = ColabWorkerLease(
                    "wsm-ephemeral",
                    gpu_tier="L4",
                    config_state_path=tmp / "ephem.json",
                    keep_warm=False,
                    colab_bin="colab",
                    runner=_fallback_runner,
                )
                unclosed.provision()
                self.assertEqual(len(captured_atexit), 1)
                captured_atexit[0]()
            self.assertEqual(len([c for c in commands if "stop" in c]), 1)

    def test_binary_relay_ssh_tar_streaming_bypasses_jupyter_upload_500(self) -> None:
        tarball_bytes, expected_shas = _make_mock_relay_tarball_bytes(builder_session="wsm-l4")

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            call_log: list[tuple[str, tuple[str, ...], Path | None, Path | None]] = []

            def _relay_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
                *,
                stdin_file: Path | None = None,
                stdout_file: Path | None = None,
            ) -> CommandResult:
                sess = argv[list(argv).index("-s") + 1] if "-s" in argv else ""
                call_log.append((sess, tuple(argv), stdin_file, stdout_file))
                if stdout_file is not None:
                    stdout_file.write_bytes(tarball_bytes)
                if stdin_file is not None and "-xzf" in argv:
                    # Verify streamed tarball extracts cleanly without corruption.
                    self.assertEqual(_sha256_bytes(stdin_file.read_bytes()), _sha256_bytes(tarball_bytes))
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            builder = ColabWorkerLease(
                "wsm-l4",
                config_state_path=tmp / "wsm-l4.json",
                keep_warm=True,
                reuse_existing=True,
                colab_bin="colab",
                runner=_relay_runner,
            )
            sibling = ColabWorkerLease(
                "wsm-l4-2",
                config_state_path=tmp / "wsm-l4-2.json",
                keep_warm=False,
                colab_bin="colab",
                runner=_relay_runner,
            )
            builder.provision()
            sibling.provision()

            artifact = stage_binary_relay_from_builder(builder, tmp / "staging")
            self.assertTrue(artifact.local_tarball_path.is_file())
            self.assertEqual(artifact.manifest["files_sha256"], expected_shas)

            hydrated = fan_out_binary_relay_to_workers([builder, sibling], artifact)
            self.assertEqual(hydrated, ["wsm-l4-2"])

            # Verify ZERO `colab upload` calls were made during binary relay; `tar -xzf -` ran over `colab ssh`!
            upload_subcmds = [argv for _, argv, _, _ in call_log if "upload" in argv]
            self.assertEqual(upload_subcmds, [])
            ssh_tar_extracts = [
                (sess, argv, in_f)
                for sess, argv, in_f, _ in call_log
                if sess == "wsm-l4-2" and "tar" in argv and "-xzf" in argv
            ]
            self.assertEqual(len(ssh_tar_extracts), 1)
            self.assertEqual(ssh_tar_extracts[0][2], artifact.local_tarball_path)

            # Verify `ColabWorkerLease.upload` also switches to `colab ssh` streaming above `ssh_stream_threshold_bytes`.
            call_log.clear()
            sibling.ssh_stream_threshold_bytes = 1024
            big_blob = tmp / "portia_lab_mock.bin"
            big_blob.write_bytes(b"B" * 2048)
            sibling.upload(big_blob, "/content/portia/target/release/portia-lab")
            self.assertEqual([argv for _, argv, _, _ in call_log if "upload" in argv], [])
            self.assertEqual(len([in_f for _, _, in_f, _ in call_log if in_f == big_blob]), 1)

            # Verify tampered tarball fails SHA-256 verification fail-closed.
            bad_buf = io.BytesIO()
            with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
                bad_manifest = {
                    "files_sha256": {
                        "target/release/portia-cli": "0" * 64,
                        "target/release/portia-lab": "0" * 64,
                        "portia_src.tar.gz": "0" * 64,
                    }
                }
                for rel, data in (
                    ("target/release/portia-cli", b"corrupt"),
                    ("target/release/portia-lab", b"corrupt"),
                    ("portia_src.tar.gz", b"corrupt"),
                    ("relay_manifest.json", json.dumps(bad_manifest).encode("utf-8")),
                ):
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
            bad_tar = tmp / "tampered.tar.gz"
            bad_tar.write_bytes(bad_buf.getvalue())
            with self.assertRaises(ColabCavalryError):
                verify_local_binary_relay_tarball(bad_tar)

    def test_causal_stock_to_candidate_dag_across_two_workers_and_custody_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            eval_invocations: list[tuple[str, list[str]]] = []
            downloaded_remote_paths: list[str] = []
            active_now = 0
            peak_concurrency = 0
            lock = threading.Lock()

            hashed_stock_verdicts = json.dumps(
                [
                    {
                        "item_id_sha256": _sha256_bytes(f"item:{i}".encode()),
                        "stratum": "compose",
                        "passed": (i % 2 == 0),
                        "response_sha256": _sha256_bytes(f"resp:{i}".encode()),
                        "finish_kind": "stop",
                        "emitted_tokens": 9,
                    }
                    for i in range(45)
                ]
            )

            def _dag_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
            ) -> CommandResult:
                nonlocal active_now, peak_concurrency
                sess = argv[list(argv).index("-s") + 1] if "-s" in argv else ""
                if "ssh" in argv:
                    cmd_tail = argv[list(argv).index("--") + 1 :]
                    if cmd_tail and cmd_tail[0] == "cat":
                        return CommandResult(tuple(argv), 0, hashed_stock_verdicts, "", 0.005)
                    joined = " ".join(cmd_tail)
                    if "custody-eval" in joined:
                        with lock:
                            active_now += 1
                            peak_concurrency = max(peak_concurrency, active_now)
                            eval_invocations.append((sess, list(cmd_tail)))
                        time.sleep(0.03)
                        with lock:
                            active_now -= 1
                elif "download" in argv:
                    remote_src = argv[-2]
                    local_dst = Path(argv[-1])
                    with lock:
                        downloaded_remote_paths.append(remote_src)
                    fname = local_dst.name.replace(".aggregate.json", "")
                    suite, _mslug, arm = fname.split("__")
                    row_kind = (
                        "row_a2_branchless_runtime_mux"
                        if arm == "portia_row_a2_tensor_vm"
                        else "row_a1_static_checkpoint"
                    )
                    rep = _make_valid_aggregate_report(
                        suite,
                        row_kind,
                        arm,
                        with_stock_comparison=(arm != "stock"),
                    )
                    local_dst.write_text(json.dumps(rep), encoding="utf-8")
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            pool = ColabCavalryPool.from_single_account(
                state_root=tmp / "state",
                warm_sessions=("wsm-l4",),
                colab_bin="colab",
                runner=_dag_runner,
            )
            cfg = BenchmarkCampaignConfig(
                campaign_id="camp_dag_2gpu",
                local_out_dir=tmp / "reports",
                suites=("bbh_compose", "gsm_test"),
                models=("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base"),
                arms=WSM_ARMS,
                max_workers=2,
                batch_size=32,
            )

            with pool:
                records = dispatch_cavalry_campaign(cfg, pool.leases)

            self.assertEqual(len(records), 16)  # 2 suites x 2 models x 4 arms
            self.assertTrue(all(r.status == "completed" for r in records))
            self.assertEqual(peak_concurrency, 2)
            sessions_used = {r.worker_session for r in records}
            self.assertEqual(sessions_used, {"wsm-l4", "wsm-l4-2"})

            # Verify strict causal ordering `finished_monotonic(stock) <= started_monotonic(candidate)` on ALL 4 groups.
            by_group: dict[tuple[str, str], dict[str, Any]] = {}
            for r in records:
                by_group.setdefault((r.suite, r.model_host), {})[r.arm] = r
            for grp, arm_map in by_group.items():
                stock_rec = arm_map["stock"]
                assert stock_rec.finished_monotonic is not None
                for cand_arm in ("sham_c1", "portia_row_a1_safetensors", "portia_row_a2_tensor_vm"):
                    cand_rec = arm_map[cand_arm]
                    assert cand_rec.started_monotonic is not None
                    self.assertGreaterEqual(
                        cand_rec.started_monotonic,
                        stock_rec.finished_monotonic,
                        f"Causal violation in {grp} for {cand_arm}",
                    )

            # Verify `stock` wrote `verdicts/stock.json`, candidates passed `--control-arm stock=verdicts/stock.json`,
            # and ZERO `colab download` calls touched `custody_vault` or `verdicts/stock.json`!
            self.assertEqual(len(downloaded_remote_paths), 16)
            for rpath in downloaded_remote_paths:
                self.assertTrue(rpath.startswith("/content/public_aggregates/camp_dag_2gpu/"))
                self.assertTrue(rpath.endswith(".aggregate.json"))
                self.assertNotIn("custody_vault", rpath)
                self.assertNotIn("verdicts", rpath)

            for _sess, cmd_tail in eval_invocations:
                script_str = cmd_tail[-1]
                if "--arm-slug stock" in script_str:
                    self.assertIn("--save-verdicts-json verdicts/stock.json", script_str)
                    self.assertNotIn("--control-arm", script_str)
                else:
                    self.assertIn("--control-arm stock=verdicts/stock.json", script_str)

    def test_single_group_work_stealing_upstream_failure_skip_and_poisoned_report_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            hashed_stock = json.dumps(
                [
                    {
                        "item_id_sha256": _sha256_bytes(b"id0"),
                        "stratum": "gsm_test",
                        "passed": True,
                        "response_sha256": _sha256_bytes(b"r0"),
                        "finish_kind": "stop",
                        "emitted_tokens": 5,
                    }
                ]
            )

            def _failing_stock_runner(
                argv: Sequence[str],
                env: Mapping[str, str],
                timeout: float | None = None,
            ) -> CommandResult:
                if "ssh" in argv:
                    cmd_tail = argv[list(argv).index("--") + 1 :]
                    if cmd_tail and cmd_tail[0] == "cat":
                        return CommandResult(tuple(argv), 0, hashed_stock, "", 0.005)
                    joined = " ".join(cmd_tail)
                    # Fail `stock` ONLY on `gsm_hard`; let `gsm_test` succeed and fan out across both GPUs!
                    if "custody-eval" in joined and "--suite gsm_hard" in joined and "--arm-slug stock" in joined:
                        return CommandResult(tuple(argv), 2, "", "preflight failure on gsm_hard stock", 0.01)
                    if "custody-eval" in joined:
                        time.sleep(0.025)
                elif "download" in argv:
                    local_dst = Path(argv[-1])
                    suite, _mslug, arm = local_dst.name.replace(".aggregate.json", "").split("__")
                    rk = (
                        "row_a2_branchless_runtime_mux"
                        if arm == "portia_row_a2_tensor_vm"
                        else "row_a1_static_checkpoint"
                    )
                    local_dst.write_text(
                        json.dumps(_make_valid_aggregate_report(suite, rk, arm, with_stock_comparison=(arm != "stock"))),
                        encoding="utf-8",
                    )
                return CommandResult(tuple(argv), 0, "ok", "", 0.01)

            pool = ColabCavalryPool.from_single_account(
                state_root=tmp / "state2",
                colab_bin="colab",
                runner=_failing_stock_runner,
            )
            cfg = BenchmarkCampaignConfig(
                campaign_id="camp_fail_iso",
                local_out_dir=tmp / "out2",
                suites=("gsm_hard", "gsm_test"),
                models=("Qwen/Qwen3-0.6B-Base",),
                arms=WSM_ARMS,
                max_workers=2,
            )
            with pool:
                recs = dispatch_cavalry_campaign(cfg, pool.leases)

            by_id = {r.job_id: r for r in recs}
            self.assertEqual(by_id["gsm_hard__qwen3_0_6b_base__stock"].status, "failed")
            for cand in ("sham_c1", "portia_row_a1_safetensors", "portia_row_a2_tensor_vm"):
                self.assertEqual(
                    by_id[f"gsm_hard__qwen3_0_6b_base__{cand}"].status,
                    "skipped_upstream_failure",
                )
            for arm in WSM_ARMS:
                self.assertEqual(by_id[f"gsm_test__qwen3_0_6b_base__{arm}"].status, "completed")
            # Both workers participated on `gsm_test` candidates via SSH hashed-verdict work stealing!
            gsm_test_workers = {
                by_id[f"gsm_test__qwen3_0_6b_base__{arm}"].worker_session for arm in WSM_ARMS
            }
            self.assertEqual(gsm_test_workers, {"wsm-l4", "wsm-l4-2"})

            # Verify anti-cheat quarantine deletes any downloaded JSON containing raw item text keys!
            poisoned_path = tmp / "poisoned.aggregate.json"
            bad_doc = _make_valid_aggregate_report("gsm_test", "row_a1_static_checkpoint", "stock")
            bad_doc["strata_scores_pct"] = {"prompt": 1.0}  # forbidden key!
            poisoned_path.write_text(json.dumps(bad_doc), encoding="utf-8")
            with self.assertRaises(CustodyFirewallViolationError):
                validate_downloaded_aggregate_report(poisoned_path)
            self.assertFalse(poisoned_path.exists())

    def test_full_matrix_batched_row_a2_worker_mode_and_cli_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            full_cfg = BenchmarkCampaignConfig(
                campaign_id="camp_full_192",
                local_out_dir=tmp / "full_out",
                suites=WSM_SUITES,
                models=WSM_MODEL_HOSTS,
                arms=WSM_ARMS,
                max_workers=2,
                batch_size=32,
                batched_row_a2=True,
            )
            all_jobs = build_benchmark_jobs(full_cfg)
            self.assertEqual(len(all_jobs), 8 * 6 * 4)

            a2_job = next(
                j
                for j in all_jobs
                if j.suite == "if_eval_odd299"
                and j.model_host == "Qwen/Qwen3-1.7B"
                and j.arm == "portia_row_a2_tensor_vm"
            )
            self.assertTrue(a2_job.batched_row_a2)
            a2_argv = build_custody_eval_argv(a2_job)
            self.assertIn("--row-a2-mux-generations", a2_argv)
            # `custody_runner/mod.rs:391` invariant: `--tensor-vm-bundle-dir` omitted when `--row-a2-mux-generations` is set!
            self.assertNotIn("--tensor-vm-bundle-dir", a2_argv)

            remote_py_cmd = build_remote_row_a2_batch_script(a2_job)
            self.assertIn("invoke_generate_raw_tokens_batch", remote_py_cmd)
            self.assertIn('"batch_size": 32', remote_py_cmd)
            self.assertIn("row_a2_batch_attestation.json", remote_py_cmd)
            self.assertIn("--ifeval-universal", remote_py_cmd)

            # Parse every generated remote Row A2 Python script via `ast.parse` across all 8 suites!
            import ast
            import shlex

            for s_name in WSM_SUITES:
                sample_job = next(
                    j
                    for j in all_jobs
                    if j.suite == s_name and j.arm == "portia_row_a2_tensor_vm"
                )
                shell_cmd = build_remote_row_a2_batch_script(sample_job)
                py_cmd_part = shell_cmd.split("\n", 1)[1]
                tokens = shlex.split(py_cmd_part)
                self.assertEqual(tokens[:2], ["python3", "-c"])
                ast.parse(tokens[2])

            # Execute a generated `gsm_test` Row A2 batch script end-to-end against a mock engine in `tmp`!
            wsm_syn = tmp / "wsm_syn"
            (wsm_syn / "data/gsm8k").mkdir(parents=True)
            (wsm_syn / "data/gsm8k/shots_v1.json").write_text(
                json.dumps([{"question": "shot_q", "solution": "1+1=<<1+1=2>>2", "answer": "2"}]),
                encoding="utf-8",
            )
            (wsm_syn / "data/gsm8k/test.jsonl").write_text(
                "\n".join(json.dumps({"question": f"q_{i}", "answer": "#### 42"}) for i in range(35)) + "\n",
                encoding="utf-8",
            )
            ckpt_syn = tmp / "ckpt_syn"
            ckpt_syn.mkdir()
            (ckpt_syn / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
            vm_syn = tmp / "vm_syn"
            vm_syn.mkdir()
            (vm_syn / "manifest.json").write_text('{"vocab_size":256}', encoding="utf-8")
            (vm_syn / "tables.safetensors").write_bytes(b"tables_bytes")
            custody_syn = tmp / "custody_syn"

            syn_cfg = BenchmarkCampaignConfig(
                campaign_id="camp_syn_exec",
                local_out_dir=tmp / "syn_out",
                suites=("gsm_test",),
                models=("Qwen/Qwen3-0.6B-Base",),
                arms=("portia_row_a2_tensor_vm",),
                batch_size=32,
                remote_portia_dir=str(SCRIPTS_DIR.parent),
                remote_wsm_repo_dir=str(wsm_syn),
                remote_custody_vault=str(custody_syn),
                checkpoint_overrides={"portia_row_a2_tensor_vm": str(ckpt_syn)},
                tensor_vm_bundle_overrides={"gsm_test": str(vm_syn)},
            )
            syn_job = build_benchmark_jobs(syn_cfg)[0]
            syn_py_src = shlex.split(build_remote_row_a2_batch_script(syn_job).split("\n", 1)[1])[2]

            class _FakeTok:
                unk_token_id = None
                eos_token_id = 151645
                added_tokens_decoder = {}

                def __len__(self):
                    return 151646

                def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                    return [len(s) % 100 + 1, 2]

            class _FakeLiveQwen:
                def __init__(self, model_path: str, cartridge_json: str | None = None) -> None:
                    self.tokenizer = _FakeTok()

                def generate_raw_tokens_batch(self, req: dict[str, Any]) -> dict[str, Any]:
                    return {
                        "status": "generated_raw_tokens_batch",
                        "replies": [
                            {
                                "text": "Step 1\n#### 42\n\nExtra",
                                "emitted_token_ids": [1, 2, 3, 4],
                                "stop_reason": {"kind": "stop_token", "token_id": 151645},
                                "tensor_vm_any_active": True,
                            }
                            for _ in req["prompts_token_ids"]
                        ],
                    }

            with mock.patch("qwen_worker.engine.LiveQwen35Engine", _FakeLiveQwen):
                exec(compile(syn_py_src, "<remote_row_a2_batch>", "exec"), {"__name__": "__main__"})

            gen_file = Path(syn_job.remote_custody_root) / str(syn_job.row_a2_generations_rel_path)
            att_file = Path(syn_job.remote_custody_root) / str(syn_job.row_a2_attestation_rel_path)
            self.assertTrue(gen_file.is_file())
            self.assertTrue(att_file.is_file())
            self.assertNotEqual(gen_file.stat().st_mode & 0o400, 0)
            self.assertNotEqual(att_file.stat().st_mode & 0o400, 0)
            gen_doc = json.loads(gen_file.read_text(encoding="utf-8"))
            self.assertEqual(len(gen_doc["rows"]), 35)
            self.assertEqual(gen_doc["rows"][0]["out"], "Step 1\n#### 42")
            att_doc = json.loads(att_file.read_text(encoding="utf-8"))
            self.assertEqual(att_doc["batch_size"], 32)
            self.assertEqual(att_doc["item_count"], 35)
            self.assertEqual(att_doc["any_active_count"], 35)

            # Verify `invoke_generate_raw_tokens_batch` chunks 70 prompts into `(32, 32, 6)` batches.
            seen_batch_sizes: list[int] = []

            class _MockBatchEngine:
                def generate_raw_tokens_batch(self, req: dict[str, Any]) -> dict[str, Any]:
                    chunk = req["prompts_token_ids"]
                    seen_batch_sizes.append(len(chunk))
                    self.last_vm_dir = req["tensor_vm_bundle_dir"]
                    return {
                        "status": "generated_raw_tokens_batch",
                        "replies": [
                            {
                                "text": f"#### {pids[0]}",
                                "emitted_token_ids": [10, 11, 12],
                                "stop_reason": ({"kind": "length_cap_censored"} if pids[0] % 7 == 0
                                                else {"kind": "stop_token", "token_id": 151645}),
                                "tensor_vm_any_active": (pids[0] % 2 == 1),
                            }
                            for pids in chunk
                        ],
                    }

            eng = _MockBatchEngine()
            prompts_70 = [[idx, idx + 100] for idx in range(70)]
            batched_out = invoke_generate_raw_tokens_batch(
                eng,
                prompts_70,
                batch_size=32,
                max_new_tokens=320,
                tensor_vm_bundle_dir="/content/portia/artifacts/tensor_vm_bundles/vm0",
            )
            self.assertEqual(seen_batch_sizes, [32, 32, 6])
            self.assertEqual(len(batched_out), 70)
            self.assertEqual(batched_out[0].finish, "length")
            self.assertFalse(batched_out[0].fired)
            self.assertEqual(batched_out[1].finish, "stop")
            self.assertTrue(batched_out[1].fired)
            self.assertEqual(batched_out[1].ntok, 3)

            # Verify CLI `--dry-run` works cleanly end-to-end without calling `colab`.
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = bench_driver_main(
                    [
                        "--campaign-id",
                        "dry_run_check",
                        "--suites",
                        "gsm_test,bbh_compose",
                        "--models",
                        "Qwen/Qwen3-0.6B-Base",
                        "--sessions",
                        "wsm-l4,wsm-l4-2",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            plan = json.loads(stdout_buf.getvalue())
            self.assertEqual(plan["max_workers"], 2)
            self.assertEqual(plan["sessions"], ["wsm-l4", "wsm-l4-2"])
            self.assertEqual(plan["job_count"], 8)

    def test_8_checkpoint_generic_chat_template_and_unk_filtered_eos(self) -> None:
        import shlex
        import types

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wsm_syn, ckpt_phi, vm_phi, custody_phi = tmp / "wsm_phi", tmp / "ckpt_phi", tmp / "vm_phi", tmp / "custody_phi"
            (wsm_syn / "ifeval/data").mkdir(parents=True)
            (wsm_syn / "ifeval/data/ifeval.jsonl").write_text('{"key":101,"prompt":"Say hello."}\n', encoding="utf-8")
            ckpt_phi.mkdir()
            (ckpt_phi / "config.json").write_text('{"model_type":"phi3"}', encoding="utf-8")
            (ckpt_phi / "generation_config.json").write_text('{"eos_token_id":[200020,199999]}', encoding="utf-8")
            (ckpt_phi / "tokenizer.json").write_text(
                '{"added_tokens":[{"id":200021,"content":"<|user|>","special":true}]}', encoding="utf-8"
            )
            vm_phi.mkdir()
            (vm_phi / "manifest.json").write_text('{"vocab_size":200064}', encoding="utf-8")
            (vm_phi / "tables.safetensors").write_bytes(b"tables_bytes")
            cfg = BenchmarkCampaignConfig(
                campaign_id="camp_phi_chat",
                local_out_dir=tmp / "out_phi",
                suites=("if_eval_odd299",),
                models=("microsoft/Phi-4-mini-instruct",),
                arms=("portia_row_a2_tensor_vm",),
                batch_size=8,
                remote_portia_dir=str(SCRIPTS_DIR.parent),
                remote_wsm_repo_dir=str(wsm_syn),
                remote_custody_vault=str(custody_phi),
                checkpoint_overrides={"portia_row_a2_tensor_vm": str(ckpt_phi)},
                tensor_vm_bundle_overrides={"if_eval_odd299": str(vm_phi)},
            )
            py_src = shlex.split(build_remote_row_a2_batch_script(build_benchmark_jobs(cfg)[0]).split("\n", 1)[1])[2]
            captured: dict[str, Any] = {}

            class _PhiTok:
                unk_token_id, eos_token_id = 199999, 199999
                added_tokens_decoder = {
                    200021 + i: types.SimpleNamespace(special=True, content=f"<|{role}|>")
                    for i, role in enumerate(("user", "assistant", "system", "tool"))
                }

                def __len__(self):
                    return 200064

                def apply_chat_template(
                    self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True,
                    enable_thinking: bool = False,
                ) -> str:
                    return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages) + "<|assistant|>"

                def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                    captured["rendered"] = s
                    return [11, 22, 33]

            class _PhiEngine:
                def __init__(self, model_path: str, cartridge_json: str | None = None) -> None:
                    self.tokenizer = _PhiTok()
                    self.model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=[200020, 199999]))

                def generate_raw_tokens_batch(self, req: dict[str, Any]) -> dict[str, Any]:
                    captured["stop_token_ids"] = req["stop_token_ids"]
                    reply = {"text": "Hello!", "emitted_token_ids": [44], "stop_reason": {"kind": "stop_token", "token_id": 200020}, "tensor_vm_any_active": False}
                    return {"status": "generated_raw_tokens_batch", "replies": [reply]}

            with mock.patch("qwen_worker.engine.LiveQwen35Engine", _PhiEngine):
                exec(compile(py_src, "<remote_phi_chat>", "exec"), {"__name__": "__main__"})

            self.assertEqual(captured["rendered"], "<|user|>Say hello.<|end|><|assistant|>")
            self.assertEqual(captured["stop_token_ids"], [200020, 200021, 200022, 200023, 200024])

            # A Falcon-style template can render role delimiters composed of multiple token IDs.
            with mock.patch.object(_PhiTok, "added_tokens_decoder", {}), mock.patch(
                "qwen_worker.engine.LiveQwen35Engine", _PhiEngine
            ), self.assertRaisesRegex(ValueError, "split role delimiter"):
                exec(compile(py_src, "<remote_split_chat>", "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    unittest.main()
