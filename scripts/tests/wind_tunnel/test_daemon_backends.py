"""Tests for `WorkerBackendSpec` (`QWEN_HTTP_BACKEND` & `INKLING_HTTP_BACKEND`) in `core.daemon_supervisor`."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from wsm_cavalry.wind_tunnel import (
    INKLING_HTTP_BACKEND,
    QWEN_HTTP_BACKEND,
    WorkerBackendSpec,
    verify_worker_proc_cmdline,
)


class WorkerBackendSpecScaffoldTests(unittest.TestCase):
    def test_backend_specs_are_frozen_and_verify_cmdline_by_backend(self) -> None:
        self.assertIsInstance(QWEN_HTTP_BACKEND, WorkerBackendSpec)
        self.assertIsInstance(INKLING_HTTP_BACKEND, WorkerBackendSpec)
        self.assertEqual(QWEN_HTTP_BACKEND.worker_script, "portia_qwen_http_worker.py")
        self.assertEqual(INKLING_HTTP_BACKEND.worker_script, "portia_inkling_stdio_worker.py")
        self.assertEqual(INKLING_HTTP_BACKEND.heartbeat_path, "/lease/heartbeat")
        self.assertEqual(INKLING_HTTP_BACKEND.default_env["OMP_NUM_THREADS"], "1")

        with TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            (proc_root / "3131").mkdir(parents=True)
            (proc_root / "3131" / "cmdline").write_bytes(
                b"python3\x00-u\x00/content/wt/scripts/portia_inkling_stdio_worker.py\x00--http-port\x0018880\x00"
            )
            self.assertFalse(verify_worker_proc_cmdline(3131, 18880, proc_root=proc_root))
            self.assertTrue(
                verify_worker_proc_cmdline(3131, 18880, proc_root=proc_root, backend=INKLING_HTTP_BACKEND)
            )


if __name__ == "__main__":
    unittest.main()
