"""Tests for `ColabTunnelPool` and `TunnelledWorkerEndpoint` (`scripts.wsm_cavalry.fleet.tunnel`)."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from wsm_cavalry.fleet import (
    DEFAULT_TUNNEL_GPU_TIERS,
    ColabAccountSlot,
    ColabCavalryPool,
    ColabTunnelPool,
    TunnelledWorkerEndpoint,
    build_ssh_tunnel_argv,
    parse_active_assignments_count,
    tunnel_session_names,
)


class ColabTunnelPoolScaffoldTests(unittest.TestCase):
    def test_endpoint_and_tunnel_pool_invariants(self) -> None:
        self.assertEqual(DEFAULT_TUNNEL_GPU_TIERS, ("A100", "H100", "L4"))
        self.assertEqual(
            tunnel_session_names(2, prefix="portia-inkling"),
            ("portia-inkling-gpu0", "portia-inkling-gpu1"),
        )
        ep = TunnelledWorkerEndpoint(
            session_name="portia-inkling-gpu0",
            local_port=18880,
            remote_port=18880,
            allocated_gpu_tier="L4",
        )
        self.assertEqual(ep.worker_url, "http://127.0.0.1:18880")
        self.assertEqual(parse_active_assignments_count("Active assignments: 1\nUsage rate: 1.50/hr\n"), 1)
        self.assertEqual(parse_active_assignments_count("Active assignments: 0\nUsage rate: 0.00/hr\n"), 0)

        with TemporaryDirectory() as tmp:
            tpool = ColabTunnelPool.from_single_account(state_root=tmp, colab_bin="/usr/bin/colab")
            self.assertEqual(len(tpool.leases), 2)
            self.assertEqual(tpool.leases[0].build_env()["COLAB_CLI_ASSIGN_RETRIES"], "0")
            self.assertEqual(tpool.leases[0].build_env()["COLAB_CLI_REQUEST_TIMEOUT"], "90")
            argv = build_ssh_tunnel_argv(tpool.leases[0], local_port=18880, remote_port=18880)
            self.assertIn("18880:127.0.0.1:18880", argv)
            self.assertTrue(any(a.startswith("ProxyCommand=") and "--proxy-mode" in a for a in argv))

            bad_slot = ColabAccountSlot(gpu_tiers=("A100",), high_mem=True)
            bad_pool = ColabCavalryPool.from_single_account(bad_slot, state_root=tmp)
            with self.assertRaises(ValueError):
                ColabTunnelPool(bad_pool)


if __name__ == "__main__":
    unittest.main()
