"""Tests for the `inkling_exo` Star-DAG Wind-Tunnel profile (`InklingTunnelRunSpec` & `HippocraticPreflightSpec`)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import wsm_cavalry
from wsm_cavalry.wind_tunnel import (
    INKLING_DEFAULT_GPU_TIERS,
    HippocraticPreflightSpec,
    InklingTunnelRunSpec,
    build_arg_parser,
)


class InklingExoProfileScaffoldTests(unittest.TestCase):
    def test_spec_roundtrip_and_cli_parse(self) -> None:
        self.assertIs(wsm_cavalry.InklingTunnelRunSpec, InklingTunnelRunSpec)
        spec = InklingTunnelRunSpec(concurrency_per_gpu=5, with_visit48_xray=True)
        self.assertEqual(spec.gpu_tiers, INKLING_DEFAULT_GPU_TIERS)
        self.assertEqual(spec.hippocratic_preflight.habitats_count, 10)
        self.assertEqual(InklingTunnelRunSpec.from_json(spec.to_json()), spec)

        with self.assertRaises(ValueError):
            HippocraticPreflightSpec(habitats_count=9)

        parser = build_arg_parser()
        args = parser.parse_args(["inkling-exo", "--suite", "canary5", "--out-dir", "/tmp/ink_out"])
        self.assertEqual(args.subcommand, "inkling-exo")
        self.assertEqual(args.gpu_tiers, "A100,H100,L4")


if __name__ == "__main__":
    unittest.main()
