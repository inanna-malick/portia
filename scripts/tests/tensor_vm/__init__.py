"""Parity and compliance tests for `worker_common.tensor_vm`."""
import os
from pathlib import Path
import subprocess


def export_parity_fixtures(*, arithmetic: Path | None = None, ifeval: Path | None = None) -> None:
    """Run only the requested Rust exporters, using Buck's prebuilt libtest when supplied."""
    cases = {}
    env = os.environ.copy()
    if arithmetic is not None:
        cases["export_parity_fixtures_when_env_set"] = ("PORTIA_EXPORT_TENSOR_VM_PARITY_DIR", arithmetic)
    if ifeval is not None:
        cases["export_ifeval_latch_parity_fixtures_when_env_set"] = ("PORTIA_EXPORT_IFEVAL_LATCH_PARITY_DIR", ifeval)
    if not cases:
        raise ValueError("Supply an arithmetic or IFEval fixture directory")
    for variable, directory in cases.values():
        env[variable] = str(directory)
    binary = env.get("PORTIA_TENSOR_VM_TEST_BIN")
    command = [binary] if binary else ["cargo", "test", "--quiet", "-p", "portia-tensor-vm",
                                        "--test", "tensor_vm_proptest_suite", "--"]
    subprocess.run([*command, "--exact", *cases], cwd=Path(__file__).resolve().parents[3], env=env, check=True)
