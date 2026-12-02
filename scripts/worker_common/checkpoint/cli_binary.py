"""Resolve an existing Portia CLI without building the workspace."""
from __future__ import annotations

from pathlib import Path

from .. import checkpoint as _pkg


def candidate_cargo_target_dirs(repo_root: Path) -> list[Path]:
    target_dir = _pkg.os.environ.get("CARGO_TARGET_DIR", "").strip()
    local_target = repo_root / "target"
    if target_dir and _pkg.Path(target_dir) != local_target:
        return [_pkg.Path(target_dir), local_target]
    return [local_target]


def try_resolve_portia_cli_binary(
    override: Path | str | None = None, *, repo_root: Path | None = None
) -> Path | None:
    """Find an executable in the explicit location, current build targets, or PATH."""
    selected = override if override is not None else _pkg.os.environ.get("PORTIA_CLI_BIN", "").strip()
    if selected:
        binary = _pkg.Path(selected)
        return binary.absolute() if binary.is_file() and _pkg.os.access(binary, _pkg.os.X_OK) else None

    root = repo_root if repo_root is not None else _pkg.Path(__file__).resolve().parents[3]
    packaged = root / "bin" / "portia-cli"
    if packaged.is_file() and _pkg.os.access(packaged, _pkg.os.X_OK):
        return packaged.absolute()
    for target_root in _pkg.candidate_cargo_target_dirs(root):
        for profile in ("release", "debug"):
            binary = target_root / profile / "portia-cli"
            if binary.is_file() and _pkg.os.access(binary, _pkg.os.X_OK):
                return binary.absolute()
    found = _pkg.shutil.which("portia-cli")
    return _pkg.Path(found).absolute() if found else None


def resolve_portia_cli_binary(
    override: Path | str | None = None, *, repo_root: Path | None = None
) -> Path:
    binary = _pkg.try_resolve_portia_cli_binary(override, repo_root=repo_root)
    if binary is None:
        selected = override if override is not None else _pkg.os.environ.get("PORTIA_CLI_BIN", "").strip()
        if selected:
            raise FileNotFoundError(f"Configured portia-cli binary is missing or not executable: {selected}")
        raise FileNotFoundError(
            "Pre-built Rust binary `portia-cli` not found in CARGO_TARGET_DIR, target/{release,debug}, "
            "packaged bin/, or PATH; build via `cargo build --release -p portia-cli` or set PORTIA_CLI_BIN"
        )
    return binary
