"""Offline ELF and `BUILD_INFO.json` tests for `scripts/package_portable_linux_bins.sh`."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from wsm_cavalry.wind_tunnel import resolve_repo_root, stage_portable_bundle_tarball


def _elf_tools_ready() -> bool:
    return all(shutil.which(tool) for tool in ("cc", "patchelf", "ldd", "readelf", "objdump", "sha256sum", "git"))


def _compile_dynamic_c(out_bin: Path, code: str, extra_flags: list[str] | None = None) -> None:
    src_c = out_bin.with_suffix(".c")
    src_c.write_text(code, encoding="utf-8")
    subprocess.run(
        ["cc", str(src_c), *(extra_flags or []), "-o", str(out_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    src_c.unlink()


def _compile_static_asm(out_bin: Path, exit_code: int = 0) -> None:
    src_s = out_bin.with_suffix(".s")
    src_s.write_text(
        f".globl _start\n_start:\n    mov $60, %eax\n    mov ${int(exit_code)}, %edi\n    syscall\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["cc", "-nostdlib", "-static", str(src_s), "-o", str(out_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    src_s.unlink()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(sys.platform.startswith("linux") and _elf_tools_ready(), "Linux x86_64 ELF toolchain required")
class PortableLinuxPackagerPassBTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = resolve_repo_root()
        self.packager = self.repo_root / "scripts" / "package_portable_linux_bins.sh"
        self.assertTrue(self.packager.is_file(), str(self.packager))

    def _init_fake_git_repo(self, root: Path) -> str:
        (root / "scripts" / "wsm_cavalry").mkdir(parents=True)
        (root / "grammars").mkdir(parents=True)
        shutil.copy2(self.packager, root / "scripts" / "package_portable_linux_bins.sh")
        (root / "scripts" / "wsm_cavalry" / "worker_stub.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "grammars" / "sql.lark").write_text('start: "SELECT"\n', encoding="utf-8")
        env = {
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_NAME": "portia",
            "GIT_AUTHOR_EMAIL": "portia@localhost",
            "GIT_COMMITTER_NAME": "portia",
            "GIT_COMMITTER_EMAIL": "portia@localhost",
        }
        subprocess.run(["git", "init", "-q", "--template="], cwd=root, env=env, check=True)
        subprocess.run(["git", "add", "."], cwd=root, env=env, check=True)
        subprocess.run(["git", "commit", "-qm", "init"], cwd=root, env=env, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, env=env, text=True).strip()

    def test_stages_static_pueue_and_dynamic_bins_with_build_info_and_weak_symbol_tolerance(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_repo = tmp_p / "repo"
            head_sha = self._init_fake_git_repo(fake_repo)
            src_dir = tmp_p / "src_bins"
            src_dir.mkdir()

            # Dynamic binary with a standard <= 2.35 symbol AND a weak optional GLIBC_2.39 probe
            # (mirrors Rust std's weak pidfd_spawnp@GLIBC_2.39 probe on modern NixOS toolchains).
            weak_probe_c = """
            #include <stdio.h>
            extern int pidfd_spawnp(void) __attribute__((weak));
            int main(void) {
                if (pidfd_spawnp) { return pidfd_spawnp(); }
                puts("ok");
                return 0;
            }
            """
            _compile_dynamic_c(src_dir / "portia-cli", weak_probe_c)
            _compile_dynamic_c(src_dir / "portia-lab", "int main(void) { return 0; }\n")

            # Use real pkgsStatic.pueue when available in nix-shell, otherwise hermetic static ELF:
            env_pueue_dir = os.environ.get("PORTIA_STATIC_PUEUE_DIR", "")
            pueue_src_dir = tmp_p / "pueue_bins"
            pueue_src_dir.mkdir()
            if env_pueue_dir and (Path(env_pueue_dir) / "pueue").is_file() and (Path(env_pueue_dir) / "pueued").is_file():
                shutil.copy2(Path(env_pueue_dir) / "pueue", pueue_src_dir / "pueue")
                shutil.copy2(Path(env_pueue_dir) / "pueued", pueue_src_dir / "pueued")
            else:
                _compile_static_asm(pueue_src_dir / "pueue", 0)
                _compile_static_asm(pueue_src_dir / "pueued", 0)
            os.chmod(pueue_src_dir / "pueue", 0o755)
            os.chmod(pueue_src_dir / "pueued", 0o755)

            out_dir = tmp_p / "out_pkg"
            proc = subprocess.run(
                [
                    str(fake_repo / "scripts" / "package_portable_linux_bins.sh"),
                    "--repo-root",
                    str(fake_repo),
                    "--src-dir",
                    str(src_dir),
                    "--pueue-dir",
                    str(pueue_src_dir),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # Verify canonical bin/ layout + top-level compatibility relative symlinks + zero bundled .so files:
            self.assertEqual(list(out_dir.rglob("*.so*")), [])
            for name in ("portia-cli", "portia-lab", "pueue", "pueued"):
                canon = out_dir / "bin" / name
                link = out_dir / name
                self.assertTrue(canon.is_file() and not canon.is_symlink(), str(canon))
                self.assertTrue(link.is_symlink(), str(link))
                self.assertEqual(os.readlink(link), f"bin/{name}")

            for dyn_name in ("portia-cli", "portia-lab"):
                interp = subprocess.check_output(
                    ["patchelf", "--print-interpreter", str(out_dir / "bin" / dyn_name)], text=True
                ).strip()
                self.assertEqual(interp, "/lib64/ld-linux-x86-64.so.2")

            for stat_name in ("pueue", "pueued"):
                ph = subprocess.check_output(["readelf", "-l", str(out_dir / "bin" / stat_name)], text=True)
                self.assertNotRegex(ph, r"(?m)^\s*(?:PT_)?INTERP\b")
                dyn = subprocess.check_output(["readelf", "-d", str(out_dir / "bin" / stat_name)], text=True)
                self.assertNotIn("(NEEDED)", dyn)

            subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=out_dir, check=True, capture_output=True)
            info = json.loads((out_dir / "BUILD_INFO.json").read_text(encoding="utf-8"))
            self.assertEqual(info["git_sha"], head_sha)
            self.assertIs(info["git_dirty"], False)
            self.assertTrue(str(info["max_glibc"]).startswith("GLIBC_2."))
            major, minor = (int(x) for x in str(info["max_glibc"]).removeprefix("GLIBC_").split(".")[:2])
            self.assertLessEqual((major, minor), (2, 35))
            self.assertEqual(
                set(info["binaries"]),
                {"bin/portia-cli", "bin/portia-lab", "bin/pueue", "bin/pueued"},
            )
            for rel_bin, recorded_sha in info["binaries"].items():
                self.assertEqual(recorded_sha, _sha256(out_dir / rel_bin))

            # Dirty worktree + stage_portable_bundle_tarball (--with-scripts) embeds BUILD_INFO.json & bin/pueue*:
            (fake_repo / "scripts" / "wsm_cavalry" / "worker_stub.py").write_text("VALUE = 2\n", encoding="utf-8")
            shutil.copy2(pueue_src_dir / "pueue", src_dir / "pueue")
            shutil.copy2(pueue_src_dir / "pueued", src_dir / "pueued")
            tar_out = tmp_p / "portable_bundle.tar.gz"
            stage_portable_bundle_tarball(
                tar_out, repo_root=fake_repo, portable_bins_dir=src_dir, scripts_only=False
            )
            with tarfile.open(tar_out, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertTrue(
                    {"BUILD_INFO.json", "SHA256SUMS", "bin/portia-cli", "bin/portia-lab", "bin/pueue", "bin/pueued"}.issubset(names)
                )
                tar_info = json.loads(tf.extractfile("BUILD_INFO.json").read().decode("utf-8"))
            self.assertEqual(tar_info["git_sha"], head_sha)
            self.assertIs(tar_info["git_dirty"], True)

    def test_rejects_required_glibc_above_2_35_and_glibc_private(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_dir = tmp_p / "bad_bins"
            src_dir.mkdir()
            _compile_static_asm(src_dir / "pueue", 0)
            _compile_static_asm(src_dir / "pueued", 0)
            _compile_dynamic_c(src_dir / "portia-lab", "int main(void) { return 0; }\n")

            # Force a non-weak required GLIBC_2.38 symbol reference (__isoc23_strtol@GLIBC_2.38):
            too_new_c = """
            extern long __isoc23_strtol(const char *, char **, int);
            int main(void) { return (int)__isoc23_strtol("0", 0, 10); }
            """
            _compile_dynamic_c(src_dir / "portia-cli", too_new_c)
            out_dir = tmp_p / "out_bad_glibc"
            proc = subprocess.run(
                [str(self.packager), "--src-dir", str(src_dir), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("GLIBC_2.38", proc.stderr)
            self.assertIn("GLIBC_2.35", proc.stderr)
            self.assertFalse(out_dir.exists())

            # Force a GLIBC_PRIVATE reference (even weak must be rejected):
            priv_c = """
            extern void __res_iclose(void *, int) __attribute__((weak));
            int main(void) { if (__res_iclose) { __res_iclose(0, 0); } return 0; }
            """
            _compile_dynamic_c(src_dir / "portia-cli", priv_c)
            proc_priv = subprocess.run(
                [str(self.packager), "--src-dir", str(src_dir), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_priv.returncode, 0)
            self.assertIn("GLIBC_PRIVATE", proc_priv.stderr)
            self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
