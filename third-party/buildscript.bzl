"""Run Cargo package build scripts with the pinned Linux action toolchain."""

load("@prelude//rust:cargo_buildscript.bzl", _buildscript_run = "buildscript_run")

def buildscript_run(env = {}, **kwargs):
    build_env = {
        "HOST": "x86_64-unknown-linux-gnu",
        "PATH": read_root_config("nix", "action_path"),
        "PROFILE": "debug",
    }
    for variable, key in [
        ("LIBCLANG_PATH", "libclang_path"),
        ("PKG_CONFIG", "pkg_config"),
        ("PKG_CONFIG_PATH", "pkg_config_path"),
    ]:
        value = read_root_config("nix", key, "")
        if value:
            build_env[variable] = value
    build_env.update(env)
    _buildscript_run(env = build_env, rustc_cfg = "root//platforms:native_rustc_cfg", **kwargs)
