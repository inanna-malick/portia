load("@prelude//rust:rust_toolchain.bzl", "PanicRuntime", "RustToolchainInfo")

def _rust_impl(ctx):
    return [
        DefaultInfo(),
        RustToolchainInfo(
            compiler = RunInfo(args = [ctx.attrs.rustc]),
            rustdoc = RunInfo(args = [ctx.attrs.rustdoc]),
            clippy_driver = RunInfo(args = [ctx.attrs.clippy]),
            default_edition = "2021",
            nightly_features = True,
            strip_dwo_from_rlibs = True,
            panic_runtime = PanicRuntime("unwind"),
            rustc_target_triple = "x86_64-unknown-linux-gnu",
            rustc_env = {"PATH": ctx.attrs.action_path},
            rustdoc_env = {"PATH": ctx.attrs.action_path},
        ),
    ]

nix_rust_toolchain = rule(
    impl = _rust_impl,
    attrs = {
        "rustc": attrs.string(),
        "rustdoc": attrs.string(),
        "clippy": attrs.string(),
        "action_path": attrs.string(),
    },
    is_toolchain_rule = True,
)
