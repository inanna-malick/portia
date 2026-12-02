"""Expose an executable with Cargo's name while keeping the native Rust actions."""

load("@prelude//:rules.bzl", "clone_rule")
load("@prelude//rust:rust_binary.bzl", "rust_binary_impl")

def _cargo_binary_impl(ctx):
    providers = rust_binary_impl(ctx)
    default = [p for p in providers if isinstance(p, DefaultInfo)][0]
    compiled = default.default_outputs[0]
    if compiled.basename == ctx.attrs.cargo_binary_name:
        return providers

    # current_exe() follows a symlink to the normalized Rust crate filename.
    # A regular executable preserves the Cargo binary name in child processes.
    executable = ctx.actions.copy_file(ctx.attrs.cargo_binary_name, compiled)
    sub_targets = {
        name: [sub[DefaultInfo]] + ([sub[RunInfo]] if RunInfo in sub else [])
        for name, sub in default.sub_targets.items()
    }
    return [p for p in providers if not isinstance(p, DefaultInfo) and not isinstance(p, RunInfo)] + [
        DefaultInfo(default_output = executable, other_outputs = default.other_outputs, sub_targets = sub_targets),
        RunInfo(args = cmd_args(executable, hidden = default.other_outputs)),
    ]

cargo_binary = clone_rule(
    "rust_binary",
    extra_attrs = {"cargo_binary_name": attrs.string()},
    impl_override = _cargo_binary_impl,
)
