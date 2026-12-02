"""Run the workspace's Rustdoc examples with the pinned stable toolchain."""

load("@prelude//cxx:cxx_toolchain_types.bzl", "CxxToolchainInfo")
load("@prelude//linking:link_info.bzl", "get_link_args_for_strategy", "unpack_link_args")
load("@prelude//python_bootstrap:python_bootstrap.bzl", "PythonBootstrapToolchainInfo")
load("@prelude//rust:build.bzl", "dependency_args")
load("@prelude//rust:build_params.bzl", "MetadataKind")
load(
    "@prelude//rust:link_info.bzl",
    "DEFAULT_STATIC_LINK_STRATEGY",
    "RustNativeLinkDeps",
    "RustOrNativeDependency",
    "RustProcMacroPlugin",
    "dfs_dedupe_by_label",
    "resolve_rust_deps_inner",
)
load("@prelude//rust:rust_toolchain.bzl", "RustToolchainInfo")
load("@prelude//rust/tools:attrs.bzl", "RustInternalToolsInfo")
load(":defs.bzl", "cpu_sh_test")

# Match Cargo and Prelude's rustc_action path handling. Source-relative
# include! expressions and examples run in the crate directory both need an
# absolute path. The manifest location contains the suffix `Cargo.toml/..`.
_RUN_RUSTDOC = """import os
import sys

for name, value in os.environ.items():
    if name in ("CARGO_MANIFEST_DIR", "OUT_DIR") or name.startswith("CARGO_BIN_EXE_"):
        os.environ[name] = os.path.abspath(value)
os.execv(sys.argv[1], sys.argv[1:])
"""

def _rustdoc_command_impl(ctx):
    rust = ctx.attrs._rust[RustToolchainInfo]
    linker = ctx.attrs._cxx[CxxToolchainInfo].linker_info
    deps = resolve_rust_deps_inner(ctx, [
        RustOrNativeDependency(dep = dep, name = alias, flags = [])
        for alias, dep in ctx.attrs.named_deps.items()
    ])

    # Use the same crate aliases, transitive Rust search paths and host proc
    # macros as the Prelude linker. Examples also link their own library.
    externs, search_paths, _ = dependency_args(
        ctx,
        ctx.attrs._tools[RustInternalToolsInfo],
        set(),
        rust,
        deps,
        "rustdoc",
        DEFAULT_STATIC_LINK_STRATEGY,
        MetadataKind("link"),
        is_rustdoc_test = True,
    )
    native = ctx.actions.tset(
        RustNativeLinkDeps,
        children = [d.info.native_link_deps for d in deps if d.proc_macro_marker == None],
    )
    link_args = get_link_args_for_strategy(
        ctx.actions,
        ctx.label,
        linker,
        dfs_dedupe_by_label(native),
        DEFAULT_STATIC_LINK_STRATEGY,
        prefer_stripped = False,
        transformation_spec_context = None,
    )
    sources = ctx.actions.symlinked_dir("sources", {
        dest: src
        for src, dest in ctx.attrs.mapped_srcs.items()
    })
    command = cmd_args(
        ctx.attrs._python[PythonBootstrapToolchainInfo].interpreter,
        "-c", _RUN_RUSTDOC,
        rust.rustdoc,
        "--test",
        "--test-run-directory", cmd_args(ctx.attrs.manifest, parent = 1),
        "--crate-name", ctx.attrs.crate,
        "--edition", ctx.attrs.edition,
        [cmd_args("--cfg", 'feature="{}"'.format(feature)) for feature in ctx.attrs.features],
        rust.rustdoc_flags,
        externs,
        search_paths,
        cmd_args(linker.linker, format = "-Clinker={}"),
        cmd_args(linker.linker_flags, unpack_link_args(link_args), format = "-Clink-arg={}"),
        cmd_args(sources, format = "{}/" + ctx.attrs.crate_root),
    )
    return [DefaultInfo(), RunInfo(args = command)]

_rustdoc_command = rule(
    impl = _rustdoc_command_impl,
    attrs = {
        "crate": attrs.string(),
        "crate_root": attrs.string(),
        "edition": attrs.string(),
        "features": attrs.list(attrs.string()),
        "manifest": attrs.source(),
        "mapped_srcs": attrs.dict(attrs.source(), attrs.string()),
        "named_deps": attrs.dict(attrs.string(), attrs.dep(pulls_plugins = [RustProcMacroPlugin])),
        "_rust": attrs.toolchain_dep(default = "toolchains//:rust", providers = [RustToolchainInfo]),
        "_cxx": attrs.toolchain_dep(default = "toolchains//:cxx", providers = [CxxToolchainInfo]),
        "_tools": attrs.toolchain_dep(default = "prelude//rust/tools:internal_tools_toolchain", providers = [RustInternalToolsInfo]),
        "_python": attrs.toolchain_dep(default = "toolchains//:python_bootstrap", providers = [PythonBootstrapToolchainInfo]),
    },
    uses_plugins = [RustProcMacroPlugin],
)

def cpu_rust_doctest(name, crate, crate_root, mapped_srcs, named_deps, edition, features, env, runtime_deps = [], resources = [], run_env = {}):
    _rustdoc_command(
        name = name + "_command",
        crate = crate,
        crate_root = crate_root,
        edition = edition,
        features = features,
        manifest = ":cargo_manifest",
        mapped_srcs = mapped_srcs,
        named_deps = named_deps,
    )
    cpu_sh_test(
        name = name,
        test = ":" + name + "_command",
        runtime_deps = runtime_deps,
        resources = resources,
        run_env = env | run_env,
    )
