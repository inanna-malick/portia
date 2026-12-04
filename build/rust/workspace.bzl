"""Native targets shared by the Cargo unit graphs emitted by scripts/buck2/first-party."""

load("@prelude//:rules.bzl", "rust_binary", "rust_library")
load(":binary.bzl", "cargo_binary")
load(":defs.bzl", "cargo_env", "cargo_manifest", "cpu_rust_test")
load(":doctest.bzl", "cpu_rust_doctest")
load(":fixtures.bzl", "compile_inputs", "crate_fixture_exports", "runtime_inputs")
load(":sql_build.bzl", "sql_build_script")

_IN_CRATE_TEST_PATTERNS = ["src/**/tests.rs", "src/**/tests/**/*.rs"]

def cargo_package(name, directory, version, sources, example_sources, production_test_files = []):
    cargo_manifest()
    crate_fixture_exports(name)
    env = cargo_env(name, version)
    # first-party checks the pinned non-test cfgs for any Rust files under
    # test-shaped paths that a production target actually needs.
    test_only = set(glob(_IN_CRATE_TEST_PATTERNS, exclude = production_test_files))
    production_sources = [path for path in sources if path not in test_only]
    if name == "portia-sql":
        sql_build_script(production_sources)
        env["OUT_DIR"] = "$(location :sql_out_dir)"
    return struct(
        name = name,
        directory = directory,
        env = env,
        sources = sources,
        production_sources = production_sources,
        example_sources = example_sources,
    )

def cargo_target(package, name, kind, crate, source, named_deps, features = [], companions = {}, runtime_deps = [], labels = [], opt_level = "0", edition = "2021", binary_name = None, test_inputs = []):
    env = dict(package.env)
    sources = package.sources if kind in ["unit", "bin_unit", "doctest"] else package.production_sources
    if kind == "example":
        sources = sources + package.example_sources
    elif kind == "unit" and package.name == "portia-sql":
        # SQL's unit harness imports its build script as a module under cfg(test).
        sources = sources + ["build.rs"]

    target_name = crate
    if kind in ["test", "example"]:
        target_name = name[len("example_"):] if kind == "example" else name
    elif kind in ["bin", "bin_unit"]:
        target_name = binary_name or crate.replace("_", "-")
    extra_sources = compile_inputs(package.name, target_name, kind)
    prefix = package.directory + "/"
    if kind == "test":
        # An integration is its own crate, linked to the package library.
        sources = [source]
        for path in test_inputs:
            if path.startswith("//"):
                if path[2:] not in extra_sources.values():
                    fail("{} imports {}; add its exported file to compile_inputs".format(name, path))
            elif path != source:
                sources.append(path)
    # Prelude already remaps a crate-local source tree to its package path in
    # file!() and diagnostics. Preserve that spelling for persisted proptest
    # seeds. Relative includes crossing a package boundary need workspace depth.
    if any([not dest.startswith(prefix) for dest in extra_sources.values()]):
        mapped = {path: prefix + path for path in sources}
        mapped.update(extra_sources)
        crate_root = prefix + source
    else:
        mapped = {path: path for path in sources}
        mapped.update({src: dest[len(prefix):] for src, dest in extra_sources.items()})
        crate_root = source
    for binary, label in companions.items():
        env["CARGO_BIN_EXE_" + binary] = "$(location " + label + ")"
    env["CARGO_CRATE_NAME"] = crate
    if kind in ["bin", "bin_unit", "example"]:
        env["CARGO_BIN_NAME"] = target_name
    flags = ["-Copt-level=" + opt_level, "-Cdebuginfo=line-tables-only", "-Cdebug-assertions=yes", "-Coverflow-checks=yes"]
    if kind not in ["lib", "doctest"]:
        flags.append("-Clink-arg=-Wl,--compress-debug-sections=zlib")
    attrs = {
        "crate": crate,
        "crate_root": crate_root,
        "edition": edition,
        "env": env,
        "features": features,
        "mapped_srcs": mapped,
        "named_deps": named_deps,
    }
    if kind in ["test", "unit", "bin_unit", "doctest"]:
        runtime = runtime_inputs(package.name, target_name, kind)
        attrs.update({
            "resources": runtime.resources,
            "run_env": runtime.env,
            "runtime_deps": runtime_deps + companions.values() + runtime.deps,
        })
        if kind == "doctest":
            cpu_rust_doctest(name = name, **attrs)
        else:
            cpu_rust_test(
                name = name,
                labels = labels,
                rustc_flags = flags,
                runner = getattr(runtime, "runner", None),
                **attrs
            )
    elif kind == "lib":
        rust_library(
            name = name,
            visibility = ["PUBLIC"],
            rustc_flags = flags,
            **attrs
        )
    else:
        binary = rust_binary
        if kind == "bin":
            binary = cargo_binary
            attrs["cargo_binary_name"] = target_name
        binary(
            name = name,
            visibility = ["PUBLIC"],
            allow_cache_upload = True,
            rustc_flags = flags,
            **attrs
        )
