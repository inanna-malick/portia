load("@prelude//:rules.bzl", "export_file", "rust_binary", "sh_test")

def cargo_manifest():
    export_file(
        name = "cargo_manifest",
        src = "Cargo.toml",
        mode = "reference",
        visibility = ["PUBLIC"],
    )

def cargo_env(package_name, version):
    major, minor, patch = version.split(".")
    return {
        "CARGO": read_root_config("nix", "cargo"),
        # Prelude resolves artifact-bearing path variables against the action
        # root. Use the original manifest's parent so sibling crates, scripts,
        # and fixtures retain their Cargo workspace layout.
        "CARGO_MANIFEST_DIR": "$(location :cargo_manifest)/..",
        "CARGO_PKG_NAME": package_name,
        "CARGO_PKG_VERSION": version,
        "CARGO_PKG_VERSION_MAJOR": major,
        "CARGO_PKG_VERSION_MINOR": minor,
        "CARGO_PKG_VERSION_PATCH": patch,
    }

def cpu_sh_test(name, test, args = [], runtime_deps = [], resources = [], run_env = {}, labels = []):
    # rust_test in the pinned Prelude does not opt in to test-result cache
    # lookups. sh_test exposes that opt-in and passes through libtest's exit
    # status, output, and any --test-arg arguments from Buck's OSS runner.
    sh_test(
        name = name,
        test = test,
        args = args,
        deps = [":cargo_manifest"] + runtime_deps,
        resources = resources,
        env = {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PROPTEST_RNG_SEED": "1",
            "PATH": read_root_config("nix", "action_path"),
        } | run_env,
        labels = ["buck2_run_from_project_root"] + labels,
        supports_test_execution_caching = True,
    )

def cpu_rust_test(name, runtime_deps = [], resources = [], run_env = {}, rustc_flags = [], runner = None, labels = [], **compile_attrs):
    rust_binary(
        name = name + "_binary",
        visibility = ["PUBLIC"],
        rustc_flags = ["--test"] + rustc_flags,
        allow_cache_upload = True,
        **compile_attrs
    )
    binary = ":" + name + "_binary"
    cpu_sh_test(
        name = name,
        test = runner or binary,
        args = ["$(exe " + binary + ")"] if runner else [],
        labels = labels,
        runtime_deps = runtime_deps,
        resources = resources,
        run_env = run_env,
    )
