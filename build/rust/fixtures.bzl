"""Source files required by first-party Cargo targets at compile time and run time."""

load("@prelude//:rules.bzl", "export_file")

def _source_refs_impl(ctx):
    # sh_test.deps stages these source artifacts in their workspace locations.
    # Tests discover siblings and ancestors relative to the original Cargo manifest.
    return [DefaultInfo(default_outputs = ctx.attrs.srcs)]

source_refs = rule(
    impl = _source_refs_impl,
    attrs = {"srcs": attrs.list(attrs.source())},
)

_SQL = "//crates/cartridges/portia-sql"
_ARCH = "//crates/compiler/portia-arch"
_SURGEON = "//crates/foundation/safetensors-surgeon"
_LAB = "//crates/worlds/portia-lab"
_TOKENIZER = _SQL + ":sql_recipe_tokenizer"
_OPERATOR_COMMANDS = {
    "PORTIA_LAB_BIN": _LAB + ":portia-lab-bin",
    "PORTIA_LAB_TEST_BIN": _LAB + ":unit_tests_binary",
    "PORTIA_WSM_BIN": "//crates/worlds/portia-wsm:portia-wsm-bin",
}

def crate_fixture_exports(package):
    source_refs(
        name = "hygiene_sources",
        srcs = glob(["AGENTS.md", "Cargo.toml", "README.md", "build.rs", "examples/**", "fixtures/**", "src/**", "tests/**"], exclude = ["**/__pycache__/**", "**/*.pyc"]),
        visibility = ["PUBLIC"],
    )
    source_refs(
        name = "local_fixture_files",
        srcs = glob([
            "fixtures/**", "src/**/*.json", "src/**/*.py", "tests/**/*.json",
            "tests/**/*.lark", "tests/**/*.py", "tests/**/*.proptest-regressions",
        ], exclude = ["**/__pycache__/**", "**/*.pyc"]),
        visibility = ["PUBLIC"],
    )
    if package == "portia-arch":
        export_file(name = "recurrent_origin_source", src = "tests/support/recurrent_origin.rs", mode = "reference", visibility = ["PUBLIC"])
    elif package == "portia-sql":
        export_file(name = "sql_recipe_tokenizer", src = "tests/fixtures/sql_recipe_tokenizer.json", mode = "reference", visibility = ["PUBLIC"])
    elif package == "portia-nursery":
        # Proptest locates the persisted regression using file!() and requires
        # that the Rust file itself exists before it opens the sibling seed.
        source_refs(
            name = "portfolio_regression",
            srcs = ["tests/procedural_sql/portfolio.rs", "tests/procedural_sql/portfolio.proptest-regressions"],
        )
    elif package == "portia-exo-lab":
        source_refs(
            name = "guest_launch_sources",
            srcs = ["src/gym_cmd/execution/task.rs", "src/lab_cli/flight_cli.rs", "src/flight_cmd/actions/fork.rs"],
        )

def compile_inputs(package, target_name, kind):
    """Map original input artifacts into rustc's repository-shaped source tree."""
    inputs = {}
    local = []
    if kind in ["lib", "unit", "doctest"]:
        if package == "portia-exo":
            inputs["//:markdown_grammar"] = "scripts/inkling_worker/markdown_doc.lark"
        elif package == "portia-exo-lab":
            inputs["//:deepswe_split"] = "scripts/inkling_lab/assets/deepswe_113_split.json"
        elif package == "portia-cli":
            inputs["//:uv_lock"] = "uv.lock"
        elif package == "portia-sql":
            inputs["//:portable_sql_expr_core"] = "grammars/portable_sql_expr_core.lark"
        elif package == "portia-nursery":
            local += glob(["fixtures/transfer/*/*.sql", "fixtures/transfer/*/manifest.json"])
    if kind == "unit":
        if package == "portia-arch":
            local.append("tests/support/recurrent_origin.rs")
        elif package == "portia-compiler":
            local += ["tests/support/native_fixture.rs", "src/cartridge_compile/category_v2/topic_fence_readouts.txt"]
        elif package == "portia-lab":
            local += [
                "src/nursery_cmd/scenario_tree/rubric/multilingual.json",
                "src/nursery_cmd/tests/oracle_capture_tests/fixture/checkpoint_worker.py",
                "tests/fixtures/archived_luna_report_v2.json",
            ]
        elif package == "portia-nursery":
            inputs["//:standard_nursery_bank"] = "artifacts/nursery_bank/eval_standard_216n.json"
    if (kind == "unit" and package in ["portia-cli", "portia-sql"]) or (package == "portia-cli" and kind == "test" and target_name == "macos_and_cwd_launch_suite"):
        inputs[_TOKENIZER] = "crates/cartridges/portia-sql/tests/fixtures/sql_recipe_tokenizer.json"
    if package == "portia-cli" and target_name == "dynamic_bank_mount":
        inputs[_ARCH + ":recurrent_origin_source"] = "crates/compiler/portia-arch/tests/support/recurrent_origin.rs"
    for src in local:
        inputs[src] = package_name() + "/" + src
    return inputs

_SCRIPTS = ["//:worker_scripts"]
_PY_TESTS = _SCRIPTS + ["//:worker_test_scripts"]
# The fitter also locates scripts by physically walking up from the *compiler*
# library's manifest directory when called from a CLI or lab executable.
_FITTER_MANIFEST = "//crates/compiler/portia-compiler:cargo_manifest"
_LAB_FIXTURES = ["//:example_databases", "//:nursery_banks", _LAB + ":local_fixture_files", _TOKENIZER, _FITTER_MANIFEST]
_LAB_DATA = _PY_TESTS + _LAB_FIXTURES
_CLI_TESTS = _PY_TESTS + [":local_fixture_files", _FITTER_MANIFEST]
_CARTRIDGES = ["//:shipped_cartridges"]

# Keys match Cargo's test target names. A library unit harness can run tests
# from every module compiled under cfg(test), including nested child processes.
_RUNTIME = {
    "portia-arch": {"unit": _CARTRIDGES},
    "portia-cli": {
        "unit": _CLI_TESTS + _CARTRIDGES + ["//:cli_sqlite_templates", ":portia-cli-bin_workspace"],
        "dynamic_bank_mount": _CLI_TESTS,
        "fit_publication": _CLI_TESTS + ["//crates/worlds/portia-wsm:local_fixture_files"],
        "grammar_release": _CLI_TESTS,
        "live_postgres_driver_suite": _SCRIPTS,
        "live_postgres_multi_db_suite": _SCRIPTS + _CARTRIDGES,
        "macos_and_cwd_launch_suite": _CLI_TESTS + [_TOKENIZER],
        "portable_linux_package_suite": ["//:portable_packager"],
        "postthink_staged": _LAB_DATA + [":local_fixture_files"] + _OPERATOR_COMMANDS.values(),
        "relational_publication": _CLI_TESTS,
        "rpc_breakpoint_and_cancel_suite": _SCRIPTS + _CARTRIDGES,
        "rpc_multi_session_suite": _SCRIPTS + _CARTRIDGES,
        "semantic_publication": _CLI_TESTS + [_SURGEON + ":local_fixture_files"],
        "session_unix_socket_cli_suite": _SCRIPTS + _CARTRIDGES,
        "transport_publication": _CLI_TESTS,
        "workmanlike_real_sqlite_suite": _SCRIPTS + _CARTRIDGES + ["//:example_databases"],
    },
    "portia-compiler": {
        "unit": _SCRIPTS + [":local_fixture_files", _SURGEON + ":local_fixture_files"],
        "model_identity_suite": _SCRIPTS,
        "qwen35_safetensors_e2e_suite": _CARTRIDGES + ["//:three_act_archive"],
        "wsm_carrier_and_bf16_zero_suite": _CARTRIDGES,
        "wsm_lowered_plan_and_guards_suite": _CARTRIDGES,
    },
    "portia-compiler-inkling": {"inkling_compiler_suite": _CARTRIDGES},
    "portia-core": {
        "proptest_coords_and_wire": _CARTRIDGES,
        "workspace_tier_dag_and_hygiene_suite": ["//:hygiene_sources"],
    },
    "portia-exo-lab": {
        "flight_microscope_e2e": _PY_TESTS + [_FITTER_MANIFEST],
        "gym_manifest_and_verifier_suite": [":guest_launch_sources"],
        "gym_partition_trace_and_bisect_proptest": _PY_TESTS,
    },
    "portia-garak": {"unit": ["//:garak_cartridge"], "wsm_garak_direct_rmsnorm_suite": ["//:garak_cartridge"]},
    "portia-lab": {
        "unit": _LAB_FIXTURES + ["//:lab_worker_scripts", "//:lab_schema_templates", "//:worker_test_scripts", "//:shipped_08b_base_cartridge"],
        "alternative_valid_agent_suite": _LAB_DATA,
        "playtest_result_cursor": _LAB_DATA,
    },
    "portia-nursery": {
        "unit": ["//:example_databases", ":local_fixture_files"],
        "procedural_sql_suite": ["//:example_databases", ":portfolio_regression"],
    },
    "portia-rpc": {"unit": _SCRIPTS + _CARTRIDGES},
    "portia-runtime": {
        "unit": _PY_TESTS,
        "live_python_inkling_worker_seam": _PY_TESTS,
        "protocol_and_lifecycle_tests": _PY_TESTS,
        "rust_python_wire_roundtrip_proptest": _PY_TESTS,
        "wsm_qwen_python_wire_seam": _PY_TESTS,
    },
    "portia-worlds-extra": {
        "category_partition_firewall_suite": ["//:example_databases"],
        "rust_ast_worker_bridge": _PY_TESTS,
    },
    "safetensors-surgeon": {"hf_qwen35": [":local_fixture_files"]},
}

# These harnesses spawn child tools or measure wall-clock performance while
# other expensive cases run in the same libtest process.
_PROCESS_SUITES = {
    "portia-cli": ["portable_linux_package_suite"],
    "portia-exo": ["actor_scheduler_proptest", "dom_fold_shadow_proptest"],
    "portia-exo-lab": ["gym_manifest_and_verifier_suite"],
    "portia-nursery": ["unit", "external_transfer_suite"],
    "portia-rpc": ["proptest_rpc_stateful_coroutine_seam", "proptest_rpc_wire_and_socket_seam"],
    "portia-sql": ["proptest_lark_binder_sqlite_seam"],
    "portia-tui": ["unit"],
}

def runtime_inputs(package, target_name, kind):
    suite = target_name if kind == "test" else kind
    deps = _RUNTIME.get(package, {}).get(suite, [])
    if package == "portia-wsm" and kind in ["unit", "test"]:
        deps = _SCRIPTS
    env = {}
    runner = None
    python = "//:worker_scripts" in deps or "//:lab_worker_scripts" in deps or (package == "safetensors-surgeon" and suite == "hf_qwen35")
    guest = package == "portia-sandbox" and kind in ["unit", "test"]
    if python or guest or suite in _PROCESS_SUITES.get(package, []):
        env["RUST_TEST_THREADS"] = "2"
        env["RAYON_NUM_THREADS"] = "2"
    if python:
        env["PORTIA_PYTHON"] = read_root_config("nix", "test_python", read_root_config("nix", "python"))
        venv = read_root_config("nix", "test_venv")
        if venv:
            env["VIRTUAL_ENV"] = venv
    if package == "portia-lab" and suite == "unit":
        # The independent portfolio and grammar cases each verify complete SQL banks.
        env["RUST_TEST_THREADS"] = "6"
        env["PORTIA_LAB_SCHEMA_TEMPLATES"] = "$(location //:lab_schema_templates)"
        runner = "//build/fixtures:lab_unit_test"
    if package == "portia-cli" and suite == "unit":
        runner = "//build/fixtures:cli_unit_test"
        env["PORTIA_TEST_SQLITE_TEMPLATES"] = "$(location //:cli_sqlite_templates)"
        env["PORTIA_CLI_BIN"] = "$(location :portia-cli-bin_workspace)"
    if package == "portia-cli" and suite == "macos_and_cwd_launch_suite":
        runner = "//build/fixtures:catalog_alias_test"
        env["PORTIA_TEST_SQL_TOKENIZER"] = "$(location " + _TOKENIZER + ")"
    if package == "portia-cli" and suite == "postthink_staged":
        # Four of the five operator tests each run a full, multi-minute
        # staged transaction. Two serial batches can exceed Buck's 600 s cap.
        env["RUST_TEST_THREADS"] = "4"
        runner = "//build/fixtures:python_bytecode_test"
        for variable, target in _OPERATOR_COMMANDS.items():
            env[variable] = "$(location " + target + ")"
    if suite == "workspace_tier_dag_and_hygiene_suite":
        runner = "//build/fixtures:offline_cargo_test"
        cargo_home = read_root_config("nix", "test_cargo_home")
        if cargo_home:
            env["PORTIA_CARGO_CONFIG"] = cargo_home + "/config.toml"
        env["CARGO_NET_OFFLINE"] = "true"
    return struct(deps = deps, resources = [], env = env, runner = runner)
