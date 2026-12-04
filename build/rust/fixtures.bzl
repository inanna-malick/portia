"""Source files required by first-party Cargo targets at compile time and run time."""

load("@prelude//:rules.bzl", "export_file", "filegroup")
load("//build/rust:defs.bzl", "cpu_sh_test")
load(":production.bzl", "WORKSPACE_BUILD_OUTPUTS")
load(":python_suites.bzl", "PYTHON_SUITES")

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
    "PORTIA_LAB_TEST_BIN": _LAB + ":oracle_capture_integration_binary",
    "PORTIA_WSM_BIN": "//crates/worlds/portia-wsm:portia-wsm-bin",
}

_PYTHON_BINARIES = _OPERATOR_COMMANDS | {
    "PORTIA_CLI_BIN": WORKSPACE_BUILD_OUTPUTS["portia-cli"],
    "PORTIA_GARAK_SCORE_BIN": WORKSPACE_BUILD_OUTPUTS["portia-garak-score"],
    "PORTIA_TENSOR_VM_TEST_BIN": "//crates/compiler/portia-tensor-vm:tensor_vm_proptest_suite_binary",
}

def python_unittests():
    prefix = "scripts/tests/"
    python = read_root_config("nix", "test_python", read_root_config("nix", "python"))
    cargo_dir = read_root_config("nix", "cargo", "").rsplit("/", 1)[0]
    path = [p for p in read_root_config("nix", "action_path", "").split(":") if p != cargo_dir]
    for suite, spec in PYTHON_SUITES.items():
        name = "python_" + suite
        modules = glob([prefix + p for p in spec["modules"]], exclude = [prefix + p for p in spec.get("exclude", [])])
        if not modules:
            fail("empty Python suite: " + name)
        sources = modules + glob(spec.get("files", []))
        # Preserve package startup code for both selected modules and imported test helpers.
        packages = {}
        for src in sources:
            parts = src.split("/")
            for depth in range(2, len(parts)):
                packages["/".join(parts[:depth]) + "/__init__.py"] = True
        source_refs(name = name + "_sources", srcs = sorted(set(sources + glob(packages.keys()))))
        env = {key: "$(location " + _PYTHON_BINARIES[key] + ")" for key in spec.get("bins", [])}
        suite_path = path
        if suite == "wsm_notebooks" and read_root_config("nix", "zstd_bin"):
            suite_path = path + [read_root_config("nix", "zstd_bin")]
        cpu_sh_test(
            name = name,
            test = "//build/fixtures:python_bytecode_test",
            args = [python, "$(location //build/fixtures:python_unittest_driver)"] + [
                src[len("scripts/"):-3].replace("/", ".") for src in modules
            ] + ["--"],
            runtime_deps = [":" + name + "_sources"] + spec.get("deps", []),
            run_env = {"PYTHONPATH": "scripts", "HF_HUB_OFFLINE": "1", "PATH": ":".join(suite_path)} | env | spec.get("env", {}),
        )
    filegroup(name = "python", srcs = [], tests = [":python_" + suite for suite in PYTHON_SUITES])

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
    elif package == "portia-compiler":
        source_refs(name = "topic_fence_readouts", srcs = ["src/cartridge_compile/category_v2/topic_fence_readouts.txt"], visibility = ["PUBLIC"])
    elif package == "portia-core":
        export_file(name = "tml_v0_source", src = "src/exo/tml_v0.rs", mode = "reference", visibility = ["PUBLIC"])
    elif package == "portia-wsm":
        source_refs(name = "placement_study_fixtures", srcs = glob(["tests/placement_study/*.py", "tests/placement_study/registered_pilot.json"]), visibility = ["PUBLIC"])
    elif package == "portia-sql":
        source_refs(name = "recipe_sources", srcs = glob(["src/recipes/*.rs"]), visibility = ["PUBLIC"])
        export_file(name = "sql_recipe_tokenizer", src = "tests/fixtures/sql_recipe_tokenizer.json", mode = "reference", visibility = ["PUBLIC"])
    elif package == "portia-nursery":
        # Proptest locates the persisted regression using file!() and requires
        # that the Rust file itself exists before it opens the sibling seed.
        source_refs(
            name = "portfolio_regression",
            srcs = ["tests/procedural_sql/portfolio.rs", "tests/procedural_sql/portfolio.proptest-regressions"],
        )
    elif package == "portia-lab":
        source_refs(name = "oracle_phase_bank_builder", srcs = ["tests/fixtures/oracle_capture/phase_banks.py"], visibility = ["PUBLIC"])
    elif package == "portia-exo-lab":
        source_refs(
            name = "guest_launch_sources",
            srcs = ["src/gym_cmd/execution/task.rs", "src/lab_cli/flight_cli.rs", "src/flight_cmd/actions/fork.rs"],
        )
    elif package == "portia-cli":
        for suite, files in {
            "postthink": [
                "placement/bundle.py",
                "placement/source.zip",
                "precommitment.py",
                "resident_trace.py",
            ],
            "relational": ["relational.py"],
            "semantic": ["margin.py", "semantic.py"],
            "transport": ["transport.py"],
        }.items():
            source_refs(name = suite + "_fixtures", srcs = ["tests/fit_fixtures/" + file for file in files])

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

_WORKER_COMMON = ["//:worker_common", "//:capture_schemas"]
_QWEN = _WORKER_COMMON + ["//:qwen_stdio", "//:qwen_worker"]
_INKLING_MODULES = ["//:inkling_stdio", "//:inkling_worker", "//:inkling_lab"]
_INKLING = _WORKER_COMMON + _INKLING_MODULES
# The fitter walks up from the compiler library's manifest directory, even
# when launched from the CLI or lab. Its physical stage imports Qwen modules.
_FITTER_MANIFEST = "//crates/compiler/portia-compiler:cargo_manifest"
_FITTER = _QWEN + ["//:circuit_gpu_fitter", "//:stage_forward_modules", _FITTER_MANIFEST]
_STOCK_STAGE = _FITTER + ["//:stage_forward_fixture", "//:sql_tokenizer_fixture"]
_LAB_FIXTURES = ["//:example_databases", "//:nursery_banks", _LAB + ":local_fixture_files", _TOKENIZER]
_CARTRIDGES = ["//:shipped_cartridges"]
_ENTRYPOINTS = ["//:python_project", "//:qwen_stdio", "//:inkling_stdio"]

# Empty lists run a Python stub or a tool written into the action's own temporary
# directory. They still need the configured interpreter and process limits.
_PYTHON_RUNTIME = {
    "portia-cli": {
        "unit": _FITTER + _INKLING_MODULES + _CARTRIDGES + ["//:python_project", "//:cli_sqlite_templates", ":portia-cli-bin_workspace"],
        "dynamic_bank_mount": _QWEN,
        "fit_publication": _FITTER + ["//:compiled_writer_fixture", "//crates/worlds/portia-wsm:local_fixture_files"],
        "grammar_release": [],
        "live_postgres_driver_suite": [],
        "live_postgres_multi_db_suite": _CARTRIDGES,
        "macos_and_cwd_launch_suite": [],
        "postthink_staged": _STOCK_STAGE + _LAB_FIXTURES + [":postthink_fixtures"] + _OPERATOR_COMMANDS.values(),
        "relational_publication": _FITTER + [":relational_fixtures", "//:relational_bridge_fixture"],
        "rpc_breakpoint_and_cancel_suite": _CARTRIDGES,
        "rpc_multi_session_suite": _CARTRIDGES,
        "semantic_publication": _FITTER + [":semantic_fixtures", _SURGEON + ":local_fixture_files"],
        "session_unix_socket_cli_suite": _CARTRIDGES,
        "transport_publication": _FITTER + [":transport_fixtures"],
        "workmanlike_real_sqlite_suite": _CARTRIDGES + ["//:example_databases"],
    },
    "portia-compiler": {
        "unit": _FITTER + [":local_fixture_files", _SURGEON + ":local_fixture_files"],
        "model_identity_suite": _WORKER_COMMON + ["//:garak_eval"],
    },
    "portia-exo-lab": {
        "flight_microscope_e2e": _INKLING + ["//:stage_forward_modules", "//:inkling_xray", "//:flight_workbench", _FITTER_MANIFEST],
        "gym_partition_trace_and_bisect_proptest": _INKLING + ["//:inkling_checkpoint_fixture"],
    },
    "portia-lab": {
        "alternative_valid_agent_suite": _WORKER_COMMON + _LAB_FIXTURES + ["//:sql_tokenizer_fixture"],
        "oracle_capture_frontier": _QWEN + ["//:qwen_http", "//:frontier_sql_fixture"],
        "oracle_capture_integration": _STOCK_STAGE + [":oracle_phase_bank_builder", _TOKENIZER, "//:shipped_08b_base_cartridge"],
        "sql_portfolio_integration": [
            "//:transfer_colleague_bank", "//:inkling_stdio", "//:inkling_trace_queries", _FITTER_MANIFEST,
        ],
        "subagent_luna_portfolio": ["//:subagent_luna_banks"],
        "synth_user_transport": [],
    },
    "portia-rpc": {"unit": _CARTRIDGES},
    "portia-runtime": {
        "unit": _ENTRYPOINTS,
        "episode_calibration_replay_tests": _QWEN + ["//:episode_bf16_fixture"],
        "live_python_inkling_worker_seam": _INKLING,
        "protocol_and_lifecycle_tests": _ENTRYPOINTS,
        "rust_python_wire_roundtrip_proptest": _INKLING,
        "wsm_qwen_python_wire_seam": _QWEN,
    },
    "portia-worlds-extra": {"rust_ast_worker_bridge": []},
    "portia-wsm": {
        "unit": [],
        "wsm_bf16_silence_and_custody_suite": _QWEN,
        "wsm_custody_and_reducer_suite": [],
        "wsm_custody_real_scorer_formats_suite": [],
        "wsm_epoch_stream_and_mux_suite": [],
        "wsm_harvest_and_scorer_parity_suite": _QWEN,
        "wsm_independent_renderer_suite": [],
        "wsm_live_worker_stream_cue_and_bf16_suite": _QWEN,
        "wsm_multibank_mux_and_custody_suite": _FITTER,
        "wsm_mux_and_custody_suite": _QWEN,
        "wsm_stream_resume_and_coverage_suite": [],
    },
    "safetensors-surgeon": {"hf_qwen35": [":local_fixture_files"]},
}

_RUNTIME = {
    "portia-arch": {"unit": _CARTRIDGES},
    "portia-cli": {"portable_linux_package_suite": ["//:portable_packager"]},
    "portia-compiler": {
        "qwen35_safetensors_e2e_suite": _CARTRIDGES + ["//:three_act_archive"],
        "wsm_carrier_and_bf16_zero_suite": _CARTRIDGES,
        "wsm_lowered_plan_and_guards_suite": _CARTRIDGES,
    },
    "portia-compiler-inkling": {"inkling_compiler_suite": _CARTRIDGES},
    "portia-core": {
        "proptest_coords_and_wire": _CARTRIDGES,
        "workspace_tier_dag_and_hygiene_suite": ["//:hygiene_sources", "//build/rust:python_suite_definitions"],
    },
    "portia-exo-lab": {"gym_manifest_and_verifier_suite": [":guest_launch_sources"]},
    "portia-garak": {"unit": ["//:garak_cartridge"], "wsm_garak_direct_rmsnorm_suite": ["//:garak_cartridge"]},
    "portia-lab": {
        "bank_grammar_integration": ["//:nursery_banks"],
        "playtest_result_cursor": ["//:example_databases", "//:nursery_banks"],
        "unit": ["//:example_databases", "//:worker_fingerprint_fixture", _TOKENIZER],
    },
    "portia-nursery": {
        "unit": ["//:example_databases", ":local_fixture_files"],
        "procedural_sql_suite": ["//:example_databases", ":portfolio_regression"],
    },
    "portia-worlds-extra": {"category_partition_firewall_suite": ["//:example_databases"]},
}

# These harnesses spawn child tools or measure wall-clock performance while
# other expensive cases run in the same libtest process.
_PROCESS_SUITES = {
    "portia-cli": ["portable_linux_package_suite"],
    "portia-exo": ["actor_scheduler_proptest", "dom_fold_shadow_proptest"],
    "portia-exo-lab": ["gym_manifest_and_verifier_suite"],
    "portia-lab": ["playtest_result_cursor"],
    "portia-nursery": ["unit", "external_transfer_suite"],
    "portia-rpc": ["proptest_rpc_stateful_coroutine_seam", "proptest_rpc_wire_and_socket_seam"],
    "portia-sql": ["proptest_lark_binder_sqlite_seam"],
    "portia-tui": ["unit"],
}

def runtime_inputs(package, target_name, kind):
    suite = target_name if kind == "test" else kind
    python_suites = _PYTHON_RUNTIME.get(package, {})
    python = suite in python_suites
    deps = python_suites.get(suite) if python else _RUNTIME.get(package, {}).get(suite, [])
    env = {}
    runner = None
    guest = package == "portia-sandbox" and kind in ["unit", "test"]
    # Preserve this existing episode suite's libtest and Rayon concurrency.
    if (python and suite != "episode_calibration_replay_tests") or guest or suite in _PROCESS_SUITES.get(package, []):
        env["RUST_TEST_THREADS"] = "2"
        env["RAYON_NUM_THREADS"] = "2"
    if guest and suite == "guest_framing_and_killpg_proptest":
        # Each case runs its own concurrent guests and measures subsecond deadlines.
        env["RUST_TEST_THREADS"] = "1"
    if package == "portia-sql" and suite == "proptest_lark_binder_sqlite_seam":
        # Keep sibling cases from competing with the wall-clock specialization check.
        env["RUST_TEST_THREADS"] = "1"
    if python:
        env["PORTIA_PYTHON"] = read_root_config("nix", "test_python", read_root_config("nix", "python"))
        venv = read_root_config("nix", "test_venv")
        if venv:
            env["VIRTUAL_ENV"] = venv
    if package == "portia-lab" and suite in [
        "unit", "bank_grammar_integration", "oracle_capture_frontier", "oracle_capture_integration",
        "sql_portfolio_integration", "subagent_luna_portfolio", "synth_user_transport",
    ]:
        # Keep the lab unit harness's original libtest and Rayon settings across the split.
        env["RUST_TEST_THREADS"] = "6"
        env["RAYON_NUM_THREADS"] = "4"
    if package == "portia-lab" and suite == "unit":
        # A broken in-process grading guard must never reach an authenticated judge.
        env["PORTIA_CODEX_BIN"] = "/dev/null/codex"
    if package == "portia-cli" and suite == "unit":
        runner = "//build/fixtures:cli_unit_test"
        env["PORTIA_TEST_SQLITE_TEMPLATES"] = "$(location //:cli_sqlite_templates)"
        env["PORTIA_CLI_BIN"] = "$(location :portia-cli-bin_workspace)"
    if package == "portia-cli" and suite == "postthink_staged":
        # Run four independent staged transactions concurrently.
        env["RUST_TEST_THREADS"] = "4"
        runner = "//build/fixtures:python_bytecode_test"
        for variable, target in _OPERATOR_COMMANDS.items():
            env[variable] = "$(location " + target + ")"
    if package == "safetensors-surgeon" and suite == "hf_qwen35":
        runner = "//build/fixtures:python_bytecode_test"
    if suite == "workspace_tier_dag_and_hygiene_suite":
        runner = "//build/fixtures:offline_cargo_test"
        cargo_home = read_root_config("nix", "test_cargo_home")
        if cargo_home:
            env["PORTIA_CARGO_CONFIG"] = cargo_home + "/config.toml"
        env["CARGO_NET_OFFLINE"] = "true"
    return struct(deps = deps, resources = [], env = env, runner = runner)
