load("@prelude//:rules.bzl", "export_file", "filegroup")
load("//build/rust:fixtures.bzl", "python_unittests", "source_refs")
load("//build/rust:production.bzl", "WORKSPACE_BUILD_OUTPUTS")

filegroup(name = "workspace_build", srcs = WORKSPACE_BUILD_OUTPUTS, copy = False, visibility = ["PUBLIC"])

export_file(name = "cargo_manifest", src = "Cargo.toml", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "cargo_lock", src = "Cargo.lock", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "uv_lock", src = "uv.lock", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "portable_sql_expr_core", src = "grammars/portable_sql_expr_core.lark", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "markdown_grammar", src = "scripts/inkling_worker/markdown_doc.lark", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "deepswe_split", src = "scripts/inkling_lab/assets/deepswe_113_split.json", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "standard_nursery_bank", src = "artifacts/nursery_bank/eval_standard_216n.json", mode = "reference", visibility = ["PUBLIC"])
export_file(name = "portable_packager", src = "scripts/package_portable_linux_bins.sh", mode = "reference", visibility = ["PUBLIC"])

_CAPTURE_SCHEMAS = [
    "scripts/portia_schemas/_json.py",
    "scripts/portia_schemas/capture_and_plan.py",
]
source_refs(name = "capture_schemas", srcs = _CAPTURE_SCHEMAS, visibility = ["PUBLIC"])
source_refs(
    name = "worker_fingerprint_fixture",
    srcs = _CAPTURE_SCHEMAS + [
        "scripts/portia_qwen_stdio_worker.py",
        "scripts/qwen_worker/__init__.py",
        "scripts/worker_common/banks.py",
        "scripts/worker_common/tensor_vm/__init__.py",
    ],
    visibility = ["PUBLIC"],
)

source_refs(name = "python_project", srcs = ["pyproject.toml", "uv.lock"], visibility = ["PUBLIC"])
_QWEN_HTTP_MODULES = ["scripts/qwen_worker/http_daemon/**/*.py"]
_HTTP_COMMON = ["scripts/worker_common/http_common/**/*.py"]

source_refs(
    name = "qwen_http",
    srcs = ["scripts/portia_qwen_http_worker.py"] + glob(_QWEN_HTTP_MODULES + _HTTP_COMMON),
    visibility = ["PUBLIC"],
)
source_refs(name = "wheelhouse_overlay", srcs = ["scripts/gpu_wheelhouse_overlay.py"], visibility = ["PUBLIC"])
source_refs(name = "qwen_stdio", srcs = ["scripts/portia_qwen_stdio_worker.py"], visibility = ["PUBLIC"])
source_refs(name = "inkling_stdio", srcs = ["scripts/portia_inkling_stdio_worker.py"], visibility = ["PUBLIC"])
source_refs(name = "worker_common", srcs = glob(["scripts/worker_common/**/*.py", "scripts/portia_schemas/*.py"], exclude = _CAPTURE_SCHEMAS + _HTTP_COMMON), visibility = ["PUBLIC"])
source_refs(name = "qwen_worker", srcs = glob(["scripts/qwen_worker/**/*.py"], exclude = _QWEN_HTTP_MODULES), visibility = ["PUBLIC"])
source_refs(name = "inkling_worker", srcs = glob(["scripts/inkling_worker/**/*.py", "scripts/inkling_worker/**/*.lark"] + _HTTP_COMMON), visibility = ["PUBLIC"])
source_refs(name = "inkling_lab", srcs = glob(["scripts/inkling_lab/**/*.py", "scripts/inkling_lab/assets/*.json"]), visibility = ["PUBLIC"])
source_refs(
    name = "inkling_trace_queries",
    srcs = ["scripts/inkling_lab/trace_queries.py"] + glob([
        "scripts/inkling_lab/trace_queries/*.py",
        "scripts/inkling_lab/bundle_io/*.py",
    ]),
    visibility = ["PUBLIC"],
)
source_refs(name = "circuit_gpu_fitter", srcs = glob(["scripts/mech_interp/circuit_gpu_fitter/**/*.py"]), visibility = ["PUBLIC"])

# Importing stage_forward loads model hooks, operational tape readers and the
# branch-tree package. Scope rendering and the workbench have separate entry points.
source_refs(
    name = "stage_forward_modules",
    srcs = glob([
        "scripts/mech_interp/__init__.py", "scripts/mech_interp/activation_sidecar.py",
        "scripts/mech_interp/branch_tree_xray/*.py", "scripts/mech_interp/frontier_db/*.py",
        "scripts/mech_interp/model_hooks/*.py", "scripts/mech_interp/scopes/__init__.py",
        "scripts/mech_interp/scopes/dark_atlas_scope.py", "scripts/mech_interp/scopes/subspace.py",
        "scripts/mech_interp/sql_organs/__init__.py", "scripts/mech_interp/sql_organs/cursor_logits.py",
        "scripts/mech_interp/sql_organs/operational_replay.py",
        "scripts/mech_interp/sql_organs/thinking_subcones.py",
        "scripts/mech_interp/sql_organs/wire_templates.py",
    ]),
    visibility = ["PUBLIC"],
)
source_refs(name = "inkling_xray", srcs = glob(["scripts/mech_interp/inkling_xray/*.py"]), visibility = ["PUBLIC"])
# The flight CLI imports the workbench's public scopes and Fisher diagnostics
# before dispatching flight-ekg or visit48-xray.
source_refs(
    name = "flight_workbench",
    srcs = glob([
        "scripts/portia_mech_interp_workbench.py", "scripts/mech_interp/workbench/*.py",
        "scripts/mech_interp/circuit_gpu_fitter/__init__.py", "scripts/mech_interp/circuit_gpu_fitter/fisher/*.py",
        "scripts/mech_interp/scopes/attribution_patching/*.py", "scripts/mech_interp/scopes/deltanet_state_scope/*.py",
        "scripts/mech_interp/scopes/head_and_patchscope/*.py", "scripts/mech_interp/scopes/latent_scope/*.py",
    ]),
    visibility = ["PUBLIC"],
)
source_refs(name = "garak_eval", srcs = ["scripts/garak_lab/scoring/eval_lib.py"], visibility = ["PUBLIC"])
source_refs(
    name = "sql_tokenizer_fixture",
    srcs = ["scripts/tests/hf_release/sql_tokenizer.py", "scripts/tests/hf_release/placement_lexicon.py"],
    visibility = ["PUBLIC"],
)
source_refs(
    name = "frontier_sql_fixture",
    srcs = [
        "scripts/tests/__init__.py",
        "scripts/tests/hf_release/__init__.py",
        "scripts/tests/hf_release/frontier_sql.py",
        "scripts/tests/hf_release/payload_read.py",
        "scripts/tests/hf_release/sql_tokenizer.py",
    ],
    visibility = ["PUBLIC"],
)
source_refs(
    name = "episode_bf16_fixture",
    srcs = [
        "scripts/tests/frontier/episode_bf16_worker.py",
        "scripts/tests/frontier/test_hybrid_cache.py",
    ],
    visibility = ["PUBLIC"],
)
source_refs(name = "inkling_checkpoint_fixture", srcs = ["scripts/tests/inkling/wave1/checkpoint.py"], visibility = ["PUBLIC"])
source_refs(name = "compiled_writer_fixture", srcs = ["scripts/tests/mech_interp/test_compiled_writer_workbench.py"], visibility = ["PUBLIC"])
_CIRCUIT_TEST_PACKAGE = ["scripts/tests/__init__.py", "scripts/tests/circuit_gpu_fitter/__init__.py"]
source_refs(name = "relational_bridge_fixture", srcs = _CIRCUIT_TEST_PACKAGE + ["scripts/tests/circuit_gpu_fitter/test_relational_bridge.py"], visibility = ["PUBLIC"])
source_refs(
    name = "stage_forward_fixture",
    srcs = _CIRCUIT_TEST_PACKAGE + [
        "scripts/tests/circuit_gpu_fitter/test_stage_forward.py", "scripts/tests/hf_release/__init__.py",
        "scripts/tests/hf_release/payload_read.py",
    ],
    visibility = ["PUBLIC"],
)

source_refs(name = "python_tree", srcs = glob(["scripts/**/*.py", "scripts/inkling_worker/*.lark"]))
source_refs(name = "model_hooks", srcs = glob(["scripts/mech_interp/__init__.py", "scripts/mech_interp/model_hooks/*.py"]))
source_refs(name = "garak_modules", srcs = glob(["scripts/garak_lab/**/*.py", "scripts/portia_garak_official_bench.py", "scripts/portia_six_organ_gpu_lab.py"]))
source_refs(name = "hf_release_modules", srcs = glob(["scripts/hf_release/**/*.py"]))
source_refs(name = "sql_organ_modules", srcs = glob(["scripts/mech_interp/sql_organs/**/*.py"]))
source_refs(name = "lens_modules", srcs = glob(["scripts/mech_interp/topic_fence/**/*.py", "scripts/mech_interp/wire_friction/**/*.py"]))
source_refs(name = "cavalry_modules", srcs = glob(["scripts/wsm_cavalry/**/*.py"]))
source_refs(name = "crystal_compiler_modules", srcs = glob(["scripts/crystal_compiler/**/*.py"]))

python_unittests()

source_refs(name = "example_databases", srcs = glob(["examples/*.sqlite"]), visibility = ["PUBLIC"])
filegroup(
    name = "cli_sqlite_templates",
    srcs = ["examples/alpine_levain.sqlite", "examples/xhard_orbital_20tables.sqlite"],
    copy = True,
    visibility = ["PUBLIC"],
)
source_refs(name = "shipped_cartridges", srcs = glob(["artifacts/portia_v3_unified_cartridge_*_base.json"]), visibility = ["PUBLIC"])
source_refs(name = "shipped_08b_base_cartridge", srcs = ["artifacts/portia_v3_unified_cartridge_08b_base.json"], visibility = ["PUBLIC"])
source_refs(name = "garak_cartridge", srcs = ["artifacts/garak_08b_static_cartridge.json"], visibility = ["PUBLIC"])
source_refs(name = "nursery_banks", srcs = glob(["artifacts/nursery_bank/*.json"]), visibility = ["PUBLIC"])
source_refs(
    name = "transfer_colleague_bank",
    srcs = ["artifacts/nursery_bank/eval_transfer_colleague_36n.json"],
    visibility = ["PUBLIC"],
)
source_refs(
    name = "subagent_luna_banks",
    srcs = [
        "artifacts/nursery_bank/calibration_operational_24w_colleague.json",
        "artifacts/nursery_bank/calibration_operational_24w_subagent.json",
        "artifacts/nursery_bank/eval_multilingual_colleague_216n.json",
        "artifacts/nursery_bank/eval_standard_216n.json",
        "artifacts/nursery_bank/eval_standard_subagent_216n.json",
    ],
    visibility = ["PUBLIC"],
)
source_refs(name = "three_act_archive", srcs = glob(["docs/eval_data/three_act_220n/**"]), visibility = ["PUBLIC"])

# The hygiene suite walks the real upstream workspace and resolves documentation
# links. Crate packages contribute their own :hygiene_sources at this boundary.
source_refs(
    name = "hygiene_sources",
    srcs = glob(
        [
            ".github/**", ".gitignore", "AGENTS.md", "Cargo.*", "LICENSE*", "LLMs.txt",
            "README.md", "artifacts/**", "deploy/**", "docs/**", "examples/**", "flake.*",
            "grammars/**", "justfile", "nix/**", "notebooks/**", "pyproject.toml",
            "scripts/**", "shell.nix", "uv.lock",
        ],
        exclude = ["**/__pycache__/**", "**/*.pyc"],
    ),
    visibility = ["PUBLIC"],
)
