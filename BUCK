load("@prelude//:rules.bzl", "export_file", "filegroup")
load("//build/rust:fixtures.bzl", "source_refs")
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

_WORKER_SCRIPTS = ["pyproject.toml", "uv.lock"] + glob(
    ["scripts/**/*.py", "scripts/**/*.json", "scripts/**/*.lark"],
    exclude = ["scripts/tests/**"],
)
_LAB_SCHEMA_TEMPLATES = [
    "scripts/portia_schemas/_json.py",
    "scripts/portia_schemas/capture_and_plan.py",
]
source_refs(name = "worker_scripts", srcs = _WORKER_SCRIPTS, visibility = ["PUBLIC"])
source_refs(
    name = "lab_worker_scripts",
    srcs = [path for path in _WORKER_SCRIPTS if path not in _LAB_SCHEMA_TEMPLATES],
    visibility = ["PUBLIC"],
)
filegroup(
    name = "lab_schema_templates",
    srcs = _LAB_SCHEMA_TEMPLATES,
    copy = True,
    visibility = ["PUBLIC"],
)

source_refs(
    name = "worker_test_scripts",
    srcs = glob(["scripts/tests/**"], exclude = ["**/__pycache__/**", "**/*.pyc"]),
    visibility = ["PUBLIC"],
)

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
