"""Module selectors are relative to scripts/tests. The boundary suite checks this same table."""

_COMMON = [":worker_common", ":capture_schemas"]
_QWEN = _COMMON + [":qwen_worker"]
_FIT = _QWEN + [":circuit_gpu_fitter", ":stage_forward_modules"]
_WORKBENCH = _FIT + [":flight_workbench"]
_INKLING = _COMMON + [":inkling_worker", ":inkling_lab"]
_SQL_TOKENIZER = "//crates/cartridges/portia-sql-recipes:sql_recipe_tokenizer"
_PLAN = ["scripts/tests/mech_interp/fixtures/plan.py"]
_RUST_PLAN = _PLAN + ["scripts/tests/lab_bridge/test_rust_circuit_plan_seam.py"]
_CLI = ["PORTIA_CLI_BIN"]
_TENSOR_VM = ["PORTIA_TENSOR_VM_TEST_BIN"]
_TENSOR_VM_VOCAB = ["scripts/tests/tensor_vm/qwen_vocabulary.py"]
_TENSOR_VM_QWEN_FIXTURES = _TENSOR_VM_VOCAB + ["scripts/tests/tensor_vm/qwen_fixtures.py"]

# Packages imported by `mech_interp` sources (not test modules), so the suite sandbox can import them.
_MECH_INTERP_IMPORTED_SOURCES = [
    "scripts/mech_interp/model_hooks/*.py", "scripts/mech_interp/wire_friction/*.py",
    "scripts/mech_interp/scopes/*.py", "scripts/mech_interp/scopes/attribution_patching/*.py",
    "scripts/mech_interp/scopes/deltanet_state_scope/*.py",
    "scripts/mech_interp/scopes/head_and_patchscope/*.py", "scripts/mech_interp/scopes/latent_scope/*.py",
]

PYTHON_SUITES = {
    "archive": dict(modules = ["test_three_act_220n_archive.py"], deps = [":three_act_archive", ":shipped_cartridges"]),
    "branch_xray": dict(
        modules = ["test_branch_tree_xray.py", "test_xray_telemetry_v3.py"], deps = _WORKBENCH + [
            ":sql_organ_modules", "//crates/cartridges/portia-sql-recipes:recipe_sources",
        ],
        files = ["scripts/tests/mech_interp/test_operational_replay.py"],
    ),
    "circuit_gpu_fitter": dict(
        modules = ["circuit_gpu_fitter/test_*.py"], deps = _FIT + [":sql_tokenizer_fixture", _SQL_TOKENIZER],
        files = ["scripts/tests/hf_release/payload_read.py"],
        bins = _CLI,
        env = {"PORTIA_STAGE_FORWARD_E2E": "1"},
    ),
    "colab_appliance": dict(
        modules = ["colab_appliance/test_*.py"],
        deps = [":colab_appliance_modules", ":python_tree"],
    ),
    "frontier": dict(modules = ["frontier/test_*.py"], deps = _QWEN),
    "garak": dict(
        modules = ["garak/test_*.py"], deps = _COMMON + [":garak_modules", ":model_hooks", ":garak_cartridge"],
        files = ["scripts/tests/garak/six_organ_test_support.py", "artifacts/garak_splits_bundle.json", "artifacts/garak_public_spotchecks_08b.json"],
        bins = _CLI + ["PORTIA_GARAK_SCORE_BIN"],
    ),
    "gpu_sync": dict(
        modules = ["gpu_sync/test_*.py"], deps = [":wheelhouse_overlay"],
        files = ["uv.lock", "scripts/package_portable_linux_bins.sh"],
    ),
    "hf_release": dict(modules = ["hf_release/test_*.py"], deps = [":hf_release_modules"]),
    "inkling": dict(
        modules = ["inkling/**/test_*.py"], exclude = ["inkling/test_visit48_and_stdio.py"],
        deps = _INKLING + [":inkling_stdio", ":inkling_xray", ":stage_forward_modules"],
        files = ["scripts/tests/inkling/fixtures.py", "deploy/inkling_worker/verify_env.py"], bins = _CLI,
    ),
    "inkling_xray": dict(
        modules = ["inkling/test_visit48_and_stdio.py"], deps = _INKLING + [
            ":inkling_stdio", ":inkling_xray", ":stage_forward_modules", ":flight_workbench",
        ],
        files = ["scripts/tests/inkling/fixtures.py"], bins = _CLI,
    ),
    "lab_bridge": dict(
        modules = ["lab_bridge/test_*.py"], deps = _WORKBENCH + [
            ":inkling_lab", ":inkling_worker", ":inkling_xray", _SQL_TOKENIZER,
            "//crates/foundation/portia-core:tml_v0_source",
        ],
        files = _PLAN, bins = _CLI,
    ),
    "mech_interp": dict(
        modules = ["mech_interp/test_*.py"], deps = _WORKBENCH + [
            ":sql_organ_modules", _SQL_TOKENIZER, "//crates/worlds/portia-wsm:placement_study_fixtures",
        ],
        files = _RUST_PLAN + [
            "scripts/tests/mech_interp/fixtures/wire.py", "scripts/tests/mech_interp/test_operational_replay.py",
            "scripts/mech_interp/diagonal_scanner.py",
        ] + _MECH_INTERP_IMPORTED_SOURCES,
        bins = _CLI,
    ),
    "package_boundaries": dict(
        modules = ["test_package_boundaries.py"], deps = [":python_tree", "//build/rust:python_suite_definitions", ":deepswe_split"],
    ),
    "portia_schemas": dict(
        modules = ["portia_schemas/test_*.py"], deps = _FIT + [
            ":shipped_08b_base_cartridge", ":example_databases", _SQL_TOKENIZER,
        ],
        files = _RUST_PLAN + ["artifacts/nursery_bank/eval_development_12n.json"],
        bins = _CLI + ["PORTIA_LAB_BIN"],
    ),
    "qwen_http": dict(
        modules = ["qwen_http/test_*.py"],
        deps = _QWEN + [":qwen_http", ":sql_tokenizer_fixture", "//crates/worlds/portia-lab:oracle_phase_bank_builder"],
        files = ["artifacts/*cartridge*.json"],
    ),
    "qwen_worker": dict(
        modules = ["test_qwen_worker_*.py"], deps = _QWEN + [":qwen_stdio"],
        files = ["artifacts/*cartridge*.json"],
        bins = _CLI,
    ),
    "reproduction": dict(
        modules = ["reproduction/test_*.py"], deps = [":hf_release_modules"], files = ["notebooks/reproduce_evals.ipynb"],
    ),
    "stage_sparse": dict(modules = ["circuit_gpu_fitter/stage_sparse/test_*.py"], deps = _FIT),
    "tensor_vm": dict(
        modules = ["tensor_vm/test_*.py"],
        exclude = [
            "tensor_vm/test_batched_raw_tokens.py",
            "tensor_vm/test_tensor_vm_fastpath.py",
            "tensor_vm/test_tensor_vm_parity.py",
            "tensor_vm/test_tensor_vm_wsm_seam.py",
        ],
        deps = _QWEN,
        bins = _TENSOR_VM,
    ),
    "tensor_vm_batched_raw": dict(
        modules = ["tensor_vm/test_batched_raw_tokens.py"], deps = _QWEN,
        files = _TENSOR_VM_QWEN_FIXTURES, bins = _TENSOR_VM,
    ),
    "tensor_vm_fastpath": dict(
        modules = ["tensor_vm/test_tensor_vm_fastpath.py"], deps = _QWEN,
        files = _TENSOR_VM_VOCAB, bins = _TENSOR_VM,
    ),
    "tensor_vm_parity": dict(
        modules = ["tensor_vm/test_tensor_vm_parity.py"], deps = _QWEN,
        files = _TENSOR_VM_QWEN_FIXTURES, bins = _TENSOR_VM,
    ),
    "tensor_vm_wsm": dict(
        modules = ["tensor_vm/test_tensor_vm_wsm_seam.py"],
        files = _TENSOR_VM_VOCAB, bins = _TENSOR_VM + ["PORTIA_WSM_BIN"],
    ),
    "wsm_deflation": dict(
        modules = ["wsm_deflation/test_*.py"], deps = _FIT + [
            ":qwen_stdio", ":inkling_worker", ":stage_forward_fixture", ":sql_tokenizer_fixture", _SQL_TOKENIZER,
        ], bins = _CLI,
    ),
    "wsm_lenses": dict(
        modules = ["wsm_lenses/**/test_*.py"], deps = _WORKBENCH + [
            ":garak_modules", ":lens_modules", "//crates/compiler/portia-compiler:topic_fence_readouts",
        ],
        files = _PLAN, bins = _CLI,
    ),
    "wsm_mux": dict(
        modules = ["wsm_mux/test_*.py"], deps = _QWEN + [":inkling_worker", ":stage_forward_modules", ":cavalry_modules"],
        files = ["scripts/mech_interp/scopes/head_and_patchscope/*.py"],
    ),
    "wsm_notebooks": dict(modules = ["wsm_notebooks/test_*.py"], files = ["scripts/wsm_notebooks/**/*.py"]),
    "wind_tunnel": dict(
        modules = ["wind_tunnel/test_*.py"],
        deps = _COMMON + [":cavalry_modules", ":stage_forward_modules", ":wheelhouse_overlay"],
        files = ["scripts/package_portable_linux_bins.sh"],
    ),
    "wsm_cavalry": dict(
        modules = ["wsm_cavalry/test_*.py"],
        deps = _COMMON + [":cavalry_modules", ":wheelhouse_overlay"],
        files = ["scripts/package_portable_linux_bins.sh"],
    ),
}
