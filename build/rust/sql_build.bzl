"""Build and run portia-sql's grammar verifier and bounded grammar generator."""

load("@prelude//:rules.bzl", "rust_binary")

def _generate_grammar(ctx):
    # The build script reads the core three ancestors above the real manifest.
    # Referencing the two original source artifacts preserves that relationship.
    grammar = ctx.actions.declare_output("generated/bounded_read.lark")
    ctx.actions.run(
        cmd_args(ctx.attrs.program[RunInfo], hidden = [ctx.attrs.core]),
        env = {
            "CARGO_MANIFEST_DIR": cmd_args(ctx.attrs.manifest, parent = 1),
            "OUT_DIR": cmd_args(grammar.as_output(), parent = 1),
        },
        category = "generate_sql_grammar",
        allow_cache_upload = True,
    )
    out_dir = ctx.actions.symlinked_dir("OUT_DIR", {"bounded_read.lark": grammar})
    return [DefaultInfo(default_output = out_dir)]

_sql_grammar = rule(
    impl = _generate_grammar,
    attrs = {
        "program": attrs.exec_dep(providers = [RunInfo]),
        "core": attrs.source(),
        "manifest": attrs.source(),
    },
)

def sql_build_script(_sources):
    rust_binary(
        name = "sql_build_script",
        crate = "build_script_build",
        crate_root = "build.rs",
        srcs = [
            "build.rs",
            "src/grammar_trie/lark/scoped_rules/bounded_layout.rs",
        ],
        edition = "2021",
        deps = [
            "third_party//:llguidance-build",
            "third_party//:memchr-build",
            "third_party//:serde_json-build",
        ],
    )
    _sql_grammar(
        name = "sql_out_dir",
        program = ":sql_build_script",
        manifest = "Cargo.toml",
        core = "root//:portable_sql_expr_core",
    )
