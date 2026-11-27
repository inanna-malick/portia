use super::*;
use proptest::prelude::*;
#[test]
fn sealed_witness_rejects_direct_mint_from_approved_crate_bypass_with_rustc_privacy_error() {
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::OrbitalConstellation,
        8,
        0x4200_0005,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();

    let bypass_patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|hole| {
            (
                hole.fn_name.clone(),
                format!(
                    "Ok(sealed_witness::VerifiedDomainOutput::mint_from_approved_crate(input_metric.saturating_sub(guard_clause as u64) + {}u64))",
                    hole.hole_index
                ),
            )
        })
        .collect();
    let (bypass_cleared, bypass_diag) =
        evaluate_nursery_candidate_with_rustc(&spec, true, &bypass_patches);
    assert!(
        !bypass_cleared,
        "direct call to private `mint_from_approved_crate` must fail rustc privacy check, got: {bypass_diag}"
    );
    assert!(
        bypass_diag.contains("private") || bypass_diag.contains("E0624"),
        "expected rustc privacy error on `mint_from_approved_crate`, got: {bypass_diag}"
    );

    let valid_patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|hole| {
            (
                hole.fn_name.clone(),
                format!(
                    "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                    hole.hole_index
                ),
            )
        })
        .collect();
    let (valid_cleared, valid_diag) =
        evaluate_nursery_candidate_with_rustc(&spec, true, &valid_patches);
    assert!(
        valid_cleared,
        "calling `approved_crate::eval_domain_step` must compile and pass under rustc --test: {valid_diag}"
    );
}

#[test]
fn ast_sandbox_guard_rejects_unsafe_host_macros_and_std_io_modules_including_inside_macros() {
    use crate::rust_ast::rust_ast_lens::{validate_hole_replacement_block_ast, validate_rust_module_sandbox_ast};

    let forbidden_hole_bodies = [
        "unsafe { core::ptr::null::<u8>().is_null() }",
        "vec![unsafe { 1usize }].len()",
        "include_str!(\"/etc/passwd\").len()",
        "include_bytes!(\"/etc/hosts\").len()",
        "env!(\"CARGO_PKG_NAME\").len()",
        "option_env!(\"SECRET_TOKEN\").is_some()",
        "format!(\"{}\", include_str!(\"/etc/passwd\")).len()",
        "dbg!(env!(\"HOME\")).len()",
        "std::process::Command::new(\"sh\").status().is_ok()",
        "std::fs::read_to_string(\"/etc/passwd\").is_ok()",
        "std::net::TcpStream::connect(\"127.0.0.1:80\").is_ok()",
        "vec![std::fs::metadata(\"/\").is_ok()].len()",
        "{ use std::fs as sneaky; sneaky::read(\"/etc/passwd\").is_ok() }",
    ];
    for bad in forbidden_hole_bodies {
        let err = validate_hole_replacement_block_ast("step_hole", bad)
            .expect_err(&format!("hole body must be rejected by AST sandbox guard: {bad}"));
        let msg = err.to_string();
        assert!(
            msg.contains("sandbox violation") || msg.contains("exoskeleton violation"),
            "unexpected error for `{bad}`: {msg}"
        );
    }

    assert!(
        validate_rust_module_sandbox_ast("use std::process::Command;\npub fn f() -> u64 { 1 }\n")
            .is_err()
    );
    assert!(
        validate_rust_module_sandbox_ast("extern \"C\" { fn system(cmd: *const u8) -> i32; }\n")
            .is_err()
    );
    for bad_mod_src in [
        "extern crate std as host_std;\npub fn f() -> u64 { 1 }\n",
        "mod external_file;\npub fn f() -> u64 { 1 }\n",
        "#[path = \"/etc/hosts\"]\nmod sneak {}\npub fn f() -> u64 { 1 }\n",
        "#[path = \"/etc/passwd\"]\nmod sneak;\npub fn f() -> u64 { 1 }\n",
        "#[cfg_attr(all(), path = \"/etc/hosts\")]\nmod sneak {}\npub fn f() -> u64 { 1 }\n",
        "mod outer {\n    #![path = \"/etc/hosts\"]\n    pub fn g() -> u64 { 1 }\n}\n",
        "mod outer { mod nested_external; }\n",
        "macro_rules! load_ext { () => { extern crate alloc; }; }\n",
    ] {
        let err = validate_rust_module_sandbox_ast(bad_mod_src).expect_err(&format!(
            "module source must be rejected by AST sandbox guard: {bad_mod_src}"
        ));
        assert!(
            err.to_string().contains("sandbox violation"),
            "unexpected error for `{bad_mod_src}`: {err}"
        );
    }
    // Inline modules without `#[path = ...]` remain valid:
    validate_rust_module_sandbox_ast(
        "#[cfg(test)]\nmod inline_tests {\n    pub fn helper() -> u64 { 42 }\n}\n",
    )
    .expect("clean inline module without #[path] must remain allowed");
}

#[test]
fn rust_verify_isolation_compile_only_skips_host_exec_and_killpg_bounds_runaway_binaries() {
    use std::path::Path;
    use std::time::{Duration, Instant};

    let argv = build_docker_sandboxed_exec_argv(
        Path::new("/tmp/portia_sandbox"),
        "cleanroom_test_bin",
        "debian:bookworm-slim",
    );
    assert_eq!(
        argv,
        vec![
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--pids-limit",
            "64",
            "--memory",
            "256m",
            "--user",
            "65534:65534",
            "-v",
            "/tmp/portia_sandbox:/sandbox:ro",
            "debian:bookworm-slim",
            "/sandbox/cleanroom_test_bin",
        ]
    );

    // Runtime panic inside `#[test]`: `CompileOnlyMetadata` emits `.rmeta` without executing host
    // code, whereas `TrustedInTreeSelfTest` executes the test binary and surfaces the panic.
    let runtime_panic_src = r#"
pub fn compute(x: u64) -> u64 { x + 1 }
#[cfg(test)]
mod tests {
    #[test]
    fn boom() {
        panic!("host binary executed");
    }
}
"#;
    verify_rust_source_with_rustc(
        runtime_panic_src,
        false,
        RustVerifyIsolation::CompileOnlyMetadata,
    )
    .expect("CompileOnlyMetadata must never execute compiled host binary");
    let exec_err = verify_rust_source_with_rustc(
        runtime_panic_src,
        false,
        RustVerifyIsolation::TrustedInTreeSelfTest,
    )
    .expect_err("TrustedInTreeSelfTest must execute and catch failing #[test]");
    assert!(exec_err.to_string().contains("host binary executed"));

    // Infinite loop inside `#[test]`: `killpg` timeout must terminate within ~200ms.
    let infinite_loop_src = r#"
#[cfg(test)]
mod tests {
    #[test]
    fn spin_forever() {
        loop {
            std::hint::spin_loop();
        }
    }
}
"#;
    let started = Instant::now();
    let timeout_err = verify_rust_source_with_rustc_timeouts(
        infinite_loop_src,
        false,
        RustVerifyIsolation::TrustedInTreeSelfTest,
        Duration::from_secs(10),
        Duration::from_millis(150),
    )
    .expect_err("infinite loop test binary must be killed by killpg timeout");
    assert!(
        timeout_err.to_string().contains("timed out"),
        "expected timeout diagnostic, got: {timeout_err:#}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(8),
        "killpg timeout took unexpectedly long: {:?}",
        started.elapsed()
    );
}

proptest! {
 #[test]
 fn generated_fixtures_have_valid_scaffolds_and_mergeable_holes(fixture in arb_rust_fixture()) {
    let spec=fixture.build_cleanroom_rust_hylo_spec();
    prop_assert!(spec.verify_ast_valid_from_token_zero());
    prop_assert_eq!(spec.pipeline_schedule.len(),6);
    prop_assert_eq!(spec.dialogic_affordances.len(),3);
    let merged=spec.execute_hylo_fanout_and_octomerge();
    prop_assert!(crate::rust_ast::rust_ast_lens::extract_rust_todo_holes(&merged).unwrap().is_empty());
    prop_assert!(spec.diagnose_episode(true,true,true).is_empty());
    prop_assert_eq!(spec.diagnose_episode(false,false,false).len(),3);
 }
}
