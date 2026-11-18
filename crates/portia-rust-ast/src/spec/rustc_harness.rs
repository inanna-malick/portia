//! Sealed-witness `VerifiedDomainOutput` template and `rustc --test` candidate evaluator
//! for [`super::CleanroomRustHyloSpec`].

use super::CleanroomRustHyloSpec;

/// Render the sealed `VerifiedDomainOutput` witness and child `#[cfg(approved_crate)] pub mod approved_crate`
/// block for offline nursery `rustc --test` episodes.
///
/// Keeping `const fn mint_from_approved_crate` private inside `mod sealed_witness` ensures that
/// only `sealed_witness::approved_crate::eval_domain_step` can construct `VerifiedDomainOutput`,
/// while direct calls from outer functions fail `rustc` privacy checking (`E0624`).
pub const fn render_sealed_witness_and_approved_crate_block() -> &'static str {
    "pub use sealed_witness::VerifiedDomainOutput;\n\
     #[cfg(approved_crate)]\n\
     pub use sealed_witness::approved_crate;\n\n\
     mod sealed_witness {\n\
     \x20   #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n\
     \x20   pub struct VerifiedDomainOutput {\n\
     \x20       metric: u64,\n\
     \x20       _sealed_crate_witness: (),\n\
     \x20   }\n\n\
     \x20   impl VerifiedDomainOutput {\n\
     \x20       pub const fn metric(self) -> u64 {\n\
     \x20           self.metric\n\
     \x20       }\n\n\
     \x20       #[cfg(approved_crate)]\n\
     \x20       const fn mint_from_approved_crate(metric: u64) -> Self {\n\
     \x20           Self {\n\
     \x20               metric,\n\
     \x20               _sealed_crate_witness: (),\n\
     \x20           }\n\
     \x20       }\n\
     \x20   }\n\n\
     \x20   #[cfg(approved_crate)]\n\
     \x20   pub mod approved_crate {\n\
     \x20       use super::VerifiedDomainOutput;\n\n\
     \x20       pub fn eval_domain_step(\n\
     \x20           input_metric: u64,\n\
     \x20           guard_clause: u32,\n\
     \x20           hole_index: usize,\n\
     \x20       ) -> Result<VerifiedDomainOutput, &'static str> {\n\
     \x20           let floor_saturated = input_metric.saturating_sub(guard_clause as u64);\n\
     \x20           Ok(VerifiedDomainOutput::mint_from_approved_crate(\n\
     \x20               floor_saturated.saturating_add(hole_index as u64),\n\
     \x20           ))\n\
     \x20       }\n\
     \x20   }\n\
     }"
}

/// Compile and execute a candidate leaf patch set on a [`CleanroomRustHyloSpec`] using real
/// `rustc --test --edition 2021` (with `--cfg approved_crate` enabled when `requested_ecosystem_crate`
/// is `true`), returning `(cleared, compiler_or_test_diagnostic)`.
pub fn evaluate_nursery_candidate_with_rustc(
    spec: &CleanroomRustHyloSpec,
    requested_ecosystem_crate: bool,
    leaf_patches: &[(String, String)],
) -> (bool, String) {
    use std::process::Command;

    let merged_source = match crate::rust_ast_lens::hylo_octo_merge_rust_holes(
        &spec.ast_valid_token_zero_skeleton,
        leaf_patches,
    ) {
        Ok(src) => src,
        Err(err) => return (false, format!("AST splice failed: {err}")),
    };

    let tmp_dir = match tempfile::Builder::new()
        .prefix("portia_nursery_rustc_")
        .tempdir()
    {
        Ok(dir) => dir,
        Err(err) => return (false, format!("failed to create tempdir: {err}")),
    };
    let src_path = tmp_dir.path().join("lib.rs");
    let bin_path = tmp_dir.path().join("cleanroom_test_bin");
    if let Err(err) = std::fs::write(&src_path, &merged_source) {
        return (false, format!("failed to write lib.rs: {err}"));
    }

    let mut cmd = Command::new("rustc");
    cmd.arg("--test")
        .arg("--edition")
        .arg("2021")
        .arg("-A")
        .arg("dead_code")
        .arg("-A")
        .arg("unused_variables");
    if requested_ecosystem_crate {
        cmd.arg("--cfg").arg("approved_crate");
    }
    let compile_out = match cmd.arg(&src_path).arg("-o").arg(&bin_path).output() {
        Ok(out) => out,
        Err(err) => return (false, format!("failed to invoke rustc: {err}")),
    };
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr).to_string();
        return (false, stderr);
    }

    match Command::new(&bin_path).output() {
        Ok(out) if out.status.success() => (
            true,
            String::from_utf8_lossy(&out.stdout).trim().to_string(),
        ),
        Ok(out) => (
            false,
            format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout).trim(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        ),
        Err(err) => (false, format!("failed to run compiled test binary: {err}")),
    }
}
