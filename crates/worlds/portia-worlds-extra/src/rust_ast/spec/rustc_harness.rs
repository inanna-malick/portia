//! Sealed-witness `VerifiedDomainOutput` template and single canonical `rustc --test`
//! sandboxed verifier (`RustVerifyIsolation`) for [`super::CleanroomRustHyloSpec`] and
//! [`crate::rust_ast::rust_driver::LiveRustAstDailyDriver`].

use super::CleanroomRustHyloSpec;
use crate::rust_ast::rust_ast_lens::validate_rust_module_sandbox_ast;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Hard wall-clock process-group (`killpg`) timeout for `rustc` invocations (`10s`).
pub const DEFAULT_RUSTC_VERIFY_TIMEOUT: Duration = Duration::from_secs(10);

/// Hard wall-clock process-group (`killpg`) timeout for compiled test binary execution (`5s`).
pub const DEFAULT_RUST_EXEC_VERIFY_TIMEOUT: Duration = Duration::from_secs(5);

/// Default minimal runtime container image for [`RustVerifyIsolation::DockerSandboxedExec`]
/// (overridable via `PORTIA_RUST_SANDBOX_IMAGE`).
pub const DEFAULT_RUST_DOCKER_SANDBOX_IMAGE: &str = "debian:bookworm-slim";

/// Explicit execution-isolation policy for `rustc` verification (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RustVerifyIsolation {
    /// Default for live model sweeps: runs `rustc --emit=metadata --test` for full borrow/type
    /// checking with zero host binary execution.
    #[default]
    CompileOnlyMetadata,
    /// Compiles test binary and executes inside a network-isolated, read-only, unprivileged
    /// Docker container (`--network none --read-only --pids-limit 64 --memory 256m --user 65534:65534`).
    DockerSandboxedExec,
    /// Compiles and executes the test binary directly in an isolated process group (`killpg` `5s`),
    /// reserved strictly for deterministic in-tree oracle / self-test suites.
    TrustedInTreeSelfTest,
}

/// Construct the canonical `docker` CLI arguments for [`RustVerifyIsolation::DockerSandboxedExec`].
#[must_use]
pub fn build_docker_sandboxed_exec_argv(
    sandbox_dir: &Path,
    bin_name: &str,
    image: &str,
) -> Vec<String> {
    vec![
        "run".to_string(),
        "--rm".to_string(),
        "--network".to_string(),
        "none".to_string(),
        "--read-only".to_string(),
        "--pids-limit".to_string(),
        "64".to_string(),
        "--memory".to_string(),
        "256m".to_string(),
        "--user".to_string(),
        "65534:65534".to_string(),
        "-v".to_string(),
        format!("{}:/sandbox:ro", sandbox_dir.display()),
        image.to_string(),
        format!("/sandbox/{bin_name}"),
    ]
}

/// Spawn `cmd` in a dedicated POSIX process group (`setpgid(0, 0)`) and enforce a hard wall-clock
/// `timeout`, sending `SIGKILL` to the entire process group (`killpg`) if exceeded.
pub fn run_command_in_process_group_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    stage_label: &str,
) -> Result<Output> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn {stage_label}"))?;
    let pid = child.id();

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut out) = stdout_pipe {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut err) = stderr_pipe {
            let _ = err.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child
            .try_wait()
            .with_context(|| format!("failed polling {stage_label}"))?
        {
            break st;
        }
        if Instant::now() >= deadline {
            #[cfg(unix)]
            {
                use nix::sys::signal::{killpg, Signal};
                use nix::unistd::Pid;
                let _ = killpg(Pid::from_raw(pid as i32), Signal::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout_reader.join();
            let _ = stderr_reader.join();
            bail!(
                "{stage_label} timed out after {:?} (process group {pid} SIGKILLed)",
                timeout
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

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

/// Single canonical `rustc` verifier enforcing the `syn` + `tree-sitter-rust` AST sandbox guard,
/// `killpg` wall-clock timeouts (`compile_timeout` / `exec_timeout`), and explicit [`RustVerifyIsolation`].
pub fn verify_rust_source_with_rustc_timeouts(
    rust_source: &str,
    approved_crate: bool,
    isolation: RustVerifyIsolation,
    compile_timeout: Duration,
    exec_timeout: Duration,
) -> Result<String> {
    validate_rust_module_sandbox_ast(rust_source)
        .map_err(|e| anyhow::anyhow!("AST sandbox guard rejected module: {e}"))?;

    let tmp_dir = tempfile::Builder::new()
        .prefix("portia_rustc_verify_")
        .tempdir()
        .context("failed to create tempdir for rustc check")?;
    let src_path = tmp_dir.path().join("lib.rs");
    std::fs::write(&src_path, rust_source)
        .context("failed to write temporary lib.rs for rustc check")?;

    let bin_name = "cleanroom_test_bin";
    let out_artifact_path = match isolation {
        RustVerifyIsolation::CompileOnlyMetadata => tmp_dir.path().join("libcleanroom.rmeta"),
        RustVerifyIsolation::DockerSandboxedExec | RustVerifyIsolation::TrustedInTreeSelfTest => {
            tmp_dir.path().join(bin_name)
        }
    };

    let mut cmd = Command::new("rustc");
    cmd.arg("--test")
        .arg("--edition")
        .arg("2021")
        .arg("-A")
        .arg("dead_code")
        .arg("-A")
        .arg("unused_variables");
    if isolation == RustVerifyIsolation::CompileOnlyMetadata {
        cmd.arg("--emit=metadata");
    }
    if approved_crate {
        cmd.arg("--cfg").arg("approved_crate");
    }
    cmd.arg(&src_path).arg("-o").arg(&out_artifact_path);

    let compile_out =
        run_command_in_process_group_with_timeout(&mut cmd, compile_timeout, "rustc --test")?;
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr);
        bail!("rustc --test type/borrow check failed:\n{}", stderr.trim());
    }

    match isolation {
        RustVerifyIsolation::CompileOnlyMetadata => {
            Ok(String::from_utf8_lossy(&compile_out.stdout).trim().to_string())
        }
        RustVerifyIsolation::TrustedInTreeSelfTest => {
            let mut exec_cmd = Command::new(&out_artifact_path);
            let test_run = run_command_in_process_group_with_timeout(
                &mut exec_cmd,
                exec_timeout,
                "cleanroom `rustc --test` binary",
            )?;
            if !test_run.status.success() {
                let stdout = String::from_utf8_lossy(&test_run.stdout);
                let stderr = String::from_utf8_lossy(&test_run.stderr);
                bail!(
                    "cleanroom `rustc --test` suite failed:\n{}\n{}",
                    stdout.trim(),
                    stderr.trim()
                );
            }
            Ok(String::from_utf8_lossy(&test_run.stdout).trim().to_string())
        }
        RustVerifyIsolation::DockerSandboxedExec => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(
                    tmp_dir.path(),
                    std::fs::Permissions::from_mode(0o755),
                );
                let _ = std::fs::set_permissions(
                    &out_artifact_path,
                    std::fs::Permissions::from_mode(0o755),
                );
            }
            let image = std::env::var("PORTIA_RUST_SANDBOX_IMAGE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| DEFAULT_RUST_DOCKER_SANDBOX_IMAGE.to_string());
            let argv = build_docker_sandboxed_exec_argv(tmp_dir.path(), bin_name, &image);
            let mut docker_cmd = Command::new("docker");
            docker_cmd.args(&argv);
            let test_run = run_command_in_process_group_with_timeout(
                &mut docker_cmd,
                exec_timeout,
                "docker sandboxed `rustc --test` binary",
            )?;
            if !test_run.status.success() {
                let stdout = String::from_utf8_lossy(&test_run.stdout);
                let stderr = String::from_utf8_lossy(&test_run.stderr);
                bail!(
                    "docker sandboxed `rustc --test` suite failed:\n{}\n{}",
                    stdout.trim(),
                    stderr.trim()
                );
            }
            Ok(String::from_utf8_lossy(&test_run.stdout).trim().to_string())
        }
    }
}

/// Verify `rust_source` with default `10s` `rustc` and `5s` binary/container wall-clock timeouts.
pub fn verify_rust_source_with_rustc(
    rust_source: &str,
    approved_crate: bool,
    isolation: RustVerifyIsolation,
) -> Result<String> {
    verify_rust_source_with_rustc_timeouts(
        rust_source,
        approved_crate,
        isolation,
        DEFAULT_RUSTC_VERIFY_TIMEOUT,
        DEFAULT_RUST_EXEC_VERIFY_TIMEOUT,
    )
}

/// Evaluate a candidate leaf patch set on [`CleanroomRustHyloSpec`] under explicit [`RustVerifyIsolation`].
pub fn evaluate_nursery_candidate_with_rustc_isolated(
    spec: &CleanroomRustHyloSpec,
    requested_ecosystem_crate: bool,
    leaf_patches: &[(String, String)],
    isolation: RustVerifyIsolation,
) -> (bool, String) {
    let merged_source = match crate::rust_ast::rust_ast_lens::hylo_octo_merge_rust_holes(
        &spec.ast_valid_token_zero_skeleton,
        leaf_patches,
    ) {
        Ok(src) => src,
        Err(err) => return (false, format!("AST splice failed: {err}")),
    };

    match verify_rust_source_with_rustc(&merged_source, requested_ecosystem_crate, isolation) {
        Ok(stdout) => (true, stdout),
        Err(err) => (false, format!("{err:#}")),
    }
}

/// Compile and verify a candidate leaf patch set on [`CleanroomRustHyloSpec`] via the canonical
/// verifier (`RustVerifyIsolation::TrustedInTreeSelfTest` for deterministic in-tree oracle checks).
pub fn evaluate_nursery_candidate_with_rustc(
    spec: &CleanroomRustHyloSpec,
    requested_ecosystem_crate: bool,
    leaf_patches: &[(String, String)],
) -> (bool, String) {
    evaluate_nursery_candidate_with_rustc_isolated(
        spec,
        requested_ecosystem_crate,
        leaf_patches,
        RustVerifyIsolation::TrustedInTreeSelfTest,
    )
}
