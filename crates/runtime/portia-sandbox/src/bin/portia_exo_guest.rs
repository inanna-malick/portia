//! Thin static-musl container guest binary entrypoint (`ADR-09`).
//!
//! Mounted read-only at `/opt/exo/bin/portia-exo-guest` inside `DeepSWE` task containers.
//! Supports three one-shot pure-Rust VCS CLI subcommands (`preinit-reset`, `export-clean-patch`,
//! `archive-replay`) and defaults to the `4`-byte BE length-prefixed `GuestEnvelope` /
//! `GuestReplyEnvelope` stdio daemon when invoked with no subcommand.

use std::process::ExitCode;

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(code) = portia_sandbox::sandbox::try_run_guest_one_shot_cli(&raw_args) {
        return code;
    }
    portia_sandbox::sandbox::run_guest_stdio_main()
}
