//! Thin static-musl container guest binary entrypoint (`ADR-09`).
//!
//! Mounted read-only at `/opt/exo/bin/portia-exo-guest` inside `DeepSWE` task containers and
//! driven over `4`-byte BE length-prefixed `GuestEnvelope` / `GuestReplyEnvelope` stdio frames.

use std::process::ExitCode;

fn main() -> ExitCode {
    portia_exo::sandbox::run_guest_stdio_main()
}
