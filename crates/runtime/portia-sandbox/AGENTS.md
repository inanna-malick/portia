# portia-sandbox

Transactional jj/git workspaces and guest execution. Depend on `portia-core` for shared VCS identifiers and patch evidence, never on the Exo VM or its scheduler.

- `guest_exec/dispatch.rs` shares operation dispatch across stdio and in-process ports; `standalone_vcs/materialize/{git_store,copy_tree}.rs` isolate Git storage from validated tree copying.
- `src/types.rs`: validated actor IDs and paths, workspace leases, and operation requests.
- `src/error.rs`: recoverable `GuestToolError` on the wire; `SandboxError` for transport, storage and invariant failures. The caller decides how to present either.
- `src/sandbox/guest_protocol.rs`, `guest_wire.rs`, `guest_client.rs`: typed operations, bounded length-prefixed frames, and cancellable local/container subprocess transport.
- `src/sandbox/guest_exec/`: the shared stdio and in-process executor. Keep process-group cancellation, read limits, path validation, and Python session reset identical for both ports.
- `guest_exec/read_rg/scope.rs` extracts Python/Rust breadcrumbs (at most 240 bytes). Optional scope metadata must not reduce the raw Read or numbered pin range. `guest_exec/edit/hint.rs` caps fuzzy search at 200,000 line operations and keeps the mismatching line visible in a 400-character snippet.
- `guest_exec/read_rg/page.rs` fits complete display lines, escaped headers and the actual continuation in 32 KiB without shortening numbered pins. Unpageable metadata returns a recoverable error without a cursor. Only the displayed directory listing escapes entry names.
- Verification consumes runner records as pipes drain, independent of diagnostic clipping and disk writes. If a runner needs execution evidence and oversized records leave it unknown, Commit reports `verification inconclusive`; it never reparses a preview. A distilled diagnostic names a log only after successful publication.
- `guest_exec/run_cmd/log.rs` publishes the physical convenience log only for an untracked path. Refreshing it requires both an actor-control receipt and matching executor-private file identity; after restart an existing log stays untouched. Read marks missing source newlines using the git-diff convention, independent of display clipping.
- `guest_exec/run_cmd/test_output.rs` reduces large pytest, unittest and cargo-test logs before generic previews; `.exo_spill/last_cmd.log` holds complete stdout followed by stderr in the active workspace. Each capture spool is capped at 256 MiB while draining. Generic Bash previews use the actual stream edges. Spill failure must preserve parsed execution evidence and the command result so checkpoint verification, Bash lease checks and Commit rollback still run.
- `guest_exec/standalone_vcs/`: disposable-directory witnesses, staging/fork, reset, patch export and replay archives. Never mutate VCS state without verifying ownership.
- `guest_exec/vcs_jj/{mod,snapshot,diff_and_patch,rewind,branches,finalize_git}.rs`: native jj/git transactions, snapshots, tree diffs, checkout and finalization. No external jj/git process in the executor.
- `src/sandbox/jj_dag/{mod,actors,trees,checkpoints,branches}.rs`: port-parametric actor workspaces, sealed checkpoints, rewind floors, and DAG operations.
- `src/sandbox/combinators.rs`: leased reads, edits, commands, timeout rollback and verification receipts. Exo dispatch and channel tagging belong in `portia-exo`.
- `src/bin/portia_exo_guest.rs`: the `portia-exo-guest` CLI and framed stdio entrypoint; build with `-p portia-sandbox --bin portia-exo-guest`.
- `tests/`: wire/process-group, dirty-worktree/op-log, Bash/Python patch-export, and standalone guest CLI suites. Run `cargo test -p portia-sandbox` inside `nix-shell`.

Keep the guest wire and persisted-state formats compatible. Preserve safe Rust and exhaustive error handling; see `docs/EXO_ARCHITECTURE_DECISIONS.md` (ADR-02, 05, 09, 14).
