//! Real `portia-exo-guest` binary stdio pipe framing, `8`-way `> 256 KiB` concurrent request +
//! interleaved `stderr` ring isolation, CRLF-preserving `Edit` + `old == new` rejection, and
//! `< 100 ms` `process_group(0)` `SIGKILL` (`killpg`) cancellation suite (`ADR-09`).

use portia_sandbox::sandbox::{
    decode_guest_frame, encode_guest_frame, read_guest_frame_async, SubprocessGuestClient,
    GuestBashRequest, GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest,
    DEFAULT_BASH_MAX_INLINE_LINES, DEFAULT_BASH_PREVIEW_EDGE_LINES, EDIT_CONTEXT_RADIUS_LINES,
    GUEST_PROTOCOL_VERSION, MAX_GUEST_FRAME_BYTES, MAX_OBSERVATION_BYTES,
    MAX_SINGLE_READ_LINE_BYTES,
};
use portia_sandbox::{
    ActorId, EditRequest, SandboxError, LineSpanSpec, GuestToolError, NonEmptyVec,
    ReadRequest, RgRequest, SingleFileEdit, WorkspaceRelPath,
};
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn guest_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_portia-exo-guest"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eight_concurrent_256kib_requests_with_interleaved_stderr_noise_have_zero_corruption() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws_dir = tmp.path().join("ws");
    std::fs::create_dir_all(&ws_dir).expect("mkdir ws");

    // Prepare 8 distinct `> 256 KiB` EchoFrame payloads (~300 KiB each) + verify `Read` budgets 300 KiB to <= 32 KiB.
    let mut expected_payloads = Vec::with_capacity(8);
    for slot in 0..8usize {
        let mut content = String::with_capacity(310 * 1024);
        let line_count = 4_200usize;
        for line_idx in 1..=line_count {
            content.push_str(&format!(
                "slot={slot:02} line={line_idx:05} payload=0123456789abcdef_GHIJKLMNOPQRSTUVWXYZ_0123456789\n"
            ));
        }
        assert!(content.len() > 256 * 1024);
        if slot == 0 {
            std::fs::write(ws_dir.join("blob_0.txt"), content.as_bytes()).expect("write blob_0");
        }
        expected_payloads.push(content);
    }

    // Wrap the real `portia-exo-guest` binary in a thin shell launcher that concurrently streams
    // > 16 KiB of interleaved `stderr` noise onto FD 2 while `exec`ing `portia-exo-guest` on FD 0/1/2.
    let wrapper_path = tmp.path().join("noisy_guest_launcher.sh");
    let real_bin = guest_bin_path();
    let wrapper_script = format!(
        "#!/bin/sh\n(i=0; while [ $i -lt 180 ]; do printf '[stderr-noise-%04d] abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz\\n' \"$i\" >&2; i=$((i+1)); done) &\nexec {:?} \"$@\"\n",
        real_bin.display().to_string()
    );
    std::fs::write(&wrapper_path, wrapper_script.as_bytes()).expect("write wrapper");
    std::fs::set_permissions(&wrapper_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod +x wrapper");

    let client = Arc::new(
        SubprocessGuestClient::spawn_local_guest_process(&wrapper_path, &ws_dir)
            .await
            .expect("spawn noisy portia-exo-guest"),
    );

    let mut handles = Vec::with_capacity(8);
    for (slot, expected_raw) in expected_payloads.into_iter().enumerate() {
        let c = Arc::clone(&client);
        let expected_bytes = expected_raw.into_bytes();
        handles.push(tokio::spawn(async move {
            let reply = c
                .exec_guest_op(GuestOp::EchoFrame {
                    payload: expected_bytes.clone(),
                })
                .await
                .expect("concurrent >256 KiB EchoFrame RPC");

            match reply {
                GuestOpReply::EchoFrame { payload } => {
                    assert!(payload.len() > 256 * 1024);
                    assert_eq!(payload, expected_bytes, "zero byte corruption on slot {slot}");
                }
                other => panic!("unexpected reply on slot {slot}: {other:?}"),
            }
        }));
    }

    for h in handles {
        h.await.expect("join concurrent task");
    }

    // Verify `GuestOp::Read` on the 300 KiB `blob_0.txt` strictly caps inline payload at <= 32 KiB
    // (`MAX_OBSERVATION_BYTES`) and advances `ReadContinuation` across pages!
    let read_300k = client
        .exec_guest_op(GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("blob_0.txt").expect("rel path"),
                lo: Some(1),
                hi: Some(4_200),
            }),
        }))
        .await
        .expect("Read 300 KiB file");
    match read_300k {
        GuestOpReply::ReadDone {
            excerpts,
            continuation,
        } => {
            assert_eq!(excerpts.len(), 1);
            assert!(
                excerpts[0].numbered_text.len() <= MAX_OBSERVATION_BYTES,
                "Read numbered_text ({}) exceeded MAX_OBSERVATION_BYTES ({MAX_OBSERVATION_BYTES})",
                excerpts[0].numbered_text.len()
            );
            let cont = continuation.expect("300 KiB Read must populate ReadContinuation");
            assert_eq!(cont.next_lo, excerpts[0].hi + 1);
            assert_eq!(cont.total_lines, 4_200);
        }
        other => panic!("expected paginated ReadDone, got {other:?}"),
    }

    // Allow background stderr writer to finish and verify bounded 8 KiB ring isolation.
    tokio::time::sleep(Duration::from_millis(25)).await;
    let stderr_ring = client.recent_stderr_lossy();
    assert!(!stderr_ring.is_empty(), "stderr ring should capture guest stderr noise");
    assert!(
        stderr_ring.len() <= 8 * 1024,
        "stderr ring ({}) must stay bounded at 8 KiB",
        stderr_ring.len()
    );

    client.shutdown().await.expect("clean guest shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_guard_reaps_sigterm_ignoring_process_group_under_100ms() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let late_file = tmp.path().join("late");
    let ready_file = tmp.path().join("ready");

    let client = Arc::new(
        SubprocessGuestClient::spawn_local_guest_process(&guest_bin_path(), tmp.path())
            .await
            .expect("spawn guest"),
    );

    let client_run = Arc::clone(&client);
    let mut cmd_fut = Box::pin(async move {
        client_run
            .exec_guest_op(GuestOp::RunCommand {
                program: "sh".to_string(),
                args: vec![
                    "-c".to_string(),
                    "trap '' TERM; touch ready; (trap '' TERM; sleep 10; touch late) & wait"
                        .to_string(),
                ],
                cwd: ".".to_string(),
                env: BTreeMap::new(),
                timeout_ms: 30_000,
                spill_limit_bytes: 0,
            })
            .await
    });

    // Poll `cmd_fut` until `ready` sentinel confirms the SIGTERM-ignoring process group is live.
    let wait_ready = async {
        while !ready_file.exists() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    };
    tokio::select! {
        res = &mut cmd_fut => panic!("sleep 10 exited prematurely: {res:?}"),
        () = wait_ready => {}
    }

    // Drop `cmd_fut` (`PendingRequestCancelGuard::drop`) and time full cancellation + live guest responsiveness!
    let cancel_started = Instant::now();
    drop(cmd_fut);

    let ping = client
        .exec_guest_op(GuestOp::Handshake {
            expected_version: GUEST_PROTOCOL_VERSION,
        })
        .await
        .expect("guest responsive immediately after cancel");
    let cancel_elapsed = cancel_started.elapsed();
    assert!(
        matches!(ping, GuestOpReply::Handshaken { .. }),
        "expected Handshaken after cancel"
    );
    assert!(
        cancel_elapsed < Duration::from_millis(100),
        "process-group cancel + guest roundtrip took {cancel_elapsed:?} (>= 100 ms)"
    );

    // Also verify built-in `timeout_ms` process-group `SIGKILL` reaper under 100 ms.
    let timeout_started = Instant::now();
    let timeout_reply = client
        .exec_guest_op(GuestOp::RunCommand {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                "trap '' TERM; (trap '' TERM; sleep 10; touch late) & wait".to_string(),
            ],
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 25,
            spill_limit_bytes: 0,
        })
        .await
        .expect("timed RunCommand");
    let timeout_elapsed = timeout_started.elapsed();
    assert!(
        timeout_elapsed < Duration::from_millis(100),
        "25ms timeout + killpg reaper took {timeout_elapsed:?} (>= 100 ms)"
    );
    match timeout_reply {
        GuestOpReply::CommandDone(out) => assert!(out.timed_out),
        other => panic!("expected CommandDone(timed_out=true), got {other:?}"),
    }

    assert!(!late_file.exists(), "reaped process group must never touch `late`");
    client.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn background_grandchild_inheriting_stdio_pipes_reaped_under_500ms_and_streams_spill() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let client = SubprocessGuestClient::spawn_local_guest_process(&guest_bin_path(), tmp.path())
        .await
        .expect("spawn guest");

    let started = Instant::now();
    let reply = client
        .exec_guest_op(GuestOp::RunCommand {
            program: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                "(sleep 30 >/dev/stdout 2>/dev/stderr) & echo parent_done".to_string(),
            ],
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 5_000,
            spill_limit_bytes: 32 * 1024,
        })
        .await
        .expect("background grandchild RunCommand");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "background-grandchild RunCommand took {elapsed:?} (>= 500 ms)"
    );
    match reply {
        GuestOpReply::CommandDone(out) => {
            assert!(!out.timed_out);
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout, "parent_done\n");
        }
        other => panic!("expected CommandDone, got {other:?}"),
    }

    // Verify streaming `.exo_spill_*` spills > spill_limit_bytes directly to disk with bounded preview.
    let spill_reply = client
        .exec_guest_op(GuestOp::RunCommand {
            program: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                "i=0; while [ $i -lt 2048 ]; do printf 'LINE_%04d_0123456789abcdef_GHIJKLMNOP\\n' \"$i\"; i=$((i+1)); done".to_string(),
            ],
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 10_000,
            spill_limit_bytes: 1024,
        })
        .await
        .expect("streaming spill RunCommand");
    match spill_reply {
        GuestOpReply::CommandDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            let spill_rel = out.stdout_spilled_path.expect("expected stdout_spilled_path");
            let on_disk = std::fs::read_to_string(tmp.path().join(&spill_rel)).expect("read spill");
            assert_eq!(on_disk.lines().count(), 2048);
            assert!(on_disk.starts_with("LINE_0000_"));
            assert!(on_disk.ends_with("LINE_2047_0123456789abcdef_GHIJKLMNOP\n"));
            assert!(out.stdout.contains("...[truncated "));
            assert!(out.stdout.len() < 2048);
        }
        other => panic!("expected spilled CommandDone, got {other:?}"),
    }

    client.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_8mib_guest_reply_returns_os_error_rapidly_and_preserves_pipe() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Write ~8.5 MiB (`86_000` lines * `104` bytes) so serialized `ReadDone` exceeds `MAX_GUEST_FRAME_BYTES` (8 MiB).
    let line = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456\n";
    let line_count = 86_000usize;
    let huge_body = line.repeat(line_count);
    assert!(huge_body.len() > MAX_GUEST_FRAME_BYTES);
    std::fs::write(tmp.path().join("huge.txt"), huge_body.as_bytes()).expect("write huge.txt");
    std::fs::write(tmp.path().join("small.txt"), b"hello_after_overflow\n").expect("write small.txt");

    let client = SubprocessGuestClient::spawn_local_guest_process(&guest_bin_path(), tmp.path())
        .await
        .expect("spawn guest");

    // 1. `Read` on > 8 MiB `huge.txt` MUST NOT crash with `OsError`: it shrinks `eff_hi` to fit
    //    within `MAX_GUEST_FRAME_BYTES / 2` and populates `continuation` cleanly!
    let read_huge = client
        .exec_guest_op(GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("huge.txt").expect("rel"),
                lo: Some(1),
                hi: Some(line_count),
            }),
        }))
        .await
        .expect("large Read must paginate via continuation without OsError");
    match read_huge {
        GuestOpReply::ReadDone {
            excerpts,
            continuation,
        } => {
            assert_eq!(excerpts.len(), 1);
            assert!(excerpts[0].hi >= 1 && excerpts[0].hi < line_count);
            assert!(excerpts[0].numbered_text.len() <= MAX_OBSERVATION_BYTES);
            let cont = continuation.expect("continuation cursor must be populated");
            assert_eq!(cont.next_lo, excerpts[0].hi + 1);
            assert_eq!(cont.total_lines, line_count);
        }
        other => panic!("expected paginated ReadDone, got {other:?}"),
    }

    // Also verify a single 600 KiB minified line truncates cleanly at <= 4 KiB (`MAX_SINGLE_READ_LINE_BYTES`).
    let minified = "x".repeat(600 * 1024);
    std::fs::write(tmp.path().join("minified.js"), minified.as_bytes()).expect("write minified");
    let read_min = client
        .exec_guest_op(GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("minified.js").expect("rel"),
                lo: Some(1),
                hi: Some(10),
            }),
        }))
        .await
        .expect("minified single-line Read must succeed cleanly");
    match read_min {
        GuestOpReply::ReadDone { excerpts, .. } => {
            assert_eq!(excerpts.len(), 1);
            assert!(excerpts[0].numbered_text.contains("...[line truncated at "));
            assert!(excerpts[0].numbered_text.len() <= MAX_SINGLE_READ_LINE_BYTES + 128);
            assert!(excerpts[0].numbered_text.len() <= MAX_OBSERVATION_BYTES);
        }
        other => panic!("expected clipped ReadDone, got {other:?}"),
    }

    // 2. Unspilled > 8 MiB `RunCommand` (`spill_limit_bytes: 0`) exercises `run_guest_stdio_main`'s
    //    wire-level `encode_guest_frame` `guest_frame_overflow` fallback rapidly while preserving the pipe!
    let started = Instant::now();
    let err = client
        .exec_guest_op(GuestOp::RunCommand {
            program: "cat".to_string(),
            args: vec!["huge.txt".to_string()],
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 10_000,
            spill_limit_bytes: 0,
        })
        .await
        .expect_err("oversized >8 MiB unspilled reply must return GuestOs overflow error");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "oversized >8 MiB fallback took {elapsed:?} (>= 500 ms)"
    );
    match err {
        SandboxError::GuestOs { op, message, .. } => {
            assert_eq!(op, "guest_frame_overflow");
            assert!(message.contains("MAX_GUEST_FRAME_BYTES"));
        }
        other => panic!("expected GuestOs(guest_frame_overflow), got {other:?}"),
    }

    // Subsequent requests on the exact same stdio pipe MUST succeed cleanly!
    let follow_up = client
        .exec_guest_op(GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("small.txt").expect("rel"),
                lo: Some(1),
                hi: Some(5),
            }),
        }))
        .await
        .expect("subsequent Read on same pipe must succeed");
    match follow_up {
        GuestOpReply::ReadDone { excerpts, .. } => {
            assert_eq!(excerpts.len(), 1);
            assert!(excerpts[0].numbered_text.contains("hello_after_overflow"));
        }
        other => panic!("expected ReadDone after overflow recovery, got {other:?}"),
    }

    client.shutdown().await.expect("shutdown");
}

#[test]
fn dangling_symlinks_rejected_on_write_and_rg_preserves_non_utf8_base64_lines() {
    let outer = tempfile::tempdir().expect("outer");
    let ws = outer.path().join("ws");
    let outside = outer.path().join("outside");
    std::fs::create_dir_all(&ws).expect("mkdir ws");
    std::fs::create_dir_all(&outside).expect("mkdir outside");

    // 1. Dangling file symlink and dangling directory symlink escaping workspace must be rejected!
    std::os::unix::fs::symlink(outside.join("nonexistent_escape.txt"), ws.join("dangling_file.txt"))
        .expect("symlink file");
    std::os::unix::fs::symlink(outside.join("nonexistent_subdir"), ws.join("dangling_dir"))
        .expect("symlink dir");

    for bad_rel in ["dangling_file.txt", "dangling_dir/evil.txt"] {
        let reply = portia_sandbox::sandbox::execute_guest_op(
            &ws,
            GuestOp::Edit(EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new(bad_rel).expect("rel"),
                    old: String::new(),
                    new: "pwned\n".to_string(),
                    replace_all: false,
                }),
            }),
        );
        assert!(
            matches!(
                reply,
                GuestOpReply::ModelError(GuestToolError::OutsideWorkspaceLease { .. })
            ),
            "expected OutsideWorkspaceLease on dangling symlink {bad_rel}, got {reply:?}"
        );
    }
    assert!(!outside.join("nonexistent_escape.txt").exists());
    assert!(!outside.join("nonexistent_subdir").exists());

    // 2. Non-UTF-8 lines cause `rg --json` to emit `"lines": {"bytes": "<base64>"}` rather than `"text"`.
    // Ensure `exec_rg_op` decodes base64 and preserves the lossy text instead of blanking lines!
    let non_utf8_file = ws.join("latin1_notes.txt");
    std::fs::write(
        &non_utf8_file,
        b"ctx_before \x80\nneedle_non_utf8_hit \xff\xfe value=42\nctx_after \xc0\n",
    )
    .expect("write non-utf8 file");

    let rg_reply = portia_sandbox::sandbox::execute_guest_op(
        &ws,
        GuestOp::Rg(RgRequest {
            pat: "(?-u)needle_non_utf8_hit".to_string(),
            path: WorkspaceRelPath::new("latin1_notes.txt").expect("rel"),
            max_hits: 10,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 1,
        }),
    );
    match rg_reply {
        GuestOpReply::RgDone {
            formatted_matches,
            match_count,
            ..
        } => {
            assert_eq!(match_count, 1);
            assert!(
                formatted_matches.contains("needle_non_utf8_hit") && formatted_matches.contains("value=42"),
                "non-UTF-8 match line was blanked: {formatted_matches:?}"
            );
            assert!(
                formatted_matches.contains("ctx_before") && formatted_matches.contains("ctx_after"),
                "non-UTF-8 context lines were blanked: {formatted_matches:?}"
            );
        }
        other => panic!("expected RgDone on non-UTF-8 file, got {other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn guest_edit_preserves_crlf_rejects_noop_and_frames_survive_chunk_splits(
        lines in proptest::collection::vec("[a-zA-Z0-9_ =:\"\\\\]{1,28}", 3..=10),
        target_idx in 0usize..10usize,
        replacement in "[a-zA-Z0-9_ =]{2,24}",
        split_point in 1usize..64usize,
    ) {
        let idx = target_idx % lines.len();
        let mut unique_lines: Vec<String> = lines
            .into_iter()
            .enumerate()
            .map(|(i, s)| format!("L{i:02}_{s}"))
            .collect();
        let old_line = unique_lines[idx].clone();
        let new_line = format!("REPLACED_{idx:02}_{replacement}");

        let crlf_doc: String = unique_lines.iter().map(|l| format!("{l}\r\n")).collect();
        unique_lines[idx] = new_line.clone();
        let expected_crlf_doc: String = unique_lines.iter().map(|l| format!("{l}\r\n")).collect();

        let tmp = tempfile::tempdir().expect("tempdir");
        let file_path = tmp.path().join("crlf_target.py");
        std::fs::write(&file_path, crlf_doc.as_bytes()).expect("write crlf file");

        // 1. `old == new` must fail closed with `GuestToolError::NoOpEdit`.
        let noop_reply = portia_sandbox::sandbox::execute_guest_op(
            tmp.path(),
            GuestOp::Edit(EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("crlf_target.py").expect("path"),
                    old: old_line.clone(),
                    new: old_line.clone(),
                    replace_all: false,
                }),
            }),
        );
        let is_noop = matches!(
            noop_reply,
            GuestOpReply::ModelError(GuestToolError::NoOpEdit { .. })
        );
        prop_assert!(is_noop, "expected NoOpEdit for old == new");
        prop_assert_eq!(std::fs::read(&file_path).expect("unchanged"), crlf_doc.as_bytes());

        // 2. Multi-line LF `old`/`new` against CRLF file preserves `\r\n` across every line!
        let next_idx = (idx + 1) % unique_lines.len();
        let edit_req = if idx + 1 < unique_lines.len() {
            let old_pair_lf = format!("{old_line}\n{}", unique_lines[next_idx]);
            let new_pair_lf = format!("{new_line}\n{}", unique_lines[next_idx]);
            EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("crlf_target.py").expect("path"),
                    old: old_pair_lf,
                    new: new_pair_lf,
                    replace_all: false,
                }),
            }
        } else {
            EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("crlf_target.py").expect("path"),
                    old: format!("{old_line}\r\n"),
                    new: format!("{new_line}\r\n"),
                    replace_all: false,
                }),
            }
        };

        let edit_reply = portia_sandbox::sandbox::execute_guest_op(tmp.path(), GuestOp::Edit(edit_req.clone()));
        let edit_ok = matches!(edit_reply, GuestOpReply::EditDone { .. });
        prop_assert!(edit_ok, "expected EditDone");
        let after_bytes = std::fs::read(&file_path).expect("read after edit");
        prop_assert_eq!(after_bytes, expected_crlf_doc.into_bytes());

        // 3. Streaming chunk-split homomorphism on 4-byte BE length-prefixed `GuestEnvelope`.
        let env = GuestEnvelope {
            seq: 42,
            op: GuestOp::Edit(edit_req),
        };
        let encoded = encode_guest_frame(&env).expect("encode_guest_frame");
        let decoded_body: GuestEnvelope = decode_guest_frame(&encoded[4..]).expect("decode body");
        prop_assert_eq!(&decoded_body, &env);

        let cut = split_point.min(encoded.len() - 1);
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("rt");
        let async_decoded: Option<GuestEnvelope> = rt.block_on(async {
            let (mut writer, mut reader) = tokio::io::duplex(encoded.len() + 64);
            use tokio::io::AsyncWriteExt;
            writer.write_all(&encoded[..cut]).await.expect("part 1");
            writer.write_all(&encoded[cut..]).await.expect("part 2");
            drop(writer);
            read_guest_frame_async(&mut reader).await.expect("read split frame")
        });
        prop_assert_eq!(async_decoded, Some(env));
    }
}

#[test]
fn guest_wire_rejects_oversized_and_truncated_frames() {
    let huge = "x".repeat(MAX_GUEST_FRAME_BYTES + 128);
    assert!(encode_guest_frame(&huge).is_err());

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("rt");
    rt.block_on(async {
        use tokio::io::AsyncWriteExt;
        // Clean 0-byte EOF -> Ok(None)
        let (w_eof, mut r_eof) = tokio::io::duplex(16);
        drop(w_eof);
        let clean: Option<GuestEnvelope> = read_guest_frame_async(&mut r_eof).await.expect("clean eof");
        assert!(clean.is_none());

        // Truncated 2-byte header -> Err
        let (mut w_trunc, mut r_trunc) = tokio::io::duplex(16);
        w_trunc.write_all(&[0, 0]).await.expect("2 bytes");
        drop(w_trunc);
        assert!(read_guest_frame_async::<_, GuestEnvelope>(&mut r_trunc).await.is_err());
    });
    let _ = Path::new("");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stateful_python_repl_persists_globals_scrubs_cuda_and_recovers_after_killpg_timeout() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
    std::fs::write(
        ws.join("helper_mod.py"),
        b"def triple(val: int) -> int:\n    return val * 3\n",
    )
    .expect("write helper_mod.py");
    // Trap file proving `<ws>/src` is NOT unconditionally injected onto `PYTHONPATH` (`src/types.py`
    // must never shadow stdlib `types`!).
    std::fs::write(
        ws.join("src/types.py"),
        b"raise RuntimeError('src/types.py shadowed stdlib types!')\n",
    )
    .expect("write trap src/types.py");

    let client = SubprocessGuestClient::spawn_local_guest_process(&guest_bin_path(), &ws)
        .await
        .expect("spawn guest");

    // 1. Turn 1 on `root`: import from `<ws>`, verify stdlib `types` is unshadowed, verify CUDA scrub, bind `acc = 42`.
    let r1 = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: ActorId::root(),
            cwd: ".".to_string(),
            source: concat!(
                "import os, types, helper_mod\n",
                "assert hasattr(types, 'SimpleNamespace')\n",
                "acc = helper_mod.triple(14)\n",
                "cuda_vis = os.environ.get('CUDA_VISIBLE_DEVICES')\n",
                "cuda_leaks = [k for k in os.environ if k.startswith(('CUDA_', 'NVIDIA_', 'PYTORCH_CUDA_')) and k != 'CUDA_VISIBLE_DEVICES']\n",
                "print(f'vis={cuda_vis!r} leaks={cuda_leaks}')\n",
                "acc\n"
            )
            .to_string(),
            timeout_ms: Some(5_000),
            reset_session: false,
        }))
        .await
        .expect("turn 1 python");
    match r1 {
        GuestOpReply::PythonDone(out) => {
            assert!(!out.timed_out);
            assert_eq!(out.exit_code, Some(0), "stderr: {}", out.stderr);
            assert!(out.stdout.contains("vis='' leaks=[]"), "stdout: {:?}", out.stdout);
            assert!(out.stdout.trim_end().ends_with("42"), "stdout: {:?}", out.stdout);
        }
        other => panic!("expected PythonDone, got {other:?}"),
    }

    // 2. Turn 2 on `root`: `acc` and `helper_mod` persist across turns without re-importing!
    let r2 = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: ActorId::root(),
            cwd: ".".to_string(),
            source: "acc += helper_mod.triple(3)\nacc".to_string(),
            timeout_ms: Some(5_000),
            reset_session: false,
        }))
        .await
        .expect("turn 2 python");
    match r2 {
        GuestOpReply::PythonDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout.trim(), "51");
        }
        other => panic!("expected PythonDone, got {other:?}"),
    }

    // 3. Separate `ActorId` (`spec/tester`) gets a completely isolated Python REPL process!
    let child_actor = ActorId::new("spec/tester").expect("child actor");
    let r_child = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: child_actor.clone(),
            cwd: ".".to_string(),
            source: "'acc' in globals()".to_string(),
            timeout_ms: Some(5_000),
            reset_session: false,
        }))
        .await
        .expect("child python");
    match r_child {
        GuestOpReply::PythonDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout.trim(), "False");
        }
        other => panic!("expected PythonDone, got {other:?}"),
    }

    // 4. Hung cell spawning SIGTERM-ignoring grandchild times out via `killpg(SIGKILL)` without
    // hanging the `portia-exo-guest` stdio pipe, and cleanly respawns on the next turn!
    let late_sentinel = ws.join("late_py_child");
    let hang_started = Instant::now();
    let r_hang = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: ActorId::root(),
            cwd: ".".to_string(),
            source: format!(
                "import signal, subprocess, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nsubprocess.Popen(['sh', '-c', 'trap \"\" TERM; sleep 10; touch {}'])\ntime.sleep(10)\n",
                late_sentinel.display()
            ),
            timeout_ms: Some(50),
            reset_session: false,
        }))
        .await
        .expect("hung python");
    let hang_elapsed = hang_started.elapsed();
    assert!(
        hang_elapsed < Duration::from_millis(400),
        "PythonRepl timeout + killpg took {hang_elapsed:?}"
    );
    match r_hang {
        GuestOpReply::PythonDone(out) => assert!(out.timed_out),
        other => panic!("expected timed_out PythonDone, got {other:?}"),
    }

    // 5. Same guest pipe immediately executes a fresh respawned `root` session (`acc` cleared),
    // while `spec/tester` remained untouched; then `reset_session: true` clears `fresh_var`.
    let r_recover = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: ActorId::root(),
            cwd: ".".to_string(),
            source: "fresh_var = 77\n('acc' in globals(), fresh_var)".to_string(),
            timeout_ms: Some(5_000),
            reset_session: false,
        }))
        .await
        .expect("recovered python");
    match r_recover {
        GuestOpReply::PythonDone(out) => {
            assert!(!out.timed_out);
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout.trim(), "(False, 77)");
        }
        other => panic!("expected recovered PythonDone, got {other:?}"),
    }

    let r_reset = client
        .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: ActorId::root(),
            cwd: ".".to_string(),
            source: "'fresh_var' in globals()".to_string(),
            timeout_ms: Some(5_000),
            reset_session: true,
        }))
        .await
        .expect("reset python");
    match r_reset {
        GuestOpReply::PythonDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout.trim(), "False");
        }
        other => panic!("expected reset PythonDone, got {other:?}"),
    }

    assert!(!late_sentinel.exists(), "killpg must reap Python grandchild");
    client.shutdown().await.expect("shutdown");
}

#[test]
fn edit_returns_plus_minus_15_numbered_context_and_bash_spills_over_500_lines() {
    assert_eq!(EDIT_CONTEXT_RADIUS_LINES, 15);
    assert_eq!(DEFAULT_BASH_MAX_INLINE_LINES, 500);
    assert_eq!(DEFAULT_BASH_PREVIEW_EDGE_LINES, 40);

    let tmp = tempfile::tempdir().expect("tempdir");
    let mut initial = String::new();
    for idx in 1..=100usize {
        initial.push_str(&format!("orig_line_{idx:03}\n"));
    }
    std::fs::write(tmp.path().join("module.py"), initial.as_bytes()).expect("write module.py");

    // Multi-hunk edit: hunk 1 expands line 25 into 2 lines (25..=26), shifting line 80 -> line 81!
    let edit_reply = portia_sandbox::sandbox::execute_guest_op(
        tmp.path(),
        GuestOp::Edit(EditRequest {
            edits: NonEmptyVec::from_head_tail(
                SingleFileEdit {
                    path: WorkspaceRelPath::new("module.py").expect("path"),
                    old: "orig_line_025".to_string(),
                    new: "patched_025_a\npatched_025_b".to_string(),
                    replace_all: false,
                },
                [SingleFileEdit {
                    path: WorkspaceRelPath::new("module.py").expect("path"),
                    old: "orig_line_080".to_string(),
                    new: "patched_080_shifted".to_string(),
                    replace_all: false,
                }],
            ),
        }),
    );

    match edit_reply {
        GuestOpReply::EditDone {
            touched_paths,
            context_preview,
        } => {
            assert_eq!(touched_paths.as_slice().len(), 1);
            assert!(context_preview.starts_with("=== module.py ===\n"));
            // Hunk 1 at lines 25..=26 -> ±15 window is lines 10..=41.
            assert!(context_preview.contains("    10\torig_line_010"));
            assert!(context_preview.contains("    25\tpatched_025_a"));
            assert!(context_preview.contains("    26\tpatched_025_b"));
            assert!(context_preview.contains("    41\torig_line_040"));
            // Hunk 2 shifted to line 81 -> ±15 window is lines 66..=96, separated by `...`.
            assert!(context_preview.contains("\n...\n    66\torig_line_065"));
            assert!(context_preview.contains("    81\tpatched_080_shifted"));
            assert!(context_preview.contains("    96\torig_line_095"));
            assert!(!context_preview.contains("     9\t"));
            assert!(!context_preview.contains("    42\t"));
            assert!(!context_preview.contains("    65\t"));
            assert!(!context_preview.contains("    97\t"));
        }
        other => panic!("expected EditDone, got {other:?}"),
    }

    // `bash` <= 500 lines returns intact without spilling.
    let inline_reply = portia_sandbox::sandbox::execute_guest_op(
        tmp.path(),
        GuestOp::BashCommand(GuestBashRequest {
            cmd: "i=1; while [ $i -le 500 ]; do printf 'OK_%04d\\n' \"$i\"; i=$((i+1)); done"
                .to_string(),
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 10_000,
            turn_index: 701,
            max_inline_lines: DEFAULT_BASH_MAX_INLINE_LINES,
            preview_edge_lines: DEFAULT_BASH_PREVIEW_EDGE_LINES,
        }),
    );
    match inline_reply {
        GuestOpReply::CommandDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            assert!(out.stdout_spilled_path.is_none());
            assert_eq!(out.stdout.lines().count(), 500);
            assert!(out.stdout.contains("OK_0250"));
        }
        other => panic!("expected inline CommandDone, got {other:?}"),
    }

    // `bash` > 500 lines spills to workspace-relative `.exo_spill/cmd_t{N}.log` (readable by `Read` & `Rg`!).
    let spill_turn = 702_991u32;
    let expected_spill_rel = format!(".exo_spill/cmd_t{spill_turn}.log");
    let spilled_reply = portia_sandbox::sandbox::execute_guest_op(
        tmp.path(),
        GuestOp::BashCommand(GuestBashRequest {
            cmd: "i=1; while [ $i -le 620 ]; do printf 'SP_%04d\\n' \"$i\"; i=$((i+1)); done"
                .to_string(),
            cwd: ".".to_string(),
            env: BTreeMap::new(),
            timeout_ms: 10_000,
            turn_index: spill_turn,
            max_inline_lines: DEFAULT_BASH_MAX_INLINE_LINES,
            preview_edge_lines: DEFAULT_BASH_PREVIEW_EDGE_LINES,
        }),
    );
    match spilled_reply {
        GuestOpReply::CommandDone(out) => {
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(
                out.stdout_spilled_path.as_deref(),
                Some(expected_spill_rel.as_str())
            );
            let preview_lines: Vec<&str> = out.stdout.lines().collect();
            assert_eq!(preview_lines.len(), 81, "40 header + 1 pointer + 40 tail");
            assert_eq!(preview_lines[0], "SP_0001");
            assert_eq!(preview_lines[39], "SP_0040");
            assert!(
                preview_lines[40].contains(&expected_spill_rel)
                    && preview_lines[40].contains("620 lines"),
                "pointer line: {}",
                preview_lines[40]
            );
            assert_eq!(preview_lines[41], "SP_0581");
            assert_eq!(preview_lines[80], "SP_0620");

            let full_log =
                std::fs::read_to_string(tmp.path().join(&expected_spill_rel)).expect("read spill");
            assert_eq!(full_log.lines().count(), 620);

            // Verify `Read` and `Rg` can inspect workspace-relative `.exo_spill/cmd_t{N}.log` directly!
            let spill_rel_path = WorkspaceRelPath::new(&expected_spill_rel).expect("valid rel path");
            let read_spill = portia_sandbox::sandbox::execute_guest_op(
                tmp.path(),
                GuestOp::Read(ReadRequest {
                    spans: NonEmptyVec::singleton(LineSpanSpec {
                        path: spill_rel_path.clone(),
                        lo: Some(300),
                        hi: Some(305),
                    }),
                }),
            );
            match read_spill {
                GuestOpReply::ReadDone { excerpts, .. } => {
                    assert!(excerpts[0].numbered_text.contains("SP_0300"));
                }
                other => panic!("Read must inspect .exo_spill log: {other:?}"),
            }
            let rg_spill = portia_sandbox::sandbox::execute_guest_op(
                tmp.path(),
                GuestOp::Rg(RgRequest {
                    pat: "SP_0302".to_string(),
                    path: spill_rel_path,
                    max_hits: 5,
                    offset: 0,
                    glob: None,
                    case_insensitive: false,
                    context_lines: 0,
                }),
            );
            match rg_spill {
                GuestOpReply::RgDone { match_count, .. } => assert_eq!(match_count, 1),
                other => panic!("Rg must search .exo_spill log: {other:?}"),
            }
        }
        other => panic!("expected spilled CommandDone, got {other:?}"),
    }
}

#[test]
fn in_process_rg_pagination_globs_binary_quit_and_4kib_line_clipping_hold() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path();
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");

    // 1. Generated `.gen.rs`, normal `.rs`, binary file with NUL byte, and >4 KiB single-line file.
    std::fs::write(
        ws.join("src/keep.rs"),
        b"fn alpha_target() {}\nfn beta_OTHER() {}\n",
    )
    .expect("write keep.rs");
    std::fs::write(ws.join("src/skip.gen.rs"), b"fn alpha_target() {}\n")
        .expect("write skip.gen.rs");
    std::fs::write(ws.join("src/blob.bin"), b"alpha_target\x00binary_tail\n")
        .expect("write blob.bin");
    let long_line = format!("prefix alpha_target {}\n", "x".repeat(5_000));
    std::fs::write(ws.join("src/long_line.rs"), long_line.as_bytes()).expect("write long_line.rs");

    // Invalid regex -> `GuestToolError::InvalidRegex`.
    let bad_re = portia_sandbox::sandbox::execute_guest_op(
        ws,
        GuestOp::Rg(RgRequest {
            pat: "[unclosed_group".to_string(),
            path: WorkspaceRelPath::root_dot(),
            max_hits: 10,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        }),
    );
    assert!(matches!(
        bad_re,
        GuestOpReply::ModelError(GuestToolError::InvalidRegex { .. })
    ));

    // Negative glob `!*.gen.rs` excludes `skip.gen.rs`, binary `blob.bin` quits on `\0`,
    // and `long_line.rs` clips cleanly at 4 KiB!
    let rg_filtered = portia_sandbox::sandbox::execute_guest_op(
        ws,
        GuestOp::Rg(RgRequest {
            pat: "ALPHA_TARGET".to_string(),
            path: WorkspaceRelPath::new("src").expect("src"),
            max_hits: 20,
            offset: 0,
            glob: Some("!*.gen.rs".to_string()),
            case_insensitive: true,
            context_lines: 0,
        }),
    );
    match rg_filtered {
        GuestOpReply::RgDone {
            formatted_matches,
            match_count,
            next_offset,
        } => {
            assert_eq!(match_count, 2, "matches: {formatted_matches}");
            assert!(next_offset.is_none());
            assert!(formatted_matches.contains("src/keep.rs:1:"));
            assert!(formatted_matches.contains("src/long_line.rs:1:"));
            assert!(!formatted_matches.contains("skip.gen.rs"));
            assert!(!formatted_matches.contains("blob.bin"));
            assert!(formatted_matches.contains("...[line truncated at 4096 of "));
        }
        other => panic!("expected RgDone, got {other:?}"),
    }

    // 2. `32 KiB` byte-budget pagination (`next_offset.is_some()` continuation).
    let mut bulk = String::new();
    for i in 0..220 {
        bulk.push_str(&format!("PAGINATE_HIT_{i:04} {}\n", "p".repeat(240)));
    }
    std::fs::write(ws.join("src/bulk.txt"), bulk.as_bytes()).expect("write bulk.txt");

    let page1 = portia_sandbox::sandbox::execute_guest_op(
        ws,
        GuestOp::Rg(RgRequest {
            pat: "PAGINATE_HIT_".to_string(),
            path: WorkspaceRelPath::new("src/bulk.txt").expect("bulk"),
            max_hits: 500,
            offset: 0,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        }),
    );
    let next_off = match page1 {
        GuestOpReply::RgDone {
            formatted_matches,
            match_count,
            next_offset,
        } => {
            assert!(
                next_offset.is_some(),
                "220 * ~260B > 32 KiB must paginate"
            );
            assert!(match_count > 0 && match_count < 220);
            assert!(formatted_matches.contains("PAGINATE_HIT_0000"));
            next_offset.expect("next_offset present on truncated RgDone")
        }
        other => panic!("expected truncated RgDone page1, got {other:?}"),
    };

    let page2 = portia_sandbox::sandbox::execute_guest_op(
        ws,
        GuestOp::Rg(RgRequest {
            pat: "PAGINATE_HIT_".to_string(),
            path: WorkspaceRelPath::new("src/bulk.txt").expect("bulk"),
            max_hits: 500,
            offset: next_off,
            glob: None,
            case_insensitive: false,
            context_lines: 0,
        }),
    );
    match page2 {
        GuestOpReply::RgDone {
            formatted_matches,
            match_count,
            ..
        } => {
            assert!(match_count > 0);
            let expected_tag = format!("PAGINATE_HIT_{next_off:04}");
            assert!(
                formatted_matches.contains(&expected_tag),
                "page2 must resume at {expected_tag}: {formatted_matches}"
            );
        }
        other => panic!("expected RgDone page2, got {other:?}"),
    }
}
