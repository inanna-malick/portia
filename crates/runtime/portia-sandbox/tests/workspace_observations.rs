use portia_sandbox::sandbox::{GuestOp, GuestOpReply};
use portia_sandbox::{GuestToolError, RgRequest, WorkspaceRelPath};

#[test]
fn legacy_read_frame_renders_raw_without_optional_scope_metadata() {
    let frame = serde_json::json!({"reply": "read_done", "payload": {
        "excerpts": [{"path":"x", "lo":1, "hi":2, "total_lines":2,
                      "numbered_text":"     1\t\tα\n     2\t  <<<<<<<"}],
        "continuation": null
    }});
    let legacy: GuestOpReply = serde_json::from_value(frame).unwrap();
    let encoded = serde_json::to_vec(&legacy).unwrap();
    let GuestOpReply::ReadDone { excerpts, .. } = serde_json::from_slice(&encoded).unwrap()
    else {
        panic!("wrong reply")
    };
    assert!(excerpts[0].scope_breadcrumb.is_none());
    assert_eq!(excerpts[0].numbered_text, "     1\t\tα\n     2\t  <<<<<<<");
    assert_eq!(excerpts[0].raw_text(), "\tα\n  <<<<<<<");
}

#[test]
fn current_read_frames_preserve_exact_endings_and_legacy_numbering() {
    use portia_sandbox::{LineSpanSpec, NonEmptyVec, ReadRequest};
    let tmp = tempfile::tempdir().unwrap();
    for ending in ["\r\n", "\n", "", "\r"] {
        let source = format!("def f():\r\n\t# α\r\n\r\n\treturn 1{ending}");
        std::fs::write(tmp.path().join("test.py"), &source).unwrap();
        let reply = portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new("test.py").unwrap(), lo: Some(2), hi: Some(4),
            }),
        }));
        let bytes = serde_json::to_vec(&reply).unwrap();
        let GuestOpReply::ReadDone { excerpts, .. } = serde_json::from_slice(&bytes).unwrap() else {
            panic!("{reply:?}");
        };
        let excerpt = &excerpts[0];
        assert_eq!(excerpt.numbered_text, "     2\t\t# α\n     3\t\n     4\t\treturn 1");
        assert_eq!(excerpt.raw_text, source.strip_prefix("def f():\r\n").unwrap());
        assert_eq!(excerpt.scope_breadcrumb.as_deref(), Some("def f()"));
    }
}

#[test]
fn interior_reads_carry_an_in_scope_header_while_line_one_omits_it() {
    use portia_sandbox::{LineSpanSpec, NonEmptyVec, ReadRequest};
    assert_eq!(portia_sandbox::READ_SCOPE_HEADER_PREFIX, " | in: ");
    let tmp = tempfile::tempdir().unwrap();
    let source = "class OrderBook:\n    def cancel(self, order_id):\n        return order_id\n";
    let read = |path: &str, lo: usize| {
        std::fs::write(tmp.path().join(path), source).unwrap();
        let reply = portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Read(ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new(path).unwrap(), lo: Some(lo), hi: None,
            }),
        }));
        let GuestOpReply::ReadDone { mut excerpts, .. } = reply else {
            panic!("{reply:?}");
        };
        excerpts.remove(0)
    };
    assert_eq!(
        read("order.py", 3).scope_breadcrumb.as_deref(),
        Some("class OrderBook > def cancel(self, order_id)")
    );
    assert_eq!(read("order.py", 1).scope_breadcrumb, None);
    assert_eq!(read("order.py", 2).scope_breadcrumb.as_deref(), Some("class OrderBook"));
    // Syntax-broken sources still resolve an enclosing header instead of dropping it.
    let broken = "impl Foo {\n    fn half(&self\n        let x = ;\n";
    std::fs::write(tmp.path().join("broken.rs"), broken).unwrap();
    let reply = portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Read(ReadRequest {
        spans: NonEmptyVec::singleton(LineSpanSpec {
            path: WorkspaceRelPath::new("broken.rs").unwrap(), lo: Some(3), hi: None,
        }),
    }));
    let GuestOpReply::ReadDone { excerpts, .. } = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(excerpts[0].scope_breadcrumb.as_deref(), Some("impl Foo"));
}

#[test]
fn fuzzy_edit_miss_points_at_raw_nearest_window_without_writing() {
    use portia_sandbox::{EditRequest, NonEmptyVec, SingleFileEdit};
    let tmp = tempfile::tempdir().unwrap();
    let source = "header\r\n  first = 1\r\n  total = 42\r\n  return total\r\nsection\r\n  first = 1\r\n  total = 99\r\n  return total\r\n";
    let name = "code\nspoof.txt";
    std::fs::write(tmp.path().join(name), source).unwrap();
    let reply = portia_sandbox::execute_guest_op(
        tmp.path(),
        GuestOp::Edit(EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new(name).unwrap(),
                old: "first = 1\ntotal = 992\nreturn total".into(),
                new: "replacement".into(),
                replace_all: false,
            }),
        }),
    );
    let GuestOpReply::ModelError(GuestToolError::EditMatchFailed { detail, .. }) = reply else {
        panic!("{reply:?}")
    };
    assert!(
        !detail.contains(name)
            && detail.ends_with("lines 6-8\n  first = 1\r\n  total = 99\r\n  return total\r\n"),
        "{detail}"
    );
    assert_eq!(
        std::fs::read_to_string(tmp.path().join(name)).unwrap(),
        source
    );
}

#[test]
fn fuzzy_edit_ranks_using_lines_beyond_the_display_window() {
    use portia_sandbox::{EditRequest, NonEmptyVec, SingleFileEdit};
    let tmp = tempfile::tempdir().unwrap();
    let prefix = "setup()\n".repeat(8);
    let source = format!("{prefix}wrong()\nstop()\n{prefix}target()\nfinish()\n");
    std::fs::write(tmp.path().join("code"), &source).unwrap();
    let reply = portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Edit(EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("code").unwrap(),
            old: format!("{prefix}target(1)\nfinish()"), new: "new".into(), replace_all: false,
        }),
    }));
    let GuestOpReply::ModelError(GuestToolError::EditMatchFailed { detail, .. }) = reply else {
        panic!("{reply:?}");
    };
    let (location, snippet) = detail.split_once('\n').unwrap();
    assert!(location.ends_with("lines 13-20"), "{location}");
    assert_eq!(snippet, source.lines().skip(12).collect::<Vec<_>>().join("\n") + "\n");
    assert!(snippet.chars().count() <= 400);
}

#[test]
fn nested_scopes_are_bounded_without_changing_source_pagination() {
    use portia_sandbox::{LineSpanSpec, NonEmptyVec, ReadRequest};
    let tmp = tempfile::tempdir().unwrap();
    let depth = 300;
    let source = (0..depth)
        .map(|index| format!("fn scoped_λ_{index}() {{\n"))
        .collect::<String>()
        + &format!("    {}();\n", "x".repeat(180)).repeat(300)
        + &"}\n".repeat(depth);
    let read = |path| {
        std::fs::write(tmp.path().join(path), &source).unwrap();
        let reply = portia_sandbox::execute_guest_op(
            tmp.path(),
            GuestOp::Read(ReadRequest {
                spans: NonEmptyVec::singleton(LineSpanSpec {
                    path: WorkspaceRelPath::new(path).unwrap(),
                    lo: Some(depth + 1),
                    hi: Some(depth + 300),
                }),
            }),
        );
        let GuestOpReply::ReadDone {
            mut excerpts,
            continuation,
        } = reply
        else {
            panic!("{reply:?}");
        };
        (excerpts.remove(0), continuation.unwrap().next_lo)
    };
    let (scoped, next) = read("deep.rs");
    let (plain, next_plain) = read("deep.md");
    let crumb = scoped.scope_breadcrumb.unwrap();
    assert!(
        crumb.len() <= portia_sandbox::MAX_ENCLOSING_SCOPE_HEADER_BYTES
            && crumb.contains('…')
            && !crumb.chars().any(char::is_control),
        "{crumb}"
    );
    assert!(
        crumb.starts_with("fn scoped_λ_0()") && crumb.ends_with("fn scoped_λ_299()"),
        "{crumb}"
    );
    assert!(next > depth + 1);
    assert_eq!(
        (scoped.hi, scoped.numbered_text, scoped.raw_text, next),
        (plain.hi, plain.numbered_text, plain.raw_text, next_plain)
    );
}

#[test]
fn fuzzy_edit_skips_large_search_and_keeps_key_line_after_long_context() {
    use portia_sandbox::{EditRequest, NonEmptyVec, SingleFileEdit};
    let tmp = tempfile::tempdir().unwrap();
    let miss = |source: String, old: String| {
        std::fs::write(tmp.path().join("code"), source).unwrap();
        let reply = portia_sandbox::execute_guest_op(
            tmp.path(),
            GuestOp::Edit(EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("code").unwrap(),
                    old,
                    new: "unused".into(),
                    replace_all: false,
                }),
            }),
        );
        let GuestOpReply::ModelError(GuestToolError::EditMatchFailed { detail, .. }) = reply else {
            panic!("{reply:?}");
        };
        detail
    };
    assert_eq!(
        miss("abc\n".repeat(100_000), "xyz\n".repeat(50_000)),
        "`old` text not found in file"
    );
    let leading = "λ".repeat(600);
    let detail = miss(
        format!("first\r\n{leading}\r\n"),
        format!("first\r\n{leading}\n"),
    );
    assert!(detail.contains("[found CRLF; expected LF]"), "{detail}");
    let detail = miss(
        format!("{leading}\nactual_key\nlast\n"),
        format!("{leading}\nexpected_key\nlast\n"),
    );
    let (_, snippet) = detail.split_once('\n').unwrap();
    assert!(
        snippet.starts_with('…') && snippet.contains("\nactual_key\n"),
        "{snippet}"
    );
    assert!(snippet.chars().count() <= 400);
    let lines = (1..=10)
        .map(|index| format!("line {index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let detail = miss(lines.clone(), lines.clone() + "\n");
    assert!(detail.contains("line 10\n[no newline at EOF]"), "{detail}");
    assert_eq!(
        miss(lines.clone(), lines + "\nextra"),
        "`old` text not found in file"
    );
    let detail = miss(
        format!("{leading}ACTUAL{leading}\n"),
        format!("{leading}WANTED{leading}\n"),
    );
    let (_, snippet) = detail.split_once('\n').unwrap();
    assert!(
        snippet.starts_with('…')
            && snippet.contains("ACTUAL")
            && snippet.ends_with('…')
            && snippet.chars().count() <= 400
    );
}

#[test]
fn read_counts_original_bytes_and_escapes_only_displayed_entry_names() {
    use portia_sandbox::{LineSpanSpec, NonEmptyVec, ReadRequest};
    let tmp = tempfile::tempdir().unwrap();
    let entry = "a\n# fake\t.txt";
    std::fs::write(tmp.path().join(entry), [0xff; 5000]).unwrap();
    let read = |path| {
        let req = ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new(path).unwrap(),
                lo: None,
                hi: None,
            }),
        };
        let GuestOpReply::ReadDone { mut excerpts, .. } =
            portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Read(req))
        else {
            panic!("read failed")
        };
        excerpts.remove(0)
    };
    let file = read(entry);
    assert!(file
        .raw_text
        .ends_with("...[line truncated at 1365 of 5000 bytes]"));
    for (ending, length, missing) in [("\r", 5000, true), ("\r\n", 4999, false)] {
        std::fs::write(tmp.path().join(entry), "x".repeat(4999) + ending).unwrap();
        let file = read(entry);
        assert_eq!(file.no_final_newline, missing);
        assert!(file.raw_text.ends_with(&format!("of {length} bytes]")));
        assert!(file.numbered_text.ends_with("of 4999 bytes]"));
    }
    let dir = read(".");
    assert_eq!(dir.raw_text, "a\\n# fake\\t.txt");
    assert_eq!(dir.numbered_text, format!("     1\t{entry}"));
}

#[test]
fn spill_listing_includes_both_locations_and_shadows_by_entry_name() {
    use portia_sandbox::sandbox::exo_control_root_for_repo;
    use portia_sandbox::{LineSpanSpec, NonEmptyVec, ReadRequest};
    let ws = tempfile::tempdir().unwrap();
    let control = exo_control_root_for_repo(ws.path());
    let virtual_dir = control.join("spill/root");
    let physical = ws.path().join(".exo_spill");
    std::fs::create_dir_all(virtual_dir.join("last_cmd.log")).unwrap();
    std::fs::write(virtual_dir.join("cmd_t1.log"), "earlier").unwrap();
    std::fs::create_dir(&physical).unwrap();
    std::fs::write(physical.join("last_cmd.log"), "latest").unwrap();

    for (path, expected) in [
        (".exo_spill", "cmd_t1.log\nlast_cmd.log"),
        (".exo_spill/last_cmd.log", "latest"),
        (".exo_spill/cmd_t1.log", "earlier"),
    ] {
        let request = ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new(path).unwrap(),
                lo: None,
                hi: None,
            }),
        };
        let reply = portia_sandbox::execute_guest_op(ws.path(), GuestOp::Read(request));
        let GuestOpReply::ReadDone { excerpts, .. } = reply else {
            panic!("{reply:?}")
        };
        assert_eq!(excerpts[0].raw_text, expected);
    }
    std::fs::remove_dir_all(control).unwrap();
}

#[test]
fn go_stream_verification_accepts_long_events_but_not_crlf_empty_runs() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let go = tmp.path().join("go");
    std::fs::write(&go, "#!/bin/sh\ncat transcript; cat diagnostic >&2").unwrap();
    std::fs::set_permissions(go, std::fs::Permissions::from_mode(0o755)).unwrap();
    let record = serde_json::json!({"Action":"pass", "Test":"λ".repeat(3000)}).to_string();
    for (text, diagnostic, expected) in [
        (
            format!(
                "{}\r\nok sample 0.1s [no tests to run]\r\n",
                "z".repeat(2048)
            ),
            "",
            Some(false),
        ),
        (record, "", Some(true)),
        ("x".repeat(65537), "", None),
        (
            "x".repeat(65537),
            r#"{"Action":"pass","Test":"TestOnStderr"}"#,
            Some(true),
        ),
    ] {
        std::fs::write(tmp.path().join("transcript"), text).unwrap();
        std::fs::write(tmp.path().join("diagnostic"), diagnostic).unwrap();
        let reply = portia_sandbox::execute_guest_op(
            tmp.path(),
            GuestOp::RunCommand {
                program: "go".into(),
                args: vec!["test".into(), "-json".into()],
                cwd: ".".into(),
                env: [("EXO_PATH_PREPEND".into(), tmp.path().display().to_string())].into(),
                timeout_ms: 10_000,
                spill_limit_bytes: 128,
            },
        );
        let GuestOpReply::CommandDone(out) = reply else {
            panic!("{reply:?}");
        };
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.execution_evidence, expected);
    }
}

#[test]
fn generic_bash_keeps_full_spool_and_true_final_line_above_inline_limit() {
    use portia_sandbox::sandbox::GuestBashRequest;
    let tmp = tempfile::tempdir().unwrap();
    let mut prefix =
        b"FIRST\n==== test session starts ====\n.......... [100%]\nRan 7 tests in staging\n"
            .to_vec();
    prefix.extend_from_slice(
        &format!("{:>2048}not a summary\n", "==== test session starts ====").into_bytes(),
    );
    while prefix.len() < 14 * 1024 - 3 {
        prefix.push(if prefix.len().is_multiple_of(80) { b'\n' } else { b'.' });
    }
    prefix.extend_from_slice("🦀\n".as_bytes());
    std::fs::write(tmp.path().join("prefix"), &prefix).unwrap();
    let suffix = "\n".to_owned() + &"🦀".repeat(3000) + "TRUE_FINAL\n";
    std::fs::write(tmp.path().join("suffix"), &suffix).unwrap();
    let reply = portia_sandbox::execute_guest_op(
        tmp.path(),
        GuestOp::BashCommand(GuestBashRequest {
            cmd: "cat prefix; head -c 17825792 /dev/zero | tr '\\000' 'x'; cat suffix".into(),
            cwd: ".".into(),
            env: Default::default(),
            timeout_ms: 15_000,
            turn_index: 17,
            max_inline_lines: 500,
            preview_edge_lines: 40,
        }),
    );
    let GuestOpReply::CommandDone(out) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(out.exit_code, Some(0));
    assert!(!out.distilled);
    assert!(out.stdout.starts_with("FIRST\n") && out.stdout.ends_with("🦀TRUE_FINAL\n"));
    assert!(!out.stdout.contains(char::REPLACEMENT_CHARACTER));
    assert!(out.stdout.len() <= 30 * 1024 && !out.capture_incomplete);
    let log = std::fs::read(tmp.path().join(out.stdout_spilled_path.unwrap())).unwrap();
    assert_eq!(log.len(), 17 * 1024 * 1024 + prefix.len() + suffix.len());
    assert!(!tmp.path().join(".exo_spill/last_cmd.log").exists());
    assert!(log.ends_with(suffix.as_bytes()));
}

#[test]
fn run_command_distills_across_spill_boundary_and_leaves_other_commands_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path();
    let log = ws.join(".exo_spill/last_cmd.log");
    let run = |raw: &str, limit| {
        std::fs::write(ws.join("input"), raw).unwrap();
        let reply = portia_sandbox::execute_guest_op(
            ws,
            GuestOp::RunCommand {
                program: "cat".into(),
                args: vec!["input".into()],
                cwd: ".".into(),
                env: Default::default(),
                timeout_ms: 10_000,
                spill_limit_bytes: limit,
            },
        );
        let GuestOpReply::CommandDone(output) = reply else {
            panic!("{reply:?}")
        };
        output
    };
    let cargo = format!("running 401 tests\n{}test case::broken ... FAILED\n\nfailures:\n---- case::broken stdout ----\nthread 'case::broken' panicked at src/lib.rs:10:5:\nassertion `left == right` failed\n  left: 1\n right: 2\n{}\ntest result: FAILED. 400 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.11s\n", "test case::passing ... ok\n".repeat(400), "   at /rustc/123/core/panicking.rs:80:1\n".repeat(100));
    let output = run(&cargo, 128);
    assert_eq!(
        output.stdout_spilled_path.as_deref(),
        Some(".exo_spill/last_cmd.log")
    );
    assert!(output.stdout.len() <= 1800);
    for expected in [
        "case::broken",
        "src/lib.rs:10",
        "left: 1",
        "right: 2",
        "400 passed; 1 failed",
        "100 std/site-packages frames elided",
    ] {
        assert!(
            output.stdout.contains(expected),
            "missing {expected}: {}",
            output.stdout
        );
    }
    assert!(!output.stdout.contains("passing ... ok"));
    assert_eq!(std::fs::read_to_string(&log).unwrap(), cargo);
    let small = format!("==== test session starts ====\n{:.<1570}", "");
    assert_eq!(small.len(), 1600);
    assert_eq!(run(&small, 0).stdout, small);
    let noise = "keeping this non-test line unchanged\n".repeat(100);
    assert_eq!(run(&noise, 0).stdout, noise);
    assert_eq!(std::fs::read_to_string(&log).unwrap(), cargo);
    let unittest = format!("{}F\nFAIL: test_output (suite.Test)\nAssertionError: mismatch\nRan 2001 tests in 0.050s\nFAILED (failures=1)\n", ".".repeat(2000));
    let output = run(&unittest, 128);
    assert!(
        output.stdout.contains("FAIL: test_output")
            && output.stdout.contains("Ran 2001 tests")
            && output.stdout.contains("FAILED (failures=1)")
    );
    assert_eq!(std::fs::read_to_string(&log).unwrap(), unittest);
    std::fs::write(&log, "user edit").unwrap();
    assert!(run(&cargo, 128).stdout_spilled_path.is_none());
    assert_eq!(std::fs::read(&log).unwrap(), b"user edit");
}

#[test]
fn mixed_encoding_repetitive_edit_miss_preserves_file() {
    use portia_sandbox::{EditRequest, NonEmptyVec, SingleFileEdit};
    let tmp = tempfile::tempdir().unwrap();
    let bytes = [vec![0xff], b"a\n".repeat(100_000)].concat();
    let path = tmp.path().join("mixed");
    std::fs::write(&path, &bytes).unwrap();
    let req = EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("mixed").unwrap(),
            old: "a\n".repeat(49_999) + "b\n",
            new: String::new(),
            replace_all: false,
        }),
    };
    let reply = portia_sandbox::execute_guest_op(tmp.path(), GuestOp::Edit(req));
    assert!(matches!(
        reply,
        GuestOpReply::ModelError(GuestToolError::EditMatchFailed { .. })
    ));
    assert_eq!(std::fs::read(path).unwrap(), bytes);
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
            assert!(next_offset.is_some(), "220 * ~260B > 32 KiB must paginate");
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
