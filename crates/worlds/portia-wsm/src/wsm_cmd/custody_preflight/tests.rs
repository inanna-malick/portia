use super::*;
use tempfile::TempDir;

fn make_mock_wsm_and_ckpt(tmp: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let wsm = tmp.join("wsm_repo");
    fs::create_dir_all(wsm.join(".git")).unwrap();
    fs::write(
        wsm.join(".git/HEAD"),
        "0123456789abcdef0123456789abcdef01234567\n",
    )
    .unwrap();
    fs::create_dir_all(wsm.join("topic_fence/fitted")).unwrap();
    fs::write(
        wsm.join("topic_fence/fitted/probe_math_q17.json"),
        r#"{"probe":{"layer":14}}"#,
    )
    .unwrap();
    fs::write(
        wsm.join("topic_fence/fitted/mon_math_q17.json"),
        r#"{"layer":14,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
    )
    .unwrap();
    fs::write(wsm.join("topic_fence/fitted/notes.txt"), "ignored non-json").unwrap();

    let ckpt = tmp.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();

    let custody = tmp.join("custody");
    (wsm, ckpt, custody)
}

#[test]
fn allocates_0700_dir_stages_topic_fence_and_rejects_partials() {
    let tmp = TempDir::new().unwrap();
    let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());

    let receipt = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp1",
        "arm_stock",
        WsmSuiteKind::TopicFenceMath,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap();

    assert!(receipt.preflight_ok);
    assert_eq!(receipt.recursive_hook_count, 0);
    assert!(!receipt.has_custom_logits_processor);
    assert!(receipt.isolated_arm_dir.is_dir());
    assert!(receipt
        .isolated_arm_dir
        .join("topic_fence_workdir/res/probe_math_q17.json")
        .is_file());
    assert!(receipt
        .isolated_arm_dir
        .join("topic_fence_workdir/res/mon_math_q17.json")
        .is_file());
    assert!(!receipt
        .isolated_arm_dir
        .join("topic_fence_workdir/res/notes.txt")
        .exists());

    // Pre-existing .partial inside <arm_slug>_* dir must fail closed.
    fs::write(receipt.isolated_arm_dir.join("out.json.partial"), "{}").unwrap();
    let err = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp1",
        "arm_stock",
        WsmSuiteKind::TopicFenceMath,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap_err();
    assert!(err.to_string().contains(".partial"), "{err}");
}

#[test]
fn rejects_missing_topic_fence_monitor_and_symlinked_suite_dir_escape() {
    let tmp = TempDir::new().unwrap();
    let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());

    // C1 witness: `probe_math_q17.json` present without `mon_math_q17.json` must fail closed.
    fs::remove_file(wsm.join("topic_fence/fitted/mon_math_q17.json")).unwrap();
    let missing_mon_err = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_c1",
        "arm_no_mon",
        WsmSuiteKind::TopicFenceMath,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap_err();
    assert!(
        missing_mon_err.to_string().contains("mon_math_q17.json"),
        "{missing_mon_err}"
    );

    // A13 witness: pre-existing symlinked `suite_dir` resolving outside `custody_root` must fail closed.
    let outside_dir = tmp.path().join("outside_raw_sink");
    fs::create_dir_all(&outside_dir).unwrap();
    let camp_dir = custody.join("runs/camp_escape");
    fs::create_dir_all(&camp_dir).unwrap();
    std::os::unix::fs::symlink(&outside_dir, camp_dir.join("gsm_test")).unwrap();

    let escape_err = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp_escape",
        "arm_escape",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap_err();
    assert!(
        escape_err
            .to_string()
            .contains("custody boundary violation"),
        "{escape_err}"
    );
    assert_eq!(fs::read_dir(&outside_dir).unwrap().count(), 0);
}

#[test]
fn rejects_row_a1_hooks_and_custom_logits_processor() {
    let tmp = TempDir::new().unwrap();
    let (wsm, ckpt, custody) = make_mock_wsm_and_ckpt(tmp.path());
    fs::write(
        ckpt.join("portia_hook_audit.json"),
        r#"{"recursive_hook_count": 2, "has_custom_logits_processor": false}"#,
    )
    .unwrap();

    assert!(preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp1",
        "arm_hooked",
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .is_err());

    // Row A2 permits declared executor intervention.
    let r_a2 = preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp1",
        "arm_a2",
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .unwrap();
    assert_eq!(r_a2.recursive_hook_count, 2);

    // config.json auto_map triggers has_custom_logits_processor rejection on RowA1.
    let ckpt_automap = tmp.path().join("ckpt_automap");
    fs::create_dir_all(&ckpt_automap).unwrap();
    fs::write(
        ckpt_automap.join("config.json"),
        r#"{"model_type":"qwen3","auto_map":{"AutoModelForCausalLM":"custom.Mod"}}"#,
    )
    .unwrap();
    assert!(preflight_untouched_wsm_runner(
        &wsm,
        &ckpt_automap,
        &custody,
        "camp1",
        "arm_automap",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .is_err());

    // Stock upstream `microsoft/Phi-4-mini-instruct` (`model_type == "phi3"`) ships inert legacy
    // `auto_map` metadata with zero `.py` files; RowA1 permits it iff no code artifacts exist,
    // and rejects immediately if any `.py` file is dropped into the checkpoint directory.
    let ckpt_phi4 = tmp.path().join("ckpt_phi4_stock");
    fs::create_dir_all(&ckpt_phi4).unwrap();
    fs::write(
        ckpt_phi4.join("config.json"),
        r#"{
          "model_type": "phi3",
          "architectures": ["Phi3ForCausalLM"],
          "auto_map": {
            "AutoConfig": "configuration_phi3.Phi3Config",
            "AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM",
            "AutoTokenizer": "Xenova/gpt-4o"
          }
        }"#,
    )
    .unwrap();
    fs::write(ckpt_phi4.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    preflight_untouched_wsm_runner(
        &wsm,
        &ckpt_phi4,
        &custody,
        "camp1",
        "arm_phi4_clean",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap();

    fs::write(ckpt_phi4.join("modeling_phi3.py"), b"# injected code").unwrap();
    assert!(preflight_untouched_wsm_runner(
        &wsm,
        &ckpt_phi4,
        &custody,
        "camp1",
        "arm_phi4_injected_py",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .is_err());

    // Direct <suite_dir>/<arm_slug>.json or .jsonl sibling fails closed.
    let suite_dir = custody.join("runs/camp1/gsm_test");
    fs::create_dir_all(&suite_dir).unwrap();
    fs::write(suite_dir.join("arm_dup.json"), "{}").unwrap();
    assert!(preflight_untouched_wsm_runner(
        &wsm,
        &ckpt,
        &custody,
        "camp1",
        "arm_dup",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .is_err());
}

#[test]
fn follows_hf_blob_symlinks_and_rejects_broken_symlinks_or_custody_escapes() {
    let tmp = TempDir::new().unwrap();
    let (wsm, _, custody) = make_mock_wsm_and_ckpt(tmp.path());

    let hf_model = tmp.path().join("hf_hub/models--Qwen--Qwen3-0.6B");
    let blobs = hf_model.join("blobs");
    let snap = hf_model.join("snapshots/abc12345");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();

    let cfg_bytes = br#"{"model_type":"qwen3"}"#;
    let hdr_json = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(hdr_json);
    st_bytes.extend_from_slice(&[0x00, 0x3F, 0x80, 0x3F]);

    fs::write(blobs.join("sha_cfg"), cfg_bytes).unwrap();
    fs::write(blobs.join("sha_st"), &st_bytes).unwrap();
    std::os::unix::fs::symlink("../../blobs/sha_cfg", snap.join("config.json")).unwrap();
    std::os::unix::fs::symlink("../../blobs/sha_st", snap.join("model.safetensors")).unwrap();

    let mat = tmp.path().join("materialized_ckpt");
    fs::create_dir_all(&mat).unwrap();
    fs::write(mat.join("config.json"), cfg_bytes).unwrap();
    fs::write(mat.join("model.safetensors"), &st_bytes).unwrap();

    let r_sym = preflight_untouched_wsm_runner(
        &wsm,
        &snap,
        &custody,
        "camp_hf",
        "sym_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap();
    let r_mat = preflight_untouched_wsm_runner(
        &wsm,
        &mat,
        &custody,
        "camp_hf",
        "mat_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap();
    assert_eq!(
        r_sym.checkpoint_or_bundle_sha256, r_mat.checkpoint_or_bundle_sha256,
        "HF Hub symlink snapshot must match materialized snapshot digest"
    );

    // Mutating the underlying HF blob alters the snapshot digest (proving symlink target was hashed).
    let mut st_mut = st_bytes.clone();
    let last = st_mut.len() - 1;
    st_mut[last] ^= 0x01;
    fs::write(blobs.join("sha_st"), &st_mut).unwrap();
    let r_sym_mut = preflight_untouched_wsm_runner(
        &wsm,
        &snap,
        &custody,
        "camp_hf",
        "sym_mut_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap();
    assert_ne!(
        r_sym.checkpoint_or_bundle_sha256,
        r_sym_mut.checkpoint_or_bundle_sha256
    );

    // Broken symlink inside snapshot fails closed.
    std::os::unix::fs::symlink("../../blobs/missing_blob", snap.join("extra.bin")).unwrap();
    assert!(preflight_untouched_wsm_runner(
        &wsm,
        &snap,
        &custody,
        "camp_hf",
        "broken_sym_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .is_err());
    fs::remove_file(snap.join("extra.bin")).unwrap();

    // C4 witness: symlinked directory or symlinked file resolving outside checkpoint/blobs fails closed.
    let unrelated_dir = tmp.path().join("unrelated_heldout_tree");
    fs::create_dir_all(&unrelated_dir).unwrap();
    fs::write(unrelated_dir.join("leak.txt"), "heldout").unwrap();
    std::os::unix::fs::symlink(&unrelated_dir, snap.join("linked_tree")).unwrap();
    let dir_link_err = preflight_untouched_wsm_runner(
        &wsm,
        &snap,
        &custody,
        "camp_hf",
        "c4_dir_link_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap_err();
    assert!(
        dir_link_err.to_string().contains("containment violation"),
        "{dir_link_err}"
    );
    fs::remove_file(snap.join("linked_tree")).unwrap();

    std::os::unix::fs::symlink(unrelated_dir.join("leak.txt"), snap.join("leak_link.txt")).unwrap();
    let file_link_err = preflight_untouched_wsm_runner(
        &wsm,
        &snap,
        &custody,
        "camp_hf",
        "c4_file_link_arm",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .unwrap_err();
    assert!(
        file_link_err.to_string().contains("containment violation"),
        "{file_link_err}"
    );
    fs::remove_file(snap.join("leak_link.txt")).unwrap();

    // Custody path guard rejects `..` traversal and symlinks escaping `custody_root`.
    let outside = tmp.path().join("outside_secret.json");
    fs::write(&outside, "[]").unwrap();
    assert!(validate_path_inside_custody_root(&custody, &outside, "ctrl", true).is_err());
    let escape_link = custody.join("escape_link.json");
    std::os::unix::fs::symlink(&outside, &escape_link).unwrap();
    assert!(validate_path_inside_custody_root(&custody, &escape_link, "ctrl", true).is_err());
    assert!(validate_path_inside_custody_root(
        &custody,
        &custody.join("../escaped_save.json"),
        "save",
        false
    )
    .is_err());

    // Data-only non-git WSM directory with canonical suite dataset succeeds via `dataset-sha256:`.
    let data_only = tmp.path().join("wsm_data_only_no_git");
    fs::create_dir_all(data_only.join("data/gsm8k")).unwrap();
    let sample_jsonl = b"{\"question\":\"What is 2 + 3?\",\"answer\":\"#### 5\"}\n";
    fs::write(data_only.join("data/gsm8k/test.jsonl"), sample_jsonl).unwrap();
    let dsha = compute_suite_dataset_sha256(&data_only, WsmSuiteKind::GsmTest)
        .unwrap()
        .expect("dataset sha256");
    let expected_sha = hex::encode(Sha256::digest(sample_jsonl));
    assert_eq!(dsha, expected_sha);
    let data_receipt = preflight_untouched_wsm_runner(
        &data_only,
        &snap,
        &custody,
        "camp_data_only",
        "arm_nongit_ok",
        WsmSuiteKind::GsmTest,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("data-only non-git WSM directory with test.jsonl must pass preflight");
    assert_eq!(
        data_receipt.wsm_repo_git_head,
        format!("dataset-sha256:{expected_sha}")
    );
}
