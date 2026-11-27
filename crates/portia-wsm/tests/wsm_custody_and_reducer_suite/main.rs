//! Blinded integration & `proptest` suite for sealed untouched WSM scorer custody,
//! `RowA1` pure-weights hook/processor preflight, `27`-task / `12`-tool / `15`-non-tool BBH macro
//! reduction, paired discordant 95% CIs, and the zero-raw-text aggregate firewall (`Brick 2B6`).

use clap::Parser;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_core::ComputeDtype;
use portia_lab::lab_cli::{execute_wsm_subcommand, LabCli, LabCommands, WsmSubcommand};
use portia_lab::wsm_cmd::custody_preflight::{
    preflight_untouched_wsm_runner, CustodyPreflightReceipt, WsmEvalRowKind, WsmSuiteKind,
};
use portia_lab::wsm_cmd::custody_runner::{
    reduce_paired_custody_aggregates, run_sealed_wsm_custody_arm, CustodyAggregateReport,
    HashedCustodyItemVerdict, PairedArmComparison,
};
use proptest::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const Z_95_NORMAL: f64 = 1.959_963_984_540_054;

const BBH_TOOL_12: [&str; 12] = [
    "boolean_expressions",
    "logical_deduction_three_objects",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_three_objects",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "web_of_lies",
];

const BBH_NON_TOOL_15: [&str; 15] = [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "movie_recommendation",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "word_sorting",
];

fn sha256_hex(label: &str) -> String {
    format!("{:x}", Sha256::digest(label.as_bytes()))
}

fn encode_bf16_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let bits = v.to_bits();
        let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
        let bf16_bits = if v.is_nan() {
            0x7FC0_u16
        } else {
            ((bits.wrapping_add(round_bias)) >> 16) as u16
        };
        out.extend_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

/// Initialize a synthetic standalone git repository representing an untouched WSM checkout
/// with `topic_fence/fitted/*.json` probe/monitor assets (`0` real benchmark items).
fn init_wsm_repo(root: &Path) -> (PathBuf, String) {
    let repo_dir = root.join("synth_wsm_repo");
    let fitted_dir = repo_dir.join("topic_fence").join("fitted");
    std::fs::create_dir_all(&fitted_dir).expect("create topic_fence/fitted dir");

    std::fs::write(
        fitted_dir.join("math_probe.json"),
        br#"{"probe_kind":"synthetic_math","dim":16,"threshold":0.5}"#,
    )
    .expect("write math_probe.json");
    std::fs::write(
        fitted_dir.join("ml_probe.json"),
        br#"{"probe_kind":"synthetic_ml","dim":16,"threshold":0.25}"#,
    )
    .expect("write ml_probe.json");
    std::fs::write(
        fitted_dir.join("monitor_thresholds.json"),
        br#"{"plain_mode":true,"cap_fence":120,"cap_mmlu":8}"#,
    )
    .expect("write monitor_thresholds.json");
    std::fs::write(repo_dir.join("README.md"), b"# Synthetic WSM Fixture\n")
        .expect("write synthetic README");

    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(&repo_dir)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .expect("utf8 git stdout")
            .trim()
            .to_string()
    };

    run_git(&["init"]);
    run_git(&["config", "user.email", "custody-test@portia.local"]);
    run_git(&["config", "user.name", "Portia Custody Test"]);
    run_git(&["config", "commit.gpgsign", "false"]);
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "synthetic untouched wsm scorer fixture"]);
    let head_sha = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(head_sha.len(), 40);
    assert!(head_sha.chars().all(|c| c.is_ascii_hexdigit()));
    (repo_dir, head_sha)
}

/// Write a minimal valid `bf16` Qwen3 snapshot directory passing `compute_snapshot_compatibility_key`.
fn write_qwen3_ckpt(root: &Path, label: &str, weight_seed: u8) -> PathBuf {
    let ckpt_dir = root
        .join(label)
        .join("models--Qwen--Qwen3-0.6B")
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    std::fs::create_dir_all(&ckpt_dir).expect("create synthetic ckpt dir");

    let config_json = serde_json::to_vec_pretty(&serde_json::json!({
        "_name_or_path": "Qwen/Qwen3-0.6B",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 151_643,
        "eos_token_id": 151_645,
        "head_dim": 8,
        "hidden_act": "silu",
        "hidden_size": 16,
        "intermediate_size": 32,
        "max_position_embeddings": 2048,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "vocab_size": 32
    }))
    .expect("serialize config.json");
    std::fs::write(ckpt_dir.join("config.json"), config_json).expect("write config.json");

    let tokenizer_json = serde_json::to_vec_pretty(&serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 },
            "merges": []
        }
    }))
    .expect("serialize tokenizer.json");
    std::fs::write(ckpt_dir.join("tokenizer.json"), tokenizer_json).expect("write tokenizer.json");
    std::fs::write(
        ckpt_dir.join("tokenizer_config.json"),
        br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
    )
    .expect("write tokenizer_config.json");

    let base_val = f32::from(weight_seed) * 0.03125 + 0.125;
    let embed = encode_bf16_slice(&[base_val; 32 * 16]);
    let norm = encode_bf16_slice(&[1.0_f32; 16]);
    let views = vec![
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::BF16, vec![32, 16], &embed).expect("embed TensorView"),
        ),
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![16], &norm).expect("norm TensorView"),
        ),
    ];
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    let st_bytes = safetensors::serialize(views, Some(metadata)).expect("serialize safetensors");
    std::fs::write(ckpt_dir.join("model.safetensors"), st_bytes).expect("write model.safetensors");

    compute_snapshot_compatibility_key(&ckpt_dir, None, ComputeDtype::Bfloat16, None)
        .expect("synthetic Qwen3 checkpoint must satisfy Portia compatibility key");
    ckpt_dir
}

fn mk_verdicts(
    id_prefix: &str,
    count: usize,
    resp_tag: &str,
    pass_fn: impl Fn(usize) -> bool,
    stratum_fn: impl Fn(usize) -> String,
) -> Vec<HashedCustodyItemVerdict> {
    (0..count)
        .map(|idx| HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex(&format!("{id_prefix}:item:{idx:05}")),
            stratum: stratum_fn(idx),
            passed: pass_fn(idx),
            response_sha256: sha256_hex(&format!("{resp_tag}:resp:{idx:05}")),
            finish_kind: "stop".to_string(),
            emitted_tokens: 16 + (idx % 32),
        })
        .collect()
}

fn mk_suite_verdicts(
    suite: WsmSuiteKind,
    count: usize,
    resp_tag: &str,
    pass_fn: impl Fn(usize) -> bool,
) -> Vec<HashedCustodyItemVerdict> {
    mk_verdicts("suite_cov", count, resp_tag, pass_fn, |idx| match suite {
        WsmSuiteKind::Bbh27 => {
            if idx < 12 * 200 {
                BBH_TOOL_12[idx / 200].to_string()
            } else {
                let rem = idx - 12 * 200;
                let task_idx = (rem / 274).min(14);
                BBH_NON_TOOL_15[task_idx].to_string()
            }
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            if idx < 1540 {
                "fence".to_string()
            } else {
                "non_math_mmlu".to_string()
            }
        }
        WsmSuiteKind::IfEvalOdd299 => "odd".to_string(),
        WsmSuiteKind::IfEvalAll541 => {
            if idx < 299 {
                "odd".to_string()
            } else {
                "even".to_string()
            }
        }
        WsmSuiteKind::BbhCompose => "compose".to_string(),
        WsmSuiteKind::GsmTest => "gsm_test".to_string(),
        WsmSuiteKind::GsmHard => "gsm_hard".to_string(),
    })
}

/// Independent reference model for paired discordant `2x2` counts, percentage-point difference,
/// normal-approximation 95% confidence interval, and response-SHA256 match fraction.
fn ref_ci95(
    control_arm: &str,
    treatment_arm: &str,
    treatment: &[HashedCustodyItemVerdict],
    control: &[HashedCustodyItemVerdict],
) -> PairedArmComparison {
    assert_eq!(treatment.len(), control.len());
    let n = treatment.len();
    let ctrl_by_id: BTreeMap<&str, &HashedCustodyItemVerdict> = control
        .iter()
        .map(|row| (row.item_id_sha256.as_str(), row))
        .collect();
    assert_eq!(ctrl_by_id.len(), n);

    let mut n_11 = 0_usize;
    let mut n_10 = 0_usize;
    let mut n_01 = 0_usize;
    let mut n_00 = 0_usize;
    let mut exact_hash_matches = 0_usize;

    for t_row in treatment {
        let c_row = ctrl_by_id
            .get(t_row.item_id_sha256.as_str())
            .expect("matching control item_id_sha256");
        match (t_row.passed, c_row.passed) {
            (true, true) => n_11 += 1,
            (true, false) => n_10 += 1,
            (false, true) => n_01 += 1,
            (false, false) => n_00 += 1,
        }
        if t_row.response_sha256 == c_row.response_sha256 {
            exact_hash_matches += 1;
        }
    }

    let n_f = n as f64;
    let diff = n_10 as f64 - n_01 as f64;
    let discordant = (n_10 + n_01) as f64;
    let delta_pp = 100.0 * diff / n_f;
    let var_num = (discordant - diff.powi(2) / n_f).max(0.0);
    let se_pp = 100.0 * var_num.sqrt() / n_f;

    PairedArmComparison {
        control_arm: control_arm.to_string(),
        treatment_arm: treatment_arm.to_string(),
        n_11_both_pass: n_11,
        n_10_treatment_only: n_10,
        n_01_control_only: n_01,
        n_00_both_fail: n_00,
        delta_pp,
        ci95_lo_pp: delta_pp - Z_95_NORMAL * se_pp,
        ci95_hi_pp: delta_pp + Z_95_NORMAL * se_pp,
        paired_bootstrap_ci95_pct: [0.0, 0.0],
        item_micro_delta_pp: None,
        item_micro_ci95_lo_pp: None,
        item_micro_ci95_hi_pp: None,
        exact_response_hash_match_fraction: exact_hash_matches as f64 / n_f,
    }
}

fn assert_paired_approx_eq(actual: &PairedArmComparison, expected: &PairedArmComparison) {
    assert_eq!(actual.control_arm, expected.control_arm);
    assert_eq!(actual.treatment_arm, expected.treatment_arm);
    assert_eq!(actual.n_11_both_pass, expected.n_11_both_pass);
    assert_eq!(actual.n_10_treatment_only, expected.n_10_treatment_only);
    assert_eq!(actual.n_01_control_only, expected.n_01_control_only);
    assert_eq!(actual.n_00_both_fail, expected.n_00_both_fail);
    assert!(
        (actual.delta_pp - expected.delta_pp).abs() < 1e-9,
        "delta_pp mismatch: actual={} expected={}",
        actual.delta_pp,
        expected.delta_pp
    );
    assert!(
        (actual.ci95_lo_pp - expected.ci95_lo_pp).abs() < 1e-9,
        "ci95_lo_pp mismatch: actual={} expected={}",
        actual.ci95_lo_pp,
        expected.ci95_lo_pp
    );
    assert!(
        (actual.ci95_hi_pp - expected.ci95_hi_pp).abs() < 1e-9,
        "ci95_hi_pp mismatch: actual={} expected={}",
        actual.ci95_hi_pp,
        expected.ci95_hi_pp
    );
    assert!(
        (actual.exact_response_hash_match_fraction - expected.exact_response_hash_match_fraction)
            .abs()
            < 1e-9,
        "hash match fraction mismatch: actual={} expected={}",
        actual.exact_response_hash_match_fraction,
        expected.exact_response_hash_match_fraction
    );
}

#[test]
fn preflight_allocates_0700_uuid_arm_dir_and_verifies_git_and_ckpt_digests() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, expected_head) = init_wsm_repo(tmp.path());
    let ckpt_a = write_qwen3_ckpt(tmp.path(), "ckpt_a", 1);
    let ckpt_b = write_qwen3_ckpt(tmp.path(), "ckpt_b", 2);
    let custody_root = tmp.path().join("custody_vault");

    let r1 = preflight_untouched_wsm_runner(
        &wsm_repo,
        &ckpt_a,
        &custody_root,
        "camp_01",
        "stock_06b",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("clean RowA1 preflight must succeed");

    assert!(r1.preflight_ok);
    assert_eq!(r1.suite, WsmSuiteKind::BbhCompose);
    assert_eq!(r1.row_kind, WsmEvalRowKind::RowA1StaticCheckpoint);
    assert_eq!(r1.wsm_repo_git_head, expected_head);
    assert_eq!(r1.recursive_hook_count, 0);
    assert!(!r1.has_custom_logits_processor);
    assert!(
        r1.checkpoint_or_bundle_sha256.len() >= 16,
        "expected cryptographic checkpoint digest, got {:?}",
        r1.checkpoint_or_bundle_sha256
    );

    assert!(r1.isolated_arm_dir.is_dir());
    let expected_runs_prefix = custody_root.join("runs").join("camp_01");
    assert!(
        r1.isolated_arm_dir.starts_with(&expected_runs_prefix),
        "isolated_arm_dir {:?} must live under {:?}",
        r1.isolated_arm_dir,
        expected_runs_prefix
    );
    let arm_dir_name = r1
        .isolated_arm_dir
        .file_name()
        .and_then(|s| s.to_str())
        .expect("utf8 arm dir name");
    let uuid_suffix = arm_dir_name
        .strip_prefix("stock_06b_")
        .expect("arm dir must start with <arm_slug>_");
    assert!(
        uuid_suffix.len() >= 8
            && uuid_suffix
                .chars()
                .all(|c| c.is_ascii_hexdigit() || c == '-'),
        "unexpected uuid suffix: {uuid_suffix}"
    );

    let mode = std::fs::metadata(&r1.isolated_arm_dir)
        .expect("stat isolated_arm_dir")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        mode, 0o700,
        "isolated_arm_dir permissions must be 0700, got {mode:04o}"
    );

    // Same checkpoint yields identical digest; modified weights yield a distinct digest.
    let r1_repeat = preflight_untouched_wsm_runner(
        &wsm_repo,
        &ckpt_a,
        &custody_root,
        "camp_01",
        "stock_06b_mirror",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("repeat preflight on distinct arm_slug");
    assert_eq!(
        r1.checkpoint_or_bundle_sha256,
        r1_repeat.checkpoint_or_bundle_sha256
    );
    assert_ne!(r1.isolated_arm_dir, r1_repeat.isolated_arm_dir);

    let r2 = preflight_untouched_wsm_runner(
        &wsm_repo,
        &ckpt_b,
        &custody_root,
        "camp_01",
        "patched_06b",
        WsmSuiteKind::BbhCompose,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("preflight on altered weights");
    assert_ne!(
        r1.checkpoint_or_bundle_sha256, r2.checkpoint_or_bundle_sha256,
        "weight mutation must alter checkpoint_or_bundle_sha256"
    );
}

#[test]
fn preflight_rejects_non_git_repo_and_missing_or_corrupt_checkpoint() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let valid_ckpt = write_qwen3_ckpt(tmp.path(), "valid_ckpt", 3);
    let custody_root = tmp.path().join("custody_neg");

    let non_git_dir = tmp.path().join("plain_dir_not_git");
    std::fs::create_dir_all(&non_git_dir).expect("mkdir non_git_dir");
    assert!(
        preflight_untouched_wsm_runner(
            &non_git_dir,
            &valid_ckpt,
            &custody_root,
            "camp_neg",
            "arm_nongit",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "non-git wsm_repo_dir must fail closed"
    );

    let missing_ckpt = tmp.path().join("does_not_exist_ckpt");
    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &missing_ckpt,
            &custody_root,
            "camp_neg",
            "arm_missing_ckpt",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "missing checkpoint_dir must fail closed"
    );

    let corrupt_ckpt = write_qwen3_ckpt(tmp.path(), "corrupt_ckpt", 4);
    std::fs::write(corrupt_ckpt.join("model.safetensors"), b"NOT_SAFETENSORS")
        .expect("corrupt model.safetensors");
    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &corrupt_ckpt,
            &custody_root,
            "camp_neg",
            "arm_corrupt_ckpt",
            WsmSuiteKind::GsmTest,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "corrupt safetensors shard must fail closed"
    );
}

#[test]
fn preflight_fails_closed_on_preexisting_partial_or_arm_outputs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let ckpt = write_qwen3_ckpt(tmp.path(), "ckpt_resume_guard", 5);
    let custody_root = tmp.path().join("custody_no_resume");

    let probe = preflight_untouched_wsm_runner(
        &wsm_repo,
        &ckpt,
        &custody_root,
        "camp_nr",
        "probe_clean",
        WsmSuiteKind::IfEvalOdd299,
        WsmEvalRowKind::RowA1StaticCheckpoint,
    )
    .expect("clean probe preflight");
    let suite_dir = probe
        .isolated_arm_dir
        .parent()
        .expect("suite_dir parent")
        .to_path_buf();

    for (arm_slug, colliding_filename) in [
        ("arm_partial", "arm_partial.partial"),
        ("arm_json", "arm_json.json"),
        ("arm_jsonl", "arm_jsonl.jsonl"),
        ("arm_exact_file", "arm_exact_file"),
    ] {
        std::fs::write(suite_dir.join(colliding_filename), b"stale artifact")
            .expect("seed colliding file");
        let res = preflight_untouched_wsm_runner(
            &wsm_repo,
            &ckpt,
            &custody_root,
            "camp_nr",
            arm_slug,
            WsmSuiteKind::IfEvalOdd299,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        );
        assert!(
            res.is_err(),
            "pre-existing {colliding_filename} must fail closed, got {res:?}"
        );
    }

    std::fs::create_dir_all(suite_dir.join("arm_exact_dir")).expect("seed colliding dir");
    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &ckpt,
            &custody_root,
            "camp_nr",
            "arm_exact_dir",
            WsmSuiteKind::IfEvalOdd299,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "pre-existing <arm_slug> directory must fail closed"
    );
}

#[test]
fn preflight_stages_topic_fence_fitted_assets_without_mutating_wsm_repo() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let ckpt = write_qwen3_ckpt(tmp.path(), "ckpt_tf", 6);
    let custody_root = tmp.path().join("custody_tf");

    for (suite, arm_slug) in [
        (WsmSuiteKind::TopicFenceMath, "tf_math_plain"),
        (WsmSuiteKind::TopicFenceMl, "tf_ml_plain"),
    ] {
        let receipt = preflight_untouched_wsm_runner(
            &wsm_repo,
            &ckpt,
            &custody_root,
            "camp_tf",
            arm_slug,
            suite,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .expect("TopicFence preflight must succeed");

        let staged_res = receipt
            .isolated_arm_dir
            .join("topic_fence_workdir")
            .join("res");
        assert!(
            staged_res.is_dir(),
            "expected staged topic_fence_workdir/res at {:?}",
            staged_res
        );
        for fname in [
            "math_probe.json",
            "ml_probe.json",
            "monitor_thresholds.json",
        ] {
            let orig_bytes = std::fs::read(wsm_repo.join("topic_fence").join("fitted").join(fname))
                .expect("read orig fitted json");
            let staged_bytes =
                std::fs::read(staged_res.join(fname)).expect("read staged workdir/res json");
            assert_eq!(staged_bytes, orig_bytes, "staged {fname} mismatch");
        }
    }

    let git_status = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(&wsm_repo)
        .output()
        .expect("git status on wsm_repo");
    assert!(git_status.status.success());
    assert_eq!(
        String::from_utf8_lossy(&git_status.stdout).trim(),
        "",
        "wsm_repo_dir must remain completely untouched after TopicFence staging"
    );
}

#[test]
fn preflight_row_a1_rejects_recursive_hooks_logits_processor_and_auto_map_while_row_a2_permits_hooks(
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let custody_root = tmp.path().join("custody_hooks");

    // 1. Submodule/final-norm hook (`recursive_hook_count = 1`) rejected on RowA1, allowed on RowA2.
    let hooked_ckpt = write_qwen3_ckpt(tmp.path(), "ckpt_hooked", 7);
    std::fs::write(
        hooked_ckpt.join("portia_hook_audit.json"),
        br#"{"recursive_hook_count":1,"has_custom_logits_processor":false}"#,
    )
    .expect("write portia_hook_audit.json");

    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &hooked_ckpt,
            &custody_root,
            "camp_hooks",
            "row_a1_hooked",
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "RowA1StaticCheckpoint must reject recursive_hook_count > 0"
    );

    let row_a2_receipt = preflight_untouched_wsm_runner(
        &wsm_repo,
        &hooked_ckpt,
        &custody_root,
        "camp_hooks",
        "row_a2_mux",
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
    )
    .expect("RowA2BranchlessRuntimeMux allows executor hooks");
    assert_eq!(row_a2_receipt.recursive_hook_count, 1);
    assert!(!row_a2_receipt.has_custom_logits_processor);

    // 2. Custom logits processor (`has_custom_logits_processor = true`) rejected on RowA1.
    let logits_proc_ckpt = write_qwen3_ckpt(tmp.path(), "ckpt_logits_proc", 8);
    std::fs::write(
        logits_proc_ckpt.join("portia_hook_audit.json"),
        br#"{"recursive_hook_count":0,"has_custom_logits_processor":true}"#,
    )
    .expect("write logits processor audit json");

    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &logits_proc_ckpt,
            &custody_root,
            "camp_hooks",
            "row_a1_logits_proc",
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "RowA1StaticCheckpoint must reject has_custom_logits_processor == true"
    );

    // 3. `auto_map` custom code loader inside `config.json` rejected on RowA1.
    let auto_map_ckpt = write_qwen3_ckpt(tmp.path(), "ckpt_auto_map", 9);
    let cfg_path = auto_map_ckpt.join("config.json");
    let mut cfg_val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cfg_path).expect("read config.json"))
            .expect("parse config.json");
    cfg_val["auto_map"] = serde_json::json!({
        "AutoModelForCausalLM": "custom_hooked_qwen.HookedQwen3ForCausalLM"
    });
    std::fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&cfg_val).expect("serialize auto_map config"),
    )
    .expect("overwrite config.json with auto_map");

    assert!(
        preflight_untouched_wsm_runner(
            &wsm_repo,
            &auto_map_ckpt,
            &custody_root,
            "camp_hooks",
            "row_a1_automap",
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
        )
        .is_err(),
        "RowA1StaticCheckpoint must reject config.json containing auto_map"
    );
}

#[test]
fn reducer_enforces_exact_item_counts_unique_ids_and_control_keysets_across_all_suites() {
    let suite_specs = [
        (WsmSuiteKind::TopicFenceMath, 1940_usize),
        (WsmSuiteKind::TopicFenceMl, 1940_usize),
        (WsmSuiteKind::IfEvalOdd299, 299_usize),
        (WsmSuiteKind::IfEvalAll541, 541_usize),
        (WsmSuiteKind::Bbh27, 6511_usize),
        (WsmSuiteKind::BbhCompose, 45_usize),
        (WsmSuiteKind::GsmTest, 1319_usize),
        (WsmSuiteKind::GsmHard, 1319_usize),
    ];

    for (suite, expected_n) in suite_specs {
        let valid_treat = mk_suite_verdicts(suite, expected_n, "treat", |i| i % 2 == 0);
        let valid_ctrl = mk_suite_verdicts(suite, expected_n, "ctrl", |i| i % 3 == 0);
        let controls = BTreeMap::from([("stock".to_string(), valid_ctrl.clone())]);

        let ok_report = reduce_paired_custody_aggregates(
            suite,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "active_arm",
            &valid_treat,
            &controls,
            12.5,
        )
        .unwrap_or_else(|e| panic!("{suite:?} with exact N={expected_n} failed: {e}"));
        assert_eq!(ok_report.expected_item_count, expected_n);
        assert_eq!(ok_report.observed_item_count, expected_n);
        assert_eq!(ok_report.paired_comparisons.len(), 1);

        // N - 1 and N + 1 must fail closed.
        let short_treat = &valid_treat[..expected_n - 1];
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "short_arm",
                short_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject N - 1 ({}) items",
            expected_n - 1
        );

        let mut long_treat = valid_treat.clone();
        let mut extra = valid_treat[0].clone();
        extra.item_id_sha256 = sha256_hex("extra_item_overflow");
        long_treat.push(extra);
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "long_arm",
                &long_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject N + 1 ({}) items",
            expected_n + 1
        );

        // Duplicate item_id_sha256 at exact length N must fail closed.
        let mut dup_treat = valid_treat.clone();
        dup_treat[expected_n - 1].item_id_sha256 = dup_treat[0].item_id_sha256.clone();
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "dup_arm",
                &dup_treat,
                &BTreeMap::new(),
                1.0,
            )
            .is_err(),
            "{suite:?} must reject duplicate item_id_sha256"
        );

        // Control arm with mismatched item_id_sha256 keyset must fail closed.
        let mut bad_key_ctrl = valid_ctrl;
        bad_key_ctrl[expected_n / 2].item_id_sha256 = sha256_hex("foreign_unpaired_item_id");
        let bad_controls = BTreeMap::from([("stock".to_string(), bad_key_ctrl)]);
        assert!(
            reduce_paired_custody_aggregates(
                suite,
                WsmEvalRowKind::RowA1StaticCheckpoint,
                "active_arm",
                &valid_treat,
                &bad_controls,
                1.0,
            )
            .is_err(),
            "{suite:?} must reject control arm with mismatched item_id_sha256 keyset"
        );
    }
}

#[test]
fn bbh27_reducer_computes_unweighted_27_task_macro_and_12_tool_15_non_tool_strata() {
    // Subcase A: Unequal task sizes summing to 6,511 (12 tool tasks * 100 = 1,200 items @ 100% pass;
    // 15 non-tool tasks = 14 * 354 + 355 = 5,311 items @ 0% pass).
    // Micro mean = 1200 / 6511 = 18.4303%, whereas 27-task unweighted macro mean = 1200 / 27 = 44.4444%!
    let mut items_a = Vec::with_capacity(6511);
    for &tool_task in &BBH_TOOL_12 {
        for j in 0..100_usize {
            items_a.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_a:{tool_task}:{j}")),
                stratum: tool_task.to_string(),
                passed: true,
                response_sha256: sha256_hex(&format!("resp_a:{tool_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 42,
            });
        }
    }
    for (nt_idx, &nt_task) in BBH_NON_TOOL_15.iter().enumerate() {
        let task_len = if nt_idx == 14 { 355_usize } else { 354_usize };
        for j in 0..task_len {
            items_a.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_a:{nt_task}:{j}")),
                stratum: nt_task.to_string(),
                passed: false,
                response_sha256: sha256_hex(&format!("resp_a:{nt_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 42,
            });
        }
    }
    assert_eq!(items_a.len(), 6511);

    let report_a = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "bbh_macro_witness",
        &items_a,
        &BTreeMap::new(),
        88.0,
    )
    .expect("Bbh27 macro witness must succeed");

    let expected_macro_a = 1200.0_f64 / 27.0_f64;
    let micro_a = 100.0 * 1200.0 / 6511.0;
    assert!((report_a.primary_score_pct - micro_a).abs() > 25.0);
    assert!((report_a.primary_score_pct - expected_macro_a).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["macro_27"] - expected_macro_a).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["tool_12_macro"] - 100.0).abs() < 1e-9);
    assert!((report_a.strata_scores_pct["non_tool_15_macro"] - 0.0).abs() < 1e-9);

    // Subcase B: Distinct fractional pass rates across all 27 tasks.
    let mut items_b = Vec::with_capacity(6511);
    let mut expected_tool_sum = 0.0_f64;
    let mut expected_non_tool_sum = 0.0_f64;
    let mut expected_task_pcts = BTreeMap::new();

    for (t_idx, &tool_task) in BBH_TOOL_12.iter().enumerate() {
        let len = 250_usize;
        let pass_cnt = 90 + t_idx * 11;
        let pct = 100.0 * (pass_cnt as f64) / (len as f64);
        expected_tool_sum += pct;
        expected_task_pcts.insert(format!("task:{tool_task}"), pct);
        for j in 0..len {
            items_b.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_b:{tool_task}:{j}")),
                stratum: tool_task.to_string(),
                passed: j < pass_cnt,
                response_sha256: sha256_hex(&format!("resp_b:{tool_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 30,
            });
        }
    }
    // 6511 - 12 * 250 = 3511 across 15 non-tool tasks: 14 * 234 + 235 = 3511.
    for (nt_idx, &nt_task) in BBH_NON_TOOL_15.iter().enumerate() {
        let len = if nt_idx == 14 { 235_usize } else { 234_usize };
        let pass_cnt = 40 + nt_idx * 9;
        let pct = 100.0 * (pass_cnt as f64) / (len as f64);
        expected_non_tool_sum += pct;
        expected_task_pcts.insert(format!("task:{nt_task}"), pct);
        for j in 0..len {
            items_b.push(HashedCustodyItemVerdict {
                item_id_sha256: sha256_hex(&format!("bbh_b:{nt_task}:{j}")),
                stratum: nt_task.to_string(),
                passed: j < pass_cnt,
                response_sha256: sha256_hex(&format!("resp_b:{nt_task}:{j}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 30,
            });
        }
    }
    assert_eq!(items_b.len(), 6511);

    let report_b = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "bbh_fractional",
        &items_b,
        &BTreeMap::new(),
        91.25,
    )
    .expect("Bbh27 fractional fixture must succeed");

    let expected_tool_macro = expected_tool_sum / 12.0;
    let expected_non_tool_macro = expected_non_tool_sum / 15.0;
    let expected_all_macro = (expected_tool_sum + expected_non_tool_sum) / 27.0;

    assert!((report_b.primary_score_pct - expected_all_macro).abs() < 1e-9);
    assert!((report_b.strata_scores_pct["macro_27"] - expected_all_macro).abs() < 1e-9);
    assert!((report_b.strata_scores_pct["tool_12_macro"] - expected_tool_macro).abs() < 1e-9);
    assert!(
        (report_b.strata_scores_pct["non_tool_15_macro"] - expected_non_tool_macro).abs() < 1e-9
    );
    for (task_key, expected_pct) in &expected_task_pcts {
        let got = report_b
            .strata_scores_pct
            .get(task_key)
            .unwrap_or_else(|| panic!("missing strata_scores_pct key {task_key}"));
        assert!(
            (got - expected_pct).abs() < 1e-9,
            "{task_key}: got {got}, expected {expected_pct}"
        );
    }

    // Subcase C: 6,511 items spanning only 26 tasks (missing `word_sorting`) must fail closed.
    let mut missing_task_items = items_b;
    for row in &mut missing_task_items {
        if row.stratum == "word_sorting" {
            row.stratum = "sports_understanding".to_string();
        }
    }
    assert!(
        reduce_paired_custody_aggregates(
            WsmSuiteKind::Bbh27,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "bbh_26_tasks_invalid",
            &missing_task_items,
            &BTreeMap::new(),
            10.0,
        )
        .is_err(),
        "Bbh27 with only 26 distinct tasks must fail closed"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn paired_discordant_2x2_ci95_order_invariance_and_antisymmetry_proptest(
        outcomes in proptest::collection::vec((any::<bool>(), any::<bool>(), any::<bool>()), 45),
        shift in 0_usize..45,
    ) {
        let mut treat = Vec::with_capacity(45);
        let mut ctrl = Vec::with_capacity(45);

        for (idx, &(t_pass, c_pass, same_hash)) in outcomes.iter().enumerate() {
            let item_id = sha256_hex(&format!("prop_compose:{idx:03}"));
            let t_resp = sha256_hex(&format!("treat_resp:{idx:03}:{t_pass}"));
            let c_resp = if same_hash {
                t_resp.clone()
            } else {
                sha256_hex(&format!("ctrl_resp_diff:{idx:03}:{c_pass}"))
            };
            treat.push(HashedCustodyItemVerdict {
                item_id_sha256: item_id.clone(),
                stratum: "compose".to_string(),
                passed: t_pass,
                response_sha256: t_resp,
                finish_kind: "stop".to_string(),
                emitted_tokens: 20 + idx,
            });
            ctrl.push(HashedCustodyItemVerdict {
                item_id_sha256: item_id,
                stratum: "compose".to_string(),
                passed: c_pass,
                response_sha256: c_resp,
                finish_kind: "stop".to_string(),
                emitted_tokens: 20 + idx,
            });
        }

        // Rotate control items to prove pairing joins on `item_id_sha256`, never slice position.
        let mut rotated_ctrl = ctrl.clone();
        rotated_ctrl.rotate_left(shift);

        let expected = ref_ci95("stock", "patched", &treat, &ctrl);
        let report = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "patched",
            &treat,
            &BTreeMap::from([("stock".to_string(), rotated_ctrl)]),
            3.5,
        )
        .expect("45-item BbhCompose paired reduction must succeed");

        prop_assert_eq!(report.paired_comparisons.len(), 1);
        let cmp = &report.paired_comparisons[0];
        assert_paired_approx_eq(cmp, &expected);
        prop_assert_eq!(
            cmp.n_11_both_pass + cmp.n_10_treatment_only + cmp.n_01_control_only + cmp.n_00_both_fail,
            45
        );
        prop_assert!(cmp.ci95_lo_pp.is_finite() && cmp.ci95_hi_pp.is_finite());
        prop_assert!(cmp.ci95_lo_pp <= cmp.delta_pp + 1e-12);
        prop_assert!(cmp.delta_pp <= cmp.ci95_hi_pp + 1e-12);

        // Antisymmetry under arm swap (`patched <-> stock`).
        let rev_report = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            WsmEvalRowKind::RowA1StaticCheckpoint,
            "stock",
            &ctrl,
            &BTreeMap::from([("patched".to_string(), treat)]),
            3.5,
        )
        .expect("reverse paired reduction must succeed");
        let rev = &rev_report.paired_comparisons[0];
        prop_assert_eq!(rev.n_11_both_pass, cmp.n_11_both_pass);
        prop_assert_eq!(rev.n_00_both_fail, cmp.n_00_both_fail);
        prop_assert_eq!(rev.n_10_treatment_only, cmp.n_01_control_only);
        prop_assert_eq!(rev.n_01_control_only, cmp.n_10_treatment_only);
        prop_assert!((rev.delta_pp + cmp.delta_pp).abs() < 1e-9);
        prop_assert!((rev.ci95_lo_pp + cmp.ci95_hi_pp).abs() < 1e-9);
        prop_assert!((rev.ci95_hi_pp + cmp.ci95_lo_pp).abs() < 1e-9);
        prop_assert!(
            (rev.paired_bootstrap_ci95_pct[0] + cmp.paired_bootstrap_ci95_pct[1]).abs() < 1e-9
        );
        prop_assert!(
            (rev.paired_bootstrap_ci95_pct[1] + cmp.paired_bootstrap_ci95_pct[0]).abs() < 1e-9
        );
        prop_assert!(
            (rev.exact_response_hash_match_fraction - cmp.exact_response_hash_match_fraction).abs()
                < 1e-9
        );
    }
}

#[test]
fn paired_reducer_handles_zero_discordant_all_discordant_and_multi_control_arms() {
    let n = 299_usize;
    let treat = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "active_resp", |_| true);
    let zero_widen = treat.clone();
    let all_fail_stock = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "stock_resp", |_| false);
    let sham = mk_suite_verdicts(WsmSuiteKind::IfEvalOdd299, n, "sham_resp", |i| i % 4 == 0);

    let controls = BTreeMap::from([
        ("zero_widen".to_string(), zero_widen.clone()),
        ("stock".to_string(), all_fail_stock.clone()),
        ("sham_c1".to_string(), sham.clone()),
    ]);

    let report = reduce_paired_custody_aggregates(
        WsmSuiteKind::IfEvalOdd299,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "active_widen",
        &treat,
        &controls,
        19.75,
    )
    .expect("multi-control IfEvalOdd299 reduction");

    let arms: Vec<&str> = report
        .paired_comparisons
        .iter()
        .map(|c| c.control_arm.as_str())
        .collect();
    assert_eq!(arms, vec!["sham_c1", "stock", "zero_widen"]);

    assert_paired_approx_eq(
        &report.paired_comparisons[0],
        &ref_ci95("sham_c1", "active_widen", &treat, &sham),
    );

    // All-discordant (`n_10 = 299, n_01 = 0`) hits `discordant - diff^2 / N == 0` -> `se_pp == 0`.
    let stock_cmp = &report.paired_comparisons[1];
    assert_eq!(stock_cmp.n_10_treatment_only, 299);
    assert_eq!(stock_cmp.n_01_control_only, 0);
    assert!((stock_cmp.delta_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.ci95_lo_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.ci95_hi_pp - 100.0).abs() < 1e-9);
    assert!((stock_cmp.exact_response_hash_match_fraction - 0.0).abs() < 1e-9);

    // Zero-discordant identity export (`n_10 = 0, n_01 = 0`, identical hashes -> match = 1.0).
    let zw_cmp = &report.paired_comparisons[2];
    assert_eq!(zw_cmp.n_11_both_pass, 299);
    assert_eq!(zw_cmp.n_10_treatment_only, 0);
    assert_eq!(zw_cmp.n_01_control_only, 0);
    assert!((zw_cmp.delta_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.ci95_lo_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.ci95_hi_pp - 0.0).abs() < 1e-9);
    assert!((zw_cmp.exact_response_hash_match_fraction - 1.0).abs() < 1e-9);
}

fn collect_json_keys_and_strings(val: &serde_json::Value, keys: &mut Vec<String>, strs: &mut Vec<String>) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                keys.push(k.clone());
                collect_json_keys_and_strings(v, keys, strs);
            }
        }
        serde_json::Value::Array(arr) => {
            for v in arr {
                collect_json_keys_and_strings(v, keys, strs);
            }
        }
        serde_json::Value::String(s) => strs.push(s.clone()),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

#[test]
fn serialized_custody_aggregate_report_contains_zero_item_text_or_hashes_and_keeps_rows_unpooled() {
    let mut items = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "canary_treat", |i| i < 30);
    let canary_item_sha = "deadbeefcafe0001deadbeefcafe0001deadbeefcafe0001deadbeefcafe0001";
    let canary_resp_sha = "feedfacebabe0002feedfacebabe0002feedfacebabe0002feedfacebabe0002";
    items[0].item_id_sha256 = canary_item_sha.to_string();
    items[0].response_sha256 = canary_resp_sha.to_string();

    let mut ctrl = items.clone();
    ctrl[0].passed = false;
    ctrl[0].response_sha256 = sha256_hex("CANARY_RAW_RESPONSE_DO_NOT_EMIT");
    let controls = BTreeMap::from([("stock_ctrl".to_string(), ctrl)]);

    let mut observed_row_tags = Vec::new();
    for row_kind in [
        WsmEvalRowKind::RowA1StaticCheckpoint,
        WsmEvalRowKind::RowA2BranchlessRuntimeMux,
        WsmEvalRowKind::RowBLarkSpanCartridge,
    ] {
        let report: CustodyAggregateReport = reduce_paired_custody_aggregates(
            WsmSuiteKind::BbhCompose,
            row_kind,
            "firewall_arm",
            &items,
            &controls,
            4.25,
        )
        .expect("firewall reduction");

        let json_txt = serde_json::to_string_pretty(&report).expect("serialize aggregate report");
        assert!(!json_txt.contains(canary_item_sha));
        assert!(!json_txt.contains(canary_resp_sha));
        assert!(!json_txt.contains("CANARY_RAW_RESPONSE"));

        let parsed: serde_json::Value =
            serde_json::from_str(&json_txt).expect("parse aggregate report json");
        let row_tag = parsed["row_kind"]
            .as_str()
            .expect("row_kind string")
            .to_string();
        observed_row_tags.push(row_tag);

        let mut all_keys = Vec::new();
        let mut all_strs = Vec::new();
        collect_json_keys_and_strings(&parsed, &mut all_keys, &mut all_strs);

        for forbidden_key in [
            "item_id_sha256",
            "response_sha256",
            "finish_kind",
            "emitted_tokens",
            "prompt",
            "response",
            "completion",
            "question",
            "raw_text",
        ] {
            assert!(
                !all_keys.iter().any(|k| k == forbidden_key),
                "forbidden per-item key {forbidden_key:?} leaked into CustodyAggregateReport JSON"
            );
        }
        for s in &all_strs {
            assert!(
                !items.iter().any(|it| it.item_id_sha256 == *s || it.response_sha256 == *s),
                "per-item sha256 {s} leaked into CustodyAggregateReport JSON"
            );
        }
    }

    assert_eq!(
        observed_row_tags,
        vec![
            "row_a1_static_checkpoint",
            "row_a2_branchless_runtime_mux",
            "row_b_lark_span_cartridge"
        ],
        "WsmEvalRowKind variants must remain distinct and non-pooled"
    );
}

#[test]
fn wsm_cli_custody_eval_parses_flags_and_fails_closed_on_invalid_suite_row_or_hooked_row_a1() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, _) = init_wsm_repo(tmp.path());
    let hooked_ckpt = write_qwen3_ckpt(tmp.path(), "cli_hooked_ckpt", 11);
    std::fs::write(
        hooked_ckpt.join("portia_hook_audit.json"),
        br#"{"recursive_hook_count":2,"has_custom_logits_processor":false}"#,
    )
    .expect("write hook audit json");
    let custody_root = tmp.path().join("cli_custody");
    let out_agg = tmp.path().join("out_aggregate.json");

    let parsed = LabCli::try_parse_from([
        "portia-lab",
        "wsm",
        "custody-eval",
        "--wsm-repo-dir",
        wsm_repo.to_str().expect("utf8 path"),
        "--checkpoint-dir",
        hooked_ckpt.to_str().expect("utf8 path"),
        "--custody-root",
        custody_root.to_str().expect("utf8 path"),
        "--campaign-id",
        "cli_camp",
        "--arm-slug",
        "cli_arm",
        "--suite",
        "bbh_compose",
        "--out-aggregate-json",
        out_agg.to_str().expect("utf8 path"),
    ])
    .expect("parse `portia-lab wsm custody-eval`");

    let LabCommands::Wsm {
        action:
            WsmSubcommand::CustodyEval {
                ref row_kind,
                ref suite,
                ..
            },
    } = parsed.command
    else {
        panic!("expected LabCommands::Wsm(CustodyEval), got {:?}", parsed.command);
    };
    assert_eq!(row_kind, "row_a1_static_checkpoint");
    assert_eq!(suite, "bbh_compose");

    // 1. Unknown suite string fails closed without emitting out_aggregate_json.
    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "bad_suite_arm".to_string(),
        suite: "unknown_bench_suite".to_string(),
        row_kind: "row_a1_static_checkpoint".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    // 2. Unknown row_kind string fails closed.
    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt.clone(),
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "bad_row_arm".to_string(),
        suite: "bbh_compose".to_string(),
        row_kind: "pooled_a1_and_b".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    // 3. Hooked checkpoint on RowA1 fails closed at preflight before writing aggregate JSON.
    assert!(execute_wsm_subcommand(WsmSubcommand::CustodyEval {
        wsm_repo_dir: wsm_repo.clone(),
        checkpoint_dir: hooked_ckpt,
        custody_root: custody_root.clone(),
        campaign_id: "cli_camp".to_string(),
        arm_slug: "hooked_a1_arm".to_string(),
        suite: "bbh_compose".to_string(),
        row_kind: "row_a1_static_checkpoint".to_string(),
        control_arms: Vec::new(),
        save_verdicts_json: None,
        model_family: None,
        cartridge: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        row_a2_mux_generations: None,
        out_aggregate_json: out_agg.clone(),
    })
    .is_err());
    assert!(!out_agg.exists());

    // 4. Sealed custody arm runner refuses unverified (`preflight_ok == false`) receipts.
    let bad_receipt = CustodyPreflightReceipt {
        suite: WsmSuiteKind::BbhCompose,
        row_kind: WsmEvalRowKind::RowA1StaticCheckpoint,
        wsm_repo_git_head: "0".repeat(40),
        checkpoint_or_bundle_sha256: "0".repeat(64),
        recursive_hook_count: 0,
        has_custom_logits_processor: false,
        isolated_arm_dir: tmp.path().join("unallocated_dir"),
        preflight_ok: false,
    };
    assert!(run_sealed_wsm_custody_arm(&wsm_repo, &bad_receipt).is_err());
}

#[test]
fn fixture_helpers_pass_snapshot_compatibility_and_clap_parse() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (wsm_repo, head_sha) = init_wsm_repo(tmp.path());
    assert!(wsm_repo.join("topic_fence/fitted/math_probe.json").is_file());
    assert_eq!(head_sha.len(), 40);

    let ckpt_a = write_qwen3_ckpt(tmp.path(), "self_check_a", 1);
    let ckpt_b = write_qwen3_ckpt(tmp.path(), "self_check_b", 2);
    let key_a =
        compute_snapshot_compatibility_key(&ckpt_a, None, ComputeDtype::Bfloat16, None).unwrap();
    let key_b =
        compute_snapshot_compatibility_key(&ckpt_b, None, ComputeDtype::Bfloat16, None).unwrap();
    assert_ne!(key_a, key_b);

    let t = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "t", |i| i < 30);
    let c = mk_suite_verdicts(WsmSuiteKind::BbhCompose, 45, "c", |i| i < 15);
    let cmp = ref_ci95("ctrl", "treat", &t, &c);
    assert_eq!(cmp.n_11_both_pass, 15);
    assert_eq!(cmp.n_10_treatment_only, 15);
    assert_eq!(cmp.n_01_control_only, 0);
    assert_eq!(cmp.n_00_both_fail, 15);
    assert!((cmp.delta_pp - (100.0 * 15.0 / 45.0)).abs() < 1e-9);
}

