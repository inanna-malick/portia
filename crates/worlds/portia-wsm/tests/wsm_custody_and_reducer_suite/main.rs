//! Blinded integration & `proptest` suite for sealed untouched WSM scorer custody,
//! `RowA1` pure-weights hook/processor preflight, `27`-task / `12`-tool / `15`-non-tool BBH macro
//! reduction, paired discordant 95% CIs, and the zero-raw-text aggregate firewall (`Brick 2B6`).

use clap::Parser;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_core::ComputeDtype;
use portia_wsm::wsm_cmd::custody_preflight::{
    preflight_untouched_wsm_runner, CustodyPreflightReceipt, WsmEvalRowKind, WsmSuiteKind,
};
use portia_wsm::wsm_cmd::custody_runner::{
    reduce_paired_custody_aggregates, run_sealed_wsm_custody_arm, CustodyAggregateReport,
    HashedCustodyItemVerdict, PairedArmComparison,
};
use portia_wsm::{execute_wsm_subcommand, WsmCli, WsmSubcommand};
use proptest::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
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
fn preflight_allocates_uuid_arm_dir_and_verifies_git_and_ckpt_digests() {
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
        "empty non-git wsm_repo_dir without dataset files must fail closed"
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

mod reducer_and_cli;
