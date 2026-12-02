use super::write_postthink_smoke_bank_at;
use crate::nursery_cmd::{
    load_scenario_bank_json, run_oracle_capture_harvest_configured, run_procedural_nursery_tree_sweep,
    NurseryDecodePreset, OracleCaptureHarvestConfig, ProceduralTreeRunConfig,
};
use anyhow::{ensure, Context, Result};
use portia_arch::model_identity::WorkerLaunchOptions;
use portia_compiler::cartridge_compile::gpu_fit::FitEvidence;
use portia_core::CartridgeRequestSpec;
use portia_nursery::procedural_sql::ArcTemplate;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

#[test]
fn rollout_report_siblings_reuse_reference_trees_and_merge_measured_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts").canonicalize()?;
    let checkpoint = dir.path().join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let made = Command::new(&python)
        .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"))
        .arg("--write-checkpoint").arg(&checkpoint)
        .env("PYTHONPATH", &scripts).env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1")
        .output()?;
    ensure!(made.status.success(), "tiny SQL checkpoint: {}", String::from_utf8_lossy(&made.stderr));

    let quoted = |p: &Path| format!("'{}'", p.to_string_lossy().replace('\'', "'\\''"));
    let family = "Qwen/Qwen3.5-0.8B";
    let model = checkpoint.to_str().context("checkpoint path is not UTF-8")?;
    let worker = format!(
        "env CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 {} {} --model-path {} --model-family {family} --cartridge-json none",
        quoted(Path::new(&python)), quoted(&scripts.join("portia_qwen_stdio_worker.py")), quoted(&checkpoint)
    );
    let launch = WorkerLaunchOptions { model_family: Some(family.into()), ..Default::default() };
    let bank_file = dir.path().join("calibration.json");
    write_postthink_smoke_bank_at(&bank_file, Some(ArcTemplate::DispatchWatermark))?;
    let bank = load_scenario_bank_json(&bank_file)?;
    let bank_sha = bank.content_identity()?.bank_content_sha256;
    let mut reports = Vec::new();
    for tree in &bank.trees {
        let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            record_calibration_rollout: true,
            model: model.into(),
            cartridge: CartridgeRequestSpec::UnpatchedBase,
            worker_cmd: Some(worker.clone()),
            launch_options: launch.clone(),
            channel: bank.channel,
            loaded_bank: Some(bank.clone()),
            load_bank_path: Some(bank_file.clone()),
            only_episode: Some(tree.episode_index),
            only_node: Some(0),
            max_total_nodes: 1,
            max_turns: 1,
            jobs: 1,
            decode_preset: NurseryDecodePreset::WindTunnelRapid,
            structural_only: true,
            ..Default::default()
        })?;
        assert_eq!(report.episodes.len(), 1);
        assert_eq!(report.episodes[0].tree_id, tree.tree_id);
        let node = &report.episodes[0].nodes[0];
        let room = node.rollout.as_ref().context("missing measured live room")?;
        ensure!(!node.turns.is_empty() && !room.spans.is_empty(), "stock worker recorded no complete turn for {}", tree.tree_id);
        let bytes = serde_json::to_vec(&report)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let path = dir.path().join(format!("episode-{}.json", tree.episode_index));
        fs::write(&path, bytes)?;
        reports.push((path, digest, room.transcript_sha256.clone()));
    }
    assert_eq!(reports.len(), 2);
    let trees = bank.trees.iter().map(|tree|
        bank.prepare_tree(tree.clone(), None, false, None, 1, Some(&bank_file)).map(|(tree, _)| tree)
    ).collect::<Result<Vec<_>>>()?;
    let config = OracleCaptureHarvestConfig {
        model_family: family.into(), checkpoint_dir: Some(checkpoint.clone()),
        reference_bank_sha256: Some(bank_sha.clone()), load_bank_trees: Some(trees),
        channel: bank.channel, seed: bank.seed, episodes: 2, jobs: 1, target_layer: Some(1),
        ..Default::default()
    };
    let run = |name: &str, inputs: &[usize]| -> Result<_> {
        let capture = dir.path().join(format!("{name}.json"));
        let config = OracleCaptureHarvestConfig {
            rollout_reports: inputs.iter().map(|&i| (reports[i].0.clone(), bank_sha.clone())).collect(),
            ..config.clone()
        };
        let receipt = run_oracle_capture_harvest_configured(
            model, &CartridgeRequestSpec::UnpatchedBase, Some(&worker), &launch, &config, &capture,
        )?;
        let bundle: serde_json::Value = serde_json::from_slice(&fs::read(&capture)?)?;
        let fit: FitEvidence = serde_json::from_value(bundle["fit_evidence"].clone())?;
        let sidecar = bundle["activations_safetensors"].as_str().context("missing activation sidecar")?;
        let activation_sha = format!("{:x}", Sha256::digest(fs::read(dir.path().join(sidecar))?));
        assert_eq!(bundle["activations_safetensors_sha256"], activation_sha);
        assert_eq!(receipt.reference_trees_acquired, if inputs.is_empty() { 2 } else { 0 });
        assert_eq!(receipt.reference_trees_reused, if inputs.is_empty() { 0 } else { 2 });
        let expected = inputs.iter().map(|&i| (reports[i].1.clone(), bank_sha.clone())).collect::<BTreeMap<_,_>>();
        assert_eq!(fit.physical_histories.rollout_reports, expected);
        if !inputs.is_empty() {
            let acquisition = fit.physical_histories.acquisition.as_ref().context("registered stock report lacks its source")?;
            assert_eq!(Some(acquisition.substrate_sha256()), fit.installed_substrate_sha256.as_deref());
            for h in &fit.physical_histories.tapes { acquisition.verify_history(h)?; }
        }
        for &i in inputs {
            assert!(fit.physical_histories.rollout_rows.values().any(|r|
                r.report_sha256 == reports[i].1 && r.transcript_sha256 == reports[i].2 && r.bank_sha256 == bank_sha
            ), "no captured fork from registered input {}", reports[i].1);
        }
        Ok((receipt.total_captured_states, fit.physical_histories.rollout_rows, activation_sha))
    };
    let base = run("base", &[])?;
    assert!(base.1.is_empty());
    let one = run("one", &[0])?;
    let two = run("two", &[0, 1])?;
    assert_eq!(one.0, base.0 + one.1.len());
    assert_eq!(two.0, base.0 + two.1.len());
    assert!(base.0 < one.0 && one.0 < two.0);
    assert_ne!(base.2, one.2);
    assert_ne!(one.2, two.2);
    assert_eq!(run("duplicate-reversed", &[1, 0, 1])?, two);
    Ok(())
}
