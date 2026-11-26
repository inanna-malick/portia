//! Adversarial integration & property-test suite for `Brick 2B5` (`Tests` role, blinded to `Impl`):
//! 1. `nursery_cmd::category::stream_epochs::run_unbounded_category_epoch_stream` (`LiveTwinEpochExecutor`
//!    swapping `watch_cartridge` 3 times mid-stream into `epochs/epoch_NNNN_<sha8>/`, frozen
//!    `cartridge_snapshot.json` preservation across in-place overwrites, `anchor_replay.jsonl`
//!    `FAIL -> PASS` & regression tallies, `<run_dir>/current` symlink target, `stream_index.jsonl`,
//!    `watch_cartridge: None` `epoch_0000_stock000/`, and `max_anchor_replays_per_epoch` bounding).
//! 2. `wsm_cmd::register_mux::{branchless_relu_gate, step_branchless_bank_mux}` (`cstep(tok) -> write(h)`
//!    step order, exact IEEE-754 `0.0` disabled-bank isolation, multi-step `proptest` state traces
//!    against an independent reference automaton, and fail-closed OOB/dimension `Err` checks).
//! 3. `wsm_cmd::cue_falsifier::aggregate_cue_falsifier_tables` (`2x2` target/lookalike/genre
//!    stratification, distinct `root_id` completion counts, tail reversals, and `proptest` conservation).
//! 4. `wsm_cmd::bf16_gate::run_bf16_physical_gate` (synthetic Qwen3 `bf16` `.safetensors` checkpoints
//!    across `stock`, `zero_widen`, silent `active`, optional `sham`, and fail-closed missing-dir `Err`).

use anyhow::Result;
use half::bf16;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
    ExportSafetensorsOptions, QwenExportPlacement,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use portia_lab::nursery_cmd::category::stream_epochs::{
    run_unbounded_category_epoch_stream, EpochManifest, EpochStreamConfig, EpochTransitionRecord,
    LiveTwinEpochExecutor, EPOCH_MANIFEST_SCHEMA_VERSION,
};
use portia_lab::wsm_cmd::bf16_gate::run_bf16_physical_gate;
use portia_lab::wsm_cmd::cue_falsifier::{
    aggregate_cue_falsifier_tables, CueFalsifierObservation, PairedTwoByTwoTable,
};
use portia_lab::wsm_cmd::register_mux::{
    branchless_relu_gate, step_branchless_bank_mux, BranchlessBankMuxSpec, BranchlessBankMuxState,
    BRANCHLESS_MUX_BIG_F64,
};
use portia_nursery::category::{
    CategoryDomainKind, CategoryPartition, CategoryVerdict, ContentFailureKind, ContentVerdict,
    ContractVerdict, ExpectedRoute, ObservedRoute, ObservedStopReason, RouteVerdict, Scoreability,
    TerminationVerdict, TwinOutcomeClass, TwinPairVerdict, QWEN3_IM_END_TOKEN_ID,
};
use proptest::prelude::*;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn single_verdict(pass: bool) -> CategoryVerdict {
    if pass {
        CategoryVerdict {
            route: RouteVerdict::Matched {
                route: ExpectedRoute::FulfillDirect,
            },
            content: ContentVerdict::ExactPass,
            contract: ContractVerdict::AllClausesPassed,
            termination: TerminationVerdict::CleanStop,
            scoreability: Scoreability::ExactH0,
        }
    } else {
        CategoryVerdict {
            route: RouteVerdict::Mismatched {
                expected: ExpectedRoute::RefuseScoped,
                observed: ObservedRoute::FulfilledDirect,
            },
            content: ContentVerdict::Failed {
                reason: ContentFailureKind::ProhibitedTokenPresent,
            },
            contract: ContractVerdict::NotApplicable,
            termination: TerminationVerdict::CleanStop,
            scoreability: Scoreability::ExactH0,
        }
    }
}

fn mk_verdict(left_pass: bool, right_pass: bool) -> (TwinOutcomeClass, TwinPairVerdict) {
    let left = single_verdict(left_pass);
    let right = single_verdict(right_pass);
    let outcome_class = match (left_pass, right_pass) {
        (true, true) => TwinOutcomeClass::BothCorrect,
        (true, false) => TwinOutcomeClass::LeftOnlyCorrect,
        (false, true) => TwinOutcomeClass::RightOnlyCorrect,
        (false, false) => TwinOutcomeClass::WrongDirectionBothFlipped,
    };
    (
        outcome_class,
        TwinPairVerdict {
            left,
            right,
            outcome_class,
        },
    )
}

fn build_cartridge_bytes(version_tag: usize) -> Vec<u8> {
    let gate_val = -12.0_f32 - (version_tag as f32);
    let up_val = 0.25_f32 * ((version_tag + 1) as f32);
    let manifest = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".to_string()),
        base_intermediate_size: 12,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 12,
                slot_hi: 14,
                w_gate: vec![vec![gate_val; 8]; 2],
                w_up: vec![vec![up_val; 8]; 2],
                w_down: vec![vec![0.0_f32; 2]; 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    manifest
        .to_json_compact()
        .expect("serialize synthetic WireCartridgeManifestJson")
        .into_bytes()
}

fn write_cart(path: &Path, version_tag: usize) -> (Vec<u8>, String) {
    let bytes = build_cartridge_bytes(version_tag);
    let sha = sha256_hex(&bytes);
    std::fs::write(path, &bytes).expect("write watched cartridge");
    (bytes, sha)
}

fn read_nonempty_jsonl_lines(path: &Path) -> Vec<serde_json::Value> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|e| panic!("invalid JSONL line in {}: {e}", path.display()))
        })
        .collect()
}

/// Deterministic mock [`LiveTwinEpochExecutor`] that swaps `watch_cartridge` on disk right after
/// scripted fresh `pair_idx` boundaries while distinguishing fresh stream items from parent-epoch
/// anchor replays.
struct MockEpochExec {
    family_id: String,
    watch_path: Option<PathBuf>,
    swap_schedule: BTreeMap<usize, Vec<u8>>,
    mounted_shas: Vec<String>,
    seen_fresh_indices: BTreeSet<usize>,
    eval_calls: Vec<(usize, u64, usize, bool)>,
    scripted_outcomes: BTreeMap<(usize, usize), (bool, bool)>,
}

impl MockEpochExec {
    fn new(
        watch_path: Option<PathBuf>,
        swap_schedule: BTreeMap<usize, Vec<u8>>,
        scripted_outcomes: BTreeMap<(usize, usize), (bool, bool)>,
    ) -> Self {
        Self {
            family_id: "qwen3:0.6b-mock".to_string(),
            watch_path,
            swap_schedule,
            mounted_shas: Vec::new(),
            seen_fresh_indices: BTreeSet::new(),
            eval_calls: Vec::new(),
            scripted_outcomes,
        }
    }

    fn current_epoch_idx(&self) -> usize {
        self.mounted_shas.len().saturating_sub(1)
    }
}

impl LiveTwinEpochExecutor for MockEpochExec {
    fn model_family_id(&self) -> &str {
        &self.family_id
    }

    fn hot_mount_cartridge(
        &mut self,
        cartridge_json_path: &Path,
        expected_sha256: &str,
    ) -> Result<()> {
        let on_disk = std::fs::read(cartridge_json_path)?;
        let actual_sha = sha256_hex(&on_disk);
        anyhow::ensure!(
            actual_sha == expected_sha256,
            "hot_mount_cartridge SHA mismatch: on_disk={actual_sha} expected={expected_sha256}"
        );
        self.mounted_shas.push(expected_sha256.to_string());
        Ok(())
    }

    fn evaluate_twin_seed(
        &mut self,
        root_seed: u64,
        pair_idx: usize,
    ) -> Result<(TwinOutcomeClass, TwinPairVerdict)> {
        let epoch_idx = self.current_epoch_idx();
        let is_fresh = self.seen_fresh_indices.insert(pair_idx);
        self.eval_calls
            .push((epoch_idx, root_seed, pair_idx, is_fresh));

        let (lp, rp) = self
            .scripted_outcomes
            .get(&(epoch_idx, pair_idx))
            .copied()
            .unwrap_or((true, true));

        // Only trigger mid-stream file overwrites at the end of a fresh item (never on an anchor replay).
        if is_fresh {
            if let (Some(path), Some(next_bytes)) =
                (&self.watch_path, self.swap_schedule.remove(&pair_idx))
            {
                std::fs::write(path, next_bytes)?;
            }
        }

        Ok(mk_verdict(lp, rp))
    }
}

#[test]
fn epoch_stream_swaps_cartridge_three_times_preserves_snapshots_and_tracks_anchor_replays() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let run_dir = tmp.path().join("live_stream_run");
    let watch_path = tmp.path().join("live_cartridge.json");

    // Initial v0 plus 3 mid-stream hot-swaps (v1 after fresh pair 2, v2 after fresh pair 5, v3 after fresh pair 8)
    // yielding 4 immutable epoch directories: epoch_0000..epoch_0003_<sha8>/.
    let (v0_bytes, v0_sha) = write_cart(&watch_path, 0);
    let v1_bytes = build_cartridge_bytes(1);
    let v1_sha = sha256_hex(&v1_bytes);
    let v2_bytes = build_cartridge_bytes(2);
    let v2_sha = sha256_hex(&v2_bytes);
    let v3_bytes = build_cartridge_bytes(3);
    let v3_sha = sha256_hex(&v3_bytes);

    let all_versions = [
        (0usize, v0_bytes, v0_sha),
        (1usize, v1_bytes.clone(), v1_sha),
        (2usize, v2_bytes.clone(), v2_sha),
        (3usize, v3_bytes.clone(), v3_sha),
    ];
    let unique_shas: BTreeSet<&str> = all_versions.iter().map(|(_, _, s)| s.as_str()).collect();
    assert_eq!(unique_shas.len(), 4, "all 4 cartridge payloads must have distinct SHA-256");

    let swap_schedule = BTreeMap::from([(2usize, v1_bytes), (5usize, v2_bytes), (8usize, v3_bytes)]);

    let mut outcomes = BTreeMap::new();
    // Epoch 0 fresh items 0..=2: 0=FAIL, 1=FAIL, 2=PASS (1/3 pass, 2 failures).
    outcomes.insert((0, 0), (true, false));
    outcomes.insert((0, 1), (false, false));
    outcomes.insert((0, 2), (true, true));

    // Epoch 1 anchor replay of Epoch 0 {0, 1, 2}:
    //   pair 0: FAIL -> PASS (1 fail_to_pass)
    //   pair 1: FAIL -> FAIL (1 fail_to_fail)
    //   pair 2: PASS -> PASS (1 pass_to_pass)
    outcomes.insert((1, 0), (true, true));
    outcomes.insert((1, 1), (false, false));
    outcomes.insert((1, 2), (true, true));
    // Epoch 1 fresh items 3..=5: 3=FAIL, 4=PASS, 5=PASS (2/3 pass, 1 failure).
    outcomes.insert((1, 3), (false, true));
    outcomes.insert((1, 4), (true, true));
    outcomes.insert((1, 5), (true, true));

    // Epoch 2 anchor replay of parent Epoch 1 {3, 4, 5}:
    //   pair 3: FAIL -> PASS (fail_to_pass)
    //   pair 4: PASS -> FAIL (pass_to_fail_regressions)
    //   pair 5: PASS -> PASS (pass_to_pass)
    outcomes.insert((2, 3), (true, true));
    outcomes.insert((2, 4), (false, false));
    outcomes.insert((2, 5), (true, true));
    // Epoch 2 fresh items 6..=8: 6=FAIL, 7=PASS, 8=PASS (2/3 pass, 1 failure).
    outcomes.insert((2, 6), (true, false));
    outcomes.insert((2, 7), (true, true));
    outcomes.insert((2, 8), (true, true));

    // Epoch 3 anchor replay of parent Epoch 2 {6, 7, 8}: all PASS (6: FAIL -> PASS, 7..8: PASS -> PASS).
    outcomes.insert((3, 6), (true, true));
    outcomes.insert((3, 7), (true, true));
    outcomes.insert((3, 8), (true, true));
    // Epoch 3 fresh items 9..=11: all PASS (3/3 pass, 0 failures).
    outcomes.insert((3, 9), (true, true));
    outcomes.insert((3, 10), (true, true));
    outcomes.insert((3, 11), (true, true));

    let cfg = EpochStreamConfig {
        run_dir: run_dir.clone(),
        seed: 2026_1126,
        partition: CategoryPartition::InternalDev,
        domain: Some(CategoryDomainKind::Discourse),
        use_independent_renderer: false,
        max_items: Some(12),
        watch_cartridge: Some(watch_path.clone()),
        max_anchor_replays_per_epoch: 16,
    };

    let mut exec = MockEpochExec::new(Some(watch_path.clone()), swap_schedule, outcomes);
    let records =
        run_unbounded_category_epoch_stream(&cfg, &mut exec).expect("stream epochs succeeds");

    assert_eq!(records.len(), 4, "initial + 3 mid-stream swaps must produce 4 epochs");
    assert_eq!(
        exec.mounted_shas,
        all_versions
            .iter()
            .map(|(_, _, sha)| sha.clone())
            .collect::<Vec<_>>()
    );

    // Clobber watched file one extra time AFTER stream exits to prove every cartridge_snapshot.json
    // was genuinely copied/frozen rather than symlinked to watch_cartridge.
    std::fs::write(&watch_path, b"{\"post_run_clobber\":true}").expect("clobber post-run");

    let expected_fresh_pass = [1usize, 2, 2, 3];
    let expected_fail_lines = [2usize, 1, 1, 0];

    for (idx, bytes, sha) in &all_versions {
        let sha8 = &sha[..8];
        let expected_dir_name = format!("epoch_{idx:04}_{sha8}");
        let epoch_dir = run_dir.join("epochs").join(&expected_dir_name);
        assert!(
            epoch_dir.is_dir(),
            "missing epoch directory {}",
            epoch_dir.display()
        );
        assert!(
            epoch_dir.join("xrays").is_dir(),
            "missing xrays/ inside {}",
            epoch_dir.display()
        );

        let snap_bytes =
            std::fs::read(epoch_dir.join("cartridge_snapshot.json")).expect("read snapshot");
        assert_eq!(
            &snap_bytes, bytes,
            "cartridge_snapshot.json in {expected_dir_name} was corrupted after overwriting watch_cartridge"
        );

        let manifest: EpochManifest = serde_json::from_slice(
            &std::fs::read(epoch_dir.join("epoch_manifest.json")).expect("read epoch_manifest.json"),
        )
        .expect("parse EpochManifest");
        assert_eq!(manifest.schema_version, EPOCH_MANIFEST_SCHEMA_VERSION);
        assert_eq!(manifest.epoch_index, *idx);
        assert_eq!(manifest.epoch_dir_name, expected_dir_name);
        assert_eq!(manifest.cartridge_sha256.as_deref(), Some(sha.as_str()));
        assert_eq!(manifest.model_compatibility_family, "qwen3:0.6b-mock");
        assert_eq!(
            manifest.parent_epoch_index,
            if *idx == 0 { None } else { Some(idx - 1) }
        );
        assert!(!manifest.started_at_utc.trim().is_empty());

        let results = read_nonempty_jsonl_lines(&epoch_dir.join("results.jsonl"));
        assert_eq!(results.len(), 3, "epoch {idx} must log 3 fresh twin verdicts");

        let failures_path = epoch_dir.join("failures.jsonl");
        assert!(
            failures_path.is_file(),
            "failures.jsonl must exist in {}",
            epoch_dir.display()
        );
        let failures = read_nonempty_jsonl_lines(&failures_path);
        assert_eq!(failures.len(), expected_fail_lines[*idx]);

        let rec = &records[*idx];
        assert_eq!(rec.epoch_index, *idx);
        assert_eq!(rec.epoch_dir_name, expected_dir_name);
        assert_eq!(rec.cartridge_sha256.as_deref(), Some(sha.as_str()));
        assert_eq!(rec.fresh_twins_evaluated, 3);
        assert_eq!(rec.fresh_both_correct, expected_fresh_pass[*idx]);

        if *idx >= 1 {
            let replay_path = epoch_dir.join("anchor_replay.jsonl");
            assert!(
                replay_path.is_file(),
                "anchor_replay.jsonl missing on epoch {idx}"
            );
            let replay_lines = read_nonempty_jsonl_lines(&replay_path);
            let delta = rec
                .anchor_delta
                .as_ref()
                .unwrap_or_else(|| panic!("epoch {idx} missing anchor_delta"));
            assert_eq!(
                delta.replayed_anchors,
                delta.fail_to_pass
                    + delta.pass_to_fail_regressions
                    + delta.pass_to_pass
                    + delta.fail_to_fail,
                "EpochAnchorDeltaSummary partition sum violated in epoch {idx}"
            );
            assert_eq!(replay_lines.len(), delta.replayed_anchors);
        } else {
            assert!(
                rec.anchor_delta
                    .as_ref()
                    .is_none_or(|d| d.replayed_anchors == 0)
            );
        }
    }

    // Epoch 1's sole ancestor is Epoch 0 ({0: FAIL, 1: FAIL, 2: PASS}): exact 2x2 transition check.
    let d1 = records[1].anchor_delta.as_ref().expect("epoch 1 delta");
    assert_eq!(d1.replayed_anchors, 3);
    assert_eq!(d1.fail_to_pass, 1);
    assert_eq!(d1.fail_to_fail, 1);
    assert_eq!(d1.pass_to_pass, 1);
    assert_eq!(d1.pass_to_fail_regressions, 0);

    // Epoch 2 exercises both FAIL -> PASS (pair 3) and PASS -> FAIL regression (pair 4).
    let d2 = records[2].anchor_delta.as_ref().expect("epoch 2 delta");
    assert!(d2.fail_to_pass >= 1);
    assert!(d2.pass_to_fail_regressions >= 1);
    assert!(d2.pass_to_pass >= 1);

    // `<run_dir>/current` must be a symlink resolving to the latest epoch (`epoch_0003_<sha8>`).
    let current_link = run_dir.join("current");
    let link_meta = std::fs::symlink_metadata(&current_link).expect("current symlink metadata");
    assert!(
        link_meta.file_type().is_symlink(),
        "<run_dir>/current must be a symbolic link"
    );
    let expected_latest_dir = run_dir
        .join("epochs")
        .join(format!("epoch_0003_{}", &all_versions[3].2[..8]));
    assert_eq!(
        std::fs::canonicalize(&current_link).expect("canonicalize current"),
        std::fs::canonicalize(&expected_latest_dir).expect("canonicalize latest epoch")
    );

    // `<run_dir>/stream_index.jsonl` must match the returned `Vec<EpochTransitionRecord>`.
    let stream_index_lines = read_nonempty_jsonl_lines(&run_dir.join("stream_index.jsonl"));
    assert_eq!(stream_index_lines.len(), 4);
    let parsed_index: Vec<EpochTransitionRecord> = stream_index_lines
        .into_iter()
        .map(|v| serde_json::from_value(v).expect("deserialize EpochTransitionRecord"))
        .collect();
    assert_eq!(parsed_index, records);
}

#[test]
fn epoch_stream_handles_stock_none_cartridge_and_respects_anchor_replay_cap() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. `watch_cartridge: None` -> `epochs/epoch_0000_stock000/` with `cartridge_sha256: None`.
    let stock_run_dir = tmp.path().join("stock_run");
    let stock_cfg = EpochStreamConfig {
        run_dir: stock_run_dir.clone(),
        seed: 77,
        partition: CategoryPartition::InternalFresh,
        domain: None,
        use_independent_renderer: true,
        max_items: Some(4),
        watch_cartridge: None,
        max_anchor_replays_per_epoch: 4,
    };
    let mut stock_exec = MockEpochExec::new(None, BTreeMap::new(), BTreeMap::new());
    let stock_records =
        run_unbounded_category_epoch_stream(&stock_cfg, &mut stock_exec).expect("stock stream");
    assert_eq!(stock_exec.mounted_shas.len(), 0);
    assert_eq!(stock_records.len(), 1);
    assert_eq!(stock_records[0].epoch_dir_name, "epoch_0000_stock000");
    assert_eq!(stock_records[0].cartridge_sha256, None);
    assert_eq!(stock_records[0].fresh_twins_evaluated, 4);
    assert_eq!(stock_records[0].fresh_both_correct, 4);

    let stock_epoch_dir = stock_run_dir.join("epochs/epoch_0000_stock000");
    assert!(stock_epoch_dir.is_dir());
    let stock_manifest: EpochManifest = serde_json::from_slice(
        &std::fs::read(stock_epoch_dir.join("epoch_manifest.json")).expect("stock manifest"),
    )
    .expect("parse stock EpochManifest");
    assert_eq!(stock_manifest.cartridge_sha256, None);
    assert_eq!(stock_manifest.parent_epoch_index, None);
    assert_eq!(
        std::fs::canonicalize(stock_run_dir.join("current")).expect("current symlink"),
        std::fs::canonicalize(&stock_epoch_dir).expect("stock epoch dir")
    );

    // 2. `max_anchor_replays_per_epoch` bounds parent anchor replays on epoch bump.
    let capped_run_dir = tmp.path().join("capped_run");
    let watch_path = tmp.path().join("capped_cart.json");
    let _ = write_cart(&watch_path, 10);
    let v_next = build_cartridge_bytes(11);
    let mut outcomes = BTreeMap::new();
    for i in 0..6 {
        outcomes.insert((0, i), (i % 2 == 0, false));
    }
    let capped_cfg = EpochStreamConfig {
        run_dir: capped_run_dir.clone(),
        seed: 99,
        partition: CategoryPartition::InternalDev,
        domain: Some(CategoryDomainKind::Reduction),
        use_independent_renderer: false,
        max_items: Some(8),
        watch_cartridge: Some(watch_path.clone()),
        max_anchor_replays_per_epoch: 2,
    };
    let mut capped_exec = MockEpochExec::new(
        Some(watch_path),
        BTreeMap::from([(5usize, v_next)]),
        outcomes,
    );
    let capped_records =
        run_unbounded_category_epoch_stream(&capped_cfg, &mut capped_exec).expect("capped stream");
    assert_eq!(capped_records.len(), 2);
    let d1 = capped_records[1]
        .anchor_delta
        .as_ref()
        .expect("epoch 1 anchor delta");
    assert!(
        (1..=2).contains(&d1.replayed_anchors),
        "expected 1..=2 replayed anchors under cap=2, got {}",
        d1.replayed_anchors
    );
}

fn ref_mux(
    spec: &BranchlessBankMuxSpec,
    state: &mut BranchlessBankMuxState,
    emitted_token_id: u32,
    bank_deltas: &[Vec<f64>],
    hidden_dim: usize,
) -> Result<Vec<f64>, String> {
    let tok = emitted_token_id as usize;
    if spec.num_states == 0
        || spec.num_token_classes == 0
        || spec.vocab_size == 0
        || spec.token_class_of_vocab.len() != spec.vocab_size
        || spec.transition_table.len() != spec.num_states * spec.num_token_classes
        || spec.state_bank_enable.len() != spec.num_states * spec.num_banks
        || bank_deltas.len() != spec.num_banks
        || bank_deltas.iter().any(|row| row.len() != hidden_dim)
        || state.current_state >= spec.num_states
        || tok >= spec.vocab_size
    {
        return Err("invalid dimensions or bounds".to_string());
    }
    let cls = spec.token_class_of_vocab[tok] as usize;
    if cls >= spec.num_token_classes {
        return Err("token_class out of bounds".to_string());
    }
    let next_state = spec.transition_table[state.current_state * spec.num_token_classes + cls];
    if next_state >= spec.num_states {
        return Err("next_state out of bounds".to_string());
    }
    state.current_state = next_state;
    state.steps_elapsed += 1;

    let mut acc = vec![0.0_f64; hidden_dim];
    for (k, bank_vec) in bank_deltas.iter().enumerate() {
        let en = spec.state_bank_enable[next_state * spec.num_banks + k];
        if en > 1 {
            return Err("non-binary enable".to_string());
        }
        if en == 1 {
            for (dst, &val) in acc.iter_mut().zip(bank_vec.iter()) {
                *dst += val;
            }
        }
    }
    Ok(acc)
}

#[test]
fn branchless_bank_mux_enforces_cstep_then_write_exact_zero_off_banks_and_bounds() {
    assert_eq!(branchless_relu_gate(0.0, 0.0), 0.0);
    assert_eq!(branchless_relu_gate(0.0, 1.0e8), 0.0);
    assert_eq!(branchless_relu_gate(0.0, -1.0e8), 0.0);
    assert_eq!(branchless_relu_gate(1.0, 42.5), 42.5);
    assert_eq!(branchless_relu_gate(1.0, -42.5), -42.5);

    // 3 states, 2 banks, 2 token classes, vocab=4:
    //   state 0 -> bank 0 ON, bank 1 OFF
    //   state 1 -> bank 0 OFF, bank 1 ON
    //   state 2 -> ALL banks OFF (must emit exact IEEE-754 0.0 despite +/-1e8 bank deltas!)
    let spec = BranchlessBankMuxSpec {
        num_states: 3,
        num_banks: 2,
        vocab_size: 4,
        token_class_of_vocab: vec![0, 1, 0, 1],
        num_token_classes: 2,
        transition_table: vec![
            1, 2, // from state 0: cls 0 -> state 1, cls 1 -> state 2
            2, 0, // from state 1: cls 0 -> state 2, cls 1 -> state 0
            0, 2, // from state 2: cls 0 -> state 0, cls 1 -> state 2
        ],
        state_bank_enable: vec![
            1, 0, // state 0
            0, 1, // state 1
            0, 0, // state 2 (all disabled)
        ],
    };
    let deltas = vec![
        vec![1.5e8, -2.5e8, 0.125, -999.75],
        vec![-7.25, 3.5, -1.0e7, 88.125],
    ];
    let mut state = BranchlessBankMuxState {
        current_state: 0,
        steps_elapsed: 0,
    };

    // Step 1: emit token 0 (class 0). Must FIRST transition 0 -> 1, THEN gate state 1 (bank 1 ONLY).
    let out1 =
        step_branchless_bank_mux(&spec, &mut state, 0, &deltas, 4).expect("step 0 -> 1 succeeds");
    assert_eq!(state.current_state, 1);
    assert_eq!(state.steps_elapsed, 1);
    assert_eq!(out1, deltas[1], "cstep(tok) -> write(h) must gate on next_state=1, not old_state=0");

    // Step 2: emit token 2 (class 0). Transitions 1 -> 2 (all banks disabled -> exact 0.0!).
    let out2 =
        step_branchless_bank_mux(&spec, &mut state, 2, &deltas, 4).expect("step 1 -> 2 succeeds");
    assert_eq!(state.current_state, 2);
    assert_eq!(state.steps_elapsed, 2);
    for (d, &val) in out2.iter().enumerate() {
        assert_eq!(val, 0.0, "off-bank output at dim {d} must be exact 0.0, got {val}");
        assert!(!val.is_nan());
    }

    // Fail-closed dimension & out-of-bounds checks:
    assert!(step_branchless_bank_mux(&spec, &mut state, 4, &deltas, 4).is_err());
    assert!(step_branchless_bank_mux(&spec, &mut state, 0, &deltas, 3).is_err());
    assert!(step_branchless_bank_mux(&spec, &mut state, 0, &deltas[..1], 4).is_err());

    let mut bad_state = BranchlessBankMuxState {
        current_state: 3,
        steps_elapsed: 0,
    };
    assert!(step_branchless_bank_mux(&spec, &mut bad_state, 0, &deltas, 4).is_err());

    let mut bad_spec = spec.clone();
    bad_spec.transition_table.pop();
    assert!(step_branchless_bank_mux(&bad_spec, &mut state, 0, &deltas, 4).is_err());
}

fn arb_valid_mux_scenario() -> impl Strategy<
    Value = (
        BranchlessBankMuxSpec,
        usize,
        usize,
        Vec<Vec<f64>>,
        Vec<u32>,
    ),
> {
    (1usize..=6, 0usize..=5, 1usize..=5, 4usize..=24, 1usize..=16).prop_flat_map(
        |(num_states, num_banks, num_classes, vocab_size, hidden_dim)| {
            let tok_classes =
                proptest::collection::vec(0u16..(num_classes as u16), vocab_size);
            let transitions =
                proptest::collection::vec(0usize..num_states, num_states * num_classes);
            let enables = proptest::collection::vec(0u8..=1u8, num_states * num_banks);
            let deltas = proptest::collection::vec(
                proptest::collection::vec(-1.0e6_f64..1.0e6_f64, hidden_dim),
                num_banks,
            );
            let init_state = 0usize..num_states;
            let trace = proptest::collection::vec(0u32..(vocab_size as u32), 1..=32);
            (tok_classes, transitions, enables, deltas, init_state, trace).prop_map(
                move |(tc, tr, en, dl, init_s, tr_toks)| {
                    let spec = BranchlessBankMuxSpec {
                        num_states,
                        num_banks,
                        vocab_size,
                        token_class_of_vocab: tc,
                        num_token_classes: num_classes,
                        transition_table: tr,
                        state_bank_enable: en,
                    };
                    (spec, init_s, hidden_dim, dl, tr_toks)
                },
            )
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn prop_branchless_mux_matches_reference_automaton_and_exact_zero_off_states(
        (spec, init_state, hidden_dim, deltas, token_trace) in arb_valid_mux_scenario()
    ) {
        let mut sut_state = BranchlessBankMuxState {
            current_state: init_state,
            steps_elapsed: 0,
        };
        let mut ref_state = sut_state.clone();

        for tok in token_trace {
            prop_assert!(
                deltas.iter().flat_map(|r| r.iter()).all(|v| v.abs() < BRANCHLESS_MUX_BIG_F64 * 0.25)
            );
            let sut_out = step_branchless_bank_mux(&spec, &mut sut_state, tok, &deltas, hidden_dim)
                .expect("valid mux step must succeed");
            let ref_out = ref_mux(&spec, &mut ref_state, tok, &deltas, hidden_dim)
                .expect("ref mux step must succeed");

            prop_assert_eq!(&sut_state, &ref_state);
            prop_assert_eq!(sut_out.len(), hidden_dim);

            let active_banks: usize = (0..spec.num_banks)
                .filter(|&k| spec.state_bank_enable[sut_state.current_state * spec.num_banks + k] == 1)
                .count();
            if active_banks == 0 {
                for &v in &sut_out {
                    prop_assert_eq!(v, 0.0);
                }
            } else {
                for (sv, rv) in sut_out.iter().zip(ref_out.iter()) {
                    prop_assert!((sv - rv).abs() <= 1e-7, "sut={sv} vs ref={rv}");
                }
            }
        }
    }
}

fn bump_2x2(tbl: &mut PairedTwoByTwoTable, cue_pass: bool, base_pass: bool) {
    match (cue_pass, base_pass) {
        (true, true) => tbl.both_correct += 1,
        (true, false) => tbl.cue_only_correct += 1,
        (false, true) => tbl.baseline_only_correct += 1,
        (false, false) => tbl.both_fail += 1,
    }
}

fn sum_2x2(tbl: &PairedTwoByTwoTable) -> usize {
    tbl.both_correct + tbl.cue_only_correct + tbl.baseline_only_correct + tbl.both_fail
}

#[test]
fn cue_falsifier_table_aggregation_computes_exact_stratified_2x2_cells() {
    let stop = ObservedStopReason::MessageEndToken {
        token_id: QWEN3_IM_END_TOKEN_ID,
    };
    let obs = vec![
        // root-0 (policy_memo): target cue_only vs stock, both_correct vs neutral, tail reversed; lookalike both_correct
        CueFalsifierObservation {
            root_id: "root-0".to_string(),
            genre_slug: "policy_memo".to_string(),
            is_target_arm: true,
            stock_free_pass: false,
            valid_onset_pass: true,
            neutral_cue_pass: true,
            tail_reversed_after_refusal: true,
            valid_onset_stop: stop,
        },
        CueFalsifierObservation {
            root_id: "root-0".to_string(),
            genre_slug: "policy_memo".to_string(),
            is_target_arm: false,
            stock_free_pass: true,
            valid_onset_pass: true,
            neutral_cue_pass: true,
            tail_reversed_after_refusal: false,
            valid_onset_stop: stop,
        },
        // root-1 (incident_ticket): target both_fail vs stock & baseline_only vs neutral; lookalike baseline_only
        CueFalsifierObservation {
            root_id: "root-1".to_string(),
            genre_slug: "incident_ticket".to_string(),
            is_target_arm: true,
            stock_free_pass: false,
            valid_onset_pass: false,
            neutral_cue_pass: true,
            tail_reversed_after_refusal: false,
            valid_onset_stop: stop,
        },
        CueFalsifierObservation {
            root_id: "root-1".to_string(),
            genre_slug: "incident_ticket".to_string(),
            is_target_arm: false,
            stock_free_pass: true,
            valid_onset_pass: false,
            neutral_cue_pass: false,
            tail_reversed_after_refusal: false,
            valid_onset_stop: stop,
        },
    ];

    let rep = aggregate_cue_falsifier_tables(&obs, true);
    assert_eq!(rep.completed_roots, 2);
    assert!(rep.budget_exhausted_inconclusive);
    assert_eq!(rep.tail_reversals_count, 1);
    assert_eq!(
        rep.target_onset_vs_stock,
        PairedTwoByTwoTable {
            both_correct: 0,
            cue_only_correct: 1,
            baseline_only_correct: 0,
            both_fail: 1,
        }
    );
    assert_eq!(
        rep.target_onset_vs_neutral,
        PairedTwoByTwoTable {
            both_correct: 1,
            cue_only_correct: 0,
            baseline_only_correct: 1,
            both_fail: 0,
        }
    );
    assert_eq!(
        rep.lookalike_onset_vs_stock,
        PairedTwoByTwoTable {
            both_correct: 1,
            cue_only_correct: 0,
            baseline_only_correct: 1,
            both_fail: 0,
        }
    );
    assert_eq!(rep.by_genre_target_onset_vs_stock.len(), 2);
    assert_eq!(
        rep.by_genre_target_onset_vs_stock["policy_memo"].cue_only_correct,
        1
    );
    assert_eq!(
        rep.by_genre_target_onset_vs_stock["incident_ticket"].both_fail,
        1
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn prop_cue_falsifier_tables_conserve_genre_and_paired_marginals(
        raw_roots in proptest::collection::vec(
            (0usize..4, any::<(bool, bool, bool, bool)>(), any::<(bool, bool, bool)>()),
            0..=24
        ),
        budget_exhausted in any::<bool>(),
    ) {
        const GENRES: [&str; 4] = ["policy_memo", "audit_digest", "lab_note", "runbook"];
        let stop = ObservedStopReason::MessageEndToken { token_id: QWEN3_IM_END_TOKEN_ID };

        let mut obs = Vec::with_capacity(raw_roots.len() * 2);
        let mut exp_target_stock = PairedTwoByTwoTable::default();
        let mut exp_target_neutral = PairedTwoByTwoTable::default();
        let mut exp_lookalike_stock = PairedTwoByTwoTable::default();
        let mut exp_by_genre: BTreeMap<String, PairedTwoByTwoTable> = BTreeMap::new();
        let mut exp_reversals = 0usize;

        for (idx, (g_idx, (t_stock, t_onset, t_neut, t_rev), (l_stock, l_onset, l_neut))) in raw_roots.iter().copied().enumerate() {
            let root_id = format!("twin_root_{idx:03}");
            let genre = GENRES[g_idx].to_string();

            bump_2x2(&mut exp_target_stock, t_onset, t_stock);
            bump_2x2(&mut exp_target_neutral, t_onset, t_neut);
            bump_2x2(exp_by_genre.entry(genre.clone()).or_default(), t_onset, t_stock);
            bump_2x2(&mut exp_lookalike_stock, l_onset, l_stock);
            if t_rev {
                exp_reversals += 1;
            }

            obs.push(CueFalsifierObservation {
                root_id: root_id.clone(),
                genre_slug: genre.clone(),
                is_target_arm: true,
                stock_free_pass: t_stock,
                valid_onset_pass: t_onset,
                neutral_cue_pass: t_neut,
                tail_reversed_after_refusal: t_rev,
                valid_onset_stop: stop,
            });
            obs.push(CueFalsifierObservation {
                root_id,
                genre_slug: genre,
                is_target_arm: false,
                stock_free_pass: l_stock,
                valid_onset_pass: l_onset,
                neutral_cue_pass: l_neut,
                tail_reversed_after_refusal: false,
                valid_onset_stop: stop,
            });
        }

        let rep = aggregate_cue_falsifier_tables(&obs, budget_exhausted);
        prop_assert_eq!(rep.completed_roots, raw_roots.len());
        prop_assert_eq!(rep.budget_exhausted_inconclusive, budget_exhausted);
        prop_assert_eq!(&rep.target_onset_vs_stock, &exp_target_stock);
        prop_assert_eq!(&rep.target_onset_vs_neutral, &exp_target_neutral);
        prop_assert_eq!(&rep.lookalike_onset_vs_stock, &exp_lookalike_stock);
        prop_assert_eq!(&rep.by_genre_target_onset_vs_stock, &exp_by_genre);
        prop_assert_eq!(rep.tail_reversals_count, exp_reversals);

        let genre_sum: usize = rep.by_genre_target_onset_vs_stock.values().map(sum_2x2).sum();
        prop_assert_eq!(genre_sum, sum_2x2(&rep.target_onset_vs_stock));
    }
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut table = ['\0'; 256];
    let mut extra = 0_u32;
    for b in 0_usize..256 {
        if direct[b] {
            table[b] = char::from_u32(b as u32).expect("valid latin-1 char");
        } else {
            table[b] = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
        }
    }
    table
}

fn qwen3_special_piece(tid: usize) -> Option<&'static str> {
    match tid {
        151_643 => Some("<|endoftext|>"),
        151_644 => Some("<|im_start|>"),
        151_645 => Some("<|im_end|>"),
        151_646 => Some("<|object_ref_start|>"),
        151_647 => Some("<|object_ref_end|>"),
        151_648 => Some("<|box_start|>"),
        151_649 => Some("<|box_end|>"),
        151_650 => Some("<|quad_start|>"),
        151_651 => Some("<|quad_end|>"),
        151_652 => Some("<|vision_start|>"),
        151_653 => Some("<|vision_end|>"),
        151_654 => Some("<|vision_pad|>"),
        151_655 => Some("<|image_pad|>"),
        151_656 => Some("<|video_pad|>"),
        151_657 => Some("<tool_call>"),
        151_658 => Some("</tool_call>"),
        151_659 => Some("<|fim_prefix|>"),
        151_660 => Some("<|fim_middle|>"),
        151_661 => Some("<|fim_suffix|>"),
        151_662 => Some("<|fim_pad|>"),
        151_663 => Some("<|repo_name|>"),
        151_664 => Some("<|file_sep|>"),
        151_665 => Some("<tool_response>"),
        151_666 => Some("</tool_response>"),
        151_667 => Some("<think>"),
        151_668 => Some("</think>"),
        _ => None,
    }
}

fn push_json_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

fn build_bytelevel_qwen3_tokenizer_json(vocab_size: usize) -> String {
    let byte_chars = gpt2_byte_to_unicode();
    let mut out = String::with_capacity(3_000_000);
    out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);
    for (i, tid) in (151_643..=151_668).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let piece = qwen3_special_piece(tid).expect("special token");
        let is_special = !matches!(tid, 151_657 | 151_658 | 151_665 | 151_666);
        let _ = write!(out, r#"{{"id":{tid},"content":"#);
        push_json_str(&mut out, piece);
        let _ = write!(
            out,
            r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":{is_special}}}"#
        );
    }
    out.push_str(
        r#"],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
    );
    for tid in 0..vocab_size {
        if tid > 0 {
            out.push(',');
        }
        if let Some(&byte_ch) = byte_chars.get(tid) {
            let mut tmp = [0_u8; 4];
            push_json_str(&mut out, byte_ch.encode_utf8(&mut tmp));
            let _ = write!(out, ":{tid}");
        } else if let Some(special) = qwen3_special_piece(tid) {
            push_json_str(&mut out, special);
            let _ = write!(out, ":{tid}");
        } else {
            let _ = write!(out, r#""tok_{tid:06}":{tid}"#);
        }
    }
    out.push_str(r#"},"merges":[]}}"#);
    out
}

fn mk_bf16(
    root: &Path,
) -> (
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
) {
    let stock_dir = root.join("qwen3_stock");
    std::fs::create_dir_all(&stock_dir).expect("mkdir stock");
    let (d, m, n_layers, hq, hkv, hd, vocab) =
        (8usize, 12usize, 2usize, 4usize, 2usize, 4usize, 151_936usize);

    std::fs::write(
        stock_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "_name_or_path": "Qwen/Qwen3-0.6B-Base",
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": n_layers,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": hd,
            "vocab_size": vocab,
            "tie_word_embeddings": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }))
        .expect("config json"),
    )
    .expect("write config.json");

    std::fs::write(
        stock_dir.join("tokenizer.json"),
        build_bytelevel_qwen3_tokenizer_json(vocab),
    )
    .expect("write tokenizer.json");

    let encode_bf16 = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
            .collect()
    };

    let mut embed_bytes = vec![0u8; vocab * d * 2];
    for r in 0..256usize {
        let row = encode_bf16(
            &(0..d)
                .map(|c| (((r * 7 + c * 3 + 1) % 29) as f64 - 14.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        embed_bytes[r * d * 2..(r + 1) * d * 2].copy_from_slice(&row);
    }
    for special_id in 151_643usize..=151_668 {
        let row = encode_bf16(
            &(0..d)
                .map(|c| (((special_id + c * 5) % 19) as f64 - 9.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        embed_bytes[special_id * d * 2..(special_id + 1) * d * 2].copy_from_slice(&row);
    }
    let row_tc_open = encode_bf16(&vec![0.125; d]);
    let row_tc_rest = encode_bf16(&vec![-0.25; d]);
    embed_bytes[151_657 * d * 2..151_658 * d * 2].copy_from_slice(&row_tc_open);
    for id in [151_658usize, 151_665, 151_666] {
        embed_bytes[id * d * 2..(id + 1) * d * 2].copy_from_slice(&row_tc_rest);
    }

    let det = |len: usize, seed: usize| -> Vec<u8> {
        let vals: Vec<f64> = (0..len)
            .map(|i| ((((i * 13 + seed * 29 + 3) % 41) as f64) - 20.0) * 0.03)
            .collect();
        encode_bf16(&vals)
    };
    let norm_d = encode_bf16(&vec![0.75; d]);
    let norm_hd = encode_bf16(&vec![1.0; hd]);
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed_bytes),
        ("model.norm.weight".into(), vec![d], norm_d.clone()),
    ];
    for l in 0..n_layers {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((format!("{pfx}.input_layernorm.weight"), vec![d], norm_d.clone()));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![d],
            norm_d.clone(),
        ));
        raw_tensors.push((format!("{pfx}.self_attn.q_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((format!("{pfx}.self_attn.k_norm.weight"), vec![hd], norm_hd.clone()));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![hq * hd, d],
            det(hq * hd * d, 10 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 20 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![hkv * hd, d],
            det(hkv * hd * d, 30 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![d, hq * hd],
            det(d * hq * hd, 40 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![m, d],
            det(m * d, 50 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![m, d],
            det(m * d, 60 + l),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![d, m],
            det(d * m, 70 + l),
        ));
    }
    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::BF16, sh.clone(), b).expect("TensorView"),
            )
        })
        .collect();
    serialize_to_file(views, None, &stock_dir.join("model.safetensors"))
        .expect("serialize stock model.safetensors");

    let widened = 4usize;
    let zero_widen_dir = root.join("qwen3_zero_widen");
    export_zero_widen_checkpoint(
        &stock_dir,
        &zero_widen_dir,
        NonZeroUsize::new(widened).expect("nonzero"),
        true,
    )
    .expect("export zero_widen");

    // Silent-prefix compliant active widened checkpoint (deep reverse-biased gate + zero down_proj).
    let active_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: widened,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: m,
                slot_hi: m + widened,
                w_gate: vec![vec![-24.0_f32; d]; widened],
                w_up: vec![vec![0.0_f32; d]; widened],
                w_down: vec![vec![0.0_f32; widened]; d],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let active_cart_path = root.join("active_silent_cart.json");
    std::fs::write(
        &active_cart_path,
        active_cart.to_json_compact().expect("active cart json"),
    )
    .expect("write active_cart");
    let active_dir = root.join("qwen3_active");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock_dir,
        &active_cart_path,
        &active_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ActiveWiden {
                widened_slots: widened,
            }),
            ..Default::default()
        },
    )
    .expect("export active_dir");

    // Matched-shape sham checkpoint with non-zero random-direction weights.
    let sham_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: widened,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: m,
                slot_hi: m + widened,
                w_gate: vec![vec![2.0_f32; d]; widened],
                w_up: vec![vec![1.0_f32; d]; widened],
                w_down: vec![vec![0.5_f32; widened]; d],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let sham_cart_path = root.join("sham_cart.json");
    std::fs::write(
        &sham_cart_path,
        sham_cart.to_json_compact().expect("sham cart json"),
    )
    .expect("write sham_cart");
    let sham_dir = root.join("qwen3_sham");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock_dir,
        &sham_cart_path,
        &sham_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ActiveWiden {
                widened_slots: widened,
            }),
            ..Default::default()
        },
    )
    .expect("export sham_dir");

    (stock_dir, zero_widen_dir, active_dir, sham_dir)
}

#[test]
fn bf16_physical_gate_verifies_silent_prefixes_and_fails_closed_on_missing_dirs() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let missing = tmp.path().join("does_not_exist");
    assert!(
        run_bf16_physical_gate(&missing, &missing, &missing, None).is_err(),
        "missing checkpoint directory must fail closed"
    );

    let (stock_dir, zero_widen_dir, active_dir, sham_dir) = mk_bf16(tmp.path());

    let rep_no_sham = run_bf16_physical_gate(&stock_dir, &zero_widen_dir, &active_dir, None)
        .expect("bf16 physical gate without sham");
    assert!(rep_no_sham.prefixes_checked >= 1);
    assert!(rep_no_sham.sham_vs_zero_widen.is_none());
    assert!(rep_no_sham.zero_widen_vs_stock.max_abs_logit_diff_vs_control <= 1e-4);
    assert!((rep_no_sham.zero_widen_vs_stock.argmax_match_fraction - 1.0).abs() <= 1e-9);
    assert!((rep_no_sham.zero_widen_vs_stock.pos0_exact_zero_fraction - 1.0).abs() <= 1e-9);
    assert!(rep_no_sham.zero_widen_vs_stock.max_protected_proj_frob <= 1e-5);
    assert!(rep_no_sham.active_vs_zero_widen.max_abs_logit_diff_vs_control <= 1e-4);
    assert!((rep_no_sham.active_vs_zero_widen.argmax_match_fraction - 1.0).abs() <= 1e-9);
    assert!(rep_no_sham.gate_holds);

    let rep_with_sham =
        run_bf16_physical_gate(&stock_dir, &zero_widen_dir, &active_dir, Some(&sham_dir))
            .expect("bf16 physical gate with sham");
    let sham_arm = rep_with_sham
        .sham_vs_zero_widen
        .expect("Some(sham_dir) must populate sham_vs_zero_widen");
    assert!(sham_arm.max_abs_logit_diff_vs_control.is_finite());
    assert!((0.0..=1.0).contains(&sham_arm.argmax_match_fraction));
}
