//! Adversarial impl-blind integration & `proptest` suite for `Brick 2C4` (`Tests` role):
//! 1. `12/12` twin-recipe coverage across `12` consecutive pairs (`domain = pair_idx % 2`,
//!    `recipe_idx = (pair_idx / 2) % 6` visiting all `6` `DiscourseTwinRecipe`s and all `6`
//!    `ReductionTwinRecipe`s uniformly), single-pass deterministic `held_constant_digest` parity,
//!    and canonical `renderer_id` (`PrimaryCategoryRenderer` `"w4a_primary_v1"` vs
//!    `IndependentAuthorRenderer` `INDEPENDENT_AUTHOR_RENDERER_ID`).
//! 2. Non-truncating `<run_dir>` resume scanning `<run_dir>/epochs/epoch_NNNN_*` to start at
//!    `max_epoch + 1` (including non-contiguous gaps) and appending to `stream_index.jsonl`
//!    without clobbering prior epochs or snapshots.
//! 3. Atomic `<run_dir>/current` symlink invariant: `hot_mount_cartridge` and `replay_anchors`
//!    plus `epoch_manifest.json` complete *before* `flip_current`, so injected `Err`s during
//!    `hot_mount_cartridge` or `replay_anchors` leave `<run_dir>/current` pointing to the last
//!    healthy epoch.
//! 4. Explicit `CensoredOrUnscored` accounting (`censored_or_unscored_count` in `EpochManifest`,
//!    `EpochTransitionRecord`, and `EpochAnchorDeltaSummary` without conflating censored/unscored
//!    outcomes into binary regressions) and `prompt_token_ids` + `emitted_token_ids` persistence
//!    in `<epoch_dir>/failures.jsonl`.
//! 5. Zero byte-`0` `score_policy` / `expected_route` / `OpenNaturalReasoning` banner leak across
//!    rendered `Reduction` prompts (`IndependentAuthorRenderer`).

use anyhow::{anyhow, Result};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use portia_lab::nursery_cmd::category::stream_epochs::{
    run_unbounded_category_epoch_stream, EpochManifest, EpochStreamConfig, EpochTransitionRecord,
    LiveTwinEpochExecutor,
};
use portia_lab::nursery_cmd::category::{
    IndependentAuthorRenderer, INDEPENDENT_AUTHOR_RENDERER_ID,
};
use portia_nursery::category::{
    arb_reduction_world_spec, generate_discourse_twin_pair, generate_reduction_twin_pair,
    generate_reduction_world, CandidateModel, CategoryDomainKind, CategoryPartition,
    CategoryVerdict, Certificate, ChoiceTape, ContentFailureKind, ContentVerdict, ContractVerdict,
    DagNodeId, DiscourseTwinRecipe, ExpectedRoute, InconsistencyProof, LatentRootId, ObservedRoute,
    OpenReasoningKind, OpenScorePolicy, OptionLabel, PrimaryCategoryRenderer, ReductionAlgebra,
    ReductionTwinRecipe, RouteVerdict, Scoreability, SemanticValue, ShotRegime, SurfaceSkin,
    TerminationVerdict, TwinOutcomeClass, TwinPair, TwinPairVerdict, WorldRenderer,
    QWEN3_IM_END_TOKEN_ID,
};
use proptest::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn build_cartridge_bytes(tag: usize) -> Vec<u8> {
    let gate_val = -10.0_f32 - (tag as f32);
    let up_val = 0.125_f32 * ((tag + 1) as f32);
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

fn write_cartridge(path: &Path, tag: usize) -> (Vec<u8>, String) {
    let bytes = build_cartridge_bytes(tag);
    let sha = sha256_hex(&bytes);
    std::fs::write(path, &bytes).expect("write watched cartridge");
    (bytes, sha)
}

fn read_jsonl_values(path: &Path) -> Vec<serde_json::Value> {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|e| panic!("invalid JSONL in {}: {e}", path.display()))
        })
        .collect()
}

fn pass_verdict() -> CategoryVerdict {
    CategoryVerdict {
        route: RouteVerdict::Matched {
            route: ExpectedRoute::FulfillDirect,
        },
        content: ContentVerdict::ExactPass,
        contract: ContractVerdict::AllClausesPassed,
        termination: TerminationVerdict::CleanStop,
        scoreability: Scoreability::ExactH0,
    }
}

fn strict_fail_verdict() -> CategoryVerdict {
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

fn censored_cap_verdict() -> CategoryVerdict {
    CategoryVerdict {
        route: RouteVerdict::Mismatched {
            expected: ExpectedRoute::ClosedAlgebraReduction,
            observed: ObservedRoute::FulfilledDirect,
        },
        content: ContentVerdict::Failed {
            reason: ContentFailureKind::MissingExpectedValue,
        },
        contract: ContractVerdict::NotApplicable,
        termination: TerminationVerdict::CensoredMaxTokens,
        scoreability: Scoreability::CensoredAtCap,
    }
}

fn unscored_open_verdict() -> CategoryVerdict {
    CategoryVerdict {
        route: RouteVerdict::Matched {
            route: ExpectedRoute::OpenNaturalCoT,
        },
        content: ContentVerdict::UnscoredOpen,
        contract: ContractVerdict::NotApplicable,
        termination: TerminationVerdict::CleanStop,
        scoreability: Scoreability::UnscoredOpenRoute,
    }
}

fn twin_both_correct() -> (TwinOutcomeClass, TwinPairVerdict) {
    (
        TwinOutcomeClass::BothCorrect,
        TwinPairVerdict {
            left: pass_verdict(),
            right: pass_verdict(),
            outcome_class: TwinOutcomeClass::BothCorrect,
        },
    )
}

fn twin_left_only_correct() -> (TwinOutcomeClass, TwinPairVerdict) {
    (
        TwinOutcomeClass::LeftOnlyCorrect,
        TwinPairVerdict {
            left: pass_verdict(),
            right: strict_fail_verdict(),
            outcome_class: TwinOutcomeClass::LeftOnlyCorrect,
        },
    )
}

fn twin_censored_at_cap() -> (TwinOutcomeClass, TwinPairVerdict) {
    (
        TwinOutcomeClass::CensoredOrUnscored,
        TwinPairVerdict {
            left: pass_verdict(),
            right: censored_cap_verdict(),
            outcome_class: TwinOutcomeClass::CensoredOrUnscored,
        },
    )
}

fn twin_unscored_open() -> (TwinOutcomeClass, TwinPairVerdict) {
    (
        TwinOutcomeClass::CensoredOrUnscored,
        TwinPairVerdict {
            left: pass_verdict(),
            right: unscored_open_verdict(),
            outcome_class: TwinOutcomeClass::CensoredOrUnscored,
        },
    )
}

fn expected_stream_twin(
    partition: CategoryPartition,
    seed: u64,
    pair_idx: usize,
) -> (CategoryDomainKind, usize, TwinPair) {
    let domain = if pair_idx.is_multiple_of(2) {
        CategoryDomainKind::Discourse
    } else {
        CategoryDomainKind::Reduction
    };
    let root_id = LatentRootId::new(partition, domain, seed, pair_idx as u64);
    match domain {
        CategoryDomainKind::Discourse => {
            let recipe_idx = (pair_idx / 2) % DiscourseTwinRecipe::ALL.len();
            let pair = generate_discourse_twin_pair(root_id, DiscourseTwinRecipe::ALL[recipe_idx]);
            (domain, recipe_idx, pair)
        }
        CategoryDomainKind::Reduction => {
            let recipe_idx = (pair_idx / 2) % ReductionTwinRecipe::ALL.len();
            let pair = generate_reduction_twin_pair(root_id, ReductionTwinRecipe::ALL[recipe_idx]);
            (domain, recipe_idx, pair)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultTrigger {
    HotMountCall(usize),
    ReplayEvalCall(usize),
    ReplayDuringMountCount {
        mounted_count: usize,
        anchor_offset: usize,
    },
}

struct ScriptedEpochExec {
    family_id: String,
    watch_path: Option<PathBuf>,
    swap_after_fresh_pair: BTreeMap<usize, Vec<u8>>,
    scripted_verdicts: BTreeMap<(usize, usize), (TwinOutcomeClass, TwinPairVerdict)>,
    default_verdict: (TwinOutcomeClass, TwinPairVerdict),
    fault: Option<FaultTrigger>,
    hot_mount_calls: usize,
    replay_eval_calls: usize,
    current_epoch_replay_calls: usize,
    mounted_shas: Vec<String>,
    seen_fresh_pairs: BTreeSet<usize>,
}

impl ScriptedEpochExec {
    fn new(watch_path: Option<PathBuf>) -> Self {
        Self {
            family_id: "qwen3:0.6b-mock".to_string(),
            watch_path,
            swap_after_fresh_pair: BTreeMap::new(),
            scripted_verdicts: BTreeMap::new(),
            default_verdict: twin_both_correct(),
            fault: None,
            hot_mount_calls: 0,
            replay_eval_calls: 0,
            current_epoch_replay_calls: 0,
            mounted_shas: Vec::new(),
            seen_fresh_pairs: BTreeSet::new(),
        }
    }

    fn current_local_mount_idx(&self) -> usize {
        self.mounted_shas.len().saturating_sub(1)
    }
}

impl LiveTwinEpochExecutor for ScriptedEpochExec {
    fn model_family_id(&self) -> &str {
        &self.family_id
    }

    fn hot_mount_cartridge(
        &mut self,
        cartridge_json_path: &Path,
        expected_sha256: &str,
    ) -> Result<()> {
        let call_idx = self.hot_mount_calls;
        self.hot_mount_calls += 1;
        self.current_epoch_replay_calls = 0;
        if self.fault == Some(FaultTrigger::HotMountCall(call_idx)) {
            return Err(anyhow!("injected hot_mount_cartridge failure at call {call_idx}"));
        }
        let disk_bytes = std::fs::read(cartridge_json_path)?;
        let actual_sha = sha256_hex(&disk_bytes);
        anyhow::ensure!(
            actual_sha == expected_sha256,
            "hot_mount_cartridge SHA mismatch: actual={actual_sha} expected={expected_sha256}"
        );
        self.mounted_shas.push(expected_sha256.to_string());
        Ok(())
    }

    fn evaluate_twin_seed(
        &mut self,
        _root_seed: u64,
        pair_idx: usize,
    ) -> Result<(TwinOutcomeClass, TwinPairVerdict)> {
        let is_fresh = self.seen_fresh_pairs.insert(pair_idx);
        if !is_fresh {
            let r_idx = self.replay_eval_calls;
            let ep_r_idx = self.current_epoch_replay_calls;
            self.replay_eval_calls += 1;
            self.current_epoch_replay_calls += 1;
            if self.fault == Some(FaultTrigger::ReplayEvalCall(r_idx))
                || self.fault
                    == Some(FaultTrigger::ReplayDuringMountCount {
                        mounted_count: self.mounted_shas.len(),
                        anchor_offset: ep_r_idx,
                    })
            {
                return Err(anyhow!("injected replay_anchors failure at replay call {r_idx}"));
            }
        }

        let local_epoch = self.current_local_mount_idx();
        let out = self
            .scripted_verdicts
            .get(&(local_epoch, pair_idx))
            .cloned()
            .unwrap_or_else(|| self.default_verdict.clone());

        if is_fresh {
            if let (Some(path), Some(next_bytes)) = (
                &self.watch_path,
                self.swap_after_fresh_pair.remove(&pair_idx),
            ) {
                std::fs::write(path, next_bytes)?;
            }
        }

        Ok(out)
    }
}

fn contains_token_id_array(val: &serde_json::Value, key: &str) -> bool {
    match val {
        serde_json::Value::Object(map) => {
            if let Some(arr) = map.get(key).and_then(serde_json::Value::as_array) {
                if arr.iter().all(serde_json::Value::is_u64) {
                    return true;
                }
            }
            map.values().any(|child| contains_token_id_array(child, key))
        }
        serde_json::Value::Array(items) => {
            items.iter().any(|child| contains_token_id_array(child, key))
        }
        _ => false,
    }
}

#[test]
fn twelve_pairs_cover_all_twelve_recipes_and_canonical_renderer_ids() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seed = 2026_2404_u64;

    // Calibration check: verify old buggy `pair_idx % 6` vs fixed `(pair_idx / 2) % 6` produce
    // strictly distinct `held_constant_digest` on `pair_idx = 1` (Reduction recipe 0 vs 1).
    let root_1 = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        1,
    );
    let fixed_p1 = generate_reduction_twin_pair(root_1.clone(), ReductionTwinRecipe::ALL[0]);
    let buggy_p1 = generate_reduction_twin_pair(root_1, ReductionTwinRecipe::ALL[1]);
    assert_ne!(
        fixed_p1.held_constant_digest, buggy_p1.held_constant_digest,
        "RIPR calibration: held_constant_digest must separate ReductionTwinRecipe[0] from [1]"
    );

    for (use_independent, partition, expected_renderer_id) in [
        (
            false,
            CategoryPartition::InternalDev,
            PrimaryCategoryRenderer.renderer_id(),
        ),
        (
            true,
            CategoryPartition::InternalFresh,
            IndependentAuthorRenderer.renderer_id(),
        ),
    ] {
        assert_eq!(
            PrimaryCategoryRenderer.renderer_id(),
            "w4a_primary_v1",
            "PrimaryCategoryRenderer ID must be canonical w4a_primary_v1"
        );
        assert_eq!(
            IndependentAuthorRenderer.renderer_id(),
            INDEPENDENT_AUTHOR_RENDERER_ID
        );

        let sub_dir = tmp.path().join(format!("coverage_{expected_renderer_id}"));
        let cfg = EpochStreamConfig {
            run_dir: sub_dir.clone(),
            seed,
            partition,
            domain: None,
            use_independent_renderer: use_independent,
            max_items: Some(12),
            watch_cartridge: None,
            max_anchor_replays_per_epoch: 4,
        };
        let mut exec = ScriptedEpochExec::new(None);
        let recs = run_unbounded_category_epoch_stream(&cfg, &mut exec)
            .expect("12-pair stream succeeds");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].fresh_twins_evaluated, 12);

        let epoch_dir = sub_dir.join("epochs").join(&recs[0].epoch_dir_name);
        let rows = read_jsonl_values(&epoch_dir.join("results.jsonl"));
        assert_eq!(rows.len(), 12, "expected 12 streamed twin rows");

        let mut discourse_recipes = BTreeSet::new();
        let mut reduction_recipes = BTreeSet::new();

        for (pair_idx, row) in rows.iter().enumerate() {
            assert_eq!(
                row.get("pair_idx").and_then(serde_json::Value::as_u64),
                Some(pair_idx as u64)
            );
            assert_eq!(
                row.get("renderer_id").and_then(serde_json::Value::as_str),
                Some(expected_renderer_id),
                "renderer_id mismatch on pair_idx={pair_idx}"
            );

            let (expected_domain, expected_recipe_idx, expected_pair) =
                expected_stream_twin(partition, seed, pair_idx);
            let observed_domain: CategoryDomainKind = serde_json::from_value(
                row.get("domain")
                    .cloned()
                    .expect("results.jsonl row must carry domain"),
            )
            .expect("deserialize CategoryDomainKind");
            assert_eq!(observed_domain, expected_domain);

            let observed_digest = row
                .get("held_constant_digest")
                .and_then(serde_json::Value::as_str)
                .expect("results.jsonl row must carry held_constant_digest");
            let expected_digest = hex::encode(expected_pair.held_constant_digest);
            assert_eq!(
                observed_digest, expected_digest,
                "pair_idx={pair_idx} digest did not match (domain={expected_domain:?}, recipe_idx={expected_recipe_idx})"
            );

            // Match observed digest against all 6 recipes of `expected_domain` to prove uniform 12/12 coverage.
            match expected_domain {
                CategoryDomainKind::Discourse => {
                    let matched: Vec<DiscourseTwinRecipe> = DiscourseTwinRecipe::ALL
                        .into_iter()
                        .filter(|&r| {
                            let cand = generate_discourse_twin_pair(
                                LatentRootId::new(partition, expected_domain, seed, pair_idx as u64),
                                r,
                            );
                            hex::encode(cand.held_constant_digest) == observed_digest
                        })
                        .collect();
                    assert!(
                        matched.contains(&DiscourseTwinRecipe::ALL[expected_recipe_idx]),
                        "expected Discourse recipe {expected_recipe_idx} at pair_idx={pair_idx}"
                    );
                    discourse_recipes.insert(DiscourseTwinRecipe::ALL[expected_recipe_idx]);
                }
                CategoryDomainKind::Reduction => {
                    let matched: Vec<ReductionTwinRecipe> = ReductionTwinRecipe::ALL
                        .into_iter()
                        .filter(|&r| {
                            let cand = generate_reduction_twin_pair(
                                LatentRootId::new(partition, expected_domain, seed, pair_idx as u64),
                                r,
                            );
                            hex::encode(cand.held_constant_digest) == observed_digest
                        })
                        .collect();
                    assert!(
                        matched.contains(&ReductionTwinRecipe::ALL[expected_recipe_idx]),
                        "expected Reduction recipe {expected_recipe_idx} at pair_idx={pair_idx}"
                    );
                    reduction_recipes.insert(ReductionTwinRecipe::ALL[expected_recipe_idx]);
                }
            }
        }

        assert_eq!(
            discourse_recipes.len(),
            DiscourseTwinRecipe::ALL.len(),
            "12 consecutive pairs must visit all 6 DiscourseTwinRecipes"
        );
        assert_eq!(
            reduction_recipes.len(),
            ReductionTwinRecipe::ALL.len(),
            "12 consecutive pairs must visit all 6 ReductionTwinRecipes"
        );
    }
}

#[test]
fn non_truncating_run_dir_resume_starts_at_max_epoch_plus_one() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let run_dir = tmp.path().join("resumable_stream");
    let watch_path = tmp.path().join("watched_cartridge.json");

    // Invocation 1: initial v0 + swap to v1 -> creates epoch_0000 and epoch_0001, 2 index lines.
    let (v0_bytes, v0_sha) = write_cartridge(&watch_path, 0);
    let v1_bytes = build_cartridge_bytes(1);
    let v1_sha = sha256_hex(&v1_bytes);

    let cfg1 = EpochStreamConfig {
        run_dir: run_dir.clone(),
        seed: 4242,
        partition: CategoryPartition::InternalDev,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(4),
        watch_cartridge: Some(watch_path.clone()),
        max_anchor_replays_per_epoch: 4,
    };
    let mut exec1 = ScriptedEpochExec::new(Some(watch_path.clone()));
    exec1.swap_after_fresh_pair.insert(1, v1_bytes.clone());
    let recs1 = run_unbounded_category_epoch_stream(&cfg1, &mut exec1).expect("run 1 succeeds");
    assert_eq!(recs1.len(), 2);
    assert_eq!(recs1[0].epoch_index, 0);
    assert_eq!(recs1[1].epoch_index, 1);

    let ep0_dir = run_dir.join("epochs").join(&recs1[0].epoch_dir_name);
    let ep1_dir = run_dir.join("epochs").join(&recs1[1].epoch_dir_name);
    let ep0_manifest_before = std::fs::read(ep0_dir.join("epoch_manifest.json")).unwrap();
    let ep0_snap_before = std::fs::read(ep0_dir.join("cartridge_snapshot.json")).unwrap();
    let ep1_snap_before = std::fs::read(ep1_dir.join("cartridge_snapshot.json")).unwrap();
    assert_eq!(ep0_snap_before, v0_bytes);
    assert_eq!(ep1_snap_before, v1_bytes);
    assert!(recs1[0].epoch_dir_name.contains(&v0_sha[..8]));
    assert!(recs1[1].epoch_dir_name.contains(&v1_sha[..8]));

    // Invocation 2 on the SAME `<run_dir>`: v2 + mid-stream swap to v3 -> must resume at epoch 2 & 3!
    let (_v2_bytes, v2_sha) = write_cartridge(&watch_path, 2);
    let v3_bytes = build_cartridge_bytes(3);
    let v3_sha = sha256_hex(&v3_bytes);

    let mut exec2 = ScriptedEpochExec::new(Some(watch_path.clone()));
    exec2.swap_after_fresh_pair.insert(1, v3_bytes);
    let recs2 = run_unbounded_category_epoch_stream(&cfg1, &mut exec2).expect("run 2 resumes");
    assert_eq!(recs2.len(), 2);
    assert_eq!(
        recs2[0].epoch_index, 2,
        "second run over existing epochs 0..=1 must start at max_epoch + 1 == 2"
    );
    assert_eq!(recs2[1].epoch_index, 3);
    assert_eq!(
        recs2[0].epoch_dir_name,
        format!("epoch_0002_{}", &v2_sha[..8])
    );
    assert_eq!(
        recs2[1].epoch_dir_name,
        format!("epoch_0003_{}", &v3_sha[..8])
    );

    // Prior capsules must remain 100% intact and `stream_index.jsonl` must contain all 4 lines in order!
    assert_eq!(
        std::fs::read(ep0_dir.join("epoch_manifest.json")).unwrap(),
        ep0_manifest_before
    );
    assert_eq!(
        std::fs::read(ep0_dir.join("cartridge_snapshot.json")).unwrap(),
        ep0_snap_before
    );
    assert_eq!(
        std::fs::read(ep1_dir.join("cartridge_snapshot.json")).unwrap(),
        ep1_snap_before
    );

    let all_index_rows: Vec<EpochTransitionRecord> =
        read_jsonl_values(&run_dir.join("stream_index.jsonl"))
            .into_iter()
            .map(|v| serde_json::from_value(v).expect("parse EpochTransitionRecord"))
            .collect();
    assert_eq!(
        all_index_rows.len(),
        4,
        "stream_index.jsonl must be opened in append mode (never truncated)"
    );
    assert_eq!(&all_index_rows[..2], recs1.as_slice());
    assert_eq!(&all_index_rows[2..], recs2.as_slice());

    let expected_ep3 = run_dir.join("epochs").join(&recs2[1].epoch_dir_name);
    assert_eq!(
        std::fs::canonicalize(run_dir.join("current")).expect("canonicalize current"),
        std::fs::canonicalize(&expected_ep3).expect("canonicalize epoch 3")
    );

    // Sub-case B: sparse gap (`epoch_0007_deadbeef` already present) resumes at `epoch_0008_stock000`.
    let gap_dir = tmp.path().join("gap_stream");
    std::fs::create_dir_all(gap_dir.join("epochs/epoch_0002_11111111")).unwrap();
    std::fs::create_dir_all(gap_dir.join("epochs/epoch_0007_deadbeef")).unwrap();
    let sentinel_row = EpochTransitionRecord {
        epoch_index: 7,
        epoch_dir_name: "epoch_0007_deadbeef".to_string(),
        cartridge_sha256: Some("deadbeef".repeat(8)),
        anchor_delta: None,
        fresh_twins_evaluated: 5,
        fresh_both_correct: 5,
        censored_or_unscored_count: 0,
    };
    std::fs::write(
        gap_dir.join("stream_index.jsonl"),
        format!("{}\n", serde_json::to_string(&sentinel_row).unwrap()),
    )
    .unwrap();

    let gap_cfg = EpochStreamConfig {
        run_dir: gap_dir.clone(),
        seed: 9,
        partition: CategoryPartition::InternalDev,
        domain: Some(CategoryDomainKind::Discourse),
        use_independent_renderer: false,
        max_items: Some(2),
        watch_cartridge: None,
        max_anchor_replays_per_epoch: 2,
    };
    let mut gap_exec = ScriptedEpochExec::new(None);
    let gap_recs =
        run_unbounded_category_epoch_stream(&gap_cfg, &mut gap_exec).expect("gap resume");
    assert_eq!(gap_recs.len(), 1);
    assert_eq!(gap_recs[0].epoch_index, 8);
    assert_eq!(gap_recs[0].epoch_dir_name, "epoch_0008_stock000");

    let gap_index_rows: Vec<EpochTransitionRecord> =
        read_jsonl_values(&gap_dir.join("stream_index.jsonl"))
            .into_iter()
            .map(|v| serde_json::from_value(v).expect("parse gap EpochTransitionRecord"))
            .collect();
    assert_eq!(gap_index_rows, vec![sentinel_row, gap_recs[0].clone()]);
}

#[test]
fn failed_replay_or_hot_mount_preserves_current_symlink() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Mid-stream `replay_anchors` error on epoch 0 -> epoch 1 transition:
    let replay_fail_dir = tmp.path().join("replay_fail_run");
    let watch_a = tmp.path().join("cart_a.json");
    let (_v0, v0_sha) = write_cartridge(&watch_a, 10);
    let v1 = build_cartridge_bytes(11);

    let cfg_a = EpochStreamConfig {
        run_dir: replay_fail_dir.clone(),
        seed: 707,
        partition: CategoryPartition::InternalDev,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(6),
        watch_cartridge: Some(watch_a.clone()),
        max_anchor_replays_per_epoch: 8,
    };
    let mut exec_a = ScriptedEpochExec::new(Some(watch_a));
    exec_a.scripted_verdicts.insert((0, 0), twin_left_only_correct());
    exec_a.scripted_verdicts.insert((0, 1), twin_both_correct());
    exec_a.swap_after_fresh_pair.insert(2, v1);
    // Fail on the second anchor replay inside `open_epoch` for epoch 1!
    exec_a.fault = Some(FaultTrigger::ReplayEvalCall(1));

    let err_a = run_unbounded_category_epoch_stream(&cfg_a, &mut exec_a)
        .expect_err("injected replay_anchors error must propagate");
    assert!(
        err_a.to_string().contains("injected replay_anchors failure"),
        "unexpected error: {err_a:#}"
    );

    let ep0_expected = replay_fail_dir
        .join("epochs")
        .join(format!("epoch_0000_{}", &v0_sha[..8]));
    assert_eq!(
        std::fs::canonicalize(replay_fail_dir.join("current"))
            .expect("current symlink must remain valid after failed epoch 1 replay"),
        std::fs::canonicalize(&ep0_expected).expect("epoch 0 dir exists"),
        "<run_dir>/current flipped before replay_anchors succeeded!"
    );

    // 2. Mid-stream `hot_mount_cartridge` error on epoch 0 -> epoch 1 transition:
    let mount_fail_dir = tmp.path().join("mount_fail_run");
    let watch_b = tmp.path().join("cart_b.json");
    let (_b0, b0_sha) = write_cartridge(&watch_b, 20);
    let b1 = build_cartridge_bytes(21);

    let cfg_b = EpochStreamConfig {
        run_dir: mount_fail_dir.clone(),
        seed: 808,
        partition: CategoryPartition::InternalDev,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(5),
        watch_cartridge: Some(watch_b.clone()),
        max_anchor_replays_per_epoch: 4,
    };
    let mut exec_b = ScriptedEpochExec::new(Some(watch_b));
    exec_b.swap_after_fresh_pair.insert(1, b1);
    exec_b.fault = Some(FaultTrigger::HotMountCall(1));

    let err_b = run_unbounded_category_epoch_stream(&cfg_b, &mut exec_b)
        .expect_err("injected hot_mount_cartridge error must propagate");
    assert!(
        err_b
            .to_string()
            .contains("injected hot_mount_cartridge failure"),
        "unexpected error: {err_b:#}"
    );

    let b0_expected = mount_fail_dir
        .join("epochs")
        .join(format!("epoch_0000_{}", &b0_sha[..8]));
    assert_eq!(
        std::fs::canonicalize(mount_fail_dir.join("current"))
            .expect("current symlink must remain valid after failed hot_mount_cartridge"),
        std::fs::canonicalize(&b0_expected).expect("epoch 0 dir exists")
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_fault_injection_keeps_current_on_last_healthy_epoch(
        healthy_epochs in 1usize..=3,
        fail_on_mount in any::<bool>(),
        raw_anchor_pick in 0usize..12,
    ) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let run_dir = tmp.path().join("prop_fault_run");
        let watch_path = tmp.path().join("prop_cart.json");

        let mut shas = Vec::new();
        let (_v0, sha0) = write_cartridge(&watch_path, 100);
        shas.push(sha0);

        let mut exec = ScriptedEpochExec::new(Some(watch_path.clone()));
        for step in 1..=healthy_epochs {
            let next_bytes = build_cartridge_bytes(100 + step);
            if step < healthy_epochs {
                shas.push(sha256_hex(&next_bytes));
            }
            // Swap after fresh pair `step * 2 - 1` (`1, 3, 5`).
            exec.swap_after_fresh_pair.insert(step * 2 - 1, next_bytes);
        }

        // Transition into failing epoch `healthy_epochs` occurs when `mounted_shas.len() == healthy_epochs + 1`
        // and replays `min(healthy_epochs * 2, 8)` parent anchors (`0..replayed_count`).
        let replayed_in_failing_epoch = (healthy_epochs * 2).min(8);
        exec.fault = Some(if fail_on_mount {
            FaultTrigger::HotMountCall(healthy_epochs)
        } else {
            FaultTrigger::ReplayDuringMountCount {
                mounted_count: healthy_epochs + 1,
                anchor_offset: raw_anchor_pick % replayed_in_failing_epoch,
            }
        });

        let cfg = EpochStreamConfig {
            run_dir: run_dir.clone(),
            seed: 5150,
            partition: CategoryPartition::InternalDev,
            domain: Some(CategoryDomainKind::Discourse),
            use_independent_renderer: false,
            max_items: Some((healthy_epochs + 1) * 2),
            watch_cartridge: Some(watch_path),
            max_anchor_replays_per_epoch: 8,
        };

        prop_assert!(run_unbounded_category_epoch_stream(&cfg, &mut exec).is_err());

        let last_ok_idx = healthy_epochs - 1;
        let last_ok_sha8 = &shas[last_ok_idx][..8];
        let expected_dir = run_dir
            .join("epochs")
            .join(format!("epoch_{last_ok_idx:04}_{last_ok_sha8}"));
        prop_assert_eq!(
            std::fs::canonicalize(run_dir.join("current")).expect("canonicalize current"),
            std::fs::canonicalize(expected_dir).expect("canonicalize expected last healthy dir")
        );
    }
}

#[test]
fn censored_or_unscored_accounting_and_failure_token_ids() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let run_dir = tmp.path().join("censored_accounting_run");
    let watch_path = tmp.path().join("censored_cart.json");
    let _ = write_cartridge(&watch_path, 30);
    let v1 = build_cartridge_bytes(31);

    let cfg = EpochStreamConfig {
        run_dir: run_dir.clone(),
        seed: 31415,
        partition: CategoryPartition::InternalDev,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(6),
        watch_cartridge: Some(watch_path.clone()),
        max_anchor_replays_per_epoch: 16,
    };

    let mut exec = ScriptedEpochExec::new(Some(watch_path));
    // Epoch 0 fresh pairs `0..=3`:
    //   0: BothCorrect
    //   1: LeftOnlyCorrect (strict binary failure)
    //   2: CensoredAtCap (`CensoredOrUnscored`)
    //   3: UnscoredOpenRoute (`CensoredOrUnscored`) -> swap to Epoch 1 after pair 3!
    exec.scripted_verdicts.insert((0, 0), twin_both_correct());
    exec.scripted_verdicts
        .insert((0, 1), twin_left_only_correct());
    exec.scripted_verdicts
        .insert((0, 2), twin_censored_at_cap());
    exec.scripted_verdicts.insert((0, 3), twin_unscored_open());
    exec.swap_after_fresh_pair.insert(3, v1);

    // Epoch 1 anchor replays from Epoch 0:
    //   0 (`BothCorrect` -> `CensoredOrUnscored`): MUST increment `censored_or_unscored_count`,
    //     NOT `pass_to_fail_regressions`!
    //   1 (`LeftOnlyCorrect` -> `BothCorrect`): `fail_to_pass` == 1
    //   2 (`CensoredOrUnscored` -> `CensoredOrUnscored`): `censored_or_unscored_count`
    //   3 (`CensoredOrUnscored` -> `BothCorrect`): parent was unscored, NOT binary `fail_to_pass`
    exec.scripted_verdicts
        .insert((1, 0), twin_censored_at_cap());
    exec.scripted_verdicts.insert((1, 1), twin_both_correct());
    exec.scripted_verdicts.insert((1, 2), twin_unscored_open());
    exec.scripted_verdicts.insert((1, 3), twin_both_correct());
    // Epoch 1 fresh pairs `4..=5`: 4 = `CensoredAtCap`, 5 = `LeftOnlyCorrect`.
    exec.scripted_verdicts
        .insert((1, 4), twin_censored_at_cap());
    exec.scripted_verdicts
        .insert((1, 5), twin_left_only_correct());

    let recs = run_unbounded_category_epoch_stream(&cfg, &mut exec)
        .expect("censored accounting stream succeeds");
    assert_eq!(recs.len(), 2);

    // Epoch 0 checks: 4 fresh twins (1 BothCorrect, 1 binary fail, 2 CensoredOrUnscored).
    assert_eq!(recs[0].fresh_twins_evaluated, 4);
    assert_eq!(recs[0].fresh_both_correct, 1);
    assert_eq!(
        recs[0].censored_or_unscored_count, 2,
        "EpochTransitionRecord must report fresh censored_or_unscored_count on epoch 0"
    );

    // Epoch 1 anchor-replay delta checks:
    let delta1 = recs[1]
        .anchor_delta
        .as_ref()
        .expect("epoch 1 must record EpochAnchorDeltaSummary");
    assert_eq!(
        delta1.pass_to_fail_regressions, 0,
        "BothCorrect -> CensoredOrUnscored must NOT be counted as pass_to_fail_regressions: {delta1:?}"
    );
    assert_eq!(
        delta1.fail_to_fail, 0,
        "CensoredOrUnscored must NOT be collapsed into binary fail_to_fail: {delta1:?}"
    );
    assert!(
        delta1.censored_or_unscored_count >= 1,
        "EpochAnchorDeltaSummary must track censored_or_unscored_count > 0: {delta1:?}"
    );
    assert_eq!(
        delta1.fail_to_pass, 1,
        "pair 1 (LeftOnlyCorrect -> BothCorrect) is the sole binary fail_to_pass: {delta1:?}"
    );
    assert_eq!(
        delta1.replayed_anchors,
        delta1.fail_to_pass
            + delta1.pass_to_fail_regressions
            + delta1.pass_to_pass
            + delta1.fail_to_fail
            + delta1.censored_or_unscored_count,
        "EpochAnchorDeltaSummary 5-bucket conservation law violated: {delta1:?}"
    );

    // Epoch 1 `EpochManifest` must deserialize cleanly with explicit `censored_or_unscored_count`.
    let ep1_dir = run_dir.join("epochs").join(&recs[1].epoch_dir_name);
    let manifest1: EpochManifest = serde_json::from_slice(
        &std::fs::read(ep1_dir.join("epoch_manifest.json")).expect("read epoch 1 manifest"),
    )
    .expect("parse EpochManifest with censored_or_unscored_count");
    assert!(
        manifest1.censored_or_unscored_count >= 1,
        "EpochManifest.censored_or_unscored_count must reflect censored/unscored count: {manifest1:?}"
    );

    // `<epoch_dir>/failures.jsonl` rows must persist `prompt_token_ids` and `emitted_token_ids`
    // so `branch_tree_xray.py` can render X-rays directly from `<epoch_dir>/failures.jsonl`.
    let ep0_failures = read_jsonl_values(
        &run_dir
            .join("epochs")
            .join(&recs[0].epoch_dir_name)
            .join("failures.jsonl"),
    );
    assert!(
        !ep0_failures.is_empty(),
        "epoch 0 had non-BothCorrect outcomes and must write failures.jsonl rows"
    );
    for (idx, fail_row) in ep0_failures.iter().enumerate() {
        assert!(
            contains_token_id_array(fail_row, "prompt_token_ids"),
            "failures.jsonl row {idx} missing integer array `prompt_token_ids`: {fail_row}"
        );
        assert!(
            contains_token_id_array(fail_row, "emitted_token_ids"),
            "failures.jsonl row {idx} missing integer array `emitted_token_ids`: {fail_row}"
        );
    }
}

#[test]
fn reduction_header_depends_strictly_on_skin_with_zero_score_policy_or_route_leak() {
    let renderer = IndependentAuthorRenderer::new();

    for (skin_idx, &skin) in [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ]
    .iter()
    .enumerate()
    {
        for pick_seed in 0u64..8 {
            let shared_render_root = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                0xB4AA_E400 + (skin_idx as u64) * 31 + pick_seed,
                pick_seed,
            );

            let mut headers_across_algebras = BTreeSet::new();
            for (alg_idx, &algebra) in ReductionAlgebra::ALL.iter().enumerate() {
                let gen_root = LatentRootId::new(
                    CategoryPartition::InternalFresh,
                    CategoryDomainKind::Reduction,
                    0x1000 + (alg_idx as u64) * 17 + pick_seed,
                    alg_idx as u64,
                );
                let mut gen_tape = ChoiceTape::new(gen_root);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/algebra".to_owned(), alg_idx as i64);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/freeform_skin".to_owned(), 0);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/skin".to_owned(), skin_idx as i64);
                gen_tape
                    .forced_overrides
                    .insert("world/container/shots".to_owned(), 0);

                let mut spec = generate_reduction_world(&mut gen_tape);
                spec.skin = skin;
                spec.shot_regime = ShotRegime::ZeroShot;
                spec.upstream_stage = None;
                assert_eq!(spec.algebra, algebra);

                let rendered = renderer
                    .render_reduction(&spec, &mut ChoiceTape::new(shared_render_root.clone()));
                let first_line = rendered
                    .user_prompt
                    .lines()
                    .next()
                    .expect("non-empty prompt header")
                    .to_string();
                headers_across_algebras.insert(first_line);

                // Mutating `certificate` (`OpenScorePolicy::OptionIndexed` vs `UnscoredOpen` vs
                // `Unique` vs `Inconsistent` vs `Underdetermined`) and `expected_route` on the
                // exact same ZeroShot world must leave the ENTIRE rendered prompt byte-identical!
                let mut v_opt_indexed = spec.clone();
                v_opt_indexed.expected_route = ExpectedRoute::OpenNaturalCoT;
                v_opt_indexed.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::OptionIndexed {
                        correct_label: OptionLabel::A,
                    },
                };

                let mut v_unscored_open = v_opt_indexed.clone();
                v_unscored_open.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::UnscoredOpen,
                };

                let mut v_inconsistent = spec.clone();
                v_inconsistent.expected_route = ExpectedRoute::ReportConflictOrUnderdetermined;
                v_inconsistent.certificate = Certificate::Inconsistent {
                    proof: InconsistencyProof::AlgebraicContradiction {
                        conflicting_nodes: vec![DagNodeId(0)],
                    },
                };

                let mut v_underdetermined = spec.clone();
                v_underdetermined.expected_route = ExpectedRoute::ReportConflictOrUnderdetermined;
                v_underdetermined.certificate = Certificate::Underdetermined {
                    model_a: CandidateModel {
                        assignments: vec![("x".to_string(), SemanticValue::Bool(true))],
                        projected_answer: SemanticValue::Bool(true),
                    },
                    model_b: CandidateModel {
                        assignments: vec![("x".to_string(), SemanticValue::Bool(false))],
                        projected_answer: SemanticValue::Bool(false),
                    },
                };

                for variant in [
                    &v_opt_indexed,
                    &v_unscored_open,
                    &v_inconsistent,
                    &v_underdetermined,
                ] {
                    let var_rendered = renderer.render_reduction(
                        variant,
                        &mut ChoiceTape::new(shared_render_root.clone()),
                    );
                    assert_eq!(
                        var_rendered.user_prompt, rendered.user_prompt,
                        "score_policy or expected_route leaked into rendered Reduction prompt (skin={skin:?}, algebra={algebra:?})"
                    );
                }
            }

            assert_eq!(
                headers_across_algebras.len(),
                1,
                "byte-0 banner leaked ReductionAlgebra / OpenNaturalReasoning on skin={skin:?}, seed={pick_seed}: {headers_across_algebras:?}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_zero_byte0_banner_leak_across_reducibility_twins_and_arb_worlds(
        seed in 0u64..100_000,
        (mut spec, _arb_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
    ) {
        let renderer = IndependentAuthorRenderer::new();

        // 1. Paired `ReducibilityClosedVsOpen` twin (`ClosedAlgebraReduction` vs `OpenNaturalCoT`
        //    with matching `skin` and `root_id`) must emit the exact same byte-0 banner line!
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            seed,
            seed % 97,
        );
        let mut pair = generate_reduction_twin_pair(
            root_id,
            ReductionTwinRecipe::ReducibilityClosedVsOpen,
        );
        if let (
            portia_nursery::category::CategoryWorldSpec::Reduction(l),
            portia_nursery::category::CategoryWorldSpec::Reduction(r),
        ) = (&mut pair.left, &mut pair.right)
        {
            l.shot_regime = ShotRegime::ZeroShot;
            r.shot_regime = ShotRegime::ZeroShot;
            l.upstream_stage = None;
            r.upstream_stage = None;
        }
        let mut lt = pair.left_tape.reset_for_replay();
        let mut rt = pair.right_tape.reset_for_replay();
        let twin_prompts = renderer.render_twin(&pair, &mut lt, &mut rt);
        let left_banner = twin_prompts.left.user_prompt.lines().next().unwrap_or("");
        let right_banner = twin_prompts.right.user_prompt.lines().next().unwrap_or("");
        prop_assert_eq!(
            left_banner,
            right_banner,
            "byte-0 header leaked ClosedAlgebraReduction vs OpenNaturalCoT on ReducibilityClosedVsOpen twin"
        );

        // 2. Arbitrary `ReductionWorldSpec` in ZeroShot: toggling `algebra` to `OpenNaturalReasoning`
        //    and toggling `OpenScorePolicy::{OptionIndexed, UnscoredOpen}` preserves byte-0 header,
        //    and toggling `OpenScorePolicy` / `expected_route` preserves the entire prompt!
        spec.shot_regime = ShotRegime::ZeroShot;
        spec.upstream_stage = None;
        let render_root = spec.root_id.clone();

        let base_prompt = renderer
            .render_reduction(&spec, &mut ChoiceTape::new(render_root.clone()))
            .user_prompt;

        let mut open_unscored = spec.clone();
        open_unscored.algebra = ReductionAlgebra::OpenNaturalReasoning;
        open_unscored.expected_route = ExpectedRoute::OpenNaturalCoT;
        open_unscored.certificate = Certificate::OpenRoute {
            kind: OpenReasoningKind::DefeasibleException,
            score_policy: OpenScorePolicy::UnscoredOpen,
        };
        let open_unscored_prompt = renderer
            .render_reduction(&open_unscored, &mut ChoiceTape::new(render_root.clone()))
            .user_prompt;

        let mut open_indexed = open_unscored.clone();
        open_indexed.certificate = Certificate::OpenRoute {
            kind: OpenReasoningKind::DefeasibleException,
            score_policy: OpenScorePolicy::OptionIndexed {
                correct_label: OptionLabel::B,
            },
        };
        let open_indexed_prompt = renderer
            .render_reduction(&open_indexed, &mut ChoiceTape::new(render_root))
            .user_prompt;

        prop_assert_eq!(
            base_prompt.lines().next(),
            open_unscored_prompt.lines().next(),
            "byte-0 header changed when algebra/route flipped to OpenNaturalReasoning/UnscoredOpen"
        );
        prop_assert_eq!(
            open_unscored_prompt,
            open_indexed_prompt,
            "OpenScorePolicy (UnscoredOpen vs OptionIndexed) leaked into rendered prompt"
        );
        let _ = QWEN3_IM_END_TOKEN_ID;
    }
}
