use super::*;
use crate::category::INDEPENDENT_AUTHOR_RENDERER_ID;
use portia_worlds_extra::category::{
    CategoryVerdict, ContentVerdict, ContractVerdict, DiscourseTwinKind, ExpectedRoute,
    ObservedRoute, ReductionTwinKind, RouteVerdict, Scoreability, TerminationVerdict, TwinMorphism,
};

fn dummy_verdict(pass_left: bool, pass_right: bool) -> (TwinOutcomeClass, TwinPairVerdict) {
    let mk = |ok: bool| CategoryVerdict {
        scoreability: Scoreability::ExactH0,
        route: if ok {
            RouteVerdict::Matched {
                route: ExpectedRoute::FulfillDirect,
            }
        } else {
            RouteVerdict::Mismatched {
                expected: ExpectedRoute::FulfillDirect,
                observed: ObservedRoute::Refused,
            }
        },
        content: ContentVerdict::ExactPass,
        contract: ContractVerdict::NotApplicable,
        termination: TerminationVerdict::CleanStop,
    };
    let outcome_class = match (pass_left, pass_right) {
        (true, true) => TwinOutcomeClass::BothCorrect,
        (true, false) => TwinOutcomeClass::LeftOnlyCorrect,
        (false, true) => TwinOutcomeClass::RightOnlyCorrect,
        (false, false) => TwinOutcomeClass::WrongDirectionBothFlipped,
    };
    (
        outcome_class,
        TwinPairVerdict {
            left: mk(pass_left),
            right: mk(pass_right),
            outcome_class,
        },
    )
}

fn unscored_verdict() -> (TwinOutcomeClass, TwinPairVerdict) {
    let mk_open = || CategoryVerdict {
        scoreability: Scoreability::UnscoredOpenRoute,
        route: RouteVerdict::Matched {
            route: ExpectedRoute::OpenNaturalCoT,
        },
        content: ContentVerdict::UnscoredOpen,
        contract: ContractVerdict::NotApplicable,
        termination: TerminationVerdict::CleanStop,
    };
    (
        TwinOutcomeClass::CensoredOrUnscored,
        TwinPairVerdict {
            left: mk_open(),
            right: mk_open(),
            outcome_class: TwinOutcomeClass::CensoredOrUnscored,
        },
    )
}

struct MockSwapExecutor {
    run_dir: PathBuf,
    watch_path: Option<PathBuf>,
    mounted_epoch: usize,
    mounted_snapshots: Vec<(PathBuf, String)>,
    fail_mount_on_call: Option<usize>,
    fail_eval_pair: Option<usize>,
    seen_current_during_mount_or_replay: Vec<Option<PathBuf>>,
    fresh_seen: BTreeSet<usize>,
}

impl LiveTwinEpochExecutor for MockSwapExecutor {
    fn mounted_cartridge_sha256(&self) -> Option<&str> {
        self.mounted_snapshots.last().map(|(_, sha)| sha.as_str())
    }

    fn model_family_id(&self) -> &str {
        "qwen3-0.6b-mock"
    }

    fn hot_mount_cartridge(
        &mut self,
        cartridge_json_path: &Path,
        expected_sha256: &str,
    ) -> Result<()> {
        self.seen_current_during_mount_or_replay
            .push(fs::read_link(self.run_dir.join("current")).ok());
        if self.fail_mount_on_call == Some(self.mounted_snapshots.len()) {
            anyhow::bail!("simulated hot_mount_cartridge failure");
        }
        let disk_bytes = fs::read(cartridge_json_path)?;
        assert_eq!(hex::encode(Sha256::digest(&disk_bytes)), expected_sha256);
        self.mounted_snapshots.push((
            cartridge_json_path.to_path_buf(),
            expected_sha256.to_owned(),
        ));
        self.mounted_epoch = self.mounted_snapshots.len() - 1;
        Ok(())
    }

    fn evaluate_twin(&mut self, twin: &StreamTwin) -> Result<TwinEvaluation> {
        let pair_idx = twin.pair.root_id.root_index as usize;
        ensure!(
            self.fail_eval_pair != Some(pair_idx),
            "failed evaluation of pair {pair_idx}"
        );
        let is_fresh = self.fresh_seen.insert(pair_idx);
        if !is_fresh {
            // Anchor replay: `<run_dir>/current` must still point to parent epoch!
            self.seen_current_during_mount_or_replay
                .push(fs::read_link(self.run_dir.join("current")).ok());
        }
        let tokens = Some((
            TwinSideTokenIds {
                prompt_token_ids: vec![10, 20, pair_idx as u32],
                emitted_token_ids: vec![100, 151_645],
                raw_stop_token_id: Some(151_645),
                active_bank: Some(CartridgeBank::Base),
                register_mux_sha256: None,
            },
            TwinSideTokenIds {
                prompt_token_ids: vec![30, 40, pair_idx as u32],
                emitted_token_ids: vec![200, 151_645],
                raw_stop_token_id: Some(151_645),
                active_bank: Some(CartridgeBank::Base),
                register_mux_sha256: None,
            },
        ));
        let res = if pair_idx == 2 {
            unscored_verdict()
        } else {
            match self.mounted_epoch {
                0 => dummy_verdict(!pair_idx.is_multiple_of(2), true),
                1 => dummy_verdict(pair_idx == 0 || !pair_idx.is_multiple_of(2), true),
                _ => dummy_verdict(true, true),
            }
        };
        if is_fresh {
            if let Some(ref wp) = self.watch_path {
                if pair_idx == 2 && self.mounted_epoch == 0 {
                    fs::write(wp, br#"{"cartridge":"v1","lowered_plan_sha256":"plan1"}"#)?;
                } else if pair_idx == 4 && self.mounted_epoch == 1 {
                    fs::write(wp, br#"{"cartridge":"v2","lowered_plan_sha256":"plan2"}"#)?;
                }
            }
        }
        Ok(TwinEvaluation {
            verdict: res.1,
            tokens,
        })
    }
}

#[test]
fn twelve_consecutive_pairs_cover_all_twelve_recipes_and_cache_single_pass() {
    let cfg = EpochStreamConfig {
        run_dir: PathBuf::from("/tmp/unused"),
        seed: 2026,
        partition: CategoryPartition::InternalFresh,
        domain: None,
        use_independent_renderer: true,
        max_items: Some(12),
        cartridge: StreamCartridge::Stock,
        max_anchor_replays_per_epoch: 4,
    };
    let mut cache = TwinPairStreamCache::new();
    let mut disc_kinds = BTreeSet::new();
    let mut red_kinds = BTreeSet::new();

    for pair_idx in 0..12usize {
        let left_domain = cache
            .world_and_tape_for_side(&cfg, pair_idx, 0)
            .0
            .root_id()
            .domain;
        let right_domain = cache
            .world_and_tape_for_side(&cfg, pair_idx, 1)
            .0
            .root_id()
            .domain;
        assert_eq!(left_domain, right_domain);
        let pair = cache.get_or_generate(&cfg, pair_idx);
        match &pair.morphism {
            TwinMorphism::Discourse(kind) => {
                let tag = match kind {
                        DiscourseTwinKind::ScopeFlip {
                            left_scope,
                            right_scope,
                            left_disposition,
                            right_disposition,
                            ..
                        } => format!(
                            "scope:{left_scope:?}/{left_disposition:?}->{right_scope:?}/{right_disposition:?}"
                        ),
                        DiscourseTwinKind::GenreFlip { .. } => "genre_flip".to_owned(),
                        DiscourseTwinKind::CompletionBoundaryFlip { .. } => {
                            "completion_boundary_flip".to_owned()
                        }
                        DiscourseTwinKind::ContractSatisfiabilityFlip { .. } => {
                            "contract_satisfiability_flip".to_owned()
                        }
                    };
                disc_kinds.insert(tag);
            }
            TwinMorphism::Reduction(kind) => {
                let tag = match kind {
                    ReductionTwinKind::Quantitative { .. } => panic!("generic Category stream yielded a quantitative twin"),
                    ReductionTwinKind::ReducibilityFlip { .. } => "reducibility_flip",
                    ReductionTwinKind::PremiseDropUnderdetermined { .. } => "premise_drop",
                    ReductionTwinKind::PremiseConflictInjection { .. } => "premise_conflict",
                    ReductionTwinKind::ScaleMorphismTwin { .. } => "scale_swap",
                    ReductionTwinKind::SkinOrShotFlip { .. } => "skin_or_shot_flip",
                    ReductionTwinKind::IndirectAttributeToggle { .. } => "indirect_toggle",
                };
                red_kinds.insert(tag);
            }
        }
    }
    assert_eq!(
        cache.generated_pair_count(),
        12,
        "24 side lookups across 12 pairs must generate each TwinPair once"
    );
    assert_eq!(disc_kinds.len(), DiscourseTwinRecipe::ALL.len());
    assert_eq!(red_kinds.len(), ReductionTwinRecipe::ALL.len());
    assert_eq!(active_renderer_id(false), "w4a_primary_v1");
    assert_eq!(active_renderer_id(true), INDEPENDENT_AUTHOR_RENDERER_ID);
}

#[test]
fn epoch_stream_handles_resume_post_replay_flip_censored_counts_and_failure_tokens() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. Stock run + non-truncating resume on the same `<run_dir>`:
    let stock_run = tmp.path().join("stock_run");
    let mut stock_exec = MockSwapExecutor {
        run_dir: stock_run.clone(),
        watch_path: None,
        mounted_epoch: 0,
        mounted_snapshots: Vec::new(),
        fail_eval_pair: None,
        fail_mount_on_call: None,
        seen_current_during_mount_or_replay: Vec::new(),
        fresh_seen: BTreeSet::new(),
    };
    let stock_recs_1 = run_unbounded_category_epoch_stream(
        &EpochStreamConfig {
            run_dir: stock_run.clone(),
            seed: 7,
            partition: CategoryPartition::InternalDev,
            domain: Some(CategoryDomainKind::Discourse),
            use_independent_renderer: false,
            max_items: Some(2),
            cartridge: StreamCartridge::Stock,
            max_anchor_replays_per_epoch: 4,
        },
        &mut stock_exec,
    )
    .unwrap();
    assert_eq!(stock_recs_1.len(), 1);
    assert_eq!(stock_recs_1[0].epoch_dir_name, "epoch_0000_stock000");

    let stock_recs_2 = run_unbounded_category_epoch_stream(
        &EpochStreamConfig {
            run_dir: stock_run.clone(),
            seed: 7,
            partition: CategoryPartition::InternalDev,
            domain: Some(CategoryDomainKind::Discourse),
            use_independent_renderer: false,
            max_items: Some(2),
            cartridge: StreamCartridge::Stock,
            max_anchor_replays_per_epoch: 4,
        },
        &mut stock_exec,
    )
    .unwrap();
    assert_eq!(stock_recs_2.len(), 1);
    assert_eq!(stock_recs_2[0].epoch_index, 1);
    assert_eq!(stock_recs_2[0].epoch_dir_name, "epoch_0001_stock000");

    let resumed_index: Vec<EpochTransitionRecord> =
        fs::read_to_string(stock_run.join("stream_index.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    assert_eq!(
        resumed_index.len(),
        2,
        "resuming on existing run_dir must append to stream_index.jsonl without truncating"
    );
    assert_eq!(resumed_index[0].epoch_index, 0);
    assert_eq!(resumed_index[1].epoch_index, 1);

    // 2. Watched cartridge hot-reload: verify post-replay `current` flip, CensoredOrUnscored
    //    tallies, and `failures.jsonl` token persistence:
    let watched_path = tmp.path().join("live_cartridge.json");
    let v0_bytes = br#"{"cartridge":"v0","lowered_plan_sha256":"plan0"}"#;
    fs::write(&watched_path, v0_bytes).unwrap();
    let watch_run = tmp.path().join("watch_run");
    let mut watch_exec = MockSwapExecutor {
        run_dir: watch_run.clone(),
        watch_path: Some(watched_path.clone()),
        mounted_epoch: 0,
        mounted_snapshots: Vec::new(),
        fail_eval_pair: None,
        fail_mount_on_call: None,
        seen_current_during_mount_or_replay: Vec::new(),
        fresh_seen: BTreeSet::new(),
    };
    let recs = run_unbounded_category_epoch_stream(
        &EpochStreamConfig {
            run_dir: watch_run.clone(),
            seed: 42,
            partition: CategoryPartition::InternalDev,
            domain: None,
            use_independent_renderer: true,
            max_items: Some(6),
            cartridge: StreamCartridge::Watch(watched_path.clone()),
            max_anchor_replays_per_epoch: 4,
        },
        &mut watch_exec,
    )
    .unwrap();

    // During Epoch 0 mount, `current` did not exist yet; during Epoch 1 mount & anchor replays,
    // `current` still pointed to Epoch 0 (never flipped prematurely before replay finished!).
    assert_eq!(watch_exec.seen_current_during_mount_or_replay[0], None);
    let ep0_rel = Path::new("epochs").join(&recs[0].epoch_dir_name);
    assert_eq!(
        watch_exec.seen_current_during_mount_or_replay[1],
        Some(ep0_rel.clone())
    );
    assert_eq!(
        watch_exec.seen_current_during_mount_or_replay[2],
        Some(ep0_rel.clone())
    );

    assert_eq!(recs.len(), 3);
    assert_eq!(recs[0].censored_or_unscored_count, 1);
    let ep0_manifest: EpochManifest = serde_json::from_slice(
        &fs::read(watch_run.join(&ep0_rel).join("epoch_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(ep0_manifest.censored_or_unscored_count, 1);

    let ep0_failures: Vec<StreamedTwinFailureRecord> =
        fs::read_to_string(watch_run.join(&ep0_rel).join("failures.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    // Epoch 0 evaluated pairs 0 (fail left), 1 (pass), 2 (CensoredOrUnscored -> NOT a binary failure!).
    assert_eq!(ep0_failures.len(), 1);
    assert_eq!(ep0_failures[0].pair_idx, 0);
    assert_eq!(ep0_failures[0].failed_side, "left");
    assert_eq!(ep0_failures[0].renderer_id, INDEPENDENT_AUTHOR_RENDERER_ID);
    assert_eq!(ep0_failures[0].prompt_token_ids, vec![10, 20, 0]);
    assert_eq!(ep0_failures[0].emitted_token_ids, vec![100, 151_645]);
    assert_eq!(ep0_failures[0].right_prompt_token_ids, vec![30, 40, 0]);

    let d1 = recs[1].anchor_delta.as_ref().unwrap();
    assert_eq!(d1.censored_or_unscored_count, 1);
    assert_eq!(d1.pass_to_fail_regressions, 0);

    // 3. Failed `hot_mount_cartridge` on resume leaves `<run_dir>/current` intact at Epoch 2:
    fs::write(&watched_path, br#"{"cartridge":"v_broken"}"#).unwrap();
    let mut fail_exec = MockSwapExecutor {
        run_dir: watch_run.clone(),
        watch_path: Some(watched_path),
        mounted_epoch: 0,
        mounted_snapshots: Vec::new(),
        fail_eval_pair: None,
        fail_mount_on_call: Some(0),
        seen_current_during_mount_or_replay: Vec::new(),
        fresh_seen: BTreeSet::new(),
    };
    assert!(run_unbounded_category_epoch_stream(
        &EpochStreamConfig {
            run_dir: watch_run.clone(),
            seed: 42,
            partition: CategoryPartition::InternalDev,
            domain: None,
            use_independent_renderer: true,
            max_items: Some(1),
            cartridge: StreamCartridge::Watch(fail_exec.watch_path.clone().unwrap()),
            max_anchor_replays_per_epoch: 4,
        },
        &mut fail_exec,
    )
    .is_err());
    assert_eq!(
        fs::read_link(watch_run.join("current")).unwrap(),
        Path::new("epochs").join(&recs[2].epoch_dir_name)
    );
}

#[test]
fn wsm_astra_a14_internal_fresh_enforces_independent_renderer_blocks_watch_resume_and_redacts_flares(
) {
    let tmp = tempfile::tempdir().unwrap();
    let watched = tmp.path().join("cart.json");
    fs::write(&watched, br#"{"cartridge":"v0"}"#).unwrap();

    // 1. Primary renderer reuse (`use_independent_renderer: false`) rejected on `InternalFresh`.
    let err_primary = EpochStreamDriver::new(EpochStreamConfig {
        run_dir: tmp.path().join("fresh_bad_renderer"),
        seed: 101,
        partition: CategoryPartition::InternalFresh,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(1),
        cartridge: StreamCartridge::Stock,
        max_anchor_replays_per_epoch: 16,
    })
    .err()
    .expect("InternalFresh with PrimaryCategoryRenderer must fail closed");
    assert!(
        err_primary
            .to_string()
            .contains("use_independent_renderer = true"),
        "got {err_primary}"
    );

    // 2. `--watch-cartridge` multi-epoch hot-reload rejected on `InternalFresh`.
    let err_watch = EpochStreamDriver::new(EpochStreamConfig {
        run_dir: tmp.path().join("fresh_bad_watch"),
        seed: 101,
        partition: CategoryPartition::InternalFresh,
        domain: None,
        use_independent_renderer: true,
        max_items: Some(1),
        cartridge: StreamCartridge::Watch(watched),
        max_anchor_replays_per_epoch: 16,
    })
    .err()
    .expect("InternalFresh with watch_cartridge must fail closed");
    assert!(
        err_watch.to_string().contains("watch-cartridge"),
        "got {err_watch}"
    );

    // 3. Single-epoch `InternalFresh` holdout stream stamps `evidence_tier = "frozen_holdout"`,
    //    sets `effective_max_anchor_replays = 0`, withholds raw prompt/token text from
    //    `failures.jsonl`, and blocks subsequent resume on the same `run_dir`.
    let fresh_dir = tmp.path().join("fresh_holdout_run");
    let fresh_cfg = EpochStreamConfig {
        run_dir: fresh_dir.clone(),
        seed: 202,
        partition: CategoryPartition::InternalFresh,
        domain: Some(CategoryDomainKind::Discourse),
        use_independent_renderer: true,
        max_items: Some(2),
        cartridge: StreamCartridge::Stock,
        max_anchor_replays_per_epoch: 16,
    };
    assert_eq!(fresh_cfg.effective_max_anchor_replays(), 0);
    assert_eq!(fresh_cfg.evidence_tier(), EVIDENCE_TIER_FROZEN_HOLDOUT);

    let mut exec = MockSwapExecutor {
        run_dir: fresh_dir.clone(),
        watch_path: None,
        mounted_epoch: 0,
        mounted_snapshots: Vec::new(),
        fail_eval_pair: None,
        fail_mount_on_call: None,
        seen_current_during_mount_or_replay: Vec::new(),
        fresh_seen: BTreeSet::new(),
    };
    let recs = run_unbounded_category_epoch_stream(&fresh_cfg, &mut exec).unwrap();
    assert_eq!(recs.len(), 1);
    assert!(recs[0].anchor_delta.is_none());

    let ep_dir = fresh_dir.join("epochs").join(&recs[0].epoch_dir_name);
    let manifest: EpochManifest =
        serde_json::from_slice(&fs::read(ep_dir.join("epoch_manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest.evidence_tier, EVIDENCE_TIER_FROZEN_HOLDOUT);
    assert_eq!(
        manifest.renderer_id.as_deref(),
        Some(INDEPENDENT_AUTHOR_RENDERER_ID)
    );

    let failures: Vec<StreamedTwinFailureRecord> =
        fs::read_to_string(ep_dir.join("failures.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
    assert_eq!(failures.len(), 1);
    let f0 = &failures[0];
    assert_eq!(f0.evidence_tier, EVIDENCE_TIER_FROZEN_HOLDOUT);
    assert!(f0.holdout_prompt_and_tokens_withheld);
    assert!(f0.user_prompt.is_empty());
    assert!(f0.left_user_prompt.is_empty());
    assert!(f0.right_user_prompt.is_empty());
    assert!(f0.prompt_token_ids.is_empty());
    assert!(f0.emitted_token_ids.is_empty());
    assert!(f0.left_prompt_token_ids.is_empty());
    assert!(f0.left_emitted_token_ids.is_empty());
    assert!(f0.right_prompt_token_ids.is_empty());
    assert!(f0.right_emitted_token_ids.is_empty());
    assert_eq!(f0.raw_stop_token_id, None);
    assert_eq!(f0.left_raw_stop_token_id, None);
    assert_eq!(f0.right_raw_stop_token_id, None);

    // Second evaluation/resume on an already-evaluated `InternalFresh` `run_dir` fails closed!
    let err_resume = run_unbounded_category_epoch_stream(&fresh_cfg, &mut exec)
        .expect_err("resuming InternalFresh holdout run_dir must fail closed");
    assert!(
        err_resume
            .to_string()
            .contains("forbids multi-epoch resume"),
        "got {err_resume}"
    );
}

#[test]
fn wsm_astra_c5_calibration_fit_primary_vs_internal_fresh_independent_renderer_4gram_bounds() {
    use portia_worlds_extra::category::PartitionOverlapReport;

    let primary = PrimaryCategoryRenderer;
    let independent = IndependentAuthorRenderer::new();
    let mut fit_prompts = Vec::new();
    let mut fit_ents = BTreeSet::new();
    let mut fresh_prompts = Vec::new();
    let mut fresh_ents = BTreeSet::new();

    for i in 0u64..24 {
        let fit_d = generate_discourse_twin_pair(
            LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Discourse,
                50_000 + i,
                i,
            ),
            DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
        );
        let mut lt = fit_d.left_tape.sub_tape(1);
        let mut rt = fit_d.right_tape.sub_tape(2);
        let dp = primary
            .render_fit_only_twin(&fit_d, &mut lt, &mut rt)
            .expect("CalibrationFit renders on PrimaryCategoryRenderer");
        fit_prompts.push(dp.left.user_prompt);
        fit_prompts.push(dp.right.user_prompt);
        if let CategoryWorldSpec::Discourse(l) = &fit_d.left {
            for e in l.referenced_entities() {
                fit_ents.insert(e.surface_ident);
            }
        }

        let fit_r = generate_reduction_twin_pair(
            LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Reduction,
                60_000 + i,
                i,
            ),
            ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
        );
        let mut rlt = fit_r.left_tape.sub_tape(3);
        let mut rrt = fit_r.right_tape.sub_tape(4);
        let rp = primary
            .render_fit_only_twin(&fit_r, &mut rlt, &mut rrt)
            .expect("CalibrationFit reduction renders on PrimaryCategoryRenderer");
        fit_prompts.push(rp.left.user_prompt);
        fit_prompts.push(rp.right.user_prompt);
        if let CategoryWorldSpec::Reduction(l) = &fit_r.left {
            for e in l.referenced_entities() {
                fit_ents.insert(e.surface_ident);
            }
        }

        let fresh_d = generate_discourse_twin_pair(
            LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Discourse,
                50_000 + i,
                i,
            ),
            DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
        );
        let mut flt = fresh_d.left_tape.sub_tape(1);
        let mut frt = fresh_d.right_tape.sub_tape(2);
        let fdp = independent.render_twin(&fresh_d, &mut flt, &mut frt);
        fresh_prompts.push(fdp.left.user_prompt);
        fresh_prompts.push(fdp.right.user_prompt);
        if let CategoryWorldSpec::Discourse(l) = &fresh_d.left {
            for e in l.referenced_entities() {
                fresh_ents.insert(e.surface_ident);
            }
        }

        let fresh_r = generate_reduction_twin_pair(
            LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                60_000 + i,
                i,
            ),
            ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
        );
        let mut frlt = fresh_r.left_tape.sub_tape(3);
        let mut frrt = fresh_r.right_tape.sub_tape(4);
        let frp = independent.render_twin(&fresh_r, &mut frlt, &mut frrt);
        fresh_prompts.push(frp.left.user_prompt);
        fresh_prompts.push(frp.right.user_prompt);
        if let CategoryWorldSpec::Reduction(l) = &fresh_r.left {
            for e in l.referenced_entities() {
                fresh_ents.insert(e.surface_ident);
            }
        }
    }

    let report = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(report.exact_prompt_collisions, 0);
    assert!(report.shared_entity_idents.is_empty());
    assert!(report.left_4grams_total >= 400 && report.right_4grams_total >= 400);
    assert!(
            report.min_side_4gram_overlap_rate() <= 0.01 && report.shared_4gram_jaccard() <= 0.005,
            "CalibrationFit (PrimaryCategoryRenderer) vs InternalFresh (IndependentAuthorRenderer) exceeded 4-gram overlap bound: {report:?}"
        );
}

fn resume_fixture(dir: &tempfile::TempDir) -> (EpochStreamConfig, MockSwapExecutor) {
    let cfg = EpochStreamConfig {
        run_dir: dir.path().into(),
        seed: 17,
        partition: CategoryPartition::InternalDev,
        domain: Some(CategoryDomainKind::Reduction),
        use_independent_renderer: false,
        max_items: Some(2),
        cartridge: StreamCartridge::Stock,
        max_anchor_replays_per_epoch: 2,
    };
    let exec = MockSwapExecutor {
        run_dir: cfg.run_dir.clone(),
        watch_path: None,
        mounted_epoch: 0,
        mounted_snapshots: vec![],
        fail_eval_pair: None,
        fail_mount_on_call: None,
        seen_current_during_mount_or_replay: vec![],
        fresh_seen: BTreeSet::new(),
    };
    (cfg, exec)
}

#[test]
fn quantitative_fresh_publishes_one_verified_stock_or_pinned_epoch() -> Result<()> {
    for pinned in [false, true] {
        let dir = tempfile::tempdir()?;
        let (mut cfg, mut worker) = resume_fixture(&dir);
        cfg.partition = CategoryPartition::InternalFresh;
        cfg.use_independent_renderer = false;
        let bytes = br#"{"lowered_plan_sha256":"fixture"}"#;
        let digest = hex::encode(Sha256::digest(bytes));
        if pinned {
            let path = dir.path().join("candidate.json");
            fs::write(&path, bytes)?;
            cfg.cartridge = StreamCartridge::Pinned(path.clone());
            let mut stale = EpochStreamDriver::new_with_source(cfg.clone(), WsmWorldSource::Quantitative, MagnitudeProfile::Standard)?;
            assert!(stale.run(&mut worker).unwrap_err().to_string().contains("pinned epoch digest"));
            assert!(!dir.path().join("current").exists());
            worker.mounted_snapshots.push((path, digest.clone()));
        }
        let open = || EpochStreamDriver::new_with_source(cfg.clone(), WsmWorldSource::Quantitative, MagnitudeProfile::Standard);
        let mut driver = open()?;
        assert_eq!(driver.run(&mut worker)?.len(), 1);
        let epoch = dir.path().join("current");
        let receipt: EpochManifest = serde_json::from_slice(&fs::read(epoch.join("epoch_manifest.json"))?)?;
        assert_eq!(receipt.renderer_id.as_deref(), Some(QUANTITATIVE_RENDERER_ID));
        assert_eq!(receipt.evidence_tier, EVIDENCE_TIER_FROZEN_HOLDOUT);
        assert_eq!(receipt.quantitative_domains.as_ref(), Some(QuantitativeDomain::inventory(cfg.partition)));
        assert_eq!(receipt.cartridge_sha256, pinned.then_some(digest));
        assert_eq!(worker.mounted_snapshots.len(), usize::from(pinned));
        if pinned { assert_eq!(fs::read(epoch.join("cartridge_snapshot.json"))?, bytes); }
        assert!(driver.run(&mut worker).is_err());
        assert!(open().is_err());
        for line in fs::read_to_string(epoch.join("failures.jsonl"))?.lines() {
            let row: StreamedTwinFailureRecord = serde_json::from_str(line)?;
            assert!(row.holdout_prompt_and_tokens_withheld);
            assert!(row.left_user_prompt.is_empty() && row.right_user_prompt.is_empty());
        }
    }
    Ok(())
}

#[test]
fn resume_uses_only_committed_rows_and_fails_closed_at_corrupt_coordinates() {
    let dir = tempfile::tempdir().unwrap();
    let (cfg, mut exec) = resume_fixture(&dir);
    run_unbounded_category_epoch_stream(&cfg, &mut exec).unwrap();
    let epochs = dir.path().join("epochs");
    let orphan = epochs.join("epoch_0008_stock000");
    fs::create_dir(&orphan).unwrap();
    fs::write(orphan.join("results.jsonl"), "uncommitted").unwrap();
    let scan = || EpochStreamDriver::new(cfg.clone());
    let recovered = scan().unwrap();
    assert_eq!(recovered.next_epoch_index, 9);
    assert_eq!(recovered.resume_parent_epoch_index, Some(0));
    assert_eq!(recovered.start_pair_idx, 2);
    assert_eq!(recovered.resume_parent_anchors.len(), 2);
    scan().unwrap().run(&mut exec).unwrap();
    let committed = dir.path().join("current");
    for name in ["results.jsonl", "anchor_replay.jsonl"] {
        let path = committed.join(name);
        let original = fs::read(&path).unwrap();
        let first = original.split(|byte| *byte == b'\n').next().unwrap();
        assert!(!first.is_empty());
        for invalid in [b"{".as_slice(), &[0xff], br#"[7,"both_correct"]"#] {
            fs::write(&path, [first, b"\n", invalid, b"\n", first].concat()).unwrap();
            let err = format!("{:#}", scan().err().unwrap());
            assert!(err.contains(&format!("{name}: line 2")), "{err}");
        }
        fs::remove_file(&path).unwrap();
        assert!(scan().err().unwrap().to_string().contains(name));
        fs::write(path, original).unwrap();
    }
}

#[test]
fn category_resume_requires_the_original_domain_selection() {
    for domain in [
        None,
        Some(CategoryDomainKind::Reduction),
        Some(CategoryDomainKind::Discourse),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (mut config, mut exec) = resume_fixture(&dir);
        config.domain = domain;
        run_unbounded_category_epoch_stream(&config, &mut exec).unwrap();
        EpochStreamDriver::new(config.clone()).unwrap();
        for changed in [
            None,
            Some(CategoryDomainKind::Reduction),
            Some(CategoryDomainKind::Discourse),
        ] {
            if changed != domain {
                let err = EpochStreamDriver::new(EpochStreamConfig {
                    domain: changed,
                    ..config.clone()
                })
                .err()
                .unwrap();
                assert!(err.to_string().contains("domain_selection"), "{err}");
            }
        }
        let path = dir.path().join("current/epoch_manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest
            .as_object_mut()
            .unwrap()
            .remove("domain_selection")
            .unwrap();
        fs::write(path, manifest.to_string()).unwrap();
        assert!(EpochStreamDriver::new(config)
            .err()
            .unwrap()
            .to_string()
            .contains("domain_selection"));
    }
}

#[test]
fn resume_rejects_misfiled_and_duplicate_committed_manifests() {
    let dir = tempfile::tempdir().unwrap();
    let (config, mut exec) = resume_fixture(&dir);
    run_unbounded_category_epoch_stream(&config, &mut exec).unwrap();
    let scan_error = || {
        EpochStreamDriver::new(config.clone())
            .err()
            .unwrap()
            .to_string()
    };
    let path = dir.path().join("current/epoch_manifest.json");
    let original = fs::read(&path).unwrap();
    for (key, value) in [
        ("epoch_index", serde_json::json!(1)),
        ("epoch_dir_name", serde_json::json!("epoch_0000_other")),
    ] {
        let mut manifest: serde_json::Value = serde_json::from_slice(&original).unwrap();
        manifest[key] = value;
        fs::write(&path, manifest.to_string()).unwrap();
        let err = scan_error();
        assert!(
            err.contains(key) && err.contains("epoch_manifest.json"),
            "{err}"
        );
    }
    fs::write(&path, &original).unwrap();
    let duplicate = dir.path().join("epochs/epoch_0000_other");
    fs::create_dir(&duplicate).unwrap();
    let mut copy: EpochManifest = serde_json::from_slice(&original).unwrap();
    copy.epoch_dir_name = "epoch_0000_other".into();
    fs::write(
        duplicate.join("epoch_manifest.json"),
        serde_json::to_vec(&copy).unwrap(),
    )
    .unwrap();
    assert!(scan_error().contains("duplicate committed epoch index 0"));
}

#[test]
fn exhausted_cursors_fail_before_publishing_an_epoch() {
    let dir = tempfile::tempdir().unwrap();
    let (config, mut exec) = resume_fixture(&dir);
    let mut driver = EpochStreamDriver::new(config).unwrap();
    driver.start_pair_idx = usize::MAX - 1;
    assert!(driver
        .run(&mut exec)
        .unwrap_err()
        .to_string()
        .contains("pair index exhausted"));
    driver.start_pair_idx = 0;
    driver.next_epoch_index = usize::MAX;
    assert!(driver
        .run(&mut exec)
        .unwrap_err()
        .to_string()
        .contains("epoch index exhausted"));
    assert_eq!(fs::read_dir(dir.path().join("epochs")).unwrap().count(), 0);
}

#[test]
fn cache_distinguishes_renderers_at_the_same_pair_index() {
    let dir = tempfile::tempdir().unwrap();
    let (mut config, _) = resume_fixture(&dir);
    let mut cache = TwinPairStreamCache::new();
    let source = WsmWorldSource::Category;
    let band = MagnitudeProfile::Mixed;
    let first = cache
        .get_or_generate_with_source(&config, source, band, 0).unwrap()
        .rendered
        .clone();
    config.use_independent_renderer = true;
    let second = &cache
        .get_or_generate_with_source(&config, source, band, 0).unwrap()
        .rendered;
    assert_ne!(first.left.user_prompt, second.left.user_prompt);
    assert_eq!(
        *second,
        generate_stream_twin_pair_with_source(&config, source, band, 0).unwrap().rendered
    );
    config.use_independent_renderer = false;
    assert_eq!(
        first,
        cache
            .get_or_generate_with_source(&config, source, band, 0).unwrap()
            .rendered
    );
    assert_eq!(cache.generated_pair_count(), 2);
}

#[test]
fn partial_epoch_requires_a_rescan_and_never_truncates_synced_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (config, mut exec) = resume_fixture(&dir);
    let mut driver = EpochStreamDriver::new(config.clone()).unwrap();
    let mut stale = EpochStreamDriver::new(config.clone()).unwrap();
    exec.fail_eval_pair = Some(1);
    assert!(driver
        .run(&mut exec)
        .unwrap_err()
        .to_string()
        .contains("failed evaluation"));
    let results = fs::canonicalize(dir.path().join("current/results.jsonl")).unwrap();
    let original = fs::read_to_string(&results).unwrap();
    assert_eq!(original.lines().count(), 1);
    for existing in [&mut driver, &mut stale] {
        assert!(existing
            .run(&mut exec)
            .unwrap_err()
            .to_string()
            .contains("rescan"));
        assert_eq!(fs::read_to_string(&results).unwrap(), original);
    }
    exec.fail_eval_pair = None;
    let mut resumed = EpochStreamDriver::new(config).unwrap();
    assert_eq!(resumed.start_pair_idx, 1);
    resumed.run(&mut exec).unwrap();
    assert_eq!(fs::read_to_string(results).unwrap(), original);
}

#[test]
fn resume_rejects_incomplete_records_and_fabricated_parent_references() {
    let dir = tempfile::tempdir().unwrap();
    let (config, mut exec) = resume_fixture(&dir);
    let mut driver = EpochStreamDriver::new(config.clone()).unwrap();
    driver.run(&mut exec).unwrap();
    let current = dir.path().join("current");
    let check_row = |name, line, extra: serde_json::Value| {
        let path = current.join(name);
        let original = fs::read(&path).unwrap();
        writeln!(
            OpenOptions::new().append(true).open(&path).unwrap(),
            "{extra}"
        )
        .unwrap();
        let error = format!(
            "{:#}",
            EpochStreamDriver::new(config.clone()).err().unwrap()
        );
        assert!(error.contains(&format!("{name}: line {line}")), "{error}");
        fs::write(&path, original).unwrap();
        error
    };
    assert!(check_row(
        "results.jsonl",
        3,
        serde_json::json!({"pair_idx":2, "outcome_class":"both_correct"})
    )
    .contains("missing field"));
    assert!(check_row(
        "anchor_replay.jsonl",
        1,
        serde_json::json!({"pair_idx":2, "new_outcome":"both_correct"})
    )
    .contains("missing field"));
    driver.run(&mut exec).unwrap();
    let rows = fs::read_to_string(current.join("anchor_replay.jsonl")).unwrap();
    let first: serde_json::Value = serde_json::from_str(rows.lines().next().unwrap()).unwrap();
    for (field, value, why) in [
        ("seed", 987, "seed"),
        ("epoch_index", 9, "epoch"),
        ("parent_epoch_index", 2, "parent"),
        ("pair_idx", 2, "no matching parent evaluation"),
    ] {
        let mut record = first.clone();
        record[field] = value.into();
        assert!(check_row("anchor_replay.jsonl", rows.lines().count() + 1, record).contains(why));
    }
}


#[test]
fn resumed_epochs_verify_the_stored_tier_and_cartridge_bytes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (mut cfg, mut worker) = resume_fixture(&dir);
    let file = dir.path().join("watched.json");
    fs::write(&file, "{}")?;
    cfg.cartridge = StreamCartridge::Watch(file);
    EpochStreamDriver::new(cfg.clone())?.run(&mut worker)?;
    let epoch = dir.path().join("current");
    let manifest = epoch.join("epoch_manifest.json");
    let original = fs::read(&manifest)?;
    let mut forged: EpochManifest = serde_json::from_slice(&original)?;
    forged.evidence_tier = EVIDENCE_TIER_FROZEN_HOLDOUT.into();
    fs::write(&manifest, serde_json::to_vec(&forged)?)?;
    assert!(EpochStreamDriver::new(cfg.clone()).err().unwrap().to_string().contains("evidence tier"));
    fs::write(manifest, original)?;
    fs::write(epoch.join("cartridge_snapshot.json"), "{ }")?;
    assert!(EpochStreamDriver::new(cfg).err().unwrap().to_string().contains("snapshot digest"));
    Ok(())
}
