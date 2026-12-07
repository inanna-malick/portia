//! CPU Mathematical & `bf16` Bisimulation Proof Suite for:
//! - Zero Mouth-Scripting (`Im(Effector) \subset ker(W_U_top)` on BOTH legs + `BoundedSocSlack`),
//! - `SilentCarrierBallast` (`600`-step `bf16` `Qwen3_5RMSNormGated` recurrence + `proptest`),
//! - `DiagonalSynapse` `(Space x Time)` IR, `NoPeTag16` `65,536`-state codec, & re-connected organs.


use half::bf16;
use portia_core::{
    CartridgeBank, ComputeDtype, LayerAttentionKind, LayerIndex, Mode, MountPolicy,
    PrefillSegmentKind, QueryLayout, RmsNormWeightConvention,
};
use portia_compiler::{
    cartridge_compile::{
        category_v2::{
            physical::staged::registered_leaf, realize_native_category, realize_native_groups,
            CategoryCompileOptions, CategorySlotObligationSpec, CategoryV2CompileInputSpec,
            PlanInput,
        },
        TargetReadoutPolicy,
        gpu_fit::{
            prepare_fit_with_native, EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence,
            FitProgram, FitSource,
        },
    },
    discovery::{
        epistemic::stance::{
            ContrastiveStanceCapture, StanceDomain, StancePair,
        },
        gqa_bus::{nope16::NoPe16Codebook, GqaPointerLayer},
        sibling_cov::SiblingObservationSplit,
        DownstreamSwigluBlock,
    },
    ir::{
        gqa::{GqaWindow, PointerActuation},
        lowered_plan::{
            bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
            LoweredCircuitPlan, PlanTopologyWitness, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        },
        organ::{DeltaNetActuation, DeltaNetWindow},
        regalloc::allocate_neural_registers,
        gqa::NonEmptyHeads,
        synapse::{
            BallastSlotPlan, DiagonalSynapse, LoweredSynapsePlan, NoPeTag16, PkFkRole4b,
            SqlColType4b, SynapseLoweringInput, SynapsePhaseCoord, SynapseTransport,
        },
        HostSpan, Locus, Organ,
    },
    lowering::{
        realize_native_stage_groups, CaptureRegistry, LocusCapture, ModelGeometryTables,
    },
    numerics::{
        activation_sidecar::write_f64_row_matrices_sidecar,
        dot_f64, l2_norm,
        sod::ChordalAngleRad,
        subspace::OrthonormalSubspace,
        StateMatrix,
    },
    wire::fitting::CompilationMode,
    solvers::{
        conic::scale::build_continuation_preserve_gate,
        NullspacePolicy, V2SolverConfig,
        deltanet::{
            ballast_ram::{
                mixed_query_bf16, normalize_silu_key_bf16, slot_pre_silu_key, BallastDataSlot,
                BallastWriteKind, Bf16BallastRecurrence, SilentCarrierBallast,
                BALLAST_CARRIER_DIM, BALLAST_HEAD_DIM, BALLAST_PAYLOAD_DIM,
            },
            layer::{DeltaNetGateLayer, RetentionSchedule},
        },
        mlp::headwind::{HeadwindEvidence, HeadwindWorldRow},
    },
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

fn canonical_basis_subspace(name: &'static str, d: usize, cols: std::ops::Range<usize>) -> OrthonormalSubspace {
    let rows: Vec<Vec<f64>> = cols
        .map(|c| {
            let mut r = vec![0.0; d];
            r[c] = 1.0;
            r
        })
        .collect();
    let r_len = rows.len();
    let m = StateMatrix::from_rows(name, &rows).unwrap();
    OrthonormalSubspace::from_row_space_svd(name, &m, 1e-9, r_len)
        .unwrap()
        .with_all_priority()
}

fn frobenius_wu_leak(w_u_top: &OrthonormalSubspace, w_down_rows_by_slot: &[Vec<f32>]) -> f64 {
    let d = w_down_rows_by_slot.len();
    assert_eq!(d, w_u_top.hidden_dim());
    let n_slots = w_down_rows_by_slot.first().map_or(0, Vec::len);
    let mut sum_sq = 0.0_f64;
    for s in 0..n_slots {
        let col: Vec<f64> = (0..d).map(|r| f64::from(w_down_rows_by_slot[r][s])).collect();
        let leak = w_u_top.leakage_norm(&col);
        sum_sq += leak * leak;
    }
    sum_sq.sqrt()
}

// ── ZERO MOUTH-SCRIPTING ON BOTH LEGS + BOUNDED SOC SLACK ────────────────────

#[test]
fn damp_headwind_projects_both_legs_into_ker_wu_top() {
    let d = 64usize;
    let w_u_top = canonical_basis_subspace("wu_top_16", d, 0..16);

    // 3-slot native MLP:
    // - slot 0 writes directly into lexical `W_U_top` (`coord 0`) with huge amplitude `8.0`,
    // - slots 1 & 2 write into internal cognitive `"Wait"`-rehash posture (`coords 20, 21` in `ker(W_U_top)`),
    //   and also fire moderately on `bg_rows` (`coord 17 > 0`) so `max_background_l2 > epsilon_bg`
    //   triggers a banked 2-slot `Conditional` brake (`Leg 2`)!
    let mut g_rows = vec![vec![0.0_f64; d]; 3];
    let mut u_rows = vec![vec![0.0_f64; d]; 3];
    let mut d_rows = vec![vec![0.0_f64; d]; 3];
    // Slot 0 (lexical W_U_top):
    g_rows[0][16] = 4.0;
    u_rows[0][16] = 2.0;
    d_rows[0][0] = 8.0;
    // Slot 1 (internal posture coord 20; realistic sub-unit native output so 1 BF16 ULP <= 2^-8 < 0.01):
    g_rows[1][17] = 1.5;
    u_rows[1][17] = 0.6;
    d_rows[1][20] = 0.4;
    // Slot 2 (internal posture coord 21):
    g_rows[2][18] = 1.4;
    u_rows[2][18] = 0.5;
    d_rows[2][21] = 0.35;

    let native = DownstreamSwigluBlock::try_new(
        2,
        vec![1.0; d],
        StateMatrix::from_rows("wg", &g_rows).unwrap(),
        StateMatrix::from_rows("wu", &u_rows).unwrap(),
        StateMatrix::from_rows("wd", &d_rows).unwrap(),
    )
    .unwrap();

    // Raw `wrong_minus_right` is dominated by lexical `coord 0`, with internal posture on `20, 21`:
    let mut wrong_minus_right = vec![0.0_f64; d];
    wrong_minus_right[0] = 10.0;
    wrong_minus_right[20] = 2.0;
    wrong_minus_right[21] = 1.5;

    let make_row = |c16: f64, c17: f64, c18: f64, sep_idx: usize, sep_val: f64| {
        let mut r = vec![0.0; d];
        r[16] = c16;
        r[17] = c17;
        r[18] = c18;
        r[sep_idx] = sep_val;
        r
    };
    let failed_rows = vec![
        make_row(2.0, 2.2, 2.0, 31, 8.0),
        make_row(2.1, 2.0, 2.1, 31, 8.1),
        make_row(1.9, 2.3, 1.9, 31, 7.9),
        make_row(2.2, 2.1, 2.2, 31, 8.2),
    ];
    let passed_rows = vec![
        make_row(0.1, 0.1, 0.1, 29, 8.0),
        make_row(0.1, 0.2, 0.1, 29, 8.2),
        make_row(0.2, 0.0, 0.2, 29, 7.9),
        make_row(0.1, 0.1, 0.1, 29, 8.1),
    ];
    // Background rows fire slots 1 & 2 (`c17, c18 = 1.4`) so native replacement would disturb bg
    // (`> epsilon_bg = 0.01`), forcing a banked 2-slot `Conditional` brake separated on orthogonal `[29, 30, 31]`:
    let bg_rows = vec![
        make_row(1.4, 1.4, 1.4, 30, 8.0),
        make_row(1.3, 1.5, 1.3, 30, 8.2),
        make_row(1.5, 1.3, 1.5, 30, 7.9),
        make_row(1.4, 1.4, 1.4, 30, 8.1),
    ];

    let wmr_sha = HeadwindWorldRow::digest(&wrong_minus_right);
    let hw_ev = HeadwindEvidence {
        wrong_minus_right_sha256: wmr_sha,
        fit_failed: failed_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("fit-twin-{i}"), r))
            .collect(),
        fit_passed: passed_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("fit-twin-{i}"), r))
            .collect(),
        fit_background: bg_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("fit-bg-{i}"), r))
            .collect(),
        guard_failed: failed_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("guard-twin-{i}"), r))
            .collect(),
        guard_passed: passed_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("guard-twin-{i}"), r))
            .collect(),
        guard_background: bg_rows
            .iter()
            .enumerate()
            .map(|(i, r)| HeadwindWorldRow::measure(format!("guard-bg-{i}"), r))
            .collect(),
    };
    let capture = hw_ev
        .bind_rows(
            StateMatrix::from_rows("gf", &failed_rows).unwrap(),
            StateMatrix::from_rows("gp", &passed_rows).unwrap(),
            StateMatrix::from_rows("gb", &bg_rows).unwrap(),
        )
        .unwrap();

    let run_with_wu = |wu: Option<OrthonormalSubspace>| {
        let fail_locus = Locus::new();
        let pass_locus = Locus::new();
        let circuit = fail_locus
            .drives(Organ::DampHeadwind {
                layer: LayerIndex::new(2),
                passed_twin: pass_locus,
                wrong_minus_right: wrong_minus_right.clone(),
                max_channels: 2,
                epsilon_bg: 0.01,
            })
            .named("wait_rehash_clutch")
            .mounted_on(HostSpan::dynamic_bank(CartridgeBank::ThinkingStance));
        let allocation = allocate_neural_registers(&circuit, 4).unwrap();
        let mut registry = CaptureRegistry::new();
        let solver_cfg = V2SolverConfig::for_mount_policy(
            MountPolicy::DynamicBank(CartridgeBank::ThinkingStance),
            d,
            failed_rows.len(),
            bg_rows.len(),
        );
        assert_eq!(
            solver_cfg.nullspace_policy,
            NullspacePolicy::BoundedSocSlack {
                max_l2_leak: portia_compiler::solvers::conic::scale::nullspace_slack_budget(d, 0.25)
            }
        );
        let fail_mat = StateMatrix::from_rows("fail_on", &failed_rows).unwrap();
        let pass_mat = StateMatrix::from_rows("pass_on", &passed_rows).unwrap();
        let bg_mat = StateMatrix::from_rows("bg_off", &bg_rows).unwrap();
        let res_rows: Vec<Vec<f64>> = (0..failed_rows.len())
            .map(|_| {
                let mut r = vec![0.0; d];
                r[32] = 20.0;
                r
            })
            .collect();
        let res_mat = StateMatrix::from_rows("pos_res", &res_rows).unwrap();
        let mut fail_cap = LocusCapture::new(
            LayerIndex::new(2),
            fail_mat.clone(),
            res_mat,
            bg_mat.clone(),
            solver_cfg.clone(),
        );
        fail_cap.q_preserve_gate = build_continuation_preserve_gate(
            &StateMatrix::from_rows("f", &failed_rows).unwrap(),
            &bg_mat,
            4,
        )
        .unwrap();
        registry.bind_locus(fail_locus, fail_cap);
        registry.bind_locus(
            pass_locus,
            LocusCapture::new(LayerIndex::new(2), pass_mat.clone(), pass_mat, bg_mat, solver_cfg),
        );
        registry.bind_headwind(fail_locus.into(), LayerIndex::new(2), capture.clone());

        let mut geom = ModelGeometryTables {
            model_id: "Qwen/Qwen3.5-0.8B".into(),
            base_intermediate_size: 3,
            widened_slot_capacity: 4,
            w_u_top_basis: wu,
            ..Default::default()
        };
        geom.downstream_mlps.insert(2, native.clone());
        let group_ids: BTreeSet<usize> = (0..allocation.coalesced_groups.len()).collect();
        let scopes = vec![(&group_ids, &registry)];
        realize_native_stage_groups(&allocation, &scopes, &geom).unwrap()
    };

    // Without `w_u_top`, channel attribution greedily picks lexical slot 0;
    // WITH `w_u_top` (Leg 1), `wrong_minus_right` is projected into `ker(W_U_top)` first so ONLY
    // internal posture channels `[1, 2]` are selected!
    let unprojected = run_with_wu(None);
    let unproj_channels = &unprojected
        .manifest
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .headwind_audits[0]
        .channels;
    assert!(unproj_channels.contains(&0));

    let projected = run_with_wu(Some(w_u_top.clone()));
    let proj_channels = &projected
        .manifest
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .headwind_audits[0]
        .channels;
    assert_eq!(
        proj_channels,
        &vec![1, 2],
        "Leg 1 must select internal posture channels [1, 2] in ker(W_U_top), never lexical channel 0"
    );

    // Leg 2: Banked `2`-slot `SO(d)` conditional brake in `manifest.banks[ThinkingStance]`
    // must achieve `||W_U_top^T \Delta w_down||_F <= 1e-6`!
    let entries = &projected.manifest.banks[&portia_core::WireBankKey(CartridgeBank::ThinkingStance)]
        [&LayerIndex::new(2)];
    assert_eq!(entries.len(), 1);
    let leak_f = frobenius_wu_leak(&w_u_top, &entries[0].w_down);
    assert!(
        leak_f <= 1e-6,
        "banked DampHeadwind ||W_U_top^T Δw_down||_F = {leak_f:.3e} exceeded 1e-6"
    );

    // Also verify `build_continuation_preserve_gate` extracts non-empty within-continuation
    // variance orthogonal to `(on_cursor, mu_off, z_inv)` when given a `>= 8`-row cloud:
    let cloud_off: Vec<Vec<f64>> = (0..16usize)
        .map(|k| {
            let mut r = make_row(1.4, 1.4, 1.4, 30, 8.0);
            r[40] = if k % 2 == 0 { 3.0 } else { -3.0 };
            r[41] = ((k as f64) - 7.5) * 0.4;
            r
        })
        .collect();
    let q_pres = build_continuation_preserve_gate(
        &StateMatrix::from_rows("on_c", &failed_rows).unwrap(),
        &StateMatrix::from_rows("off_c", &cloud_off).unwrap(),
        4,
    )
    .unwrap()
    .expect("16-row continuation cloud must yield non-empty Q_preserve");
    assert!(q_pres.rank() >= 1);
}

#[test]
fn contrastive_stance_realizes_2slot_sod_rotation_with_zero_wu_leak() -> anyhow::Result<()> {
    use portia_arch::{
        model_identity::compute_snapshot_compatibility_key,
        wire::deployment::InstalledSubstrate,
    };
    use portia_compiler::ir::lowered_plan::StaticPlacementMode;
    use portia_core::{
        domain::epistemic::{
            BoundaryGrade, CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading,
            Identifiability, Resolvability, Visibility,
        },
        relay::protocol::LayerHookPoint,
        CapturedLayerState,
    };
    use safetensors::{
        tensor::{serialize_to_file, TensorView},
        Dtype,
    };

    struct DummyEv;
    impl EpistemicEvidence for DummyEv {
        fn epistemic_reading(&self) -> EpistemicReading {
            EpistemicReading {
                coords: EpistemicCoords {
                    visibility: Visibility::EvidenceObserved,
                    identifiability: Identifiability::PointSettled,
                    resolvability: Resolvability::ToolReachable,
                },
                habits: BTreeSet::from([CognitiveHabit::IsolateDistractors]),
            }
        }
    }

    let d = 64usize;
    let wu_cols = 8usize; // Multi-layer checkpoint `d/8 == 8` top `lm_head` singular subspace on coords `0..8`
    let w_u_top = canonical_basis_subspace("wu_top_8", d, 0..wu_cols);

    let tmp = tempfile::tempdir()?;
    let ckpt = tmp.path().join("ckpt");
    std::fs::create_dir_all(&ckpt)?;
    std::fs::write(
        ckpt.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 16,
            "tie_word_embeddings": false
        }))?,
    )?;
    std::fs::write(
        ckpt.join("tokenizer.json"),
        br#"{"version":"1.0","model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"[UNK]":0}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#,
    )?;

    // Build `lm_head.weight` (`16 x 64` BF16) whose non-zero singular vectors span `coords 0..8`!
    let mut lm_bytes = Vec::with_capacity(16 * d * 2);
    for v_idx in 0..16usize {
        for c in 0..d {
            let val = if c == (v_idx % wu_cols) {
                (16.0 - (c as f32)) * if v_idx < wu_cols { 1.0 } else { 0.5 }
            } else {
                0.0
            };
            lm_bytes.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
    }
    let norm_bytes: Vec<u8> = (0..d)
        .flat_map(|_| bf16::from_f32(1.0).to_le_bytes())
        .collect();
    let embed_bytes = vec![0u8; 16 * d * 2];
    serialize_to_file(
        [
            ("model.embed_tokens.weight", TensorView::new(Dtype::BF16, vec![16, d], &embed_bytes)?),
            ("lm_head.weight", TensorView::new(Dtype::BF16, vec![16, d], &lm_bytes)?),
            ("model.norm.weight", TensorView::new(Dtype::BF16, vec![d], &norm_bytes)?),
        ],
        None,
        &ckpt.join("model.safetensors"),
    )?;

    let installed = InstalledSubstrate::read(&ckpt)?;
    let family = "Qwen/Qwen3-0.6B-Base";
    let topology = PlanTopologyWitness {
        compatibility: compute_snapshot_compatibility_key(&ckpt, Some(family), ComputeDtype::Bfloat16, None)?,
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        query_layout: QueryLayout::Plain,
        layer_attention_kinds: vec![LayerAttentionKind::FullGqa; 4],
        tie_word_embeddings: false,
        passthrough_rotary_dim: 0,
    };

    // Build a ContrastiveStanceCapture at Layer 2 where `clear - raw` mixes BOTH lexical `coords 0..4`
    // AND internal stance `coords 24..26`!
    let habit = CognitiveHabit::IsolateDistractors;
    let mut capture = ContrastiveStanceCapture {
        habit,
        checkpoint_revision: "rev-wu".into(),
        layer_idx: 2,
        hook_point: LayerHookPoint::PreMlpNormalized,
        within_domain_ridge: 0.1,
        guard_population: BTreeMap::new(),
        pairs: Vec::new(),
    };
    let mut gates = Vec::new();
    let mut raw_res = Vec::new();
    let mut clear_res = Vec::new();
    for domain in [StanceDomain::Math, StanceDomain::Sql] {
        for (i, x) in [-10.0, 10.0, 6.0, 0.0].into_iter().enumerate() {
            let split = if i < 2 {
                SiblingObservationSplit::CalibrationFit
            } else {
                capture
                    .guard_population
                    .entry(domain)
                    .or_default()
                    .insert(format!("{domain:?}-{i}"));
                SiblingObservationSplit::DevGuard
            };
            let pass_both = i == 3;
            let prompt = format!("{domain:?}-task-{i}");
            let (pair, a, b) = StancePair::measure(
                domain,
                format!("{domain:?}-{i}"),
                split,
                habit,
                &prompt,
                "scaffold",
                |arm| {
                    let mut h = vec![0.0; d];
                    if pass_both {
                        h[32] = 18.0;
                        Ok((
                            BoundaryGrade::Pass(DummyEv),
                            CapturedLayerState {
                                pre_mlp: h.clone(),
                                residual: Some(h),
                            },
                        ))
                    } else {
                        h[16] = 20.0;
                        h[17] = x;
                        if arm == prompt {
                            Ok((
                                BoundaryGrade::Fail(DummyEv),
                                CapturedLayerState {
                                    pre_mlp: h.clone(),
                                    residual: Some(h),
                                },
                            ))
                        } else {
                            // Deliberate lexical contamination on `coords 0, 1` (`W_U_top`) + clean stance `24, 25`:
                            h[0] += 6.0;
                            h[1] -= 4.0;
                            h[24] += 5.0;
                            h[25] += 3.0;
                            Ok((
                                BoundaryGrade::Pass(DummyEv),
                                CapturedLayerState {
                                    pre_mlp: h.clone(),
                                    residual: Some(h),
                                },
                            ))
                        }
                    }
                },
            )?
            .unwrap();
            capture.pairs.push(pair);
            gates.push(a.pre_mlp);
            raw_res.push(a.residual.unwrap());
            clear_res.push(b.residual.unwrap());
        }
    }

    let mut matrices: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    let [k_gate, k_raw, k_clear] = capture.tensor_keys();
    let fitted_dir = {
        let mut tmp_m = BTreeMap::new();
        tmp_m.insert(k_gate.clone(), gates.clone());
        tmp_m.insert(k_raw.clone(), raw_res.clone());
        tmp_m.insert(k_clear.clone(), clear_res.clone());
        capture.fit(&tmp_m, "rev-wu", 2)?.direction
    };
    matrices.insert(k_gate, gates);
    matrices.insert(k_raw, raw_res);
    matrices.insert(k_clear, clear_res);

    let mut neg_row = vec![0.0; d];
    neg_row[32] = 18.0;
    let mut pos_fisher = vec![0.0; d];
    pos_fisher[16] = 20.0;
    matrices.insert("activations.2".into(), vec![pos_fisher.clone(), neg_row.clone()]);
    matrices.insert("residuals.2".into(), vec![pos_fisher, neg_row.clone()]);
    matrices.insert("negative_activations".into(), vec![neg_row]);
    matrices.insert("geometry.norm_weight".into(), vec![vec![1.0; d]]);

    let sidecar = tmp.path().join("stance_wu.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar,
        &matrices.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect(),
    )?;
    let (binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None)?;

    let layer = LayerIndex::new(2);
    let angle = ChordalAngleRad::new(0.10);
    let mut fisher_dir = vec![0.0; d];
    fisher_dir[28] = 1.0;
    let circuit = Locus::new()
        .rotates_to(layer, fisher_dir, angle)
        .named("fisher")
        .and(Locus::new().rotates_to(layer, fitted_dir, angle).named("stance"));

    let declared = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
        },
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        topology: Some(topology),
        fitting: Some(FitProgram {
            required_packs: BTreeSet::from(["pack".into()]),
            ..Default::default()
        }),
        bank_routing: None,
        capture_stages: circuit.capture_plan()?.stages,
        circuit: Some(circuit),
        sidecar_bindings: vec![binding],
    };

    let evidence = FitEvidence {
        installed_substrate_sha256: Some(installed.sha256),
        stages: [(
            "fisher".into(),
            vec![
                EvidenceRow {
                    world_id: "w0".into(),
                    pack: "pack".into(),
                    fold: EvidenceFold::Fit,
                    role: EvidenceRole::Positive,
                    row: 0,
                },
                EvidenceRow {
                    world_id: "w1".into(),
                    pack: "pack".into(),
                    fold: EvidenceFold::Fit,
                    role: EvidenceRole::Negative,
                    row: 1,
                },
            ],
        )]
        .into(),
        ..Default::default()
    };

    let options = CategoryCompileOptions {
        model_family: Some(family.into()),
        checkpoint_revision: Some("rev-wu".into()),
        base_intermediate_size: Some(installed.base_intermediate_size),
        widened_slots: Some(4),
        activations_safetensors: Some("stance_wu.safetensors".into()),
        slot_obligations: vec![CategorySlotObligationSpec {
            obligation_id: "stance".into(),
            layer_idx: 2,
            mount: None,
            contrastive_stance: Some(
                portia_compiler::cartridge_compile::category_v2::stance_capture::StanceCaptureInput::Bound(
                    capture,
                ),
            ),
            require_exact_bf16_zero: Some(true),
            ..Default::default()
        }],
        fit_evidence: evidence,
        ..Default::default()
    };

    let input_path = tmp.path().join("stance_input.json");
    let spec = CategoryV2CompileInputSpec {
        options,
        plan: PlanInput::Inline(declared),
    };
    std::fs::write(&input_path, serde_json::to_vec(&spec)?)?;
    let reloaded: CategoryV2CompileInputSpec = serde_json::from_slice(&std::fs::read(&input_path)?)?;
    let prepared = prepare_fit_with_native(
        &FitSource {
            input: &input_path,
            plan: reloaded.plan.lowered(),
            evidence: &reloaded.options.fit_evidence,
            checkpoint_revision: "rev-wu",
            base_intermediate_size: installed.base_intermediate_size,
            widened_slots: 4,
            placement: None,
            obligations: &[],
            scoped_gates: Default::default(),
        },
        CompilationMode::WindTunnelRapid,
        tmp.path(),
        &BTreeSet::new(),
        None,
    )?;

    let groups = BTreeSet::from([1usize]);
    let realized = realize_native_groups(&input_path, &prepared, &groups, &ckpt)?;
    let entry = &realized.manifest.permanent_static[&layer][0];
    assert_eq!((entry.slot_lo, entry.slot_hi), (130, 132));
    // Both radial (col 0) and tangential (col 1) slots must be active (zero `[1-slot, zero-pad]` shoves!):
    assert!(entry.w_down.iter().any(|r| r[0] != 0.0));
    assert!(entry.w_down.iter().any(|r| r[1] != 0.0));
    let leak_f = frobenius_wu_leak(&w_u_top, &entry.w_down);
    assert!(
        leak_f <= 1e-6,
        "ContrastiveStanceCapture 2-slot SO(d) ||W_U_top^T Δw_down||_F = {leak_f:.3e} exceeded 1e-6"
    );
    let rcpt = realized.manifest.bisimulation_receipt.as_ref().unwrap();
    assert!(rcpt.bisimulation_holds());
    assert!(rcpt.post_bf16_forbidden_leak_rad.is_some_and(|v| v <= 1e-5));
    assert!(rcpt.post_bf16_forbidden_leak_tan.is_some_and(|v| v <= 1e-5));

    // Standalone `realize_native_category` (`StaticHfSafetensors { WidenedMlp }`, no circuit)
    // must ALSO realize a 2-slot SO(d) pair in `ker(W_U_top)` and audit both legs in its receipt:
    let mut standalone_spec = reloaded.clone();
    if let PlanInput::Inline(ref mut p) = standalone_spec.plan {
        p.placement = CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 2 },
        };
        p.fitting = None;
        p.capture_stages.clear();
        p.circuit = None;
    }
    standalone_spec.options.widened_slots = Some(2);
    standalone_spec.options.fit_evidence.stages.clear();
    let standalone_path = tmp.path().join("standalone_stance_input.json");
    std::fs::write(&standalone_path, serde_json::to_vec(&standalone_spec)?)?;
    let standalone = realize_native_category(
        &standalone_path,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        Some(&ckpt),
    )?;
    let st_entry = &standalone.manifest.permanent_static[&layer][0];
    assert_eq!(st_entry.slot_span(), 2);
    assert!(st_entry.w_down.iter().any(|r| r[0] != 0.0));
    assert!(st_entry.w_down.iter().any(|r| r[1] != 0.0));
    assert!(frobenius_wu_leak(&w_u_top, &st_entry.w_down) <= 1e-6);
    let st_rcpt = standalone.manifest.bisimulation_receipt.as_ref().unwrap();
    assert!(st_rcpt.bisimulation_holds());
    assert!(st_rcpt.post_bf16_forbidden_leak_rad.is_some_and(|v| v <= 1e-5));
    assert!(st_rcpt.post_bf16_forbidden_leak_tan.is_some_and(|v| v <= 1e-5));

    // Corrupting `config.json` on a production checkpoint must fail closed (not silently return `Ok(None)`):
    let bad_ckpt = tmp.path().join("bad_ckpt");
    std::fs::create_dir_all(&bad_ckpt)?;
    std::fs::write(bad_ckpt.join("config.json"), br#"{"model_type":"qwen3","intermediate_size":128}"#)?;
    std::fs::copy(ckpt.join("tokenizer.json"), bad_ckpt.join("tokenizer.json"))?;
    std::fs::copy(ckpt.join("model.safetensors"), bad_ckpt.join("model.safetensors"))?;
    let bad_installed = InstalledSubstrate::read(&bad_ckpt)?;
    let mut bad_spec = standalone_spec;
    bad_spec.options.fit_evidence.installed_substrate_sha256 = Some(bad_installed.sha256);
    if let PlanInput::Inline(ref mut p) = bad_spec.plan {
        p.topology.as_mut().unwrap().compatibility =
            compute_snapshot_compatibility_key(&bad_ckpt, Some(family), ComputeDtype::Bfloat16, None)?;
    }
    let bad_path = tmp.path().join("bad_stance_input.json");
    std::fs::write(&bad_path, serde_json::to_vec(&bad_spec)?)?;
    let bad_err = realize_native_category(
        &bad_path,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        Some(&bad_ckpt),
    )
    .unwrap_err();
    assert!(format!("{bad_err:#}").contains("hidden_size"), "{bad_err:#}");

    Ok(())
}

// ── SILENT-CARRIER BALLAST RAM (600-STEP BF16 + PROPTEST) ────────────────────

#[test]
fn silent_carrier_ballast_600_step_bf16_zero_miss_and_16_write_survival() {
    let d = 64usize;
    let w_u_top = canonical_basis_subspace("wu_top_8", d, 0..8);

    // Payload output projection `W_{O,h_new}[:, 16..128]` with deliberate raw entries on `0..8`
    // that `SilentCarrierBallast::widened` projects into `ker(W_U_top)`:
    let mut payload_rows = vec![vec![0.0_f64; BALLAST_PAYLOAD_DIM]; d];
    for c in 0..BALLAST_PAYLOAD_DIM {
        payload_rows[c % 8][c] = 0.5; // raw W_U_top component -> projected out!
        payload_rows[8 + (c % (d - 8))][c] = 1.0;
    }
    let payload_mat = StateMatrix::from_rows("payload_cols", &payload_rows).unwrap();
    let ballast = SilentCarrierBallast::widened(payload_mat, Some(&w_u_top)).unwrap();

    // Verify `W_{O,h_new}[:, 0..16] == 0` (exact `ker(W_O)`) AND `Im(W_O) \subset ker(W_U_top)`:
    for r in 0..d {
        for c in 0..BALLAST_CARRIER_DIM {
            assert_eq!(ballast.w_out.row(r)[c], 0.0);
        }
    }
    for c in BALLAST_CARRIER_DIM..BALLAST_HEAD_DIM {
        let col: Vec<f64> = (0..d).map(|r| ballast.w_out.row(r)[c]).collect();
        assert!(w_u_top.leakage_norm(&col) <= 1e-12);
    }

    // (a) Unballasted RMSNorm amplifies `1e-2` miss state perturbations `> 20x`,
    //     whereas `SilentCarrierBallast` achieves `||W_O y_t||_2 == 0.0` (exact zero) on cache misses!
    let z_open = [2.0_f64; BALLAST_HEAD_DIM]; // SiLU(2.0) ≈ 1.7616
    let miss_slot = BallastDataSlot::try_new(62).unwrap();
    let q_miss_only = normalize_silu_key_bf16(&slot_pre_silu_key(miss_slot));

    let mut unballasted = Bf16BallastRecurrence::default();
    // Inject `||eta||_2 ≈ 1e-2` background `bf16` leakage on carrier rows at miss key pins:
    let [m0, m1] = miss_slot.pins();
    for r in 0..BALLAST_CARRIER_DIM {
        unballasted.state[r][m0] = bf16::from_f64(0.0025);
        unballasted.state[r][m1] = bf16::from_f64(0.0025);
    }
    let raw_miss_norm = {
        let qf = q_miss_only.map(bf16::to_f64);
        let raw: [f64; BALLAST_HEAD_DIM] =
            std::array::from_fn(|r| dot_f64(&unballasted.state[r].map(bf16::to_f64), &qf));
        l2_norm(&raw)
    };
    let (y_unballasted, _) = unballasted.query_rmsnorm_gated_bf16(&ballast, &q_miss_only, &z_open);
    let amp_ratio = l2_norm(&y_unballasted) / raw_miss_norm.max(1e-12);
    assert!(
        amp_ratio > 20.0,
        "expected unballasted Qwen3_5RMSNormGated noise amplification > 20x, got {amp_ratio:.2}x"
    );

    // Now run `600`-step `bf16` recurrence WITH `latch_bos(&ballast)`:
    // - Step 0: latch BOS ballast `S_0 = B_ballast k_0^T`,
    // - Step 1: write `SeenFlag` on slot `0`,
    // - Step 2: write `RutInhibitor` on slot `1`,
    // - Steps 3..600: cycle `597` updates across orthogonal `2`-pin slots `2..61` (including `20+` distinct
    //   subsequent orthogonal writes!) plus `1e-2` carrier-channel perturbations!
    let mut rec = Bf16BallastRecurrence::default();
    rec.latch_bos(&ballast);
    for c in 2..BALLAST_HEAD_DIM {
        rec.state[c % BALLAST_CARRIER_DIM][c] = bf16::from_f64(0.01);
    }

    let seen_slot = BallastDataSlot::try_new(0).unwrap();
    let seen_write = BallastWriteKind::SeenFlag {
        channel: 5,
        amplitude: 4.0,
    };
    rec.step_write_slot(seen_slot, &seen_write, 1.0, 1.0).unwrap();

    let rut_slot = BallastDataSlot::try_new(1).unwrap();
    let mut rut_dir = vec![0.0_f64; BALLAST_PAYLOAD_DIM];
    rut_dir[12] = 0.6;
    rut_dir[19] = -0.8;
    let rut_write = BallastWriteKind::RutInhibitor {
        unit_rut_perp: rut_dir,
        gain: 3.5,
    };
    rec.step_write_slot(rut_slot, &rut_write, 1.0, 1.0).unwrap();

    for step in 3..600usize {
        let other_slot = BallastDataSlot::try_new(2 + (step % 58)).unwrap();
        let other_write = BallastWriteKind::SeenFlag {
            channel: step % BALLAST_PAYLOAD_DIM,
            amplitude: 2.5,
        };
        rec.step_write_slot(other_slot, &other_write, 1.0, 1.0).unwrap();
    }

    // Verify exact zero (`||W_O y_t||_2 == 0.0`) on unwritten miss slot `62` after 600 steps:
    let phi = 0.45_f64;
    let q_miss = mixed_query_bf16(miss_slot, phi);
    let (_y_miss, out_miss) = rec.query_rmsnorm_gated_bf16(&ballast, &q_miss, &z_open);
    assert_eq!(
        l2_norm(&out_miss),
        0.0,
        "Widened SilentCarrierBallast must achieve exact ||W_O y_miss||_2 == 0.0 on cache misses"
    );

    // (b) Verify `SeenFlag` (slot 0) and `RutInhibitor` (slot 1) match the analytical
    //     `tan(phi) v / sqrt(1 + tan^2(phi) ||v||^2 / ||B||^2)` curve after 597 subsequent steps (`58` orthogonal slots):
    let z_unit_silu = [1.281_497_f64; BALLAST_HEAD_DIM]; // SiLU(z) ≈ 1.000
    for (slot, write) in [(seen_slot, &seen_write), (rut_slot, &rut_write)] {
        let expected_v = write.to_payload_vec().unwrap();
        for &angle in &[0.15_f64, 0.45, 0.85, 1.15] {
            let q_hit = mixed_query_bf16(slot, angle);
            let (y_hit, out_hit) = rec.query_rmsnorm_gated_bf16(&ballast, &q_hit, &z_unit_silu);
            let analytical = ballast.analytical_payload_response(angle, &expected_v);
            let obs_payload = &y_hit[BALLAST_CARRIER_DIM..];
            let err: f64 = obs_payload
                .iter()
                .zip(&analytical)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let rel_err = err / l2_norm(&analytical).max(1e-9);
            assert!(
                rel_err <= 0.03,
                "slot {} at phi={angle:.2} drifted from analytical curve: rel_err={rel_err:.4}",
                slot.index()
            );
            assert_eq!(w_u_top.leakage_norm(&out_hit), 0.0_f64.max(w_u_top.leakage_norm(&out_hit).min(1e-12)));
            assert!(w_u_top.leakage_norm(&out_hit) <= 1e-12);
        }
    }

    // Verify StockMinimalSingular fallback attenuates sensitive rows > 100x:
    let mut stock_wo = vec![vec![0.0_f64; BALLAST_HEAD_DIM]; d];
    for j in 0..BALLAST_HEAD_DIM {
        // Columns 0..120 have singular value ~1.0 on sensitive coords 0..16; columns 120..128 have 1e-4:
        let gain = if j < 120 { 1.0 } else { 1e-4 };
        stock_wo[j % 16][j] = gain;
    }
    let sens_rows: Vec<Vec<f64>> = (0..16)
        .map(|i| {
            let mut r = vec![0.0; d];
            r[i] = 1.0;
            r
        })
        .collect();
    let stock_ballast = SilentCarrierBallast::stock_minimal_singular(
        StateMatrix::from_rows("stock_wo", &stock_wo).unwrap(),
        StateMatrix::from_rows("sens", &sens_rows).unwrap(),
        4,
    )
    .unwrap();
    let mut stock_rec = Bf16BallastRecurrence::default();
    stock_rec.latch_bos(&stock_ballast);
    let (_, stock_miss_out) =
        stock_rec.query_rmsnorm_gated_bf16(&stock_ballast, &mixed_query_bf16(miss_slot, 0.4), &z_open);
    assert!(
        l2_norm(&stock_miss_out) <= 5e-3,
        "StockMinimalSingular ballast leak {} too high",
        l2_norm(&stock_miss_out)
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn prop_ballast_bf16_exact_miss_zero_and_survival(
        slot_idx in 0usize..62,
        phi in 0.12_f64..1.20_f64,
        amp in 0.75_f64..6.0_f64,
        chan in 0usize..BALLAST_PAYLOAD_DIM,
        n_interferers in 16usize..=24usize,
    ) {
        let d = 32usize;
        let mut payload_rows = vec![vec![0.0_f64; BALLAST_PAYLOAD_DIM]; d];
        for c in 0..BALLAST_PAYLOAD_DIM {
            payload_rows[c % d][c] = 1.0;
        }
        let ballast = SilentCarrierBallast::widened(
            StateMatrix::from_rows("p", &payload_rows).unwrap(),
            None,
        ).unwrap();
        let mut rec = Bf16BallastRecurrence::default();
        rec.latch_bos(&ballast);

        let target = BallastDataSlot::try_new(slot_idx).unwrap();
        let write = BallastWriteKind::SeenFlag { channel: chan, amplitude: amp };
        rec.step_write_slot(target, &write, 1.0, 1.0).unwrap();

        // Apply `16..=24` orthogonal writes on disjoint slots (leaving slot 62 untouched as miss witness):
        let mut written = 0usize;
        let mut cand = 0usize;
        while written < n_interferers && cand < 62 {
            if cand != slot_idx {
                let s = BallastDataSlot::try_new(cand).unwrap();
                let w = BallastWriteKind::SeenFlag {
                    channel: (chan + 7 + written) % BALLAST_PAYLOAD_DIM,
                    amplitude: 2.0,
                };
                rec.step_write_slot(s, &w, 1.0, 1.0).unwrap();
                written += 1;
            }
            cand += 1;
        }

        let z_unit = [1.281_497_f64; BALLAST_HEAD_DIM];
        let miss = BallastDataSlot::try_new(62).unwrap();
        let (_, out_miss) = rec.query_rmsnorm_gated_bf16(&ballast, &mixed_query_bf16(miss, phi), &z_unit);
        prop_assert_eq!(l2_norm(&out_miss), 0.0);

        let (y_hit, _) = rec.query_rmsnorm_gated_bf16(&ballast, &mixed_query_bf16(target, phi), &z_unit);
        let expected = ballast.analytical_payload_response(phi, &write.to_payload_vec().unwrap());
        let err: f64 = y_hit[BALLAST_CARRIER_DIM..]
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel = err / l2_norm(&expected).max(1e-9);
        prop_assert!(rel <= 0.035, "rel={rel}");
    }
}

// ── DIAGONAL SYNAPSE IR, NOPE-16 CODEC, & RE-CONNECTED ORGANS ────────────────

#[test]
fn nope_tag16_exhaustive_65536_bijection() {
    for bits in 0_u16..=u16::MAX {
        let tag = NoPeTag16::unpack_u16(bits);
        assert_eq!(tag.pack_u16(), bits);
    }
}

#[test]
fn nope16_codebook_stays_in_nope_ker_wv_wu_and_separates_tags() {
    let d = 96usize;
    let num_q_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;
    let rotary_dim = 16usize; // 75% NoPE [16..64) = 48 dims >= 16 bits!

    // Interleaved `[Q_h ; gate_h]` rows (`2 * num_q_heads * head_dim x d`):
    let mut q_rows = vec![vec![0.0_f64; d]; 2 * num_q_heads * head_dim];
    for h in 0..num_q_heads {
        let q_base = 2 * h * head_dim;
        let gate_base = q_base + head_dim;
        for p in 0..head_dim {
            if p >= rotary_dim {
                q_rows[q_base + p][16 + (p - rotary_dim)] = 1.2;
            }
            q_rows[gate_base + p][64 + h] = 0.8;
        }
    }
    let k_rows: Vec<Vec<f64>> = (0..num_kv_heads * head_dim)
        .map(|r| {
            let mut row = vec![0.0_f64; d];
            if r >= rotary_dim {
                row[16 + (r - rotary_dim)] = 1.5;
            } else {
                row[80 + r] = 1.0;
            }
            row
        })
        .collect();
    // `W_V` reads only coordinates `72..80` (disjoint from `16..64`):
    let v_rows: Vec<Vec<f64>> = (0..num_kv_heads * head_dim)
        .map(|r| {
            let mut row = vec![0.0_f64; d];
            if r < 8 {
                row[72 + r] = 2.0;
            }
            row
        })
        .collect();
    let gqa = GqaPointerLayer::try_new(
        3,
        d,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        vec![1.0; d],
        vec![1.0; head_dim],
        vec![1.0; head_dim],
        StateMatrix::from_rows("wq", &q_rows).unwrap(),
        StateMatrix::from_rows("wk", &k_rows).unwrap(),
        StateMatrix::from_rows("wv", &v_rows).unwrap(),
    )
    .unwrap();
    let w_u_top = canonical_basis_subspace("wu_top_12", d, 0..12);
    let codebook = NoPe16Codebook::synthesize(&gqa, &[0, 1], Some(&w_u_top)).unwrap();

    let tag_a = NoPeTag16::from_schema_column("orders", SqlColType4b::Integer, PkFkRole4b::PrimaryKey);
    let tag_b = NoPeTag16::unpack_u16(!tag_a.pack_u16()); // Hamming-16 antipode

    let k_a_bf16 = codebook.encode_key_stamp_bf16(tag_a).unwrap();
    let q_a_bf16 = codebook.encode_query_selector_bf16(tag_a).unwrap();
    let q_b_bf16 = codebook.encode_query_selector_bf16(tag_b).unwrap();

    let k_a: Vec<f64> = k_a_bf16.iter().map(|x| x.to_f64()).collect();
    let q_a: Vec<f64> = q_a_bf16.iter().map(|x| x.to_f64()).collect();
    let q_b: Vec<f64> = q_b_bf16.iter().map(|x| x.to_f64()).collect();

    assert!(w_u_top.leakage_norm(&k_a) <= 1e-6);
    assert!(w_u_top.leakage_norm(&q_a) <= 1e-6);
    let wv_leak = (0..gqa.w_v_proj.nrows())
        .map(|r| dot_f64(gqa.w_v_proj.row(r), &k_a).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(wv_leak <= 1e-6);

    // Rotary slice `[0..rotary_dim)` of `W_K k_a` is zero -> position-invariant across any RoPE offset:
    for r in 0..rotary_dim {
        assert!(dot_f64(gqa.w_k_proj.row(r), &k_a).abs() <= 1e-6);
    }

    // Matching tag `tag_a` produces positive QK inner product; antipodal `tag_b` produces negative:
    let k_pass: Vec<f64> = (rotary_dim..head_dim)
        .map(|r| dot_f64(gqa.w_k_proj.row(r), &k_a))
        .collect();
    let q_pass_a: Vec<f64> = (rotary_dim..head_dim)
        .map(|r| dot_f64(gqa.w_q_proj.row(r), &q_a))
        .collect();
    let q_pass_b: Vec<f64> = (rotary_dim..head_dim)
        .map(|r| dot_f64(gqa.w_q_proj.row(r), &q_b))
        .collect();
    assert!(dot_f64(&k_pass, &q_pass_a) > 0.25);
    assert!(dot_f64(&k_pass, &q_pass_b) < -0.25);

    // Also verify `rank_passthrough_copy_heads` scans ALL `0..8` Q heads (selecting upper `H6, H7`
    // parrot copy heads rather than restricting candidates to `0..3`!):
    let hd8 = 8usize;
    let rot8 = 2usize;
    let d8 = 32usize;
    let mut q8 = vec![vec![0.0_f64; d8]; 2 * 8 * hd8];
    let mut k8 = vec![vec![0.0_f64; d8]; 2 * hd8];
    let v8 = vec![vec![0.5_f64; d8]; 2 * hd8];
    for kv in 0..2usize {
        for p in rot8..hd8 {
            // Key passthrough lives on coords `4..10`:
            k8[kv * hd8 + p][4 + (p - rot8)] = 2.0;
        }
    }
    for h in 0..8usize {
        let q0 = 2 * h * hd8;
        for p in rot8..hd8 {
            if h == 6 || h == 7 {
                // True `Plan: -> Prev_Turn_Plan` aligned QK_NoPE parrot copy heads (`H6`, `H7`):
                q8[q0 + p][4 + (p - rot8)] = if h == 7 { 3.0 } else { 2.5 };
            } else {
                // Non-copy heads read unrelated coordinates `16..22` (orthogonal to `W_K_pass`!):
                q8[q0 + p][16 + (p - rot8)] = 2.8;
            }
        }
    }
    let gqa8 = GqaPointerLayer::try_new(
        15,
        d8,
        8,
        2,
        hd8,
        rot8,
        vec![1.0; d8],
        vec![1.0; hd8],
        vec![1.0; hd8],
        StateMatrix::from_rows("q8", &q8).unwrap(),
        StateMatrix::from_rows("k8", &k8).unwrap(),
        StateMatrix::from_rows("v8", &v8).unwrap(),
    )
    .unwrap();
    assert_eq!(gqa8.rank_passthrough_copy_heads(2).unwrap(), vec![6, 7]);
}

#[test]
fn diagonal_synapse_validates_space_time_and_reconnected_organs_register() {
    let angle = ChordalAngleRad::new(0.08);
    // Valid vertical same-span synapse (`L2 -> L5` on `OrientTrunk`):
    let vert = DiagonalSynapse::try_new(
        LayerIndex::new(2),
        SynapsePhaseCoord::OrientTrunk,
        LayerIndex::new(5),
        SynapsePhaseCoord::OrientTrunk,
        SynapseTransport::VerticalResidual { depth_gain: 1.0 },
        angle,
    )
    .unwrap();
    assert_eq!(vert.src_layer().get(), 2);

    // Admit causal cross-span VerticalResidual (`src_span < dst_span` with `src_layer <= dst_layer`,
    // including equal-layer `L5 -> L5`) and populate `fit_history_banks`:
    let cross_vert = DiagonalSynapse::try_new(
        LayerIndex::new(2),
        SynapsePhaseCoord::OrientTrunk,
        LayerIndex::new(5),
        SynapsePhaseCoord::ModePlan(Mode::Read),
        SynapseTransport::VerticalResidual { depth_gain: 1.0 },
        angle,
    )
    .unwrap();
    let cross_plan = cross_vert
        .lower(
            SynapseLoweringInput::VerticalResidual {
                src_locus: Locus::new(),
                dst_locus: Locus::new(),
                src_dir: vec![1.0, 0.0],
                dst_dir: vec![0.0, 1.0],
            },
            "cross_vert",
        )
        .unwrap();
    let cross_alloc = allocate_neural_registers(cross_plan.circuit(), 8).unwrap();
    assert_eq!(cross_plan.circuit().capture_plan().unwrap().stages.len(), 2);
    let cross_src = cross_alloc.allocated_wires.iter().find(|w| w.label == "cross_vert_src").unwrap();
    let cross_dst = cross_alloc.allocated_wires.iter().find(|w| w.label == "cross_vert_dst").unwrap();
    assert_eq!(cross_src.span.mount, MountPolicy::DynamicBank(CartridgeBank::OrientTrunk));
    assert!(cross_src.span.fit_history_banks.is_empty());
    assert_eq!(cross_dst.span.mount, MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)));
    assert_eq!(cross_dst.span.fit_history_banks, BTreeSet::from([CartridgeBank::OrientTrunk]));
    assert!(
        cross_alloc.coalesced_groups[cross_dst.coalesce_group_id]
            .conditioning_groups
            .contains(&cross_src.coalesce_group_id),
        "lower-layer causal cross-span VerticalResidual writer must condition downstream receiver"
    );

    let eq_layer_cross = DiagonalSynapse::try_new(
        LayerIndex::new(5),
        SynapsePhaseCoord::OrientTrunk,
        LayerIndex::new(5),
        SynapsePhaseCoord::ModePlan(Mode::Read),
        SynapseTransport::VerticalResidual { depth_gain: 1.0 },
        angle,
    )
    .unwrap();
    let eq_plan = eq_layer_cross
        .lower(
            SynapseLoweringInput::VerticalResidual {
                src_locus: Locus::new(),
                dst_locus: Locus::new(),
                src_dir: vec![1.0, 0.0],
                dst_dir: vec![0.0, 1.0],
            },
            "eq_cross",
        )
        .unwrap();
    let eq_alloc = allocate_neural_registers(eq_plan.circuit(), 8).unwrap();
    assert!(eq_plan.circuit().capture_plan().is_ok());
    let eq_dst = eq_alloc.allocated_wires.iter().find(|w| w.label == "eq_cross_dst").unwrap();
    assert_eq!(eq_dst.span.fit_history_banks, BTreeSet::from([CartridgeBank::OrientTrunk]));

    // Reject non-causal VerticalResidual (backward-time span, sibling mode at equal rank,
    // cross-span `src_layer > dst_layer`, and same-span `src_layer >= dst_layer`):
    for (sl, ss, dl, ds) in [
        (2, SynapsePhaseCoord::ModePlan(Mode::Read), 5, SynapsePhaseCoord::OrientTrunk),
        (2, SynapsePhaseCoord::ModePlan(Mode::Read), 5, SynapsePhaseCoord::ModePlan(Mode::Write)),
        (6, SynapsePhaseCoord::OrientTrunk, 5, SynapsePhaseCoord::ModePlan(Mode::Read)),
        (5, SynapsePhaseCoord::OrientTrunk, 5, SynapsePhaseCoord::OrientTrunk),
    ] {
        assert!(
            DiagonalSynapse::try_new(
                LayerIndex::new(sl),
                ss,
                LayerIndex::new(dl),
                ds,
                SynapseTransport::VerticalResidual { depth_gain: 1.0 },
                angle,
            )
            .is_err(),
            "expected ({sl}, {ss:?}) -> ({dl}, {ds:?}) to be rejected"
        );
    }

    let dn_win = DeltaNetWindow::new(LayerIndex::new(3), LayerIndex::new(4)).unwrap();
    let slot_plan = BallastSlotPlan {
        window: dn_win,
        head: 0,
        slot: BallastDataSlot::try_new(7).unwrap(),
        query_mix_phi_rad: 0.4,
        write_kind: BallastWriteKind::SeenFlag {
            channel: 0,
            amplitude: 2.0,
        },
    };
    assert!(DiagonalSynapse::try_new(
        LayerIndex::new(3),
        SynapsePhaseCoord::ModePayload(Mode::Read),
        LayerIndex::new(6),
        SynapsePhaseCoord::PrefillToolObs,
        SynapseTransport::BallastLatch {
            slot_plan: slot_plan.clone()
        },
        angle,
    )
    .is_err());

    let vert_plan = vert
        .lower(
            SynapseLoweringInput::VerticalResidual {
                src_locus: Locus::new(),
                dst_locus: Locus::new(),
                src_dir: vec![1.0, 0.0],
                dst_dir: vec![0.0, 1.0],
            },
            "vert",
        )
        .unwrap();
    assert_eq!(vert_plan.circuit().leaves().len(), 2);

    let d_syn = 64usize;
    let wu_syn = canonical_basis_subspace("wu_syn", d_syn, 0..8);
    let mut payload_rows = vec![vec![0.0_f64; BALLAST_PAYLOAD_DIM]; d_syn];
    payload_rows[0][0] = 0.7; // raw W_U_top component -> projected out by SilentCarrierBallast::widened
    payload_rows[24][0] = 1.0; // clean posture component in ker(W_U_top)
    let ballast = SilentCarrierBallast::widened(
        StateMatrix::from_rows("ballast_syn_cols", &payload_rows).unwrap(),
        Some(&wu_syn),
    )
    .unwrap();

    let valid_latch = DiagonalSynapse::try_new(
        LayerIndex::new(3),
        SynapsePhaseCoord::PrefillToolObs,
        LayerIndex::new(6),
        SynapsePhaseCoord::ModePayload(Mode::Read),
        SynapseTransport::BallastLatch { slot_plan },
        angle,
    )
    .unwrap();
    let lowered_latch = valid_latch
        .lower(
            SynapseLoweringInput::BallastLatch {
                write_locus: Locus::new(),
                read_locus: Locus::new(),
                ballast: &ballast,
            },
            "latch",
        )
        .unwrap();
    match &lowered_latch {
        LoweredSynapsePlan::BallastLatch { circuit, latch } => {
            let leaves = circuit.leaves();
            assert_eq!(leaves.len(), 2);
            assert!(matches!(
                leaves[0].organ(),
                Organ::DeltaNetControl {
                    actuation: DeltaNetActuation::DecayScrub { lock_heads, .. },
                    ..
                } if lock_heads == &vec![0]
            ));
            assert_eq!(latch.active_pins, [16, 17]);
            assert!(wu_syn.leakage_norm(&latch.analytical_readout_dir) <= 1e-12);
            let latch_alloc = allocate_neural_registers(circuit, 8).unwrap();
            let latch_read = latch_alloc.allocated_wires.iter().find(|w| w.label == "latch_ballast_read").unwrap();
            assert_eq!(
                latch_read.span.fit_history_banks,
                BTreeSet::from([CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)])
            );
        }
        other => panic!("expected BallastLatch plan, got {other:?}"),
    }

    // Lower `AssociativeNoPE16` via `NoPe16Codebook`: must consume `tag_bits` and emit real `SubmergedPointer`:
    let head_dim = 32usize;
    let rotary_dim = 8usize;
    let mut q_rows = vec![vec![0.0_f64; d_syn]; 2 * 2 * head_dim];
    let mut k_rows = vec![vec![0.0_f64; d_syn]; 2 * head_dim];
    let mut v_rows = vec![vec![0.0_f64; d_syn]; 2 * head_dim];
    for p in 0..(head_dim - rotary_dim) {
        let col = 16 + p;
        k_rows[rotary_dim + p][col] = 1.8;
        q_rows[rotary_dim + p][col] = 1.6;
        q_rows[2 * head_dim + rotary_dim + p][col] = 1.6;
    }
    for r in 0..8usize {
        v_rows[r][8 + r] = 1.0;
    }
    let gqa_syn = GqaPointerLayer::try_new(
        5,
        d_syn,
        2,
        2,
        head_dim,
        rotary_dim,
        vec![1.0; d_syn],
        vec![1.0; head_dim],
        vec![1.0; head_dim],
        StateMatrix::from_rows("q_syn", &q_rows).unwrap(),
        StateMatrix::from_rows("k_syn", &k_rows).unwrap(),
        StateMatrix::from_rows("v_syn", &v_rows).unwrap(),
    )
    .unwrap();
    let codebook_syn = NoPe16Codebook::synthesize(&gqa_syn, &[0], Some(&wu_syn)).unwrap();
    let tag = NoPeTag16::from_schema_column("invoices", SqlColType4b::Decimal, PkFkRole4b::ForeignKey);
    let nope_win = GqaWindow::new(LayerIndex::new(4), LayerIndex::new(5)).unwrap();
    let nope_syn = DiagonalSynapse::try_new(
        LayerIndex::new(4),
        SynapsePhaseCoord::PrefillSchema,
        LayerIndex::new(4),
        SynapsePhaseCoord::ModePayload(Mode::Read),
        SynapseTransport::AssociativeNoPE16 {
            tag_bits: tag,
            window: nope_win,
            copy_heads: NonEmptyHeads::try_new([0]).unwrap(),
        },
        angle,
    )
    .unwrap();
    let lowered_nope = nope_syn
        .lower(
            SynapseLoweringInput::AssociativeNoPE16 {
                stamp_locus: Locus::new(),
                query_locus: Locus::new(),
                codebook: &codebook_syn,
                downstream_effector: None,
            },
            "schema_fk",
        )
        .unwrap();
    match &lowered_nope {
        LoweredSynapsePlan::AssociativeNoPE16 { circuit, route } => {
            let leaves = circuit.leaves();
            assert_eq!(leaves.len(), 2);
            assert!(matches!(leaves[0].organ(), Organ::ResidualRotation { .. }));
            assert!(matches!(
                leaves[1].organ(),
                Organ::SubmergedPointer {
                    window,
                    actuation: PointerActuation::GazePull { passthrough_delta, .. },
                    ..
                } if *window == nope_win && passthrough_delta == &route.passthrough_delta
            ));
            assert_eq!(route.key_stamp_dir, codebook_syn.encode_key_stamp(tag).unwrap());
            assert_eq!(route.query_selector_dir, codebook_syn.encode_query_selector(tag).unwrap());
            assert!(wu_syn.leakage_norm(&route.key_stamp_dir) <= 1e-12);
            assert!(wu_syn.leakage_norm(&route.query_selector_dir) <= 1e-12);
            let nope_alloc = allocate_neural_registers(circuit, 8).unwrap();
            let nope_read = nope_alloc.allocated_wires.iter().find(|w| w.label == "schema_fk_query_pointer").unwrap();
            assert_eq!(
                nope_read.span.fit_history_banks,
                BTreeSet::from([CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema)])
            );
        }
        other => panic!("expected AssociativeNoPE16 plan, got {other:?}"),
    }

    // Verify `DeltaNetGateLayer::rank_idle_retention_heads` ranks low idle `alpha_h` as flush and high as lock:
    let zero_proj = StateMatrix::from_rows("z4", &vec![vec![0.0; 16]; 4]).unwrap();
    let retention = RetentionSchedule::from_optional_pair(
        Some(vec![2.0, 1.0, -3.0, -5.0]), // head 0 decays fastest; head 3 retains longest!
        Some(vec![1.0; 4]),
        4,
    )
    .unwrap();
    let dn_layer = DeltaNetGateLayer::try_new(
        4,
        16,
        4,
        vec![1.0; 16],
        zero_proj.clone(),
        zero_proj,
        retention,
        None,
    )
    .unwrap();
    let (flush, lock) = dn_layer.rank_idle_retention_heads(2, 2).unwrap();
    assert_eq!(flush, vec![0, 1]);
    assert_eq!(lock, vec![2, 3]);

    // Verify `staged::registered_leaf` admits `DeltaNetControl` and `SubmergedPointer::{FocusHeadGates, AutoCloakCopyHeads}`:
    let gqa_win = GqaWindow::new(LayerIndex::new(2), LayerIndex::new(3)).unwrap();
    let c = Locus::new()
        .drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::AutoIdleDecayScrub {
                max_flush_heads: 2,
                max_lock_heads: 1,
            },
            angle,
        })
        .named("dn_scrub")
        .mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::ToolObs))
        .and(
            Locus::new()
                .drives(Organ::SubmergedPointer {
                    window: gqa_win,
                    actuation: PointerActuation::AutoCloakCopyHeads { max_heads: 2 },
                    angle,
                })
                .named("plan_read_parrot_cloak")
                .mounted_on(HostSpan::mode_plan(Mode::Read)),
        );
    let alloc = allocate_neural_registers(&c, 8).unwrap();
    let mut ev = FitEvidence::default();
    assert!(alloc.allocated_wires.iter().all(|w| !registered_leaf(&ev, w)));
    ev.stages.insert("dn_scrub".into(), Vec::new());
    ev.stages.insert("plan_read_parrot_cloak".into(), Vec::new());
    assert!(alloc.allocated_wires.iter().all(|w| registered_leaf(&ev, w)));
}


#[test]
fn standalone_physical_emit_populates_wu_top_basis_from_installed_checkpoint() -> anyhow::Result<()> {
    use portia_arch::{
        model_identity::compute_snapshot_compatibility_key,
        wire::deployment::InstalledSubstrate,
    };
    use portia_compiler::cartridge_compile::category_v2::physical::CategoryCircuitEvidence;
    use portia_compiler::ir::lowered_plan::StaticPlacementMode;
    use safetensors::{
        tensor::{serialize_to_file, TensorView},
        Dtype,
    };

    let d = 32usize;
    let wu_cols = 4usize; // d/8 == 4 on coords 0..4
    let w_u_top = canonical_basis_subspace("wu_phys_4", d, 0..wu_cols);

    let tmp = tempfile::tempdir()?;
    let ckpt = tmp.path().join("ckpt_phys");
    std::fs::create_dir_all(&ckpt)?;
    std::fs::write(
        ckpt.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": d,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.25,
            "vocab_size": 16,
            "tie_word_embeddings": false,
            "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention"]
        }))?,
    )?;
    std::fs::write(
        ckpt.join("tokenizer.json"),
        br#"{"version":"1.0","model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"[UNK]":0}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#,
    )?;

    let mut lm_bytes = Vec::with_capacity(16 * d * 2);
    for v_idx in 0..16usize {
        for c in 0..d {
            let val = if c == (v_idx % wu_cols) { 8.0_f32 } else { 0.0_f32 };
            lm_bytes.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
    }
    let zero_norm_1p: Vec<u8> = (0..d).flat_map(|_| bf16::from_f32(0.0).to_le_bytes()).collect();
    let zero_hd_norm_1p: Vec<u8> = (0..16).flat_map(|_| bf16::from_f32(0.0).to_le_bytes()).collect();
    let embed_bytes = vec![0u8; 16 * d * 2];

    // Layer 2 GQA with InterleavedOutputGate (`2 * 2 * 16 = 64` rows), where `W_Q_gate` mixes
    // lexical `coord 0` (`∈ W_U_top`) AND posture `coord 12` (`∈ ker(W_U_top)`):
    let mut q_bytes = Vec::with_capacity(64 * d * 2);
    for r in 0..64usize {
        let head = r / 32;
        let in_head = r % 32;
        for c in 0..d {
            let val = if in_head < 16 {
                // W_Q passthrough (4..16) for head 0 reads `coord 8 + (in_head - 4)`
                if head == 0 && in_head >= 4 && c == 8 + (in_head - 4) { 2.0 } else if head == 1 && in_head >= 4 && c == 20 && in_head == 4 { 0.5 } else { 0.0 }
            } else {
                // W_Q_gate (16..32): deliberate lexical `coord 0` + clean `coord 12 + head`!
                if c == 0 { 3.0 } else if c == 12 + head { 2.5 } else { 0.0 }
            };
            q_bytes.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
    }
    let mut k_bytes = Vec::with_capacity(32 * d * 2);
    for r in 0..32usize {
        let head = r / 16;
        let in_head = r % 16;
        for c in 0..d {
            let val = if head == 0 && in_head >= 4 && c == 8 + (in_head - 4) { 2.0 } else { 0.0 };
            k_bytes.extend_from_slice(&bf16::from_f32(val).to_le_bytes());
        }
    }
    let v_bytes = vec![0u8; 32 * d * 2];

    serialize_to_file(
        [
            ("model.embed_tokens.weight", TensorView::new(Dtype::BF16, vec![16, d], &embed_bytes)?),
            ("lm_head.weight", TensorView::new(Dtype::BF16, vec![16, d], &lm_bytes)?),
            ("model.norm.weight", TensorView::new(Dtype::BF16, vec![d], &zero_norm_1p)?),
            ("model.layers.2.input_layernorm.weight", TensorView::new(Dtype::BF16, vec![d], &zero_norm_1p)?),
            ("model.layers.2.self_attn.q_norm.weight", TensorView::new(Dtype::BF16, vec![16], &zero_hd_norm_1p)?),
            ("model.layers.2.self_attn.k_norm.weight", TensorView::new(Dtype::BF16, vec![16], &zero_hd_norm_1p)?),
            ("model.layers.2.self_attn.q_proj.weight", TensorView::new(Dtype::BF16, vec![64, d], &q_bytes)?),
            ("model.layers.2.self_attn.k_proj.weight", TensorView::new(Dtype::BF16, vec![32, d], &k_bytes)?),
            ("model.layers.2.self_attn.v_proj.weight", TensorView::new(Dtype::BF16, vec![32, d], &v_bytes)?),
        ],
        None,
        &ckpt.join("model.safetensors"),
    )?;

    let installed = InstalledSubstrate::read(&ckpt)?;
    let family = "Qwen/Qwen3.5-0.8B-Base";
    let topology = PlanTopologyWitness {
        compatibility: compute_snapshot_compatibility_key(&ckpt, Some(family), ComputeDtype::Bfloat16, None)?,
        rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
        query_layout: QueryLayout::InterleavedOutputGate,
        layer_attention_kinds: vec![LayerAttentionKind::FullGqa; 4],
        tie_word_embeddings: false,
        passthrough_rotary_dim: 12,
    };

    let circuit = Locus::new()
        .drives(Organ::SubmergedPointer {
            window: GqaWindow::new(LayerIndex::new(1), LayerIndex::new(2))?,
            actuation: PointerActuation::AutoCloakCopyHeads { max_heads: 1 },
            angle: ChordalAngleRad::new(0.10),
        })
        .named("cloak_copy");

    let mut on_row = vec![0.0; d];
    on_row[24] = 16.0;
    let mut off_row = vec![0.0; d];
    off_row[25] = 16.0;
    let mut res_row = vec![0.0; d];
    res_row[26] = 20.0;
    let mut mats: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    mats.insert("cloak.on".into(), vec![on_row; 4]);
    mats.insert("cloak.res".into(), vec![res_row; 4]);
    mats.insert("cloak.off".into(), vec![off_row; 8]);
    let sidecar = tmp.path().join("phys.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar,
        &mats.iter().map(|(k, v)| (k.clone(), v.as_slice())).collect(),
    )?;
    let (binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None)?;

    let declared = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 2 },
        },
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        topology: Some(topology),
        fitting: None,
        bank_routing: None,
        capture_stages: circuit.capture_plan()?.stages,
        circuit: Some(circuit),
        sidecar_bindings: vec![binding],
    };

    let spec = CategoryV2CompileInputSpec {
        options: CategoryCompileOptions {
            write_scale: 0.25,
            model_family: Some(family.into()),
            checkpoint_revision: Some("rev-phys".into()),
            base_intermediate_size: Some(installed.base_intermediate_size),
            widened_slots: Some(2),
            activations_safetensors: Some("phys.safetensors".into()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "cloak_copy".into(),
                layer_idx: 1,
                physical_capture: Some(CategoryCircuitEvidence {
                    on_cursor_pre_mlp: "cloak.on".into(),
                    pivot_residuals: "cloak.res".into(),
                    target_direction: None,
                    off_cursor_pre_mlp: "cloak.off".into(),
                    captured_after_layers: BTreeSet::new(),
                    polarities: Vec::new(),
                    passed_twin_pre_mlp: None,
                    passed_twin_residuals: None,
                    headwind: None,
                    margin_assist: None,
                }),
                ..Default::default()
            }],
            fit_evidence: FitEvidence {
                installed_substrate_sha256: Some(installed.sha256),
                ..Default::default()
            },
            ..Default::default()
        },
        plan: PlanInput::Inline(declared),
    };
    let in_path = tmp.path().join("phys_input.json");
    std::fs::write(&in_path, serde_json::to_vec(&spec)?)?;

    let realized = realize_native_category(
        &in_path,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        Some(&ckpt),
    )?;
    let entry = &realized.manifest.permanent_static[&LayerIndex::new(1)][0];
    assert_eq!(entry.slot_span(), 2);
    let leak_f = frobenius_wu_leak(&w_u_top, &entry.w_down);
    assert!(
        leak_f <= 1e-6,
        "standalone physical::emit must populate w_u_top_basis (got leak {leak_f:.3e})"
    );
    Ok(())
}

// ── PHYSICAL BF16 SAFETENSORS WIDEN + QWEN3.5 GATED-DELTANET BISIMULATION ────

/// The `bf16` value a physical shard actually stores.
fn bf16_round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn phys_dot(row: &[f32], x: &[f32]) -> f32 {
    let acc: f64 = row.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    bf16_round(acc as f32)
}

/// `SiLU` after the `bf16` projection. `SiLU(-96)` underflows to exactly `-0.0`.
fn phys_silu(u: f32) -> f32 {
    bf16_round(u / (1.0 + (-u).exp()))
}

fn phys_l2(values: &[f32]) -> f64 {
    values.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
}

fn phys_cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    dot / (phys_l2(a) * phys_l2(b))
}

fn phys_rows(data: &[f32], cols: usize) -> Vec<Vec<f32>> {
    data.chunks_exact(cols).map(<[f32]>::to_vec).collect()
}

fn phys_tensor(dir: &std::path::Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let archive = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        if let Ok(t) = archive.tensor(name) {
            assert_eq!(t.dtype(), safetensors::Dtype::BF16, "{name} must stay bf16");
            let values = t
                .data()
                .chunks_exact(2)
                .map(|x| bf16::from_le_bytes([x[0], x[1]]).to_f32())
                .collect();
            return (t.shape().to_vec(), values);
        }
    }
    panic!("missing shard tensor {name}");
}

/// One `bf16` `Qwen3.5` `Gated-DeltaNet` head rebuilt from physical shard rows.
struct PhysDeltaNetHead {
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    z: Vec<Vec<f32>>,
    beta: Vec<f32>,
    out: Vec<Vec<f32>>,
    gain: Vec<f32>,
    decay: f32,
}

impl PhysDeltaNetHead {
    fn act(&self, rows: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
        rows.iter().map(|r| phys_silu(phys_dot(r, x))).collect()
    }

    /// One token: `SiLU`-projected q/k/v/z plus `beta`, the delta-rule state
    /// update, then the `Qwen3_5RMSNormGated` read-out through `W_O`.
    fn step(&self, state: &mut [Vec<f32>], x: &[f32]) -> (Vec<f32>, Vec<f64>) {
        let q = self.act(&self.q, x);
        let k = self.act(&self.k, x);
        let v = self.act(&self.v, x);
        let z = self.act(&self.z, x);
        let beta = f64::from(bf16_round(1.0 / (1.0 + (-phys_dot(&self.beta, x)).exp())));
        let key_norm = phys_l2(&k);
        if key_norm > 1e-6 {
            let kh: Vec<f64> = k
                .iter()
                .map(|&c| f64::from(bf16_round((f64::from(c) / key_norm) as f32)))
                .collect();
            for (j, row) in state.iter_mut().enumerate() {
                let memory: f64 = row.iter().zip(&kh).map(|(&s, &c)| f64::from(s) * c).sum();
                let payload = beta * f64::from(v[j]);
                for (s, &c) in row.iter_mut().zip(&kh) {
                    let next = f64::from(self.decay) * f64::from(*s) - beta * memory * c + payload * c;
                    *s = bf16_round(next as f32);
                }
            }
        }
        let y: Vec<f64> = state
            .iter()
            .map(|row| row.iter().zip(&q).map(|(&s, &c)| f64::from(s) * f64::from(c)).sum::<f64>())
            .collect();
        let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64 + 1e-6).sqrt();
        let scale = 1.0 / rms;
        let y_norm: Vec<f64> = (0..y.len())
            .map(|j| y[j] * scale * f64::from(z[j]) * f64::from(self.gain[j]))
            .collect();
        let residual: Vec<f32> = (0..self.out.len())
            .map(|i| bf16_round(self.out[i].iter().zip(&y_norm).map(|(&w, &yn)| f64::from(w) * yn).sum::<f64>() as f32))
            .collect();
        (residual, y_norm)
    }
}

#[test]
fn installed_ballast_head_safetensors_bf16_bisimulation_suppresses_misses_and_isolates_slots() {
    use portia_compiler::in_weight::{BallastHeadCard, BallastSlotBinding, RamHeadWeights};
    use safetensors::tensor::TensorView;
    use safetensors_surgeon::{
        apply_checkpoint_patch, OutputStrategy, Qwen35AttentionPayload, Qwen35GeometryWitness,
        Qwen35HybridWidenPlan,
    };
    const H: usize = 16;
    const KDIM: usize = 128;
    const VDIM: usize = 128;
    const TAPS: usize = 4;
    const QKV: usize = 3 * KDIM;

    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("base");
    let output = tmp.path().join("widened");
    std::fs::create_dir_all(&input).unwrap();

    // ═══ synthetic `Qwen3.5` `bf16` shard: one DeltaNet layer, one key head ═══
    let pat = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i + seed * 37) % 23) as f32 / 23.0 - 0.5) * 0.25).collect()
    };
    let mut conv = vec![0.0f32; QKV * TAPS];
    for ch in 0..QKV {
        conv[ch * TAPS + TAPS - 1] = 1.0;
    }
    let gains: Vec<f32> = (0..VDIM).map(|c| 0.75 + 0.0625 * (c % 5) as f32).collect();
    let mut items: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.layers.0.input_layernorm.weight".into(), vec![H], vec![1.0; H]),
        ("model.layers.0.post_attention_layernorm.weight".into(), vec![H], vec![1.0; H]),
        ("model.layers.0.linear_attn.in_proj_qkv.weight".into(), vec![QKV, H], pat(QKV * H, 1)),
        ("model.layers.0.linear_attn.conv1d.weight".into(), vec![QKV, 1, TAPS], conv),
        ("model.layers.0.linear_attn.A_log".into(), vec![1], vec![-20.0]),
        ("model.layers.0.linear_attn.dt_bias".into(), vec![1], vec![-5.0]),
        ("model.layers.0.linear_attn.in_proj_a.weight".into(), vec![1, H], pat(H, 2)),
        ("model.layers.0.linear_attn.in_proj_b.weight".into(), vec![1, H], pat(H, 3)),
        ("model.layers.0.linear_attn.in_proj_z.weight".into(), vec![VDIM, H], pat(VDIM * H, 4)),
        ("model.layers.0.linear_attn.out_proj.weight".into(), vec![H, VDIM], pat(H * VDIM, 5)),
        ("model.layers.0.linear_attn.norm.weight".into(), vec![VDIM], gains.clone()),
        ("model.layers.0.mlp.gate_proj.weight".into(), vec![32, H], pat(32 * H, 6)),
        ("model.layers.0.mlp.up_proj.weight".into(), vec![32, H], pat(32 * H, 7)),
        ("model.layers.0.mlp.down_proj.weight".into(), vec![H, 32], pat(H * 32, 8)),
    ];
    let encoded: Vec<Vec<u8>> = items
        .iter()
        .map(|(_, _, v)| v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect())
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = items
        .iter()
        .zip(&encoded)
        .map(|((name, shape, _), bytes)| {
            (name.as_str(), TensorView::new(safetensors::Dtype::BF16, shape.clone(), bytes).unwrap())
        })
        .collect();
    std::fs::write(input.join("model.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();
    std::fs::write(
        input.join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3_5_text",
            "hidden_size": H,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 1,
            "linear_key_head_dim": KDIM,
            "linear_value_head_dim": VDIM,
            "linear_conv_kernel_dim": TAPS,
            "layer_types": ["linear_attention"],
            "attention_bias": false,
            "rms_norm_eps": 1e-6,
        }))
        .unwrap(),
    )
    .unwrap();

    // ═══ widen by one ballast key head through the physical patch plan ═══
    let g = Qwen35GeometryWitness::read(&input).unwrap();
    assert_eq!(
        (g.hidden_size(), g.linear_key_head_dim(), g.linear_value_head_dim(), g.linear_conv_kernel_dim()),
        (H, KDIM, VDIM, TAPS)
    );
    let rail = vec![1.0f32 / H as f32; H];
    // Disjoint 2-coordinate detector rails: `detector · x == ±1`, `rail · x == 1`.
    let detector = |bit: usize| -> Vec<f32> {
        let mut d = vec![0.0f32; H];
        d[2 * bit] = 0.5;
        d[2 * bit + 1] = -0.5;
        d
    };
    let (bos_detector, read_gate) = (detector(0), detector(1));
    let (s0_write, s0_query) = (detector(2), detector(3));
    let (s1_write, s1_query) = (detector(4), detector(5));
    // Both readout directions sit in `ker(W_U_top)`, which spans coordinates `0..8`.
    let unit = std::f32::consts::FRAC_1_SQRT_2;
    let mut dir0 = vec![0.0f32; H];
    dir0[8] = unit;
    dir0[9] = unit;
    let mut dir1 = vec![0.0f32; H];
    dir1[10] = unit;
    dir1[11] = unit;
    let slot0 = BallastDataSlot::try_new(0).unwrap();
    let slot7 = BallastDataSlot::try_new(7).unwrap();
    let slots = [
        BallastSlotBinding {
            slot: slot0,
            write_detector: &s0_write,
            query_detector: &s0_query,
            amplitude: 1.0,
            readout_dir: &dir0,
        },
        BallastSlotBinding {
            slot: slot7,
            write_detector: &s1_write,
            query_detector: &s1_query,
            amplitude: 0.5,
            readout_dir: &dir1,
        },
    ];
    let card = BallastHeadCard {
        bos_detector: &bos_detector,
        read_gate_detector: &read_gate,
        rail: &rail,
        phi_rad: std::f32::consts::FRAC_PI_4,
        slots: &slots,
    };
    let mut widened = RamHeadWeights::new(&g, 1).unwrap();
    widened.install_ballast_head(0, &card, &gains).unwrap();
    let payload = widened.into_payload().unwrap();
    let mut plan = Qwen35HybridWidenPlan::zero_widen_identity(1, 0, 0, OutputStrategy::CopyUnmodifiedShards);
    plan.attention_payloads.insert(0, Qwen35AttentionPayload::Delta(payload));
    let patch = plan.into_patch_plan(&input).unwrap();
    apply_checkpoint_patch(&input, &output, &patch).unwrap();

    // ═══ read the widened head back out of the written `bf16` shard ═══
    let (qkv_shape, qkv) = phys_tensor(&output, "model.layers.0.linear_attn.in_proj_qkv.weight");
    assert_eq!(qkv_shape, vec![2 * QKV, H], "one added key head widens q, k and v");
    let qkv_rows = phys_rows(&qkv, H);
    let (conv_shape, conv_out) = phys_tensor(&output, "model.layers.0.linear_attn.conv1d.weight");
    assert_eq!(conv_shape, vec![2 * QKV, 1, TAPS]);
    for ch in QKV..2 * QKV {
        assert_eq!(conv_out[ch * TAPS + TAPS - 1], 1.0, "widened taps must stay causal-identity");
        assert!(conv_out[ch * TAPS..ch * TAPS + TAPS - 1].iter().all(|&v| v == 0.0));
    }
    let (z_shape, z) = phys_tensor(&output, "model.layers.0.linear_attn.in_proj_z.weight");
    assert_eq!(z_shape, vec![2 * VDIM, H]);
    let (beta_shape, beta) = phys_tensor(&output, "model.layers.0.linear_attn.in_proj_b.weight");
    assert_eq!(beta_shape, vec![2, H]);
    let (out_shape, out) = phys_tensor(&output, "model.layers.0.linear_attn.out_proj.weight");
    assert_eq!(out_shape, vec![H, 2 * VDIM]);
    let (a_log_shape, a_log) = phys_tensor(&output, "model.layers.0.linear_attn.A_log");
    assert_eq!(a_log_shape, vec![2]);
    let (dt_shape, dt_bias) = phys_tensor(&output, "model.layers.0.linear_attn.dt_bias");
    assert_eq!(dt_shape, vec![2]);
    let (gain_shape, gain) = phys_tensor(&output, "model.layers.0.linear_attn.norm.weight");
    assert_eq!(gain_shape, vec![VDIM], "RMSNormGated gain stays shared per value channel");

    let out_cols: Vec<Vec<f32>> = phys_rows(&out, 2 * VDIM)
        .iter()
        .map(|row| row[VDIM..].to_vec())
        .collect();
    // The physical zero block: only the two private slot lanes own output columns.
    for (i, row) in out_cols.iter().enumerate() {
        for (c, &w) in row.iter().enumerate() {
            let live = c == BALLAST_CARRIER_DIM + slot0.index() || c == BALLAST_CARRIER_DIM + slot7.index();
            assert!(live || w == 0.0, "W_O[{i}][{c}] must be zero unless it is a slot lane");
        }
    }
    let decay = bf16_round(
        (-(f64::from(a_log[1]).exp() * f64::from(dt_bias[1]).exp().ln_1p())).exp() as f32,
    );
    assert_eq!(decay, 1.0, "exp(-exp(A_log)*softplus(dt_bias)) rounds to bf16 1.0");

    let head = PhysDeltaNetHead {
        q: qkv_rows[KDIM..2 * KDIM].to_vec(),
        k: qkv_rows[3 * KDIM..4 * KDIM].to_vec(),
        v: qkv_rows[5 * KDIM..6 * KDIM].to_vec(),
        z: phys_rows(&z, H)[VDIM..2 * VDIM].to_vec(),
        beta: phys_rows(&beta, H)[1].clone(),
        out: out_cols,
        gain,
        decay,
    };
    assert_eq!(head.q.len(), KDIM, "widened head keeps the 128-pin ballast geometry");

    // Tokens carry six independent ±1 detector bits on zero-mean coordinate pairs,
    // so every detector reads ±1 while the unit-mean rail reads exactly +1.
    let token = |bits: [f32; 6]| -> Vec<f32> {
        let mut x = vec![1.0f32; H];
        for (bit, &sign) in bits.iter().enumerate() {
            x[2 * bit] += sign;
            x[2 * bit + 1] -= sign;
        }
        x
    };
    let bos = token([1.0, -1.0, -1.0, -1.0, -1.0, -1.0]);
    let hold = token([-1.0; 6]);
    let read_s0 = token([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0]);
    let read_s1 = token([-1.0, 1.0, -1.0, -1.0, -1.0, 1.0]);
    let write_s0 = token([-1.0, -1.0, 1.0, -1.0, -1.0, -1.0]);
    let write_s1 = token([-1.0, -1.0, -1.0, -1.0, 1.0, -1.0]);
    assert_eq!(phys_dot(&rail, &bos), 1.0);
    assert_eq!(phys_dot(&read_gate, &read_s0), 1.0);
    assert_eq!(phys_dot(&s0_write, &hold), -1.0);

    let mut state = vec![vec![0.0f32; KDIM]; VDIM];

    // (1) BOS latches carrier B with the read gate disarmed: exactly zero residual.
    let (disarmed, _) = head.step(&mut state, &bos);
    assert_eq!(phys_l2(&disarmed), 0.0, "disarmed BOS read must be exact zero");
    assert!(state.iter().flatten().any(|v| *v != 0.0), "BOS must latch the ballast carrier");

    // (2) `1e-2` noise on unqueried pins `[40..60]` of `S_t[:, 16..128]`, ten holds,
    //     then an active read of the still-unwritten `s0`.
    for r in 40..60 {
        for c in 16..KDIM {
            let n = bf16_round(if (r + c) % 2 == 0 { 1e-2 } else { -1e-2 });
            state[r][c] = bf16_round(state[r][c] + n);
        }
    }
    for _ in 0..10 {
        head.step(&mut state, &hold);
    }
    let (miss, miss_ynorm) = head.step(&mut state, &read_s0);
    assert!(
        phys_l2(&miss) < 1e-4,
        "empty-slot read must be suppressed, got {}",
        phys_l2(&miss)
    );
    // The same miss would be amplified 20x+ by any readout touching the carrier block.
    let carrier_energy: f64 = miss_ynorm[..BALLAST_CARRIER_DIM]
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        carrier_energy > 1e-4,
        "the miss must carry real RMSNorm gain that only the zero W_O block suppresses"
    );

    // (3) Write `s0`, five holds, active read of `s0`: a `tan(phi) * amplitude` hit.
    head.step(&mut state, &write_s0);
    for _ in 0..5 {
        head.step(&mut state, &hold);
    }
    let (hit0, _) = head.step(&mut state, &read_s0);
    let norm0 = phys_l2(&hit0);
    let tan_phi = std::f64::consts::FRAC_PI_4.tan();
    let target0 = (tan_phi * 1.0 / (1.0 + (tan_phi * 1.0).powi(2)).sqrt()) * phys_l2(&dir0);
    assert!(
        phys_cosine(&hit0, &dir0) > 0.999,
        "s0 hit must read out along readout_dir_0"
    );
    assert!(
        (norm0 - target0).abs() <= 2e-2,
        "s0 hit gain {norm0:.6} must be {target0:.6}"
    );
    let w_u_top = canonical_basis_subspace("wu_top_8", H, 0..8);
    let leak0 = w_u_top.leakage_norm(&hit0.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
    assert!(leak0 < 1e-5, "s0 hit leaks {leak0:.3e} into W_U_top");

    // (4) The very next step reads unwritten `s1`: no cross-slot bleed from `s0`.
    let (cross, _) = head.step(&mut state, &read_s1);
    assert!(
        phys_l2(&cross) < 1e-4,
        "cross-slot miss must be suppressed, got {}",
        phys_l2(&cross)
    );

    // (5) Write `s1`, read `s1`: amplitude `0.5` scales the same carrier ratio.
    head.step(&mut state, &write_s1);
    let (hit1, _) = head.step(&mut state, &read_s1);
    let target1 = (0.5 / (1.0 + 0.25f64).sqrt()) * phys_l2(&dir1);
    assert!(
        phys_cosine(&hit1, &dir1) > 0.999,
        "s1 hit must read out along readout_dir_1"
    );
    assert!(
        (phys_l2(&hit1) - target1).abs() <= 2e-2,
        "s1 hit gain {:.6} must be {target1:.6}",
        phys_l2(&hit1)
    );
    let leak1 = w_u_top.leakage_norm(&hit1.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
    assert!(leak1 < 1e-5, "s1 hit leaks {leak1:.3e} into W_U_top");

    // (6) Regression for Bug #1: certified inactive detector margins can be strongly
    //     negative (`<= -1`, here `-4.0` on `bos_detector` and sibling `s1_write`) while
    //     `rail · x == 1.0`. Summing detectors linearly before `sigmoid` previously drove
    //     `beta -> 0` and erased active writes; `beta = 32 * rail` keeps `beta == 1.0` while
    //     `SiLU(<= -96) == 0` on `k` and `v` keeps holds exact no-ops.
    let deep_neg_hold = token([-4.0; 6]);
    let deep_neg_write_s0 = token([-4.0, -4.0, 1.0, -4.0, -4.0, -4.0]);
    assert_eq!(phys_dot(&rail, &deep_neg_write_s0), 1.0);
    assert_eq!(phys_dot(&bos_detector, &deep_neg_write_s0), -4.0);
    assert_eq!(phys_dot(&s1_write, &deep_neg_write_s0), -4.0);
    assert_eq!(phys_dot(&s0_write, &deep_neg_write_s0), 1.0);
    assert_eq!(phys_dot(&head.beta, &deep_neg_write_s0), 32.0);

    let mut deep_state = vec![vec![0.0f32; KDIM]; VDIM];
    head.step(&mut deep_state, &bos);
    let latched_snapshot = deep_state.clone();
    head.step(&mut deep_state, &deep_neg_hold);
    assert_eq!(
        deep_state, latched_snapshot,
        "deep-negative hold must leave DeltaNet state bit-for-bit unchanged even at beta == 1.0"
    );
    head.step(&mut deep_state, &deep_neg_write_s0);
    let (deep_hit0, _) = head.step(&mut deep_state, &read_s0);
    assert!(
        phys_cosine(&deep_hit0, &dir0) > 0.999,
        "deep-negative sibling margin write must still read out along readout_dir_0"
    );
    assert!(
        (phys_l2(&deep_hit0) - target0).abs() <= 2e-2,
        "deep-negative sibling margin write gain {:.6} must match {target0:.6}",
        phys_l2(&deep_hit0)
    );
}
