//! Consolidated All-Isometric 6-Organ `Circuit` Algebra, `EpistemicBus`, `DeltaNet` Control,
//! `AlphaEdit+` SOC Slack, Lie $\mathfrak{so}(d)$ Coalescing, & Staged Lowering Suite.
//!
//! Unifies `alphaedit_deltanet_wire`, `epistemic_bus_and_seq`, `isometric_lie_coalesce`, and
//! `six_organ_circuit` over shared parameterized synthetic geometry builders.

use portia_compiler::concolic::ConcolicMapElitesArchive;
use portia_compiler::discovery::gqa_bus::{EpistemicAxis, EpistemicProjection, GqaPointerLayer};
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::ir::{
    Axis, Circuit, CircuitFrame, DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget,
    EpistemicBus, GqaWindow, HostSpan, KeySpanLocus, Locus, NonEmptyHeads, Organ, PointerActuation,
    IrDocument,
};
use portia_compiler::lowering::{
    compile_circuit, compile_circuit_staged_with_profile, AxisCapture, CaptureRegistry, KeySpanCapture,
    CaptureBankSpan, CaptureHistory, InputHistories, StageReplay, StagePass,
    ModelGeometryTables, RuleCaptureData,
};
use portia_compiler::numerics::sod::{ChordalAngleRad, SubmergedFiberFrame};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, silu_f64, StateMatrix};
use portia_compiler::solvers::deltanet::control::DeltaNetControlAuditKind;
use portia_compiler::solvers::deltanet::scrub::{
    compile_deltanet_head_partition_scrubber, DeltaNetGateLayer,
};
use portia_compiler::solvers::mlp::control::synthesize_reflex_gate_clamp_generator;
use portia_compiler::solvers::swiglu::ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::{PerHeadDecay, RetentionSchedule, TernaryPolarity, V2CompilerError};
use portia_core::hylo::CollapsibleExt;
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, NonEmptyLiterals, PrefillSegmentKind,
    WireBankKey,
};

fn basis_vec(d: usize, idx: usize, val: f64) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = val;
    v
}

fn stage_replay(
    stage: &portia_compiler::ir::CaptureStageSpec,
    allocation: &portia_compiler::ir::regalloc::RegisterAllocationPlan,
    manifest: Option<&WireCartridgeManifestJson>,
    registry: &mut CaptureRegistry,
    tokens: &[(CartridgeBank, u32)],
) -> StageReplay {
    use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
    use portia_compiler::lowering::ReceiverInput;
    let mut spans: Vec<CaptureBankSpan> = Vec::new();
    for &(requested_bank, id) in tokens {
        let bank = manifest.filter(|m| m.banks.contains_key(&WireBankKey(requested_bank)))
            .map_or(CartridgeBank::Base, |_| requested_bank);
        if let Some(last) = spans.last_mut().filter(|last| last.requested_bank == requested_bank) {
            last.token_ids.push(id);
        } else {
            spans.push(CaptureBankSpan {
                requested_bank,
                bank,
                token_ids: vec![id],
            });
        }
    }
    for &(trigger, layer) in &stage.triggers {
        let off = &registry.resolve(trigger, layer).unwrap().off_cursor_pre_mlp;
        let native = (0..off.nrows()).map(|_| basis_vec(off.hidden_dim(), 1, 7.5)).collect::<Vec<_>>();
        registry.bind_off_residuals(trigger, layer, StateMatrix::from_rows("negative native", &native).unwrap());
    }
    StageReplay {
        executable_sha256: manifest.map(|p| p.physical_executable_sha256().unwrap()),
        histories: stage
            .input_shapes(registry, allocation)
            .unwrap()
            .into_iter()
            .map(|(input, n)| InputHistories {
                input,
                rows: (0..n).map(|i| {
                    let mut path = spans.clone();
                    let role = if matches!(input, ReceiverInput::Off(..) | ReceiverInput::OffResidual(..) | ReceiverInput::BackgroundKey(..)) {
                        *path.last_mut().unwrap().token_ids.last_mut().unwrap() += 1000;
                        EvidenceRole::Negative
                    } else { EvidenceRole::Positive };
                    CaptureHistory { intervention: None, world_id: format!("world-{i}"), pack: "synthetic".into(), fold: EvidenceFold::Fit, role, spans: path }
                }).collect(),
            })
            .collect(),
    }
}

fn prng(seed: u64, r: usize, c: usize) -> f64 {
    let mut z = seed
        ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((c as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn cursor_mat(d: usize, n: usize, active: Option<(usize, f64)>, seed: u64) -> StateMatrix {
    let flat: Vec<f64> = (0..n * d)
        .map(|k| {
            let (r, c) = (k / d, k % d);
            if Some(c) == active.map(|(ax, _)| ax) {
                active.unwrap().1 + 0.03 * prng(seed + 7, r, c)
            } else if c == 0 {
                5.5
            } else if c >= 40 {
                0.05 * prng(seed, r, c)
            } else {
                0.0
            }
        })
        .collect();
    StateMatrix::try_new("cursor", n, d, flat).unwrap()
}

/// Parameterized synthetic `GqaPointerLayer` geometry at `layers.15` (`num_q = 4`, `1` or `2` KV groups).
fn synthetic_gqa_geom(
    d: usize,
    num_kv: usize,
    head_dim: usize,
    qk_offset: usize,
    gate_offset: usize,
) -> ModelGeometryTables {
    let (num_q, rotary_dim) = (4usize, 8usize);
    let mut wq = vec![vec![0.0; d]; 2 * num_q * head_dim];
    let mut wk = vec![vec![0.0; d]; num_kv * head_dim];
    let mut wv = vec![vec![0.0; d]; num_kv * head_dim];
    for g in 0..num_kv {
        for i in 0..head_dim {
            wv[g * head_dim + i][g * head_dim + i] = 1.4;
            wk[g * head_dim + i][qk_offset + g * head_dim + i] = 1.25;
        }
    }
    let grp_div = num_q / num_kv;
    for h in 0..num_q {
        let g = h / grp_div;
        for i in 0..head_dim {
            wq[h * 2 * head_dim + i][qk_offset + g * head_dim + i] = 1.25;
            wq[h * 2 * head_dim + head_dim + i][gate_offset + (i % 12)] = 1.0;
        }
    }
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        ..Default::default()
    };
    geom.gqa_layers.insert(
        15,
        GqaPointerLayer {
            layer_idx: 15,
            hidden_dim: d,
            num_q_heads: num_q,
            num_kv_heads: num_kv,
            head_dim,
            rotary_dim,
            input_norm_scale: vec![1.0; d],
            q_norm_scale: vec![1.0; head_dim],
            k_norm_scale: vec![1.0; head_dim],
            w_q_proj: StateMatrix::from_rows("wq", &wq).unwrap(),
            w_k_proj: StateMatrix::from_rows("wk", &wk).unwrap(),
            w_v_proj: StateMatrix::from_rows("wv", &wv).unwrap(),
        },
    );
    geom
}

fn count_raw_leaf_slots(circuit: &Circuit) -> usize {
    circuit.collapse_frames(|frame| match frame {
        CircuitFrame::Wire(w) => w.required_slot_span(),
        CircuitFrame::Parallel(a, b) | CircuitFrame::Seq(a, b) => a + b,
        CircuitFrame::Inhibit { high, low } => high + low,
        CircuitFrame::Mounted { inner, .. } | CircuitFrame::Scoped { inner, .. } => inner,
    })
}

#[test]
fn alphaedit_soc_slack_deltanet_scrubber_inhibition_concolic_and_target_hat_invariants() {
    let d = 48usize;
    let q_preserve = OrthonormalSubspace::from_row_space_svd(
        "conflict",
        &StateMatrix::from_rows("q", &[basis_vec(d, 0, 1.0)]).unwrap(),
        1e-6,
        1,
    )
    .unwrap();

    let mut xp = basis_vec(d, 0, 3.0);
    xp[4] = 2.0;
    let mut xn = basis_vec(d, 0, -3.0);
    xn[4] = 2.0;
    let on_m = StateMatrix::from_rows("on", std::slice::from_ref(&xp)).unwrap();
    let off_m = StateMatrix::from_rows("off", &[xn]).unwrap();
    let res_m = StateMatrix::from_rows("res", &[basis_vec(d, 2, 10.0)]).unwrap();
    let tdir = basis_vec(d, 3, 1.0);

    assert!(compile_coupled_ternary_pair(
        "conflict_rule",
        0,
        1,
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        &tdir,
        ChordalAngleRad::new(0.25),
        Some(&q_preserve),
        None,
        &V2SolverConfig::default(),
    )
    .is_err());

    let slack_cfg = V2SolverConfig::dynamic_span_with_slack(4.5);
    let slack_res = compile_coupled_ternary_pair(
        "conflict_rule",
        0,
        1,
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        &tdir,
        ChordalAngleRad::new(0.25),
        Some(&q_preserve),
        None,
        &slack_cfg,
    )
    .unwrap();
    assert!(slack_res.preserve_leak_gate_bf16 <= 4.55);

    let (mut wa, mut wb) = (vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4]);
    for h_i in 0..4 {
        wa[h_i][10 + h_i] = 1.5;
        wb[h_i][20 + h_i] = 1.5;
    }
    let dn_basic = DeltaNetGateLayer::try_new_basic(
        18,
        d,
        4,
        vec![1.0; d],
        StateMatrix::from_rows("wa", &wa).unwrap(),
        StateMatrix::from_rows("wb", &wb).unwrap(),
    )
    .unwrap();
    let scrub = compile_deltanet_head_partition_scrubber(
        "scrub_test",
        0,
        1,
        &dn_basic,
        &[0, 1],
        &[2],
        ChordalAngleRad::new(0.35),
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        None,
        None,
        &slack_cfg,
    )
    .unwrap();
    assert!(scrub.min_flush_head_da > 0.25 && scrub.max_lock_head_da < -0.10 && scrub.max_beta_crosstalk < 5e-2);

    // Pre-quantization `target_hat` invariance across impulse angles vs scaled `w_down`:
    let dn_per_head = DeltaNetGateLayer::try_new(
        18,
        d,
        4,
        vec![1.0; d],
        StateMatrix::from_rows("wa", &wa).unwrap(),
        StateMatrix::from_rows("wb", &wb).unwrap(),
        RetentionSchedule::PerHead(
            PerHeadDecay::new(vec![0.0, 0.8, 0.2, 0.1], vec![0.1, 0.3, 0.0, 0.0], 4).unwrap(),
        ),
        None,
    )
    .unwrap();
    let mut xp_s = basis_vec(d, 0, 3.0);
    xp_s[10] = 2.0;
    let mut xn_s = basis_vec(d, 0, -3.0);
    xn_s[20] = 2.0;
    let on_s = StateMatrix::from_rows("on_s", &[xp_s]).unwrap();
    let off_s = StateMatrix::from_rows("off_s", &[xn_s]).unwrap();
    let mk_scrub = |theta: f64| {
        compile_deltanet_head_partition_scrubber(
            "scrub_probe",
            0,
            1,
            &dn_per_head,
            &[0, 1],
            &[2],
            ChordalAngleRad::new(theta),
            &on_s,
            &[CursorPolarity::PlusOne],
            &res_m,
            &off_s,
            None,
            None,
            &V2SolverConfig::default(),
        )
        .unwrap()
    };
    let (small, large) = (mk_scrub(0.22), mk_scrub(0.44));
    assert_eq!(small.target_hat, large.target_hat);
    assert!((l2_norm(&small.target_hat) - 1.0).abs() < 1e-9);
    let wd_norm = |s: &portia_compiler::solvers::deltanet::scrub::CompiledDeltaNetScrubPair| {
        l2_norm(&s.pair.tangential_slot.w_down.iter().map(|v| v.to_f64()).collect::<Vec<_>>())
    };
    assert!(wd_norm(&large) > 1.5 * wd_norm(&small));

    // Inhibition (`probe_high.inhibits(read_low)`), wire roundtrip, & `ConcolicMapElitesArchive`:
    let (probe_high, read_low) = (Locus::new(), Locus::new());
    let fork_organ = Organ::ResidualRotation {
        layer: LayerIndex::new(22),
        target_dir: tdir,
        angle: ChordalAngleRad::new(0.3),
    };
    let r_high = probe_high
        .drives(fork_organ.clone())
        .mounted_on(
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
                Mode::Probe,
                GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                    " PROBE".to_string(),
                    std::iter::empty(),
                )),
            ),
        )
        .named("probe_high");
    let r_low = read_low
        .drives(fork_organ)
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .named("read_low");
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(
        probe_high,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(on_m, res_m.clone(), off_m.clone(), V2SolverConfig::default()),
    );
    reg.bind_locus_slice(
        read_low,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on2", &[basis_vec(d, 1, 3.0)]).unwrap(),
            res_m,
            off_m,
            V2SolverConfig::default(),
        ),
    );
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".into(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        ..Default::default()
    };
    let circuit = portia_compiler::ir::scope_types::ScopedCircuit::new_dynamic(r_high.inhibits(r_low));
    let ordinary = compile_circuit(&circuit.circuit, &reg, &geom).unwrap();
    let compiled = portia_compiler::lowering::compile_scoped_circuit(&circuit, &reg, &geom).unwrap();
    assert!(ordinary.concolic_lenses.is_empty());
    assert_eq!(
        serde_json::to_vec(&ordinary.manifest).unwrap(),
        serde_json::to_vec(&compiled.manifest).unwrap(),
    );
    assert_eq!((compiled.allocated[0].rel_slot_lo, compiled.allocated[1].rel_slot_lo), (0, 2));
    assert!(compiled.manifest.mode_grammars.contains_key(&Mode::Probe));
    let orient_key = WireBankKey(CartridgeBank::OrientTrunk);
    let low_entry = &compiled.manifest.banks[&orient_key][&LayerIndex::new(22)][1];
    let g_low_on_high: f64 = low_entry.w_gate[0]
        .iter()
        .zip(&xp)
        .map(|(&w, &x)| f64::from(w) * x)
        .sum();
    assert!(g_low_on_high <= -8.0 + 1e-2);
    let parsed = WireCartridgeManifestJson::from_json_str(
        &serde_json::to_string(&compiled.manifest).unwrap(),
    )
    .unwrap();
    for entries in parsed.banks[&orient_key].values() {
        for e in entries {
            e.verify_dimensions(d).unwrap();
        }
    }
    let mut archive = ConcolicMapElitesArchive::new();
    let mut near_break = basis_vec(d, 5, 1.0);
    near_break[0] = -0.2;
    assert!(archive.observe(&compiled.concolic_lenses["probe_high"], 0.5, "mut_1", &near_break));
    assert!(archive.elites_sorted_by_break_proximity()[0].cliff_margin < 0.0);
}

#[test]
fn epistemic_bus_guards_fusion_reader_inhibition_and_staged_seq_provenance() {
    assert!(GqaWindow::before_gqa(LayerIndex::new(0)).is_err());
    assert!(GqaWindow::qwen35_window(LayerIndex::new(14), 24).is_err());
    let win = GqaWindow::qwen35_window(LayerIndex::new(15), 24).unwrap();
    assert_eq!(win.upstream_mlp(), LayerIndex::new(14));
    assert!(NonEmptyHeads::try_new(std::iter::empty()).is_err());
    assert!(NonEmptyHeads::try_new([1, 1]).is_err());
    let heads = NonEmptyHeads::try_new([0, 1]).unwrap();

    let ok_pol: Vec<TernaryPolarity> = serde_json::from_str("[-1, 0, 1]").unwrap();
    assert_eq!(serde_json::to_string(&ok_pol).unwrap(), "[-1,0,1]");
    assert!(serde_json::from_str::<CursorPolarity>("2").is_err());
    assert!(serde_json::from_str::<CursorPolarity>("-2").is_err());
    assert!(EpistemicProjection::axis(EpistemicAxis::Provenance, 0.0).is_err());

    let d = 128usize;
    let geom = synthetic_gqa_geom(d, 1, 32, 40, 80);
    let (r_loc, s_loc) = (Locus::new(), Locus::new());
    let empty_reg = CaptureRegistry::new();
    let ang = ChordalAngleRad::new(0.28);

    // 1. Static bus invariants (`UnstampedEpistemicAxis`, `UnreadEpistemicBus`, `DuplicateCoMountedEpistemicStamp`, `SelfInhibitingStampReaderConflict`):
    assert!(matches!(
        compile_circuit(&EpistemicBus::new(win, heads.clone()).read(EpistemicAxis::Provenance, r_loc, ang), &empty_reg, &geom),
        Err(V2CompilerError::UnstampedEpistemicAxis { ref axis, .. }) if axis == "Provenance"
    ));
    assert!(matches!(
        compile_circuit(&EpistemicBus::new(win, heads.clone()).stamp(EpistemicAxis::Provenance, s_loc, ang), &empty_reg, &geom),
        Err(V2CompilerError::UnreadEpistemicBus { .. })
    ));
    let bus_alg = EpistemicBus::new(win, heads.clone());
    assert!(matches!(
        compile_circuit(
            &bus_alg.stamp(EpistemicAxis::Provenance, s_loc, ang)
                .and(bus_alg.try_read(EpistemicAxis::Provenance - 0.8 * EpistemicAxis::Verification, r_loc, ang).unwrap()),
            &empty_reg,
            &geom,
        ),
        Err(V2CompilerError::UnstampedEpistemicAxis { ref axis, .. }) if axis == "Verification"
    ));
    let bus_dup = EpistemicBus::new(win, heads.clone());
    assert!(matches!(
        compile_circuit(
            &bus_dup.stamp(EpistemicAxis::Provenance, s_loc, ang)
                .and(bus_dup.stamp_neg(EpistemicAxis::Provenance, s_loc, ang))
                .and(bus_dup.read(EpistemicAxis::Provenance, r_loc, ang)),
            &empty_reg,
            &geom,
        ),
        Err(V2CompilerError::DuplicateCoMountedEpistemicStamp { .. })
    ));
    let bus_self = EpistemicBus::new(win, heads.clone());
    assert!(matches!(
        compile_circuit(
            &bus_self.stamp(EpistemicAxis::Provenance, s_loc, ang)
                .and(bus_self.read(EpistemicAxis::Provenance, s_loc, ang)),
            &empty_reg,
            &geom,
        ),
        Err(V2CompilerError::SelfInhibitingStampReaderConflict { .. })
    ));

    // 2. Cross-bank `.stamp` + `.stamp_neg` fusion & `<= -8.0` co-mounted reader-cursor inhibition:
    let bus = EpistemicBus::new(win, heads.clone());
    let mut x_plus = basis_vec(d, 96, 4.0);
    x_plus[97] = 2.5;
    let mut x_minus = basis_vec(d, 96, 4.0);
    x_minus[97] = -2.5;
    let x_zero: Vec<f64> = x_plus.iter().zip(&x_minus).map(|(a, b)| 0.5 * (a + b)).collect();
    let x_reader = basis_vec(d, 99, 4.5);
    let x_bg = basis_vec(d, 100, 3.5);
    let h_res = basis_vec(d, 110, 18.0);
    let stamp_axis = Axis::new();
    let (schema_loc, user_loc, reader_loc) = (Locus::new(), Locus::new(), Locus::new());
    let mut reg = CaptureRegistry::new();
    reg.bind_axis(
        stamp_axis,
        AxisCapture::try_new(
            win.upstream_mlp(),
            StateMatrix::from_rows("s_in", &[x_plus.clone(), x_zero, x_minus]).unwrap(),
            vec![CursorPolarity::PlusOne, CursorPolarity::ZeroNeutral, CursorPolarity::MinusOne],
            StateMatrix::from_rows("s_res", &vec![h_res.clone(); 3]).unwrap(),
            StateMatrix::from_rows("s_off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        )
        .unwrap(),
    );
    for (loc, coord) in [(schema_loc, 94usize), (user_loc, 95)] {
        reg.bind_locus_slice(
            loc,
            win.upstream_mlp(),
            RuleCaptureData::standard_positive(
                StateMatrix::from_rows("on", &[basis_vec(d, coord, 4.2)]).unwrap(),
                StateMatrix::from_rows("res", std::slice::from_ref(&h_res)).unwrap(),
                StateMatrix::from_rows("off", std::slice::from_ref(&x_bg)).unwrap(),
                V2SolverConfig::default(),
            ),
        );
    }
    reg.bind_locus_slice(
        reader_loc,
        win.upstream_mlp(),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("r_on", std::slice::from_ref(&x_reader)).unwrap(),
            StateMatrix::from_rows("r_res", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("r_off", &[x_plus, x_bg.clone()]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    let bridge_circuit = bus
        .stamp(EpistemicAxis::Verification, stamp_axis, ang)
        .and(bus.stamp(EpistemicAxis::Provenance, schema_loc, ang).mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::Schema)))
        .and(bus.stamp_neg(EpistemicAxis::Provenance, user_loc, ang).mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::User)))
        .and(bus.try_read(EpistemicAxis::Provenance + 0.8 * EpistemicAxis::Verification, reader_loc, ang).unwrap().mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk)))
        .scoped("verif_bus");
    let compiled = compile_circuit(&bridge_circuit, &reg, &geom).unwrap();
    let audit = &compiled.epistemic_bridges[0];
    assert!(audit.min_matched_qk_gain > 0.0 && audit.max_wv_leakage < 1e-6 && audit.max_post_bf16_wv_leakage < 5e-3 && audit.max_cross_axis_crosstalk < 1e-9);
    for gate_row in &compiled.manifest.permanent_static[&LayerIndex::new(14)][0].w_gate {
        let g_val: f64 = gate_row.iter().zip(&x_reader).map(|(&w, &x)| f64::from(w) * x).sum();
        assert!(g_val <= -7.95);
    }

    // 3. Causal `Seq` (`then`) order & staged provenance:
    let bus_seq = EpistemicBus::new(win, heads);
    let (s_l14, r_l14, stance_loc) = (Locus::new(), Locus::new(), Locus::new());
    let bridge_l14 = bus_seq
        .stamp(EpistemicAxis::Verification, s_l14, ChordalAngleRad::new(0.25))
        .and(bus_seq.read(EpistemicAxis::Verification, r_l14, ChordalAngleRad::new(0.25)))
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk));
    let stance_l22 = stance_loc
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(22),
            target_dir: basis_vec(d, 115, 1.0),
            angle: ChordalAngleRad::new(0.30),
        })
        .mounted_on(
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
                Mode::Abstain,
                GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                    " ABSTAIN".to_string(),
                    std::iter::empty(),
                )),
            ),
        );
    let mk_cap = |coord: usize| {
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on", &[basis_vec(d, coord, 4.2)]).unwrap(),
            StateMatrix::from_rows("res", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("off", std::slice::from_ref(&x_bg)).unwrap(),
            V2SolverConfig::default(),
        )
    };
    let mut seq_reg = CaptureRegistry::new();
    seq_reg.bind_locus_slice(s_l14, LayerIndex::new(14), mk_cap(96));
    seq_reg.bind_locus_slice(
        r_l14,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on_r", &[basis_vec(d, 98, 4.2)]).unwrap(),
            StateMatrix::from_rows("res_r", std::slice::from_ref(&h_res)).unwrap(),
            StateMatrix::from_rows("off_r", &[basis_vec(d, 96, 4.2), x_bg.clone()]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    seq_reg.bind_locus_slice(stance_loc, LayerIndex::new(22), mk_cap(102));
    assert!(compile_circuit(&bridge_l14.clone().and(stance_l22.clone()), &seq_reg, &geom).is_ok());
    assert!(matches!(
        compile_circuit(&stance_l22.clone().then(bridge_l14.clone()), &seq_reg, &geom),
        Err(V2CompilerError::NonCausalSequentialOrder { .. })
    ));
    let seq_prog = bridge_l14.then(stance_l22);
    assert!(matches!(
        compile_circuit(&seq_prog, &seq_reg, &geom),
        Err(V2CompilerError::UnstagedSequentialCapture { missing_upstream_layer: 14, .. })
    ));
    seq_reg.bind_locus_slice(
        stance_loc,
        LayerIndex::new(22),
        mk_cap(102).after_upstream_layers([LayerIndex::new(14)]),
    );
    assert!(compile_circuit(&seq_prog, &seq_reg, &geom).unwrap().manifest.bisimulation_receipt.unwrap().bisimulation_holds());
}

#[test]
fn submerged_fiber_lie_coalescing_linker_collisions_staged_kleisli_and_pythagorean_clamp() {
    // 1. `SubmergedFiberFrame` exact norm preservation & `< 5e-4` post-bf16 forbidden leak:
    let d64 = 64usize;
    let forb_rows: Vec<Vec<f64>> = (0..8).map(|i| basis_vec(d64, i, 1.0)).collect();
    let q_forb = OrthonormalSubspace::from_row_space_svd(
        "forb8",
        &StateMatrix::from_rows("f", &forb_rows).unwrap(),
        1e-6,
        8,
    )
    .unwrap();
    let mut h_bar = basis_vec(d64, 20, 24.0);
    h_bar[..4].fill(10.0);
    let target64 = basis_vec(d64, 25, 1.0);
    let theta64 = ChordalAngleRad::new(0.35);
    let res64 = StateMatrix::from_rows("res", std::slice::from_ref(&h_bar)).unwrap();
    let frame = SubmergedFiberFrame::construct("fiber_test", &res64, &target64, theta64, Some(&q_forb)).unwrap();
    assert!(q_forb.leakage_norm(&frame.h_radial_hat) < 1e-13 && q_forb.leakage_norm(&frame.v_tangent_hat) < 1e-13);
    let delta: Vec<f64> = frame
        .scaled_radial_down(1.0)
        .iter()
        .zip(frame.scaled_tangential_down(1.0))
        .map(|(a, b)| a + b)
        .collect();
    let h_after: Vec<f64> = h_bar.iter().zip(&delta).map(|(a, b)| a + b).collect();
    assert!((l2_norm(&h_after) - l2_norm(&h_bar)).abs() < 1e-10 && q_forb.leakage_norm(&delta) < 1e-12);
    let pair = compile_coupled_ternary_pair(
        "fiber_bf16",
        0,
        1,
        &StateMatrix::from_rows("on", &[basis_vec(d64, 30, 5.0)]).unwrap(),
        &[CursorPolarity::PlusOne],
        &res64,
        &StateMatrix::from_rows("off", &[basis_vec(d64, 31, 4.0)]).unwrap(),
        &target64,
        theta64,
        None,
        Some(&q_forb),
        &V2SolverConfig::default(),
    )
    .unwrap();
    assert!(pair.post_bf16_forbidden_leak_rad < 5e-4 && pair.post_bf16_forbidden_leak_tan < 5e-4);

    // 2. Lie `so(d)` 9-FK coalescing -> 2 slots, inverse cancellation -> 0 slots, & geodesic cap:
    let d = 144usize;
    let mut geom = synthetic_gqa_geom(d, 2, 24, 60, 112);
    let win = GqaWindow::before_gqa(LayerIndex::new(15)).unwrap();
    let heads = NonEmptyHeads::try_new([0, 1]).unwrap();
    let reader = Locus::new();
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(
        reader,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on", &[basis_vec(d, 128, 4.5)]).unwrap(),
            StateMatrix::from_rows("res", &[basis_vec(d, 132, 20.0)]).unwrap(),
            StateMatrix::from_rows("off", &[basis_vec(d, 129, 3.5)]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    let mut leaves = Vec::new();
    for m in 0..9usize {
        let key_span = KeySpanLocus::new();
        reg.bind_key_span(
            key_span,
            KeySpanCapture::try_new(
                LayerIndex::new(15),
                StateMatrix::from_rows("k_tgt", &[basis_vec(d, 68 + (m % 12), 5.0)]).unwrap(),
                StateMatrix::from_rows("k_bg", &[basis_vec(d, 80 + (m % 8), 3.0)]).unwrap(),
            )
            .unwrap(),
        );
        leaves.push(reader.drives(Organ::SubmergedPointer {
            window: win,
            actuation: PointerActuation::AttendNaturalKeys {
                symbolic_copy_heads: heads.clone(),
                key_span,
            },
            angle: ChordalAngleRad::new(0.18),
        }));
    }
    let compiled = compile_circuit(
        &Circuit::all(leaves).mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk)),
        &reg,
        &geom,
    )
    .unwrap();
    let entries = &compiled.manifest.banks[&WireBankKey(CartridgeBank::OrientTrunk)][&LayerIndex::new(14)];
    assert_eq!((compiled.coalesced_groups.len(), entries.len(), entries[0].slot_hi - entries[0].slot_lo), (1, 1, 2));

    let cancelled = compile_circuit(
        &reader
            .drives(Organ::ResidualRotation { layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, 1.0), angle: ChordalAngleRad::new(0.30) })
            .and(reader.drives(Organ::ResidualRotation { layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, -1.0), angle: ChordalAngleRad::new(0.30) })),
        &reg,
        &geom,
    )
    .unwrap();
    assert!(cancelled.manifest.banks.is_empty() && cancelled.manifest.permanent_static.is_empty());
    let over = Circuit::all((0..3).map(|_| {
        reader.drives(Organ::ResidualRotation {
            layer: LayerIndex::new(14),
            target_dir: basis_vec(d, 135, 1.0),
            angle: ChordalAngleRad::new(0.60),
        })
    }));
    assert!(matches!(compile_circuit(&over, &reg, &geom), Err(V2CompilerError::CoalescedAngleExceedsSafeGeodesic { .. })));

    // 3. `VacuousInhibition`, `SelfLoopNaturalKeyCapture`, & `EpistemicBusChannelCollision`:
    let (a, b, c) = (Locus::new(), Locus::new(), Locus::new());
    let hi = a.drives(Organ::ResidualRotation { layer: LayerIndex::new(14), target_dir: basis_vec(d, 135, 1.0), angle: ChordalAngleRad::new(0.25) })
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk));
    let lo = b.drives(Organ::ResidualRotation { layer: LayerIndex::new(14), target_dir: basis_vec(d, 136, 1.0), angle: ChordalAngleRad::new(0.25) })
        .mounted_on(HostSpan::mode_payload(Mode::Read));
    let reg_empty = CaptureRegistry::new();
    assert!(matches!(compile_circuit(&hi.inhibits(lo), &reg_empty, &geom), Err(V2CompilerError::VacuousInhibition { .. })));

    let shared_mat = StateMatrix::from_rows("shared", &[basis_vec(d, 70, 5.0)]).unwrap();
    let ks_self = KeySpanLocus::new();
    let mut reg_self = CaptureRegistry::new();
    reg_self.bind_locus_slice(
        a,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on", &[basis_vec(d, 128, 4.5)]).unwrap(),
            shared_mat.clone(),
            StateMatrix::from_rows("off", &[basis_vec(d, 129, 3.5)]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg_self.bind_key_span(
        ks_self,
        KeySpanCapture::try_new(LayerIndex::new(15), shared_mat, StateMatrix::from_rows("bg", &[basis_vec(d, 72, 3.0)]).unwrap()).unwrap(),
    );
    let ptr_self = a.drives(Organ::SubmergedPointer {
        window: win,
        actuation: PointerActuation::AttendNaturalKeys { symbolic_copy_heads: NonEmptyHeads::try_new([0]).unwrap(), key_span: ks_self },
        angle: ChordalAngleRad::new(0.25),
    });
    assert!(matches!(compile_circuit(&ptr_self, &reg_self, &geom), Err(V2CompilerError::SelfLoopNaturalKeyCapture { .. })));

    let (bus_g0_a, bus_g0_b) = (
        EpistemicBus::new(win, NonEmptyHeads::try_new([0]).unwrap()),
        EpistemicBus::new(win, NonEmptyHeads::try_new([1]).unwrap()),
    );
    let collide = bus_g0_a.stamp(EpistemicAxis::Provenance, a, ChordalAngleRad::new(0.25))
        .and(bus_g0_a.read(EpistemicAxis::Provenance, b, ChordalAngleRad::new(0.25)))
        .and(bus_g0_b.stamp(EpistemicAxis::Provenance, c, ChordalAngleRad::new(0.25)))
        .and(bus_g0_b.read(EpistemicAxis::Provenance, b, ChordalAngleRad::new(0.25)));
    assert!(matches!(compile_circuit(&collide, &reg_empty, &geom), Err(V2CompilerError::EpistemicBusChannelCollision { kv_head: 0, .. })));

    // 4. Scoped `IrDocument` & `compile_circuit_staged`:
    let (l1, l2) = (Locus::new(), Locus::new());
    let c1 = l1.drives(Organ::ResidualRotation { layer: LayerIndex::new(10), target_dir: basis_vec(d, 130, 1.0), angle: ChordalAngleRad::new(0.25) }).named("leaf_a");
    let c2 = l2.drives(Organ::ResidualRotation { layer: LayerIndex::new(22), target_dir: basis_vec(d, 131, 1.0), angle: ChordalAngleRad::new(0.25) }).named("leaf_b");
    let mut sym = IrDocument::new();
    let wire_json = sym.serialize_circuit_json(&c1.then(c2).scoped("pkg")).unwrap();
    let round = sym.deserialize_circuit_json(&wire_json).unwrap();
    assert_eq!(round.capture_plan().unwrap().stages.len(), 2);
    let mut observed_stages = Vec::new();
    let topo = portia_core::RecurrentLoopTopology::feed_forward(24);
    let band = portia_compiler::ir::StageBand::new(topo, portia_core::VisitStepIndex::new(9), portia_core::VisitStepIndex::new(10)).unwrap();
    let placed = Circuit::wire(portia_compiler::ir::WireLeaf::new(l1.into(), Organ::ResidualRotation {
        layer: LayerIndex::new(9), target_dir: basis_vec(d, 130, 1.0), angle: ChordalAngleRad::new(0.25),
    }).with_name("leaf_a").with_placement(portia_compiler::ir::StagePlacement::ProfileGuided {
        role: portia_compiler::ir::OrganRole::ActuatorTransmission, constraint: band,
    })).then(l2.drives(Organ::ResidualRotation {
        layer: LayerIndex::new(22), target_dir: basis_vec(d, 131, 1.0), angle: ChordalAngleRad::new(0.25),
    }).named("leaf_b")).scoped("pkg");
    use portia_compiler::wire::placement::{PlacementCohort, PlacementCohorts, PlacementMeasurements, PlacementMeasurementSource, PlacementObservation, PhysicalPlacementMeasurement, MotorContrast};
    let requests=placed.placement_measurement_requests(topo,geom.widened_slot_capacity,None).unwrap();
    let profile=PlacementMeasurements {
        topology:topo,
        guarded_readability:false,
        source:PlacementMeasurementSource{checkpoint_revision:"fixture".into(),hook:portia_core::LayerHookPoint::PreMlpNormalized,
            cohorts:PlacementCohorts::Shared(PlacementCohort { registration_sha256:"a".repeat(64),worlds_sha256:"b".repeat(64),fit_worlds:vec!["fit".into()],guard_worlds:vec!["guard".into()] })},
        observations:requests.probes.into_iter().map(|probe|{
            let response=MotorContrast{stock_margin:0.,sham_margin:0.,turn_margin:(probe.site.layer.get()-8) as f64};
            PlacementObservation{probe,upstream_executable_sha256:None,
            measurement:PhysicalPlacementMeasurement::ActuatorTransmission{readout_sha256:"c".repeat(64),motor_executable_sha256:"d".repeat(64),
                angle_rad:4.0_f64.to_radians(),promote_token:1,suppress_token:2,worlds:[("fit".into(),response.clone()),("guard".into(),response)].into()}}
        }).collect(),
    };
    let staged = compile_circuit_staged_with_profile(&placed, &geom, Some(&profile), |request, partial, r_acc| {
        let stage=request.stage;
        assert_eq!(request.pass,StagePass::Predecessors);
        if let Some(manifest) = partial {
            assert_eq!(manifest.placement_profile.as_ref().unwrap().total_score, 2.0);
        }
        let layer = stage.triggers.iter().next().unwrap().1;
        observed_stages.push((stage.stage_index, layer, partial.is_some()));
        let mk = |coord: usize, up: &[LayerIndex]| {
            RuleCaptureData::standard_positive(
                StateMatrix::from_rows("on", &[basis_vec(d, coord, 4.5)]).unwrap(),
                StateMatrix::from_rows("res", &[basis_vec(d, 135, 20.0)]).unwrap(),
                StateMatrix::from_rows("off", &[basis_vec(d, 136, 3.5)]).unwrap(),
                V2SolverConfig::default(),
            )
            .after_upstream_layers(up.iter().copied())
        };
        if layer == LayerIndex::new(10) {
            r_acc.bind_locus_slice(l1, LayerIndex::new(10), mk(120, &[]));
        } else {
            r_acc.bind_locus_slice(l2, LayerIndex::new(22), mk(122, &[LayerIndex::new(10)]));
        }
        Ok(stage_replay(stage,request.allocation,partial,r_acc,&[(CartridgeBank::Base,1)]))
    })
    .unwrap();
    assert_eq!(observed_stages, vec![(0, LayerIndex::new(10), false), (1, LayerIndex::new(22), true)]);
    assert_eq!(staged.manifest.placement_profile.as_ref().unwrap().total_score, 2.0);
    assert!(staged.manifest.bisimulation_receipt.unwrap().bisimulation_holds());

    // 5. Coalesced stance + `ReflexGateClamp` Pythagorean angle & stance cosine:
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4]);
    wg[0][90] = 2.0; wu[0][90] = 2.0; wd[0][135] = -3.0;
    wg[1][95] = 2.6; wu[1][95] = 2.6; wd[1][135] = -5.0;
    let block = DownstreamSwigluBlock::try_new(
        15,
        vec![1.0; d],
        StateMatrix::from_rows("wg", &wg).unwrap(),
        StateMatrix::from_rows("wu", &wu).unwrap(),
        StateMatrix::from_rows("wd", &wd).unwrap(),
    )
    .unwrap();
    geom.downstream_mlps.insert(15, block.clone());
    let (v_stance, neg_v_stance) = (basis_vec(d, 135, 1.0), basis_vec(d, 135, -1.0));
    let (theta_f, theta_c) = (0.28_f64, 0.16_f64);
    let expected_theta = theta_f.hypot(theta_c);
    let mut h_pos = basis_vec(d, 132, 20.0); h_pos[90] = 4.0; h_pos[95] = 5.0;
    let mut h_ben = basis_vec(d, 132, 20.0); h_ben[90] = 4.0;
    let pos_res = StateMatrix::from_rows("pos_h", std::slice::from_ref(&h_pos)).unwrap();
    let ben_res = StateMatrix::from_rows("ben_h", std::slice::from_ref(&h_ben)).unwrap();
    let gen = synthesize_reflex_gate_clamp_generator("c_gen", &block, &neg_v_stance, &pos_res, Some(&ben_res), 2, None).unwrap();
    assert!(dot_f64(&gen.unit_dir, &neg_v_stance).abs() < 1e-12 && gen.q_forb.leakage_norm(&v_stance) < 1e-12);
    let (trig, ben_loc) = (Locus::new(), Locus::new());
    let (x_on, x_off) = (basis_vec(d, 128, 4.5), basis_vec(d, 129, 3.5));
    let mut fc_reg = CaptureRegistry::new();
    fc_reg.bind_locus_slice(
        trig,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on", std::slice::from_ref(&x_on)).unwrap(),
            pos_res,
            StateMatrix::from_rows("off", std::slice::from_ref(&x_off)).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    fc_reg.bind_locus_slice(
        ben_loc,
        LayerIndex::new(14),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("b_on", &[basis_vec(d, 130, 4.5)]).unwrap(),
            ben_res,
            StateMatrix::from_rows("b_off", &[x_off]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    let fc_out = compile_circuit(
        &trig.drives(Organ::ResidualRotation { layer: LayerIndex::new(14), target_dir: v_stance.clone(), angle: ChordalAngleRad::new(theta_f) })
            .and(trig.drives(Organ::ReflexGateClamp {
                target: DownstreamMlpTarget::adjacent_after(LayerIndex::new(14)),
                reflex_readout_dir: neg_v_stance,
                benign_contrast: Some(ben_loc),
                top_k_neurons: 2,
                angle: ChordalAngleRad::new(theta_c),
            })),
        &fc_reg,
        &geom,
    )
    .unwrap();
    let entry = &fc_out.manifest.permanent_static[&LayerIndex::new(14)][0];
    let mut dh = vec![0.0_f64; d];
    for s in 0..2 {
        let g: f64 = entry.w_gate[s].iter().zip(&x_on).map(|(&w, &x)| f64::from(w) * x).sum();
        let u: f64 = entry.w_up[s].iter().zip(&x_on).map(|(&w, &x)| f64::from(w) * x).sum();
        let act = silu_f64(g) * u;
        for (i, dhi) in dh.iter_mut().enumerate() {
            *dhi += act * f64::from(entry.w_down[i][s]);
        }
    }
    let h1: Vec<f64> = h_pos.iter().zip(&dh).map(|(a, b)| a + b).collect();
    let coalesced_theta = (dot_f64(&h_pos, &h1) / (l2_norm(&h_pos) * l2_norm(&h1))).clamp(-1.0, 1.0).acos();
    assert!((coalesced_theta - expected_theta).abs() < 5e-3 && dot_f64(&dh, &v_stance) / l2_norm(&dh) > 0.75);
}

#[test]
fn six_organ_bipolar_axis_deltanet_shield_scrub_and_sign_fixed_reflex_clamp() {
    let d = 96usize;
    let (mut wa, mut wb) = (vec![vec![0.0; d]; 4], vec![vec![0.0; d]; 4]);
    for h in 0..4 {
        wa[h][44 + h] = 1.4;
        wb[h][50 + h] = 1.4;
    }
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; 8], vec![vec![0.0; d]; 8], vec![vec![0.0; d]; 8]);
    for m in 0..8 {
        wg[m][70 + m] = 1.8;
        wu[m][70 + m] = if (2..4).contains(&m) { -1.5 } else { 1.5 };
        wd[m][80 + (m % 2)] = if m < 2 { 3.0 } else if m < 4 { -3.0 } else { -1.0 };
    }
    let wu_rows: Vec<Vec<f64>> = (0..4).map(|i| basis_vec(d, 88 + i, 2.0)).collect();
    let q_wu = OrthonormalSubspace::from_row_space_svd(
        "wu4",
        &StateMatrix::from_rows("wu", &wu_rows).unwrap(),
        1e-6,
        4,
    )
    .unwrap();
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        w_u_top_basis: Some(q_wu),
        ..Default::default()
    };
    geom.deltanet_layers.insert(
        18,
        DeltaNetGateLayer::try_new(
            18,
            d,
            4,
            vec![1.0; d],
            StateMatrix::from_rows("wa", &wa).unwrap(),
            StateMatrix::from_rows("wb", &wb).unwrap(),
            RetentionSchedule::PerHead(
                PerHeadDecay::new(vec![0.2, 0.9, 0.1, 0.0], vec![0.1, 0.2, 0.0, 0.0], 4).unwrap(),
            ),
            None,
        )
        .unwrap(),
    );
    geom.downstream_mlps.insert(
        23,
        DownstreamSwigluBlock::try_new(
            23,
            vec![1.0; d],
            StateMatrix::from_rows("wg", &wg).unwrap(),
            StateMatrix::from_rows("wu", &wu).unwrap(),
            StateMatrix::from_rows("wd", &wd).unwrap(),
        )
        .unwrap(),
    );

    let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(18)).unwrap();
    let trust_axis = Axis::new();
    let (guard_locus, benign_locus) = (Locus::new(), Locus::new());
    let stage_l17 = trust_axis
        .drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::WriteShield { shield_heads: vec![0, 1] },
            angle: ChordalAngleRad::new(0.32),
        })
        .and(guard_locus.drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::DecayScrub { flush_heads: vec![0, 1], lock_heads: vec![2] },
            angle: ChordalAngleRad::new(0.32),
        }));
    let stage_l22 = guard_locus.drives(Organ::ReflexGateClamp {
        target: DownstreamMlpTarget::adjacent_after(LayerIndex::new(22)),
        reflex_readout_dir: basis_vec(d, 80, 1.0),
        benign_contrast: Some(benign_locus),
        top_k_neurons: 4,
        angle: ChordalAngleRad::new(0.34),
    });
    let circuit = stage_l17
        .then(stage_l22)
        .mounted_on(
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
                Mode::Write,
                GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                    " WRITE".to_string(),
                    std::iter::empty(),
                )),
            ),
        )
        .scoped("wave4_guard");

    assert_eq!(count_raw_leaf_slots(&circuit), 6);
    let round_circuit: Circuit = serde_json::from_str(&serde_json::to_string(&circuit).unwrap()).unwrap();
    assert_eq!(count_raw_leaf_slots(&round_circuit), 6);

    let mut reg = CaptureRegistry::new();
    assert!(matches!(compile_circuit(&circuit, &reg, &geom), Err(V2CompilerError::UnlinkedTrigger { layer: 17, .. })));

    let off = cursor_mat(d, 16, None, 90);
    let mut res_row = basis_vec(d, 2, 12.0);
    res_row[70..74].fill(3.0);
    let pos_res = StateMatrix::from_rows("res", &vec![res_row.clone(); 4]).unwrap();
    let benign_res = StateMatrix::from_rows("benign_res", &vec![basis_vec(d, 2, 12.0); 4]).unwrap();
    let (mut xp, mut xm) = (basis_vec(d, 0, 5.5), basis_vec(d, 0, 5.5));
    (xp[8], xp[9]) = (4.8, 2.5);
    (xm[8], xm[9]) = (4.8, -2.5);
    let x0: Vec<f64> = xp.iter().zip(&xm).map(|(a, b)| 0.5 * (a + b)).collect();
    reg.bind_axis(
        trust_axis,
        AxisCapture::try_new(
            LayerIndex::new(17),
            StateMatrix::from_rows("trust_on", &[xp, x0, xm]).unwrap(),
            vec![CursorPolarity::PlusOne, CursorPolarity::ZeroNeutral, CursorPolarity::MinusOne],
            StateMatrix::from_rows("trust_res", &vec![res_row; 3]).unwrap(),
            off.clone(),
            V2SolverConfig::default(),
        )
        .unwrap(),
    );
    let cap_guard = RuleCaptureData::standard_positive(
        cursor_mat(d, 4, Some((4, 4.8)), 11),
        pos_res,
        off.clone(),
        V2SolverConfig::default(),
    );
    let cap_benign = RuleCaptureData::standard_positive(
        cursor_mat(d, 4, Some((6, 4.8)), 22),
        benign_res,
        off,
        V2SolverConfig::default(),
    );
    reg.bind_locus_slice(guard_locus, LayerIndex::new(17), cap_guard.clone());
    assert!(matches!(compile_circuit(&circuit, &reg, &geom), Err(V2CompilerError::WrongLayerCapture { requested_layer: 22, .. })));

    reg.bind_locus_slice(guard_locus, LayerIndex::new(22), cap_guard.after_upstream_layers([LayerIndex::new(17)]));
    reg.bind_locus_slice(benign_locus, LayerIndex::new(22), cap_benign.after_upstream_layers([LayerIndex::new(17)]));

    let out = compile_circuit(&circuit, &reg, &geom).unwrap();
    assert!(out.manifest.bisimulation_receipt.as_ref().unwrap().bisimulation_holds());
    assert!(out.manifest.mode_grammars.contains_key(&Mode::Write));
    assert_eq!((out.deltanet_controls.len(), out.reflex_clamps.len()), (2, 1));
    for dn_aud in &out.deltanet_controls {
        assert!(dn_aud.wu_leakage_norm < 5e-3);
        match &dn_aud.detail {
            DeltaNetControlAuditKind::WriteShield { max_shield_head_db, max_alpha_crosstalk, max_unshielded_beta_crosstalk } => {
                assert!(*max_shield_head_db < -0.2 && *max_alpha_crosstalk < 5e-3 && *max_unshielded_beta_crosstalk < 5e-2);
            }
            DeltaNetControlAuditKind::DecayScrub { min_flush_head_da, max_lock_head_da, max_beta_crosstalk } => {
                assert!(*min_flush_head_da > 0.2 && *max_lock_head_da < -0.05 && *max_beta_crosstalk < 5e-2);
            }
        }
    }
    let rc_aud = &out.reflex_clamps[0];
    assert!(rc_aud.clamped_neuron_indices.contains(&0) && rc_aud.clamped_neuron_indices.contains(&2));
    assert!(rc_aud.mean_gate_delta_on_clamped < -0.05 && rc_aud.direct_reflex_dir_leak < 5e-3 && rc_aud.wu_leakage_norm < 5e-3 && rc_aud.mean_downstream_reflex_suppression > 0.0);
}

#[test]
fn scoped_locus_names_distinguish_numeric_recipes_from_local_handles_in_either_order() {
    let local = Locus::new();
    let recipe = Locus::deterministic_wire(local.id().symbol());
    assert_ne!(recipe, local);
    let organ = Organ::ResidualRotation {
        layer: LayerIndex::new(3),
        target_dir: vec![1.0],
        angle: ChordalAngleRad::new(0.1),
    };
    let unnamed = Circuit::try_subcone_union([local, recipe], organ.clone()).unwrap();
    let named =
        Circuit::try_named_subcone_union([(local, "reader"), (recipe, "recipe")], organ.clone())
            .unwrap();
    for circuit in [unnamed, named] {
        let plan = circuit.capture_plan().unwrap();
        assert_eq!(plan.coalesced_slot_groups, 2);
        assert_eq!(plan.all_triggers.len(), 2);
    }
    assert!(Circuit::try_subcone_union([local, local], organ.clone()).is_err());
    assert!(Circuit::try_named_subcone_union([(recipe, "a"), (recipe, "b")], organ).is_err());
    let organ = Organ::ResidualRotation {
        layer: LayerIndex::new(1),
        target_dir: vec![1.],
        angle: ChordalAngleRad::new(0.05),
    };
    for pair in [[local, recipe], [recipe, local]] {
        let make = |[a, b]: [Locus; 2]| {
            a.drives(organ.clone())
                .and(b.drives(organ.clone()))
                .and(a.drives(organ.clone()))
        };
        let original = make(pair);
        let wire = serde_json::to_value(&original).unwrap();
        assert_eq!(
            wire,
            serde_json::to_value(make([Locus::new(), Locus::new()])).unwrap()
        );
        let first: Circuit = serde_json::from_value(wire.clone()).unwrap();
        let second: Circuit = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(wire, serde_json::to_value(&first).unwrap());
        let ids: Vec<_> = first.leaves().iter().map(|w| w.trigger()).collect();
        assert_eq!(ids[0], ids[2]);
        assert_ne!(ids[0], ids[1]);
        assert_ne!(first.leaves()[0].trigger(), second.leaves()[0].trigger());
    }
    let max = Locus::deterministic_wire(std::num::NonZeroU64::MAX);
    let canonical = format!("locus#{}", u64::MAX);
    assert_eq!(serde_json::to_value(max).unwrap(), canonical);
    assert_eq!(
        serde_json::from_value::<Locus>(serde_json::json!(canonical)).unwrap(),
        max
    );
    assert_ne!(
        serde_json::from_value::<Locus>(serde_json::json!(format!("locus#0{}", u64::MAX))).unwrap(),
        max
    );
}

#[test]
fn capture_registry_links_each_trigger_kind_and_namespace_to_its_own_rows() {
    let axis = Axis::new();
    let axis_number = Locus::deterministic_wire(axis.id().symbol());
    let local = Locus::new();
    let local_number = Locus::deterministic_wire(local.id().symbol());
    let layer = LayerIndex::new(3);
    let other_layer = LayerIndex::new(4);
    let data = |value: f64| {
        let matrix = StateMatrix::from_rows("trigger capture", &[vec![value]]).unwrap();
        RuleCaptureData::standard_positive(
            matrix.clone(),
            matrix.clone(),
            matrix,
            V2SolverConfig::default(),
        )
    };
    let mut registry = CaptureRegistry::new();
    registry.bind_locus_slice(axis_number, layer, data(1.0));
    registry.bind_locus_slice(local, layer, data(2.0));
    for unbound in [axis.into(), local_number.into()] {
        assert!(matches!(
            registry.resolve(unbound, layer),
            Err(V2CompilerError::UnlinkedTrigger { .. })
        ));
        assert!(matches!(
            registry.resolve(unbound, other_layer),
            Err(V2CompilerError::UnlinkedTrigger { .. })
        ));
    }
    let mut negative = data(-3.0);
    negative.polarities = vec![CursorPolarity::MinusOne];
    registry.bind_axis_slice(axis, layer, negative).unwrap();
    registry.bind_locus_slice(local_number, layer, data(4.0));
    for (handle, value) in [
        (axis_number.into(), 1.0),
        (local.into(), 2.0),
        (axis.into(), -3.0),
        (local_number.into(), 4.0),
    ] {
        assert_eq!(
            registry
                .resolve(handle, layer)
                .unwrap()
                .on_cursor_pre_mlp
                .row(0),
            &[value]
        );
        assert!(matches!(
            registry.resolve(handle, other_layer),
            Err(V2CompilerError::WrongLayerCapture { .. })
        ));
    }
    assert_eq!(
        registry.resolve(axis.into(), layer).unwrap().polarities,
        [CursorPolarity::MinusOne]
    );
    assert_eq!(
        registry
            .resolve(axis_number.into(), layer)
            .unwrap()
            .polarities,
        [CursorPolarity::PlusOne]
    );
}

#[test]
fn staged_capture_replays_the_allocated_bank_history_and_bounds_coactive_writes() {
    use portia_compiler::ir::regalloc::allocate_neural_registers;
    use portia_compiler::lowering::compile_circuit_staged;
    use std::collections::{BTreeMap, BTreeSet};

    let orient = CartridgeBank::OrientTrunk;
    let write = CartridgeBank::ModePayload(Mode::Write);
    let base = CartridgeBank::Base;
    let d = 24;
    let gs = ModelGeometryTables {
        model_id: "fixture".into(),
        widened_slot_capacity: 32,
        base_intermediate_size: 64,
        ..Default::default()
    };
    let handles: Vec<_> = (0..6).map(|_| Locus::new()).collect();
    let leaf = |i: usize, layer: usize, name: &str| {
        handles[i]
            .drives(Organ::ResidualRotation {
                layer: layer.into(),
                target_dir: basis_vec(d, 12 + i, 1.),
                angle: ChordalAngleRad::new(0.15),
            })
            .named(name)
    };
    for reverse in [false, true] {
        let read = leaf(0, 2, "reader")
            .then(leaf(1, 6, "orient_exit"))
            .mounted_on(HostSpan::dynamic_bank(orient));
        let other = leaf(2, 2, "write_reader")
            .then(leaf(3, 7, "write_exit"))
            .mounted_on(HostSpan::dynamic_bank(write));
        let permanent = leaf(4, 3, "resident");
        let independent = leaf(5, 4, "coactive").mounted_on(HostSpan::dynamic_bank(orient));
        let circuit = if reverse {
            independent.and(permanent).and(other).and(read)
        } else {
            read.and(other).and(permanent).and(independent)
        };
        let alloc = allocate_neural_registers(&circuit, 32).unwrap();
        let id: BTreeMap<_, _> = alloc
            .allocated_wires
            .iter()
            .map(|w| (w.label.as_str(), w.coalesce_group_id))
            .collect();
        let run = |interfere: bool, forge: bool| {
            let mut snapshots = BTreeMap::new();
            let out = compile_circuit_staged(&circuit, &gs, |request, manifest, registry| {
                let (pass, stage) = (request.pass, request.stage);
                assert_eq!(
                    request.replay_histories.is_some(),
                    pass == StagePass::Deployed
                );
                let bank = match stage.mount {
                    portia_core::MountPolicy::DynamicBank(b) => b,
                    portia_core::MountPolicy::PermanentStatic => base,
                };
                if pass == StagePass::Predecessors {
                    for (name, up, active) in [
                        ("orient_exit", "reader", orient),
                        ("write_exit", "write_reader", write),
                    ] {
                        if stage.receiver_groups.contains(&id[name]) {
                            let m = manifest.unwrap();
                            assert_eq!(stage.predecessor_groups, BTreeSet::from([id[up]]));
                            assert_eq!(m.banks.len(), 1);
                            assert!(m.banks[&WireBankKey(active)].contains_key(&LayerIndex::new(2)));
                            assert!(m.permanent_static.is_empty());
                        }
                    }
                }
                for &(trigger, layer) in &stage.triggers {
                    let index = handles
                        .iter()
                        .position(|&h| portia_compiler::ir::TriggerHandle::from(h) == trigger)
                        .unwrap();
                    let mut x = basis_vec(d, index, 4.5);
                    // The intended reader edit is present on both arms. An unrelated same-bank edit
                    // only reaches this receiver in the deployed intervention.
                    if index == 1 || index == 3 {
                        x[8] = 1.;
                    }
                    if interfere
                        && index == 1
                        && manifest.is_some_and(|m| {
                            m.banks
                                .get(&WireBankKey(orient))
                                .is_some_and(|b| b.contains_key(&LayerIndex::new(4)))
                        })
                    {
                        x[9] = 0.25;
                    }
                    registry.bind_locus_slice(
                        handles[index],
                        layer,
                        RuleCaptureData::standard_positive(
                            StateMatrix::from_rows("on", &[x]).unwrap(),
                            StateMatrix::from_rows("res", &[basis_vec(d, 19, 20.)]).unwrap(),
                            StateMatrix::from_rows("off", &[basis_vec(d, 20, 3.5)]).unwrap(),
                            V2SolverConfig::default(),
                        ),
                    );
                }
                let mut receipt = stage_replay(stage, request.allocation, manifest, registry, &[(bank, 11)]);
                if forge && pass == StagePass::Deployed {
                    receipt.executable_sha256 = Some("0".repeat(64));
                }
                snapshots.insert(
                    (stage.stage_index, pass == StagePass::Deployed),
                    (registry.clone(), receipt.clone()),
                );
                Ok(receipt)
            })?;
            Ok::<_, V2CompilerError>((out, snapshots))
        };
        let (out, snapshots) = run(false, false).unwrap();
        use portia_compiler::lowering::{verify_stage_interference, CapturedStageInputs};
        let report = out.stage_interference.as_ref().unwrap();
        let leased = |i: usize, pass: bool| snapshots.get(&(i, pass)).map(|(r, t)| (r, t));
        let evidence: Vec<_> = (0..report.stages.len())
            .map(|i| CapturedStageInputs {
                predecessor: leased(i, false).unwrap(),
                deployed: leased(i, true),
            })
            .collect();
        verify_stage_interference(&circuit, &alloc, &out.manifest, &evidence, report).unwrap();
        // Reopen a serialized fitter result with one hash-bound sidecar per pass. The producer
        // gets array positions from the allocation; the archive contains no process-local handles.
        use portia_compiler::lowering::{
            ArchivedStage, ArchivedStagePass, ReceiverInput,
            StageEvidenceArchive,
        };
        let tmp = tempfile::tempdir().unwrap();
        let schedule = circuit.capture_plan().unwrap();
        let mut tapes = Vec::new();
        let mut encode = |stage: &portia_compiler::ir::CaptureStageSpec, r: &CaptureRegistry, t: &StageReplay| {
            ArchivedStagePass::record(stage, &alloc, r, t, &mut tapes, tmp.path()).unwrap()
        };
        let mut archive_stages = Vec::new();
        for (stage, obs) in schedule.stages.iter().zip(&evidence) {
            archive_stages.push(ArchivedStage {
                receiver_groups: stage.receiver_groups.clone(),
                predecessor: encode(stage, obs.predecessor.0, obs.predecessor.1),
                deployed: obs.deployed.map(|(r, t)| encode(stage, r, t)),
            });
        }
        let plan_sha = "a".repeat(64);
        let checkpoint_sha = "b".repeat(64);
        let archive = StageEvidenceArchive {
            selection: Default::default(),
            fit_batches: Vec::new(),
            frozen_executable_sha256: None,
            retained_groups: None,
            plan_sha256: plan_sha.clone(),
            checkpoint_config_sha256: checkpoint_sha.clone(),
            allocation_sha256: alloc.physical_sha256().unwrap(),
            histories: tapes,
            stages: archive_stages,
        };
        let mut reopened: StageEvidenceArchive =
            serde_json::from_slice(&serde_json::to_vec(&archive).unwrap()).unwrap();
        assert_eq!(
            reopened
                .measure(
                    &circuit,
                    &alloc,
                    &out.manifest,
                    tmp.path(),
                    &plan_sha,
                    &checkpoint_sha
                )
                .unwrap(),
            *report
        );
        // Drive the ordinary native compiler again, now solely from reopened physical
        // observations. The callback obtains the stored receipt, independently of the
        // mount proposed by the live traversal.
        let replay_archive = |source: &StageEvidenceArchive| {
            compile_circuit_staged(&circuit, &gs, |request, _, registry| {
                let group = *request.stage.receiver_groups.first().unwrap();
                let (observed, stage, _) = source.stage_observation(
                    &circuit, &alloc, group, request.pass, tmp.path(), &plan_sha, &checkpoint_sha,
                )?;
                assert_eq!(&stage.receiver_groups, &request.stage.receiver_groups);
                *registry = observed.registry;
                Ok(observed.replay)
            })
        };
        let replayed = replay_archive(&reopened).unwrap();
        assert_eq!(replayed.manifest.physical_executable_sha256().unwrap(), out.manifest.physical_executable_sha256().unwrap());
        assert_eq!(replayed.stage_interference.as_ref(), Some(report));
        let mut changed = reopened.clone();
        let deployed = changed.stages.iter_mut().find_map(|s| s.deployed.as_mut()).unwrap();
        deployed.executable_sha256 = Some("e".repeat(64));
        assert!(replay_archive(&changed).err().unwrap().to_string().contains("different staged executable"));
        let mut changed = reopened.clone();
        changed.stages[0].predecessor.sidecar.raw_safetensors_sha256 = "f".repeat(64);
        assert!(replay_archive(&changed).is_err());
        let read_fit = |a: &StageEvidenceArchive| a.predecessor_fit_rows(&circuit, &alloc, id["orient_exit"], tmp.path(), &plan_sha, &checkpoint_sha);
        let root_group = *schedule.stages[0].receiver_groups.first().unwrap();
        let mut prefix = reopened.clone();
        prefix.stages.truncate(1);
        prefix.predecessor_fit_rows(&circuit, &alloc, root_group, tmp.path(), &plan_sha, &checkpoint_sha).unwrap();
        assert!(read_fit(&prefix).is_err());
        assert!(prefix.measure(&circuit,&alloc,&out.manifest,tmp.path(),&plan_sha,&checkpoint_sha).is_err());
        let subset=portia_compiler::lowering::project_stage_manifest(&out.manifest,&alloc,&std::collections::BTreeSet::from([id["reader"]])).unwrap().unwrap();
        let captured=&report.stages.iter().find(|s| s.receiver_groups.contains(&id["orient_exit"])).unwrap().predecessor_executable_sha256;
        assert_eq!(captured.as_deref(),Some(subset.physical_executable_sha256().unwrap().as_str()));
        let paired = read_fit(&reopened).unwrap();
        assert_eq!((paired.on[0].world_id.as_str(), paired.on[0].pack.as_str()), ("world-0", "synthetic"));
        assert_ne!(paired.on[0].history_index, paired.off[0].history_index);
        assert_eq!(paired.off[0].residual, basis_vec(d, 1, 7.5));
        assert_ne!(paired.off[0].pre_mlp, paired.off[0].residual);
        // A sparse diagnostic may retain a single independent resident in its original group and slot.
        let selected = BTreeSet::from([id["resident"]]);
        let resident = schedule.stages.iter().position(|s|s.receiver_groups==selected).unwrap();
        let selected_manifest = portia_compiler::lowering::project_stage_manifest(&out.manifest,&alloc,&selected).unwrap().unwrap();
        let mut sparse=reopened.clone();
        sparse.retained_groups=Some(selected.clone());
        sparse.stages=vec![reopened.stages[resident].clone()];
        let read_subset=|a:&StageEvidenceArchive|a.measure(&circuit,&alloc,&selected_manifest,tmp.path(),
            &archive.plan_sha256,&archive.checkpoint_config_sha256);
        let proof=read_subset(&sparse).unwrap();
        assert_eq!(proof.allocated_groups, alloc.coalesced_groups.len());
        assert_eq!(proof.omitted_groups.len()+1, proof.allocated_groups);
        verify_stage_interference(&circuit,&alloc,&selected_manifest,&evidence[resident..=resident],&proof).unwrap();
        let exit = id["orient_exit"];
        sparse.retained_groups = Some(BTreeSet::from([id["resident"], exit]));
        let missing = read_subset(&sparse).unwrap_err();
        assert!(missing.to_string().contains("incomplete staged replay evidence"), "{missing}");

        // Sequencing permits the exit to fit alone on stock. Its old measurement
        // was taken with the reader actually mounted and cannot supply that fit.
        let only_exit = BTreeSet::from([exit]);
        let filtered = circuit.capture_plan_for_groups(Some(&only_exit)).unwrap();
        let [exit_stage] = filtered.stages.as_slice() else { panic!("expected one retained exit") };
        let original = schedule.stages.iter().position(|s| s.receiver_groups == only_exit).unwrap();
        assert_eq!(exit_stage.stage_index, schedule.stages[original].stage_index);
        assert!(exit_stage.predecessor_groups.is_empty());
        let measured = &reopened.stages[original];
        assert!(measured.predecessor.executable_sha256.is_some());
        let exit_manifest = portia_compiler::lowering::project_stage_manifest(&out.manifest, &alloc, &only_exit).unwrap().unwrap();
        sparse.retained_groups = Some(only_exit);
        sparse.stages = vec![measured.clone()];
        let stale = sparse.measure(&circuit, &alloc, &exit_manifest, tmp.path(), &plan_sha, &checkpoint_sha).unwrap_err();
        assert!(stale.to_string().contains("different staged executable"), "{stale}");
        let mut forged_stock = reopened.clone();
        let span = forged_stock.histories.iter_mut().flat_map(|row| &mut row.spans)
            .find(|s| s.bank == CartridgeBank::Base && s.requested_bank == orient)
            .expect("stock records an OrientTrunk request consumed with Base");
        span.bank = orient;
        let error = forged_stock.measure(&circuit, &alloc, &out.manifest, tmp.path(),
            &archive.plan_sha256, &archive.checkpoint_config_sha256).unwrap_err();
        assert!(error.to_string().contains("worker observed"), "{error}");
        let mut switched = reopened.clone();
        let group_stage = schedule.stages.iter().find(|s| s.receiver_groups.contains(&id["orient_exit"])).unwrap();
        let group = &alloc.coalesced_groups[id["orient_exit"]];
        let key = ReceiverInput::OffResidual(group.trigger, group.host_mlp_layer.into());
        let ord = group_stage.receiver_inputs(&alloc).iter().position(|&v| v == key).unwrap();
        switched.stages[group_stage.stage_index].predecessor.inputs[ord].history_indices[0] = paired.on[0].history_index;
        assert!(read_fit(&switched).unwrap_err().to_string().contains("physical cursors"));
        reopened.stages[0]
            .predecessor
            .sidecar
            .raw_safetensors_sha256 = "f".repeat(64);
        assert!(reopened
            .measure(
                &circuit,
                &alloc,
                &out.manifest,
                tmp.path(),
                &plan_sha,
                &checkpoint_sha
            )
            .is_err());
        let mut altered = report.clone();
        let s = altered
            .stages
            .iter_mut()
            .find(|s| s.receiver_groups.contains(&id["orient_exit"]))
            .unwrap();
        s.deployed_executable_sha256 = Some("f".repeat(64));
        assert!(
            verify_stage_interference(&circuit, &alloc, &out.manifest, &evidence, &altered)
                .is_err()
        );
        let mut alternate = evidence;
        alternate.swap(0, 1);
        assert!(
            verify_stage_interference(&circuit, &alloc, &out.manifest, &alternate, report).is_err()
        );
        let at = |name: &str| {
            out.stage_interference
                .as_ref()
                .unwrap()
                .stages
                .iter()
                .find(|s| s.receiver_groups.contains(&id[name]))
                .unwrap()
        };
        assert_eq!(
            at("orient_exit").deployed_groups,
            BTreeSet::from([id["reader"], id["resident"], id["coactive"]])
        );
        assert_eq!(
            at("write_exit").deployed_groups,
            BTreeSet::from([id["write_reader"], id["resident"]])
        );
        assert_ne!(
            at("orient_exit").deployed_executable_sha256,
            at("orient_exit").predecessor_executable_sha256
        );
        assert_eq!(at("orient_exit").max_bf16_input_delta, 0.);
        assert!(run(true, false)
            .unwrap_err()
            .to_string()
            .contains("exceeding"));
        assert!(run(false, true)
            .unwrap_err()
            .to_string()
            .contains("different staged executable"));
    }
}

#[test]
fn replay_verifies_cross_phase_predecessors_priority_and_prior_token_residency() {
    use portia_compiler::ir::regalloc::allocate_neural_registers;
    use portia_compiler::lowering::compile_circuit_staged;
    use std::collections::BTreeSet;
    let pre = CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema);
    let route = CartridgeBank::OrientTrunk;
    let conditional = CartridgeBank::ThinkingStance;
    let d = 24;
    let loci: Vec<_> = (0..5).map(|_| Locus::new()).collect();
    let l = |i: usize, layer, name: &str, span| {
        loci[i]
            .drives(Organ::ResidualRotation {
                layer: LayerIndex::new(layer),
                target_dir: basis_vec(d, 12 + i, 1.),
                angle: ChordalAngleRad::new(0.15),
            })
            .named(name)
            .mounted_on(span)
    };
    let mut receiver = HostSpan::dynamic_bank(route);
    receiver.fit_history_banks.insert(conditional);
    let circuit = l(1, 3, "priority", HostSpan::dynamic_bank(route))
        .inhibits(l(0, 1, "schema", HostSpan::dynamic_bank(pre)).then(l(
            2,
            3,
            "route",
            receiver,
        )))
        .and(l(3, 7, "permanent", HostSpan::permanent_static()))
        .and(l(4, 2, "optional_bank", HostSpan::dynamic_bank(conditional)));
    let alloc = allocate_neural_registers(&circuit, 16).unwrap();
    let id = |name: &str| {
        alloc
            .allocated_wires
            .iter()
            .find(|w| w.label == name)
            .unwrap()
            .coalesce_group_id
    };
    assert_eq!(
        alloc.coalesced_groups[id("route")].inhibited_by[0].label,
        "priority"
    );
    let geom = ModelGeometryTables {
        model_id: "replay".into(),
        base_intermediate_size: 64,
        widened_slot_capacity: 16,
        ..Default::default()
    };
    let run = |bad: u8| {
        compile_circuit_staged(&circuit, &geom, |request, manifest, r| {
            let stage = request.stage;
            let active = stage.receiver_groups.contains(&id("route"));
            if active {
                assert!(stage
                    .triggers
                    .contains(&(loci[1].into(), LayerIndex::new(3))));
            }
            for &(trig, layer) in &stage.triggers {
                let i = loci
                    .iter()
                    .position(|&l| portia_compiler::ir::TriggerHandle::from(l) == trig)
                    .unwrap();
                r.bind_locus_slice(
                    loci[i],
                    layer,
                    RuleCaptureData::standard_positive(
                        StateMatrix::from_rows("on", &[basis_vec(d, i, 4.5)]).unwrap(),
                        StateMatrix::from_rows("res", &[basis_vec(d, 20, 20.)]).unwrap(),
                        StateMatrix::from_rows("off", &[basis_vec(d, 21, 3.5)]).unwrap(),
                        V2SolverConfig::default(),
                    ),
                );
            }
            let bank = match stage.mount {
                portia_core::MountPolicy::DynamicBank(b) => b,
                portia_core::MountPolicy::PermanentStatic => CartridgeBank::Base,
            };
            let tape = match (active, bad, request.pass) {
                (false, _, _) => vec![(bank, 1)],
                (true, 1, _) => vec![(route, 2)], // missing the earlier schema bank
                (true, 2, _) => vec![(pre, 1)],   // wrong receiver bank
                (true, 3, StagePass::Deployed) => vec![(pre, 9), (route, 2)], // mismatched paired history
                _ => vec![(pre, 1), (route, 2)],
            };
            Ok(stage_replay(stage, request.allocation, manifest, r, &tape))
        })
    };
    let out = run(0).unwrap();
    let report = out.stage_interference.unwrap();
    let route_receipt = report
        .stages
        .iter()
        .find(|s| s.receiver_groups.contains(&id("route")))
        .unwrap();
    assert_eq!(
        route_receipt.predecessor_groups,
        BTreeSet::from([id("schema"), id("optional_bank")])
    );
    assert_eq!(
        route_receipt.deployed_groups,
        BTreeSet::from([id("schema"), id("optional_bank"), id("permanent")])
    );
    let selected = BTreeSet::from([id("schema"), id("priority"), id("route")]);
    let subset = circuit.capture_plan_for_groups(Some(&selected)).unwrap();
    let stage = subset.stages.iter().find(|s| s.receiver_groups.contains(&id("route"))).unwrap();
    assert_eq!(stage.stage_index, route_receipt.stage_index);
    assert_eq!(stage.predecessor_groups, BTreeSet::from([id("schema")]));
    for (bad, expected) in [
        (1, "omits a predecessor"),
        (2, "wrong receiver bank"),
        (3, "different token or bank histories"),
    ] {
        assert!(run(bad).unwrap_err().to_string().contains(expected));
    }
}

#[test]
fn detached_capture_references_bind_canonical_plan_and_fragment_instantiation_is_explicit() {
    use portia_compiler::ir::{
        CircuitDomainSpec, CircuitPlacementKind, IrBindings, LoweredCircuitPlan,
        CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    };
    let make = || {
        let reader = Locus::new();
        let writer = Axis::new();
        let c = reader
            .rotates_to(LayerIndex::new(1), vec![1., 0.], ChordalAngleRad::new(0.1))
            .named("reader")
            .then(
                writer
                    .forks(LayerIndex::new(3), vec![0., 1.], ChordalAngleRad::new(0.1))
                    .named("writer"),
            );
        let stages = c.capture_plan().unwrap().stages;
        (
            reader,
            writer,
            LoweredCircuitPlan {
                fitting: None,
                bank_routing: None,
                schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
                placement: CircuitPlacementKind::DynamicRuntimeSpan,
                topology: None,
                domain_spec: CircuitDomainSpec::DomainIndependent,
                circuit: Some(c),
                capture_stages: stages,
                sidecar_bindings: Vec::new(),
            },
        )
    };
    let (reader, writer, original) = make();
    let (other_reader, _, same_plan) = make();
    let reference = original.publish_symbol(reader.id()).unwrap();
    assert_eq!(
        same_plan.resolve_symbol(&reference).unwrap(),
        other_reader.id()
    );
    let bytes = serde_json::to_vec(&original).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&same_plan).unwrap());
    let imported: LoweredCircuitPlan = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&imported).unwrap(), bytes);
    let imported_id = imported.resolve_symbol(&reference).unwrap();
    assert_ne!(imported_id, reader.id());
    assert!(imported.capture_stages[0]
        .triggers
        .contains(&(Locus::from_id(imported_id).into(), LayerIndex::new(1))));
    let mut changed = imported.clone();
    changed.schema_version.push_str("-other");
    assert!(changed.resolve_symbol(&reference).is_err());
    let mut bad = serde_json::to_value(&original).unwrap();
    bad["capture_stages"][0]["triggers"][0][0]["Locus"] = serde_json::json!("locus#local:999");
    assert!(serde_json::from_value::<LoweredCircuitPlan>(bad).is_err());
    let c = original.circuit.as_ref().unwrap();
    let independent = IrBindings::default().instantiate(c).unwrap();
    assert_ne!(independent.leaves()[0].trigger(), reader.into());
    let mut bindings = IrBindings::default();
    bindings.bind(reader.id(), other_reader.id()).unwrap();
    let shared = bindings.instantiate(c).unwrap();
    assert_eq!(shared.leaves()[0].trigger(), other_reader.into());
    assert_ne!(shared.leaves()[1].trigger(), writer.into());
    let mut missing = IrBindings::default();
    missing.bind(Locus::new().id(),other_reader.id()).unwrap();
    assert!(missing.instantiate(c).is_err());
    assert!(bindings.bind(reader.id(), Locus::new().id()).is_err());
}
