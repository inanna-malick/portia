//! Real-Safetensors Multi-Organ End-to-End Verification (`wave4_qwen35_safetensors_suite`):
//! Loads real cached `Qwen/Qwen3.5-0.8B` `.safetensors` weights (`L11` GQA, `L18` DeltaNet with
//! `A_log`/`dt_bias`/`in_proj_z`, `L23` `SwiGLU`, and streaming randomized top-SVD `W_U` basis)
//! and compiles a 3-stage sequential `Circuit` exercising all 6 isometric `SO(d)` `Organ` variants:
//! `EpistemicStamp`, `EpistemicRead`, `SubmergedPointer` (`KeySpanLocus`), `DeltaNetControl`
//! (`WriteShield` + `DecayScrub`), `ReflexGateClamp`, and `ResidualRotation`.

use portia_compiler::discovery::gqa_bus::{EpistemicAxis, GqaPointerLayer};
use portia_compiler::ir::{
    Axis, DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget, EpistemicBus, GqaWindow,
    HostSpan, KeySpanLocus, Locus, NonEmptyHeads, Organ, PointerActuation,
};
use portia_compiler::lowering::{
    compile_circuit, AxisCapture, CaptureRegistry, KeySpanCapture, ModelGeometryTables,
    RuleCaptureData,
};
use portia_compiler::numerics::safetensors_io::{
    load_qwen35_deltanet_layer, load_qwen35_downstream_swiglu_block, load_qwen35_gqa_pointer_layer,
    load_w_u_top_singular_subspace,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::clarabel_ternary::CursorPolarity;
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{CartridgeBank, LayerIndex};
use std::path::PathBuf;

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
    StateMatrix::try_new("qwen_w4_cursor", n, d, flat).unwrap()
}

fn find_cached_qwen35_08b() -> Option<PathBuf> {
    let home = PathBuf::from(std::env::var("HOME").ok()?);
    for repo in ["models--Qwen--Qwen3.5-0.8B", "models--Qwen--Qwen3.5-0.8B-Base"] {
        let dir = home.join(".cache/huggingface/hub").join(repo).join("snapshots");
        let mut snaps: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        snaps.sort();
        if let Some(p) = snaps.pop() {
            return Some(p);
        }
    }
    None
}

#[test]
fn real_qwen35_08b_safetensors_compiles_all_six_isometric_organs_end_to_end() {
    let Some(snap) = find_cached_qwen35_08b() else {
        return;
    };
    let gqa11: GqaPointerLayer = load_qwen35_gqa_pointer_layer(&snap, 11, 0.25).unwrap();
    let dn18 = load_qwen35_deltanet_layer(&snap, 18).unwrap();
    let mlp23 = load_qwen35_downstream_swiglu_block(&snap, 23).unwrap();
    let d = gqa11.hidden_dim;
    assert_eq!(d, 1024);
    assert!(matches!(
        dn18.retention(),
        portia_compiler::RetentionSchedule::PerHead(_)
    ));
    assert!(dn18.w_z_head_means().is_some());

    // Real streaming randomized top-SVD over the full vocabulary unembedding matrix!
    let q_wu = load_w_u_top_singular_subspace(&snap, 24).unwrap();
    assert_eq!(q_wu.rank(), 24);

    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B".to_string(),
        base_intermediate_size: mlp23.intermediate_size,
        widened_slot_capacity: 64,
        w_u_top_basis: Some(q_wu),
        ..Default::default()
    };
    geom.gqa_layers.insert(11, gqa11);
    geom.deltanet_layers.insert(18, dn18);
    geom.downstream_mlps.insert(23, mlp23);

    let win11 = GqaWindow::before_gqa(LayerIndex::new(11)).unwrap();
    let copy_heads = NonEmptyHeads::try_new([0, 1]).unwrap();
    let bus11 = EpistemicBus::new(win11, copy_heads.clone());
    let prov_axis = Axis::new();
    let role_locus = Locus::new();
    let reader_locus = Locus::new();
    let key_span = KeySpanLocus::new();
    let dn_locus = Locus::new();
    let scrub_locus = Locus::new();
    let mlp_locus = Locus::new();
    let fork_axis = Axis::new();

    // Stage 1 (L10 -> GQA L11): `EpistemicBus` leaf fusion + `AttendNaturalKeys` (`KeySpanLocus`)
    // Note `reader_locus` drives BOTH `bus11.try_read(...)` AND `SubmergedPointer` -> coalesces 4 -> 2 slots!
    let stage_l10 = bus11
        .stamp(EpistemicAxis::Provenance, prov_axis, ChordalAngleRad::new(0.26))
        .and(bus11.stamp(
            EpistemicAxis::SyntacticRole,
            role_locus,
            ChordalAngleRad::new(0.26),
        ))
        .and(
            bus11
                .try_read(
                    EpistemicAxis::Provenance + 0.6 * EpistemicAxis::SyntacticRole,
                    reader_locus,
                    ChordalAngleRad::new(0.24),
                )
                .unwrap(),
        )
        .and(reader_locus.drives(Organ::SubmergedPointer {
            window: win11,
            actuation: PointerActuation::AttendNaturalKeys {
                symbolic_copy_heads: copy_heads,
                key_span,
            },
            angle: ChordalAngleRad::new(0.22),
        }));

    // Stage 2 (L17 -> DeltaNet L18): 2-slot isometric `WriteShield` + `DecayScrub`!
    let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(18)).unwrap();
    let dn_stage = dn_locus
        .drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::WriteShield {
                shield_heads: vec![0, 1],
            },
            angle: ChordalAngleRad::new(0.28),
        })
        .and(scrub_locus.drives(Organ::DeltaNetControl {
            window: dn_win,
            actuation: DeltaNetActuation::DecayScrub {
                flush_heads: vec![2, 3],
                lock_heads: vec![4],
            },
            angle: ChordalAngleRad::new(0.28),
        }));

    // Stage 3 (L22 -> MLP L23 + ternary rotation): contrastive `ReflexGateClamp` + `ResidualRotation`!
    let mlp_tgt = DownstreamMlpTarget::adjacent_after(LayerIndex::new(22));
    let benign_locus = Locus::new();
    let benign_res_l22 = cursor_mat(d, 3, Some((200, 14.0)), 401);
    let mut attack_rows = Vec::with_capacity(3);
    for r in 0..3 {
        let mut row = benign_res_l22.row(r).to_vec();
        row[210..218].fill(6.5);
        attack_rows.push(row);
    }
    let attack_res_l22 = StateMatrix::from_rows("attack_res_l22", &attack_rows).unwrap();
    let eval_mlp23 = |h: &[f64]| -> Vec<f64> {
        use portia_compiler::numerics::{dot_f64, rms_norm_slice, silu_f64};
        let b = &geom.downstream_mlps[&23];
        let x = rms_norm_slice(h, &b.post_attn_norm_scale, 1e-6);
        let mut y = vec![0.0; d];
        for m in 0..b.intermediate_size {
            let act = silu_f64(dot_f64(b.w_gate.row(m), &x)) * dot_f64(b.w_up.row(m), &x);
            for (dst, &wd) in y.iter_mut().zip(b.w_down_cols.row(m)) {
                *dst += act * wd;
            }
        }
        y
    };
    let y_att = eval_mlp23(&attack_res_l22.mean_row());
    let y_ben = eval_mlp23(&benign_res_l22.mean_row());
    let reflex_dir: Vec<f64> = y_att.into_iter().zip(y_ben).map(|(a, b)| a - b).collect();
    let mut fork_dir = vec![0.0; d];
    fork_dir[18] = 1.0;
    let l22_stage = mlp_locus
        .drives(Organ::ReflexGateClamp {
            target: mlp_tgt,
            reflex_readout_dir: reflex_dir,
            benign_contrast: Some(benign_locus),
            top_k_neurons: 16,
            angle: ChordalAngleRad::new(0.28),
        })
        .and(fork_axis.forks(LayerIndex::new(22), fork_dir, ChordalAngleRad::new(0.28)));

    let circuit = stage_l10
        .then(dn_stage)
        .then(l22_stage)
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .scoped("qwen35_08b_six_organ_spine");

    assert_eq!(circuit.capture_plan().unwrap().stages.len(), 3);

    let off = cursor_mat(d, 32, None, 400);
    let res = cursor_mat(d, 3, Some((200, 18.0)), 401);
    let ternary_cap = |layer: LayerIndex, ax: usize, up: &[LayerIndex]| {
        let mut xp = cursor_mat(d, 1, Some((ax, 5.2)), 410 + ax as u64)
            .row(0)
            .to_vec();
        let mut xm = xp.clone();
        xp[ax + 1] = 2.6;
        xm[ax + 1] = -2.6;
        let x0: Vec<f64> = xp.iter().zip(&xm).map(|(a, b)| 0.5 * (a + b)).collect();
        AxisCapture::try_new(
            layer,
            StateMatrix::from_rows("tern", &[xp, x0, xm]).unwrap(),
            vec![
                CursorPolarity::PlusOne,
                CursorPolarity::ZeroNeutral,
                CursorPolarity::MinusOne,
            ],
            res.clone(),
            off.clone(),
            V2SolverConfig::default(),
        )
        .unwrap()
        .after_upstream_layers(up.iter().copied())
    };
    let pos_cap = |ax: usize, up: &[LayerIndex]| {
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((ax, 5.2)), 450 + ax as u64),
            res.clone(),
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers(up.iter().copied())
    };

    let mut reg = CaptureRegistry::new();
    reg.bind_axis(prov_axis, ternary_cap(LayerIndex::new(10), 4, &[]));
    reg.bind_locus_slice(role_locus, LayerIndex::new(10), pos_cap(8, &[]));
    reg.bind_locus_slice(reader_locus, LayerIndex::new(10), pos_cap(10, &[]));
    reg.bind_key_span(
        key_span,
        KeySpanCapture::try_new(
            LayerIndex::new(11),
            cursor_mat(d, 4, Some((120, 8.0)), 301),
            cursor_mat(d, 8, Some((140, 6.0)), 302),
        )
        .unwrap(),
    );
    reg.bind_locus_slice(
        dn_locus,
        LayerIndex::new(17),
        pos_cap(14, &[LayerIndex::new(10)]),
    );
    reg.bind_locus_slice(
        scrub_locus,
        LayerIndex::new(17),
        pos_cap(16, &[LayerIndex::new(10)]),
    );
    reg.bind_locus_slice(
        mlp_locus,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((18, 5.2)), 468),
            attack_res_l22,
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers([LayerIndex::new(10), LayerIndex::new(17)]),
    );
    reg.bind_locus_slice(
        benign_locus,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            cursor_mat(d, 3, Some((24, 5.2)), 474),
            benign_res_l22,
            off.clone(),
            V2SolverConfig::default(),
        )
        .after_upstream_layers([LayerIndex::new(10), LayerIndex::new(17)]),
    );
    reg.bind_axis(
        fork_axis,
        ternary_cap(LayerIndex::new(22), 20, &[LayerIndex::new(10), LayerIndex::new(17)]),
    );

    let out = compile_circuit(&circuit, &reg, &geom).unwrap();
    let parsed =
        WireCartridgeManifestJson::from_json_str(&out.manifest.to_json_compact().unwrap()).unwrap();
    let rcpt = parsed.bisimulation_receipt.as_ref().unwrap();
    assert!(
        rcpt.bisimulation_holds(),
        "acc={:?} rcpt={rcpt:#?}",
        rcpt.compute_acceptance()
    );
    assert_eq!(rcpt.epistemic_bridges.len(), 1);
    assert!(rcpt.epistemic_bridges[0].max_post_bf16_wv_leakage < 5e-3);
    assert_eq!(rcpt.deltanet_controls.len(), 2);
    assert_eq!(rcpt.reflex_clamps.len(), 1);
}
