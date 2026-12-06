use super::*;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::wire::WireVocabChannelPatchJson;
use half::bf16;
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use safetensors_surgeon::{DenseDeltaSource2D, read_checkpoint_tensor_f64};
use serde_json::json;

pub(super) fn write_tiny_qwen3_ckpt(dir: &Path, d: usize, m: usize, vocab: usize) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "_name_or_path": "Qwen/Qwen3-0.6B-Base",
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "vocab_size": vocab,
            "tie_word_embeddings": true
        }))
        .unwrap(),
    )
    .unwrap();
    let enc = |v: f32, n: usize| -> Vec<u8> {
        vec![bf16::from_f32(v); n]
            .into_iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect()
    };
    let embed = enc(0.125, vocab * d);
    let gate = enc(0.5, m * d);
    let up = enc(-0.5, m * d);
    let down = enc(0.25, d * m);
    let norm = enc(1.0, d);
    let tensors = vec![
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
        ),
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![d], &norm).unwrap(),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
        ),
        (
            "model.layers.1.mlp.gate_proj.weight",
            TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
        ),
        (
            "model.layers.1.mlp.up_proj.weight",
            TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
        ),
        (
            "model.layers.1.mlp.down_proj.weight",
            TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
        ),
    ];
    serialize_to_file(tensors, None, &dir.join("model.safetensors")).unwrap();
}

#[test]
fn measured_sql_readouts_recheck_installed_tied_head_and_final_rmsnorm() {
    use crate::cartridge_compile::{CompileCartridgeInputSpec, CompilerWeightGeometrySpec};
    let tmp = tempfile::tempdir().unwrap();
    let (d, vocab) = (8, 32);
    write_tiny_qwen3_ckpt(tmp.path(), d, 16, vocab);
    let mut spec = CompileCartridgeInputSpec {
        compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
            rmsnorm_convention: portia_core::RmsNormWeightConvention::DirectWeight,
            norm_weight: vec![1.; d],
            named_token_unembeddings: [("7".to_owned(), vec![0.125; d])].into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let input = tmp.path().join("capture.json");
    spec.hydrate_fit_readouts(&input, Some(tmp.path())).unwrap();
    let g = spec.compiler_weight_geometry.as_mut().unwrap();
    g.named_token_unembeddings.get_mut("7").unwrap()[3] = 0.25;
    assert!(
        spec.hydrate_fit_readouts(&input, Some(tmp.path()))
            .unwrap_err()
            .to_string()
            .contains("captured W_U row")
    );
    let g = spec.compiler_weight_geometry.as_mut().unwrap();
    g.named_token_unembeddings.get_mut("7").unwrap()[3] = 0.125;
    g.norm_weight[1] = 0.;
    assert!(
        spec.hydrate_fit_readouts(&input, Some(tmp.path()))
            .unwrap_err()
            .to_string()
            .contains("final normalization")
    );
}

#[test]
fn manifest_driven_native_slot_replace_without_vocab_patches_and_strict_zero_widen_guards() {
    let tmp = tempfile::tempdir().unwrap();
    let (d, m, vocab) = (4usize, 6usize, 32usize);
    let ckpt_dir = tmp.path().join("ckpt");
    write_tiny_qwen3_ckpt(&ckpt_dir, d, m, vocab);

    // 1. NativeSlotReplace manifest with `widened_slots == 0` and empty `vocab_patches`:
    let native_json = json!({
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "base_intermediate_size": m,
        "widened_slots": 0,
        "banks": {},
        "native_slot_replacements": [{
            "layer_index": 1,
            "slot_indices": [2, 4],
            "gate_rows": [-100.0, -100.0, -100.0, -100.0, 3.0, 3.0, 3.0, 3.0],
            "up_rows": [1.5, 1.5, 1.5, 1.5, -2.0, -2.0, -2.0, -2.0],
            "down_cols": [0.75, -0.25, 0.75, -0.25, 0.75, -0.25, 0.75, -0.25]
        }]
    });
    let native_manifest_path = tmp.path().join("native_bundle.json");
    std::fs::write(
        &native_manifest_path,
        serde_json::to_vec_pretty(&native_json).unwrap(),
    )
    .unwrap();

    let out_native = tmp.path().join("out_native");
    let rec = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &native_manifest_path,
        &out_native,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("manifest-driven native_slot_replacements must succeed without dummy vocab_patches");
    assert_eq!(rec.placement_kind, "native_slot_replace");
    assert_eq!(rec.patch_receipt.tensor_byte_delta, 0);

    let (_, g1) =
        read_checkpoint_tensor_f64(&out_native, &["model.layers.1.mlp.gate_proj.weight"]).unwrap();
    let (_, d1) =
        read_checkpoint_tensor_f64(&out_native, &["model.layers.1.mlp.down_proj.weight"]).unwrap();
    assert_eq!(&g1[2 * d..3 * d], &[-100.0; 4]);
    assert_eq!(&g1[4 * d..5 * d], &[3.0; 4]);
    assert_eq!(g1[0], 0.5);
    assert_eq!(d1[2], 0.75);
    assert_eq!(d1[4], -0.25);

    // Wrong model family still fails closed when mismatch override is false:
    let bad_fam_json = json!({
        "model_id": "Qwen/Qwen3.5-0.8B-Base",
        "base_intermediate_size": m,
        "widened_slots": 0,
        "banks": {},
        "native_slot_replacements": native_json["native_slot_replacements"]
    });
    let bad_fam_path = tmp.path().join("bad_fam_native.json");
    std::fs::write(&bad_fam_path, serde_json::to_vec(&bad_fam_json).unwrap()).unwrap();
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &bad_fam_path,
            &tmp.path().join("out_bad_fam"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                ..Default::default()
            },
        )
        .is_err()
    );

    // 2. ZeroWidenIdentity rejects vocab_patches and projected_dense_edits:
    let vp_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: 4,
        vocab_patches: vec![WireVocabChannelPatchJson {
            label: "tok_5".into(),
            token_id: 5,
            token_str: "tok5".into(),
            donor_token_id: 1,
            embed_row: vec![0.25; d],
            unembed_row: None,
        }],
        ..Default::default()
    };
    let vp_path = tmp.path().join("zw_with_vp.json");
    std::fs::write(&vp_path, vp_cart.to_json_compact().unwrap()).unwrap();
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &vp_path,
            &tmp.path().join("out_zw_vp"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                ..Default::default()
            },
        )
        .is_err()
    );

    let clean_zw_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: 4,
        ..Default::default()
    };
    let clean_zw_path = tmp.path().join("zw_clean.json");
    std::fs::write(&clean_zw_path, clean_zw_cart.to_json_compact().unwrap()).unwrap();
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &clean_zw_path,
            &tmp.path().join("out_zw_proj"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                projected_dense_edits: vec![ProjectedDenseEditSpec {
                    tensor_name: "model.layers.0.mlp.down_proj.weight".into(),
                    rows: d,
                    cols: m,
                    source: DenseDeltaSource2D::MaterializedRowMajor(vec![0.1; d * m]),
                    protected_input_subspace: OrthonormalSubspace::empty(m),
                }],
                ..Default::default()
            },
        )
        .is_err()
    );

    let ok_zw = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &clean_zw_path,
        &tmp.path().join("out_zw_ok"),
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
            ..Default::default()
        },
    )
    .expect("clean ZeroWidenIdentity manifest must succeed");
    assert_eq!(ok_zw.placement_kind, "zero_widen_identity");
}

#[test]
fn b2_tied_duplicate_lm_head_dense_edits_reject_onesided_and_mirror_canonical_embed() {
    let tmp = tempfile::tempdir().unwrap();
    let (d, m, vocab) = (4usize, 6usize, 151_668usize);
    let ckpt_dir = tmp.path().join("tied_dup_ckpt");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "_name_or_path": "Qwen/Qwen3-0.6B-Base",
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "vocab_size": vocab,
            "tie_word_embeddings": true
        }))
        .unwrap(),
    )
    .unwrap();
    let enc = |v: f32, n: usize| -> Vec<u8> {
        vec![bf16::from_f32(v); n]
            .into_iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect()
    };
    let embed = enc(0.25, vocab * d);
    let gate = enc(0.5, m * d);
    let up = enc(-0.5, m * d);
    let down = enc(0.125, d * m);
    let norm = enc(1.0, d);
    serialize_to_file(
        vec![
            (
                "model.embed_tokens.weight",
                TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
            ),
            (
                "lm_head.weight",
                TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
            ),
            (
                "model.norm.weight",
                TensorView::new(Dtype::BF16, vec![d], &norm).unwrap(),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
            ),
        ],
        None,
        &ckpt_dir.join("model.safetensors"),
    )
    .unwrap();

    let cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        widened_slots: 0,
        ..Default::default()
    };
    let cart_path = tmp.path().join("empty_cart.json");
    std::fs::write(&cart_path, cart.to_json_compact().unwrap()).unwrap();

    // 1. One-sided `projected_dense_edits` on `lm_head.weight` MUST fail closed (`B2` witness).
    let mut delta = vec![0.0_f32; vocab * d];
    delta[2 * d] = 0.5;
    let err_onesided = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &cart_path,
        &tmp.path().join("out_onesided_bad"),
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            projected_dense_edits: vec![ProjectedDenseEditSpec {
                tensor_name: "lm_head.weight".into(),
                rows: vocab,
                cols: d,
                source: DenseDeltaSource2D::MaterializedRowMajor(delta.clone()),
                protected_input_subspace: OrthonormalSubspace::empty(d),
            }],
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err_onesided.to_string().contains("B2"), "{err_onesided:#}");

    // 2. Canonical `model.embed_tokens.weight` dense edit mirrors onto duplicate `lm_head.weight`.
    let out_mirrored = tmp.path().join("out_mirrored_ok");
    export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &cart_path,
        &out_mirrored,
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            projected_dense_edits: vec![ProjectedDenseEditSpec {
                tensor_name: "model.embed_tokens.weight".into(),
                rows: vocab,
                cols: d,
                source: DenseDeltaSource2D::MaterializedRowMajor(delta),
                protected_input_subspace: OrthonormalSubspace::empty(d),
            }],
            ..Default::default()
        },
    )
    .expect("canonical embed_tokens dense edit must mirror onto duplicate lm_head");
    verify_tied_vocab_tensors_equal(&out_mirrored).unwrap();
    let (_, emb_after) =
        read_checkpoint_tensor_f64(&out_mirrored, &["model.embed_tokens.weight"]).unwrap();
    let (_, head_after) = read_checkpoint_tensor_f64(&out_mirrored, &["lm_head.weight"]).unwrap();
    assert_eq!(emb_after, head_after);
    assert!((emb_after[2 * d] - 0.75).abs() < 1e-6);
}

#[test]
fn b11_native_base_triplet_witness_verifies_host_and_rejects_mismatched_target() {
    let tmp = tempfile::tempdir().unwrap();
    let (d, m, vocab) = (4usize, 6usize, 16usize);
    let ckpt_dir = tmp.path().join("ckpt");
    write_tiny_qwen3_ckpt(&ckpt_dir, d, m, vocab);

    let matching_sha = compute_native_base_triplet_sha256(
        1,
        &[2],
        d,
        &[vec![0.5; d]],
        &[vec![-0.5; d]],
        &[vec![0.25; d]],
    )
    .unwrap();
    let wrong_sha = compute_native_base_triplet_sha256(
        1,
        &[2],
        d,
        &[vec![0.5; d]],
        &[vec![-0.5; d]],
        &[vec![0.0; d]], // B11 witness: supplied zero base down column vs 0.25 on host!
    )
    .unwrap();
    assert_ne!(matching_sha, wrong_sha);

    let mk_manifest = |sha: &str| {
        json!({
            "model_id": "Qwen/Qwen3-0.6B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "banks": {},
            "native_slot_replacements": [{
                "layer_index": 1,
                "slot_indices": [2],
                "gate_rows": [0.5, 0.5, 0.5, 0.5],
                "up_rows": [-0.5, -0.5, -0.5, -0.5],
                "down_cols": [0.0, 0.0, 0.0, 0.0],
                "expected_base_triplet_sha256": sha,
            }]
        })
    };

    let ok_manifest = tmp.path().join("b11_ok.json");
    std::fs::write(
        &ok_manifest,
        serde_json::to_vec(&mk_manifest(&matching_sha)).unwrap(),
    )
    .unwrap();
    export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &ok_manifest,
        &tmp.path().join("out_b11_ok"),
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .expect("matching expected_base_triplet_sha256 must succeed");

    let bad_manifest = tmp.path().join("b11_bad.json");
    std::fs::write(
        &bad_manifest,
        serde_json::to_vec(&mk_manifest(&wrong_sha)).unwrap(),
    )
    .unwrap();
    let err = export_cartridge_to_safetensors_dir_with_receipt(
        &ckpt_dir,
        &bad_manifest,
        &tmp.path().join("out_b11_bad"),
        &[],
        true,
        &ExportSafetensorsOptions {
            placement: Some(QwenExportPlacement::NativeSlotReplace),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("B11"), "{err:#}");
}

fn fixture_clipboard_slot(number: u64) -> portia_arch::ir_id::ClipboardSlotId {
    portia_arch::ir_id::ClipboardSlotId::recipe(
        portia_arch::ir_id::IrScope::recipe("portia.test.export.clipboard"),
        std::num::NonZeroU64::new(number).unwrap(),
    )
}

pub(super) fn fixture_pin_intent() -> portia_arch::wire::PinIntentSpec {
    use portia_arch::wire::{
        PinIntentSlot, PinIntentSpec, PinReadout, PulseDriver, RailInitPolicy,
    };
    let port = |_event, bindings: &[(&str, u32)]| PulseDriver::Layer0Lexical {
        tokens: bindings
            .iter()
            .map(|&(piece, id)| (piece.to_owned(), id))
            .collect(),
    };
    let mut a = vec![0.; 32];
    a[8] = 0.125;
    let mut b = vec![0.; 32];
    b[9] = -0.25;
    PinIntentSpec {
        layer: portia_core::LayerIndex::new(0),
        rail_init: RailInitPolicy::DirectNative,
        span_close: port(4, &[("close", 3), ("cancel", 6)]),
        slots: vec![
            PinIntentSlot {
                phase_roles: Default::default(),
                id: fixture_clipboard_slot(1),
                latch: port(0, &[("open_both", 0), ("open_a", 7)]),
                discharge: port(1, &[("done_a", 1)]),
                read: port(5, &[("read", 4)]),
                readout: PinReadout::PhysicalVector { direction: a },
            },
            PinIntentSlot {
                phase_roles: Default::default(),
                id: fixture_clipboard_slot(2),
                latch: port(2, &[("open_both", 0), ("open_b", 8)]),
                discharge: port(3, &[("done_b", 2)]),
                read: port(5, &[("read", 4)]),
                readout: PinReadout::PhysicalVector { direction: b },
            },
        ],
    }
}

#[test]
fn semantic_clipboard_import_and_publication_share_sensor_and_readout_identities() {
    use crate::ir::{IrBindings, IrDocument, Locus, Organ};
    use crate::wire::{PinReadout, PulseDriver};

    let latch = Locus::new();
    let readout = Locus::new();
    let mut clipboard = fixture_pin_intent();
    clipboard.slots[0].latch = PulseDriver::SemanticTwinDiode { locus: latch.id() };
    clipboard.slots[0].readout = PinReadout::CapturedLocus {
        locus: readout.id(),
    };
    let circuit = latch.drives(Organ::PinIntent {
        clipboard: clipboard.clone(),
    });
    let mut author = IrDocument::new();
    let source = author.serialize_circuit_json(&circuit).unwrap();
    let published = author.published_clipboard(clipboard.clone()).unwrap();
    assert_eq!(
        published.slots[0].latch,
        PulseDriver::SemanticTwinDiode {
            locus: author.published_id(latch.id()).unwrap()
        }
    );
    assert_eq!(
        published.slots[0].readout,
        PinReadout::CapturedLocus {
            locus: author.published_id(readout.id()).unwrap()
        }
    );

    let mut reader = IrDocument::new();
    let imported = reader.deserialize_circuit_json(&source).unwrap();
    let leaf = imported.leaves()[0];
    let Organ::PinIntent {
        clipboard: imported_pin,
    } = leaf.organ()
    else {
        panic!("expected clipboard")
    };
    let PulseDriver::SemanticTwinDiode {
        locus: imported_latch,
    } = imported_pin.slots[0].latch
    else {
        panic!("expected sensor")
    };
    let PinReadout::CapturedLocus {
        locus: imported_readout,
    } = imported_pin.slots[0].readout
    else {
        panic!("expected readout")
    };
    assert_eq!(leaf.trigger(), Locus::from_id(imported_latch).into());
    assert_ne!(imported_latch, latch.id());
    assert_ne!(imported_readout, readout.id());
    assert_ne!(imported_readout, imported_latch);
    assert_eq!(serde_json::to_string(&imported).unwrap(), source);

    let mut share = IrBindings::default();
    share.bind(readout.id(), imported_readout).unwrap();
    let graft = share.instantiate(&circuit).unwrap();
    let Organ::PinIntent {
        clipboard: graft_pin,
    } = graft.leaves()[0].organ()
    else {
        panic!("expected clipboard")
    };
    assert_eq!(graft_pin.slots[0].readout, imported_pin.slots[0].readout);
    assert_ne!(graft_pin.slots[0].latch, imported_pin.slots[0].latch);
    clipboard.slots[0].readout = PinReadout::CapturedLocus {
        locus: Locus::new().id(),
    };
    assert!(author.published_clipboard(clipboard).is_err());
}

#[test]
fn clipboard_compiler_preserves_mode_grammar_and_rejects_a_locus_inhibitor() {
    use crate::ir::{Locus, Organ};
    use crate::lowering::{CaptureRegistry, ModelGeometryTables, RuleCaptureData, compile_circuit};
    use crate::solvers::V2SolverConfig;
    let clipboard = fixture_pin_intent();
    let a = Locus::new();
    let b = Locus::new();
    let mut registry = CaptureRegistry::new();
    let rows = StateMatrix::from_rows("signal", &[vec![1.; 32]]).unwrap();
    for locus in [a, b] {
        registry.bind_locus_slice(
            locus,
            clipboard.layer,
            RuleCaptureData::standard_positive(
                rows.clone(),
                rows.clone(),
                rows.clone(),
                V2SolverConfig::default(),
            ),
        );
    }
    let organ = Organ::PinIntent { clipboard };
    let grammar = portia_core::GrammarCartridgeSpec::LiteralSet(
        portia_core::NonEmptyLiterals::from_nonempty("Read".into(), std::iter::empty()),
    );
    let mounted = b.drives(organ.clone()).mounted_on(
        crate::ir::HostSpan::permanent_static()
            .with_mode_grammar(portia_core::Mode::Read, grammar.clone()),
    );
    let inhibited = a.drives(organ).inhibits(mounted.clone());
    let geom = ModelGeometryTables {
        model_id: "custom/qwen3.5".into(),
        base_intermediate_size: 32,
        widened_slot_capacity: 8,
        ..Default::default()
    };
    let compiled = compile_circuit(&mounted, &registry, &geom).unwrap();
    assert_eq!(
        compiled
            .manifest
            .mode_grammars
            .get(&portia_core::Mode::Read),
        Some(&grammar)
    );
    assert_eq!(compiled.manifest.pin_intents.len(), 1);
    assert!(compiled.manifest.bisimulation_receipt.is_none());
    let err = compile_circuit(&inhibited, &registry, &geom).unwrap_err();
    assert!(
        err.to_string().contains("no physical Locus inhibitor"),
        "{err}"
    );
}

fn fixture_with_measured_readouts(dir: &Path) -> portia_arch::wire::PinIntentSpec {
    let mut spec = fixture_pin_intent();
    let directions: Vec<Vec<f32>> =
        serde_json::from_slice(&std::fs::read(dir.join("readout.json")).unwrap()).unwrap();
    for (slot, direction) in spec.slots.iter_mut().zip(directions) {
        slot.readout = portia_arch::wire::PinReadout::PhysicalVector { direction };
    }
    spec.slots[1].read = portia_arch::wire::PulseDriver::Layer0Lexical {
        tokens: BTreeMap::from([("read_b".to_string(), 9)]),
    };

    spec
}

/// A single interpreter per tiny checkpoint fixture. Its inputs and outputs use
/// the same stock HF loaders, fitter and stream validators as an operator run.
pub(super) struct StockPin {
    worker: std::process::Child,
    input: Option<std::process::ChildStdin>,
    output: std::io::BufReader<std::process::ChildStdout>,
}
impl StockPin {
    fn start() -> Self {
        use std::process::{Command, Stdio};
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../foundation/safetensors-surgeon/tests/hf_dark_pin.py");
        let mut worker =
            Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()))
                .args(["-I", "-u"])
                .arg(script)
                .arg("resident")
                .env("CUDA_VISIBLE_DEVICES", "")
                .env("HF_HUB_OFFLINE", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
        let input = worker.stdin.take();
        let output = std::io::BufReader::new(worker.stdout.take().unwrap());
        Self {
            worker,
            input,
            output,
        }
    }
    pub(super) fn action(&mut self, action: &str, paths: &[&Path]) {
        use std::io::{BufRead, Write};
        let input = self.input.as_mut().unwrap();
        serde_json::to_writer(&mut *input, &(action, paths)).unwrap();
        writeln!(input).unwrap();
        input.flush().unwrap();
        let mut result = String::new();
        self.output.read_line(&mut result).unwrap();
        assert_eq!(result.trim(), "ok", "stock fixture failed at {action}");
    }
}
impl Drop for StockPin {
    fn drop(&mut self) {
        drop(self.input.take());
        let _ = self.worker.wait();
    }
}

#[test]
fn pin_intent_stock_hf_export_latches_independently_until_discharge_or_close() {
    let dir = tempfile::tempdir().unwrap();
    let mut stock = StockPin::start();
    let mut hf = |op: &str| stock.action(op, &[dir.path()]);
    hf("prepare_pin");
    let spec = fixture_with_measured_readouts(dir.path());
    let family = "custom/qwen3.5";
    let base = dir.path().join("base");
    let manifest = WireCartridgeManifestJson {
        model_id: Some(family.into()),
        base_intermediate_size: 32,
        pin_intents: vec![spec],
        ..Default::default()
    };
    let path = dir.path().join("cartridge.json");
    let options = ExportSafetensorsOptions {
        launch_options: WorkerLaunchOptions {
            model_family: Some(family.into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let out = dir.path().join("pinned");
    // Author order differs from the canonical ID order used to assign hardware.
    let mut reordered = manifest.clone();
    reordered.pin_intents[0].slots.reverse();
    std::fs::write(&path, serde_json::to_vec(&reordered).unwrap()).unwrap();
    let receipt =
        export_cartridge_to_safetensors_dir_with_receipt(&base, &path, &out, &[], true, &options)
            .unwrap();
    let assignments: Vec<_> = receipt
        .clipboard_slots
        .iter()
        .map(|s| (s.id, s.layer.get(), s.key_head, s.value_head, s.address))
        .collect();
    assert_eq!(
        assignments,
        [
            (fixture_clipboard_slot(1), 0, 1, 2, 0),
            (fixture_clipboard_slot(2), 0, 2, 4, 0),
        ]
    );
    hf("verify_pin");

    // The same static exporter installs a lone obligation without padding it
    // with a second semantic slot or changing its canonical physical address.
    let mut singleton = manifest.clone();
    singleton.pin_intents[0].slots.truncate(1);
    let singleton_path = dir.path().join("one-slot.json");
    std::fs::write(&singleton_path, serde_json::to_vec(&singleton).unwrap()).unwrap();
    let singleton_receipt = export_cartridge_to_safetensors_dir_with_receipt(
        &base,
        &singleton_path,
        &dir.path().join("one-slot"),
        &[],
        true,
        &options,
    )
    .unwrap();
    assert_eq!(
        singleton_receipt.clipboard_slots,
        receipt.clipboard_slots[..1]
    );

    let refused = dir.path().join("refused");
    let error = export_cartridge_to_safetensors_dir_with_receipt(
        &dir.path().join("antipodal"),
        &path,
        &refused,
        &[],
        true,
        &options,
    )
    .unwrap_err();
    assert!(format!("{error:#}").contains("positive rail"), "{error:#}");
    assert!(!refused.exists());

    let mut wrong = manifest.clone();
    wrong.pin_intents[0].slots[0].latch = portia_arch::wire::PulseDriver::Layer0Lexical {
        tokens: BTreeMap::from([("open_both".into(), 15)]),
    };
    let reject = |cart: &WireCartridgeManifestJson, name: &str, reason: &str| {
        std::fs::write(&path, serde_json::to_vec(cart).unwrap()).unwrap();
        let output = dir.path().join(name);
        let err = export_cartridge_to_safetensors_dir_with_receipt(
            &base,
            &path,
            &output,
            &[],
            true,
            &options,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        assert!(!output.exists());
    };
    reject(&wrong, "wrong_token", "requires checkpoint tokenizer row");
    let mut late = manifest.clone();
    late.pin_intents[0].layer = portia_core::LayerIndex::new(1);
    reject(&late, "live_prefix", "requires consumer evidence");
    let mut mixed_hold = manifest.clone();
    let mut background = vec![0.; 32];
    background[0] = 0.01;
    background[15] = 5.65625;
    mixed_hold.vocab_patches.push(WireVocabChannelPatchJson {
        label: "hold".into(),
        token_id: 5,
        token_str: "hold".into(),
        donor_token_id: 5,
        embed_row: background,
        unembed_row: None,
    });
    reject(
        &mixed_hold,
        "leaking_composed_hold",
        "verifying staged PinIntent control signals",
    );

    let mut mixed = manifest;
    mixed.widened_slots = 1;
    mixed.permanent_static.insert(
        portia_core::LayerIndex::new(0),
        vec![WireSlotEntryJson {
            slot_lo: 32,
            slot_hi: 33,
            w_gate: vec![vec![0.0; 32]],
            w_up: vec![vec![0.0; 32]],
            w_down: vec![vec![0.0]; 32],
            ..Default::default()
        }],
    );
    std::fs::write(&path, serde_json::to_vec(&mixed).unwrap()).unwrap();
    let combined = dir.path().join("combined");
    export_cartridge_to_safetensors_dir_with_receipt(&base, &path, &combined, &[], true, &options)
        .unwrap();
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(combined.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["intermediate_size"], 33);
    assert_eq!(cfg["linear_num_key_heads"], 3);
    let headers = load_checkpoint_headers(&combined).unwrap();
    assert_eq!(
        headers["model.layers.0.mlp.gate_proj.weight"].shape,
        [33, 32]
    );
    assert_eq!(headers["model.layers.0.linear_attn.A_log"].shape, [6]);

    let zero = dir.path().join("zero");
    let zero_control = ExportSafetensorsOptions {
        placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 1 }),
        ..options
    };
    assert!(
        export_cartridge_to_safetensors_dir_with_receipt(
            &base,
            &path,
            &zero,
            &[],
            true,
            &zero_control
        )
        .is_err()
    );
    assert!(!zero.exists());
}

#[test]
fn native_options_preserve_authenticated_replacements_and_host_witnesses_across_placements() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().join("base");
    let (d, m) = (4, 6);
    write_tiny_qwen3_ckpt(&base, d, m, 151_668);
    let expected_source = compute_native_base_triplet_sha256(
        1,
        &[2],
        d,
        &[vec![0.5; d]],
        &[vec![-0.5; d]],
        &[vec![0.25; d]],
    )
    .unwrap();
    let native = LayerNativeMlpReplaceSpec {
        layer_index: 1,
        slot_indices: vec![2],
        gate_rows: vec![2.; d],
        up_rows: vec![-1.; d],
        down_cols: vec![0.; d],
    };
    let mut attested = WireNativeMlpReplaceSpecJson::from(&native);
    attested.expected_base_triplet_sha256 = expected_source;
    let mut manifest = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: m,
        native_slot_replacements: vec![attested],
        ..Default::default()
    };
    let file = temp.path().join("native.json");
    let export =
        |cart: &WireCartridgeManifestJson, dest: &str, options: &ExportSafetensorsOptions| {
            std::fs::write(&file, serde_json::to_vec(cart).unwrap()).unwrap();
            export_cartridge_to_safetensors_dir_with_receipt(
                &base,
                &file,
                &temp.path().join(dest),
                &[],
                true,
                options,
            )
        };
    let active = ExportSafetensorsOptions {
        placement: Some(QwenExportPlacement::ActiveWiden { widened_slots: 0 }),
        ..Default::default()
    };
    let read_gate = |out: &str| {
        read_checkpoint_tensor_f64(
            &temp.path().join(out),
            &["model.layers.1.mlp.gate_proj.weight"],
        )
        .unwrap()
    };
    export(&manifest, "native", &active).unwrap();
    assert_eq!(read_gate("native").1[2 * d..3 * d], [2.; 4]);

    let mut matching = active.clone();
    matching.native_slot_edits = vec![native.clone()];
    matching.projected_dense_edits = vec![ProjectedDenseEditSpec {
        tensor_name: "model.layers.0.mlp.up_proj.weight".into(),
        rows: m,
        cols: d,
        source: DenseDeltaSource2D::MaterializedRowMajor(vec![0.25; m * d]),
        protected_input_subspace: OrthonormalSubspace::empty(d),
    }];
    let out = temp.path().join("with_aux");
    export(&manifest, "with_aux", &matching).unwrap();
    let (shape, gate) = read_gate("with_aux");
    assert_eq!(shape, [m, d]);
    assert_eq!(gate[2 * d..3 * d], [2.; 4]);
    let (_, projected) =
        read_checkpoint_tensor_f64(&out, &["model.layers.0.mlp.up_proj.weight"]).unwrap();
    assert_eq!(projected, vec![-0.25; m * d]);

    let mut altered = matching.clone();
    altered.native_slot_edits[0].down_cols[1] = -0.0;
    let err = export(&manifest, "substitute", &altered).unwrap_err();
    assert!(
        format!("{err:#}").contains("differ from the manifest"),
        "{err:#}"
    );
    assert!(!temp.path().join("substitute").exists());
    let correct = manifest.native_slot_replacements[0]
        .expected_base_triplet_sha256
        .clone();
    manifest.native_slot_replacements[0].expected_base_triplet_sha256 = "f".repeat(64);
    let err = export(&manifest, "bad_host", &matching).unwrap_err();
    assert!(format!("{err:#}").contains("B11"), "{err:#}");
    assert!(!temp.path().join("bad_host").exists());

    manifest.native_slot_replacements[0].expected_base_triplet_sha256 = correct;
    manifest.widened_slots = 1;
    manifest.permanent_static.insert(
        portia_core::LayerIndex::new(1),
        vec![WireSlotEntryJson {
            slot_lo: m,
            slot_hi: m + 1,
            w_gate: vec![vec![3.; d]],
            w_up: vec![vec![4.; d]],
            w_down: vec![vec![5.]; d],
            ..Default::default()
        }],
    );
    let widened = ExportSafetensorsOptions {
        native_slot_edits: vec![native],
        ..Default::default()
    };
    export(&manifest, "combined", &widened).unwrap();
    let (shape, gate) = read_gate("combined");
    assert_eq!(shape, [m + 1, d]);
    assert_eq!(gate[2 * d..3 * d], [2.; 4]);
    assert_eq!(gate[m * d..], [3.; 4]);
    let (_, down) = read_checkpoint_tensor_f64(
        &temp.path().join("combined"),
        &["model.layers.1.mlp.down_proj.weight"],
    )
    .unwrap();
    assert!(
        down.chunks_exact(m + 1)
            .all(|row| row[2] == 0. && row[m] == 5. && row[0] == 0.25)
    );
}

#[test]
fn transported_token_zero_rail_binds_stock_consumer_and_rejects_false_exact_null() {
    verify_transport_case("prepare_rail");
}

#[test]
fn transported_token_zero_rail_accepts_exact_paired_columns_with_nonlinear_guard() {
    verify_transport_case("prepare_rail_exact");
}

#[test]
fn transported_token_zero_rail_rejects_observable_downstream_attention_reader() {
    verify_transport_case("prepare_rail_leaky");
}

#[test]
fn transported_token_zero_rail_uses_operator_spectral_candidate_and_coactive_constraints() {
    verify_transport_case("prepare_rail_spectral");
}

#[test]
fn native_readout_rejects_a_full_rank_source_with_confounded_word_nuisance() {
    let root = tempfile::tempdir().unwrap();
    StockPin::start().action("verify_confounded", &[root.path()]);
}

#[test]
fn physical_recurrent_shutter_disarms_off_phase_and_preserves_warm_state() {
    verify_transport_case("prepare_intrinsic");
}

fn verify_transport_case(prepare: &str) {
    use portia_arch::wire::{
        DarkReadoutClaim, OmegaDarkFrame, RailConsumerWitness, RailInitPolicy,
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let started = std::time::Instant::now();
    let mut stock = StockPin::start();
    stock.action(prepare, &[dir]);
    if prepare == "prepare_rail_spectral" {
        use portia_arch::wire::{CoactiveFrameOperand, RailFramePlan};
        let plan = RailFramePlan {
            baseline_checkpoint: "base".into(),
            rank: 1,
            consumer_layers: vec![1],
            coactive_operands: vec![
                CoactiveFrameOperand::Reader {
                    tensor: "model.layers.0.mlp.gate_proj.weight".into(),
                    index: 0,
                    norm_tensor: "model.layers.0.post_attention_layernorm.weight".into(),
                },
                CoactiveFrameOperand::Writer {
                    tensor: "model.layers.0.mlp.down_proj.weight".into(),
                    index: 0,
                },
            ],
            max_word_projection: 1e-5,
            max_coactive_projection: 1e-5,
            max_reader_norm: 2.,
            amplitude: 1e-5,
            probe_count: 32,
        };
        let req = prepare_rail_frame(&plan, dir).unwrap();
        std::fs::write(
            dir.join("spectral_request.json"),
            serde_json::to_vec(&req).unwrap(),
        )
        .unwrap();
        stock.action("propose", &[dir]);
        let proposal: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(dir.join("proposal.json")).unwrap())
                .unwrap();
        assert!(proposal["max_bf16_word_projection"].as_f64().unwrap() < 1e-5);
        std::fs::write(
            dir.join("frame.json"),
            serde_json::to_vec(&proposal["frame"]).unwrap(),
        )
        .unwrap();
    }
    let frame: OmegaDarkFrame =
        serde_json::from_slice(&std::fs::read(dir.join("frame.json")).unwrap()).unwrap();
    let stage = frame.bootstrap_slots(&[0.; 32], 32, 1e-5).unwrap();
    let rows = |v: &[f32], step: usize| {
        v.chunks_exact(step)
            .map(<[f32]>::to_vec)
            .collect::<Vec<_>>()
    };
    let entry = WireSlotEntryJson {
        slot_lo: 32,
        slot_hi: 96,
        w_gate: rows(&stage.gate_rows, 32),
        w_up: rows(&stage.up_rows, 32),
        w_down: rows(&stage.down_cols, 64),
        ..Default::default()
    };
    let mut manifest = WireCartridgeManifestJson {
        model_id: Some("custom/qwen3.5".into()),
        base_intermediate_size: 32,
        widened_slots: 64,
        ..Default::default()
    };
    manifest
        .permanent_static
        .insert(portia_core::LayerIndex::new(0), vec![entry]);
    let options = ExportSafetensorsOptions {
        launch_options: WorkerLaunchOptions {
            model_family: Some("custom/qwen3.5".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let cart = dir.join("cartridge.json");
    let export = |cart_spec: &WireCartridgeManifestJson, from: &str, to: &str| {
        std::fs::write(&cart, serde_json::to_vec(cart_spec).unwrap()).unwrap();
        export_cartridge_to_safetensors_dir_with_receipt(
            &dir.join(from),
            &cart,
            &dir.join(to),
            &[],
            true,
            &options,
        )
    };
    export(&manifest, "base", "producer").unwrap();
    let req = prepare_rail_capture(
        &portia_arch::wire::RailCapturePlan {
            guard: Default::default(),
            baseline_checkpoint: "base".into(),
            producer_checkpoint: "producer".into(),
            layer: 1,
            consumer_prefixes: vec![vec![], vec![18, 21]],
            frame: frame.clone(),
            producer_slot_lo: 32,
            probe_count: 32,
            amplitude: 1e-5,
        },
        dir,
    )
    .unwrap();
    std::fs::write(dir.join("request.json"), serde_json::to_vec(&req).unwrap()).unwrap();
    stock.action("capture_rail", &[dir]);
    if prepare == "prepare_intrinsic" {
        stock.action("capture_intrinsic", &[dir]);
        stock.action("fit_intrinsic", &[dir]);
    }
    let original: RailConsumerWitness =
        serde_json::from_slice(&std::fs::read(dir.join("consumer.json")).unwrap()).unwrap();
    // The downstream MLP applies its own norm after attention. The Delta input
    // reader is not interchangeable with its gain-compensated margin projection.
    let consumer = portia_core::LayerIndex::new(1);
    assert_eq!(
        receiver_rail_capture_layer(dir, &original).unwrap(),
        consumer
    );
    let mut moved_prefix = original.clone();
    moved_prefix.consumer_prefixes.reverse();
    assert!(receiver_rail_capture_layer(dir, &moved_prefix).is_err());
    let mut swapped_source = original.clone();
    std::mem::swap(&mut swapped_source.producer, &mut swapped_source.baseline);
    assert!(receiver_rail_capture_layer(dir, &swapped_source).is_err());
    let checkpoint = dir.join("producer");
    if prepare == "prepare_rail" {
        // Named HF templates enter the worker tokenizer hash independently of the
        // top-level shard inventory. Changing only one must invalidate the rail.
        let templates = checkpoint.join("chat_templates");
        std::fs::create_dir_all(&templates).unwrap();
        let added = templates.join("rail-test.jinja");
        std::fs::write(&added, "{{ messages }}").unwrap();
        let changed = portia_arch::wire::deployment::InstalledSubstrate::read(&checkpoint).unwrap();
        assert_eq!(changed.files, original.producer.files);
        assert_ne!(
            changed.worker_tokenizer_sha256,
            original.producer.worker_tokenizer_sha256
        );
        assert!(verify_installed_rail_producer(&checkpoint, &original).is_err());
        std::fs::remove_file(added).unwrap();
    }
    let (_, gamma) = crate::numerics::checkpoint::io::load_safetensor_f64(
        &checkpoint,
        "model.layers.1.post_attention_layernorm.weight",
    )
    .unwrap();
    let row = original
        .frame
        .rail_reader(&gamma.iter().map(|&g| g as f32).collect::<Vec<_>>())
        .unwrap();
    let mut env = crate::solvers::mlp::margin::MarginAssistCapture {
        fit_scale: None,
        homogeneous_rail: Some(Box::new(original.clone())),
        unit_bias_readout: row.into_iter().map(f64::from).collect(),
        native_margin_readout: vec![0.; gamma.len()],
        commitment_readout: vec![0.; gamma.len()],
        target_margin: 1.,
        saturation_deficit: 1.,
    };
    let mut registry = crate::lowering::CaptureRegistry::new();
    let trigger = crate::ir::Locus::new().into();
    registry
        .bind_installed_margin_assist(trigger, consumer, env.clone(), &checkpoint)
        .unwrap();
    assert!(
        registry
            .bind_installed_margin_assist(trigger, consumer, env.clone(), &dir.join("base"))
            .is_err()
    );
    env.unit_bias_readout[0] += 0.5;
    assert!(
        registry
            .bind_installed_margin_assist(trigger, consumer, env, &checkpoint)
            .is_err()
    );

    let mut spec = fixture_with_measured_readouts(dir);
    spec.layer = portia_core::LayerIndex::new(1);
    let event = |name: &str, id| portia_arch::wire::PulseDriver::Layer0Lexical {
        tokens: BTreeMap::from([(name.to_owned(), id)]),
    };
    spec.slots[0].latch = event("open_a", 7);
    spec.slots[1].latch = event("open_b", 8);
    spec.span_close = event("close", 3);
    let make = |w: RailConsumerWitness| {
        let mut s = spec.clone();
        s.rail_init = RailInitPolicy::CapturedToken0SwiGlu(Box::new(w));
        WireCartridgeManifestJson {
            model_id: Some("custom/qwen3.5".into()),
            base_intermediate_size: 96,
            pin_intents: vec![s],
            ..Default::default()
        }
    };
    if prepare == "prepare_rail_leaky" {
        let err = export(&make(original), "producer", "leaky").unwrap_err();
        assert!(
            format!("{err:#}").contains("disarmed guard logit drift"),
            "{err:#}"
        );
        return;
    }
    if prepare == "prepare_rail" {
        let mut false_null = original.clone();
        false_null.frame.claim = DarkReadoutClaim::ExactLinearNull;
        let err = export(&make(false_null), "producer", "false_null").unwrap_err();
        assert!(
            format!("{err:#}").contains("observable at word row"),
            "{err:#}"
        );
    }
    let mut tampered = original.clone();
    tampered.capture_sha256 = "0".repeat(64);
    let err = export(&make(tampered), "producer", "tampered").unwrap_err();
    assert!(
        format!("{err:#}").contains("capture digest mismatch"),
        "{err:#}"
    );
    for case in ["short", "duplicate", "reversed", "reverse_inputs"] {
        let mut bad = original.clone();
        bad.capture_file = format!("{case}.safetensors");
        bad.capture_sha256 = format!(
            "{:x}",
            sha2::Sha256::digest(std::fs::read(dir.join(&bad.capture_file)).unwrap())
        );
        let err = export(&make(bad), "producer", case).unwrap_err();
        assert!(format!("{err:#}").contains("guard"), "{err:#}");
    }
    let fitted = pin_intent::tests::semantic_fixture(
        &dir.join("producer"),
        dir,
        spec.clone(),
        original.clone(),
        prepare == "prepare_intrinsic",
    );
    if prepare == "prepare_intrinsic" {
        pin_intent::shutter_test::physical(dir, fitted, &original, &options, &mut stock);
        eprintln!(
            "whole shutter fixture cold elapsed before interpreter exit: {:.3}s",
            started.elapsed().as_secs_f64()
        );
        return;
    }
    export(&fitted, "producer", "semantic").unwrap();
    let fingerprint = verify_stage_forward(
        &dir.join("producer"),
        Some(&cart),
        Some(&dir.join("semantic")),
    )
    .unwrap();
    assert_eq!(
        fingerprint.executable_sha256.as_deref(),
        Some(fitted.physical_executable_sha256().unwrap().as_str())
    );
    assert!(verify_stage_forward(&dir.join("producer"), Some(&cart), None).is_err());
    let predecessor = fitted.physical_executable_sha256().unwrap();
    let mut descendant = fitted.clone();
    let RailInitPolicy::FittedSemantic(f) = &mut descendant.pin_intents[0].rail_init else {
        unreachable!()
    };
    f.request_sha256 = "c".repeat(64);
    assert_eq!(
        predecessor,
        descendant.physical_executable_sha256().unwrap()
    );
    let RailInitPolicy::FittedSemantic(f) = &mut descendant.pin_intents[0].rail_init else {
        unreachable!()
    };
    f.slots.values_mut().next().unwrap().readout[0] += 0.5;
    assert_ne!(
        predecessor,
        descendant.physical_executable_sha256().unwrap()
    );
    let mut foreign = fitted.clone();
    foreign.compilation.as_mut().unwrap().capture_sha256 = "a".repeat(64);
    assert!(export(&foreign, "producer", "foreign").is_err());
    export(&make(original), "producer", "pinned").unwrap();
    // Compare named and shaped tensors independent of safetensors header layout.
    let tensor_digest = |dir: &Path| {
        let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
        let table = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        table
            .tensors()
            .into_iter()
            .map(|(name, v)| {
                (
                    name,
                    (
                        v.dtype(),
                        v.shape().to_vec(),
                        sha2::Sha256::digest(v.data()),
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(
        tensor_digest(&dir.join("semantic")),
        tensor_digest(&dir.join("pinned"))
    );

    stock.action("verify_pin", &[dir]);
}

#[test]
fn measured_reference_teardown_preserves_interior_rail_and_removes_final_residual() {
    use portia_arch::wire::{RailCapturePlan, RailConsumerWitness};
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let mut stock = StockPin::start();
    stock.action("prepare_teardown", &[dir]);
    let frame =
        serde_json::from_reader(std::fs::File::open(dir.join("frame.json")).unwrap()).unwrap();
    let base = dir.join("base");
    let uncorrected = dir.join("producer");
    materialize_phase_carrier_preview(&base, &uncorrected, 32..96, &frame, 32, 1e-5, 64).unwrap();
    let mut plan = RailCapturePlan {
        guard: Default::default(),
        baseline_checkpoint: "base".into(),
        producer_checkpoint: "producer".into(),
        layer: 2,
        consumer_prefixes: vec![vec![], vec![18, 21]],
        frame,
        producer_slot_lo: 32,
        probe_count: 32,
        amplitude: 1e-5,
    };
    let request = |plan: &RailCapturePlan| {
        let req = prepare_rail_capture(plan, dir).unwrap();
        std::fs::write(dir.join("request.json"), serde_json::to_vec(&req).unwrap()).unwrap();
    };
    request(&plan);
    stock.action("capture_exit", &[dir]);
    plan.producer_checkpoint = "corrected".into();
    let witness = dir.join("exit.json");
    // No valid physical slot after the final consumer at L2.
    assert!(materialize_reference_rail_teardown(&plan, dir, &witness, 64).is_err());
    assert!(!dir.join("corrected").exists());
    plan.layer = 1;
    materialize_reference_rail_teardown(&plan, dir, &witness, 64).unwrap();
    request(&plan);
    stock.action("capture_corrected", &[dir]);
    let observed: RailConsumerWitness =
        serde_json::from_reader(std::fs::File::open(dir.join("interior.json")).unwrap()).unwrap();
    let g = safetensors_surgeon::Qwen35GeometryWitness::read(&dir.join("corrected")).unwrap();
    super::pin_intent::verify_measured_consumer(&dir.join("corrected"), dir, &observed, 1, &g, 96)
        .unwrap();
    stock.action("measure_teardown", &[dir]);
    plan.layer = 2;
    assert!(
        prepare_rail_capture(&plan, dir)
            .unwrap_err()
            .to_string()
            .contains("read window")
    );
}
