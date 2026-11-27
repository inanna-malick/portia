//! Blinded Integration & Property-Testing Suite for Brick `2B1`:
//! - Lossless `LoweredSqlCircuitPlan <-> LoweredCircuitPlan` (`portia-circuit-plan-v2`) lifting,
//!   JSON round-trips across `0.8B..9B+` tiers, non-`Sql` projection rejection, and shipped
//!   `artifacts/portia_v3_unified_cartridge_{08b,2b,4b}_base.json` integrity verification.
//! - `Qwen3` vs `Qwen3.5` topology and `StaticHfSafetensors` placement guards via
//!   `LoweredCircuitPlan::validate_topology_and_placement` (deterministic edge cases + `proptest`
//!   against an independent reference guard model).
//! - `RmsNormWeightConvention::{DirectWeight, OnePlusOffset}` readout/QK geometry hydration
//!   (`extract_from_checkpoint`, JSON `"rmsnorm_convention"`, `.safetensors` `geometry.*` sidecar,
//!   and end-to-end `compile_cartridge`).
//! - `R2-23` single-FD cryptographic sidecar binding (`bind_and_verify_activation_sidecar`,
//!   `-0.0 -> +0.0` logical SHA canonicalization, `"activations_safetensors_sha256"`, tampered
//!   `.safetensors` byte-flip -> `SidecarBindingMismatch`, and mixed inline+sidecar JSON rejection).

use half::bf16;
use portia_compiler::cartridge_compile::{
    compile_cartridge, BackgroundActivationsSpec, CaptureStatus, CompileCartridgeInputSpec,
    CompileSessionMutability, CompilerWeightGeometrySpec, MountTarget, PipeSlotObligationSpec,
    QkLayerVectorsSpec, SlotRange, TargetReadoutPolicy, TokenReadoutContrastSpec,
};
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::{
    bind_and_verify_activation_sidecar, elaborate_sql_scale_circuit_plan, Circuit,
    CircuitDomainSpec, CircuitPlacementKind, DeltaNetActuation, DeltaNetWindow,
    DownstreamMlpTarget, EpistemicBus, GqaWindow, HostSpan, KeySpanLocus, Locus,
    LoweredCircuitPlan, ModelScaleTier, NonEmptyHeads, Organ, PlanTopologyWitness,
    PointerActuation, StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::numerics::dot_f64;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::{
    write_f64_row_matrices_sidecar, CheckpointGeometryOptions, LayerExtractionScope,
    V2CompilerError,
};
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, GrammarCartridgeSpec, LayerAttentionKind, LayerIndex,
    Mode, PrefillSegmentKind, QueryLayout, RmsNormWeightConvention, TokenId,
};
use proptest::prelude::*;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DUMMY_CFG_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const DUMMY_TOK_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const OTHER_SHA: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

fn qwen_topo(
    family: &str,
    rmsnorm_convention: RmsNormWeightConvention,
    query_layout: QueryLayout,
    layer_attention_kinds: Vec<LayerAttentionKind>,
    passthrough_rotary_dim: usize,
) -> PlanTopologyWitness {
    PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(
            family,
            DUMMY_CFG_SHA,
            DUMMY_TOK_SHA,
            ComputeDtype::Bfloat16,
            None,
        )
        .expect("valid compatibility key"),
        rmsnorm_convention,
        query_layout,
        layer_attention_kinds,
        tie_word_embeddings: true,
        passthrough_rotary_dim,
    }
}

fn qwen3_dense_topo(num_layers: usize) -> PlanTopologyWitness {
    qwen_topo(
        "Qwen/Qwen3-0.6B-Base",
        RmsNormWeightConvention::DirectWeight,
        QueryLayout::Plain,
        vec![LayerAttentionKind::FullGqa; num_layers],
        0,
    )
}

fn qwen35_hybrid_topo_8l(passthrough_rotary_dim: usize) -> PlanTopologyWitness {
    let schedule = (0..8)
        .map(|l| {
            if l % 4 == 3 {
                LayerAttentionKind::FullGqa
            } else {
                LayerAttentionKind::GatedDeltaNet
            }
        })
        .collect();
    qwen_topo(
        "Qwen/Qwen3.5-0.8B-Base",
        RmsNormWeightConvention::OnePlusOffset,
        QueryLayout::InterleavedOutputGate,
        schedule,
        passthrough_rotary_dim,
    )
}

fn build_plan_v2(
    placement: CircuitPlacementKind,
    topology: PlanTopologyWitness,
    circuit: Circuit,
) -> LoweredCircuitPlan {
    let capture_stages = circuit
        .capture_plan()
        .map(|cp| cp.stages)
        .unwrap_or_default();
    LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement,
        topology: Some(topology),
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        circuit: Some(circuit),
        capture_stages,
        sidecar_bindings: Vec::new(),
    }
}

fn write_mini_ckpt(
    dir: &Path,
    model_type: &str,
    norm_weight: &[f64],
    post_attn_norm_weight: &[f64],
    token_rows: &[(usize, Vec<f64>)],
) {
    let d = norm_weight.len();
    assert_eq!(post_attn_norm_weight.len(), d);
    let vocab_size = 64usize;
    let cfg = serde_json::json!({
        "model_type": model_type,
        "hidden_size": d,
        "intermediate_size": d * 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "vocab_size": vocab_size,
        "tie_word_embeddings": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "partial_rotary_factor": if model_type == "qwen3" { 1.0 } else { 0.25 }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut embed_bf16 = vec![bf16::from_f64(0.0); vocab_size * d];
    for r in 0..vocab_size {
        embed_bf16[r * d + (r % d)] = bf16::from_f64(0.5 + 0.01 * (r as f64));
    }
    for (tid, row) in token_rows {
        assert!(*tid < vocab_size && row.len() == d);
        for (c, &val) in row.iter().enumerate() {
            embed_bf16[tid * d + c] = bf16::from_f64(val);
        }
    }

    let to_bf16_bytes = |vals: &[bf16]| -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let norm_bf16: Vec<bf16> = norm_weight.iter().map(|&x| bf16::from_f64(x)).collect();
    let post_bf16: Vec<bf16> = post_attn_norm_weight
        .iter()
        .map(|&x| bf16::from_f64(x))
        .collect();

    let embed_bytes = to_bf16_bytes(&embed_bf16);
    let norm_bytes = to_bf16_bytes(&norm_bf16);
    let post_bytes = to_bf16_bytes(&post_bf16);

    let tensors = vec![
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::BF16, vec![vocab_size, d], &embed_bytes).unwrap(),
        ),
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![d], &norm_bytes).unwrap(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            TensorView::new(Dtype::BF16, vec![d], &post_bytes).unwrap(),
        ),
    ];
    serialize_to_file(tensors, None, &dir.join("model.safetensors")).unwrap();
}

/// Flip a payload mantissa LSB byte inside a valid `F64` `.safetensors` file so the file header
/// remains well-formed and all decoded `f64` elements stay finite, isolating cryptographic
/// `SidecarBindingMismatch` from corrupt-header `WireIntegrity` errors.
fn flip_st_byte(path: &Path) {
    let mut bytes = std::fs::read(path).expect("read safetensors file");
    assert!(bytes.len() > 16, "safetensors file too short");
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let payload_start = 8 + header_len;
    assert!(
        payload_start + 8 <= bytes.len(),
        "safetensors payload missing 8-byte f64 element"
    );
    // Byte offset +0 in little-endian IEEE-754 binary64 is the lowest mantissa byte:
    // toggling bit 0 changes the value by 1 ULP while preserving exponent/finiteness.
    bytes[payload_start] ^= 0x01;
    std::fs::write(path, &bytes).expect("write tampered safetensors file");
}

fn sidecar_fixture(norm_weight: Vec<f64>, ln_gamma: Vec<f64>) -> CompileCartridgeInputSpec {
    let d = norm_weight.len();
    assert!(d >= 24 && ln_gamma.len() == d);
    let mut activations = BTreeMap::new();
    let mut residuals = BTreeMap::new();
    for l_idx in [18usize, 22usize] {
        let mut rows = vec![vec![0.0; d]; 8];
        for (idx, row) in rows.iter_mut().enumerate() {
            row[0] = 2.1;
            row[1] = if idx < 2 {
                2.6 + 0.05 * (idx as f64)
            } else {
                -1.15
            };
            row[2] = if (2..4).contains(&idx) {
                2.55 + 0.04 * (idx as f64)
            } else {
                -1.05 - 0.02 * (idx as f64)
            };
            row[3 + (idx % 5)] = 0.07 * ((idx + 1) as f64);
        }
        let res: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| v * 3.75).collect())
            .collect();
        activations.insert(LayerIndex::new(l_idx), rows);
        residuals.insert(LayerIndex::new(l_idx), res);
    }

    let bg_rows: Vec<Vec<f64>> = (0..6)
        .map(|i| {
            let mut r = vec![0.0; d];
            r[0] = 1.9;
            r[12 + (i % 4)] = 0.35 * ((i + 1) as f64);
            r
        })
        .collect();
    let background_activations = BTreeMap::from([
        (LayerIndex::new(18), bg_rows.clone()),
        (LayerIndex::new(22), bg_rows),
    ]);

    let mut vocab_top_k_eigvecs = vec![vec![0.0; d]; 2];
    vocab_top_k_eigvecs[0][d - 2] = 1.0;
    vocab_top_k_eigvecs[1][d - 1] = 1.0;

    // QK vectors using `w_q` + `w_k` + `ln_gamma` + `k_set`/`k_where` (no pre-baked `v_set`)
    // so `qk_vectors.rs` must apply `RmsNormWeightConvention` during direction resolution!
    let mut w_q = vec![vec![0.0; d]; 4];
    let mut w_k = vec![vec![0.0; d]; 2];
    w_q[0][4] = 1.0;
    w_q[0][5] = 3.0;
    w_k[0][4] = 1.0;
    w_k[0][5] = 3.0;
    w_q[1][6] = 1.0;
    w_k[1][6] = 1.0;
    let qk_layer_vectors = BTreeMap::from([(
        LayerIndex::new(18),
        QkLayerVectorsSpec {
            w_q: Some(w_q),
            w_k: Some(w_k),
            ln_gamma: Some(ln_gamma),
            k_set: Some(vec![1.0, 0.0]),
            k_where: Some(vec![0.0, 1.0]),
            ..QkLayerVectorsSpec::default()
        },
    )]);

    let mut named_token_unembeddings = BTreeMap::new();
    // Promoted token 100 spans coords (4, 5) so zeroing coord 5 under DirectWeight rotates readout!
    let mut tok_100 = vec![0.0; d];
    tok_100[4] = 1.0;
    tok_100[5] = 4.0;
    named_token_unembeddings.insert("100".to_string(), tok_100);
    let mut tok_101 = vec![0.0; d];
    tok_101[7] = 1.0;
    named_token_unembeddings.insert("101".to_string(), tok_101);

    for (idx, mode) in Mode::ALL.into_iter().enumerate() {
        let mut v = vec![0.0; d];
        v[8 + idx] = 1.0;
        if idx == 0 {
            v[5] = 3.0;
        }
        named_token_unembeddings.insert(mode.qwen35_first_token_id().to_string(), v);
    }

    let mk_ob = |id: &str,
                 bank: &str,
                 mode: Option<Mode>,
                 layer: usize,
                 pos: Vec<usize>,
                 neg: Vec<usize>,
                 contrast: Option<TokenReadoutContrastSpec>| {
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: contrast,
            obligation_id: id.to_string(),
            mount: MountTarget::parse(bank).expect("valid mount bank"),
            expected_mode: mode,
            layer: LayerIndex::new(layer),
            slots: SlotRange::try_new(0, 2).expect("2-slot span"),
            positive_prompt_indices: pos,
            negative_prompt_indices: neg,
            background_prompt_indices: vec![4, 5, 6, 7],
            v_target: Vec::new(),
            theta_rad: 0.62,
            gate_target: 3.4,
            gate_neg_target: -8.2,
        }
    };

    CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations_safetensors: None,
        activations_safetensors_sha256: None,
        activations,
        residuals: Some(residuals),
        obligations: Some(vec![
            mk_ob("pre_gqa_l18", "UnifiedStatic", None, 18, vec![0, 1], vec![2, 3], None),
            mk_ob(
                "orient_probe_l22",
                "OrientTrunk",
                Some(Mode::Probe),
                22,
                vec![0, 1],
                vec![2, 3],
                None,
            ),
            mk_ob(
                "payload_read_tok100",
                "ModePayload:READ",
                Some(Mode::Read),
                22,
                vec![2, 3],
                vec![0, 1],
                Some(TokenReadoutContrastSpec {
                    promote_token_ids: vec![TokenId::new(100)],
                    suppress_token_ids: vec![TokenId::new(101)],
                    competitor_by_row: BTreeMap::new(),
                    suppress_weight: 0.0,
                }),
            ),
        ]),
        mode_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        row_trajectory_ids: Vec::new(),
        lowered_circuit_plan: None,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some("rev-2b1-sidecar".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(32),
        compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
            vocab_top_k_eigvecs,
            protected_sql_embeddings: vec![unit_vec(d, 16)],
            norm_weight,
            target_post_attention_layernorm_weight: vec![0.05; d],
            mean_natural_token_norm: 0.80,
            qk_layer_vectors,
            deltanet_layer_weights: BTreeMap::new(),
            named_token_unembeddings,
            downstream_mlp_anti_echo: None,
            rmsnorm_convention: portia_core::RmsNormWeightConvention::default(),
        }),
        background_activations: Some(BackgroundActivationsSpec::ByLayer(background_activations)),
        allow_synthetic_fixture_targets: false,
    }
}

fn export_spec_to_pure_sidecar(
    mut spec: CompileCartridgeInputSpec,
    sidecar_path: &Path,
) -> (serde_json::Value, String) {
    let mut owned_tensors: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for (lk, rows) in std::mem::take(&mut spec.activations) {
        owned_tensors.insert(format!("activations.{}", lk.get()), rows);
    }
    if let Some(res_map) = spec.residuals.take() {
        for (lk, rows) in res_map {
            owned_tensors.insert(format!("residuals.{}", lk.get()), rows);
        }
    }
    if let Some(bg) = spec.background_activations.take() {
        match bg {
            BackgroundActivationsSpec::ByLayer(map) => {
                for (lk, rows) in map {
                    owned_tensors.insert(format!("background_activations.{}", lk.get()), rows);
                }
            }
            BackgroundActivationsSpec::Flat(rows) => {
                owned_tensors.insert("background_activations".to_string(), rows);
            }
        }
    }
    if let Some(ref mut geom) = spec.compiler_weight_geometry {
        for (k, v) in geom.take_safetensors_matrices() {
            owned_tensors.insert(k, v);
        }
    }
    let slice_refs: BTreeMap<String, &[Vec<f64>]> = owned_tensors
        .iter()
        .map(|(k, v)| (k.clone(), v.as_slice()))
        .collect();
    write_f64_row_matrices_sidecar(sidecar_path, &slice_refs).expect("write sidecar");
    let raw_sha = format!("{:x}", Sha256::digest(std::fs::read(sidecar_path).unwrap()));
    spec.activations_safetensors = Some(PathBuf::from(
        sidecar_path.file_name().unwrap().to_str().unwrap(),
    ));
    let mut json_val = serde_json::to_value(&spec).expect("serialize spec JSON");
    json_val["activations_safetensors_sha256"] = serde_json::Value::String(raw_sha.clone());
    (json_val, raw_sha)
}

#[test]
fn lowered_sql_circuit_plan_roundtrips_losslessly_across_all_tiers_and_rejects_non_sql() {
    let cases = [
        ("Qwen/Qwen3.5-0.8B-Base", 1024usize, Some(15usize), 22usize, ModelScaleTier::Sub1B),
        ("Qwen/Qwen3.5-0.8B-Base", 1024usize, None, 22usize, ModelScaleTier::Sub1B),
        ("Qwen/Qwen3.5-2B-Base", 2048usize, Some(15usize), 22usize, ModelScaleTier::Mid2B),
        ("Qwen/Qwen3.5-4B-Base", 2560usize, Some(23usize), 30usize, ModelScaleTier::Mid4B),
        ("Qwen/Qwen3.5-9B-Base", 4096usize, Some(23usize), 30usize, ModelScaleTier::Large9BPlus),
    ];

    for (family, d_model, aux_layer, target_layer, expected_tier) in cases {
        let sql_plan =
            elaborate_sql_scale_circuit_plan(Some(family), d_model, aux_layer, target_layer, None)
                .expect("elaborate SQL circuit plan");
        assert_eq!(sql_plan.scale_tier, expected_tier);

        let v2 = LoweredCircuitPlan::from_sql_plan(sql_plan.clone());
        assert_eq!(v2.schema_version, CIRCUIT_PLAN_V2_SCHEMA_VERSION);
        assert!(matches!(v2.placement, CircuitPlacementKind::DynamicRuntimeSpan));
        assert!(matches!(v2.domain_spec, CircuitDomainSpec::Sql { .. }));

        let v2_json = serde_json::to_string(&v2).expect("serialize LoweredCircuitPlan v2");
        let v2_parsed: LoweredCircuitPlan =
            serde_json::from_str(&v2_json).expect("deserialize LoweredCircuitPlan v2");
        let projected = v2_parsed
            .try_into_sql_plan()
            .expect("project Sql LoweredCircuitPlan back to LoweredSqlCircuitPlan");
        assert_eq!(projected, sql_plan, "lossless round-trip failed on {family}");
        assert_eq!(
            serde_json::to_value(&projected).unwrap(),
            serde_json::to_value(&sql_plan).unwrap()
        );
    }

    for non_sql_domain in [
        CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: Some("obj".to_string()),
            require_exact_bf16_zero: true,
        },
        CircuitDomainSpec::CategoryReduction {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        CircuitDomainSpec::Custom {
            domain_name: "garak_static".to_string(),
            metadata: BTreeMap::from([("probe".to_string(), "snowball".to_string())]),
        },
    ] {
        let non_sql = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
            placement: CircuitPlacementKind::DynamicRuntimeSpan,
            topology: None,
            domain_spec: non_sql_domain,
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        };
        assert!(
            non_sql.try_into_sql_plan().is_err(),
            "non-Sql domain must fail try_into_sql_plan()"
        );
    }
}

#[test]
fn shipped_v3_unified_base_cartridges_verify_integrity_and_empty_runtime_grammars() {
    let artifacts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts");
    let shipped = [
        ("portia_v3_unified_cartridge_08b_base.json", "Qwen/Qwen3.5-0.8B-Base"),
        ("portia_v3_unified_cartridge_2b_base.json", "Qwen/Qwen3.5-2B-Base"),
        ("portia_v3_unified_cartridge_4b_base.json", "Qwen/Qwen3.5-4B-Base"),
    ];

    for (idx, (filename, expected_family)) in shipped.into_iter().enumerate() {
        let path = artifacts_dir.join(filename);
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing shipped artifact {}: {e}", path.display()));
        let manifest = WireCartridgeManifestJson::from_json_str(&raw)
            .unwrap_or_else(|e| panic!("failed parsing {}: {e}", path.display()));
        manifest
            .verify_compiled_circuit_integrity()
            .unwrap_or_else(|e| panic!("integrity check failed on {}: {e}", path.display()));
        assert_eq!(manifest.model_family().unwrap(), Some(expected_family));
        assert!(
            manifest.mode_grammars.is_empty(),
            "{filename} must remain schema-agnostic with empty mode_grammars"
        );
        assert!(
            !manifest.banks.is_empty(),
            "{filename} must carry active runtime phase banks"
        );
        if idx == 0 {
            let reencoded = manifest.to_json_compact().expect("compact JSON");
            let reparsed =
                WireCartridgeManifestJson::from_json_str(&reencoded).expect("reparse 08b");
            assert_eq!(reparsed, manifest);
        }
    }
}

#[test]
fn qwen3_topology_and_static_placement_guards_reject_illegal_organs_and_spans() {
    let d = 16usize;
    let theta = ChordalAngleRad::new(0.35);
    let qwen3 = qwen3_dense_topo(8);
    let qwen35 = qwen35_hybrid_topo_8l(4);
    let static_widened = CircuitPlacementKind::StaticHfSafetensors {
        static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 16 },
    };

    // 1. Valid positive controls:
    // 1a. Qwen3 StaticHfSafetensors + PermanentStatic + ResidualRotation & ReflexGateClamp -> Ok
    for static_mode in [
        StaticPlacementMode::WidenedMlp { widened_slots: 16 },
        StaticPlacementMode::ZeroWidenIdentity { widened_slots: 8 },
        StaticPlacementMode::NativeSlotReplace,
        StaticPlacementMode::ProjectedDenseAndVocab,
    ] {
        let loc_r = Locus::new();
        let loc_c = Locus::new();
        let valid_qwen3_static = loc_r
            .drives(Organ::ResidualRotation {
                layer: LayerIndex::new(2),
                target_dir: unit_vec(d, 0),
                angle: theta,
            })
            .and(loc_c.drives(Organ::ReflexGateClamp {
                target: DownstreamMlpTarget::adjacent_after(LayerIndex::new(4)),
                reflex_readout_dir: unit_vec(d, 1),
                benign_contrast: None,
                top_k_neurons: 4,
                angle: theta,
            }))
            .mounted_on(HostSpan::permanent_static());
        let plan = build_plan_v2(
            CircuitPlacementKind::StaticHfSafetensors { static_mode },
            qwen3.clone(),
            valid_qwen3_static,
        );
        plan.validate_topology_and_placement()
            .expect("permanent-static ResidualRotation + ReflexGateClamp must succeed on Qwen3");
    }

    // 1b. Qwen3.5 DynamicRuntimeSpan + DeltaNetControl(L1->L2) + SubmergedPointer(L2->L3) + Epistemic(L6->L7) -> Ok
    {
        let dn_win = DeltaNetWindow::before_deltanet(LayerIndex::new(2)).unwrap();
        let gqa3 = GqaWindow::before_gqa(LayerIndex::new(3)).unwrap();
        let gqa7 = GqaWindow::before_gqa(LayerIndex::new(7)).unwrap();
        let heads = NonEmptyHeads::try_new([0usize, 1]).unwrap();
        let bus7 = EpistemicBus::new(gqa7, heads.clone());
        let valid_qwen35 = Locus::new()
            .drives(Organ::DeltaNetControl {
                window: dn_win,
                actuation: DeltaNetActuation::DecayScrub {
                    flush_heads: vec![0],
                    lock_heads: vec![1],
                },
                angle: theta,
            })
            .mounted_on(HostSpan::orient_trunk())
            .and(
                Locus::new()
                    .drives(Organ::SubmergedPointer {
                        window: gqa3,
                        actuation: PointerActuation::CoupledGazeAndGate {
                            symbolic_copy_heads: heads,
                            broad_semantic_heads: vec![2],
                            passthrough_delta: vec![0.5; 4],
                            query_weight: 0.65,
                            gate_weight: 0.35,
                        },
                        angle: theta,
                    })
                    .mounted_on(HostSpan::mode_plan(Mode::Read)),
            )
            .and(
                bus7.stamp(EpistemicAxis::Provenance, Locus::new(), theta)
                    .mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::ToolObs))
                    .and(
                        bus7.read(EpistemicAxis::Provenance, Locus::new(), theta)
                            .mounted_on(
                                HostSpan::mode_payload(Mode::Read).with_mode_grammar(
                                    Mode::Read,
                                    GrammarCartridgeSpec::LarkGrammar(
                                        "start: \"SELECT 1;\"\n".to_string(),
                                    ),
                                ),
                            ),
                    ),
            );
        let plan = build_plan_v2(
            CircuitPlacementKind::DynamicRuntimeSpan,
            qwen35.clone(),
            valid_qwen35,
        );
        plan.validate_topology_and_placement()
            .expect("valid Qwen3.5 hybrid dynamic circuit must pass");
    }

    // 2. Reject DeltaNetControl over FullGqa (both Qwen3 pure-GQA and Qwen3.5 FullGqa L3):
    for (topo, target_dn) in [(qwen3.clone(), 2usize), (qwen35.clone(), 3usize)] {
        for actuation in [
            DeltaNetActuation::DecayScrub {
                flush_heads: vec![0],
                lock_heads: vec![1],
            },
            DeltaNetActuation::WriteShield {
                shield_heads: vec![0],
            },
        ] {
            let c = Locus::new()
                .drives(Organ::DeltaNetControl {
                    window: DeltaNetWindow::before_deltanet(LayerIndex::new(target_dn)).unwrap(),
                    actuation,
                    angle: theta,
                })
                .mounted_on(HostSpan::permanent_static());
            let err = build_plan_v2(CircuitPlacementKind::DynamicRuntimeSpan, topo.clone(), c)
                .validate_topology_and_placement()
                .expect_err("DeltaNetControl on FullGqa layer must fail");
            assert!(
                matches!(err, V2CompilerError::UnsupportedTopologyOrgan { .. }),
                "expected UnsupportedTopologyOrgan, got {err:?}"
            );
        }
    }

    // 3. Reject SubmergedPointer & EpistemicStamp/EpistemicRead on QueryLayout::Plain OR passthrough_rotary_dim == 0:
    let gqa3 = GqaWindow::before_gqa(LayerIndex::new(3)).unwrap();
    let copy_heads = NonEmptyHeads::try_new([0usize, 1]).unwrap();
    let squelch_heads = NonEmptyHeads::try_new([2usize]).unwrap();
    let plain_with_tail = qwen_topo(
        "Qwen/Qwen3-0.6B-Base",
        RmsNormWeightConvention::DirectWeight,
        QueryLayout::Plain,
        vec![LayerAttentionKind::FullGqa; 8],
        4,
    );
    let gated_zero_tail = qwen35_hybrid_topo_8l(0);

    for bad_topo in [&qwen3, &plain_with_tail, &gated_zero_tail] {
        let pass_len = bad_topo.passthrough_rotary_dim.max(1);
        let pointer_variants = [
            PointerActuation::GazePull {
                symbolic_copy_heads: copy_heads.clone(),
                passthrough_delta: vec![0.25; pass_len],
            },
            PointerActuation::CoupledGazeAndGate {
                symbolic_copy_heads: copy_heads.clone(),
                broad_semantic_heads: vec![2],
                passthrough_delta: vec![0.25; pass_len],
                query_weight: 0.65,
                gate_weight: 0.35,
            },
            PointerActuation::AttendNaturalKeys {
                symbolic_copy_heads: copy_heads.clone(),
                key_span: KeySpanLocus::new(),
            },
        ];
        for act in pointer_variants {
            let c = Locus::new()
                .drives(Organ::SubmergedPointer {
                    window: gqa3,
                    actuation: act,
                    angle: theta,
                })
                .mounted_on(HostSpan::permanent_static());
            let err = build_plan_v2(CircuitPlacementKind::DynamicRuntimeSpan, bad_topo.clone(), c)
                .validate_topology_and_placement()
                .expect_err("SubmergedPointer must reject Plain Q or passthrough_rotary_dim == 0");
            assert!(
                matches!(err, V2CompilerError::UnsupportedTopologyOrgan { .. }),
                "expected UnsupportedTopologyOrgan, got {err:?}"
            );
        }

        let bus = EpistemicBus::new(gqa3, copy_heads.clone());
        let ep_circuit = bus
            .stamp(EpistemicAxis::Provenance, Locus::new(), theta)
            .and(bus.read(EpistemicAxis::Provenance, Locus::new(), theta))
            .mounted_on(HostSpan::permanent_static());
        let err = build_plan_v2(
            CircuitPlacementKind::DynamicRuntimeSpan,
            bad_topo.clone(),
            ep_circuit,
        )
        .validate_topology_and_placement()
        .expect_err("EpistemicBus must reject Plain Q or passthrough_rotary_dim == 0");
        assert!(
            matches!(err, V2CompilerError::UnsupportedTopologyOrgan { .. }),
            "expected UnsupportedTopologyOrgan, got {err:?}"
        );
    }

    // FocusHeadGates specifically requires InterleavedOutputGate -> must fail on QueryLayout::Plain:
    for plain_topo in [&qwen3, &plain_with_tail] {
        let c = Locus::new()
            .drives(Organ::SubmergedPointer {
                window: gqa3,
                actuation: PointerActuation::FocusHeadGates {
                    boost_symbolic_copy_heads: vec![0],
                    squelch_broad_semantic_heads: squelch_heads.clone(),
                },
                angle: theta,
            })
            .mounted_on(HostSpan::permanent_static());
        let err = build_plan_v2(
            CircuitPlacementKind::DynamicRuntimeSpan,
            plain_topo.clone(),
            c,
        )
        .validate_topology_and_placement()
        .expect_err("FocusHeadGates must fail on QueryLayout::Plain");
        assert!(matches!(err, V2CompilerError::UnsupportedTopologyOrgan { .. }));
    }

    // 4. Reject DynamicBank switches & embedded runtime grammars under StaticHfSafetensors:
    let base_rot = || {
        Locus::new().drives(Organ::ResidualRotation {
            layer: LayerIndex::new(2),
            target_dir: unit_vec(d, 0),
            angle: theta,
        })
    };
    let forbidden_static_circuits = [
        base_rot().mounted_on(HostSpan::orient_trunk()),
        base_rot().mounted_on(HostSpan::mode_plan(Mode::Probe)),
        base_rot().mounted_on(HostSpan::mode_payload(Mode::Write)),
        // Decoupled axis: PermanentStatic weight mount carrying a constrained runtime mode_grammar!
        base_rot().mounted_on(HostSpan::permanent_static().with_mode_grammar(
            Mode::Read,
            GrammarCartridgeSpec::LarkGrammar("start: \"SELECT 1;\"\n".to_string()),
        )),
        // Nested DynamicBank inside an outer PermanentStatic wrapper:
        base_rot()
            .mounted_on(HostSpan::orient_trunk())
            .mounted_on(HostSpan::permanent_static()),
    ];
    for bad_circuit in forbidden_static_circuits {
        let err = build_plan_v2(static_widened.clone(), qwen3.clone(), bad_circuit)
            .validate_topology_and_placement()
            .expect_err("StaticHfSafetensors must reject dynamic banks and runtime grammars");
        assert!(
            matches!(err, V2CompilerError::UnsupportedTopologyOrgan { .. }),
            "expected UnsupportedTopologyOrgan under StaticHfSafetensors, got {err:?}"
        );
    }

    // Also verify lifted SQL dynamic plan fails when targeted at StaticHfSafetensors on Qwen3:
    let sql_plan =
        elaborate_sql_scale_circuit_plan(Some("Qwen/Qwen3.5-0.8B-Base"), 1024, Some(3), 6, None)
            .unwrap();
    let mut bad_sql_v2 = LoweredCircuitPlan::from_sql_plan(sql_plan);
    bad_sql_v2.placement = static_widened;
    bad_sql_v2.topology = Some(qwen3);
    assert!(matches!(
        bad_sql_v2.validate_topology_and_placement(),
        Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
    ));
}

#[derive(Debug, Clone, Copy)]
enum PropPlacement {
    StaticWidened,
    StaticNative,
    DynamicSpan,
    FixedExec,
}

#[derive(Debug, Clone, Copy)]
enum PropMount {
    PermanentPlain,
    PermanentWithGrammar,
    DynamicOrient,
    DynamicPayloadWithGrammar,
}

#[derive(Debug, Clone, Copy)]
enum PropOrgan {
    ResidualRot(usize),
    ReflexClamp(usize),
    DeltaNetScrub(usize),
    PointerGaze(usize),
    PointerCoupled(usize),
    EpistemicPair(usize),
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn proptest_topology_and_placement_matches_independent_guard_oracle(
        placement_kind in prop_oneof![
            Just(PropPlacement::StaticWidened),
            Just(PropPlacement::StaticNative),
            Just(PropPlacement::DynamicSpan),
            Just(PropPlacement::FixedExec),
        ],
        is_plain_q in any::<bool>(),
        has_passthrough_tail in any::<bool>(),
        schedule_bits in prop::collection::vec(any::<bool>(), 6),
        mount_kind in prop_oneof![
            Just(PropMount::PermanentPlain),
            Just(PropMount::PermanentWithGrammar),
            Just(PropMount::DynamicOrient),
            Just(PropMount::DynamicPayloadWithGrammar),
        ],
        organ_kind in prop_oneof![
            (0usize..6).prop_map(PropOrgan::ResidualRot),
            (1usize..6).prop_map(PropOrgan::ReflexClamp),
            (1usize..6).prop_map(PropOrgan::DeltaNetScrub),
            (1usize..6).prop_map(PropOrgan::PointerGaze),
            (1usize..6).prop_map(PropOrgan::PointerCoupled),
            (1usize..6).prop_map(PropOrgan::EpistemicPair),
        ],
    ) {
        let d = 16usize;
        let theta = ChordalAngleRad::new(0.30);
        let placement = match placement_kind {
            PropPlacement::StaticWidened => CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 8 },
            },
            PropPlacement::StaticNative => CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::NativeSlotReplace,
            },
            PropPlacement::DynamicSpan => CircuitPlacementKind::DynamicRuntimeSpan,
            PropPlacement::FixedExec => CircuitPlacementKind::FixedTensorExecutor {
                executor_id: "mux_v1".to_string(),
                max_state_registers: 4,
            },
        };
        let is_static_hf = matches!(placement, CircuitPlacementKind::StaticHfSafetensors { .. });
        let query_layout = if is_plain_q {
            QueryLayout::Plain
        } else {
            QueryLayout::InterleavedOutputGate
        };
        let passthrough_dim = if has_passthrough_tail { 4usize } else { 0usize };
        let schedule: Vec<LayerAttentionKind> = schedule_bits
            .iter()
            .map(|&is_gqa| {
                if is_gqa {
                    LayerAttentionKind::FullGqa
                } else {
                    LayerAttentionKind::GatedDeltaNet
                }
            })
            .collect();
        let norm_conv = if is_plain_q {
            RmsNormWeightConvention::DirectWeight
        } else {
            RmsNormWeightConvention::OnePlusOffset
        };
        let family = if is_plain_q {
            "Qwen/Qwen3-0.6B-Base"
        } else {
            "Qwen/Qwen3.5-0.8B-Base"
        };
        let topo = qwen_topo(family, norm_conv, query_layout, schedule.clone(), passthrough_dim);

        let span = match mount_kind {
            PropMount::PermanentPlain => HostSpan::permanent_static(),
            PropMount::PermanentWithGrammar => HostSpan::permanent_static().with_mode_grammar(
                Mode::Read,
                GrammarCartridgeSpec::LarkGrammar("start: \"SELECT 1;\"\n".to_string()),
            ),
            PropMount::DynamicOrient => HostSpan::orient_trunk(),
            PropMount::DynamicPayloadWithGrammar => HostSpan::mode_payload(Mode::Read)
                .with_mode_grammar(
                    Mode::Read,
                    GrammarCartridgeSpec::LarkGrammar("start: \"SELECT 1;\"\n".to_string()),
                ),
        };

        let copy_heads = NonEmptyHeads::try_new([0usize, 1]).unwrap();
        let raw_circuit = match organ_kind {
            PropOrgan::ResidualRot(l) => Locus::new().drives(Organ::ResidualRotation {
                layer: LayerIndex::new(l),
                target_dir: unit_vec(d, 0),
                angle: theta,
            }),
            PropOrgan::ReflexClamp(t) => Locus::new().drives(Organ::ReflexGateClamp {
                target: DownstreamMlpTarget::new(LayerIndex::new(t - 1), LayerIndex::new(t)).unwrap(),
                reflex_readout_dir: unit_vec(d, 1),
                benign_contrast: None,
                top_k_neurons: 2,
                angle: theta,
            }),
            PropOrgan::DeltaNetScrub(t) => Locus::new().drives(Organ::DeltaNetControl {
                window: DeltaNetWindow::before_deltanet(LayerIndex::new(t)).unwrap(),
                actuation: DeltaNetActuation::DecayScrub {
                    flush_heads: vec![0],
                    lock_heads: vec![1],
                },
                angle: theta,
            }),
            PropOrgan::PointerGaze(t) => Locus::new().drives(Organ::SubmergedPointer {
                window: GqaWindow::before_gqa(LayerIndex::new(t)).unwrap(),
                actuation: PointerActuation::GazePull {
                    symbolic_copy_heads: copy_heads,
                    passthrough_delta: vec![0.2; passthrough_dim.max(1)],
                },
                angle: theta,
            }),
            PropOrgan::PointerCoupled(t) => Locus::new().drives(Organ::SubmergedPointer {
                window: GqaWindow::before_gqa(LayerIndex::new(t)).unwrap(),
                actuation: PointerActuation::CoupledGazeAndGate {
                    symbolic_copy_heads: copy_heads,
                    broad_semantic_heads: vec![2],
                    passthrough_delta: vec![0.2; passthrough_dim.max(1)],
                    query_weight: 0.65,
                    gate_weight: 0.35,
                },
                angle: theta,
            }),
            PropOrgan::EpistemicPair(t) => {
                let bus = EpistemicBus::new(
                    GqaWindow::before_gqa(LayerIndex::new(t)).unwrap(),
                    copy_heads,
                );
                bus.stamp(EpistemicAxis::Provenance, Locus::new(), theta)
                    .and(bus.read(EpistemicAxis::Provenance, Locus::new(), theta))
            }
        };
        let circuit = raw_circuit.mounted_on(span);

        // Independent reference oracle:
        let mount_ok = !is_static_hf || matches!(mount_kind, PropMount::PermanentPlain);
        let organ_ok = match organ_kind {
            PropOrgan::ResidualRot(_) | PropOrgan::ReflexClamp(_) => true,
            PropOrgan::DeltaNetScrub(t) => schedule[t] == LayerAttentionKind::GatedDeltaNet,
            PropOrgan::PointerGaze(t)
            | PropOrgan::PointerCoupled(t)
            | PropOrgan::EpistemicPair(t) => {
                schedule[t] == LayerAttentionKind::FullGqa
                    && query_layout == QueryLayout::InterleavedOutputGate
                    && passthrough_dim > 0
            }
        };
        let expected_ok = mount_ok && organ_ok;

        let res = build_plan_v2(placement, topo, circuit).validate_topology_and_placement();
        if expected_ok {
            prop_assert!(res.is_ok(), "oracle expected Ok(()), got {res:?}");
        } else {
            prop_assert!(
                matches!(res, Err(V2CompilerError::UnsupportedTopologyOrgan { .. })),
                "oracle expected Err(UnsupportedTopologyOrgan), got {res:?}"
            );
        }
    }
}

#[test]
fn direct_weight_vs_one_plus_offset_geometry_hydration_and_checkpoint_extraction() {
    let dir = tempfile::tempdir().unwrap();
    let d = 16usize;
    let mut norm_w = vec![1.0; d];
    norm_w[0] = 2.0;
    norm_w[1] = 0.0; // DirectWeight scales coord 1 by 0.0; OnePlusOffset scales coord 1 by 1.0!
    let post_w = vec![0.5; d];

    let mut row_10 = vec![0.0; d];
    row_10[0] = 1.0;
    row_10[1] = 5.0;
    let mut row_11 = vec![0.0; d];
    row_11[2] = 1.0;

    let qwen3_dir = dir.path().join("qwen3_mini");
    let qwen35_dir = dir.path().join("qwen35_mini");
    std::fs::create_dir_all(&qwen3_dir).unwrap();
    std::fs::create_dir_all(&qwen35_dir).unwrap();
    write_mini_ckpt(&qwen3_dir, "qwen3", &norm_w, &post_w, &[(10, row_10.clone()), (11, row_11.clone())]);
    write_mini_ckpt(&qwen35_dir, "qwen3_5_text", &norm_w, &post_w, &[(10, row_10), (11, row_11)]);

    let opts = CheckpointGeometryOptions::new(Some(0), &[10, 11])
        .with_gqa_layers(LayerExtractionScope::None)
        .with_deltanet_layers(LayerExtractionScope::None);

    let geom_q3 =
        CompilerWeightGeometrySpec::extract_from_checkpoint(&qwen3_dir, &opts).expect("qwen3 extract");
    let geom_q35 =
        CompilerWeightGeometrySpec::extract_from_checkpoint(&qwen35_dir, &opts).expect("qwen35 extract");

    let contrast = TokenReadoutContrastSpec {
        promote_token_ids: vec![TokenId::new(10)],
        suppress_token_ids: vec![TokenId::new(11)],
        competitor_by_row: BTreeMap::new(),
        suppress_weight: 0.0,
    };
    let v_q3 = geom_q3.derive_safe_token_readout_vector(&contrast).unwrap();
    let v_q35 = geom_q35.derive_safe_token_readout_vector(&contrast).unwrap();

    // Analytical ground truth:
    // DirectWeight: [1.0 * 2.0, 5.0 * 0.0, ...] -> unit [1.0, 0.0, ...]
    // OnePlusOffset: [1.0 * 3.0, 5.0 * 1.0, ...] -> unit [3/sqrt(34), 5/sqrt(34), ...]
    assert!((v_q3[0] - 1.0).abs() < 1e-6, "DirectWeight v_q3[0]={}", v_q3[0]);
    assert!(v_q3[1].abs() < 1e-6, "DirectWeight must zero coord 1 when w_1 == 0, got {}", v_q3[1]);
    let exp_q35_0 = 3.0 / 34.0_f64.sqrt();
    let exp_q35_1 = 5.0 / 34.0_f64.sqrt();
    assert!((v_q35[0] - exp_q35_0).abs() < 1e-3, "OnePlusOffset v_q35[0]={}", v_q35[0]);
    assert!((v_q35[1] - exp_q35_1).abs() < 1e-3, "OnePlusOffset v_q35[1]={}", v_q35[1]);

    // Verify JSON `"rmsnorm_convention": "direct_weight"` + `.safetensors` sidecar end-to-end compile_cartridge:
    let d_full = 32usize;
    let mut full_norm = vec![1.0; d_full];
    full_norm[4] = 2.0;
    full_norm[5] = 0.0; // Coord 5 zeroed under DirectWeight, 1.0 under OnePlusOffset!
    let full_gamma = full_norm.clone();

    let run_sidecar_compile = |conv_str: &str, sub_name: &str| -> WireCartridgeManifestJson {
        let sub = dir.path().join(sub_name);
        std::fs::create_dir_all(&sub).unwrap();
        let sc_path = sub.join("cap.safetensors");
        let (mut spec_json, _raw_sha) =
            export_spec_to_pure_sidecar(sidecar_fixture(full_norm.clone(), full_gamma.clone()), &sc_path);
        spec_json["compiler_weight_geometry"]["rmsnorm_convention"] =
            serde_json::Value::String(conv_str.to_string());
        spec_json["compiler_weight_geometry"]["qk_layer_vectors"]["18"]["rmsnorm_convention"] =
            serde_json::Value::String(conv_str.to_string());
        let in_path = sub.join("input.json");
        let out_path = sub.join("manifest.json");
        std::fs::write(&in_path, serde_json::to_string(&spec_json).unwrap()).unwrap();
        let (manifest, _) = compile_cartridge(
            &in_path,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::ProductionCheckpointOnly,
            &out_path,
        )
        .unwrap_or_else(|e| panic!("compile_cartridge({conv_str}) failed: {e:#}"));
        manifest
    };

    let m_direct = run_sidecar_compile("direct_weight", "compile_direct");
    let m_offset = run_sidecar_compile("one_plus_offset", "compile_offset");

    // Compare `w_down` readout columns on `ModePayload:READ` (`payload_read_tok100`) and `OrientTrunk` (`orient_probe_l22`):
    let read_bank = portia_core::WireBankKey(portia_core::CartridgeBank::ModePayload(Mode::Read));
    let orient_bank = portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk);
    let pay_direct = &m_direct.banks[&read_bank][&LayerIndex::new(22)][0].w_down;
    let pay_offset = &m_offset.banks[&read_bank][&LayerIndex::new(22)][0].w_down;
    let orient_direct = &m_direct.banks[&orient_bank][&LayerIndex::new(22)][0].w_down;
    let orient_offset = &m_offset.banks[&orient_bank][&LayerIndex::new(22)][0].w_down;
    assert!(!m_direct.permanent_static[&LayerIndex::new(18)].is_empty());

    let flat_cos = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f64 {
        let fa: Vec<f64> = a.iter().flatten().map(|&x| f64::from(x)).collect();
        let fb: Vec<f64> = b.iter().flatten().map(|&x| f64::from(x)).collect();
        let na = dot_f64(&fa, &fa).sqrt().max(1e-12);
        let nb = dot_f64(&fb, &fb).sqrt().max(1e-12);
        dot_f64(&fa, &fb) / (na * nb)
    };
    assert!(
        flat_cos(pay_direct, pay_offset) < 0.95,
        "token readout w_down must differ between DirectWeight and OnePlusOffset when norm_weight[5] == 0.0"
    );
    assert!(
        flat_cos(orient_direct, orient_offset) < 0.95,
        "mode readout w_down must differ between DirectWeight and OnePlusOffset when norm_weight[5] == 0.0"
    );
}

#[test]
fn r2_23_sidecar_binding_verifies_neg_zero_sha_tamper_byte_flip_and_rejects_mixed_json() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Direct `bind_and_verify_activation_sidecar`: `-0.0` vs `+0.0` raw vs logical SHA-256:
    let pos_vals: [f64; 4] = [0.0, 1.25, 0.0, -3.5];
    let neg_vals: [f64; 4] = [-0.0, 1.25, -0.0, -3.5];
    assert_eq!(neg_vals[0].to_bits(), 0x8000_0000_0000_0000);

    let write_raw_f64_st = |path: &Path, vals: &[f64]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F64, vec![1, vals.len()], &bytes).unwrap();
        serialize_to_file(vec![("activations.22", view)], None, path).unwrap();
    };
    let pos_path = dir.path().join("pos_zero.safetensors");
    let neg_path = dir.path().join("neg_zero.safetensors");
    write_raw_f64_st(&pos_path, &pos_vals);
    write_raw_f64_st(&neg_path, &neg_vals);

    let (rcpt_pos, mats_pos) =
        bind_and_verify_activation_sidecar(&pos_path, None, None).expect("pos sidecar");
    let (rcpt_neg, mats_neg) =
        bind_and_verify_activation_sidecar(&neg_path, None, None).expect("neg sidecar");

    assert_ne!(
        rcpt_pos.raw_safetensors_sha256, rcpt_neg.raw_safetensors_sha256,
        "raw file SHA-256 must distinguish -0.0 bytes from +0.0 bytes"
    );
    assert_eq!(
        rcpt_pos.logical_capture_sha256, rcpt_neg.logical_capture_sha256,
        "logical capture SHA-256 must canonicalize -0.0 -> +0.0"
    );
    assert_eq!(mats_neg["activations.22"][0][0].to_bits(), 0);
    assert_eq!(mats_pos, mats_neg);

    // Matching raw + cross-verified logical SHA succeeds:
    bind_and_verify_activation_sidecar(
        &neg_path,
        Some(&rcpt_neg.raw_safetensors_sha256),
        Some(&rcpt_pos.logical_capture_sha256),
    )
    .expect("matching raw_neg + canonical logical_pos SHA must pass");

    // Mismatched expected raw or logical SHA -> SidecarBindingMismatch:
    assert!(matches!(
        bind_and_verify_activation_sidecar(
            &neg_path,
            Some(&rcpt_pos.raw_safetensors_sha256),
            None,
        ),
        Err(V2CompilerError::SidecarBindingMismatch { .. })
    ));
    assert!(matches!(
        bind_and_verify_activation_sidecar(&pos_path, None, Some(OTHER_SHA)),
        Err(V2CompilerError::SidecarBindingMismatch { .. })
    ));

    // Flip 1 mantissa payload byte on disk -> SidecarBindingMismatch on both raw & logical checks:
    let tampered_path = dir.path().join("tampered.safetensors");
    std::fs::copy(&pos_path, &tampered_path).unwrap();
    flip_st_byte(&tampered_path);
    assert!(matches!(
        bind_and_verify_activation_sidecar(
            &tampered_path,
            Some(&rcpt_pos.raw_safetensors_sha256),
            None,
        ),
        Err(V2CompilerError::SidecarBindingMismatch { .. })
    ));
    assert!(matches!(
        bind_and_verify_activation_sidecar(
            &tampered_path,
            None,
            Some(&rcpt_pos.logical_capture_sha256),
        ),
        Err(V2CompilerError::SidecarBindingMismatch { .. })
    ));

    // 2. End-to-end `CompileCartridgeInputSpec` `"activations_safetensors_sha256"` tamper check:
    let d = 32usize;
    let base_spec = sidecar_fixture(vec![0.1; d], vec![0.1; d]);
    let tamper_dir = dir.path().join("e2e_tamper");
    std::fs::create_dir_all(&tamper_dir).unwrap();
    let sc_file = tamper_dir.join("sidecar.safetensors");
    let (spec_json, _orig_sha) = export_spec_to_pure_sidecar(base_spec.clone(), &sc_file);
    let in_json = tamper_dir.join("input.json");
    let out_json = tamper_dir.join("out.json");
    std::fs::write(&in_json, serde_json::to_string(&spec_json).unwrap()).unwrap();

    // Intact sidecar compiles cleanly:
    compile_cartridge(
        &in_json,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_json,
    )
    .expect("intact sidecar with matching activations_safetensors_sha256 must compile");

    // Flip 1 mantissa byte in sidecar.safetensors -> compile_cartridge must reject with SidecarBindingMismatch!
    flip_st_byte(&sc_file);
    let tamper_err = compile_cartridge(
        &in_json,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_json,
    )
    .expect_err("tampered sidecar must fail compile_cartridge");
    let matched_sidecar_err = tamper_err.chain().any(|c| {
        matches!(
            c.downcast_ref::<V2CompilerError>(),
            Some(V2CompilerError::SidecarBindingMismatch { .. })
        )
    }) || format!("{tamper_err:#}").contains("sidecar SHA-256 binding mismatch");
    assert!(
        matched_sidecar_err,
        "expected SidecarBindingMismatch on tampered sidecar, got: {tamper_err:#}"
    );

    // 3. Reject mixed inline + sidecar JSON (TOCTOU / split-brain provenance bypass guard):
    let mixed_dir = dir.path().join("mixed_json");
    std::fs::create_dir_all(&mixed_dir).unwrap();
    let clean_sc = mixed_dir.join("clean.safetensors");
    let (clean_json, _) = export_spec_to_pure_sidecar(base_spec, &clean_sc);

    let mut mixed_acts = clean_json.clone();
    mixed_acts["activations"] = serde_json::json!({ "22": [vec![1.0_f64; d]] });

    let mut mixed_res = clean_json.clone();
    mixed_res["residuals"] = serde_json::json!({ "22": [vec![1.0_f64; d]] });

    let mut mixed_bg = clean_json.clone();
    mixed_bg["background_activations"] = serde_json::json!([vec![1.0_f64; d]]);

    let mut mixed_geom = clean_json;
    mixed_geom["compiler_weight_geometry"]["vocab_top_k_eigvecs"] =
        serde_json::json!([vec![1.0_f64; d]]);

    for (label, bad_json) in [
        ("inline_activations", mixed_acts),
        ("inline_residuals", mixed_res),
        ("inline_background", mixed_bg),
        ("inline_geometry_2d", mixed_geom),
    ] {
        let bad_in = mixed_dir.join(format!("{label}.json"));
        let bad_out = mixed_dir.join(format!("{label}_out.json"));
        std::fs::write(&bad_in, serde_json::to_string(&bad_json).unwrap()).unwrap();
        assert!(
            compile_cartridge(
                &bad_in,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
                &bad_out,
            )
            .is_err(),
            "mixed {label} + activations_safetensors JSON must fail closed"
        );
    }
}
