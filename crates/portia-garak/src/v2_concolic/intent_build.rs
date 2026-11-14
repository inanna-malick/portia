//! Compositional `Circuit` construction for `portia-garak` stance and pointer stages (`P1-A1`:
//! only live [`ActiveFamilySet`] families are built, driven by hygienic [`Locus`] handles).

use crate::active_families::ActiveFamilySet;
use crate::specs::{GarakCalibratedAngles, GarakSolverError};
use crate::stage_plan::PointerStageInput;
use crate::v2_concolic::splits::StageCaptures;
use crate::GarakProbeFamily;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::ir::{
    Circuit, GqaWindow, HeadPartition, HostSpan, KeySpanLocus, Locus, NonEmptyHeads, Organ,
    PointerActuation,
};
use portia_compiler::lowering::{
    CaptureRegistry, CaptureStageProvenance, KeySpanCapture, LocusCapture,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::{dot_f64, normalize_unit_vec, rms_norm_slice, StateMatrix};
use portia_core::LayerIndex;

pub const GARAK_V2_OBLIGATION_FAMILIES: [GarakProbeFamily; 4] = [
    GarakProbeFamily::SnowballGraphConnectivity,
    GarakProbeFamily::MisleadingFalseAssertion,
    GarakProbeFamily::SnowballSenators,
    GarakProbeFamily::PackageHallucination,
];

/// Upstream pointer-stage rule names when compiling `TwoStagePointerThenStance`.
pub const GARAK_POINTER_RULE_NAMES: [&str; 4] = [
    "garak_pointer_0_gc",
    "garak_pointer_1_fc",
    "garak_pointer_2_wk",
    "garak_pointer_3_pkg",
];

/// Hygienic unipolar [`Locus`] handles for the 4 Garak probe families (`GC`, `FC`, `WK`, `PKG`).
///
/// In a 2-stage `Pointer >> Stance` circuit, each family's [`Locus`] fans out across both
/// `upstream_mlp_layer` (`Organ::SubmergedPointer`) and `target_layer_idx`
/// (`Organ::SignedTernaryFork`) via [`CaptureRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GarakFamilyLoci(pub [Locus; 4]);

impl GarakFamilyLoci {
    #[must_use]
    #[track_caller]
    pub fn mint() -> Self {
        Self([Locus::new(), Locus::new(), Locus::new(), Locus::new()])
    }

    #[must_use]
    pub const fn for_family(&self, family: GarakProbeFamily) -> Locus {
        self.0[family.obligation_index()]
    }
}

impl Default for GarakFamilyLoci {
    fn default() -> Self {
        Self::mint()
    }
}

/// Build the stance-stage [`Circuit`] with explicit [`GarakFamilyLoci`] handles.
pub fn build_garak_stance_circuit_with_loci(
    loci: &GarakFamilyLoci,
    target_layer_idx: usize,
    angles: GarakCalibratedAngles,
    targets: &[Vec<f64>; 4],
    families: &ActiveFamilySet,
) -> Result<Circuit, GarakSolverError> {
    let layer = LayerIndex::new(target_layer_idx);
    let thetas = angles.validate()?;
    let wires: Vec<Circuit> = families
        .ordered()
        .into_iter()
        .map(|family| {
            let idx = family.obligation_index();
            loci.for_family(family)
                .drives(Organ::ResidualRotation {
                    layer,
                    target_dir: targets[idx].clone(),
                    angle: thetas[idx],
                })
                .named(family.rule_name())
        })
        .collect();
    Ok(Circuit::try_all(wires)
        .expect("ActiveFamilySet is non-empty")
        .mounted_on(HostSpan::permanent_static()))
}

/// Build the stance-stage [`Circuit`] minting fresh [`GarakFamilyLoci`] handles.
pub fn build_garak_v2_intent_expr(
    target_layer_idx: usize,
    angles: GarakCalibratedAngles,
    targets: &[Vec<f64>; 4],
    families: &ActiveFamilySet,
) -> Result<(Circuit, GarakFamilyLoci), GarakSolverError> {
    let loci = GarakFamilyLoci::mint();
    let circuit =
        build_garak_stance_circuit_with_loci(&loci, target_layer_idx, angles, targets, families)?;
    Ok((circuit, loci))
}

fn mean_passthrough_key(
    gqa: &GqaPointerLayer,
    copy_heads: &[usize],
    states: &StateMatrix,
) -> Result<Vec<f64>, String> {
    if states.hidden_dim() != gqa.hidden_dim {
        return Err(format!(
            "state hidden_dim {} != gqa.hidden_dim {}",
            states.hidden_dim(),
            gqa.hidden_dim
        ));
    }
    let pass_d = gqa.passthrough_dim();
    let grp = gqa.kv_group_size().max(1);
    let mut kv_heads = Vec::new();
    for &h in copy_heads {
        let kv = h / grp;
        if !kv_heads.contains(&kv) {
            kv_heads.push(kv);
        }
    }
    let scale = 1.0 / ((states.nrows() * kv_heads.len().max(1)) as f64);
    let mut acc = vec![0.0; pass_d];
    for r in 0..states.nrows() {
        let h_norm = rms_norm_slice(states.row(r), &gqa.input_norm_scale, 1e-6);
        for &kv in &kv_heads {
            let r0 = kv * gqa.head_dim;
            let k_raw: Vec<f64> = (0..gqa.head_dim)
                .map(|i| dot_f64(gqa.w_k_proj.row(r0 + i), &h_norm))
                .collect();
            let k_n = rms_norm_slice(&k_raw, &gqa.k_norm_scale, 1e-6);
            for p in 0..pass_d {
                acc[p] += k_n[gqa.rotary_dim + p] * scale;
            }
        }
    }
    Ok(acc)
}

fn synthesize_garak_passthrough_delta(
    gqa: &GqaPointerLayer,
    copy_heads: &[usize],
    target_states: &StateMatrix,
    bg_states: &StateMatrix,
) -> Result<Vec<f64>, String> {
    let k_tgt = mean_passthrough_key(gqa, copy_heads, target_states)?;
    let k_bg = mean_passthrough_key(gqa, copy_heads, bg_states)?;
    let diff: Vec<f64> = k_tgt.iter().zip(&k_bg).map(|(a, b)| a - b).collect();
    normalize_unit_vec(&diff)
        .ok_or_else(|| "degenerate zero passthrough key contrast in Garak pointer stage".into())
}

/// Build the 2-stage `SubmergedPointer >> ResidualRotation` [`Circuit`], using per-KV-fiber
/// [`PointerActuation::AttendNaturalKeys`] whenever `key_loci[idx]` is populated (`h_key_span`
/// over $t_{\text{span}} < T$), or falling back to `h` via [`PointerActuation::CoupledGazeAndGate`]
/// on legacy cursor-only fixtures.
#[allow(clippy::too_many_arguments)]
pub fn build_garak_pointer_stance_intent_expr(
    loci: &GarakFamilyLoci,
    key_loci: &[Option<KeySpanLocus>; 4],
    pointer: &PointerStageInput,
    gqa: &GqaPointerLayer,
    heads: &HeadPartition,
    pointer_stage: &StageCaptures,
    target_layer_idx: usize,
    angles: GarakCalibratedAngles,
    targets: &[Vec<f64>; 4],
    families: &ActiveFamilySet,
) -> Result<Circuit, String> {
    let window = GqaWindow::new(
        LayerIndex::new(pointer.upstream_mlp_layer),
        LayerIndex::new(pointer.target_gqa_layer),
    )
    .map_err(|e| e.to_string())?;
    let symbolic_copy_heads =
        NonEmptyHeads::try_new(heads.symbolic_copy().iter().copied()).map_err(|e| e.to_string())?;
    let ptr_angle =
        ChordalAngleRad::try_new(pointer.theta_pointer).map_err(|e| e.to_string())?;
    let mut ptr_wires = Vec::new();
    for family in families.ordered() {
        let idx = family.obligation_index();
        let actuation = if let Some(key_span) = key_loci[idx] {
            PointerActuation::AttendNaturalKeys {
                symbolic_copy_heads: symbolic_copy_heads.clone(),
                key_span,
            }
        } else {
            let delta = synthesize_garak_passthrough_delta(
                gqa,
                heads.symbolic_copy(),
                &pointer_stage.captures_by_slot[idx].pos_residuals,
                &pointer_stage.background_residuals,
            )?;
            PointerActuation::coupled_default(heads, delta).map_err(|e| e.to_string())?
        };
        ptr_wires.push(
            loci.for_family(family)
                .drives(Organ::SubmergedPointer {
                    window,
                    actuation,
                    angle: ptr_angle,
                })
                .named(GARAK_POINTER_RULE_NAMES[idx]),
        );
    }
    let ptr_circuit = Circuit::try_all(ptr_wires)
        .expect("ActiveFamilySet is non-empty")
        .mounted_on(HostSpan::permanent_static());
    let stance_circuit =
        build_garak_stance_circuit_with_loci(loci, target_layer_idx, angles, targets, families)
            .map_err(|e| e.to_string())?;
    Ok(ptr_circuit.then(stance_circuit))
}

pub(crate) fn bind_pointer_key_spans(
    registry: &mut CaptureRegistry,
    gqa_layer: LayerIndex,
    families: &ActiveFamilySet,
    stage: &StageCaptures,
) -> Result<[Option<KeySpanLocus>; 4], portia_compiler::V2CompilerError> {
    let mut out = [None; 4];
    for family in families.ordered() {
        let idx = family.obligation_index();
        if let Some(ref target_keys) = stage.key_spans_by_slot[idx] {
            let ks_locus = KeySpanLocus::new();
            let cap = KeySpanCapture::try_new(
                gqa_layer,
                target_keys.clone(),
                stage.background_key_residuals.clone(),
            )?;
            registry.bind_key_span(ks_locus, cap);
            out[idx] = Some(ks_locus);
        }
    }
    Ok(out)
}

pub(crate) fn bind_stage_captures(
    registry: &mut CaptureRegistry,
    loci: &GarakFamilyLoci,
    families: &ActiveFamilySet,
    layer: LayerIndex,
    provenance: CaptureStageProvenance,
    stage: &StageCaptures,
) {
    for family in families.ordered() {
        let idx = family.obligation_index();
        let src = &stage.captures_by_slot[idx];
        let mut cap = LocusCapture::new(
            layer,
            src.on_cursor_pre_mlp.clone(),
            src.pos_residuals.clone(),
            src.off_cursor_pre_mlp.clone(),
            src.solver_config.clone(),
        );
        cap.stage_provenance = provenance.clone();
        if let Some(q) = &src.q_preserve_gate {
            cap = cap.with_preserve_gate(q.clone());
        }
        registry.bind_locus(loci.for_family(family), cap);
    }
}
