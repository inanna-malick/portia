//! SQL sidecar fixtures shared by the representation, binding, and native realization tests.
use portia_compiler::cartridge_compile::{
    realize_native_leaves, BackgroundActivationsSpec, CompileCartridgeInputSpec,
    CompileProvenanceReceipt, CompileSessionMutability, CompilerWeightGeometrySpec, MountTarget,
    PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy, TokenReadoutContrastSpec,
};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::write_f64_row_matrices_sidecar;
use portia_core::{LayerIndex, Mode, MountPolicy};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub fn obligation(
    id: &str,
    mount: MountPolicy,
    mode: Option<Mode>,
    layer: usize,
    positive: [usize; 2],
    negative: [usize; 2],
    contrast: Option<TokenReadoutContrastSpec>,
) -> PipeSlotObligationSpec {
    PipeSlotObligationSpec {
        obligation_id: id.to_owned(),
        organ: None,
        readout_contrast: contrast,
        mount: MountTarget::resolved(mount),
        expected_mode: mode,
        layer: LayerIndex::new(layer),
        slots: SlotRange::try_new(0, 2).unwrap(),
        positive_prompt_indices: positive.to_vec(),
        negative_prompt_indices: negative.to_vec(),
        background_prompt_indices: vec![4, 5, 6, 7],
        v_target: Vec::new(),
        theta_rad: 0.62,
        gate_target: 3.4,
        gate_neg_target: -8.2,
    }
}

pub fn sql_capture(
    revision: &str,
    obligations: Vec<PipeSlotObligationSpec>,
    geometry: CompilerWeightGeometrySpec,
) -> CompileCartridgeInputSpec {
    let d = geometry.norm_weight.len();
    let mut rows = vec![vec![0.0; d]; 8];
    for (idx, row) in rows.iter_mut().enumerate() {
        row[0] = 2.1;
        row[1] = if idx < 2 {
            2.6 + 0.05 * idx as f64
        } else {
            -1.15
        };
        row[2] = if (2..4).contains(&idx) {
            2.55 + 0.04 * idx as f64
        } else {
            -1.05 - 0.02 * idx as f64
        };
        row[3 + idx % 5] = 0.07 * (idx + 1) as f64;
    }
    let backgrounds = (0..6)
        .map(|i| {
            let mut row = vec![0.0; d];
            row[0] = 1.9;
            row[12 + i % 4] = 0.35 * (i + 1) as f64;
            row
        })
        .collect();
    let at_both_layers = |rows: Vec<Vec<f64>>| {
        BTreeMap::from([
            (LayerIndex::new(18), rows.clone()),
            (LayerIndex::new(22), rows),
        ])
    };
    let residuals = at_both_layers(
        rows.iter()
            .map(|row| row.iter().map(|x| x * 3.75).collect())
            .collect(),
    );
    let activations = at_both_layers(rows);
    let background_activations = at_both_layers(backgrounds);
    CompileCartridgeInputSpec {
        activations,
        residuals: Some(residuals),
        obligations: Some(obligations),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some(revision.to_owned()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(32),
        compiler_weight_geometry: Some(geometry),
        background_activations: Some(BackgroundActivationsSpec::ByLayer(background_activations)),
        ..Default::default()
    }
}

pub fn write_sidecar(
    spec: &mut CompileCartridgeInputSpec,
    path: &Path,
    relative_path: impl Into<PathBuf>,
    mut matrices: BTreeMap<String, Vec<Vec<f64>>>,
) {
    for (layer, rows) in std::mem::take(&mut spec.activations) {
        matrices.insert(format!("activations.{layer}"), rows);
    }
    if let Some(residuals) = spec.residuals.take() {
        for (layer, rows) in residuals {
            matrices.insert(format!("residuals.{layer}"), rows);
        }
    }
    match spec.background_activations.take() {
        Some(BackgroundActivationsSpec::ByLayer(layers)) => {
            for (layer, rows) in layers {
                matrices.insert(format!("background_activations.{layer}"), rows);
            }
        }
        Some(BackgroundActivationsSpec::Flat(rows)) => {
            matrices.insert("background_activations".to_owned(), rows);
        }
        None => {}
    }
    let views = matrices
        .iter()
        .map(|(key, rows)| (key.clone(), rows.as_slice()))
        .collect();
    write_f64_row_matrices_sidecar(path, &views).unwrap();
    spec.activations_safetensors = Some(relative_path.into());
}

pub fn realize(
    path: &Path,
) -> anyhow::Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    realize_native_leaves(
        path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        CompileCartridgeInputSpec::reject_embedded_plan,
    )
}
