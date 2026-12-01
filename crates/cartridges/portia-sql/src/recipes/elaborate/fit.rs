//! Bind solver operations to the physical leaves that consume their tensors.
use super::*;
use portia_compiler::cartridge_compile::gpu_fit::{
    FitKernel, FitProgram, FitReceiver, PlannedKernel,
};

fn operation(
    key: String,
    layer: LayerIndex,
    kernel: FitKernel,
    receivers: Vec<FitReceiver>,
) -> PlannedKernel {
    let inputs = kernel
        .inputs()
        .iter()
        .map(|&port| (port.to_owned(), format!("operands.{key}.{port}")))
        .collect();
    PlannedKernel {
        key,
        layer,
        kernel,
        inputs,
        receivers,
        depends_on: Vec::new(),
    }
}

pub(in crate::recipes) fn sql_fit_program(
    recipe: &SqlRecipe,
    require_all_leaves: bool,
) -> Result<FitProgram, V2CompilerError> {
    let mut kernels = Vec::new();
    if let Some(source) = recipe.aux_layer {
        let paired: Vec<_> = recipe
            .ribbon_bridge
            .wires
            .iter()
            .filter(|w| {
                w.dual_seat_at_target && !recipe.orient_router.margin_assists.contains_key(&w.rule)
            })
            .collect();
        // A d-dimensional model cannot measure more than d orthogonal columns
        // at once. Retain every paired seat in successive finite-rank solves.
        for (batch, group) in paired.chunks(recipe.d_model.clamp(1, 48)).enumerate() {
            let mut receivers = Vec::new();
            for (column, wire) in group.iter().enumerate() {
                receivers.push(FitReceiver::Transport {
                    leaf: format!("ribbon_{}", wire.rule),
                    column,
                    at_destination: false,
                });
                receivers.push(FitReceiver::Transport {
                    leaf: wire.rule.to_string(),
                    column,
                    at_destination: true,
                });
            }
            kernels.push(operation(
                format!("sql_laminar_{batch}"),
                LayerIndex::new(source),
                FitKernel::LaminarTransport {
                    dst_layer: LayerIndex::new(recipe.target_layer),
                    channels: group.len(),
                    probe_rank: recipe.d_model.min(48),
                    fd_eps: 0.05,
                },
                receivers,
            ));
        }
    }
    if recipe.stance.is_some() {
        if let Some(bridge) = recipe
            .relational_epistemic_bridge
            .as_ref()
            .filter(|b| b.enabled)
        {
            if bridge.rank_r != 1 {
                return Err(V2CompilerError::WireIntegrity(
                    "SQL S2 requires one physical key and query pair per rank".into(),
                ));
            }
            let gqa = recipe
                .relay_layers
                .ok_or_else(|| {
                    V2CompilerError::WireIntegrity("SQL S2 lacks measured relay topology".into())
                })?
                .gqa()?;
            let source = gqa.get().checked_sub(1).ok_or_else(|| {
                V2CompilerError::WireIntegrity("SQL S2 requires a preceding native MLP".into())
            })?;
            kernels.push(operation(
                "sql_schema_nope".into(),
                LayerIndex::new(source),
                FitKernel::NopeRelationalBridge {
                    rank: 1,
                    gqa_layer: gqa,
                    copy_heads: (0..bridge.copy_head_count).collect(),
                },
                vec![
                    FitReceiver::Key {
                        leaf: "schema_identifier_key".into(),
                        channel: 0,
                    },
                    FitReceiver::Query {
                        leaf: "select_identifier_query".into(),
                        channel: 0,
                    },
                ],
            ));
        }
    }
    if let Some(clipboard) = recipe.stance.as_ref().and_then(|stance| stance.clipboard.as_ref()) {
        let mut document = portia_compiler::ir::IrDocument::new();
        document.serialize_circuit_json(&recipe.circuit)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        for slot in &clipboard.slots {
            let published = document.published_id(slot.id).ok_or_else(|| {
                V2CompilerError::WireIntegrity("SQL clipboard declaration is outside its circuit".into())
            })?;
            kernels.push(operation(
                format!("sql_clipboard_{}", published.symbol()),
                clipboard.layer,
                FitKernel::SemanticDarkControl { ridge: 1e-6, margin: 2. },
                vec![FitReceiver::Clipboard { leaf: "obligation_clipboard".into(), slot: published }],
            ));
        }
    }
    let authored = recipe.native_measurement_duties();
    for (index,kernel) in kernels.iter_mut().enumerate() {
        if require_all_leaves {
            // The kernel declaration already binds its scoped receiver and port names.
            // Tensor keys address independent arrays within this one content-bound program.
            for (port,address) in &mut kernel.inputs { *address=format!("fit.{index}.{port}"); }
        }
        for receiver in &mut kernel.receivers {
            let name = match receiver {
                FitReceiver::Transport { leaf, .. } | FitReceiver::Key { leaf, .. }
                | FitReceiver::Query { leaf, .. } | FitReceiver::Clipboard { leaf, .. } => leaf,
            };
            let mut matches = authored.iter().filter(|d| &d.name == name);
            let leaf = matches.next().filter(|_| matches.next().is_none()).ok_or_else(||
                V2CompilerError::WireIntegrity(format!("SQL analytical receiver {name} must resolve to one declared leaf"))
            )?;
            name.clone_from(&leaf.scoped);
        }
    }
    let required_stages = if require_all_leaves { Default::default() } else {recipe.circuit.capture_plan()?.candidates.into_iter()
        .map(|candidate| candidate.rule)
        .chain(kernels.iter().map(|kernel| kernel.key.clone()))
        .collect()};
    Ok(FitProgram {
        require_all_leaves,
        required_stages,
        required_packs: ["original", "logbook", "journal", "docket"]
            .map(str::to_owned)
            .into(),
        kernels,
        grammar_only: None,
    })
}
