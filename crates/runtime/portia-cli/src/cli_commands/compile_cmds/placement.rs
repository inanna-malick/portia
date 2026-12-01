//! Enumerate the allocator's candidate probe contexts before a physical measurement exists.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::{
    category_v2::CategoryV2CompileInputSpec, CompileCartridgeInputSpec,
};
use portia_compiler::ir::{Circuit, PlanTopologyWitness};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) fn emit(input: &Path, output: &Path) -> Result<()> {
    let bytes = std::fs::read(input)?;
    fn request(
        circuit: &Circuit,
        checkpoint: &PlanTopologyWitness,
        revision: Option<&str>,
        capacity: usize,
        plan: &impl Serialize,
    ) -> Result<serde_json::Value> {
        let topology = circuit
            .placement_topology()?
            .context("a placement request needs a profile-guided circuit")?;
        ensure!(
            topology.total_physical_layers() == checkpoint.layer_attention_kinds.len(),
            "circuit visits disagree with the physical checkpoint"
        );
        let candidates = circuit.placement_measurement_requests(topology, capacity, None)?;
        Ok(serde_json::json!({
            "schema_version": "portia-placement-measurement-request-v1",
            "plan_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(plan)?)),
            "checkpoint": { "compatibility": checkpoint.compatibility, "revision": revision.filter(|s|!s.is_empty()).context("placement requires the captured checkpoint revision")? },
            "topology":topology, "candidates": candidates,
        }))
    }
    let request = if portia_compiler::cartridge_compile::is_category_v2_compile_input(input)? {
        let spec: CategoryV2CompileInputSpec = serde_json::from_slice(&bytes)?;
        let p = spec.plan.lowered();
        request(
            p.circuit.as_ref().context("missing placement circuit")?,
            p.topology.as_ref().context("missing physical topology")?,
            spec.options.checkpoint_revision.as_deref(),
            spec.options.placement_capacity(&p.placement)?,
            p,
        )?
    } else {
        let capture: CompileCartridgeInputSpec = serde_json::from_slice(&bytes)?;
        let raw = capture
            .lowered_circuit_plan
            .context("missing captured SQL recipe")?;
        let p: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(raw.get())?;
        request(
            &p.circuit,
            p.topology(),
            capture.checkpoint_revision.as_deref(),
            capture
                .widened_slots
                .context("SQL placement requires its allocated slot capacity")?,
            &p,
        )?
    };
    portia_compiler::report::write_json_atomic_persist(output, &request)?;
    println!(
        "{}",
        serde_json::json!({"out_json":output,"schema_version":request["schema_version"]})
    );
    Ok(())
}
