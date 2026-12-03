//! Immutable source custody for one fitting session, separate from staged observations.
use super::{FitSelection, FitSource, digest};
use crate::cartridge_compile::gpu_fit::operations::semantic::sensors::SensorPairs;
use crate::cartridge_compile::gpu_fit::{FitEvidence, FitProgram};
use crate::ir::lowered_plan::{PlanDomain, SidecarRowMatrices, bind_and_verify_activation_sidecar};
use crate::ir::{
    CaptureStageSpec, LoweredCircuitPlan, SidecarBindingReceipt, regalloc::RegisterAllocationPlan,
};
use crate::lowering::{CaptureRegistry, InputHistories, online::OnlineLayout};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    rc::Rc,
};

/// One read of a capture sidecar, authenticated both as bytes and as logical tensor rows.
/// This non-cloneable value can flow through readout hydration into the fitting session.
pub struct VerifiedActivationSidecar {
    path: PathBuf,
    declared: SidecarBindingReceipt,
    receipt: SidecarBindingReceipt,
    geometry: SidecarRowMatrices,
}

impl VerifiedActivationSidecar {
    pub fn open(input: &Path, binding: &SidecarBindingReceipt) -> Result<Self> {
        let path = Self::resolve(input, binding)?;
        let (receipt, geometry) = bind_and_verify_activation_sidecar(
            &path,
            Some(&binding.raw_safetensors_sha256),
            Some(&binding.logical_capture_sha256),
        )?;
        Ok(Self {
            path,
            declared: binding.clone(),
            receipt,
            geometry,
        })
    }

    fn resolve(input: &Path, binding: &SidecarBindingReceipt) -> Result<PathBuf> {
        Ok(input
            .parent()
            .unwrap_or(Path::new("."))
            .join(&binding.sidecar_rel_path)
            .canonicalize()?)
    }

    pub(crate) fn verify_binding(
        &self,
        path: &Path,
        raw: Option<&str>,
        logical: Option<&str>,
    ) -> Result<()> {
        ensure!(
            path.canonicalize()? == self.path
                && raw.is_none_or(|sha| sha
                    .trim()
                    .eq_ignore_ascii_case(&self.receipt.raw_safetensors_sha256))
                && logical.is_none_or(|sha| sha
                    .trim()
                    .eq_ignore_ascii_case(&self.receipt.logical_capture_sha256)),
            "verified activation sidecar belongs to a different path or capture binding"
        );
        Ok(())
    }

    pub(crate) fn geometry(&self) -> &SidecarRowMatrices {
        &self.geometry
    }
    pub(crate) fn receipt(&self) -> &SidecarBindingReceipt {
        &self.receipt
    }
    pub(crate) fn declared(&self) -> &SidecarBindingReceipt {
        &self.declared
    }
}

/// A typed plan and its signed, immutable source evidence. Stage requests may
/// supply a new replay archive, never a replacement for their authenticated source.
pub struct VerifiedFitSource<'a, D> {
    pub(super) source: FitSource<'a, D>,
    pub(super) source_path: PathBuf,
    pub(super) source_sha256: String,
    source_sha256_bytes: [u8; 32],
    pub(super) plan_sha256: String,
    pub(super) binding: &'a SidecarBindingReceipt,
    pub(super) activation: VerifiedActivationSidecar,
    pub(super) stage_evidence: RefCell<Option<FitEvidence>>,
    sensors: RefCell<Option<SensorScope>>,
}

struct SensorScope {
    program: FitProgram,
    allocation: RegisterAllocationPlan,
    selection: FitSelection,
    pairs: Rc<SensorPairs>,
}

#[cfg(test)]
mod tests;

impl<'a, D: PlanDomain + Serialize> VerifiedFitSource<'a, D> {
    /// Standalone callers authenticate the current files on every invocation.
    pub fn bind(source: FitSource<'a, D>) -> Result<Self> {
        let bytes = std::fs::read(source.input)?;
        Self::bind_with_source_bytes(source, &bytes)
    }

    /// When the adapter decoded the source itself, bind the exact bytes it parsed.
    pub fn bind_with_source_bytes(source: FitSource<'a, D>, bytes: &[u8]) -> Result<Self> {
        Self::bind_source(source, bytes, None)
    }

    /// Carry the verified tensor snapshot used during domain readout hydration forward.
    pub fn bind_with_artifacts(
        source: FitSource<'a, D>,
        bytes: &[u8],
        activation: VerifiedActivationSidecar,
    ) -> Result<Self> {
        Self::bind_source(source, bytes, Some(activation))
    }

    fn bind_source(
        source: FitSource<'a, D>,
        bytes: &[u8],
        activation: Option<VerifiedActivationSidecar>,
    ) -> Result<Self> {
        let plan = source.plan;
        plan.validate_v2()?;
        plan.topology
            .as_ref()
            .context("fitting requires measured checkpoint topology")?;
        ensure!(
            !source.checkpoint_revision.trim().is_empty(),
            "missing physical checkpoint revision"
        );
        plan.fitting
            .as_ref()
            .context("lowered circuit has no fitting program or predeclared pack inventory")?;
        if let Some(routes) = &plan.bank_routing {
            routes.validate()?;
        }
        let binding = Self::declared_binding(&source)?;
        let activation = if let Some(snapshot) = activation {
            let sidecar_path = VerifiedActivationSidecar::resolve(source.input, binding)?;
            snapshot.verify_binding(
                &sidecar_path,
                Some(&binding.raw_safetensors_sha256),
                Some(&binding.logical_capture_sha256),
            )?;
            snapshot
        } else {
            VerifiedActivationSidecar::open(source.input, binding)?
        };
        source.evidence.validate_payload_readouts()?;
        source.evidence.verify_semantic_binding(
            activation
                .geometry
                .get("semantic_history_sha256")
                .map(Vec::as_slice),
        )?;
        let source_digest = Sha256::digest(bytes);
        Ok(Self {
            source_path: source.input.canonicalize()?,
            source_sha256: format!("{source_digest:x}"),
            source_sha256_bytes: source_digest.into(),
            plan_sha256: digest(&serde_json::to_vec(plan)?),
            source,
            binding,
            activation,
            stage_evidence: Default::default(),
            sensors: Default::default(),
        })
    }

    fn declared_binding(source: &FitSource<'a, D>) -> Result<&'a SidecarBindingReceipt> {
        let [binding] = source.plan.sidecar_bindings.as_slice() else {
            anyhow::bail!("fitting requires one raw and logically bound activation archive")
        };
        Ok(binding)
    }

    pub fn geometry(&self) -> &SidecarRowMatrices {
        self.activation.geometry()
    }
    pub fn capture_binding(&self) -> &SidecarBindingReceipt {
        self.binding
    }
    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }
    pub(crate) fn source_sha256_bytes(&self) -> &[u8; 32] {
        &self.source_sha256_bytes
    }
    pub(crate) fn input(&self) -> &Path {
        self.source.input
    }
    pub(crate) fn plan(&self) -> &LoweredCircuitPlan<D> {
        self.source.plan
    }
    pub(crate) fn plan_sha256(&self) -> &str {
        &self.plan_sha256
    }
    pub(crate) fn verified_sidecar(&self) -> (&SidecarBindingReceipt, &SidecarRowMatrices) {
        (self.binding, self.geometry())
    }
    pub(crate) fn verified_sidecar_receipt(&self) -> &SidecarBindingReceipt {
        self.activation.receipt()
    }
    pub(super) fn capture_path(&self) -> &Path {
        &self.activation.path
    }

    pub fn online_layout(
        &self,
    ) -> Result<Option<crate::lowering::online::OnlineLayout>, crate::V2CompilerError> {
        let source = &self.source;
        crate::lowering::online::OnlineLayout::from_validated_plan(
            source.plan,
            source.evidence,
            source.checkpoint_revision,
            source.base_intermediate_size,
            source.widened_slots,
            source.placement,
            self.plan_sha256.clone(),
        )
    }

    pub(super) fn verify_layout(&self, layout: &OnlineLayout) -> Result<()> {
        let source = &self.source;
        let topology = source
            .plan
            .topology
            .as_ref()
            .expect("verified fit topology");
        ensure!(
            layout.plan_sha256 == self.plan_sha256
                && layout.widened_slots == source.widened_slots
                && layout.base_intermediate_size == source.base_intermediate_size
                && layout.checkpoint.revision == source.checkpoint_revision
                && layout.checkpoint.compatibility == topology.compatibility
                && layout.evidence.installed_substrate_sha256
                    == source.evidence.installed_substrate_sha256,
            "stage placement plan, budget or checkpoint differs from the capture"
        );
        Ok(())
    }

    /// Reuse the source-scoped enrollment, then measure this stage's actual
    /// residuals under its current mount and role tapes.
    pub fn bind_semantic_sensor_targets(
        &self,
        layout: &OnlineLayout,
        selection: &FitSelection,
        stage: &CaptureStageSpec,
        registry: &mut CaptureRegistry,
        histories: &[InputHistories],
        deployed: bool,
    ) -> Result<()> {
        self.verify_layout(layout)?;
        let evidence = &layout.evidence;
        let bound = self.source.evidence;
        ensure!(
            evidence.physical_histories == bound.physical_histories
                && evidence.stages == bound.stages,
            "semantic receiver layout differs from the signed source histories or roles"
        );
        self.sensor_pairs(&layout.program, &layout.allocation, selection)?
            .bind_targets(
                &evidence.physical_histories,
                &layout.allocation,
                stage,
                registry,
                histories,
                deployed,
            )
    }

    pub(super) fn sensor_pairs(
        &self,
        program: &FitProgram,
        allocation: &RegisterAllocationPlan,
        selection: &FitSelection,
    ) -> Result<Rc<SensorPairs>> {
        let mut cached = self.sensors.borrow_mut();
        if let Some(hit) = cached.as_ref().filter(|scope| {
            &scope.program == program
                && &scope.allocation == allocation
                && &scope.selection == selection
        }) {
            return Ok(Rc::clone(&hit.pairs));
        }
        // Unlike a physical allocation digest, structural equality covers the reader's
        // scoped labels, trigger identities and clipboard mappings. Keep only one scope
        // so the placement search cannot retain one allocation per alternative.
        let pairs = Rc::new(SensorPairs::resolve(
            program,
            self.source.evidence,
            allocation,
        )?);
        *cached = Some(SensorScope {
            program: program.clone(),
            allocation: allocation.clone(),
            selection: selection.clone(),
            pairs: Rc::clone(&pairs),
        });
        Ok(pairs)
    }
}
