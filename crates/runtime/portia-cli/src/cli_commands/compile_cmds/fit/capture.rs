//! Source custody for one CLI compile, independent of candidate and stage fit requests.
use super::StageInputs;
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::{
        category_v2::{
            realize_verified_native_groups, topic_fence, CategoryCompileOptions,
            CategoryV2CompileInputSpec, NativeRealization,
        },
        gpu_fit::{FitKnobs, FitSource, PreparedFit, VerifiedActivationSidecar, VerifiedFitSource},
        CompileCartridgeInputSpec,
    },
    ir::lowered_plan::CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    wire::fitting::CompilationMode,
};
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlPlanDomain};
use serde::Deserialize;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

/// Inspect only the envelope. Tensor-heavy evidence is decoded exactly once by
/// the chosen adapter, not first parsed as a fully allocated JSON Value.
#[derive(Deserialize)]
pub(super) struct CaptureEnvelope<'a> {
    schema_version: Option<serde_json::Value>,
    #[serde(borrow)]
    lowered_circuit_plan_v2: Option<&'a RawValue>,
    #[serde(borrow)]
    lowered_circuit_plan: Option<&'a RawValue>,
}

impl CaptureEnvelope<'_> {
    pub(super) fn category(&self) -> bool {
        self.schema_version
            .as_ref()
            .and_then(serde_json::Value::as_str)
            == Some(CIRCUIT_PLAN_V2_SCHEMA_VERSION)
            || self.lowered_circuit_plan_v2.is_some()
    }

    pub(super) fn sql(&self) -> bool {
        !self.category()
            && self.lowered_circuit_plan.is_some()
            && self
                .schema_version
                .as_ref()
                .and_then(serde_json::Value::as_str)
                != Some(topic_fence::SCHEMA)
    }
}

#[derive(Clone, Copy)]
pub(super) enum FitCapture<'a> {
    Sql(&'a SqlFitSession<'a>),
    Standalone(Option<&'a CategoryV2CompileInputSpec>),
}

impl<'a> FitCapture<'a> {
    pub(super) fn category(self) -> Option<&'a CategoryV2CompileInputSpec> {
        match self {
            Self::Standalone(category) => category,
            Self::Sql(_) => None,
        }
    }

    /// A retained session cannot certify an external archive or manifest against
    /// replacement source bytes. Check afresh at those trust boundaries, not at
    /// every candidate or stage.
    pub(super) fn verify_source(self, path: &Path) -> Result<()> {
        if let Self::Sql(sql) = self {
            let mut digest = Sha256::new();
            std::io::copy(&mut std::fs::File::open(path)?, &mut digest)?;
            ensure!(
                format!("{:x}", digest.finalize()) == sql.verified.source_sha256(),
                "source capture changed during this compile"
            );
        }
        Ok(())
    }
}

pub(super) struct SqlFitSession<'a> {
    pub(super) spec: &'a CompileCartridgeInputSpec,
    pub(super) verified: VerifiedFitSource<'a, SqlPlanDomain>,
    native_leaves: BTreeSet<String>,
    native_options: std::cell::OnceCell<CategoryCompileOptions>,
}

impl<'a> SqlFitSession<'a> {
    pub(super) fn bind(
        input: &'a Path,
        bytes: &[u8],
        spec: &'a CompileCartridgeInputSpec,
        plan: &'a LoweredSqlCircuitPlan,
        sidecar: VerifiedActivationSidecar,
    ) -> Result<Self> {
        let verified = VerifiedFitSource::bind_with_artifacts(
            FitSource {
                plan: plan.lowered(),
                input,
                evidence: &spec.fit_evidence,
                checkpoint_revision: spec
                    .checkpoint_revision
                    .as_deref()
                    .context("missing capture checkpoint revision")?,
                base_intermediate_size: spec
                    .base_intermediate_size
                    .context("missing measured intermediate width")?,
                widened_slots: spec
                    .widened_slots
                    .context("missing physical slot capacity")?,
                placement: spec.placement_measurements.as_ref(),
                scoped_gates: Default::default(),
                obligations: spec.obligations.as_deref().unwrap_or(&[]),
            },
            bytes,
            sidecar,
        )?;
        let native_leaves = spec
            .slot_obligations
            .iter()
            .filter(|ob| ob.physical_capture.is_some() || ob.contrastive_stance.is_some())
            .map(|ob| ob.obligation_id.clone())
            .collect();
        Ok(Self {
            spec,
            verified,
            native_leaves,
            native_options: Default::default(),
        })
    }

    pub(super) fn prepare(
        &self,
        mode: CompilationMode,
        dir: &Path,
        stage: StageInputs<'_>,
        knobs: &FitKnobs,
    ) -> Result<PreparedFit> {
        self.verified.prepare_at(
            mode,
            dir,
            &self.native_leaves,
            stage.groups,
            stage.replay.map(|source| source.directory),
            knobs,
            stage.replay.and_then(|source| source.layout),
            stage.replay.map(|source| source.archive),
        )
    }

    pub(super) fn realize_native(
        &self,
        prepared: &PreparedFit,
        installed: &Path,
    ) -> Result<NativeRealization> {
        let spec = self.spec;
        ensure!(
            spec.base_intermediate_size == Some(prepared.base_intermediate_size)
                && spec.widened_slots == Some(prepared.widened_slots),
            "SQL native checkpoint width differs from the verified physical allocation"
        );
        let options = self.native_options.get_or_init(|| CategoryCompileOptions {
            slot_obligations: spec.slot_obligations.clone(),
            fit_evidence: spec.fit_evidence.clone(),
            checkpoint_revision: spec.checkpoint_revision.clone(),
            model_family: spec.model_family.clone(),
            base_intermediate_size: spec.base_intermediate_size,
            widened_slots: spec.widened_slots,
            activations_safetensors: spec.activations_safetensors.clone(),
            activations_safetensors_sha256: spec.activations_safetensors_sha256.clone(),
            ..Default::default()
        });
        realize_verified_native_groups(
            &self.verified,
            options,
            prepared,
            &prepared.native_groups,
            installed,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::CaptureEnvelope;

    #[test]
    fn sql_capture_dispatch_preserves_category_and_topic_fence_precedence() -> anyhow::Result<()> {
        for (source, sql, category) in [
            (r#"{"lowered_circuit_plan":{"name":"SQL"}}"#, true, false),
            (r#"{"lowered_circuit_plan":null}"#, false, false),
            (
                r#"{"lowered_circuit_plan":{},"lowered_circuit_plan_v2":null}"#,
                true,
                false,
            ),
            (
                r#"{"lowered_circuit_plan":{},"lowered_circuit_plan_v2":{}}"#,
                false,
                true,
            ),
            (
                r#"{"schema_version":"portia-circuit-plan-v2","lowered_circuit_plan":{}}"#,
                false,
                true,
            ),
            (
                r#"{"schema_version":"portia-topic-fence-capture-v1","lowered_circuit_plan":{}}"#,
                false,
                false,
            ),
        ] {
            let header: CaptureEnvelope<'_> = serde_json::from_str(source)?;
            assert_eq!(
                (header.sql(), header.category()),
                (sql, category),
                "{source}"
            );
        }
        Ok(())
    }
}
