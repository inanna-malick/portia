//! Bind independently replayed recurrent registers when publishing dynamic banks.
use crate::{
    cartridge_compile::gpu_fit::FitRequest,
    wire::{
        deployment::{BankRoutingPlan, InstalledSubstrate, RapidBankProjection},
        WireCartridgeManifestJson,
    },
};
use anyhow::{ensure, Context, Result};
use std::path::Path;

impl FitRequest {
    /// A newly installed recurrent host requires an independently pinned experiment and
    /// a stock-checkpoint replay over these exact bank coefficients before publication.
    pub fn bind_dynamic_release(
        &self,
        manifest: &mut WireCartridgeManifestJson,
        declared: &BankRoutingPlan,
        rapid_projection: Option<RapidBankProjection>,
        checkpoint: &Path,
        output: &Path,
    ) -> Result<()> {
        let identity = &self.checkpoint.compatibility;
        let measured = portia_arch::model_identity::compute_snapshot_compatibility_key(
            checkpoint,
            Some(identity.canonical_model_family()),
            identity.compute_dtype(),
            identity.git_tree_digest().map(str::to_owned),
        )?;
        ensure!(
            &measured == identity,
            "installed checkpoint differs from the fit capture"
        );
        let installed = InstalledSubstrate::read(checkpoint)?;
        ensure!(
            self.installed_substrate_sha256.as_ref() == Some(&installed.sha256),
            "missing or mismatched installed substrate digest in capture"
        );
        let projected = rapid_projection.as_ref().map(RapidBankProjection::effective_routing).transpose()?;
        let routing = projected.as_ref().unwrap_or(declared);
        let shutters = match (&installed.recurrent_host, &self.recurrent_shutter_request) {
            (None, None) => None,
            (Some(_), Some(request)) => {
                if output.exists() {
                    ensure!(
                        output.canonicalize()? != request.path.canonicalize()?,
                        "publication overwrites the recurrent shutter request"
                    );
                }
                let proof = crate::export_safetensors::shutter_probe::replay(
                    checkpoint,
                    manifest,
                    routing,
                    &request.path,
                    &request.sha256,
                )
                .context("independent recurrent shutter replay")?;
                ensure!(
                    proof.request_sha256 == request.sha256,
                    "recurrent replay returned another request"
                );
                installed.verify_at(checkpoint)?;
                Some(proof)
            }
            (Some(_), None) => {
                anyhow::bail!("resident recurrent registers require a pinned shutter request")
            }
            (None, Some(_)) => {
                anyhow::bail!("a shutter request requires installed recurrent registers")
            }
        };
        manifest.bind_projected_bank_release(routing, installed, shutters, rapid_projection)?;
        Ok(())
    }
}
