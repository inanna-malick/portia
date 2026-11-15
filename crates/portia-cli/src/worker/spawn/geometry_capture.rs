//! Cartridge bank resolution, JSONL trace recording, activation trace capture, on-policy plan
//! harvesting, and compiler weight-geometry extraction on [`StdioQwenWorkerClient`].

use super::{
    load_manifest_mode_grammars_and_banks, resolve_explicit_cartridge_against_roots,
    StdioQwenWorkerClient,
};
use crate::worker::protocol::{
    is_unpatched_base_cartridge_sentinel, validate_explicit_cartridge_path,
    MountedCartridgeState, OnPolicyCaptureWithBackground, PayloadActivationRow, WorkerRequest,
    WorkerResponse, WorkerWeightGeometryPayload,
};
use anyhow::{bail, Context, Result};
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, Mode};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

impl StdioQwenWorkerClient {
    /// Append machine-readable task and turn evidence independently of stdout/TUI rendering.
    pub fn set_trace_jsonl(&mut self, path: &Path) -> Result<()> {
        self.trace_file = Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("opening session trace {}", path.display()))?,
        );
        Ok(())
    }

    pub fn clear_trace_jsonl(&mut self) {
        self.trace_file = None;
    }

    pub(in crate::worker) fn trace_record(&mut self, mut record: serde_json::Value) -> Result<()> {
        if let Some(file) = &mut self.trace_file {
            record["task_id"] = self.trace_task_id.into();
            record["provenance"] = serde_json::to_value(&self.provenance)?;
            serde_json::to_writer(&mut *file, &record)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        Ok(())
    }

    #[must_use]
    pub const fn mounted_cartridge(&self) -> &MountedCartridgeState {
        &self.mounted_cartridge
    }

    /// Load `mode_grammars` and `banks` keys from a cartridge JSON manifest on disk.
    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_cartridge_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved = resolve_explicit_cartridge_against_roots(cartridge_path);
        validate_explicit_cartridge_path(&resolved)?;
        let (grammars, banks) = load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
            available_banks: banks,
        };
        Ok(())
    }

    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool {
        self.mounted_cartridge.has_manifest_bank(bank)
    }

    #[must_use]
    pub fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.mounted_cartridge.bank_resolution_policy()
    }

    #[must_use]
    pub fn resolve_runtime_bank(&self, preferred: CartridgeBank) -> CartridgeBank {
        self.bank_resolution_policy().resolve(preferred)
    }

    pub fn manifest_mode_grammars(&self) -> &BTreeMap<Mode, portia_core::GrammarCartridgeSpec> {
        &self.manifest_mode_grammars
    }

    /// Enable or disable per-prefill/per-step pre-MLP activation capture at `layer`.
    pub fn set_capture_layer(&mut self, layer: Option<usize>) {
        self.capture_layer = layer;
    }

    /// Drain and return all pre-MLP activation vectors captured since the last drain or `reset_session`.
    pub fn take_captured_pre_mlp_trace(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.captured_pre_mlp_trace)
    }

    /// Query the worker for `(resolved_target_layer, base_intermediate_size, CompilerWeightGeometrySpec)`.
    pub fn extract_compiler_weight_geometry_for_optional_layer(
        &mut self,
        target_layer: Option<usize>,
    ) -> Result<(usize, usize, crate::compile::CompilerWeightGeometrySpec)> {
        self.extract_compiler_weight_geometry_with_tokens(target_layer, Vec::new())
    }

    pub fn extract_compiler_weight_geometry_with_tokens(
        &mut self,
        target_layer: Option<usize>,
        token_ids: Vec<u32>,
    ) -> Result<(usize, usize, crate::compile::CompilerWeightGeometrySpec)> {
        self.extract_compiler_weight_geometry_with_architecture(
            target_layer,
            token_ids,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            serde_json::Map::new(),
        )
    }

    pub fn extract_compiler_weight_geometry_with_architecture(
        &mut self,
        target_layer: Option<usize>,
        token_ids: Vec<u32>,
        qk_attn_layers: Vec<usize>,
        deltanet_layers: Vec<usize>,
        protected_token_ids: Vec<u32>,
        qk_head_partitions: serde_json::Map<String, serde_json::Value>,
    ) -> Result<(usize, usize, crate::compile::CompilerWeightGeometrySpec)> {
        match self.query_stdio_worker(&WorkerRequest::ExtractCompilerWeightGeometry {
            target_layer,
            token_ids,
            qk_attn_layers,
            deltanet_layers,
            protected_token_ids,
            qk_head_partitions,
        })? {
            WorkerResponse::WeightGeometry(payload) => {
                let WorkerWeightGeometryPayload {
                    target_layer: resp_layer,
                    num_hidden_layers,
                    base_intermediate_size,
                    vocab_top_k_eigvecs,
                    protected_sql_embeddings,
                    norm_weight,
                    mean_natural_token_norm,
                    qk_layer_vectors,
                    deltanet_layer_weights,
                    named_token_unembeddings,
                    downstream_mlp_anti_echo,
                } = *payload;
                let resolved_layer = target_layer
                    .or(resp_layer)
                    .or_else(|| num_hidden_layers.map(|n| n.saturating_sub(2)))
                    .unwrap_or(22);
                Ok((
                    resolved_layer,
                    base_intermediate_size,
                    crate::compile::CompilerWeightGeometrySpec {
                        vocab_top_k_eigvecs,
                        protected_sql_embeddings,
                        norm_weight,
                        mean_natural_token_norm,
                        qk_layer_vectors,
                        deltanet_layer_weights,
                        named_token_unembeddings,
                        downstream_mlp_anti_echo,
                    },
                ))
            }
            other => bail!("expected WeightGeometry response, got {:?}", other),
        }
    }

    pub fn capture_payload_activations(
        &mut self,
        wire_prefix: &str,
        payload: &str,
        closing_tag: &str,
        target_layer: usize,
    ) -> Result<Vec<PayloadActivationRow>> {
        match self.query_stdio_worker(&WorkerRequest::CapturePayloadActivations {
            wire_prefix: wire_prefix.to_string(),
            payload: payload.to_string(),
            closing_tag: closing_tag.to_string(),
            target_layer,
        })? {
            WorkerResponse::PayloadActivations { rows } => Ok(rows),
            other => bail!("expected PayloadActivations response, got {:?}", other),
        }
    }

    /// Query the worker for `(base_intermediate_size, CompilerWeightGeometrySpec)` at `target_layer`.
    pub fn extract_compiler_weight_geometry(
        &mut self,
        target_layer: usize,
    ) -> Result<(usize, crate::compile::CompilerWeightGeometrySpec)> {
        let (_resolved_layer, base_intermediate_size, geom) =
            self.extract_compiler_weight_geometry_for_optional_layer(Some(target_layer))?;
        Ok((base_intermediate_size, geom))
    }

    /// Capture `(pre_mlp, residual)` at `<|im_start|>assistant\n<think>\n[MODE:` on `target_layer`,
    /// force `" <ORACLE_MODE>]\nPlan:"`, and generate genuine on-policy `Plan:` tokens under `Base`.
    pub fn capture_and_generate_on_policy_plan(
        &mut self,
        wire_prefix: &str,
        oracle_mode: Mode,
        target_layer: usize,
        max_plan_tokens: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, String)> {
        let (pre_mlp, residual, plan, _) = self
            .capture_and_generate_on_policy_plan_with_background(
                wire_prefix,
                oracle_mode,
                target_layer,
                max_plan_tokens,
            )?;
        Ok((pre_mlp, residual, plan))
    }

    pub fn capture_and_generate_on_policy_plan_with_background(
        &mut self,
        wire_prefix: &str,
        oracle_mode: Mode,
        target_layer: usize,
        max_plan_tokens: usize,
    ) -> Result<OnPolicyCaptureWithBackground> {
        match self.query_stdio_worker(&WorkerRequest::CaptureAndGenerateOnPolicyPlan {
            wire_prefix: wire_prefix.to_string(),
            oracle_mode: portia_core::WireModeLabel(oracle_mode),
            target_layer: Some(target_layer),
            max_plan_tokens: max_plan_tokens.max(1),
        })? {
            WorkerResponse::OnPolicyPlanCaptured {
                pre_mlp,
                residual,
                generated_plan_line,
                router_background,
                ..
            } => Ok((pre_mlp, residual, generated_plan_line, router_background)),
            other => bail!("expected OnPolicyPlanCaptured response, got {:?}", other),
        }
    }
}
