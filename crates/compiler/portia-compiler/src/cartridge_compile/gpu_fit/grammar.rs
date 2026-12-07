//! Compile a native grammar specialization against the exact installed all-base executable.
use super::{prepare::digest, FitEvidence};
use crate::cartridge_compile::category_v2::{CategoryCompileOptions, CategoryV2CompileInputSpec};
use crate::wire::{
    deployment::{BankProtocol, InstalledSubstrate},
    fitting::{CompilationMode, CompilationReceipt, FitDisposition},
    sealed::{seal_verified_manifest, SealGuardEvidence},
    Sealed, WireCartridgeManifestJson,
};
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_arch::model_identity::compute_snapshot_compatibility_key;
use portia_core::{GrammarCartridgeSpec, Mode, ModelFamily, WireCartridgeHeader};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

/// The bank protocol selects the native turn-state machine. Overrides replace individual mode grammars.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeGrammarProgram {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl NativeGrammarProgram {
    fn verify_overrides(&self, snapshot: &Path) -> Result<()> {
        if self.mode_grammars.is_empty() {
            return Ok(());
        }
        let harness = TokenizerHarness::from_hf_tokenizer_json(&snapshot.join("tokenizer.json"))?;
        for (mode, spec) in &self.mode_grammars {
            let grammar = match spec {
                GrammarCartridgeSpec::JsonSchema(schema) => {
                    GrammarUnderTest::JsonSchema(schema.clone())
                }
                _ => GrammarUnderTest::Lark(
                    spec.to_llguidance_lark()
                        .context("grammar-only override must constrain its declared mode")?
                        .into_owned(),
                ),
            };
            GrammarVerifier::new(harness.clone(), grammar)
                .with_context(|| format!("invalid installed BPE grammar for {mode:?}"))?;
        }
        Ok(())
    }
}

pub fn compile_grammar(
    source: &[u8],
    spec: &CategoryV2CompileInputSpec,
    checkpoint: &Path,
    mode: CompilationMode,
) -> Result<Sealed<WireCartridgeManifestJson>> {
    let plan = spec.plan.lowered();
    plan.validate_v2()?;
    let grammar = plan
        .fitting
        .as_ref()
        .and_then(|p| p.grammar_only.as_ref())
        .context("missing explicit native grammar program")?;
    let routes = plan
        .bank_routing
        .as_ref()
        .context("missing grammar protocol")?;
    let identity = &plan
        .topology
        .as_ref()
        .context("grammar deployment needs the installed checkpoint identity")?
        .compatibility;
    let options = &spec.options;
    let revision = options
        .checkpoint_revision
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .context("missing grammar checkpoint revision")?;
    let dir = checkpoint.canonicalize()?;
    if dir
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|name| name == "snapshots")
    {
        ensure!(
            dir.file_name().and_then(|name| name.to_str()) == Some(revision),
            "grammar checkpoint snapshot revision mismatch"
        );
    }
    ensure!(routes.protocol != BankProtocol::InklingExo || grammar.mode_grammars.is_empty(),
        "Exo channel grammars cannot be replaced by SQL mode overrides");
    let family = ModelFamily::try_from(identity.canonical_model_family().to_string())?;
    ensure!(
        mode == CompilationMode::ReleaseSealed
            && (family.is_inkling() && routes.protocol == BankProtocol::InklingExo
                || (family.is_qwen3() || family.is_qwen3_5())
                    && routes.protocol != BankProtocol::InklingExo),
        "sealed grammar protocol is not supported on this checkpoint family"
    );
    if let Some(declared) = &options.model_family {
        ensure!(
            ModelFamily::try_from(declared.clone())? == family,
            "grammar capture model-family mismatch"
        );
    }
    let installed_key = compute_snapshot_compatibility_key(
        &dir,
        Some(identity.canonical_model_family()),
        identity.compute_dtype(),
        identity.git_tree_digest().map(str::to_string),
    )?;
    ensure!(
        &installed_key == identity,
        "installed checkpoint differs from grammar capture"
    );
    let substrate = InstalledSubstrate::read(&dir)?;
    ensure!(
        options.fit_evidence.installed_substrate_sha256.as_ref() == Some(&substrate.sha256),
        "grammar capture must bind the complete installed substrate"
    );
    ensure!(
        options.widened_slots.unwrap_or(0) == 0
            && options
                .base_intermediate_size
                .is_none_or(|w| w == substrate.base_intermediate_size),
        "grammar deployment cannot resize the installed intermediate width"
    );
    // Only source metadata can accompany a zero-parameter program. Compare to the same
    // serde defaults used for capture ingestion, including solver parameters.
    let permitted = CategoryCompileOptions {
        fit_evidence: FitEvidence {
            installed_substrate_sha256: Some(substrate.sha256.clone()),
            ..Default::default()
        },
        model_family: options.model_family.clone(),
        checkpoint_revision: options.checkpoint_revision.clone(),
        base_intermediate_size: options.base_intermediate_size,
        widened_slots: options.widened_slots,
        ..serde_json::from_str("{}")?
    };
    ensure!(
        *options == permitted,
        "grammar-only capture declares a fitted operation or numerical evidence"
    );
    grammar.verify_overrides(&dir)?;
    let capture = digest(source);
    let mut manifest = WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: identity.canonical_model_family().into(),
            checkpoint_revision: Some(revision.into()),
            capture_sha256: Some(capture.clone()),
        }),
        checkpoint_compatibility: Some(identity.clone()),
        widened_slots: 0,
        base_intermediate_size: substrate.base_intermediate_size,
        mode_grammars: grammar.mode_grammars.clone(),
        ..Default::default()
    };
    manifest.compilation = Some(CompilationReceipt {
        native_origin: None,
        mode,
        plan_sha256: digest(&serde_json::to_vec(plan)?),
        rapid_selection: None,
        fit_knobs_sha256: None,
        capture_sha256: capture,
        numerical: None,
        executable_sha256: manifest.physical_executable_sha256()?,
        interference: None,
        measurements:Default::default(),
        required_packs: Default::default(),
        packs: Default::default(),
        stages: BTreeMap::from([(
            "native_grammar".into(),
            FitDisposition::GrammarOnly {
                grammar_sha256: routes.grammar_sha256(&manifest.mode_grammars)?,
            },
        )]),
    });
    manifest.bind_dynamic_bank_release(routes, substrate, None, None)?;
    manifest.verify_compiled_circuit_integrity()?;
    Ok(seal_verified_manifest(
        manifest,
        &SealGuardEvidence::GrammarOnlyZeroWeights,
    )?)
}
