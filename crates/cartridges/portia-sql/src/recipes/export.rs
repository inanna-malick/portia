use super::LoweredSqlCircuitPlan;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::VerifiedActivationSidecar;
use portia_compiler::cartridge_compile::CompileCartridgeInputSpec;
use portia_compiler::wire::fitting::CompilationMode;
use std::path::Path;
use std::{fs, io::ErrorKind};

fn decode_recorded_plan(raw: &serde_json::value::RawValue) -> Result<LoweredSqlCircuitPlan> {
    serde_json::from_str(raw.get()).context("invalid lowered SQL circuit plan envelope")
}

/// Reconstruct and verify the SQL circuit without reserializing the capture's wire plan.
pub fn validate_sql_plan(raw: &serde_json::value::RawValue, spec: &CompileCartridgeInputSpec) -> Result<()> {
    validate_measured_obligations(&decode_recorded_plan(raw)?, spec, true)
}

fn validate_measured_obligations(plan: &LoweredSqlCircuitPlan, spec: &CompileCartridgeInputSpec, compiling:bool) -> Result<()> {
    for (rule, recipe) in &plan.orient_router.margin_assists {
        let mut supplied = spec.obligations.iter().flatten().filter(|o| o.obligation_id == rule.as_str());
        let Some(obligation) = supplied.next() else {
            ensure!(!compiling, "missing measured margin-assist obligation at the {} decision",rule.as_str());
            continue;
        };
        ensure!(supplied.next().is_none(), "duplicate measured margin-assist obligation for {rule}");
        if !compiling && obligation.organ.is_none() {continue;}
        let Some(portia_compiler::cartridge_compile::ExplicitObligationOrgan::ProfiledMarginAssist { profile }) = &obligation.organ else {
            anyhow::bail!("missing causal curve and physical margin/commitment readouts for {rule}");
        };
        ensure!(profile.plan == *recipe && obligation.expected_mode == Some(rule.expected_mode()),
            "measured margin-assist schedule or pivot differs from recipe for {rule}");
    }
    Ok(())
}

pub fn read_sql_capture(path: &Path) -> Result<CompileCartridgeInputSpec> {
    CompileCartridgeInputSpec::read_with_plan_validator(path, |raw,spec| validate_measured_obligations(&decode_recorded_plan(raw)?,spec,false))
}

/// Bind checkpoint-derived SQL directions to the exact authored receiver occurrences.
pub fn read_sql_fit_capture(
    path: &Path,
    installed: Option<&Path>,
    mode: CompilationMode,
) -> Result<(CompileCartridgeInputSpec, LoweredSqlCircuitPlan)> {
    let mut plan = None;
    let mut spec = CompileCartridgeInputSpec::read_with_plan_validator(path, |raw, spec| {
        let decoded = decode_recorded_plan(raw)?;
        validate_measured_obligations(&decoded, spec, false)?;
        plan = Some(decoded);
        Ok(())
    })?;
    let mut plan = plan.context("missing authored SQL fit plan")?;
    bind_sql_readouts(path, &mut spec, &mut plan, |spec, authored| {
        spec.hydrate_fit_readouts_for(path, installed, mode, |name| authored.contains(name))
    })?;
    Ok((spec, plan))
}

/// Parsed source for a resident SQL compile. Native-source admission can inspect
/// its obligations before the installed checkpoint is chosen.
pub struct ParsedSqlFitCapture {
    spec: CompileCartridgeInputSpec,
    plan: LoweredSqlCircuitPlan,
}

impl ParsedSqlFitCapture {
    /// Decode the exact JSON bytes the caller will bind to the fit.
    pub fn parse(path: &Path, bytes: &[u8]) -> Result<Self> {
        let spec: CompileCartridgeInputSpec =
            serde_json::from_slice(bytes).with_context(|| format!("failed to parse {path:?}"))?;
        let plan = (|| {
            let raw = spec.lowered_circuit_plan.as_ref().context("missing authored SQL fit plan")?;
            let decoded = decode_recorded_plan(raw)?;
            validate_measured_obligations(&decoded, &spec, false)?;
            Ok::<_, anyhow::Error>(decoded)
        })().with_context(|| format!("invalid lowered_circuit_plan in {path:?}"))?;
        Ok(Self { spec, plan })
    }

    pub fn spec(&self) -> &CompileCartridgeInputSpec {
        &self.spec
    }

    /// Carry the verified tensor snapshot from readout hydration into fitting.
    pub fn authenticate(
        mut self,
        path: &Path,
        installed: Option<&Path>,
        mode: CompilationMode,
    ) -> Result<(CompileCartridgeInputSpec, LoweredSqlCircuitPlan, VerifiedActivationSidecar)> {
        let [binding] = self.plan.lowered().sidecar_bindings.as_slice() else {
            anyhow::bail!("fitting requires one raw and logically bound activation archive");
        };
        let sidecar = VerifiedActivationSidecar::open(path, binding)?;
        bind_sql_readouts(path, &mut self.spec, &mut self.plan, |spec, authored| {
            spec.hydrate_fit_readouts_with_bound_sidecar(path, installed, mode, |name| authored.contains(name), &sidecar)
        })?;
        // Commands keep the measured readouts and signed source metadata, while
        // the snapshot owns the tensor archive. Do not retain a second hydrated
        // activation/geometry copy for the lifetime of a staged compile.
        self.spec.activations.clear();
        self.spec.residuals = None;
        self.spec.compiler_weight_geometry = None;
        Ok((self.spec, self.plan, sidecar))
    }
}

fn bind_sql_readouts(
    path: &Path,
    spec: &mut CompileCartridgeInputSpec,
    plan: &mut LoweredSqlCircuitPlan,
    hydrate: impl FnOnce(&mut CompileCartridgeInputSpec, &std::collections::BTreeSet<String>) -> Result<()>,
) -> Result<()> {
    for rule in plan.orient_router.margin_assists.keys() {
        if let Some(ob) = spec.obligations.iter().flatten().find(|ob| ob.obligation_id == rule.as_str()) {
            ensure!(
                ob.mount.policy() == portia_core::MountPolicy::DynamicBank(portia_core::CartridgeBank::OrientTrunk)
                    && ob.expected_mode == Some(rule.expected_mode())
                    && ob.layer.get() == plan.target_layer,
                "source mode, bank or pivot layer differs from the declared SQL margin decision for {rule}"
            );
        }
    }
    let mut authored = std::collections::BTreeSet::new();
    let mut motor_layers = std::collections::BTreeMap::new();
    for leaf in plan.native_measurement_duties() {
        if leaf.rail_receiver == Some(super::SqlRailReceiver::Motor) {
            if let Some(rail) = spec.fit_evidence.receiver_rails.get(&leaf.scoped) {
                ensure!(rail.guard.admits(None) && spec.fit_evidence.installed_substrate_sha256.as_ref() == Some(&rail.producer.sha256),
                    "motor rail does not attest this capture's installed producer and whole-model guard");
                let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
                let layer = portia_compiler::export_safetensors::receiver_rail_capture_layer(dir, rail)?;
                ensure!(motor_layers.insert(leaf.name.clone(), layer).is_none(), "ambiguous SQL motor occurrence");
            }
        }
        authored.insert(leaf.name);
        authored.insert(leaf.scoped);
        if let Some(super::SqlMeasurementDuty::Decision { rule }) = leaf.duty {
            authored.insert(rule.as_str().to_owned());
        }
    }
    if !spec.fit_evidence.physical_histories.is_empty() || plan.stance.is_some() {
        plan.verify_motor_rails(&motor_layers)?;
    }
    hydrate(spec, &authored)?;
    project_decision_readouts(plan, &mut spec.fit_evidence)
}

/// A headwind twin uses one failed and one completed thought from the same world.
/// Its off-cursor controls come from independent worlds, including on older captures
/// which registered every interior token of both twins as a possible control.
fn register_headwind_twins(
    name: &str,
    evidence: &mut portia_compiler::cartridge_compile::gpu_fit::FitEvidence,
) -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
    use std::collections::BTreeMap;
    let Some(ids) = evidence.physical_histories.rows.get(name) else { return Ok(()) };
    let labels = evidence.stages.get(name).context("missing SQL headwind row registration")?;
    ensure!(labels.len() == ids.len(), "SQL headwind row and tape counts disagree");
    let mut worlds = BTreeMap::new();
    for (i, (label, id)) in labels.iter().zip(ids).enumerate() {
        let (fold, pack, rows) = worlds.entry(&label.world_id)
            .or_insert_with(|| (label.fold, &label.pack, BTreeMap::new()));
        ensure!(*fold == label.fold && *pack == &label.pack, "SQL headwind world crosses folds or packs");
        let Some(id) = id else { continue };
        let tape = evidence.physical_histories.tapes.get(*id).context("unknown SQL headwind tape")?;
        ensure!(label.world_id == tape.world_id && label.pack == tape.pack && label.fold == tape.fold
            && label.role == tape.role, "SQL headwind tape disagrees with its registered row");
        evidence.physical_histories.verify_source_history(tape)?;
        rows.entry(label.role).or_insert(i);
    }
    use EvidenceRole::{Background, Negative, Positive};
    let mut chosen = Vec::new();
    for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
        let members = worlds.iter().filter(|(_, (f, _, _))| *f == fold).map(|(world, (_, _, rows))| (world, rows));
        let paired = |rows: &BTreeMap<_, _>| rows.contains_key(&Positive) && rows.contains_key(&Negative);
        let control = members.clone().filter(|(_, r)| r.contains_key(&Background))
            .min_by_key(|(_, r)| paired(r)).map(|(world, _)| world);
        let mut twins = Vec::new();
        let mut backgrounds = Vec::new();
        for (world, rows) in members {
            if paired(rows) && Some(world) != control {
                twins.push([rows[&Positive], rows[&Negative]]);
            } else if let Some(&bg) = rows.get(&Background) {
                backgrounds.push(bg);
            }
        }
        // Preserve the registered receiver order on captures that already had valid twins.
        twins.sort_unstable();
        backgrounds.sort_unstable();
        chosen.extend(twins.into_iter().flatten());
        chosen.extend(backgrounds);
    }
    evidence.headwind_fit_rows.insert(name.into(), chosen);
    Ok(())
}

pub(super) fn project_decision_readouts(
    plan: &LoweredSqlCircuitPlan,
    evidence: &mut portia_compiler::cartridge_compile::gpu_fit::FitEvidence,
) -> Result<()> {
    use super::SqlMeasurementDuty;
    use portia_compiler::cartridge_compile::gpu_fit::PostThinkPolarity;
    let mut post = std::collections::BTreeSet::new();
    for leaf in plan.native_measurement_duties() {
        if let Some(rule) = leaf.decision_readout {
            if let Some(source) = evidence.measured_readouts.get(rule.as_str()).cloned() {
                ensure!(
                    evidence
                        .measured_readouts
                        .insert(leaf.scoped.clone(), source)
                        .is_none(),
                    "conflicting measured direction for {}",
                    leaf.scoped
                );
            }
        }
        if let Some(entry) = evidence.post_think_readouts.get(&leaf.scoped) {
            let (token, polarity) = match leaf.duty {
                Some(SqlMeasurementDuty::EmitThoughtClose { token }) => {
                    (Some(token), PostThinkPolarity::CloseOverContinuation)
                }
                Some(SqlMeasurementDuty::CompletedThought) => (
                    plan.stance.as_ref().and_then(|s| s.thinking_close),
                    PostThinkPolarity::CloseOverContinuation,
                ),
                Some(
                    SqlMeasurementDuty::PrecommitmentHabit {
                        habit:
                            portia_core::domain::epistemic::CognitiveHabit::InspectBeforeCommitting,
                    }
                    | SqlMeasurementDuty::ThinkingSubconeSensor { .. }
                    | SqlMeasurementDuty::ThinkingSubconeHandoff { .. },
                ) => (
                    plan.stance.as_ref().and_then(|s| s.thinking_close),
                    PostThinkPolarity::CloseOverContinuation,
                ),
                Some(SqlMeasurementDuty::RunawayThought) => (
                    plan.stance.as_ref().and_then(|s| s.thinking_close),
                    PostThinkPolarity::ContinuationOverClose,
                ),
                _ => anyhow::bail!("PostThink readout on unrelated receiver {}", leaf.scoped),
            };
            ensure!(
                Some(entry.close) == token && entry.polarity == polarity,
                "PostThink close token or polarity differs from {}",
                leaf.scoped
            );
            if polarity == PostThinkPolarity::ContinuationOverClose {
                register_headwind_twins(&leaf.scoped, evidence)?;
            }
            post.insert(leaf.scoped);
        }
    }
    ensure!(
        post.len() == evidence.post_think_readouts.len(),
        "PostThink readout has no authored receiver"
    );
    Ok(())
}

/// Physical checkpoint metadata required to lower a SQL plan.
pub struct SqlRecipeSnapshot {
    pub directory: std::path::PathBuf,
    pub tokenizer: tokenizers::Tokenizer,
    pub topology: portia_compiler::ir::PlanTopologyWitness,
    pub config: portia_compiler::QwenCheckpointConfig,
}

impl SqlRecipeSnapshot {
    pub fn open(dir: &Path, family: Option<&str>) -> Result<Self> {
        let config = portia_compiler::QwenCheckpointConfig::from_checkpoint_dir(dir)?;
        Self::open_config(dir, family, config)
    }

    pub fn open_config(
        dir: &Path,
        family: Option<&str>,
        config: portia_compiler::QwenCheckpointConfig,
    ) -> Result<Self> {
        Self::for_capture(dir, family, config, None)
    }

    fn for_capture(
        dir: &Path,
        family: Option<&str>,
        config: portia_compiler::QwenCheckpointConfig,
        measured_precision: Option<portia_core::ComputeDtype>,
    ) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = super::load_sql_tokenizer(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let raw: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let section = raw.get("text_config").unwrap_or(&raw);
        let precision = section
            .get("dtype")
            .or_else(|| section.get("torch_dtype"))
            .or_else(|| raw.get("dtype"))
            .or_else(|| raw.get("torch_dtype"))
            .and_then(serde_json::Value::as_str)
            .context("checkpoint config.json must declare its text compute dtype")?;
        let compat = portia_arch::model_identity::compute_snapshot_compatibility_key(
            dir,
            family,
            measured_precision.unwrap_or(portia_core::ComputeDtype::parse_canonical(precision)?),
            None,
        )?;
        let topology =
            portia_compiler::ir::PlanTopologyWitness::from_checkpoint_config(compat, &config);
        Ok(Self {
            directory: dir.to_owned(),
            tokenizer,
            topology,
            config,
        })
    }

    pub fn cache_dir(family: &str) -> Result<std::path::PathBuf> {
        portia_arch::hf_cache::resolve_cached_snapshot_with(family, |path| path.join("config.json").is_file() && path.join("tokenizer.json").is_file())
            .with_context(|| format!("no local checkpoint config.json and tokenizer.json available for {family}; pass its snapshot directory"))
    }

    pub fn cached(family: &str) -> Result<Self> {
        Self::open(&Self::cache_dir(family)?, Some(family))
    }
}

struct MeasuredCaptureSidecar {
    receipt: portia_compiler::ir::SidecarBindingReceipt,
    shapes: std::collections::BTreeMap<String, [usize; 2]>,
}

impl MeasuredCaptureSidecar {
    fn open(capture: &CompileCartridgeInputSpec, path: &Path) -> Result<Option<Self>> {
        let Some(sidecar) = &capture.activations_safetensors else {
            ensure!(capture.activations_safetensors_sha256.is_none(), "SQL capture declares a digest without an activation sidecar");
            return Ok(None);
        };
        let actual = portia_compiler::numerics::activation_sidecar::activation_sidecar_digests(
            &path.parent().unwrap_or(Path::new(".")).join(sidecar))?;
        if let Some(expected) = &capture.activations_safetensors_sha256 {
            ensure!(actual.bytes_sha256 == *expected, "SQL capture raw activation sidecar SHA-256 differs");
        }
        Ok(Some(Self {
            receipt: portia_compiler::ir::SidecarBindingReceipt {
                sidecar_rel_path: sidecar.to_str().context("sidecar path must be UTF-8")?.into(),
                raw_safetensors_sha256: actual.bytes_sha256,
                logical_capture_sha256: actual.logical_sha256,
            },
            shapes: actual.shapes,
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureRecipeSelection {
    Recorded,
    Refresh,
}

/// Tokenizer source used to verify emitted recipe readouts. A captured tokenizer
/// retains exactly the byte snapshot verified against its original publication.
#[derive(Debug)]
pub struct SqlPlanTokenizer {
    path: std::path::PathBuf,
    captured: Option<Box<tokenizers::Tokenizer>>,
}

impl SqlPlanTokenizer {
    pub fn checkpoint(path: std::path::PathBuf) -> Self {
        Self { path, captured: None }
    }

    pub fn path(&self) -> &Path { &self.path }

    fn verified_capture(input_json: &Path) -> Result<Option<Self>> {
        portia_arch::bpe_encoder::TokenizerBinding::open_optional(input_json)?
            .map(|(path, bytes)| {
                let mut tokenizer = tokenizers::Tokenizer::from_bytes(bytes).map_err(anyhow::Error::msg)?;
                tokenizer.with_padding(None);
                tokenizer.with_truncation(None).map_err(anyhow::Error::msg)?;
                Ok(Self { path, captured: Some(Box::new(tokenizer)) })
            }).transpose()
    }

    fn verify(&self, plan: &LoweredSqlCircuitPlan) -> Result<()> {
        match &self.captured {
            None => super::verify_sql_plan_tokenizer(plan, &self.path),
            Some(tokenizer) => super::starter_tokens::verify_sql_plan_readouts(plan, tokenizer),
        }
    }
}

/// Honor an embedded wire plan. Legacy captures without one need actual checkpoint metadata.
pub fn sql_circuit_plan_from_capture_json(
    input_json: &Path,
    tokenizer: Option<&Path>,
    selection: CaptureRecipeSelection,
) -> Result<(LoweredSqlCircuitPlan, SqlPlanTokenizer)> {
    let mut recorded_plan = None;
    let spec = CompileCartridgeInputSpec::read_with_plan_validator(input_json, |raw, capture| {
        let plan = decode_recorded_plan(raw)?;
        validate_measured_obligations(&plan, capture,false)?;
        recorded_plan = Some(plan);
        Ok(())
    })?;
    let captured_tokenizer = SqlPlanTokenizer::verified_capture(input_json)?;
    let directory = tokenizer
        .and_then(Path::parent)
        .filter(|dir| dir.join("config.json").is_file())
        .or_else(|| {
            input_json
                .parent()
                .filter(|dir| dir.join("config.json").is_file())
        });
    let checkpoint_dir = || -> Result<std::path::PathBuf> {
        match directory {
            Some(dir) => Ok(dir.to_owned()),
            None => SqlRecipeSnapshot::cache_dir(spec.model_family.as_deref().context("capture has no adjacent snapshot or checkpoint identity; supply its checkpoint tokenizer")?),
        }
    };
    let sidecar = MeasuredCaptureSidecar::open(&spec, input_json)?;
    if let Some(plan) = &mut recorded_plan {
        if let Some(file) = &sidecar {
            plan.bind_capture_sidecar(file.receipt.clone())?;
        } else {
            ensure!(plan.sidecar_bindings().is_empty(), "SQL plan binds a missing capture sidecar");
        }
    }
    if let Some(plan) = recorded_plan.take_if(|_| selection == CaptureRecipeSelection::Recorded) {
        let verified = match captured_tokenizer {
            Some(bound) => bound,
            None => SqlPlanTokenizer::checkpoint(match tokenizer {
                Some(path) => path.to_owned(),
                None => checkpoint_dir()?.join("tokenizer.json"),
            }),
        };
        return Ok((plan, verified));
    }
    let directory = checkpoint_dir()?;
    let checkpoint = SqlRecipeSnapshot::for_capture(
        &directory, spec.model_family.as_deref(),
        portia_compiler::QwenCheckpointConfig::from_checkpoint_dir(&directory)?,
        recorded_plan.as_ref().map(|plan| plan.topology().compatibility.compute_dtype()),
    )?;
    let tokenizer_path = checkpoint.directory.join("tokenizer.json");
    if let Some(old) = &recorded_plan {
        ensure!(old.topology() == &checkpoint.topology, "fresh SQL recipe checkpoint differs from recorded topology");
    }
    let layer = recorded_plan.as_ref().map(|p| p.target_layer).or_else(|| spec.obligations.as_ref()
        .and_then(|rows| rows.first().map(|row| row.layer.get())))
        .or_else(|| spec.activations.keys().next_back().map(|layer| layer.get()));
    let target_layer = checkpoint.config.resolve_router_layer(layer)?;
    let aux_layer = recorded_plan.as_ref().and_then(|plan| plan.aux_layer);
    let d_model = checkpoint.config.d_model;
    let geometry_width = spec.compiler_weight_geometry.as_ref().map(|g| g.norm_weight.len()).filter(|&w| w != 0);
    if let Some(width) = geometry_width {
        ensure!(width == d_model, "capture width {width} disagrees with checkpoint width {d_model}");
    }
    let style = portia_core::QwenTurnWireStyle::PostThinkDirect;
    let effective = captured_tokenizer.as_ref().and_then(|source| source.captured.as_deref()).unwrap_or(&checkpoint.tokenizer);
    let mut plan = super::elaborate_sql_scale_circuit_plan(
        effective,
        &checkpoint.topology,
        (&checkpoint.config).into(),
        aux_layer,
        target_layer,
        None,
        style,
    )
    .with_context(|| format!("lowering SQL recipe with {}", tokenizer_path.display()))?;
    let has_physical_histories = !spec.fit_evidence.physical_histories.is_empty();
    let mut measured_count = None;
    for layer in std::iter::once(plan.target_layer).chain(plan.aux_layer) {
        let observed = sidecar.as_ref().and_then(|file| file.shapes.get(&format!("activations.{layer}")).copied())
            .or_else(|| spec.activations.get(&portia_core::LayerIndex::new(layer))
                .and_then(|rows| rows.first().filter(|first| rows.iter().all(|r| r.len() == first.len())).map(|first| [rows.len(), first.len()])));
        if selection == CaptureRecipeSelection::Refresh && !has_physical_histories {
            let [count, width] = observed.with_context(|| format!("fresh SQL recipe requires measured activation rows at layer {layer}"))?;
            ensure!(count > 0 && width == d_model, "fresh layer {layer} requires nonempty rows of width {d_model}");
            ensure!(measured_count.get_or_insert(count) == &count, "fresh SQL target and auxiliary capture rows are unaligned");
        } else if selection == CaptureRecipeSelection::Refresh {
            if let Some([count, width]) = observed {
                ensure!(count > 0 && width == d_model, "fresh layer {layer} requires nonempty rows of width {d_model}");
                ensure!(measured_count.get_or_insert(count) == &count, "fresh SQL target and auxiliary capture rows are unaligned");
            } else if layer == plan.target_layer {
                let width = geometry_width.context("capture lacks its measured residual width")?;
                ensure!(width == d_model, "capture width {width} disagrees with checkpoint width {d_model}");
            }
        } else if layer == plan.target_layer {
            let width = observed.map(|[_, w]| w).or(geometry_width).context("capture lacks its measured residual width")?;
            ensure!(width == d_model, "capture width {width} disagrees with checkpoint width {d_model}");
        }
    }
    if let Some(file) = sidecar { plan.bind_capture_sidecar(file.receipt)?; }
    Ok((plan, captured_tokenizer.unwrap_or(SqlPlanTokenizer::checkpoint(tokenizer_path))))
}

/// Source files whose contents a SQL plan export must preserve.
#[derive(Clone, Copy)]
pub enum SqlPlanSource<'a> {
    Capture(&'a Path),
    Model(&'a portia_core::ModelSourceSpec),
}

/// Validate the checkpoint vocabulary before atomically publishing a complete plan.
pub fn publish_sql_circuit_plan(
    plan: &LoweredSqlCircuitPlan,
    out: &Path,
    source: SqlPlanSource<'_>,
    tokenizer: &SqlPlanTokenizer,
) -> Result<()> {
    let path = tokenizer.path();
    check_plan_destination(out, source, Some(path))?;
    if let SqlPlanSource::Capture(capture) = source {
        for receipt in plan.sidecar_bindings() {
            let sidecar = capture.parent().unwrap_or(Path::new(".")).join(&receipt.sidecar_rel_path);
            prevent_input_alias(out, &sidecar)?;
        }
    }
    ensure!(
        path.is_file(),
        "expected a regular tokenizer file at {}",
        path.display()
    );
    tokenizer.verify(plan)
        .with_context(|| format!("verifying SQL recipe token IDs with {}", path.display()))?;
    if let Some(snapshot) = path.parent().filter(|dir| dir.join("config.json").is_file()) {
        let key = &plan.topology().compatibility;
        let checkpoint = SqlRecipeSnapshot::for_capture(snapshot, Some(key.canonical_model_family()),
            portia_compiler::QwenCheckpointConfig::from_checkpoint_dir(snapshot)?, Some(key.compute_dtype()))?;
        ensure!(&checkpoint.topology == plan.topology(), "SQL plan topology or checkpoint identity differs from the selected snapshot");
    }
    portia_compiler::report::write_json_bytes_atomic(out, &serde_json::to_vec_pretty(plan)?)
        .with_context(|| format!("writing circuit plan {}", out.display()))
}

/// Export a capture with the same identity checks and atomic publication as the CLI.
pub fn emit_sql_circuit_plan_from_capture_json(
    input_json: &Path,
    out_json: &Path,
) -> Result<LoweredSqlCircuitPlan> {
    let source = SqlPlanSource::Capture(input_json);
    check_plan_destination(out_json, source, None)?;
    let (plan, tokenizer) = sql_circuit_plan_from_capture_json(input_json, None, CaptureRecipeSelection::Recorded)?;
    publish_sql_circuit_plan(&plan, out_json, source, &tokenizer)?;
    Ok(plan)
}

pub fn check_plan_destination(
    out: &Path,
    source: SqlPlanSource<'_>,
    tokenizer: Option<&Path>,
) -> Result<()> {
    const INPUTS: [&str; 6] = [
        "model.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "portia_model_provenance.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let (capture, snapshot) = match source {
        SqlPlanSource::Capture(path) => (
            Some(path),
            path.parent()
                .filter(|dir| dir.join("config.json").is_file()),
        ),
        SqlPlanSource::Model(source) => {
            (None, source.local_checkpoint_dir().map(|dir| dir.as_path()))
        }
    };
    let name = out.file_name().context("choose a file for --out-json")?;
    let parent = out
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let decoder = tokenizer
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name == "tokenizer.json")
        })
        .map(|path| path.with_file_name("tokenizer_config.json"));
    if let Some(path) = decoder
        .as_ref()
        .filter(|path| path.file_name() == Some(name))
    {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        ensure!(
            parent.canonicalize()? != dir.canonicalize()?,
            "{} is reserved for tokenizer metadata; choose a different --out-json",
            out.display()
        );
    }
    let tokenizer_dir = tokenizer.and_then(Path::parent);
    let snapshots = [snapshot, tokenizer_dir].into_iter().flatten();
    for snapshot in snapshots
        .clone()
        .filter(|_| INPUTS.iter().any(|input| name == *input))
    {
        ensure!(
            parent.canonicalize()? != snapshot.canonicalize()?,
            "{} is reserved for snapshot metadata; choose a different --out-json",
            out.display()
        );
    }
    let dest = match fs::metadata(out) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(err).with_context(|| format!("checking --out-json {}", out.display()))
        }
    };
    ensure!(
        dest.is_file(),
        "{} is not a regular file; choose a different --out-json",
        out.display()
    );
    let inputs = snapshots.flat_map(|dir| INPUTS.map(|name| dir.join(name)));
    for input in inputs
        .chain(capture.into_iter().chain(tokenizer).map(Path::to_owned))
        .chain(decoder)
    {
        prevent_input_alias(out, &input)?;
    }
    Ok(())
}

fn prevent_input_alias(out: &Path, input: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let dest = match fs::metadata(out) {
        Ok(dest) => dest,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    match fs::metadata(input) {
        Ok(meta) => ensure!(
            (dest.dev(), dest.ino()) != (meta.dev(), meta.ino()),
            "{} aliases input {}; choose a different --out-json",
            out.display(),
            input.display()
        ),
        Err(err) if err.kind() == ErrorKind::NotFound => (),
        Err(err) => {
            return Err(err).with_context(|| format!("checking input {}", input.display()))
        }
    }
    Ok(())
}

/// Realize the SQL capture's native groups at their already selected global sites.
/// The same physical hydration and sidecar checks are used by other circuit domains.
pub fn realize_sql_native_groups(input:&Path, prepared:&portia_compiler::cartridge_compile::gpu_fit::PreparedFit, groups:&std::collections::BTreeSet<usize>, installed:&Path)->Result<portia_compiler::cartridge_compile::category_v2::NativeRealization>{
    use portia_compiler::cartridge_compile::category_v2::{realize_bound_native_groups,CategoryCompileOptions};
    let source=std::fs::read_to_string(input)?;
    let spec:CompileCartridgeInputSpec=serde_json::from_str(&source)?;
    let raw=spec.lowered_circuit_plan.as_ref().context("missing SQL native circuit plan")?;
    let plan=decode_recorded_plan(raw)?;
    validate_measured_obligations(&plan,&spec,false)?;
    anyhow::ensure!(spec.base_intermediate_size.is_none_or(|n| n == prepared.base_intermediate_size)
        && spec.widened_slots.is_none_or(|n| n == prepared.widened_slots),
        "SQL native checkpoint width differs from the verified physical allocation");
    let options=CategoryCompileOptions{slot_obligations:spec.slot_obligations,fit_evidence:spec.fit_evidence,checkpoint_revision:spec.checkpoint_revision,
        model_family:spec.model_family,base_intermediate_size:Some(prepared.base_intermediate_size),widened_slots:Some(prepared.widened_slots),
        activations_safetensors:spec.activations_safetensors,activations_safetensors_sha256:spec.activations_safetensors_sha256,
        ..Default::default()};
    realize_bound_native_groups(input,&source,plan.lowered(),&options,prepared,groups,installed)
}
