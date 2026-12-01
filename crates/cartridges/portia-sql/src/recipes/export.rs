use super::LoweredSqlCircuitPlan;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::CompileCartridgeInputSpec;
use std::path::Path;
use std::{fs, io::ErrorKind};

fn decode_recorded_plan(raw: &serde_json::value::RawValue) -> Result<LoweredSqlCircuitPlan> {
    use portia_compiler::ir::{LoweredCircuitPlan, CIRCUIT_PLAN_V2_SCHEMA_VERSION};
    #[derive(serde::Deserialize)]
    struct Version<'a> {
        schema_version: Option<&'a str>,
    }
    let version: Version<'_> = serde_json::from_str(raw.get())?;
    if version.schema_version == Some(CIRCUIT_PLAN_V2_SCHEMA_VERSION) {
        let wrapper: LoweredCircuitPlan<super::SqlPlanDomain> = serde_json::from_str(raw.get())?;
        wrapper.validate_topology_and_placement()?;
        return LoweredSqlCircuitPlan::try_from(wrapper).map_err(Into::into);
    }
    serde_json::from_str(raw.get()).context("invalid lowered SQL circuit plan")
}

/// Reconstruct and verify the SQL circuit without reserializing the capture's wire plan.
pub fn validate_sql_plan(raw: &serde_json::value::RawValue) -> Result<()> {
    decode_recorded_plan(raw).map(drop)
}

pub fn read_sql_capture(path: &Path) -> Result<CompileCartridgeInputSpec> {
    let mut decoded = None;
    let spec = CompileCartridgeInputSpec::read_with_plan_validator(path, |raw| {
        decoded=Some(decode_recorded_plan(raw)?);
        Ok(())
    })?;
    if let Some(plan)=decoded {
        for (rule,recipe) in &plan.orient_router.margin_assists {
            let mut supplied=spec.obligations.iter().flatten().filter(|o|o.obligation_id==rule.as_str());
            let obligation=supplied.next().with_context(||format!("missing measured margin-assist obligation at the {} decision",rule.as_str()))?;
            ensure!(supplied.next().is_none(),"duplicate measured margin-assist obligation for {rule}");
            let Some(portia_compiler::cartridge_compile::ExplicitObligationOrgan::ProfiledMarginAssist{profile})=&obligation.organ else {
                anyhow::bail!("missing causal curve and physical margin/commitment readouts for {rule}");
            };
            ensure!(profile.plan==*recipe && obligation.expected_mode==Some(rule.expected_mode()),"measured margin-assist schedule or pivot differs from recipe for {rule}");
        }
    }
    Ok(spec)
}

/// Build the capture's plan from its recorded recipe, or from geometry for older captures.
pub fn sql_circuit_plan_from_capture_json(input_json: &Path) -> Result<LoweredSqlCircuitPlan> {
    let mut recorded_plan = None;
    let spec = CompileCartridgeInputSpec::read_with_plan_validator(input_json, |raw| {
        recorded_plan = Some(decode_recorded_plan(raw)?);
        Ok(())
    })?;
    if let Some(plan) = recorded_plan {
        return Ok(plan);
    }
    let d_model = spec
        .compiler_weight_geometry
        .as_ref()
        .map(|g| g.norm_weight.len())
        .filter(|&d| d > 0)
        .or_else(|| {
            spec.activations
                .values()
                .find_map(|rows| rows.first().map(Vec::len))
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "capture JSON {} lacks `compiler_weight_geometry.norm_weight` and inline `activations` to resolve `d_model`",
                input_json.display()
            )
        })?;
    let target_layer = spec
        .obligations
        .as_ref()
        .and_then(|obs| obs.first().map(|o| o.layer.get()))
        .or_else(|| spec.activations.keys().next_back().map(|l| l.get()))
        .unwrap_or(22);
    let mut wire_style = super::resolve_recipe_wire_style(spec.model_family.as_deref());
    if !wire_style.is_post_think()
        && !spec.capture_row_banks.is_empty()
        && !spec
            .capture_row_banks
            .iter()
            .any(|b| matches!(b.0, portia_core::CartridgeBank::ModePlan(_)))
    {
        wire_style = portia_core::QwenTurnWireStyle::PostThinkDirect;
    }
    super::elaborate_sql_scale_circuit_plan_with_wire_style(
        spec.model_family.as_deref(),
        d_model,
        None,
        target_layer,
        None,
        wire_style,
    )
    .map_err(Into::into)
}

/// Source files whose contents a SQL plan export must preserve.
pub enum SqlPlanSource<'a> {
    Capture(&'a Path),
    Model(&'a portia_core::ModelSourceSpec),
}

/// Validate the checkpoint vocabulary before atomically publishing a complete plan.
pub fn publish_sql_circuit_plan(
    plan: &LoweredSqlCircuitPlan,
    out: &Path,
    source: SqlPlanSource<'_>,
    tokenizer: Option<&Path>,
) -> Result<()> {
    check_plan_destination(out, source, tokenizer)?;
    if let Some(path) = tokenizer {
        ensure!(
            path.is_file(),
            "expected a regular tokenizer file at {}",
            path.display()
        );
        super::verify_sql_plan_tokenizer(plan, path)
            .with_context(|| format!("verifying SQL recipe token IDs with {}", path.display()))?;
    }
    portia_compiler::report::write_json_bytes_atomic(out, &serde_json::to_vec_pretty(plan)?)
        .with_context(|| format!("writing circuit plan {}", out.display()))
}

/// Export a capture with the same identity checks and atomic publication as the CLI.
pub fn emit_sql_circuit_plan_from_capture_json(
    input_json: &Path,
    out_json: &Path,
) -> Result<LoweredSqlCircuitPlan> {
    let plan = sql_circuit_plan_from_capture_json(input_json)?;
    publish_sql_circuit_plan(&plan, out_json, SqlPlanSource::Capture(input_json), None)?;
    Ok(plan)
}

fn check_plan_destination(
    out: &Path,
    source: SqlPlanSource<'_>,
    tokenizer: Option<&Path>,
) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    const INPUTS: [&str; 4] = [
        "config.json",
        "portia_model_provenance.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let (capture, snapshot) = match source {
        SqlPlanSource::Capture(path) => (Some(path), None),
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
        .filter(|path| path.file_name().is_some_and(|name| name == "tokenizer.json"))
        .map(|path| path.with_file_name("tokenizer_config.json"));
    if let Some(path) = decoder.as_ref().filter(|path| path.file_name() == Some(name)) {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        ensure!(
            parent.canonicalize()? != dir.canonicalize()?,
            "{} is reserved for tokenizer metadata; choose a different --out-json", out.display()
        );
    }
    if let Some(snapshot) = snapshot.filter(|_| INPUTS.iter().any(|input| name == *input)) {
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
    let inputs = snapshot
        .into_iter()
        .flat_map(|dir| INPUTS.map(|name| dir.join(name)));
    for input in inputs.chain(capture.into_iter().chain(tokenizer).map(Path::to_owned)).chain(decoder) {
        match fs::metadata(&input) {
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
    }
    Ok(())
}
