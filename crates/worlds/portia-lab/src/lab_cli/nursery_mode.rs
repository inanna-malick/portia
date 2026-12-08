use super::*;
use crate::nursery_cmd::canary_gate::{CanaryGateMode, CanaryThresholds, CANARY_ROOM_COUNT};
use anyhow::Context;
use portia_nursery::procedural_sql::RowShrinkPolicy;
use std::num::{NonZeroU16, NonZeroUsize};
use std::path::Path;

fn files_overlap(left: &std::path::Path, right: &std::path::Path) -> bool {
    left.starts_with(right) || right.starts_with(left)
}

fn shrink_paths_overlap(left: &std::path::Path, right: &std::path::Path) -> bool {
    if files_overlap(left, right) {
        return true;
    }
    #[cfg(unix)]
    if let (Ok(left), Ok(right)) = (left.metadata(), right.metadata()) {
        use std::os::unix::fs::MetadataExt;
        return (left.dev(), left.ino()) == (right.dev(), right.ino());
    }
    false
}

fn output_destination(path: &std::path::Path) -> Result<PathBuf> {
    use std::path::Component;
    let mut dest = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::ParentDir => { dest.pop(); }
            Component::CurDir => {}
            Component::RootDir | Component::Normal(_) | Component::Prefix(_) => {
                dest.push(component);
                match dest.canonicalize() {
                    Ok(real) => dest = real,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        match dest.symlink_metadata() {
                            Ok(meta) => ensure!(!meta.is_symlink(), "dangling destination symlink: {}", dest.display()),
                            Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => {}
                            Err(other) => return Err(other.into()),
                        }
                    }
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }
    Ok(dest)
}

pub(crate) fn verify_shrink_paths(inputs: &[&Path], outputs: &[(&str, &Path)]) -> Result<()> {
    let mut protected_paths = inputs.iter().map(|path| output_destination(path)).collect::<Result<Vec<_>>>()?;
    for &(flag, output) in outputs {
        let dest = output_destination(output)?;
        ensure!(
            protected_paths.iter().all(|path| !shrink_paths_overlap(path, &dest)),
            "{flag} conflicts with a shrink input or output: {}", output.display()
        );
        protected_paths.push(dest);
    }
    Ok(())
}

fn existing_file_identity(path: &Path) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let file = path.metadata().ok()?;
        Some((file.dev(), file.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

pub(super) fn check_canary_artifact_paths(
    outputs: &[(&str, Option<&Path>)],
    inputs: &[(&str, Option<&Path>)],
) -> Result<()> {
    let resolve = |entries: &[(&str, Option<&Path>)]| {
        entries
            .iter()
            .filter_map(|&(flag, path)| {
                path.map(|path| {
                    let dest = output_destination(path)
                        .with_context(|| format!("could not resolve {flag} {}", path.display()))?;
                    let identity = existing_file_identity(&dest);
                    Ok((flag.to_owned(), dest, identity))
                })
            })
            .collect::<Result<Vec<_>>>()
    };
    let outputs = resolve(outputs)?;
    let inputs = resolve(inputs)?;
    for (index, (flag, dest, identity)) in outputs.iter().enumerate() {
        for (other_flag, other, other_identity) in outputs[..index].iter().chain(&inputs) {
            ensure!(
                !(files_overlap(dest, other) || identity.is_some() && identity == other_identity),
                "canary artifacts require separate paths: {flag} conflicts with {other_flag} ({} and {})",
                dest.display(),
                other.display()
            );
        }
    }
    Ok(())
}

/// Parsed sub-mode for interactive `portia-lab nursery --playtest-dir <DIR>` sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaytestCommand {
    Init {
        dir: PathBuf,
        load_bank_json: Option<PathBuf>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        channel: InteractionChannel,
        act_filter: Option<NurseryActFilter>,
        seed: u64,
        only_episode: Option<usize>,
        only_node: Option<usize>,
        blind_schema: bool,
        self_check: bool,
        synth_mode: NurserySynthMode,
        openai_model: Option<String>,
        luna_concurrency: usize,
    },
    Step {
        dir: PathBuf,
        load_bank_json: Option<PathBuf>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        channel: InteractionChannel,
        mode: String,
        payload: String,
        copy_last_read: bool,
        self_check: bool,
    },
}

/// Exhaustive CLI dispatch mode for `portia-lab nursery`, validating mutually-exclusive flags
/// (`--from-report-json`, `--shrink-failures-from`, `--bank-only`, `--oracle-capture-out`, `--playtest-dir`) fail-closed at
/// the CLI door before opening files or spawning workers.
#[derive(Debug, Clone)]
pub enum NurseryCommandMode {
    RenderReport {
        dialect: Option<NurseryDialect>,
        progress_file: Option<PathBuf>,
        from_report_json: PathBuf,
        human_reviews_json: Option<PathBuf>,
        spec_defects_jsonl: Option<PathBuf>,
        load_bank_json: Option<PathBuf>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        out_json: Option<PathBuf>,
        out_md: Option<PathBuf>,
    },
    DiagnoseFailures {
        config: Box<ProceduralTreeRunConfig>,
        report_path: PathBuf,
        source_bank_path: Option<PathBuf>,
        out_diagnosis_path: Option<PathBuf>,
        out_json: Option<PathBuf>,
        dialect_override: Option<NurseryDialect>,
        entity_names_override: Option<EntityNameStyle>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
    },
    ShrinkFailures {
        config: Box<ProceduralTreeRunConfig>,
        report_path: PathBuf,
        source_bank_path: PathBuf,
        out_bank_path: PathBuf,
        out_report_path: Option<PathBuf>,
        out_json: Option<PathBuf>,
        dialect_override: Option<NurseryDialect>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        row_policy: RowShrinkPolicy,
        max_evals: NonZeroUsize,
    },
    BuildBankOnly {
        dialect: NurseryDialect,
        progress_file: Option<PathBuf>,
        save_bank_json: PathBuf,
        save_subagent_twin_json: Option<PathBuf>,
        surface: Option<crate::nursery_cmd::ScenarioPromptSurface>,
        save_surface_twin_json: Option<PathBuf>,
        build_calibration_bank: bool,
        channel: InteractionChannel,
        act_filter: Option<NurseryActFilter>,
        scale_band: Option<BiasedScaleBand>,
        episodes: usize,
        only_episode: Option<usize>,
        seed: Option<u64>,
        branch_factor: usize,
        max_depth: usize,
        max_nodes: usize,
        blind_schema: bool,
        entity_names: EntityNameStyle,
        synth_mode: NurserySynthMode,
        openai_model: Option<String>,
        luna_concurrency: usize,
        canary_bank_json: Option<PathBuf>,
        canary_trees: usize,
        canary_offset: usize,
        out_json: Option<PathBuf>,
    },
    HarvestOracleCapture {
        progress_file: Option<PathBuf>,
        oracle_capture_out: PathBuf,
        calibration_thinking_tokens: Option<usize>,
        rollout_reports: Vec<PathBuf>,
        stance_probe: Option<PathBuf>,
        precommitment_files:Option<PathBuf>,
        receiver_rails: Option<PathBuf>,
        shrink_failures: bool,
        save_bank_json: Option<PathBuf>,
        load_bank_json: Option<PathBuf>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        channel: InteractionChannel,
        scale_band: Option<BiasedScaleBand>,
        episodes: usize,
        seed: Option<u64>,
        blind_schema: bool,
        entity_names: EntityNameStyle,
        synth_mode: NurserySynthMode,
        openai_model: Option<String>,
        luna_concurrency: usize,
        model: String,
        cartridge: CartridgeRequestSpec,
        worker_endpoint: WorkerEndpointSpec,
        launch_options: WorkerLaunchOptions,
        target_layer: Option<usize>,
        jobs: Option<usize>,
        worker_sharing: crate::WorkerSharing,
        max_batch_size: Option<usize>,
        out_json: Option<PathBuf>,
    },
    RebindOracleCapture {
        progress_file: Option<PathBuf>,
        source_capture: PathBuf,
        oracle_capture_out: PathBuf,
        precommitment_files: Option<PathBuf>,
        receiver_rails: Option<PathBuf>,
        model: String,
        model_family: Option<String>,
        target_layer: Option<usize>,
        out_json: Option<PathBuf>,
    },
    Playtest {
        command: PlaytestCommand,
        progress_file: Option<PathBuf>,
    },
    EvalSweep {
        dialect: NurseryDialect,
        record_calibration_rollout: bool,
        canary_gate_mode: CanaryGateMode,
        difficulty_tiers: Vec<EvalDifficultyTier>,
        save_subagent_twin_json: Option<PathBuf>,
        surface: Option<crate::nursery_cmd::ScenarioPromptSurface>,
        save_surface_twin_json: Option<PathBuf>,
        progress_file: Option<PathBuf>,
        app_filter: NurseryAppFilter,
        channel: InteractionChannel,
        act_filter: Option<NurseryActFilter>,
        scale_band: Option<BiasedScaleBand>,
        save_bank_json: Option<PathBuf>,
        load_bank_json: Option<PathBuf>,
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        canary_bank_json: Option<PathBuf>,
        canary_trees: usize,
        canary_offset: usize,
        episodes: usize,
        only_episode: Option<usize>,
        only_node: Option<usize>,
        seed: Option<u64>,
        branch_factor: usize,
        max_depth: usize,
        beam_width: Option<usize>,
        max_nodes: usize,
        max_turns: usize,
        decode_preset: crate::nursery_cmd::NurseryDecodePreset,
        thinking_budget_policy: Option<portia_runtime::ThinkingBudgetPolicy>,
        followup_waves: usize,
        jobs: Option<usize>,
        worker_sharing: crate::WorkerSharing,
        max_batch_size: Option<usize>,
        effective_self_check: bool,
        structural_only: bool,
        blind_schema: bool,
        entity_names: EntityNameStyle,
        synth_mode: NurserySynthMode,
        openai_model: Option<String>,
        luna_concurrency: usize,
        coroner: bool,
        diagnose_failures: bool,
        model: String,
        cartridge: CartridgeRequestSpec,
        worker_endpoint: WorkerEndpointSpec,
        launch_options: Box<WorkerLaunchOptions>,
        failures_jsonl: Option<PathBuf>,
        spec_defects_jsonl: Option<PathBuf>,
        out_json: Option<PathBuf>,
        out_md: Option<PathBuf>,
        rust_isolation: portia_worlds_extra::rust_ast::RustVerifyIsolation,
    },
}

impl NurseryCommandMode {
    pub fn try_from_cli(command: LabCommands) -> Result<Self> {
        let LabCommands::Nursery {
            episodes,
            calibration_worlds,
            language, flavor, save_surface_twin_json,
            app,
            dialect,
            channel,
            synth_user,
            scale_band,
            act,
            difficulty_tier,
            build_calibration_bank,
            save_bank_json,
            save_subagent_twin_json,
            bank_only,
            load_bank_json, prompt_surface,
            canary_bank_json,
            canary_trees,
            canary_offset,
            canary_gate,
            canary_before_full,
            canary_min_pass,
            canary_max_forced_closes,
            self_check,
            structural_only,
            seed,
            only_episode,
            only_node,
            blind_schema,
            entity_names,
            failures_jsonl,
            spec_defects_jsonl,
            model,
            model_family,
            allow_cartridge_model_mismatch,
            trace_jsonl,
            cartridge,
            worker_cmd,
            worker_url,
            openai_model,
            max_turns,
            decode_preset,
            thinking_budget_policy,
            followup_waves,
            branch_factor,
            beam_width,
            user_turns,
            max_nodes,
            luna_concurrency,
            coroner,
            diagnose_failures,
            diagnose_failures_from,
            out_diagnosis_json,
            out_json,
            out_md,
            progress_file,
            from_report_json,
            shrink_failures_from,
            out_bank_json,
            out_shrink_report_json,
            shrink_rows,
            max_shrink_evals,
            human_reviews_json,
            oracle_capture_out,
            rebind_capture_from,
            calibration_thinking_tokens,
            record_calibration_rollout,
            rollout_reports,
            stance_probe,
                precommitment_files,
            receiver_rails,
            shrink_failures,
            target_layer,
            jobs,
            worker_sharing,
            max_batch_size,
            playtest_dir,
            playtest_mode,
            playtest_payload,
            playtest_copy_last_read,
            rust_sandbox_docker,
        } = command
        else {
            bail!("expected `portia-lab nursery` command");
        };

        for (flag, value) in [("--worker-url", &worker_url), ("--worker-cmd", &worker_cmd)] {
            ensure!(value.as_deref().is_none_or(|value| !value.trim().is_empty()), "{flag} requires a nonblank value");
        }
        let worker_endpoint = WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())?;
        worker_sharing.validate_endpoint(&worker_endpoint)?;
        ensure!(prompt_surface.is_none() || (load_bank_json.is_some() && matches!(synth_user.as_str(), "deterministic" | "oracle")),
            "--prompt-surface uses the stored bank and requires deterministic or oracle replay");
        ensure!(prompt_surface.is_none() || playtest_mode.is_none(), "--prompt-surface is chosen when a playtest starts");
        let explicit_act = parse_nursery_act_filter(act.as_deref())?;
        let parsed_channel: InteractionChannel = channel.parse()?;
        let app_filter: NurseryAppFilter = app.parse()?;
        if let Some(report_path) = diagnose_failures_from {
            ensure!(app_filter == NurseryAppFilter::Sql, "--diagnose-failures-from requires --app sql");
            ensure!(jobs.is_none_or(|count| count.get() == 1), "--diagnose-failures-from uses a single worker; --jobs must be 1");
            let inputs = [
                Some(report_path.as_path()),
                load_bank_json.as_deref(),
                cartridge.as_deref(),
                Some(Path::new(&model)).filter(|path| path.exists()),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
            let outputs = [
                ("--out-diagnosis-json", out_diagnosis_json.as_deref()),
                ("--out-json", out_json.as_deref()),
                ("--trace-jsonl", trace_jsonl.as_deref()),
            ]
            .into_iter()
            .filter_map(|(flag, path)| path.map(|path| (flag, path)))
            .collect::<Vec<_>>();
            verify_shrink_paths(&inputs, &outputs)?;
            if entity_names.is_some() {
                ensure!(
                    explicit_act != Some(NurseryActFilter::Transfer)
                        || entity_names == Some(EntityNameStyle::RealisticCorporate),
                    "external transfer uses pinned dataset entity names"
                );
            }
            return Ok(Self::DiagnoseFailures {
                config: Box::new(ProceduralTreeRunConfig {
                    channel: parsed_channel,
                    act_filter: explicit_act,
                    scale_band: parse_nursery_scale_band(&scale_band)?,
                    episodes: episodes.unwrap_or(8).max(1),
                    only_episode,
                    only_node,
                    branch_factor: branch_factor.unwrap_or(3).max(1),
                    max_depth: user_turns.unwrap_or(DEFAULT_NURSERY_TREE_DEPTH).max(1),
                    max_total_nodes: max_nodes.max(1),
                    blind_schema,
                    entity_names: entity_names.unwrap_or_default(),
                    structural_only,
                    model: normalize_model_identifier(&model),
                    cartridge: CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref()),
                    worker_endpoint,
                    launch_options: WorkerLaunchOptions {
                        model_family,
                        allow_cartridge_model_mismatch,
                        trace_jsonl,
                    },
                    max_turns: max_turns.max(1),
                    decode_preset,
                    thinking_budget_policy,
                    worker_sharing,
                    max_batch_size: max_batch_size.map(NonZeroUsize::get),
                    ..ProceduralTreeRunConfig::default()
                }),
                report_path,
                source_bank_path: load_bank_json,
                out_diagnosis_path: out_diagnosis_json,
                out_json,
                dialect_override: dialect,
                entity_names_override: entity_names,
                prompt_surface,
            });
        }
        if let Some(report_path) = shrink_failures_from {
            ensure!(app_filter == NurseryAppFilter::Sql, "--shrink-failures-from requires --app sql");
            ensure!(synth_user.parse::<NurserySynthMode>()? == NurserySynthMode::Deterministic,
                "--shrink-failures-from requires live workers and --synth-user deterministic to replay stored prompts");
            ensure!(jobs.is_none_or(|count| count.get() == 1), "--shrink-failures-from uses a single worker; --jobs must be 1");

            let source_bank_path = load_bank_json.context("--shrink-failures-from requires --load-bank-json")?;
            let out_bank_path = out_bank_json.context("--shrink-failures-from requires --out-bank-json")?;
            let inputs = [
                Some(report_path.as_path()), Some(source_bank_path.as_path()),
                cartridge.as_deref(), Some(Path::new(&model)).filter(|path| path.exists()),
            ].into_iter().flatten().collect::<Vec<_>>();
            let outputs = [
                ("--out-bank-json", Some(out_bank_path.as_path())),
                ("--out-shrink-report-json", out_shrink_report_json.as_deref()),
                ("--out-json", out_json.as_deref()),
                ("--trace-jsonl", trace_jsonl.as_deref()),
            ].into_iter().filter_map(|(flag, path)| path.map(|path| (flag, path))).collect::<Vec<_>>();
            verify_shrink_paths(&inputs, &outputs)?;
            return Ok(Self::ShrinkFailures {
                config: Box::new(ProceduralTreeRunConfig {
                    channel: parsed_channel,
                    only_episode,
                    only_node,
                    structural_only,
                    model: normalize_model_identifier(&model),
                    cartridge: CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref()),
                    worker_endpoint,
                    launch_options: WorkerLaunchOptions { model_family, allow_cartridge_model_mismatch, trace_jsonl },
                    max_turns: max_turns.max(1),
                    decode_preset,
                    thinking_budget_policy,
                    worker_sharing,
                    max_batch_size: max_batch_size.map(NonZeroUsize::get),
                    ..ProceduralTreeRunConfig::default()
                }),
                report_path,
                source_bank_path,
                out_bank_path,
                out_report_path: out_shrink_report_json,
                out_json,
                dialect_override: dialect,
                prompt_surface,
                row_policy: if shrink_rows {
                    RowShrinkPolicy::BinarySearchToFloor { floor: NonZeroU16::MIN }
                } else {
                    RowShrinkPolicy::PreserveRows
                },
                max_evals: max_shrink_evals,
            });
        }
        let canary_gate_mode = if canary_gate || canary_before_full {
            ensure!(app_filter == NurseryAppFilter::Sql,
                "--canary-gate and --canary-before-full require --app sql");
            ensure!(
                beam_width.is_none_or(|width| width == 0),
                "--beam-width would prune rooms selected by the canary gate"
            );
            let defaults = CanaryThresholds::default();
            let thresholds = CanaryThresholds {
                min_passed_rooms: canary_min_pass.unwrap_or(defaults.min_passed_rooms),
                max_forced_close_turns: canary_max_forced_closes
                    .unwrap_or(defaults.max_forced_close_turns),
            };
            ensure!(
                thresholds.min_passed_rooms <= CANARY_ROOM_COUNT,
                "--canary-min-pass must be in 0..={CANARY_ROOM_COUNT}"
            );
            if canary_gate {
                CanaryGateMode::GateOnly(thresholds)
            } else {
                CanaryGateMode::BeforeFullSweep(thresholds)
            }
        } else {
            CanaryGateMode::Disabled
        };
        if canary_gate_mode != CanaryGateMode::Disabled {
            check_canary_artifact_paths(
                &[
                    ("--out-json", out_json.as_deref()),
                    ("--out-md", out_md.as_deref()),
                    ("--failures-jsonl", failures_jsonl.as_deref()),
                    ("--spec-defects-jsonl", spec_defects_jsonl.as_deref()),
                    ("--trace-jsonl", trace_jsonl.as_deref()),
                    ("--progress-file", progress_file.as_deref()),
                ],
                &[
                    ("--load-bank-json", load_bank_json.as_deref()),
                    ("--canary-bank-json", canary_bank_json.as_deref()),
                    ("--cartridge", cartridge.as_deref()),
                ],
            )?;
        }
        if dialect.is_some() {
            ensure!(app_filter != NurseryAppFilter::RustAstHylo, "--dialect applies to the SQL nursery");
        }
        if entity_names.is_some() {
            ensure!(
                app_filter == NurseryAppFilter::Sql && playtest_dir.is_none(),
                "--entity-names applies to generated SQL sweeps, banks, and captures (--app sql)"
            );
            ensure!(
                explicit_act != Some(NurseryActFilter::Transfer)
                    || entity_names == Some(EntityNameStyle::RealisticCorporate),
                "external transfer uses pinned dataset entity names"
            );
        }
        let resolved_entity_names = entity_names.unwrap_or_default();
        if dialect == Some(NurseryDialect::Postgres) {
            ensure!(oracle_capture_out.is_none() && !build_calibration_bank,
                "SQL cartridge calibration uses SQLite worlds");
            ensure!(playtest_dir.is_none(), "interactive playtest directories store SQLite sessions");
        }
        if decode_preset != crate::nursery_cmd::NurseryDecodePreset::Release || thinking_budget_policy.is_some() {
            ensure!(
                matches!(
                    app_filter,
                    NurseryAppFilter::Sql | NurseryAppFilter::RustAstHylo | NurseryAppFilter::All
                ) && !bank_only
                    && !build_calibration_bank
                    && from_report_json.is_none()
                    && playtest_dir.is_none()
                    && oracle_capture_out.is_none(),
                "thinking budget and decode options require a live nursery rollout"
            );
        }
        let standard_default = app_filter != NurseryAppFilter::RustAstHylo
            && load_bank_json.is_none() && from_report_json.is_none() && playtest_dir.is_none()
            && !build_calibration_bank && oracle_capture_out.is_none() && canary_bank_json.is_none()
            && episodes.is_none() && branch_factor.is_none() && user_turns.is_none()
            && followup_waves == 0 && max_nodes == 750 && scale_band == "stratified";
        let act_filter = explicit_act.or(standard_default.then_some(NurseryActFilter::ThreeAct));
        let generate_calibration = (build_calibration_bank || oracle_capture_out.is_some())
            && load_bank_json.is_none()
            && rebind_capture_from.is_none();
        ensure!(calibration_worlds.is_none() || (generate_calibration && app_filter == NurseryAppFilter::Sql),
            "--calibration-worlds requires a new SQL calibration bank or oracle capture");
        let episodes = if generate_calibration {
            let count = calibration_worlds.map(|count| count.0).or(episodes)
                .unwrap_or(portia_nursery::procedural_sql::DEFAULT_CALIBRATION_WORLD_COUNT);
            ensure!((1..=crate::nursery_cmd::MAX_ORACLE_TRAIN_EPISODES).contains(&count),
                "calibration --episodes must be in 1..={}", crate::nursery_cmd::MAX_ORACLE_TRAIN_EPISODES);
            count
        } else {
            episodes.unwrap_or(8)
        };
        // Transfer fixtures embed their revision and data hashes. Every caller authenticates
        // the same corpus, regardless of an evaluation's random seed.
        let seed = if explicit_act == Some(NurseryActFilter::Transfer) { Some(0) } else { seed };
        use portia_nursery::procedural_sql::prompts::OperationalPromptFlavor;
        let surface = if language.is_some() || flavor.is_some() || save_surface_twin_json.is_some() {
            let language = language.as_deref().unwrap_or("en");
            let default_flavor = if save_surface_twin_json.is_some() && language != "multilingual" { "shift-handoff" } else { "plain" };
            let flavor = match flavor.as_deref().unwrap_or(default_flavor) {
                "plain" => OperationalPromptFlavor::Plain,
                "shift-handoff" | "shift_handoff" => OperationalPromptFlavor::ShiftHandoff,
                raw => bail!("unknown --flavor {raw:?}; expected plain or shift-handoff"),
            };
            ensure!(app_filter == NurseryAppFilter::Sql && !build_calibration_bank && oracle_capture_out.is_none() && from_report_json.is_none() && playtest_dir.is_none(),
                "SQL surface flags require an evaluation bank or sweep");
            let surface = crate::nursery_cmd::ScenarioPromptSurface::parse(language, flavor)?;
            ensure!(!parsed_channel.is_subagent() || surface == Default::default(),
                "subagent surfaces use plain English; select --channel colleague to render a human variant");
            Some(surface)
        } else { None };
        if let Some(path) = &save_surface_twin_json {
            ensure!(save_bank_json.is_some() && !parsed_channel.is_subagent(), "--save-surface-twin-json requires --save-bank-json and a human channel");
            ensure!(surface != Some(crate::nursery_cmd::ScenarioPromptSurface::default()), "surface twin must change the language or flavor of the clean English bank");
            let dest = output_destination(path)?;
            for other in [&save_bank_json, &save_subagent_twin_json, &load_bank_json, &out_json, &out_md, &failures_jsonl, &progress_file,
                &spec_defects_jsonl, &trace_jsonl, &cartridge, &canary_bank_json].into_iter().flatten() {
                ensure!(!files_overlap(&dest, &output_destination(other)?), "overlapping --save-surface-twin-json destination");
            }
        }
        if let Some(path) = &spec_defects_jsonl {
            ensure!(app_filter != NurseryAppFilter::RustAstHylo && !bank_only && !build_calibration_bank
                && oracle_capture_out.is_none() && playtest_dir.is_none(),
                "--spec-defects-jsonl requires a SQL evaluation or a scored report");
            let out = output_destination(path)?;
            for other in [&from_report_json, &out_json, &out_md, &load_bank_json, &save_bank_json,
                &canary_bank_json, &save_subagent_twin_json, &failures_jsonl, &progress_file, &trace_jsonl, &cartridge]
            .into_iter().flatten() {
                ensure!(!files_overlap(&out, &output_destination(other)?), "overlapping --spec-defects-jsonl destination");
            }
        }
        if let Some(twin) = &save_subagent_twin_json {
            ensure!(matches!(act_filter, Some(NurseryActFilter::ThreeAct | NurseryActFilter::Development | NurseryActFilter::Controls | NurseryActFilter::Transfer)) && only_episode.is_none()
                && !build_calibration_bank && oracle_capture_out.is_none(),
                "--save-subagent-twin-json requires a full standard, development, controls or transfer portfolio");
            let human = save_bank_json.as_ref().ok_or_else(|| anyhow::anyhow!("--save-subagent-twin-json requires --save-bank-json"))?;
            ensure!(parsed_channel == InteractionChannel::HumanColleague && app_filter == NurseryAppFilter::Sql,
                "--save-subagent-twin-json requires --channel colleague and --app sql");
            ensure!(canary_bank_json.is_none(), "--canary-bank-json conflicts with --save-subagent-twin-json");
            let twin_dest = output_destination(twin)?;
            let human_dest = output_destination(human)?;
            ensure!(
                !files_overlap(&twin_dest, &human_dest),
                "--save-subagent-twin-json conflicts with --save-bank-json: overlapping destinations"
            );
            for (flag, path) in [("--out-json", &out_json), ("--out-md", &out_md), ("--failures-jsonl", &failures_jsonl),
                ("--trace-jsonl", &trace_jsonl), ("--cartridge", &cartridge)] {
                if let Some(path) = path {
                    let dest = output_destination(path)?;
                    ensure!(!files_overlap(&dest, &twin_dest) && !files_overlap(&dest, &human_dest), "{flag} conflicts with a twinned bank destination");
                }
            }
        }
        if !difficulty_tier.is_empty() {
            ensure!(app_filter == NurseryAppFilter::Sql && !bank_only && !build_calibration_bank
                && playtest_dir.is_none() && oracle_capture_out.is_none() && from_report_json.is_none(),
                "--difficulty-tier requires a SQL evaluation sweep");
            ensure!(beam_width.is_none_or(|width| width == 0), "--beam-width would prune rooms selected by --difficulty-tier");
        }
        if let Some(path) = &progress_file {
            let destination = output_destination(path)?;
            let check_file = |other: &std::path::Path, flag: &str| -> Result<()> {
                ensure!(!files_overlap(&destination, &output_destination(other)?),
                    "--progress-file {} conflicts with {flag}", path.display());
                Ok(())
            };
            if let Some(dir) = &playtest_dir {
                ensure!(!output_destination(dir)?.starts_with(&destination),
                    "--progress-file {} conflicts with --playtest-dir", path.display());
                for file in crate::nursery_cmd::scenario_tree::playtest::SESSION_FILES {
                    check_file(&dir.join(file), &format!("--playtest-dir file {file}"))?;
                }
            }
            if let Some(capture) = &oracle_capture_out {
                let name = crate::nursery_cmd::activation_sidecar_name(capture)?;
                check_file(&capture.with_file_name(name), "--oracle-capture-out activation sidecar")?;
            }
            for (flag, other) in [
                ("--out-json", &out_json),
                ("--out-md", &out_md),
                ("--failures-jsonl", &failures_jsonl),
                ("--load-bank-json", &load_bank_json),
                ("--save-bank-json", &save_bank_json),
                ("--save-subagent-twin-json", &save_subagent_twin_json),
                ("--oracle-capture-out", &oracle_capture_out),
                ("--rebind-capture-from", &rebind_capture_from),
                ("--from-report-json", &from_report_json),
                ("--canary-bank-json", &canary_bank_json),
                ("--trace-jsonl", &trace_jsonl),
                ("--cartridge", &cartridge),
            ] {
                if let Some(other) = other {
                    check_file(other, flag)?;
                }
            }
        }

        if playtest_dir.is_none()
            && (playtest_mode.is_some() || playtest_payload.is_some() || playtest_copy_last_read)
        {
            bail!(
                "--playtest-mode, --playtest-payload, and --playtest-copy-last-read require --playtest-dir <DIR>"
            );
        }

        if let Some(path) = &human_reviews_json {
            ensure!(from_report_json.is_some() && load_bank_json.is_some(),
                "--human-reviews-json requires --from-report-json and --load-bank-json");
            let input = output_destination(path)?;
            for other in [&out_json, &out_md, &spec_defects_jsonl, &progress_file].into_iter().flatten() {
                ensure!(!files_overlap(&input, &output_destination(other)?),
                    "--human-reviews-json conflicts with a report output");
            }
        }
        if let Some(src_report_path) = from_report_json {
            if playtest_dir.is_some()
                || oracle_capture_out.is_some()
                || save_bank_json.is_some()
                || bank_only
                || build_calibration_bank
                || structural_only
            {
                bail!(
                    "conflicting nursery flags: --from-report-json cannot be combined with --playtest-dir, --oracle-capture-out, --save-bank-json, --bank-only, --build-calibration-bank, or --structural-only"
                );
            }
            return Ok(Self::RenderReport {
                dialect,
                progress_file,
                from_report_json: src_report_path,
                human_reviews_json,
                spec_defects_jsonl,
                load_bank_json, prompt_surface,
                out_json,
                out_md,
            });
        }

        if bank_only && save_bank_json.is_none() {
            bail!("--bank-only requires --save-bank-json <PATH>");
        }
        if bank_only && oracle_capture_out.is_some() {
            bail!("conflicting nursery flags: --bank-only cannot be combined with --oracle-capture-out");
        }
        if save_bank_json.is_some() && load_bank_json.is_some() {
            bail!("--save-bank-json and --load-bank-json cannot be used together");
        }
        if (build_calibration_bank || oracle_capture_out.is_some()) && explicit_act.is_some() {
            bail!("--build-calibration-bank and --oracle-capture-out require CalibrationTrain worlds; --act selects held-out evaluation worlds");
        }
        if build_calibration_bank && save_bank_json.is_none() && oracle_capture_out.is_none() {
            bail!(
                "--build-calibration-bank requires --save-bank-json <PATH> or --oracle-capture-out <PATH>"
            );
        }

        let parsed_scale_band = parse_nursery_scale_band(&scale_band)?;
        let synth_mode: NurserySynthMode = synth_user.parse()?;
        ensure!(oracle_capture_out.is_none() || load_bank_json.is_none()
            || matches!(synth_mode, NurserySynthMode::Deterministic | NurserySynthMode::Oracle),
            "capturing a loaded calibration bank requires offline replay of its stored prompts");
        if explicit_act == Some(NurseryActFilter::Transfer) {
            ensure!(save_bank_json.is_none() || only_episode.is_none(),
                "the external transfer bank contains all pinned cases; use --only-episode on evaluation without saving a slice");
            ensure!((matches!(synth_mode, NurserySynthMode::Oracle | NurserySynthMode::Deterministic) || (synth_mode == NurserySynthMode::Luna && bank_only))
                && surface.is_none_or(|s| s == crate::nursery_cmd::ScenarioPromptSurface::default()),
                "external transfer uses fixed authored English prompts and plain flavor");
        }
        let effective_self_check = self_check || synth_mode == NurserySynthMode::Oracle;
        ensure!(!effective_self_check || (decode_preset == crate::nursery_cmd::NurseryDecodePreset::Release && thinking_budget_policy.is_none()),
            "thinking budget and decode options require model-generated turns");

        if record_calibration_rollout || !rollout_reports.is_empty() {
            ensure!(
                app_filter == NurseryAppFilter::Sql && explicit_act.is_none() && load_bank_json.is_some()
                    && !build_calibration_bank && !bank_only && playtest_dir.is_none() && from_report_json.is_none()
                    && surface.is_none() && synth_mode == NurserySynthMode::Deterministic,
                "calibration rollout requires the stored CalibrationTrain SQL bank and an unmodified prompt surface"
            );
        }
        if record_calibration_rollout {
            ensure!(!effective_self_check && oracle_capture_out.is_none() && out_json.is_some(),
                "--record-calibration-rollout requires a live worker and --out-json");
            let bank = output_destination(load_bank_json.as_deref().context("missing rollout bank")?)?;
            for output in [&out_json, &out_md, &failures_jsonl, &spec_defects_jsonl, &trace_jsonl, &progress_file]
                .into_iter().flatten() {
                ensure!(!files_overlap(&bank, &output_destination(output)?), "calibration report output conflicts with its source bank");
            }
        }
        for report in &rollout_reports {
            ensure!(!effective_self_check, "--rollout-report requires a live worker");
            let capture = oracle_capture_out.as_ref().context("--rollout-report requires --oracle-capture-out")?;
            let sidecar = capture.with_file_name(crate::nursery_cmd::activation_sidecar_name(capture)?);
            let source = output_destination(report)?;
            for output in [Some(capture), Some(&sidecar), out_json.as_ref(), progress_file.as_ref()].into_iter().flatten() {
                ensure!(!files_overlap(&source, &output_destination(output)?), "--rollout-report conflicts with an output");
            }
        }

        if let Some(pt_dir) = playtest_dir {
            if oracle_capture_out.is_some()
                || save_bank_json.is_some()
                || bank_only
                || build_calibration_bank
                || out_md.is_some()
            {
                bail!(
                    "conflicting nursery flags: --playtest-dir cannot be combined with --oracle-capture-out, --save-bank-json, --bank-only, --build-calibration-bank, or --out-md"
                );
            }
            let pt_cmd = match (playtest_mode, playtest_payload) {
                (Some(mode), Some(payload)) => PlaytestCommand::Step {
                    dir: pt_dir,
                    load_bank_json, prompt_surface,
                    channel: parsed_channel,
                    mode,
                    payload,
                    copy_last_read: playtest_copy_last_read,
                    self_check: effective_self_check,
                },
                (Some(_), None) => {
                    bail!("--playtest-mode requires --playtest-payload <TEXT>");
                }
                (None, Some(_)) => {
                    bail!("--playtest-payload requires --playtest-mode <MODE>");
                }
                (None, None) => PlaytestCommand::Init {
                    dir: pt_dir,
                    load_bank_json, prompt_surface,
                    channel: parsed_channel,
                    act_filter,
                    seed: seed.unwrap_or(DEFAULT_NURSERY_TREE_SEED),
                    only_episode,
                    only_node,
                    blind_schema,
                    self_check: effective_self_check,
                    synth_mode,
                    openai_model,
                    luna_concurrency: luna_concurrency.max(1),
                },
            };
            return Ok(Self::Playtest {
                command: pt_cmd,
                progress_file,
            });
        }

        let eff_branch_factor = branch_factor.unwrap_or(3).clamp(1, 4);
        let eff_max_depth = user_turns
            .unwrap_or(if followup_waves > 0 {
                1 + followup_waves
            } else {
                DEFAULT_NURSERY_TREE_DEPTH
            })
            .clamp(1, 7);

        let normalized_model = normalize_model_identifier(&model);

        if let Some(source_capture) = rebind_capture_from {
            ensure!(
                app_filter == NurseryAppFilter::Sql,
                "--rebind-capture-from requires --app sql"
            );
            ensure!(
                cartridge.is_none() && trace_jsonl.is_none() && !record_calibration_rollout,
                "--rebind-capture-from runs offline without worker cartridge or trace flags"
            );
            let capture_out_path = oracle_capture_out
                .context("--rebind-capture-from requires --oracle-capture-out")?;
            let out_sidecar = capture_out_path
                .with_file_name(crate::nursery_cmd::activation_sidecar_name(&capture_out_path)?);
            let src_sidecar = source_capture
                .with_file_name(crate::nursery_cmd::activation_sidecar_name(&source_capture)?);
            let inputs = [
                Some(source_capture.as_path()),
                Some(src_sidecar.as_path()).filter(|p| p.exists()),
                precommitment_files.as_deref(),
                receiver_rails.as_deref(),
                Some(Path::new(&model)).filter(|p| p.exists()),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
            let outputs = [
                ("--oracle-capture-out", Some(capture_out_path.as_path())),
                (
                    "--oracle-capture-out activation sidecar",
                    Some(out_sidecar.as_path()),
                ),
                ("--out-json", out_json.as_deref()),
                ("--progress-file", progress_file.as_deref()),
            ]
            .into_iter()
            .filter_map(|(flag, path)| path.map(|p| (flag, p)))
            .collect::<Vec<_>>();
            verify_shrink_paths(&inputs, &outputs)?;
            return Ok(Self::RebindOracleCapture {
                progress_file,
                source_capture,
                oracle_capture_out: capture_out_path,
                precommitment_files,
                receiver_rails,
                model: normalized_model,
                model_family,
                target_layer,
                out_json,
            });
        }

        let launch_options = WorkerLaunchOptions {
            model_family,
            allow_cartridge_model_mismatch,
            trace_jsonl,
        };
        let cartridge_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref());

        if let Some(capture_out_path) = oracle_capture_out {
            return Ok(Self::HarvestOracleCapture {
                progress_file,
                oracle_capture_out: capture_out_path,
                calibration_thinking_tokens,
                rollout_reports,
                stance_probe,
                precommitment_files,
                receiver_rails,
                shrink_failures,
                save_bank_json,
                load_bank_json, prompt_surface,
                channel: parsed_channel,
                scale_band: parsed_scale_band,
                episodes: episodes.max(1),
                seed,
                blind_schema,
                entity_names: resolved_entity_names,
                synth_mode,
                openai_model,
                luna_concurrency: luna_concurrency.max(1),
                model: normalized_model,
                cartridge: cartridge_spec,
                worker_endpoint,
                launch_options,
                target_layer,
                jobs: jobs.map(std::num::NonZeroUsize::get),
                worker_sharing,
                max_batch_size: max_batch_size.map(std::num::NonZeroUsize::get),
                out_json,
            });
        }

        if bank_only || (build_calibration_bank && save_bank_json.is_some()) {
            let Some(save_path) = save_bank_json else {
                bail!("--bank-only requires --save-bank-json <PATH>");
            };
            if !build_calibration_bank {
                ensure!(
                    app_filter != NurseryAppFilter::RustAstHylo,
                    "--save-bank-json applies to procedural SQL scenario trees (--app sql)"
                );
            }
            return Ok(Self::BuildBankOnly {
                dialect: dialect.unwrap_or_default(),
                progress_file,
                save_bank_json: save_path,
                save_subagent_twin_json,
                surface, save_surface_twin_json,
                build_calibration_bank,
                channel: parsed_channel,
                act_filter,
                scale_band: parsed_scale_band,
                episodes: episodes.max(1),
                only_episode,
                seed,
                branch_factor: eff_branch_factor,
                max_depth: eff_max_depth,
                max_nodes: max_nodes.max(1),
                blind_schema,
                entity_names: resolved_entity_names,
                synth_mode,
                openai_model,
                luna_concurrency: luna_concurrency.max(1),
                canary_bank_json,
                canary_trees,
                canary_offset,
                out_json,
            });
        }

        ensure!(
            !worker_endpoint.is_http()
                || effective_self_check
                || matches!(
                    app_filter,
                    NurseryAppFilter::Sql | NurseryAppFilter::RustAstHylo | NurseryAppFilter::All
                ),
            "--worker-url requires --app sql, --app rust-ast, or --app all for live nursery evaluation"
        );
        if parsed_channel.is_subagent() && app_filter == NurseryAppFilter::RustAstHylo {
            bail!("--channel subagent applies to procedural SQL scenario trees (--app sql)");
        }
        if save_bank_json.is_some() && app_filter == NurseryAppFilter::RustAstHylo {
            bail!("--save-bank-json applies to procedural SQL scenario trees (--app sql)");
        }

        if structural_only && app_filter != NurseryAppFilter::Sql {
            bail!("--structural-only applies strictly to procedural SQL scenario trees (--app sql)");
        }

        Ok(Self::EvalSweep {
            dialect: dialect.unwrap_or_default(),
            record_calibration_rollout,
            canary_gate_mode,
            save_subagent_twin_json,
            surface, save_surface_twin_json,
            difficulty_tiers: difficulty_tier,
            progress_file,
            app_filter,
            channel: parsed_channel,
            act_filter,
            scale_band: parsed_scale_band,
            save_bank_json,
            load_bank_json, prompt_surface,
            canary_bank_json,
            canary_trees,
            canary_offset,
            episodes: episodes.max(1),
            only_episode,
            only_node,
            seed,
            branch_factor: eff_branch_factor,
            max_depth: eff_max_depth,
            beam_width: beam_width.filter(|&k| k > 0),
            max_nodes: max_nodes.max(1),
            max_turns: max_turns.max(1),
            decode_preset,
            thinking_budget_policy,
            followup_waves,
            jobs: jobs.map(std::num::NonZeroUsize::get),
            worker_sharing,
            max_batch_size: max_batch_size.map(std::num::NonZeroUsize::get),
            effective_self_check,
            structural_only,
            blind_schema,
            entity_names: resolved_entity_names,
            synth_mode,
            openai_model,
            luna_concurrency: luna_concurrency.max(1),
            coroner,
            diagnose_failures,
            model: normalized_model,
            cartridge: cartridge_spec,
            worker_endpoint,
            launch_options: Box::new(launch_options),
            failures_jsonl,
            spec_defects_jsonl,
            out_json,
            out_md,
            rust_isolation: if rust_sandbox_docker {
                portia_worlds_extra::rust_ast::RustVerifyIsolation::DockerSandboxedExec
            } else {
                portia_worlds_extra::rust_ast::RustVerifyIsolation::CompileOnlyMetadata
            },
        })
    }
}
