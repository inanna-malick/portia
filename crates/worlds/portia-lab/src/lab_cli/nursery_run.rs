use super::*;
use anyhow::Context;
use crate::nursery_cmd::scenario_tree::bank_io::BankSchemaRequest;
use crate::nursery_cmd::scenario_tree::twinned_bank::{finish_eval_bank, project_loaded_surface};
use crate::nursery_cmd::ScenarioPromptSurface;
use std::io::Write;

fn write_bytes_atomic_persist(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            std::fs::create_dir_all(dir)?;
            dir
        }
        _ => std::path::Path::new("."),
    };
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("creating temporary file in {}", parent.display()))?;
    tmp.write_all(bytes)
        .with_context(|| format!("writing temporary file for {}", path.display()))?;
    tmp.flush()
        .with_context(|| format!("flushing temporary file for {}", path.display()))?;
    tmp.persist(path).map_err(|err| err.error).with_context(|| {
        format!("persisting atomic output {}", path.display())
    })?;
    Ok(())
}

fn mode_progress_file(mode: &NurseryCommandMode) -> Option<PathBuf> {
    match mode {
        NurseryCommandMode::DiagnoseFailures { config, .. }
        | NurseryCommandMode::ShrinkFailures { config, .. } => config.progress_file.clone(),
        NurseryCommandMode::RenderReport { progress_file, .. }
        | NurseryCommandMode::BuildBankOnly { progress_file, .. }
        | NurseryCommandMode::HarvestOracleCapture { progress_file, .. }
        | NurseryCommandMode::RebindOracleCapture { progress_file, .. }
        | NurseryCommandMode::Playtest { progress_file, .. }
        | NurseryCommandMode::EvalSweep { progress_file, .. } => progress_file.clone(),
    }
}

struct ProgressFileGuard {
    path: Option<PathBuf>,
}

impl ProgressFileGuard {
    fn arm(path: Option<PathBuf>) -> Self {
        Self { path }
    }

    fn persist_failure(path: &std::path::Path, message: &str) {
        let mut obj = std::fs::read(path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
            .and_then(|val| val.as_object().cloned())
            .unwrap_or_default();
        obj.insert("status".to_string(), serde_json::Value::String("failed".to_string()));
        obj.insert("error".to_string(), serde_json::Value::String(message.to_string()));
        let _ = crate::write_json_atomic_persist(path, &serde_json::Value::Object(obj));
    }

    fn record_error(&mut self, err: &anyhow::Error) {
        if let Some(path) = self.path.take() {
            Self::persist_failure(&path, &format!("{err:#}"));
        }
    }

    fn complete(mut self) -> Result<()> {
        if let Some(path) = self.path.take() {
            crate::write_json_atomic_persist(&path, &serde_json::json!({"status": "completed"}))?;
        }
        Ok(())
    }
}

impl Drop for ProgressFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            Self::persist_failure(&path, "nursery command aborted before completion");
        }
    }
}

#[derive(serde::Deserialize)]
struct ShrinkSourceHeader {
    #[serde(default)]
    schema_version: crate::nursery_cmd::scenario_tree::ReportSchemaVersion,
    #[serde(default)]
    dialect: NurseryDialect,
    #[serde(default)]
    entity_names: portia_nursery::procedural_sql::EntityNameStyle,
    #[serde(default)]
    prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
}

fn prepare_eval_arms(
    source: NurseryScenarioBankJson,
    surface: Option<ScenarioPromptSurface>, primary: Option<(&std::path::Path, NurseryDialect)>, ipc: Option<&std::path::Path>, surface_twin: Option<&std::path::Path>,
    rewriter: Option<&SharedRewriteTransport>, concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let ipc = ipc.map(|path| -> Result<_> {
        let trees = source.trees.iter().map(|tree| tree.project_subagent_twin()).collect::<Result<Vec<_>>>()?;
        Ok((trees, path))
    }).transpose()?;
    finish_eval_bank(source, surface, primary, ipc, surface_twin, rewriter, concurrency)
}

fn emit_saved_bank_receipt(
    bank: &NurseryScenarioBankJson,
    save_path: &std::path::Path,
    dialect: NurseryDialect,
    twin_path: Option<&std::path::Path>,
    surface_path: Option<&std::path::Path>,
    out_json: Option<&std::path::Path>,
) -> Result<()> {
    let total_nodes: usize = bank.trees.iter().map(|t| t.nodes.len()).sum();
    let mut summary = serde_json::json!({
        "status": "NURSERY_BANK_SAVED",
        "schema_version": bank.schema_version,
        "partition": bank.partition,
        "channel": bank.channel.cli_slug(),
        "seed": bank.seed,
        "rewriter_model": bank.rewriter_model,
        "trees": bank.trees.len(),
        "total_nodes": total_nodes,
        "output_path": save_path,
    });
    if let Some(path) = twin_path {
        summary["subagent_twin_path"] = serde_json::json!(path);
    }
    if let Some(path) = surface_path { summary["surface_twin_path"] = serde_json::json!(path); }
    let (identity, realization) = bank.execution_identity(dialect)?;
    summary["bank_content_sha256"] = serde_json::json!(identity.bank_content_sha256);
    summary["dialect"] = serde_json::json!(dialect);
    summary["realization_sha256"] = serde_json::json!(realization);
    summary["surface"] = serde_json::json!(bank.surface);
    let json_txt = serde_json::to_string_pretty(&summary)?;
    if let Some(path) = out_json {
        crate::write_json_atomic_persist(path, &summary)?;
    }
    println!("{json_txt}");
    Ok(())
}

fn load_verified_channel_bank(
    load_bank_json: Option<&std::path::Path>,
    expected_channel: InteractionChannel,
    surface: Option<crate::nursery_cmd::StoredPromptSurface>,
) -> Result<Option<NurseryScenarioBankJson>> {
    match load_bank_json {
        Some(load_path) => {
            let mut bank = load_scenario_bank_json(load_path)?;
            bank.select_prompt_surface(surface)?;
            ensure!(
                bank.channel == expected_channel,
                "--load-bank-json {:?} has channel `{}`, which does not match `--channel {}`",
                load_path,
                bank.channel.cli_slug(),
                expected_channel.cli_slug()
            );
            Ok(Some(bank))
        }
        None => Ok(None),
    }
}

pub fn execute_nursery_command_mode(mode: NurseryCommandMode) -> Result<()> {
    let mut progress_guard = ProgressFileGuard::arm(mode_progress_file(&mode));
    let run_res: Result<()> = (|| {
    let _progress_file = match mode {
        NurseryCommandMode::DiagnoseFailures {
            mut config,
            report_path,
            source_bank_path,
            out_diagnosis_path,
            out_json,
            dialect_override,
            entity_names_override,
            prompt_surface,
        } => {
            let header: ShrinkSourceHeader = (|| -> Result<_> {
                let file = std::fs::File::open(&report_path)?;
                Ok(serde_json::from_reader(std::io::BufReader::new(file))?)
            })()
            .with_context(|| format!("reading diagnosis source report {}", report_path.display()))?;
            use crate::nursery_cmd::scenario_tree::ReportSchemaVersion;
            ensure!(
                header.schema_version == ReportSchemaVersion::V3,
                "--diagnose-failures-from requires a v3 SQL report"
            );
            ensure!(
                dialect_override.is_none_or(|requested| requested == header.dialect),
                "requested SQL dialect differs from the recorded {} report",
                header.dialect
            );
            ensure!(
                entity_names_override.is_none_or(|requested| requested == header.entity_names),
                "requested entity names {:?} differ from recorded report {:?}",
                entity_names_override,
                header.entity_names
            );
            ensure!(
                prompt_surface.is_none() || prompt_surface == header.prompt_surface,
                "requested prompt surface differs from recorded report"
            );
            config.dialect = header.dialect;
            if entity_names_override.is_none() {
                config.entity_names = header.entity_names;
            }
            if let Some(bank_path) = source_bank_path {
                config.loaded_bank = load_verified_channel_bank(
                    Some(&bank_path),
                    config.channel,
                    header.prompt_surface,
                )?;
                config.load_bank_path = Some(bank_path);
            }
            let report = crate::nursery_cmd::diagnose_failures_from_report(
                &config,
                &report_path,
                out_diagnosis_path.as_deref(),
            )?;
            let json_txt = serde_json::to_string_pretty(&report)?;
            if let Some(path) = out_json.as_deref() {
                crate::write_json_atomic_persist(path, &report)?;
            }
            println!("{json_txt}");
            None
        }
        NurseryCommandMode::ShrinkFailures {
            mut config,
            report_path,
            source_bank_path,
            out_bank_path,
            out_report_path,
            out_json,
            dialect_override,
            prompt_surface,
            row_policy,
            max_evals,
        } => {
            let header: ShrinkSourceHeader = (|| -> Result<_> {
                let file = std::fs::File::open(&report_path)?;
                Ok(serde_json::from_reader(std::io::BufReader::new(file))?)
            })().with_context(|| format!("reading shrink source report {}", report_path.display()))?;
            use crate::nursery_cmd::scenario_tree::ReportSchemaVersion;
            ensure!(header.schema_version == ReportSchemaVersion::V3,
                "--shrink-failures-from requires a v3 SQL report");
            ensure!(dialect_override.is_none_or(|requested| requested == header.dialect),
                "requested SQL dialect differs from the recorded {} report", header.dialect);
            ensure!(prompt_surface.is_none() || prompt_surface == header.prompt_surface,
                "requested prompt surface differs from recorded report");
            config.dialect = header.dialect;
            config.loaded_bank = load_verified_channel_bank(Some(&source_bank_path), config.channel, header.prompt_surface)?;
            config.load_bank_path = Some(source_bank_path);

            // The runner protects its own destinations. Check the CLI-only receipt too,
            // before the runner can publish a bank, report, or trace.
            if let Some(path) = out_json.as_deref() {
                if let Some(cartridge_path) = portia_runtime::find_worker_cartridge_path(
                    &config.model,
                    &config.cartridge,
                    &config.launch_options,
                )? {
                    verify_shrink_paths(&[&cartridge_path], &[("--out-json", path)])?;
                }
            }
            let report = crate::nursery_cmd::shrink_failures(
                &config, &report_path, &out_bank_path, out_report_path.as_deref(), row_policy, max_evals.get(),
            )?;
            let summary = serde_json::json!({
                "status": "NURSERY_SHRINK_COMPLETED",
                "source_report_sha256": report.source_report_sha256,
                "source_bank_sha256": report.source_bank_sha256,
                "issued_bank_sha256": report.issued_bank_sha256,
                "out_bank_sha256": report.out_bank_sha256,
                "prompt_surface": report.prompt_surface,
                "source_max_turns": report.source_max_turns,
                "max_turns": report.max_turns,
                "target_count": report.outcomes.len(),
                "out_bank_path": report.out_bank_sha256.as_ref().map(|_| &out_bank_path),
                "out_shrink_report_path": out_report_path,
            });
            if let Some(path) = out_json {
                write_json_atomic_persist(&path, &summary)?;
            }
            println!("{}", serde_json::to_string_pretty(&summary)?);
            None
        }
        NurseryCommandMode::RenderReport {
            dialect,
            progress_file,
            from_report_json,
            human_reviews_json,
            spec_defects_jsonl,
            load_bank_json, prompt_surface,
            out_json,
            out_md,
        } => {
            ensure!(human_reviews_json.is_none() || load_bank_json.is_some(),
                "--human-reviews-json requires a bank-bound replay");
            let raw = std::fs::read_to_string(&from_report_json)?;
            use crate::nursery_cmd::scenario_tree::{
                render_archived_appendix, ReportSchemaVersion,
            };
            #[derive(serde::Deserialize)]
            struct ReportHeader {
                #[serde(default)]
                schema_version: ReportSchemaVersion,
                #[serde(default)]
                dialect: NurseryDialect,
            }
            let header: ReportHeader = serde_json::from_str(&raw)?;
            ensure!(dialect.is_none_or(|requested| requested == header.dialect),
                "requested SQL dialect differs from the recorded {} report", header.dialect);
            let (json, md) = match header.schema_version {
                ReportSchemaVersion::V2 => {
                    ensure!(header.dialect == NurseryDialect::Sqlite, "archived v2 reports only support SQLite");
                    anyhow::ensure!(spec_defects_jsonl.is_none(), "archived v2 report has no spec review evidence");
                    anyhow::ensure!(
                        load_bank_json.is_none(),
                        "archived v2 reports are read-only and cannot be regraded with a v3 bank"
                    );
                    let md = render_archived_appendix(&raw)?;
                    (raw, md)
                }
                ReportSchemaVersion::V3 => {
                    let mut report: crate::nursery_cmd::ProceduralTreeSweepReport =
                        serde_json::from_str(&raw)?;
                    if let Some(ref load_path) = load_bank_json {
                        let mut bank = load_scenario_bank_json(load_path)?;
                        ensure!(prompt_surface.is_none() || prompt_surface == report.prompt_surface, "requested prompt surface differs from recorded report");
                        bank.select_prompt_surface(report.prompt_surface)?;
                        report = crate::nursery_cmd::scenario_tree::regrade_report(
                            report, &bank, human_reviews_json.as_deref(),
                        )?;
                    }
                    if let Some(path) = &spec_defects_jsonl {
                        report.write_spec_defects_jsonl(path)?;
                    }
                    let json = if load_bank_json.is_some() { report.to_json_pretty()? } else { raw };
                    (json, report.render_markdown_appendix())
                }
            };
            if let Some(ref json_path) = out_json {
                write_bytes_atomic_persist(json_path, json.as_bytes())?;
            }
            if let Some(ref md_path) = out_md {
                write_bytes_atomic_persist(md_path, md.as_bytes())?;
            } else if out_json.is_none() {
                print!("{md}");
            }
            progress_file
        }
        NurseryCommandMode::BuildBankOnly {
            dialect,
            save_subagent_twin_json,
            surface, save_surface_twin_json,
            progress_file,
            save_bank_json,
            build_calibration_bank,
            channel,
            act_filter,
            scale_band,
            episodes,
            only_episode,
            seed,
            branch_factor,
            max_depth,
            max_nodes,
            blind_schema,
            entity_names,
            synth_mode,
            openai_model,
            luna_concurrency,
            canary_bank_json,
            canary_trees,
            canary_offset,
            out_json,
        } => {
            let rewriter =
                SharedRewriteTransport::from_synth_mode(synth_mode, openai_model.as_deref())?;
            let bank = if build_calibration_bank {
                build_calibration_scenario_bank_for_channel(
                    channel,
                    scale_band,
                    episodes,
                    seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED),
                    rewriter.as_ref(),
                    luna_concurrency,
                    blind_schema,
                    entity_names,
                )?
            } else {
                let loaded_canary_bank = match canary_bank_json.as_deref() {
                    Some(c_path) => {
                        let cb = load_scenario_bank_json(c_path)?;
                        ensure!(
                            cb.channel == channel,
                            "--canary-bank-json {:?} has channel `{}`, which does not match `--channel {}`",
                            c_path,
                            cb.channel.cli_slug(),
                            channel.cli_slug()
                        );
                        Some(cb)
                    }
                    None => None,
                };
                let canary_slice = loaded_canary_bank.as_ref().map(|cb| CanaryBankSliceSpec {
                    canary_bank: cb,
                    canary_trees,
                    canary_offset,
                });
                build_eval_scenario_bank_for_channel(
                    channel,
                    act_filter,
                    scale_band,
                    episodes,
                    only_episode,
                    seed.unwrap_or(DEFAULT_NURSERY_TREE_SEED),
                    branch_factor,
                    max_depth,
                    max_nodes,
                    blind_schema,
                    None,
                    luna_concurrency,
                    canary_slice,
                    entity_names,
                )?
            };
            let bank = if build_calibration_bank {
                save_verified_scenario_bank_json(&bank, &save_bank_json)?;
                bank
            } else {
                prepare_eval_arms(bank, surface, Some((&save_bank_json, dialect)), save_subagent_twin_json.as_deref(),
                    save_surface_twin_json.as_deref(), rewriter.as_ref(), luna_concurrency)?
            };
            emit_saved_bank_receipt(&bank, &save_bank_json, dialect, save_subagent_twin_json.as_deref(), save_surface_twin_json.as_deref(), out_json.as_deref())?;
            progress_file
        }
        NurseryCommandMode::HarvestOracleCapture {
            progress_file,
            oracle_capture_out,
            calibration_thinking_tokens,
            rollout_reports,
            stance_probe,
                precommitment_files,
            receiver_rails,
            shrink_failures,
            save_bank_json,
            load_bank_json, prompt_surface,
            channel,
            scale_band,
            episodes,
            seed,
            blind_schema,
            entity_names,
            synth_mode,
            openai_model,
            luna_concurrency,
            model,
            cartridge,
            worker_endpoint,
            launch_options,
            target_layer,
            jobs,
            worker_sharing,
            max_batch_size,
            out_json,
        } => {
            let rewriter =
                SharedRewriteTransport::from_synth_mode(synth_mode, openai_model.as_deref())?;
            let loaded_bank = load_verified_channel_bank(load_bank_json.as_deref(), channel, prompt_surface)?;
            let mut prebuilt_cal_bank: Option<NurseryScenarioBankJson> = None;
            if let Some(ref save_path) = save_bank_json {
                let cal_seed = seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED);
                let bank = build_calibration_scenario_bank_for_channel(
                    channel,
                    scale_band,
                    episodes,
                    cal_seed,
                    rewriter.as_ref(),
                    luna_concurrency,
                    blind_schema,
                    entity_names,
                )?;
                save_verified_scenario_bank_json(&bank, save_path)?;
                prebuilt_cal_bank = Some(bank);
            }

            let reference_bank_sha256 = loaded_bank.as_ref().or(prebuilt_cal_bank.as_ref())
                .map(|bank| bank.content_identity().map(|id| id.bank_content_sha256)).transpose()?;
            let rollout_reports = rollout_reports.into_iter().map(|path| {
                let bank_sha = reference_bank_sha256.as_ref().context("--rollout-report needs its verified calibration bank")?;
                Ok((path, bank_sha.clone()))
            }).collect::<Result<Vec<_>>>()?;
            let (bank_trees, harvest_seed, harvest_episodes, harvest_rewriter) = if let Some(bank) =
                prebuilt_cal_bank
            {
                let len = bank.trees.len();
                (Some(bank.trees), bank.seed, len, None)
            } else if let Some(bank) = loaded_bank {
                ensure!(
                        bank.partition == WorldPartition::CalibrationTrain,
                        "--oracle-capture-out requires a CalibrationTrain bank in --load-bank-json (got {:?})",
                        bank.partition
                    );
                let len = bank.trees.len();
                (
                    Some(
                        bank.trees
                            .iter()
                            .cloned()
                            .map(|tree| {
                                bank.prepare_tree(
                                    tree,
                                    None,
                                    BankSchemaRequest::for_bound_tree(blind_schema),
                                    rewriter.as_ref(),
                                    luna_concurrency,
                                    load_bank_json.as_deref(),
                                )
                                .map(|(tree, _)| tree)
                            })
                            .collect::<Result<Vec<_>>>()?,
                    ),
                    seed.unwrap_or(bank.seed),
                    len,
                    None,
                )
            } else {
                (
                    None,
                    seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED),
                    episodes,
                    rewriter,
                )
            };

            let harvest_cfg = OracleCaptureHarvestConfig {
                max_thinking_tokens: calibration_thinking_tokens,
                rollout_reports,
                reference_bank_sha256,
                stance_probe,
                precommitment_files,
                receiver_rails,
                shrink_failures,
                model_family: resolve_model_family(&model, launch_options.model_family.as_deref())
                    .ok()
                    .flatten()
                    .map(String::from)
                    .unwrap_or_else(|| model.clone()),
                cartridge: cartridge.clone(),
                worker_endpoint,
                checkpoint_dir: std::path::Path::new(&model)
                    .is_dir()
                    .then(|| PathBuf::from(&model)),
                episodes: harvest_episodes,
                channel,
                seed: harvest_seed,
                scale_band,
                blind_schema,
                entity_names,
                load_bank_trees: bank_trees,
                target_layer,
                jobs,
                worker_sharing,
                max_batch_size,
                rewriter: harvest_rewriter,
                luna_concurrency,
                ..OracleCaptureHarvestConfig::default()
            };
            let receipt = run_oracle_capture_harvest_configured(
                &model,
                &cartridge,
                &launch_options,
                &harvest_cfg,
                &oracle_capture_out,
            )?;
            let json_txt = serde_json::to_string_pretty(&receipt)?;
            if let Some(ref path) = out_json {
                crate::write_json_atomic_persist(path, &receipt)?;
            }
            println!("{json_txt}");
            progress_file
        }
        NurseryCommandMode::RebindOracleCapture {
            progress_file,
            source_capture,
            oracle_capture_out,
            precommitment_files,
            receiver_rails,
            model,
            model_family,
            target_layer,
            out_json,
        } => {
            let rebind_cfg = crate::nursery_cmd::OracleCaptureRebindConfig {
                checkpoint_dir: std::path::Path::new(&model)
                    .is_dir()
                    .then(|| PathBuf::from(&model)),
                model,
                model_family,
                target_layer,
                receiver_rails,
                precommitment_files,
            };
            let receipt = crate::nursery_cmd::rebind_oracle_capture_bundle(
                &source_capture,
                &oracle_capture_out,
                &rebind_cfg,
            )?;
            let json_txt = serde_json::to_string_pretty(&receipt)?;
            if let Some(ref path) = out_json {
                crate::write_json_atomic_persist(path, &receipt)?;
            }
            println!("{json_txt}");
            progress_file
        }
        NurseryCommandMode::Playtest {
            command,
            progress_file,
        } => {
            let pt_out = match command {
                PlaytestCommand::Init {
                    dir,
                    load_bank_json, prompt_surface,
                    channel,
                    act_filter,
                    seed,
                    only_episode,
                    only_node,
                    blind_schema,
                    self_check,
                    synth_mode,
                    openai_model,
                    luna_concurrency,
                } => {
                    let rewriter = SharedRewriteTransport::from_synth_mode(
                        synth_mode,
                        openai_model.as_deref(),
                    )?;
                    let loaded_bank =
                        load_verified_channel_bank(load_bank_json.as_deref(), channel, prompt_surface)?;
                    init_playtest_session(
                        &dir,
                        PlaytestInitConfig {
                            loaded_bank: loaded_bank.as_ref(),
                            bank_path: load_bank_json.as_deref(),
                            channel,
                            act_filter,
                            seed,
                            only_episode,
                            only_node,
                            blind_schema,
                            self_check,
                            rewriter: rewriter.as_ref(),
                            luna_concurrency,
                        },
                    )?
                }
                PlaytestCommand::Step {
                    dir,
                    load_bank_json, prompt_surface,
                    channel,
                    mode,
                    payload,
                    copy_last_read,
                    self_check,
                } => {
                    let _ = load_verified_channel_bank(load_bank_json.as_deref(), channel, prompt_surface)?;
                    let input = if copy_last_read {
                        crate::nursery_cmd::PlaytestPayload::LastReadWithSummary(payload.as_str())
                    } else {
                        crate::nursery_cmd::PlaytestPayload::Literal(payload.as_str())
                    };
                    step_playtest_session_with_options(&dir, &mode, input, self_check)?
                }
            };
            println!("{pt_out}");
            progress_file
        }
        NurseryCommandMode::EvalSweep {
            dialect,
            record_calibration_rollout,
            canary_gate_mode,
            save_subagent_twin_json,
            surface, save_surface_twin_json,
            difficulty_tiers,
            progress_file,
            app_filter,
            channel,
            act_filter,
            scale_band,
            save_bank_json,
            load_bank_json, prompt_surface,
            canary_bank_json,
            canary_trees,
            canary_offset,
            episodes,
            only_episode,
            only_node,
            seed,
            branch_factor,
            max_depth,
            beam_width,
            max_nodes,
            max_turns,
            decode_preset,
            thinking_budget_policy,
            followup_waves,
            jobs,
            worker_sharing,
            max_batch_size,
            effective_self_check,
            structural_only,
            blind_schema,
            entity_names,
            synth_mode,
            openai_model,
            luna_concurrency,
            coroner,
            diagnose_failures,
            model,
            cartridge,
            worker_endpoint,
            launch_options,
            failures_jsonl,
            spec_defects_jsonl,
            out_json,
            out_md,
            rust_isolation,
        } => {
            let rewriter =
                SharedRewriteTransport::from_synth_mode(synth_mode, openai_model.as_deref())?;
            let loaded_bank = load_verified_channel_bank(load_bank_json.as_deref(), channel, prompt_surface)?;
            let eval_seed = seed
                .or_else(|| loaded_bank.as_ref().map(|b| b.seed))
                .unwrap_or(DEFAULT_NURSERY_TREE_SEED);

            let mut active_eval_bank = loaded_bank;
            let mut source_bank_sha256 = None;
            if let (Some(source), Some(surface)) = (&active_eval_bank, surface) {
                if let Some(issued) = project_loaded_surface(source, surface)? {
                    ensure!(prompt_surface.is_none(), "--prompt-surface selects stored prose and requires the stored language and flavor");
                    source_bank_sha256 = Some(source.content_identity()?.bank_content_sha256);
                    active_eval_bank = Some(issued);
                }
            }
            if save_bank_json.is_some() || (surface.is_some() && active_eval_bank.is_none()) {
                let loaded_canary_bank = match canary_bank_json.as_deref() {
                    Some(c_path) => {
                        let cb = load_scenario_bank_json(c_path)?;
                        ensure!(
                            cb.channel == channel,
                            "--canary-bank-json {:?} has channel `{}`, which does not match `--channel {}`",
                            c_path,
                            cb.channel.cli_slug(),
                            channel.cli_slug()
                        );
                        Some(cb)
                    }
                    None => None,
                };
                let canary_slice = loaded_canary_bank.as_ref().map(|cb| CanaryBankSliceSpec {
                    canary_bank: cb,
                    canary_trees,
                    canary_offset,
                });
                let bank = build_eval_scenario_bank_for_channel(
                    channel,
                    act_filter,
                    scale_band,
                    episodes,
                    if save_bank_json.is_none() && act_filter.is_some() { None } else { only_episode },
                    eval_seed,
                    branch_factor,
                    max_depth,
                    max_nodes,
                    blind_schema,
                    None,
                    luna_concurrency,
                    canary_slice,
                    entity_names,
                )?;
                active_eval_bank = Some(bank);
            }

            if (load_bank_json.is_none() && surface.is_some()) || save_bank_json.is_some() {
                let source = active_eval_bank.take().context("missing evaluation bank for requested surface")?;
                // A canary sweep authors live prose only when the scheduler releases its rooms.
                let bank_rewriter = rewriter.as_ref().filter(|_| matches!(canary_gate_mode, crate::nursery_cmd::CanaryGateMode::Disabled));
                active_eval_bank = Some(prepare_eval_arms(source, surface, save_bank_json.as_deref().map(|path| (path, dialect)),
                    save_subagent_twin_json.as_deref(), save_surface_twin_json.as_deref(),
                    bank_rewriter, luna_concurrency)?);
            }

            if let Some(ref bank) = active_eval_bank {
                ensure!(
                    bank.partition == if record_calibration_rollout { WorldPartition::CalibrationTrain } else { WorldPartition::HeldOutEval },
                    "--load-bank-json has partition {:?}; --record-calibration-rollout requires CalibrationTrain, ordinary evaluation requires HeldOutEval",
                    bank.partition
                );
            }

            let build_sql_tree_cfg = || ProceduralTreeRunConfig {
                dialect,
                record_calibration_rollout,
                canary_gate_mode,
                difficulty_tiers: difficulty_tiers.clone(),
                model: model.clone(),
                cartridge: cartridge.clone(),
                worker_endpoint: worker_endpoint.clone(),
                launch_options: launch_options.as_ref().clone(),
                seed: eval_seed,
                channel,
                scale_band,
                act_filter,
                loaded_bank: active_eval_bank.clone(),
                load_bank_path: load_bank_json.clone(),
                review_bank_sha256: None,
                episodes,
                only_episode,
                only_node,
                branch_factor,
                max_depth,
                beam_width,
                max_total_nodes: max_nodes,
                max_turns,
                decode_preset,
                decode_policy_override: None,
                thinking_budget_policy,
                jobs,
                worker_sharing,
                max_batch_size,
                self_check: effective_self_check,
                structural_only,
                blind_schema,
                entity_names,
                rewriter: rewriter.clone(),
                luna_concurrency,
                run_coroner: coroner,
                diagnose_failures,
                failures_jsonl: failures_jsonl.clone(),
                progress_file: progress_file.clone(),
            };

            let run_sql = || -> Result<crate::nursery_cmd::ProceduralTreeSweepReport> {
                use crate::nursery_cmd::canary_gate::CanaryGateMode;
                use crate::nursery_cmd::scenario_tree::run_procedural_nursery_tree_sweep_with_trace_preflight;
                use crate::worker_pool::worker_slot_trace_jsonl;
                use super::nursery_mode::check_canary_artifact_paths;

                let config = build_sql_tree_cfg();
                let mut rep = if canary_gate_mode == CanaryGateMode::Disabled
                    || launch_options.trace_jsonl.is_none()
                {
                    run_procedural_nursery_tree_sweep(&config)?
                } else {
                    run_procedural_nursery_tree_sweep_with_trace_preflight(
                        &config,
                        |jobs, cartridge_path| {
                            let traces: Vec<_> = (0..jobs)
                                .filter_map(|slot| {
                                    worker_slot_trace_jsonl(launch_options.trace_jsonl.as_deref(), slot, jobs)
                                })
                                .collect();
                            let mut outputs = vec![
                                ("--out-json", out_json.as_deref()),
                                ("--out-md", out_md.as_deref()),
                                ("--failures-jsonl", failures_jsonl.as_deref()),
                                ("--spec-defects-jsonl", spec_defects_jsonl.as_deref()),
                                ("--progress-file", progress_file.as_deref()),
                            ];
                            outputs.extend(traces.iter().map(|trace| ("--trace-jsonl", Some(trace.as_path()))));
                            check_canary_artifact_paths(
                                &outputs,
                                &[
                                    ("--load-bank-json", load_bank_json.as_deref()),
                                    ("--canary-bank-json", canary_bank_json.as_deref()),
                                    ("--cartridge", cartridge_path),
                                ],
                            )
                        },
                    )?
                };
                rep.source_bank_sha256 = source_bank_sha256.clone();
                if let Some(path) = &spec_defects_jsonl { rep.write_spec_defects_jsonl(path)?; }
                if let Some(ref md_path) = out_md {
                    write_bytes_atomic_persist(md_path, rep.render_markdown_appendix().as_bytes())?;
                }
                Ok(rep)
            };

            let mut canary_gate = None;
            let json_txt = match app_filter {
                NurseryAppFilter::Sql => {
                    let report = run_sql()?;
                    let json = report.to_json_pretty()?;
                    canary_gate = report.canary_gate;
                    json
                }
                NurseryAppFilter::RustAstHylo => {
                    let rust_cfg = RustAstSweepRunConfig {
                        episodes,
                        only_episode,
                        synth_mode,
                        self_check: effective_self_check,
                        openai_model,
                        max_turns,
                        decode_preset,
                        thinking_budget_policy,
                        followup_waves,
                        run_coroner: coroner,
                        isolation: rust_isolation,
                    };
                    let val = run_rust_ast_nursery_sweep_value(
                        &rust_cfg,
                        &model,
                        &cartridge,
                        &worker_endpoint,
                        &launch_options,
                    )?;
                    serde_json::to_string_pretty(&val)?
                }
                NurseryAppFilter::All => {
                    let sql_scenario_tree = run_sql()?;
                    let rust_cfg = RustAstSweepRunConfig {
                        episodes,
                        only_episode,
                        synth_mode,
                        self_check: effective_self_check,
                        openai_model,
                        max_turns,
                        decode_preset,
                        thinking_budget_policy,
                        followup_waves,
                        run_coroner: coroner,
                        isolation: rust_isolation,
                    };
                    let rust_ast_hylo = run_rust_ast_nursery_sweep_value(
                        &rust_cfg,
                        &model,
                        &cartridge,
                        &worker_endpoint,
                        &launch_options,
                    )?;
                    serde_json::to_string_pretty(&CombinedNurseryAllReport {
                        sql_scenario_tree,
                        rust_ast_hylo,
                    })?
                }
                NurseryAppFilter::Category => {
                    bail!("use `portia-lab wsm stream --run-dir <DIR>` for Category I/II per-epoch streaming evaluation");
                }
            };

            if let Some(ref path) = out_json {
                write_bytes_atomic_persist(path, json_txt.as_bytes())?;
            }
            println!("{json_txt}");
            if let Some(gate) = canary_gate.filter(|gate| !gate.passed) {
                bail!(
                    "canary gate failed: {}/{} rooms passed, {} forced thinking closes",
                    gate.passed_rooms,
                    gate.scored_rooms,
                    gate.forced_close_turns,
                );
            }
            progress_file
        }
    };
    Ok(())
    })();
    if let Err(err) = run_res {
        progress_guard.record_error(&err);
        return Err(err);
    }
    progress_guard.complete()?;
    Ok(())
}
