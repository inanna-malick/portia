//! Offline CPU re-binding (`portia-lab nursery --rebind-capture-from <PATH>`) for existing
//! SQL oracle capture bundles against an authenticated local checkpoint and current SQL recipe.

use super::{
    activation_sidecar_name, capture_scope_for_rows, checkpoint,
    harvester::{
        self, select_plan_steps, OnPolicyOracleHarvester, PlanStepFacts,
    },
    obligations::assemble_oracle_obligations,
    procedural, OracleCaptureBundleJson, OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus,
     DEFAULT_ORACLE_CAPTURE_SEED,
};
use anyhow::{bail, ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_arch::wire::deployment::InstalledSubstrate;
use portia_compiler::{
    cartridge_compile::{
        gpu_fit::{AcquisitionMount, PayloadCorrectionDuty, RolloutRowSource},
        CaptureStatus, CompileCartridgeInputSpec, CompilerWeightGeometrySpec,
    },
    find_latest_hf_snapshot,
    ir::{bind_and_verify_activation_sidecar, PlanTopologyWitness, SidecarBindingReceipt},
    lowering::CaptureBankSpan,
    model_identity::{compute_snapshot_compatibility_key, parse_recorded_model_family},
    write_f64_sidecar_views, CheckpointGeometryOptions, QwenCheckpointConfig, SidecarRows,
};
use portia_core::{Mode, ModelFamily, QwenTurnWireStyle, TokenId};
use portia_nursery::InteractionChannel;
use portia_runtime::{hash_local_file_sha256, CaptureBoundary, EpisodeSpanKind};
use portia_sql_recipes::{LoweredSqlCircuitPlan, SqlMeasurementDuty};
use portia_sql_types::EpistemicRuleTag;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufWriter, Write},
    path::{Component, Path, PathBuf},
};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OracleCaptureRebindConfig {
    pub model: String,
    pub model_family: Option<String>,
    pub checkpoint_dir: Option<PathBuf>,
    pub target_layer: Option<usize>,
    pub receiver_rails: Option<PathBuf>,
    pub precommitment_files: Option<PathBuf>,
}

fn normalized_destination(path: &Path) -> Result<PathBuf> {
    let mut dest = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::ParentDir => {
                dest.pop();
            }
            Component::CurDir => {}
            Component::RootDir | Component::Normal(_) | Component::Prefix(_) => {
                dest.push(component);
                match dest.canonicalize() {
                    Ok(real) => dest = real,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        match dest.symlink_metadata() {
                            Ok(meta) => ensure!(
                                !meta.is_symlink(),
                                "dangling destination symlink: {}",
                                dest.display()
                            ),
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

fn paths_alias(left: &Path, right: &Path) -> Result<bool> {
    let left_norm = normalized_destination(left)?;
    let right_norm = normalized_destination(right)?;
    if left_norm.starts_with(&right_norm) || right_norm.starts_with(&left_norm) {
        return Ok(true);
    }
    #[cfg(unix)]
    if let (Ok(lm), Ok(rm)) = (left.metadata(), right.metadata()) {
        use std::os::unix::fs::MetadataExt;
        if (lm.dev(), lm.ino()) == (rm.dev(), rm.ino()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn ensure_disjoint_outputs(inputs: &[(&str, &Path)], outputs: &[(&str, &Path)]) -> Result<()> {
    for (out_idx, &(out_label, out_path)) in outputs.iter().enumerate() {
        for &(in_label, in_path) in inputs {
            ensure!(
                !paths_alias(in_path, out_path)?,
                "{out_label} ({}) aliases rebind input {in_label} ({})",
                out_path.display(),
                in_path.display()
            );
        }
        for &(prior_label, prior_path) in &outputs[..out_idx] {
            ensure!(
                !paths_alias(prior_path, out_path)?,
                "{out_label} ({}) aliases {prior_label} ({})",
                out_path.display(),
                prior_path.display()
            );
        }
    }
    Ok(())
}

fn parent_or_dot(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn resolve_rebind_checkpoint_dir(
    config: &OracleCaptureRebindConfig,
    expected_canonical_family: &str,
) -> Result<PathBuf> {
    if let Some(ref explicit) = config.checkpoint_dir {
        ensure!(
            explicit.is_dir(),
            "explicit checkpoint directory {:?} does not exist",
            explicit
        );
        if let Some(ref explicit_family) = config.model_family {
            if let Some(parsed) = parse_recorded_model_family(Some(explicit_family))?
                .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)))
            {
                ensure!(
                    parsed.canonical_id() == expected_canonical_family,
                    "requested --model-family {} differs from recorded capture family {}",
                    parsed.canonical_id(),
                    expected_canonical_family
                );
            }
        }
        return Ok(explicit.clone());
    }
    let raw_model = config.model.trim();
    if !raw_model.is_empty() {
        let model_path = Path::new(raw_model);
        if model_path.is_dir() {
            if let Some(ref explicit_family) = config.model_family {
                if let Some(parsed) = parse_recorded_model_family(Some(explicit_family))?
                    .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)))
                {
                    ensure!(
                        parsed.canonical_id() == expected_canonical_family,
                        "requested --model-family {} differs from recorded capture family {}",
                        parsed.canonical_id(),
                        expected_canonical_family
                    );
                }
            }
            return Ok(model_path.to_path_buf());
        }
    }
    let explicit_family = config.model_family.as_deref().or_else(|| {
        (!raw_model.is_empty() && raw_model != "Qwen/Qwen3.5-0.8B-Base").then_some(raw_model)
    });
    if let Some(fam) = explicit_family {
        if let Some(parsed) = parse_recorded_model_family(Some(fam))?
            .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)))
        {
            ensure!(
                parsed.canonical_id() == expected_canonical_family,
                "requested model {} differs from recorded capture family {}",
                parsed.canonical_id(),
                expected_canonical_family
            );
        }
    }
    find_latest_hf_snapshot(expected_canonical_family)
        .or_else(|| (!raw_model.is_empty()).then(|| find_latest_hf_snapshot(raw_model)).flatten())
        .with_context(|| {
            format!(
                "unable to locate local `.safetensors` checkpoint directory for {expected_canonical_family:?} (pass `--model <CHECKPOINT_DIR>`)"
            )
        })
}

fn authenticate_rebind_tokenizer(
    source_capture: &Path,
    binding: &checkpoint::TokenizerBinding,
    checkpoint_dir: &Path,
) -> Result<(Option<PathBuf>, checkpoint::CaptureTokenizer)> {
    let rel_name = Path::new(binding.filename());
    ensure!(
        rel_name.file_name() == Some(rel_name.as_os_str())
            && rel_name.file_name() != source_capture.file_name(),
        "source capture tokenizer binding must name a sibling file"
    );
    ensure!(
        portia_core::provenance::is_valid_sha256_hex(binding.sha256()),
        "source capture has malformed effective_tokenizer_sha256"
    );
    let sibling_path = source_capture.with_file_name(rel_name);
    let (used_sibling, bytes, effective_sha256) = if sibling_path.is_file() {
        let raw = std::fs::read(&sibling_path)
            .with_context(|| format!("reading bound capture tokenizer {}", sibling_path.display()))?;
        let actual_sha = format!("{:x}", Sha256::digest(&raw));
        ensure!(
            actual_sha == binding.sha256(),
            "published effective tokenizer checksum mismatch at {}",
            sibling_path.display()
        );
        (Some(sibling_path), raw, actual_sha)
    } else if !sibling_path.exists() {
        // Portable `capture.json`-only mode: `compute_snapshot_compatibility_key(checkpoint_dir, ...)`
        // already authenticated `checkpoint_dir/tokenizer.json`, `tokenizer_config.json`, and any
        // standalone Jinja chat templates against `old_plan.topology()`. Python `backend_tokenizer.to_str()`
        // and Rust `read_checkpoint_tokenizer` may format JSON merges differently while encoding the
        // identical vocabulary (subsequently verified token-by-token by `operational_tape.verify`).
        let raw = safetensors_surgeon::read_checkpoint_tokenizer(checkpoint_dir).with_context(|| {
            format!(
                "reading fallback checkpoint tokenizer from {} while {} is absent",
                checkpoint_dir.display(),
                sibling_path.display()
            )
        })?;
        let actual_sha = format!("{:x}", Sha256::digest(&raw));
        (None, raw, actual_sha)
    } else {
        bail!(
            "bound capture tokenizer path {} is not a regular file",
            sibling_path.display()
        );
    };
    let harness = TokenizerHarness::from_hf_tokenizer_json_bytes(&bytes)?;
    Ok((
        used_sibling,
        checkpoint::CaptureTokenizer {
            bytes,
            sha256: effective_sha256,
            harness,
        },
    ))
}

fn infer_capture_channel(tape: &harvester::tape::OperationalTape) -> Result<InteractionChannel> {
    let mut channel: Option<InteractionChannel> = None;
    for span in &tape.spans {
        if let EpisodeSpanKind::EnvironmentSocket { socket, .. } = &span.kind {
            if let Some(prev) = channel {
                ensure!(
                    prev == socket.caller,
                    "source operational tape mixes interaction channels ({prev:?} vs {:?})",
                    socket.caller
                );
            } else {
                channel = Some(socket.caller);
            }
        }
    }
    Ok(channel.unwrap_or(InteractionChannel::HumanColleague))
}

fn decode_plan_pieces(harness: &TokenizerHarness, token_ids: &[u32]) -> Result<Vec<(u32, String)>> {
    let trie = harness.tok_env().tok_trie();
    for &id in token_ids {
        ensure!(
            (id as usize) < trie.vocab_size(),
            "plan span token {id} exceeds vocabulary"
        );
    }
    let full_bytes = trie.decode(token_ids);
    let full_text = std::str::from_utf8(&full_bytes)
        .context("recorded ModePlan tokens do not decode to valid UTF-8")?;
    let mut consumed = 0usize;
    let mut emitted = 0usize;
    let mut out = Vec::with_capacity(token_ids.len());
    for &id in token_ids {
        consumed += trie.decode(&[id]).len();
        let visible = full_text.floor_char_boundary(consumed);
        out.push((id, full_text[emitted..visible].to_owned()));
        emitted = visible;
    }
    ensure!(
        emitted == full_text.len(),
        "recorded ModePlan UTF-8 partition ended mid-scalar"
    );
    Ok(out)
}

fn choose_sidecar_name(output_path: &Path, digest: &str) -> Result<String> {
    let canonical = activation_sidecar_name(output_path)?;
    let path = output_path.with_file_name(&canonical);
    if !output_path.is_file() || !path.exists() {
        return Ok(canonical);
    }
    if hash_local_file_sha256(&path)?.0 == digest {
        return Ok(canonical);
    }
    let versioned = format!("{canonical}.{digest}.safetensors");
    let existing = output_path.with_file_name(&versioned);
    if existing.is_file() {
        ensure!(
            hash_local_file_sha256(&existing)?.0 == digest,
            "conflicting published capture sidecar at {}",
            existing.display()
        );
    }
    Ok(versioned)
}

#[allow(clippy::too_many_lines)]
pub fn rebind_oracle_capture_bundle(
    source_capture: &Path,
    output_path: &Path,
    config: &OracleCaptureRebindConfig,
) -> Result<OracleCaptureHarvestReceipt> {
    ensure!(
        source_capture.is_file(),
        "source oracle capture {} does not exist or is not a regular file",
        source_capture.display()
    );
    let output_canonical_sidecar = output_path.with_file_name(activation_sidecar_name(output_path)?);

    let source_bytes = std::fs::read(source_capture)
        .with_context(|| format!("reading source capture {}", source_capture.display()))?;
    let old = OracleCaptureBundleJson::from_json_slice(&source_bytes)
        .with_context(|| format!("decoding source oracle capture bundle {}", source_capture.display()))?;

    ensure!(
        old.compile_input.activations.is_empty()
            && old.compile_input.residuals.as_ref().is_none_or(BTreeMap::is_empty),
        "source capture {} contains inline activation matrices",
        source_capture.display()
    );
    ensure!(
        old.compile_input.placement_measurements.is_none()
            && old.compile_input.fit_evidence.stage_replay.is_none(),
        "source capture {} already embeds placement or stage replay state",
        source_capture.display()
    );
    ensure!(
        !old.compile_input.fit_evidence.physical_histories.is_empty(),
        "offline SQL capture rebind requires non-empty `fit_evidence.physical_histories` in {}",
        source_capture.display()
    );

    let raw_old_plan = old
        .compile_input
        .lowered_circuit_plan
        .as_ref()
        .context("source capture lacks `lowered_circuit_plan`")?;
    let old_plan: LoweredSqlCircuitPlan = serde_json::from_str(raw_old_plan.get())
        .with_context(|| format!("decoding recorded SQL plan in {}", source_capture.display()))?;
    old.compile_input.fit_evidence.validate_payload_readouts()?;

    let expected_canonical_family = old_plan.topology().compatibility.canonical_model_family();
    if let Some(ref recorded_family) = old.compile_input.model_family {
        if let Some(parsed) = parse_recorded_model_family(Some(recorded_family))?
            .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)))
        {
            ensure!(
                parsed.canonical_id() == expected_canonical_family,
                "source capture model_family {} disagrees with plan topology {}",
                parsed.canonical_id(),
                expected_canonical_family
            );
        }
    }

    let checkpoint_dir = resolve_rebind_checkpoint_dir(config, expected_canonical_family)?;
    let installed = InstalledSubstrate::read(&checkpoint_dir)?;
    installed.validate()?;
    let expected_substrate = old
        .compile_input
        .fit_evidence
        .installed_substrate_sha256
        .as_deref()
        .context("source capture lacks `fit_evidence.installed_substrate_sha256`")?;
    ensure!(
        portia_core::provenance::is_valid_sha256_hex(expected_substrate),
        "source capture has malformed `fit_evidence.installed_substrate_sha256`"
    );

    let qwen_cfg = QwenCheckpointConfig::from_checkpoint_dir(&checkpoint_dir)
        .with_context(|| format!("reading Qwen checkpoint config from {}", checkpoint_dir.display()))?;
    ensure!(
        qwen_cfg.d_model > 0,
        "checkpoint config returned hidden_dim == 0 at {}",
        checkpoint_dir.display()
    );
    ensure!(
        old.compile_input.base_intermediate_size == Some(qwen_cfg.base_intermediate_size)
            && installed.base_intermediate_size == qwen_cfg.base_intermediate_size,
        "source capture base_intermediate_size {:?} disagrees with checkpoint {} (substrate {})",
        old.compile_input.base_intermediate_size,
        qwen_cfg.base_intermediate_size,
        installed.base_intermediate_size
    );
    let widened_slots = old
        .compile_input
        .widened_slots
        .context("source capture lacks `widened_slots`")?;

    let compat = compute_snapshot_compatibility_key(
        &checkpoint_dir,
        Some(expected_canonical_family),
        old_plan.topology().compatibility.compute_dtype(),
        None,
    )?;
    let topology = PlanTopologyWitness::from_checkpoint_config(compat, &qwen_cfg);
    ensure!(
        &topology == old_plan.topology(),
        "local checkpoint topology at {} differs from source capture topology",
        checkpoint_dir.display()
    );
    if installed.sha256 != expected_substrate {
        ensure!(
            installed.recurrent_host.is_none(),
            "installed recurrent-host checkpoint substrate {} at {} differs from source capture substrate {}",
            installed.sha256,
            checkpoint_dir.display(),
            expected_substrate
        );
        if let Some(ref acq) = old.compile_input.fit_evidence.physical_histories.acquisition {
            ensure!(
                acq.manifest_sha256().is_none()
                    && acq.substrate_sha256() == expected_substrate
                    && old
                        .compile_input
                        .fit_evidence
                        .physical_histories
                        .payload_readouts
                        .is_empty(),
                "installed checkpoint substrate {} at {} differs from mounted or margin-sealed source acquisition substrate {}",
                installed.sha256,
                checkpoint_dir.display(),
                acq.substrate_sha256()
            );
        }
    }

    let (used_sibling_tokenizer, capture_tokenizer) =
        authenticate_rebind_tokenizer(source_capture, &old.tokenizer, &checkpoint_dir)?;

    let [old_binding] = old_plan.lowered().sidecar_bindings.as_slice() else {
        bail!(
            "source SQL plan in {} must bind exactly one activation sidecar",
            source_capture.display()
        );
    };
    ensure!(
        old.compile_input.activations_safetensors.as_deref()
            == Some(Path::new(&old_binding.sidecar_rel_path))
            && old.compile_input.activations_safetensors_sha256.as_deref()
                == Some(old_binding.raw_safetensors_sha256.as_str()),
        "source capture sidecar fields disagree with its SQL plan binding"
    );
    let source_parent = parent_or_dot(source_capture);
    let source_sidecar_path = source_parent.join(&old_binding.sidecar_rel_path);
    let source_operands_path = old
        .compile_input
        .fit_evidence
        .operands
        .as_ref()
        .map(|op| source_parent.join(&op.path));

    let mut protected_inputs: Vec<(&str, &Path)> = vec![
        ("--rebind-capture-from", source_capture),
        ("--model", checkpoint_dir.as_path()),
    ];
    if source_sidecar_path.exists() {
        protected_inputs.push(("source activation sidecar", source_sidecar_path.as_path()));
    }
    if let Some(ref op_path) = source_operands_path {
        if op_path.exists() {
            protected_inputs.push(("source operands sidecar", op_path.as_path()));
        }
    }
    if let Some(ref tok_path) = used_sibling_tokenizer {
        // Sibling `effective_tokenizer.json` may be shared in the same directory across sibling
        // captures, so protect it specifically against `--oracle-capture-out` and its `.activations.safetensors`.
        protected_inputs.push(("source tokenizer", tok_path.as_path()));
    }
    if let Some(ref rails) = config.receiver_rails {
        protected_inputs.push(("--receiver-rails", rails.as_path()));
    }
    if let Some(ref precommit) = config.precommitment_files {
        protected_inputs.push(("--precommitment-files", precommit.as_path()));
    }
    ensure_disjoint_outputs(
        &protected_inputs,
        &[
            ("--oracle-capture-out", output_path),
            (
                "--oracle-capture-out activation sidecar",
                output_canonical_sidecar.as_path(),
            ),
        ],
    )?;

    let total_rows = old.capture_row_token_ids.len();
    ensure!(
        old.compile_input.row_trajectory_ids.len() == total_rows
            && old.compile_input.capture_row_banks.len() == total_rows,
        "source capture row arrays have mismatched lengths (tokens={total_rows}, trajectories={}, banks={})",
        old.compile_input.row_trajectory_ids.len(),
        old.compile_input.capture_row_banks.len()
    );

    let mut reusable_vocab_eigvecs = None;
    let mut reusable_protected_emb = None;
    let carried_matrices: BTreeMap<String, Vec<Vec<f64>>> = if source_sidecar_path.try_exists()? {
        let (_, mut old_matrices) = bind_and_verify_activation_sidecar(
            &source_sidecar_path,
            Some(&old_binding.raw_safetensors_sha256),
            Some(&old_binding.logical_capture_sha256),
        )
        .with_context(|| {
            format!(
                "verifying source activation sidecar {}",
                source_sidecar_path.display()
            )
        })?;
        let semantic_source = old_matrices.remove("semantic_history_sha256");
        old.compile_input
            .fit_evidence
            .verify_semantic_binding(semantic_source.as_deref())?;
        reusable_vocab_eigvecs = old_matrices.remove("geometry.vocab_top_k_eigvecs");
        reusable_protected_emb = old_matrices.remove("geometry.protected_sql_embeddings");
        let mut retained = BTreeMap::new();
        for (name, rows) in old_matrices {
            if name.starts_with("geometry.") {
                bail!(
                    "unexpected geometry tensor key `{name}` in source SQL activation sidecar {}",
                    source_sidecar_path.display()
                );
            }
            if name.starts_with("activations.") || name.starts_with("residuals.") {
                ensure!(
                    rows.len() == total_rows
                        && rows.iter().all(|r| r.len() == qwen_cfg.d_model),
                    "source sidecar tensor `{name}` has shape inconsistent with {total_rows}x{}",
                    qwen_cfg.d_model
                );
                retained.insert(name, rows);
            } else if name.starts_with("sibling_pairs.post_pos_mean.")
                || name.starts_with("sibling_pairs.post_neg_mean.")
            {
                ensure!(
                    rows.len() == old.sibling_pairs.records.len()
                        && rows.iter().all(|r| r.len() == qwen_cfg.d_model),
                    "source sidecar tensor `{name}` has shape inconsistent with {}x{}",
                    old.sibling_pairs.records.len(),
                    qwen_cfg.d_model
                );
                retained.insert(name, rows);
            } else {
                bail!(
                    "unexpected tensor key `{name}` in source SQL activation sidecar {}",
                    source_sidecar_path.display()
                );
            }
        }
        retained
    } else {
        BTreeMap::new()
    };

    let resolved_layer =
        qwen_cfg.resolve_router_layer(Some(config.target_layer.unwrap_or(old_plan.target_layer)))?;
    let backend =
        tokenizers::Tokenizer::from_bytes(&capture_tokenizer.bytes).map_err(anyhow::Error::msg)?;
    let wire_style = QwenTurnWireStyle::PostThinkDirect;
    let mut new_plan = portia_sql_recipes::elaborate_sql_scale_circuit_plan(
        &backend,
        &topology,
        (&qwen_cfg).into(),
        None,
        resolved_layer,
        None,
        wire_style,
    )
    .context("elaborating SQL circuit plan from authenticated tokenizer and checkpoint topology")?;

    ensure!(
        checkpoint::mode_first_tokens(&capture_tokenizer.harness)? == old.router_mode_first_tokens,
        "authenticated tokenizer router mode tokens differ from source capture"
    );

    let channel = infer_capture_channel(&old.operational_tape)?;
    let newline_tokens = checkpoint::encode_span(&capture_tokenizer.harness, "\n")?;
    let [(newline_id, _)] = newline_tokens.as_slice() else {
        bail!("effective tokenizer has no single forced plan delimiter");
    };

    let mut old_competitors: BTreeMap<String, BTreeMap<usize, TokenId>> = BTreeMap::new();
    for ob in old.compile_input.obligations.iter().flatten() {
        if let Some(ref contrast) = ob.readout_contrast {
            if !contrast.competitor_by_row.is_empty() {
                old_competitors.insert(ob.obligation_id.clone(), contrast.competitor_by_row.clone());
            }
        }
    }

    let mut harvester = OnPolicyOracleHarvester::new_merge_sink(
        &capture_tokenizer.harness,
        new_plan.aux_layer,
        resolved_layer,
        qwen_cfg.d_model,
        old.reference_decode_policy.max_payload_tokens,
    )?
    .with_wire_style(wire_style)
    .with_max_thinking_tokens(Some(old.reference_decode_policy.max_thinking_tokens));

    harvester.row_trajectory_ids = old.compile_input.row_trajectory_ids;
    harvester.row_banks = old.compile_input.capture_row_banks;
    harvester.row_token_ids = old.capture_row_token_ids;
    harvester.empty_result_fork_rows = old.empty_result_fork_rows;
    harvester.nonempty_result_fork_rows = old.nonempty_result_fork_rows;

    let max_plan_steps = old.reference_decode_policy.max_payload_tokens.max(1);
    for decision in &old.oracle_decisions {
        if !decision.warranted {
            continue;
        }
        let tape = decision
            .tape
            .as_ref()
            .context("warranted decision lacks recorded DecisionTape")?;
        let oracle_mode = decision.expected_mode;
        ensure!(
            decision.rule.expected_mode::<Mode>() == oracle_mode,
            "warranted decision rule {} disagrees with expected_mode {oracle_mode:?}",
            decision.rule
        );
        harvester
            .groups
            .entry(decision.rule)
            .or_default()
            .push(decision.router_row);

        let bg_count = tape.capture_positions.router_background_count;
        for off in 0..bg_count {
            harvester
                .router_background_rows
                .push(decision.router_row + 1 + off);
        }

        let plan_row_base = decision.router_row + 1 + bg_count;
        if !tape.capture_positions.plan_offsets.is_empty() {
            let plan_start = tape
                .capture_positions
                .plan_start
                .context("captured ModePlan rows lack plan_start")?;
            let plan_span = old
                .operational_tape
                .spans
                .get(tape.turn[2])
                .context("missing ModePlan span on operational tape")?;
            let raw_tail = plan_span
                .token_ids
                .get(plan_start..)
                .context("plan_start out of bounds on ModePlan span")?;
            let decoded_all = decode_plan_pieces(&capture_tokenizer.harness, raw_tail)?;
            let step_slice = if decoded_all.len() == max_plan_steps + 1
                && decoded_all.last().is_some_and(|(id, _)| *id == *newline_id)
                && decoded_all[..max_plan_steps]
                    .iter()
                    .all(|(_, piece)| !piece.contains('\n'))
            {
                &decoded_all[..max_plan_steps]
            } else {
                decoded_all.as_slice()
            };
            let facts: Vec<PlanStepFacts<'_>> = step_slice
                .iter()
                .enumerate()
                .map(|(step_index, (tid, piece))| PlanStepFacts {
                    step_index,
                    is_close_boundary: piece
                        .split_once('\n')
                        .is_some_and(|(head, _)| head.trim().is_empty()),
                    target_token_id: *tid,
                    token_piece: piece.as_str(),
                })
                .collect();
            let selection = select_plan_steps(&facts, *newline_id);
            ensure!(
                selection.kept == tape.capture_positions.plan_offsets,
                "reconstructed ModePlan step selection {:?} differs from recorded plan_offsets {:?} at router_row {}",
                selection.kept,
                tape.capture_positions.plan_offsets,
                decision.router_row
            );
            let plan_ob_id = format!(
                "plan_{}_close_0_{newline_id}",
                oracle_mode.typed_name().to_ascii_lowercase()
            );
            for (k, &slot) in tape.capture_positions.plan_offsets.iter().enumerate() {
                let idx = plan_row_base + k;
                let row_fact = &facts[slot];
                if oracle_mode == Mode::Probe {
                    if row_fact.step_index == 0 {
                        if matches!(
                            decision.rule,
                            EpistemicRuleTag::R2aProbeAfterCatalog
                                | EpistemicRuleTag::R2bProbeOnJoinFollowup
                                | EpistemicRuleTag::R2cProbeSecondTableColdJoin
                        ) {
                            harvester.plan_probe_post_catalog_pos.push(idx);
                        } else if decision.rule == EpistemicRuleTag::R1ProbeCatalogInitial {
                            harvester.plan_probe_post_catalog_neg.push(idx);
                        }
                    } else if !row_fact.is_close_boundary {
                        harvester.plan_probe_post_catalog_neg.push(idx);
                    }
                }
                let positive = selection.positive.binary_search(&slot).is_ok();
                let interior = selection.interior.binary_search(&slot).is_ok();
                if positive {
                    harvester
                        .plan_scope_rows
                        .entry(oracle_mode)
                        .or_default()
                        .insert(idx);
                    let competitor = old_competitors
                        .get(&plan_ob_id)
                        .and_then(|m| m.get(&idx))
                        .map(|t| t.get());
                    harvester
                        .plan_positive_rows
                        .entry(oracle_mode)
                        .or_default()
                        .push((idx, competitor));
                } else if interior {
                    harvester
                        .plan_scope_rows
                        .entry(oracle_mode)
                        .or_default()
                        .insert(idx);
                }
            }
        }

        let payload_row_base = plan_row_base + tape.capture_positions.plan_offsets.len();
        ensure!(
            payload_row_base + tape.capture_positions.payload_offsets.len()
                == decision.router_row + decision.capture_row_count,
            "captured row partition disagrees with capture_row_count at router_row {}",
            decision.router_row
        );
        let body_token_len = tape.payload.tokens[1]
            .checked_sub(tape.payload.tokens[0])
            .context("invalid payload token range on DecisionTape")?;
        for (k, &pos) in tape.capture_positions.payload_offsets.iter().enumerate() {
            let idx = payload_row_base + k;
            harvester
                .payload_scope_rows
                .entry(oracle_mode)
                .or_default()
                .insert(idx);
            let boundary_opt = if pos == 0 {
                Some(CaptureBoundary::Opener)
            } else if pos >= body_token_len {
                Some(CaptureBoundary::CloseTag {
                    subtoken_index: pos - body_token_len,
                })
            } else {
                None
            };
            if let Some(boundary) = boundary_opt
                .filter(|b| super::is_compiled_structural_payload_boundary(oracle_mode, b))
            {
                let target = harvester.row_token_ids[idx];
                let payload_ob_id = format!(
                    "payload_{}_{boundary}_{target}",
                    oracle_mode.typed_name().to_ascii_lowercase()
                );
                let competitor = old_competitors
                    .get(&payload_ob_id)
                    .and_then(|m| m.get(&idx))
                    .map_or(target, |id| id.get());
                harvester
                    .payload_groups
                    .entry((oracle_mode, boundary, target))
                    .or_default()
                    .push((idx, competitor));
            }
        }
    }

    harvester.evidence.tape = old.operational_tape;
    harvester.evidence.decisions = old.oracle_decisions;
    harvester.evidence.candidates = old.observation_fork_arms;

    let mut world_by_root_sha: BTreeMap<&str, u32> = BTreeMap::new();
    for wf in &old.calibration_worlds {
        world_by_root_sha.insert(wf.root_sha256.as_str(), wf.world_id);
    }

    let old_fit = &old.compile_input.fit_evidence;
    let old_ph = &old_fit.physical_histories;
    let mut rollout_rows = procedural::rollout::Rows::default();
    rollout_rows.acquisition = match old_ph.acquisition.as_ref() {
        Some(acq)
            if installed.sha256 != expected_substrate
                && acq.manifest_sha256().is_none()
                && old_ph.payload_readouts.is_empty() =>
        {
            Some(AcquisitionMount::stock(installed.sha256.clone())?)
        }
        other => other.cloned(),
    };
    rollout_rows.reports = old_ph.rollout_reports.clone();

    if !old_ph.rollout_rows.is_empty() {
        let mut stage_row_tapes: BTreeMap<usize, Vec<CaptureBankSpan>> = BTreeMap::new();
        for (stage_name, labels) in &old_fit.stages {
            let Some(origins) = old_ph.rows.get(stage_name) else {
                continue;
            };
            for (label, origin) in labels.iter().zip(origins) {
                if !old_ph.rollout_rows.contains_key(&label.row) {
                    continue;
                }
                if let Some(tape_id) = origin {
                    let spans = old_ph
                        .tapes
                        .get(*tape_id)
                        .context("rollout stage history out of bounds")?
                        .spans
                        .clone();
                    if let Some(prev) = stage_row_tapes.insert(label.row, spans.clone()) {
                        ensure!(
                            prev == spans,
                            "conflicting stage tapes for rollout row {}",
                            label.row
                        );
                    }
                }
            }
        }
        type ForkSiteKey<'a> = (&'a str, &'a str, usize, usize, &'a str);
        fn site_key(src: &RolloutRowSource) -> ForkSiteKey<'_> {
            (
                src.bank_sha256.as_str(),
                src.tree_id.as_str(),
                src.node_id,
                src.turn_index,
                src.pre_action_sqlite_sha256.as_str(),
            )
        }
        let mut by_site: BTreeMap<ForkSiteKey<'_>, Vec<CaptureBankSpan>> = BTreeMap::new();
        for (&row, spans) in &stage_row_tapes {
            if let Some(src) = old_ph.rollout_rows.get(&row) {
                by_site.entry(site_key(src)).or_insert_with(|| spans.clone());
            }
        }
        for (&row, src) in &old_ph.rollout_rows {
            harvester.groups.entry(src.warranted).or_default().push(row);
            let spans = stage_row_tapes
                .get(&row)
                .cloned()
                .or_else(|| by_site.get(&site_key(src)).cloned())
                .with_context(|| {
                    format!("rollout row {row} lacks a recoverable physical history prefix")
                })?;
            rollout_rows.by_row.insert(row, (src.clone(), spans));
        }
    }

    for (&tape_id, witnesses) in &old_ph.payload_forks {
        let tape = old_ph
            .tapes
            .get(tape_id)
            .context("archived payload fork references missing tape")?;
        let (stage_key, _) = old_ph
            .payload_readouts
            .iter()
            .find(|(_, map)| map.contains_key(&tape_id))
            .with_context(|| format!("payload fork tape {tape_id} has no registered readout"))?;
        let (resolved_stage, labels) = old_fit
            .sql_stage(stage_key)?
            .with_context(|| format!("{stage_key}: missing stage rows for payload fork"))?;
        let origins = old_ph
            .rows
            .get(resolved_stage)
            .context("missing stage tape origins for payload fork")?;
        let duty = PayloadCorrectionDuty::from_leaf_name(
            resolved_stage.rsplit('/').next().unwrap_or(resolved_stage),
        )
        .with_context(|| format!("unknown payload correction leaf {resolved_stage}"))?;
        let global_row = labels
            .iter()
            .zip(origins)
            .find_map(|(label, origin)| (*origin == Some(tape_id)).then_some(label.row))
            .with_context(|| format!("payload fork tape {tape_id} missing from {resolved_stage}"))?;
        rollout_rows.payload.insert_archived(
            global_row,
            duty,
            tape.spans.clone(),
            witnesses.clone(),
        )?;
    }

    for (&continued_id, reports) in &old_ph.rollout_forced_thoughts {
        let tape = old_ph
            .tapes
            .get(continued_id)
            .context("forced-thought continuation references missing tape")?;
        let world_u32 = *world_by_root_sha
            .get(tape.world_id.as_str())
            .with_context(|| {
                format!(
                    "forced-thought tape references unregistered calibration world {}",
                    tape.world_id
                )
            })?;
        rollout_rows
            .forced_thoughts
            .insert((world_u32, tape.spans.clone()), reports.clone());
    }

    let mut rejected_cold: Vec<(u32, Vec<CaptureBankSpan>)> = Vec::new();
    for old_leaf in old_plan.native_measurement_duties() {
        match old_leaf.duty {
            Some(SqlMeasurementDuty::ColdUninspectedHeadwind) => {
                if let Some(twins) = old_ph.entry_headwinds.get(&old_leaf.scoped) {
                    for twin in twins {
                        let failed = old_ph
                            .tapes
                            .get(twin.cursors[0])
                            .context("cold-entry headwind references missing failed tape")?;
                        let world_u32 = *world_by_root_sha
                            .get(failed.world_id.as_str())
                            .context("cold-entry headwind references unknown world")?;
                        rejected_cold.push((world_u32, failed.spans.clone()));
                    }
                }
            }
            Some(SqlMeasurementDuty::ProseRepeatHeadwind { mode }) => {
                if let Some(twins) = old_ph.entry_headwinds.get(&old_leaf.scoped) {
                    for twin in twins {
                        let failed = old_ph
                            .tapes
                            .get(twin.cursors[0])
                            .context("prose-repeat headwind references missing failed tape")?;
                        let world_u32 = *world_by_root_sha
                            .get(failed.world_id.as_str())
                            .context("prose-repeat headwind references unknown world")?;
                        rollout_rows.prose.insert_archived(
                            mode,
                            world_u32,
                            twin.source.clone(),
                            failed.spans.clone(),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    let assembled = assemble_oracle_obligations(
        &harvester,
        &rollout_rows,
        channel,
        resolved_layer,
        qwen_cfg.base_intermediate_size,
        widened_slots,
        &new_plan,
        &capture_tokenizer.harness,
    )?;

    let mut readout_ids = assembled.payload_token_vec.clone();
    readout_ids.extend(rollout_rows.payload.fit_readout_ids(&harvester.row_trajectory_ids)?);
    if let Some(close) = new_plan.stance.as_ref().and_then(|stance| stance.thinking_close) {
        readout_ids.push(close.get());
        for (world, prefix) in rollout_rows.forced_thoughts.keys() {
            if world.is_multiple_of(2) {
                readout_ids.extend(prefix.last().and_then(|span| span.token_ids.last()).copied());
            }
        }
        readout_ids.extend(
            harvester
                .evidence
                .tape
                .fit_thinking_continuation_tokens(
                    &harvester.evidence.decisions,
                    &harvester.row_trajectory_ids,
                    close,
                    &capture_tokenizer.harness,
                )?,
        );
    }
    readout_ids.sort_unstable();
    readout_ids.dedup();

    let mode_starters: BTreeMap<Mode, u32> = old
        .router_mode_first_tokens
        .iter()
        .map(|(&tid, &mode)| (mode, tid))
        .collect();
    let mut weight_geometry = if let Some(ref prior) = old.compile_input.compiler_weight_geometry {
        CompilerWeightGeometrySpec::rebind_from_checkpoint(
            &checkpoint_dir,
            resolved_layer,
            &mode_starters,
            &readout_ids,
            prior,
            reusable_vocab_eigvecs,
            reusable_protected_emb,
        )
    } else {
        CompilerWeightGeometrySpec::extract_from_checkpoint(
            &checkpoint_dir,
            &CheckpointGeometryOptions::new(Some(resolved_layer), &readout_ids),
        )
    }
    .with_context(|| {
        format!(
            "extracting pure-Rust checkpoint geometry from {}",
            checkpoint_dir.display()
        )
    })?;
    let geom_matrices = weight_geometry.take_safetensors_matrices();

    for decision in &mut harvester.evidence.decisions {
        decision.positive_router_row =
            assembled.positive_router_rows.get(&decision.router_row).copied();
    }
    harvester.evidence.tape.verify(
        &mut harvester.evidence.decisions,
        &capture_tokenizer.harness,
        &harvester.row_token_ids,
    )?;

    let verified_observation_pairs = old.sibling_pairs.records.len();
    let scope = capture_scope_for_rows(
        &harvester.row_trajectory_ids,
        new_plan.scale_tier,
        expected_canonical_family,
        channel,
        &assembled.obligations,
        &old.sibling_pairs,
        &old.rule_support,
    );
    let diagnostic = !scope.reasons.is_empty();

    let mut fit_evidence = procedural::fit_evidence_from_worlds(
        &old.calibration_worlds,
        &harvester,
        &assembled.obligations,
        &new_plan,
        &old.sibling_pairs,
        rejected_cold,
        &rollout_rows,
    )?;

    // Preserve unmatched cold-entry failure world counts when an earlier rejected-thought
    // folder recorded unilateral fold failures without forming a matched SemanticTwin.
    if let Some(old_cold) = old_plan
        .native_measurement_duties()
        .into_iter()
        .find(|d| d.duty == Some(SqlMeasurementDuty::ColdUninspectedHeadwind))
    {
        if let Some(old_support) = old_ph.entry_headwind_support.get(&old_cold.scoped) {
            if let Some(new_cold) = new_plan
                .native_measurement_duties()
                .into_iter()
                .find(|d| d.duty == Some(SqlMeasurementDuty::ColdUninspectedHeadwind))
            {
                if let Some(new_support) = fit_evidence
                    .physical_histories
                    .entry_headwind_support
                    .get_mut(&new_cold.scoped)
                {
                    for (fold, prev_counts) in old_support {
                        if let Some(curr) = new_support.get_mut(fold) {
                            curr.failed_worlds = curr.failed_worlds.max(prev_counts.failed_worlds);
                        }
                    }
                }
            }
        }
    }

    let output_parent = parent_or_dot(output_path);
    std::fs::create_dir_all(output_parent)?;

    if let Some(ref rails_path) = config.receiver_rails {
        procedural::rails::attach(
            rails_path,
            &checkpoint_dir,
            &mut new_plan,
            &mut fit_evidence,
            output_path,
        )?;
    }
    procedural::operands::bind(&new_plan, &mut fit_evidence, &geom_matrices, output_path)?;

    let mut slot_obligations = Vec::new();
    if let Some(ref registration) = config.precommitment_files {
        portia_compiler::cartridge_compile::category_v2::stance_capture::precommitment::attach(
            registration,
            output_parent,
            &new_plan.circuit,
            old.compile_input
                .checkpoint_revision
                .as_deref()
                .context("missing checkpoint identity for thought-entry whitening")?,
            &mut fit_evidence,
            &mut slot_obligations,
        )?;
    } else {
        slot_obligations = old.compile_input.slot_obligations.clone();
        fit_evidence.physical_histories.precommitment = old_ph.precommitment.clone();
    }

    fit_evidence.installed_substrate_sha256 = Some(installed.sha256);
    let semantic_digest = fit_evidence.semantic_binding()?.map(|sha| vec![sha]);

    let mut sidecar_tensors: BTreeMap<String, SidecarRows<'_>> = BTreeMap::new();
    for (key, rows) in &carried_matrices {
        sidecar_tensors.insert(key.clone(), SidecarRows::Geometry(rows.as_slice()));
    }
    if let Some(ref binding) = semantic_digest {
        sidecar_tensors.insert("semantic_history_sha256".into(), SidecarRows::Geometry(binding));
    }
    for (key, mat) in &geom_matrices {
        sidecar_tensors.insert(key.clone(), SidecarRows::Geometry(mat.as_slice()));
    }

    let staged_sidecar = tempfile::NamedTempFile::new_in(output_parent)?;
    let logical_capture_sha256 = write_f64_sidecar_views(staged_sidecar.path(), &sidecar_tensors)
        .with_context(|| {
            format!(
                "writing rebound activation sidecar for {}",
                output_path.display()
            )
        })?;
    staged_sidecar.as_file().sync_all()?;
    let sidecar_digest = hash_local_file_sha256(staged_sidecar.path())?.0;
    let sidecar_file_name = choose_sidecar_name(output_path, &sidecar_digest)?;
    let final_sidecar_path = output_path.with_file_name(&sidecar_file_name);
    staged_sidecar
        .persist(&final_sidecar_path)
        .map_err(|e| e.error)
        .with_context(|| format!("persisting sidecar {}", final_sidecar_path.display()))?;

    new_plan.bind_capture_sidecar(SidecarBindingReceipt {
        sidecar_rel_path: sidecar_file_name.clone(),
        raw_safetensors_sha256: sidecar_digest.clone(),
        logical_capture_sha256,
    })?;

    let tokenizer_binding = capture_tokenizer.publish(output_path)?;
    let cartridge_sha256 = fit_evidence
        .physical_histories
        .acquisition
        .as_ref()
        .and_then(|acq| acq.manifest_sha256().map(str::to_owned));

    let model_family_out = old
        .compile_input
        .model_family
        .clone()
        .unwrap_or_else(|| expected_canonical_family.to_owned());
    let branch_nodes_harvested: usize = old.room_counts_by_depth.values().sum();
    let train_episodes_harvested = old
        .calibration_worlds
        .iter()
        .map(|w| w.world_id)
        .collect::<BTreeSet<_>>()
        .len();
    let seed = old
        .calibration_worlds
        .first()
        .map_or(DEFAULT_ORACLE_CAPTURE_SEED, |w| w.seed);
    let reference_trees_reused = old.calibration_worlds.len();

    let bundle_json = OracleCaptureBundleJson {
        tokenizer: tokenizer_binding,
        room_counts_by_depth: old.room_counts_by_depth,
        compile_input: CompileCartridgeInputSpec {
            fit_evidence,
            slot_obligations,
            capture_scope: Some(scope),
            placement_measurements: None,
            status: if diagnostic {
                CaptureStatus::DiagnosticActivations
            } else {
                CaptureStatus::Activations
            },
            activations_safetensors: Some(PathBuf::from(&sidecar_file_name)),
            activations_safetensors_sha256: Some(sidecar_digest),
            obligations: Some(assembled.obligations),
            required_payload_modes: Mode::ALL
                .into_iter()
                .filter(|mode| *mode != Mode::Result)
                .collect(),
            capture_row_banks: harvester.row_banks,
            row_trajectory_ids: harvester.row_trajectory_ids,
            lowered_circuit_plan: Some(serde_json::value::to_raw_value(&new_plan)?),
            model_family: Some(model_family_out.clone()),
            checkpoint_revision: old.compile_input.checkpoint_revision,
            base_intermediate_size: Some(qwen_cfg.base_intermediate_size),
            widened_slots: Some(widened_slots),
            compiler_weight_geometry: Some(weight_geometry),
            ..CompileCartridgeInputSpec::default()
        },
        calibration_worlds: old.calibration_worlds,
        reference_decode_policy: old.reference_decode_policy,
        operational_tape: harvester.evidence.tape,
        oracle_decisions: harvester.evidence.decisions,
        router_mode_first_tokens: old.router_mode_first_tokens,
        rule_support: old.rule_support.clone(),
        observation_fork_arms: harvester.evidence.candidates,
        sibling_pairs: old.sibling_pairs,
        capture_row_token_ids: harvester.row_token_ids,
        empty_result_fork_rows: harvester.empty_result_fork_rows,
        nonempty_result_fork_rows: harvester.nonempty_result_fork_rows,
    };

    let staged_json = tempfile::NamedTempFile::new_in(output_parent)?;
    {
        let mut writer = BufWriter::new(staged_json.as_file());
        serde_json::to_writer(&mut writer, &bundle_json)?;
        writer.flush()?;
    }
    staged_json.as_file().sync_all()?;
    let public_dir = File::open(output_parent)?;
    public_dir.sync_all()?;
    staged_json
        .persist(output_path)
        .map_err(|e| e.error)
        .with_context(|| format!("publishing rebound capture {}", output_path.display()))?;
    public_dir.sync_all()?;

    let mut trajectory_counts = BTreeMap::new();
    if branch_nodes_harvested > 0 {
        trajectory_counts.insert(
            super::CalibrationTrajectoryVariant::CanonicalPrimary,
            branch_nodes_harvested,
        );
    }

    Ok(OracleCaptureHarvestReceipt {
        status: OracleCaptureHarvestStatus::Ok,
        channel,
        model_family: model_family_out,
        cartridge_path: None,
        cartridge_sha256,
        target_layer: resolved_layer,
        base_intermediate_size: qwen_cfg.base_intermediate_size,
        widened_slots,
        seed,
        train_episodes_harvested,
        reference_trees_acquired: 0,
        reference_trees_reused,
        reference_companion_trees_replayed: 0,
        reference_frontier_batch: None,
        frontier_batch: None,
        branch_nodes_harvested,
        trajectory_counts,
        diagnostic,
        verified_observation_pairs,
        rule_support: old.rule_support,
        total_captured_states: total_rows,
        rule_positive_counts: assembled.rule_positive_counts,
        payload_positive_counts: assembled.payload_positive_counts,
        rule_distinct_positive_rows: assembled.distinct_router_positives,
        payload_distinct_positive_rows: assembled.distinct_payload_positives,
        output_path: output_path.to_path_buf(),
    })
}
