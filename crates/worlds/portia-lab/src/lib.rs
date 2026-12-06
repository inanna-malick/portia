//! `portia-lab` — Unified Branching Scenario-Tree Evaluator (`portia-lab nursery`),
//! Procedural Counterfactual Calibration Harvester (`--oracle-capture-out`),
//! Containerized `DeepSWE` Benchmark & Interactive Surgical Microscope (`portia-lab gym` / `flight` / `trace`),
//! Synthetic User Transports & Coroner (`luna`, `openai`), & `LiveRustAstDailyDriver`.

pub use portia_exo_lab::{flight_cmd, gym_cmd};
pub mod lab_cli;
pub mod nursery_cmd;
pub use portia_wsm::wsm_cmd;

pub mod synth_user;
pub(crate) use portia_exo_lab::worker_pool;

pub use flight_cmd::{
    apply_break_on_spec, deflate_flight_at_turn_or_bisect, derive_patch_eval_arm_config,
    ensure_materialized_d1_bundle_for_flight, evaluate_turn_breakpoint, fork_flight_branch_at_turn,
    min_finite_clause_mass, parse_hardware_profile_preset, prefill_context_tree_spans,
    render_flight_ekg, render_flight_status_card, render_flight_turn_zoom_card,
    resolve_flight_turn_selector, resume_root_episode_slice, run_gym_patch_eval_spec,
    sanitize_patch_eval_arm_dir_name, step_scheduler_with_flight_policy, stop_flight_session,
    xray_flight_at_turn, ContainerDropGuard, FlightBranchRecord,
    FlightDeflateReceipt, FlightPauseReason, FlightSession, FlightSessionState, FlightStatusKind,
    FlightTargetSpec, FlightTurnCheckpoint, FlightXrayReceipt, GymPatchEvalArmSpec,
    GymPatchEvalArmSummary, GymPatchEvalComparisonReport, GymPatchEvalSpec, SteppedFlightSlice,
    FLIGHT_SESSION_SCHEMA_VERSION, GYM_PATCH_EVAL_SCHEMA_VERSION, MAX_FLIGHT_CARD_TOKENS,
};
pub use gym_cmd::{
    append_mined_siblings_to_phenomenon_vault,
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    archive_local_jj_replay, backfill_episode_h0_pass_parquet, bisect_jj_milestones,
    build_deflation_wire_spec_safetensors, build_gym_forensic_packet,
    canonical_deepswe_113_vault, classify_repo_ecosystem,
    cleanup_episode_kv_slots, cleanup_episode_staging_bundle_dir, compute_dev_split_sha256,
    compute_k_div_first_diff, compute_tests_dir_sha16, detect_turn_first_unforced_locus,
    ensure_cached_verifier_image, episode_staging_bundle_dir, extract_ctrf_failed_tests,
    extract_jj_milestones_from_turns, extract_repo_slug,
    finalize_and_merge_staged_episode_d1_bundle, import_deepswe_manifest,
    is_turn_kv_slot_live_for_mining, is_verified_nonempty_diff_sibling_outcome,
    load_gym_manifest_json, load_turn_records_from_jsonl_file, mine_visit41_siblings_at_turn,
    parse_verifier_reward_strict, partition_tasks_leave_repo_out,
    persist_deflation_basis_safetensors, preflight_gym_containers,
    read_deflation_basis_safetensors, reset_container_workspace_to_base_rev,
    reset_local_git_workspace_to_base_rev, resolve_and_verify_exo_static_bins_dir,
    resolve_and_verify_exo_static_bins_dir_with_env, resolve_deepswe_task_tests_dir, resolve_effective_deepswe_tasks_dir, resolve_plain_bpe_encoder,
    resolve_plain_bpe_encoder_for_model, restore_jj_replay_archive,
    run_actor_scheduler_gym_episode, run_actor_scheduler_gym_episode_with_options, run_gym_command,
    run_separate_verifier_container, run_separate_verifier_container_with_tasks_dir,
    run_single_gym_task_with_worker, sanitize_unified_git_patch, stage_static_exo_bins_dir,
    verify_exo_static_bins_dir, verify_static_elf_binary, visit41_site_coord,
    write_episode_anchors_parquet, AgentVisibleTaskSpec, CtrfFailedTest, DeepSweTaskManifest,
    DeepSweTaskSpec, ExoEpisodeRow, FinalizedPatchReceipt, GymEpisodeExecOptions,
    GymEpisodeFinalizer, GymEpisodeForensicPacket, GymError, GymFinalizerError, GymManifestError,
    GymRunConfig, GymSuiteFilter, GymSweepReport, GymTaskErrorRecord, GymTraceDeck,
    GymVerifierError, GymVerifierReceipt, GymVerifierVerdict, HeldOutVerifierSpec,
    JjBisectOutcome, JjMilestoneNode, MinedSiblingRollout, RepoDisjointVaultPartition,
    RepoEcosystem, SiblingDiscovery, SiblingMiningReceipt, SiblingMiningRequest, SweepLeaseId, Visit41WhiteningSpec,
    all_deepswe_113_task_ids, canary_5_task_ids, DEEPSWE_MANIFEST_SCHEMA_VERSION,
    DEFAULT_GYM_MAX_TURNS, DEFAULT_VAULT_SPLIT_SEED,
    frozen_deepswe_dev30_sha256, GYM_SWEEP_REPORT_SCHEMA_VERSION, JJ_REPLAY_ARCHIVE_FILENAME,
    LEAVE_REPO_OUT_FOLD_COUNT, MAX_PATCH_FILE_BYTES, REQUIRED_EXO_STATIC_BINS,
};

pub use lab_cli::{
    assemble_gym_sweep_report, build_gym_run_config_from_cli, episodes_jsonl_path_for_out_json,
    execute_fault_isolated_gym_tasks, execute_flight_subcommand, execute_gym_cli_command,
    execute_gym_command_mode, execute_lab_command, execute_nursery_command_mode,
    execute_sql_flight_subcommand, load_resumable_completed_episodes, render_trace_subcommand,
    write_json_atomic_persist, CombinedNurseryAllReport, FlightSubcommand, GymCommandMode,
    GymEpisodeLedgerRecord, LabCli, LabCommands, NurseryCommandMode, PlaytestCommand,
    RustAstLiveSweepSummary, RustAstSweepRunConfig, SqlFlightSubcommand, TraceCliError,
    TraceDataSources, TraceSubcommand, MAX_TRACE_CLI_TOKENS,
};
pub use nursery_cmd::{
    build_act_trees_for_filter, build_calibration_scenario_bank, build_eval_scenario_bank,
    build_rust_sweep_fixtures, diagnose_failed_scenario_packet, diagnose_failures_from_report,
    format_scale_band_cli_slug, grade_sibling_candidate_h0, load_flight_config_from_report,
    load_scenario_bank_json, open_capture_tokenizer, parse_nursery_act_filter,
    parse_nursery_scale_band, rebind_oracle_capture_bundle, rewrite_scenario_branch_tree,
    rewrite_single_scenario_node, run_oracle_capture_harvest, run_procedural_nursery_tree_sweep,
    run_sql_flight_deflate, run_sql_flight_deflate_on_worker, save_verified_scenario_bank_json,
    validate_calibration_payload, validate_rewritten_utterance, verify_scenario_bank_sqlite_h0,
    AbortKind, AncestorWaveSummary, BankTreeInventory, BucketStats, ClaimCDiagnosis,
    ClaimCDiagnosisReport, ClaimCDiagnosisSummary, ClaimCFaultClass, CompactNodeTranscriptTurn,
    DiagnosedRoomEntry, ForensicFailurePacket, ForensicTurnRecord, FreshBaseControlOutcome,
    FrontierBatchReceipt, InterventionTrialOutcome, MidTurnAbortDiagnostic, NurseryActFilter,
    NurseryActTier, NurseryAppFilter, NurseryScenarioBankJson, NurserySynthMode,
    OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus,
    OracleCaptureRebindConfig, ProceduralTreeRunConfig, ProceduralTreeSweepReport,
    RubricGradeOutcome, ScenarioBankIdentity,
    ScenarioEpisodeTreeReceipt, ScenarioNodeReceipt, SharedRewriteTransport,
    SqlContrastiveWitness, SqlDeflateAnchor, SqlFlightDeflateConfig, SqlFlightDeflateReport,
    SqlFlightReportQuery, SqlSiblingGradeReceipt, ValidatedCalibrationPayload, WorkerSharing,
    DEFAULT_CODEX_LUNA_MODEL, DEFAULT_NURSERY_NODE_MAX_TURNS, DEFAULT_NURSERY_TREE_DEPTH,
    DEFAULT_NURSERY_TREE_SEED, DEFAULT_ORACLE_CAPTURE_SEED, MAX_ORACLE_TRAIN_EPISODES,
    NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
pub use portia_sql_types::EpistemicRuleTag;

pub use synth_user::{
    AutoOpenAiTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv,
};

#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod test_support;
