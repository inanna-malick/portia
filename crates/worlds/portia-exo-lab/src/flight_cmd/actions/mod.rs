//! Surgical `FlightSession` actions: `< 180`-token `status` & `turn <selector>` cards (with pure-Rust
//! top-5 competing `13`-opcode coda logits), `< 1s` `ekg` (`flight_ekg.png`), isolated container &
//! local workspace `fork --at <selector>`, guest-port `deflate --at <selector|bisect>` (`0` host
//! `/app` shell!), reset-clean `prefill_token_batches` `xray --at <selector>`, and `stop [--verify]`.

use super::breakpoints::min_finite_clause_mass;
use super::session::{
    prefill_context_tree_spans, ContainerDropGuard, FlightBranchRecord, FlightSessionState,
    FlightStatusKind, FlightTargetSpec,
};
use crate::gym_cmd::{
    append_mined_siblings_to_phenomenon_vault, backfill_episode_h0_pass_parquet,
    bisect_jj_milestones, build_gym_forensic_packet, cleanup_episode_kv_slots,
    extract_jj_milestones_from_turns, is_verified_nonempty_diff_sibling_outcome,
    mine_visit41_siblings_at_turn, SiblingDiscovery, SiblingMiningRequest, resolve_and_verify_exo_static_bins_dir,
    run_separate_verifier_container_with_tasks_dir, write_episode_anchors_parquet, ExoEpisodeRow,
    FinalizedPatchReceipt, GymEpisodeFinalizer, GymEpisodeForensicPacket, GymError, GymTraceDeck,
    GymVerifierError, GymVerifierReceipt, GymVerifierVerdict, RecordedVcsCoordinate, SiblingMiningReceipt, SweepLeaseId,
    Visit41WhiteningSpec, JJ_REPLAY_ARCHIVE_FILENAME,
};
use crate::lab_cli::write_json_atomic_persist;
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::gpu_fit::FitterBackend;
use portia_core::coords::{ContainerId, GlobalStep, JjOpId, VisitStepIndex};
use portia_core::exo::{
    CartridgeRequestSpec, DeflateSelector, DeflateTurnResolution, ExoAnchorKind,
    FlightTurnSelector, SnapshotId, TrajectoryRole,
};
use portia_core::relay::protocol::inkling_exo_isa::InklingDiscoveryArm;
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_exo::sandbox::{
    restore_local_jj_op_and_checkout, ContainerGuestClient, DisposableSandboxDir, GuestBashRequest,
    GuestExecPort, GuestOp, GuestOpReply, InProcessGuestPort, JjSandbox, VcsGuestOp,
};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    flatten_token_tape, pen_spans_to_replay_spans, top5_opcode_logits_from_map, ContextNode,
    ContextTree, TurnId, WorkspaceLease,
};
use portia_runtime::WorkerTransport;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const MAX_FLIGHT_CARD_TOKENS: usize = 180;
const GUEST_TEST_CMD_TIMEOUT_MS: u64 = 120_000;

static FORK_CONTAINER_SEQ: AtomicU64 = AtomicU64::new(1);

fn approx_token_count(text: &str) -> usize {
    text.split(|c: char| c.is_whitespace() || matches!(c, '|' | ',' | ';' | '(' | ')' | '[' | ']'))
        .filter(|tok| !tok.is_empty())
        .count()
}

fn clamp_card_tokens(text: String, budget: usize) -> String {
    if approx_token_count(&text) <= budget {
        return text;
    }
    let mut kept = Vec::new();
    let mut used = 0usize;
    for line in text.lines() {
        let lt = approx_token_count(line).max(1);
        if used + lt + 3 > budget {
            kept.push("... [truncated <180 tok]".to_string());
            break;
        }
        kept.push(line.to_string());
        used += lt;
    }
    kept.join("\n")
}

fn workbench_command() -> Result<std::process::Command, GymError> {
    let entry = "portia_mech_interp_workbench.py";
    let backend = FitterBackend::discover_entry(entry).map_err(std::io::Error::other)?;
    let mut cmd = backend.command().map_err(std::io::Error::other)?;
    cmd.arg(backend.scripts().join(entry));
    Ok(cmd)
}

/// Resolve a [`FlightTurnSelector`] (`GlobalStep` vs actor-scoped `(actor_id, turn_index)`)
/// unambiguously against `state.turn_records`.
pub fn resolve_flight_turn_selector<'a>(
    state: &'a FlightSessionState,
    selector: &FlightTurnSelector,
) -> Result<&'a ActorTurnStreamRecord, GymError> {
    let found = match selector {
        FlightTurnSelector::GlobalStep(step) => state
            .turn_records
            .iter()
            .find(|r| r.global_step == step.get()),
        FlightTurnSelector::ActorTurn {
            actor_id,
            turn_index,
        } => state
            .turn_records
            .iter()
            .find(|r| r.actor_id.as_str() == actor_id.as_str() && r.turn_id.0 == *turn_index),
    };
    found.ok_or_else(|| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("turn {selector} not found in flight {}", state.flight_id),
        ))
    })
}

fn ensure_root_turn_for_flight_action(
    action_name: &'static str,
    rec: &ActorTurnStreamRecord,
) -> Result<(), GymError> {
    if rec.actor_id.as_str() != "root" {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "`flight {action_name}` currently operates only on `root` turns (`state.root_context_tree`), \
                 but resolved step {} (t{}) belongs to child actor `{}`",
                rec.global_step, rec.turn_id.0, rec.actor_id
            ),
        )));
    }
    Ok(())
}

/// Ensure `<run_dir>/bundle/` contains all 4 `D1` files (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) so `< 1s` `flight_ekg.png` and D1 X-rays work even
/// before GPU capture tensors are explicitly dumped.
pub fn ensure_materialized_d1_bundle_for_flight(
    state: &FlightSessionState,
) -> Result<PathBuf, GymError> {
    let bundle_dir = state.bundle_dir();
    if state.turn_records.is_empty() {
        let paths = portia_compiler_inkling::resolve_d1_bundle_read_paths(&bundle_dir);
        if !paths.anchors_parquet.is_file() {
            return Err(GymError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no completed turns or recorded D1 capture",
            )));
        }
    } else {
        write_episode_anchors_parquet(
            &bundle_dir,
            &state.flight_id,
            state.target.task_id(),
            state.arm,
            state.wire_profile.default_capture_anchor_kinds(),
            &state.turn_records,
            None,
        )?;
    }
    Ok(bundle_dir)
}

/// Render a compact `< 180`-token Flight Status card (`portia-lab flight status`).
#[must_use]
pub fn render_flight_status_card(state: &FlightSessionState) -> String {
    const {
        assert!(MAX_FLIGHT_CARD_TOKENS <= 180);
    }
    let last_turn = state.turn_records.last();
    let last_actor = last_turn.map_or("root", |r| r.actor_id.as_str());
    let last_op_short = last_turn.map_or_else(
        || "-".to_owned(),
        |r| RecordedVcsCoordinate::<JjOpId>::from_raw(&r.jj_op_id).preview(12),
    );
    let last_v41 = last_turn
        .and_then(|r| r.v41_whitened_max_lag4_cos)
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let last_clause = last_turn
        .and_then(|r| min_finite_clause_mass(&r.l23_clause_attn_mass))
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let pause_lbl = state
        .last_pause_reason
        .as_ref()
        .map_or_else(|| "none".to_string(), |r| r.short_label());
    let ekg_exists = state.ekg_png_path().is_file();

    let raw = format!(
        "[flight status: {}]\n\
         | field | value |\n\
         | --- | --- |\n\
         | status | {:?} ({pause_lbl}) |\n\
         | task | {} |\n\
         | turns | {}/{} |\n\
         | actor | {last_actor} |\n\
         | posture | {:?} |\n\
         | jj_op | {last_op_short} |\n\
         | v41_cos | {last_v41} |\n\
         | min_clause | {last_clause} |\n\
         | branches | {} |\n\
         | ekg_png | {} |",
        state.flight_id,
        state.status,
        state.target.task_id(),
        state.turn_records.len(),
        state.max_turns,
        state.root_epistemic.posture,
        state.branches.len(),
        if ekg_exists {
            state.ekg_png_path().display().to_string()
        } else {
            "not_rendered".to_string()
        }
    );
    clamp_card_tokens(raw, MAX_FLIGHT_CARD_TOKENS)
}

/// Pure-Rust `D1` `anchors.parquet` (+ optional `states.safetensors` ⋈ `inkling_skeleton.safetensors`)
/// top-5 `13`-opcode coda logit reader (`0` `python -c` subprocesses!).
/// Render a `< 180`-token single-turn zoom card including top-5 competing `13`-opcode coda logits
/// (`portia-lab flight turn <selector>`). Renders `[unavailable]` when worker
/// `opcode_logits_13` are unavailable (`M-5a`).
pub fn render_flight_turn_zoom_card(
    state: &FlightSessionState,
    selector: &FlightTurnSelector,
) -> Result<String, GymError> {
    let rec = resolve_flight_turn_selector(state, selector)?;

    let top5 = top5_opcode_logits_from_map(&rec.opcode_logits_13);
    let coda_str = if top5.is_empty() {
        "unavailable".to_string()
    } else {
        top5.iter()
            .map(|(op, lg)| format!("{}:{lg:+.2}", op.as_str()))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let pre_short = state.pre_turn_coordinate(rec).preview(10);
    let post_short = RecordedVcsCoordinate::<JjOpId>::from_raw(&rec.jj_op_id).preview(10);
    let v41_str = rec
        .v41_whitened_max_lag4_cos
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let clause_str = min_finite_clause_mass(&rec.l23_clause_attn_mass)
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let tok_lo = rec.bank_spans.first().map_or(0, |s| s.token_lo);
    let tok_hi = rec.bank_spans.last().map_or(0, |s| s.token_hi);

    let raw = format!(
        "[flight turn t{} (step={})]\n\
         actor={} role={:?} ch={} origin={} ok={} posture={:?}\n\
         jj_op={pre_short}->{post_short} kv_span=[{tok_lo}..{tok_hi})\n\
         v41_cos={v41_str} min_clause={clause_str}\n\
         top5_opcode_coda_logits=[{coda_str}]",
        rec.turn_id.0,
        rec.global_step,
        rec.actor_id,
        rec.role_stance,
        rec.channel.as_str(),
        rec.turn_origin.as_str(),
        rec.outcome_ok,
        rec.posture_after,
    );
    Ok(clamp_card_tokens(raw, MAX_FLIGHT_CARD_TOKENS))
}

/// Render `<run_dir>/flight_ekg.png` in `< 1s` from the live `D1` bundle (`portia-lab flight ekg`).
pub fn render_flight_ekg(
    state: &FlightSessionState,
    skeleton_override: Option<&Path>,
    out_png_override: Option<&Path>,
    relocated_source: Option<&Path>,
) -> Result<PathBuf, GymError> {
    let bundle_dir = ensure_materialized_d1_bundle_for_flight(state)?;
    let pinned_bundle_dir = portia_compiler_inkling::resolve_d1_bundle_read_paths(&bundle_dir)
        .anchors_parquet
        .parent()
        .map_or_else(|| bundle_dir.clone(), Path::to_path_buf);
    let target_png = out_png_override.map_or_else(|| state.ekg_png_path(), Path::to_path_buf);

    let mut cmd = workbench_command()?;
    cmd.args([
        "flight-ekg",
        "--bundle-dir",
        &pinned_bundle_dir.to_string_lossy(),
        "--out-png",
        &target_png.to_string_lossy(),
    ]);
    if let Some(path) = relocated_source {
        cmd.arg("--cartridge").arg(path);
    }
    let turns_jl = state.turns_jsonl_path();
    if turns_jl.is_file() {
        cmd.args(["--turns-jsonl", &turns_jl.to_string_lossy()]);
    }
    if let Some(sk) = skeleton_override.or(state.skeleton_path.as_deref()) {
        if sk.is_file() {
            cmd.args(["--skeleton", &sk.to_string_lossy()]);
        }
    }

    let out = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    if !out.status.success() {
        return Err(GymError::Io(std::io::Error::other(format!(
            "`flight-ekg` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ))));
    }
    Ok(target_png)
}

mod fork;
pub use fork::fork_flight_branch_at_turn;
use fork::{extract_single_turn_tokens_from_tree, truncate_context_tree_before_turn};
mod deflation;
pub use deflation::{deflate_flight_at_turn_or_bisect, FlightDeflateReceipt};
mod xray;
pub use xray::{xray_flight_at_turn, FlightXrayReceipt, FlightXrayWeights};
mod interview;
pub use interview::{
    build_stereoscopic_interview_specs, format_off_clock_checkin_user_wire,
    interview_flight_session, render_flight_interview_summary, FlightInterviewReceipt,
    SomaticInterviewLaneKind, SomaticInterviewLaneReceipt, SomaticInterviewLaneTelemetry,
    SomaticInterviewStopReason, DEFAULT_INTERVIEW_MAX_THINKING_TOKENS,
    DEFAULT_INTERVIEW_TEMPERATURE, FLIGHT_INTERVIEW_SCHEMA_VERSION, LANE0_INNER_TASK_SNAG_STEM,
    LANE1_INNER_SANS_GOAL_SOMATIC_STEM, OFF_CLOCK_CHECKIN_USER_PROMPT,
};
mod stop;
pub use stop::stop_flight_session;
