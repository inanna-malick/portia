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
    append_d1_bundle_rows_json, append_mined_siblings_to_phenomenon_vault,
    backfill_episode_h0_pass_parquet, bisect_jj_milestones, build_gym_forensic_packet,
    cleanup_episode_kv_slots, extract_jj_milestones_from_turns,
    is_verified_nonempty_diff_sibling_outcome, mine_visit41_siblings_at_turn_with_vault,
    resolve_and_verify_exo_static_bins_dir, run_separate_verifier_container_with_tasks_dir,
    write_episode_anchors_parquet, ExoEpisodeRow, GymEpisodeFinalizer, GymEpisodeForensicPacket,
    GymError, GymTraceDeck, GymVerifierError, GymVerifierReceipt, GymVerifierVerdict,
    SiblingMiningReceipt, SweepLeaseId, Visit41WhiteningSpec,
};
use crate::lab_cli::write_json_atomic_persist;
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::inkling::{
    read_d1_anchors_parquet, weighted_rms_norm, D1StatesTensors, HydratedInklingSkeleton,
    INKLING_LOGIT_SOFTCAP, INKLING_RMS_EPS,
};
use portia_compiler::model_identity::resolve_default_worker_python;
use portia_core::coords::{ContainerId, GlobalStep, JjOpId, VisitStepIndex};
use portia_core::exo::{
    DeflateSelector, DeflateTurnResolution, ExoAnchorKind, ExoChannel, FlightTurnSelector,
    SnapshotId,
};
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_exo::sandbox::{
    restore_local_jj_op_and_checkout, ContainerGuestClient, DisposableSandboxDir,
    GuestBashRequest, GuestExecPort, GuestOp, GuestOpReply, InProcessGuestPort, JjSandbox,
    VcsGuestOp,
};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    flatten_token_tape, pen_spans_to_replay_spans, top5_opcode_logits_from_map, ContextNode,
    ContextTree, ExoEpisodeState, TurnId, WorkspaceLease,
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

fn copy_dir_recursive_preserving_symlinks(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry_res in std::fs::read_dir(src)? {
        let entry = entry_res?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_symlink() {
            let link_target = std::fs::read_link(&src_path)?;
            if dst_path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(&dst_path);
            }
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&link_target, &dst_path)?;
            }
            #[cfg(not(unix))]
            {
                if src_path.is_dir() {
                    copy_dir_recursive_preserving_symlinks(&src_path, &dst_path)?;
                } else if src_path.is_file() {
                    std::fs::copy(&src_path, &dst_path)?;
                }
            }
        } else if file_type.is_dir() {
            copy_dir_recursive_preserving_symlinks(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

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

fn locate_workbench_script() -> Result<PathBuf, GymError> {
    let rel = "scripts/portia_mech_interp_workbench.py";
    let cand = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../").join(rel);
    if cand.is_file() {
        return Ok(cand);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            let p = anc.join(rel);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    Err(GymError::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("missing {rel}"),
    )))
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
    std::fs::create_dir_all(&bundle_dir)?;
    if !state.turn_records.is_empty() {
        let _ = write_episode_anchors_parquet(
            &bundle_dir,
            &state.flight_id,
            state.target.task_id(),
            state.arm,
            &[ExoAnchorKind::CotEndHandoff],
            &state.turn_records,
            None,
        )?;
    } else if !bundle_dir.join("anchors.parquet").is_file() {
        let existing_read = portia_compiler::inkling::resolve_d1_bundle_read_paths(&bundle_dir);
        let mut payload = serde_json::json!({
            "anchors": [{
                "anchor_id": 0,
                "run_id": state.flight_id,
                "task_id": state.target.task_id(),
                "arm": state.arm.as_str(),
                "habitat": "swe",
                "actor_id": "root",
                "role_stance": "coordinator",
                "turn_seq": 0,
                "anchor_kind": "turn_open_think",
                "tok_idx": 0,
                "channel": "rg",
                "bounced": false,
                "kv_tokens": 16,
            }],
            "upsert_existing_ids": true,
        });
        if !existing_read.states_safetensors.is_file() {
            payload["site_visits"] = serde_json::json!([]);
        }
        let _ = append_d1_bundle_rows_json(&bundle_dir, &payload)?;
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
    let last_op = last_turn.map_or("-", |r| r.jj_op_id.as_str());
    let last_op_short: String = last_op.chars().take(12).collect();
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
fn query_live_bundle_top5_opcode_logits(
    state: &FlightSessionState,
    turn_seq: u32,
) -> Option<Vec<(String, f32)>> {
    let bdir = state.bundle_dir();
    let anchors_path = bdir.join("anchors.parquet");
    if !anchors_path.is_file() {
        return None;
    }
    let anchors = read_d1_anchors_parquet(&anchors_path).ok()?;
    let anchor = anchors
        .iter()
        .rev()
        .find(|a| a.turn_seq == turn_seq && a.run_id == state.flight_id)
        .or_else(|| anchors.iter().rev().find(|a| a.turn_seq == turn_seq))?;
    let anchor_row_idx = usize::try_from(anchor.anchor_id.get()).ok()?;

    let states_path = bdir.join("states.safetensors");
    if let Some(sk_path) = state.skeleton_path.as_deref().filter(|p| p.is_file()) {
        if states_path.is_file() {
            if let (Ok(states), Ok(skel)) = (
                D1StatesTensors::read_from_safetensors_path(&states_path),
                HydratedInklingSkeleton::from_safetensors_path(sk_path),
            ) {
                let d = states.hidden_size;
                if anchor_row_idx < states.n_anchors
                    && d == skel.final_norm_weight.len()
                    && d > 0
                {
                    let h_vec: Vec<f64> = if let Some(ref hf) = states.h_final_bf16 {
                        let base = anchor_row_idx * d;
                        hf[base..base + d].iter().map(|v| v.to_f64()).collect()
                    } else {
                        let last_site = states.site_visits.len().saturating_sub(1);
                        let base = (anchor_row_idx * states.site_visits.len() + last_site) * d;
                        states.resid_post_bf16[base..base + d]
                            .iter()
                            .map(|v| v.to_f64())
                            .collect()
                    };

                    if h_vec.iter().any(|&v| v.abs() > 1e-12) {
                        if let Some(ref lm_mat) = skel.special_lm_head_rows {
                            if let Ok(h_norm) =
                                weighted_rms_norm(&h_vec, &skel.final_norm_weight, INKLING_RMS_EPS)
                            {
                                let mut scored: Vec<(String, f32)> = Vec::with_capacity(13);
                                for ch in ExoChannel::ALL {
                                    let tid = ch.token_id();
                                    if let Some(row_i) =
                                        skel.special_token_ids.iter().position(|&t| t == tid)
                                    {
                                        if row_i < lm_mat.nrows() && lm_mat.hidden_dim() == d {
                                            let row = lm_mat.row(row_i);
                                            let raw_z: f64 = h_norm
                                                .iter()
                                                .zip(row.iter())
                                                .map(|(&a, &b)| a * b)
                                                .sum();
                                            let z_cap = INKLING_LOGIT_SOFTCAP
                                                * (raw_z / INKLING_LOGIT_SOFTCAP).tanh();
                                            let rounded = ((z_cap as f32) * 1000.0).round() / 1000.0;
                                            scored.push((ch.as_str().to_string(), rounded));
                                        }
                                    }
                                }
                                if scored.len() >= 5 {
                                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                                    scored.truncate(5);
                                    return Some(scored);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

/// Render a `< 180`-token single-turn zoom card including top-5 competing `13`-opcode coda logits
/// (`portia-lab flight turn <selector>`). Renders `[unavailable]` when neither live worker
/// `opcode_logits_13` nor skeleton-hydrated `D1` states are available (`M-5a`).
pub fn render_flight_turn_zoom_card(
    state: &FlightSessionState,
    selector: &FlightTurnSelector,
) -> Result<String, GymError> {
    let rec = resolve_flight_turn_selector(state, selector)?;

    let ckpt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step.get() == rec.global_step);

    let measured_from_rec: Option<Vec<(String, f32)>> = if rec.opcode_logits_13.is_empty() {
        None
    } else {
        Some(
            top5_opcode_logits_from_map(&rec.opcode_logits_13)
                .into_iter()
                .map(|(ch, v)| (ch.as_str().to_string(), v))
                .collect(),
        )
    };

    let top5_opt = measured_from_rec
        .or_else(|| query_live_bundle_top5_opcode_logits(state, rec.global_step))
        .or_else(|| ckpt.map(|c| c.top5_coda_logits.clone()).filter(|v| !v.is_empty()));

    let coda_str = match top5_opt {
        Some(top5) if !top5.is_empty() => top5
            .iter()
            .take(5)
            .map(|(op, lg)| format!("{op}:{lg:+.2}"))
            .collect::<Vec<_>>()
            .join(", "),
        _ => "unavailable".to_string(),
    };

    let pre_short: String = rec.pre_turn_jj_op_id.chars().take(10).collect();
    let post_short: String = rec.jj_op_id.chars().take(10).collect();
    let v41_str = rec
        .v41_whitened_max_lag4_cos
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let clause_str = min_finite_clause_mass(&rec.l23_clause_attn_mass)
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let tok_lo = rec.bank_spans.first().map_or(0, |s| s.token_lo);
    let tok_hi = rec.bank_spans.last().map_or(0, |s| s.token_hi);

    let raw = format!(
        "[flight turn t{} (step={})]\n\
         actor={} role={:?} ch={} ok={} posture={:?}\n\
         jj_op={pre_short}->{post_short} kv_span=[{tok_lo}..{tok_hi})\n\
         v41_cos={v41_str} min_clause={clause_str}\n\
         top5_opcode_coda_logits=[{coda_str}]",
        rec.turn_id.0,
        rec.global_step,
        rec.actor_id,
        rec.role_stance,
        rec.channel.as_str(),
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
) -> Result<PathBuf, GymError> {
    let bundle_dir = ensure_materialized_d1_bundle_for_flight(state)?;
    let target_png = out_png_override.map_or_else(|| state.ekg_png_path(), Path::to_path_buf);
    let wb = locate_workbench_script()?;
    let py = resolve_default_worker_python(Some(&wb));

    let mut cmd = std::process::Command::new(&py);
    cmd.arg(&wb).args([
        "flight-ekg",
        "--bundle-dir",
        &bundle_dir.to_string_lossy(),
        "--out-png",
        &target_png.to_string_lossy(),
    ]);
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

fn truncate_context_tree_before_turn(tree: &ContextTree, target_turn: TurnId) -> ContextTree {
    let mut cloned = tree.clone();
    cloned.children.retain(|c| match &c.label {
        ContextNode::TurnRecord(tr) => tr.turn_id.0 < target_turn.0,
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => true,
    });
    cloned
}

fn extract_single_turn_tokens_from_tree(
    tree: &ContextTree,
    target_turn: TurnId,
) -> Option<(Vec<PenSpanRecord>, Vec<u32>)> {
    for child in &tree.children {
        if let ContextNode::TurnRecord(tr) = &child.label {
            if tr.turn_id == target_turn {
                let toks = tr.action_tokens.as_slice().to_vec();
                let spans = if tr.action_spans.is_empty() {
                    vec![PenSpanRecord {
                        step_index: 0,
                        phase: RelayPhase::TurnComplete,
                        pen: tr.action_pen,
                        producer_bank: Some(tr.action_bank),
                        consumer_bank: tr.action_bank,
                        text: tr.action_wire_text.clone(),
                        token_ids: toks.clone(),
                    }]
                } else {
                    tr.action_spans
                        .iter()
                        .enumerate()
                        .map(|(i, rs)| PenSpanRecord {
                            step_index: i,
                            phase: if i + 1 == tr.action_spans.len() {
                                RelayPhase::TurnComplete
                            } else {
                                RelayPhase::PayloadBody
                            },
                            pen: rs.pen,
                            producer_bank: Some(rs.bank),
                            consumer_bank: rs.bank,
                            text: String::new(),
                            token_ids: rs.token_ids.as_slice().to_vec(),
                        })
                        .collect()
                };
                return Some((spans, toks));
            }
        }
    }
    None
}

async fn fork_deepswe_container_at_op(
    task: &crate::gym_cmd::DeepSweTaskSpec,
    parent_cid: &ContainerId,
    branch_id: &str,
    pre_turn_jj_op_id: &str,
) -> Result<(ContainerId, String, ContainerDropGuard), GymError> {
    let verified_bins = resolve_and_verify_exo_static_bins_dir()?;

    // Commit anonymous image snapshot (`sha256:...`, `0` permanent repo tags polluted!).
    let commit_out = tokio::process::Command::new("docker")
        .args(["commit", parent_cid.as_str()])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await?;
    if !commit_out.status.success() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "`docker commit {}` failed: {}",
                parent_cid,
                String::from_utf8_lossy(&commit_out.stderr).trim()
            ),
        }
        .into());
    }
    let committed_image = String::from_utf8_lossy(&commit_out.stdout)
        .trim()
        .to_string();
    if committed_image.is_empty() {
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: "`docker commit` returned empty image ID".to_string(),
        }
        .into());
    }

    let seq = FORK_CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let slug: String = branch_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(36)
        .collect();
    let child_cid = ContainerId::try_new(format!(
        "portia-exo-flight-fork-{slug}-{}-{seq}",
        std::process::id()
    ))
    .map_err(|e| GymError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())))?;

    let cpus_str = task.cpus.max(1).to_string();
    let mem_str = format!("{}m", task.memory_mb.max(256));
    let mut run_cmd = tokio::process::Command::new("docker");
    run_cmd
        .args([
            "run",
            "-d",
            "--name",
            child_cid.as_str(),
            "--label",
            "portia.gym=1",
            "--label",
            "portia.flight=1",
            "--network",
            "none",
            "--cpus",
            &cpus_str,
            "--memory",
            &mem_str,
            "--tmpfs",
            "/tests:ro,size=64k",
            "--tmpfs",
            "/solution:ro,size=64k",
            "--tmpfs",
            "/logs:ro,size=64k",
            "-w",
            &task.workdir,
            "-v",
        ])
        .arg(format!("{}:/opt/exo/bin:ro", verified_bins.display()))
        .arg(&committed_image)
        .args(["sleep", "infinity"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let launch_out = run_cmd.output().await?;
    if !launch_out.status.success() {
        let _ = tokio::process::Command::new("docker")
            .args(["image", "rm", "-f", &committed_image])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
        return Err(GymVerifierError::ContainerExec {
            task_id: task.task_id.clone(),
            detail: format!(
                "failed launching forked child container {child_cid}: {}",
                String::from_utf8_lossy(&launch_out.stderr).trim()
            ),
        }
        .into());
    }

    let guard = ContainerDropGuard::new(child_cid.clone()).with_ephemeral_image(committed_image.clone());
    let guest = ContainerGuestClient::connect_docker_exec(
        child_cid.as_str(),
        &task.workdir,
        Path::new("/opt/exo/bin/portia-exo-guest"),
    )
    .await?;
    let mut child_sb = JjSandbox::init_or_attach(guest, WorkspaceLease::default()).await?;
    child_sb.rewind_to_op(pre_turn_jj_op_id).await?;
    let _ = tokio::time::timeout(Duration::from_secs(5), child_sb.port().shutdown()).await;

    Ok((child_cid, committed_image, guard))
}

/// Clone `pre_tN` KV snapshot + `jj` commit into an isolated non-destructive child flight branch
/// (`portia-lab flight fork --at <selector>`), isolating both local workspaces and `DeepSWE`
/// containers (`docker commit` -> isolated child container -> `rewind_to_op`, `0` shared `container_id`).
pub async fn fork_flight_branch_at_turn<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    selector: &FlightTurnSelector,
    branch_name_opt: Option<&str>,
    branch_dir_opt: Option<&Path>,
    mut worker_opt: Option<&mut W>,
) -> Result<FlightBranchRecord, GymError> {
    let rec = resolve_flight_turn_selector(state, selector)?.clone();
    ensure_root_turn_for_flight_action("fork", &rec)?;
    let target_step = GlobalStep::new(rec.global_step);

    let branch_idx = state.branches.len() + 1;
    let branch_id = branch_name_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-b{branch_idx}-t{}", state.flight_id, rec.global_step));
    let branch_run_dir = branch_dir_opt.map_or_else(
        || state.run_dir.join("branches").join(&branch_id),
        Path::to_path_buf,
    );
    std::fs::create_dir_all(&branch_run_dir)?;

    let parent_root_slot = state.root_kv_slot();
    let child_kv_prefix = SweepLeaseId::from_seed_or_random(None).flight_slot_prefix();
    let child_root_slot = format!("{child_kv_prefix}_root");

    let ckpt_opt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == target_step)
        .cloned();

    let truncated_tree = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.as_ref())
        .map(|ep| ep.context_tree.clone())
        .unwrap_or_else(|| truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id));
    let restored_ep_state = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.clone())
        .unwrap_or_else(|| {
            let mut s = ExoEpisodeState::new(state.root_epistemic.clone(), truncated_tree.clone());
            s.effort = state.effort;
            s.apply_resource_profile(&state.resource_profile);
            s
        });

    let prefix_tokens = flatten_token_tape(&restored_ep_state.context_tree).total_tokens;
    let pre_snap = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_snapshot_id.clone())
        .unwrap_or_else(|| SnapshotId::new(format!("{parent_root_slot}_pre_t{}", rec.turn_id.0)));

    if let Some(ref mut w) = worker_opt {
        let cloned_ok = w
            .clone_kv_slot(parent_root_slot.as_str(), &child_root_slot)
            .is_ok();
        w.select_kv_slot(&child_root_slot);
        let replay_ok = if cloned_ok {
            let expected_sha = portia_exo::compute_token_tape_prefix_sha256(
                &restored_ep_state.context_tree,
                prefix_tokens,
            );
            w.replay_from_snapshot_with_sha(
                pre_snap,
                prefix_tokens,
                Some(expected_sha),
                Vec::new(),
                None,
            )
            .is_ok()
        } else {
            false
        };
        if !replay_ok {
            w.reset_session()?;
            let _ = prefill_context_tree_spans(*w, &restored_ep_state.context_tree)?;
        }
    }

    let mut container_guard_opt: Option<ContainerDropGuard> = None;
    let mut forked_container_id: Option<ContainerId> = None;

    let child_target = match &state.target {
        FlightTargetSpec::LocalWorkspace {
            workspace_root,
            prompt,
            base_git_rev,
            test_cmd,
        } => {
            let child_ws = branch_run_dir.join("workspace");
            copy_dir_recursive_preserving_symlinks(workspace_root, &child_ws)?;
            std::fs::write(
                child_ws.join(portia_exo::EXO_SANDBOX_SENTINEL_FILENAME),
                b"portia-exo-disposable-sandbox-v1\n",
            )?;
            if child_ws.join(".jj").is_dir() {
                let target_op_id = JjOpId::try_new(&rec.pre_turn_jj_op_id).map_err(|e| {
                    GymError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        e.to_string(),
                    ))
                })?;
                restore_local_jj_op_and_checkout(&child_ws, &target_op_id)
                    .map_err(|e| GymError::Io(std::io::Error::other(e)))?;
            }
            FlightTargetSpec::LocalWorkspace {
                workspace_root: child_ws,
                prompt: prompt.clone(),
                base_git_rev: base_git_rev.clone(),
                test_cmd: test_cmd.clone(),
            }
        }
        FlightTargetSpec::DeepSweContainer {
            manifest_json,
            task,
            container_id,
            deepswe_tasks_dir,
            test_cmd,
            ..
        } => {
            let (child_cid, committed_img, guard) = fork_deepswe_container_at_op(
                task,
                container_id,
                &branch_id,
                &rec.pre_turn_jj_op_id,
            )
            .await?;
            forked_container_id = Some(child_cid.clone());
            container_guard_opt = Some(guard);
            FlightTargetSpec::DeepSweContainer {
                manifest_json: manifest_json.clone(),
                task: task.clone(),
                container_id: child_cid,
                deepswe_tasks_dir: deepswe_tasks_dir.clone(),
                test_cmd: test_cmd.clone(),
                ephemeral_fork_image: Some(committed_img),
            }
        }
    };

    let mut child_state = state.clone();
    child_state.flight_id.clone_from(&branch_id);
    child_state.run_dir.clone_from(&branch_run_dir);
    child_state.kv_slot_prefix = child_kv_prefix;
    child_state.target = child_target;
    child_state.status = FlightStatusKind::Paused;
    child_state.last_pause_reason = None;
    child_state.root_epistemic = restored_ep_state.epistemic.clone();
    child_state.root_context_tree = restored_ep_state.context_tree.clone();
    child_state.persisted_root_state = Some(restored_ep_state);
    child_state.persisted_scheduler_state = None;
    child_state
        .persisted_jj_checkpoints
        .retain(|&t, _| t.0 < rec.turn_id.0);
    child_state
        .turn_records
        .retain(|r| r.global_step < rec.global_step);
    child_state
        .turn_checkpoints
        .retain(|c| c.global_step < target_step);
    child_state.branches.clear();
    let child_deck = GymTraceDeck::open(
        Some(&child_state.turns_jsonl_path()),
        Some(&child_state.sqlite_db_path()),
    )
    .await?;
    let started_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(0));
    child_deck
        .begin_episode(&ExoEpisodeRow {
            episode_id: child_state.flight_id.clone(),
            task_id: child_state.target.task_id().to_string(),
            model: child_state.model.clone(),
            suite: child_state.arm.as_str().to_string(),
            base_git_rev: child_state.target.base_git_rev().to_string(),
            base_seed: child_state.seed,
            started_unix_ms,
            turns_executed: u32::try_from(child_state.turn_records.len()).unwrap_or(0),
            final_posture: None,
            reward: None,
            verdict: None,
        })
        .await?;
    for inherited_rec in &child_state.turn_records {
        child_deck
            .record_turn(&child_state.flight_id, inherited_rec)
            .await?;
    }
    if !child_state.turn_records.is_empty() {
        let parent_read =
            portia_compiler::inkling::resolve_d1_bundle_read_paths(&state.bundle_dir());
        if parent_read.states_safetensors.is_file() {
            let child_bdir = child_state.bundle_dir();
            std::fs::create_dir_all(&child_bdir)?;
            let child_st = child_bdir.join("states.safetensors");
            std::fs::copy(&parent_read.states_safetensors, &child_st)?;
            let _ = portia_compiler::inkling::d1_bundle::truncate_d1_states_safetensors_to_anchors(
                &child_st,
                child_state.turn_records.len(),
            );
        }
    }
    let _ = ensure_materialized_d1_bundle_for_flight(&child_state)?;
    child_state.save_atomic()?;

    if let Some(mut guard) = container_guard_opt {
        guard.disarm();
    }

    let restored_op = JjOpId::try_new(&rec.pre_turn_jj_op_id).unwrap_or_else(|_| {
        JjOpId::try_new("0").expect("`0` is a valid JjOpId")
    });
    let branch_rec = FlightBranchRecord {
        branch_id,
        forked_at_turn: target_step,
        restored_jj_op_id: restored_op,
        child_kv_slot: child_root_slot,
        branch_run_dir,
        child_container_id: forked_container_id,
    };
    state.branches.push(branch_rec.clone());
    state.save_atomic()?;
    Ok(branch_rec)
}

async fn run_guest_test_cmd<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    cmd_str: &str,
) -> Result<bool, GymError> {
    let reply = sandbox
        .exec_active_guest_op(GuestOp::BashCommand(GuestBashRequest {
            cmd: cmd_str.to_string(),
            cwd: ".".to_string(),
            env: sandbox.active_wired_env(),
            timeout_ms: GUEST_TEST_CMD_TIMEOUT_MS,
            turn_index: 0,
            max_inline_lines: 32,
            preview_edge_lines: 16,
        }))
        .await?;
    Ok(matches!(
        reply,
        GuestOpReply::CommandDone(out) if out.exit_code == Some(0) && !out.timed_out
    ))
}

/// Receipt returned by `portia-lab flight deflate --at <selector|bisect> --k <4>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightDeflateReceipt {
    pub target_turn: GlobalStep,
    pub resolution: DeflateTurnResolution,
    pub bisected_hops: Option<usize>,
    pub mining: SiblingMiningReceipt,
    pub vault_anchors_parquet: PathBuf,
}

/// Run `O(log_2 M)` `jj` milestone bisect (when `selector == DeflateSelector::MilestoneBisect`) +
/// `Visit-41` QR-deflated sibling mining (`k` siblings, `stem_tokens = 32`, real `Visit41WhiteningSpec`)
/// inside the active guest workspace/container (`0` host `/app` shell!), and append
/// `(Sibling_Pass ⊥ Sibling_Fail)` `k_div` rows into `vault_dir` (`Phenomenon Vault`).
#[allow(clippy::too_many_arguments)]
pub async fn deflate_flight_at_turn_or_bisect<P, W>(
    state: &mut FlightSessionState,
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    selector: &DeflateSelector,
    k_siblings: usize,
    workspace_test_cmd: Option<&str>,
    vault_dir_override: Option<&Path>,
    phenomenon_tag: Option<&str>,
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Result<FlightDeflateReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
{
    let eff_test_cmd = workspace_test_cmd
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| state.target.test_cmd().map(str::to_owned));

    let (target_rec, resolution) = match selector {
        DeflateSelector::MilestoneBisect => {
            let Some(ref cmd_for_bisect) = eff_test_cmd else {
                return Err(GymError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bisect / local --verify requires --test-cmd <CMD>",
                )));
            };
            let milestones = extract_jj_milestones_from_turns(&state.turn_records);
            let res = if milestones.is_empty() {
                let last_step = GlobalStep::new(
                    state.turn_records.last().map_or(0, |r| r.global_step),
                );
                DeflateTurnResolution::BisectedTailFallback {
                    step: last_step,
                    probes_executed: 0,
                }
            } else {
                let bisect_cmd = cmd_for_bisect.clone();
                let bisect_out =
                    bisect_jj_milestones(sandbox, &milestones, async |sb, _node| {
                        run_guest_test_cmd(sb, &bisect_cmd).await
                    })
                    .await?;
                match bisect_out.first_failing_milestone {
                    Some(m) => DeflateTurnResolution::BisectedFirstFailure {
                        step: GlobalStep::new(m.global_step),
                        probes_executed: bisect_out.probes_executed,
                    },
                    None => DeflateTurnResolution::BisectedTailFallback {
                        step: GlobalStep::new(
                            milestones.last().map_or(0, |m| m.global_step),
                        ),
                        probes_executed: bisect_out.probes_executed,
                    },
                }
            };
            let rec = resolve_flight_turn_selector(
                state,
                &FlightTurnSelector::GlobalStep(res.step()),
            )?
            .clone();
            (rec, res)
        }
        DeflateSelector::ExplicitTurn(turn_sel) => {
            let rec = resolve_flight_turn_selector(state, turn_sel)?.clone();
            let res = DeflateTurnResolution::ExplicitTurn {
                step: GlobalStep::new(rec.global_step),
            };
            (rec, res)
        }
    };
    ensure_root_turn_for_flight_action("deflate", &target_rec)?;

    let target_step = GlobalStep::new(target_rec.global_step);
    let ckpt_opt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == target_step)
        .cloned();

    let pre_tree = truncate_context_tree_before_turn(&state.root_context_tree, target_rec.turn_id);
    let pre_state = ckpt_opt
        .as_ref()
        .and_then(|c| c.pre_turn_episode_state.clone())
        .unwrap_or_else(|| ExoEpisodeState::new(state.root_epistemic.clone(), pre_tree.clone()));

    let baseline_tokens = ckpt_opt
        .as_ref()
        .map(|c| c.emitted_tokens.clone())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            extract_single_turn_tokens_from_tree(&state.root_context_tree, target_rec.turn_id)
                .map(|(_, toks)| toks)
        })
        .unwrap_or_default();

    let root_slot = state.root_kv_slot();
    worker.select_kv_slot(root_slot.as_str());
    let pre_snap = ckpt_opt
        .and_then(|c| c.pre_turn_snapshot_id)
        .unwrap_or_else(|| SnapshotId::new(format!("{root_slot}_pre_t{}", target_rec.turn_id.0)));
    let prefix_tokens = flatten_token_tape(&pre_state.context_tree).total_tokens;

    let vault_dir = vault_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| state.bundle_dir());
    std::fs::create_dir_all(&vault_dir)?;

    let pre_epistemic = pre_state.epistemic.clone();
    let test_cmd_owned = eff_test_cmd;
    let mining = mine_visit41_siblings_at_turn_with_vault(
        sandbox,
        worker,
        &pre_state,
        target_rec.turn_id,
        &target_rec.pre_turn_jj_op_id,
        &pre_snap,
        prefix_tokens,
        &baseline_tokens,
        k_siblings.max(1),
        state.seed,
        &Visit41WhiteningSpec::default(),
        tokenizer_harness,
        Some(&vault_dir),
        async |sb, _sib_idx, _ch, call_opt, _payload, outcome_opt| {
            if let Some(ref cmd_str) = test_cmd_owned {
                return run_guest_test_cmd(sb, cmd_str).await;
            }
            Ok(is_verified_nonempty_diff_sibling_outcome(
                &pre_epistemic,
                call_opt.as_ref(),
                outcome_opt.as_ref(),
            ))
        },
    )
    .await?;

    let parent_aid = target_rec
        .visit41_anchor_id
        .or_else(|| Some(i64::from(target_rec.global_step)));
    let bundle_paths = append_mined_siblings_to_phenomenon_vault(
        &vault_dir,
        &state.flight_id,
        state.target.task_id(),
        state.arm,
        parent_aid,
        phenomenon_tag,
        &mining,
    )?;

    Ok(FlightDeflateReceipt {
        target_turn: target_step,
        resolution,
        bisected_hops: resolution.bisected_probes(),
        mining,
        vault_anchors_parquet: bundle_paths.anchors_parquet,
    })
}

/// Receipt returned by `portia-lab flight xray --at <selector>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightXrayReceipt {
    pub target_turn: GlobalStep,
    pub sidecar_source: PathBuf,
    pub cards: Vec<PathBuf>,
    pub ekg_png: PathBuf,
}

/// Capture reset-clean single-turn `visit48` activations (prefilling `0..L_pre` via
/// `prefill_token_batches` over `flatten_token_tape(&pre_tree).spans` so `FramedWireTokens`,
/// `CartridgeBank`s, and `position_ids` are `100%` exact!) and render all `.png` plates.
pub fn xray_flight_at_turn<W: WorkerTransport + ?Sized>(
    state: &FlightSessionState,
    mut worker_opt: Option<&mut W>,
    selector: &FlightTurnSelector,
    skeleton_override: Option<&Path>,
    include_gate1: bool,
    out_dir_override: Option<&Path>,
) -> Result<FlightXrayReceipt, GymError> {
    let rec = resolve_flight_turn_selector(state, selector)?;
    ensure_root_turn_for_flight_action("xray", rec)?;
    let target_step = GlobalStep::new(rec.global_step);

    let out_dir = out_dir_override.map_or_else(
        || state.xrays_dir().join(format!("t{}", rec.global_step)),
        Path::to_path_buf,
    );
    std::fs::create_dir_all(&out_dir)?;

    let mut sidecar_input_path: Option<PathBuf> = None;
    if let Some(ref mut w) = worker_opt {
        if let Some((turn_spans, _)) =
            extract_single_turn_tokens_from_tree(&state.root_context_tree, rec.turn_id)
        {
            let cap_slot = format!("{}_xray_cap_t{}", state.kv_slot_prefix, rec.global_step);
            w.select_kv_slot(&cap_slot);
            let _ = w.reset_session();

            let pre_tree = state
                .turn_checkpoints
                .iter()
                .find(|c| c.global_step == target_step)
                .and_then(|c| c.pre_turn_episode_state.as_ref())
                .map(|ep| ep.context_tree.clone())
                .unwrap_or_else(|| {
                    truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id)
                });
            let _ = prefill_context_tree_spans(*w, &pre_tree)?;

            let target_st = out_dir.join(format!("t{}.visit48.safetensors", rec.global_step));
            let visits: Vec<VisitStepIndex> = (0usize..48).map(VisitStepIndex::new).collect();
            let replay_spans = pen_spans_to_replay_spans(&turn_spans);
            if let Ok(cap_out) = w.capture_visit48_sidecar(target_st, visits, replay_spans, 16) {
                if cap_out.output_safetensors_path.is_file() {
                    sidecar_input_path = Some(cap_out.output_safetensors_path);
                }
            }
            let _ = w.drop_kv_slot(&cap_slot);
        }
    }

    let bundle_dir = ensure_materialized_d1_bundle_for_flight(state)?;
    let use_d1_filter = sidecar_input_path.is_none();
    let effective_sidecar = sidecar_input_path.unwrap_or_else(|| bundle_dir.clone());

    let wb = locate_workbench_script()?;
    let py = resolve_default_worker_python(Some(&wb));
    let mut cmd = std::process::Command::new(&py);
    cmd.arg(&wb).args([
        "visit48-xray",
        "--sidecar",
        &effective_sidecar.to_string_lossy(),
        "--out-dir",
        &out_dir.to_string_lossy(),
    ]);
    if use_d1_filter {
        cmd.args(["--turn-id", &rec.global_step.to_string()]);
    }
    if include_gate1 {
        cmd.arg("--include-gate1");
    }
    if let Some(ref cart) = state.cartridge {
        if cart.is_file() {
            cmd.args(["--cartridge", &cart.to_string_lossy()]);
        }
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
            "`visit48-xray` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ))));
    }
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let cards: Vec<PathBuf> = parsed
        .get("cards")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default();

    let ekg_png = render_flight_ekg(state, skeleton_override, None)?;
    Ok(FlightXrayReceipt {
        target_turn: target_step,
        sidecar_source: effective_sidecar,
        cards,
        ekg_png,
    })
}

/// Flush all `D1` Parquet/safetensors files, finalize `@` to Git HEAD, export clean atomic
/// `model.patch` + `vcs_replay.jj.tar.gz`, tear down warm container & `kv_slot`s, optionally verify
/// (via `verifier_image` or `InProcessGuestPort` `GuestOp::BashCommand`, failing closed when
/// `--verify` lacks `--test-cmd`), seal `GymTraceDeck::finish_episode`, backfill `h0_pass` in
/// `anchors.parquet`, and emit a complete [`GymEpisodeForensicPacket`].
pub async fn stop_flight_session<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    container_sandbox: Option<Arc<JjSandbox<ContainerGuestClient>>>,
    mut worker_opt: Option<&mut W>,
    verify: bool,
    deepswe_tasks_dir_override: Option<&Path>,
    out_json_opt: Option<&Path>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    if verify {
        if let FlightTargetSpec::LocalWorkspace { test_cmd, .. } = &state.target {
            if test_cmd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                return Err(GymError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "bisect / local --verify requires --test-cmd <CMD>",
                )));
            }
        }
    }

    let bundle_dir = ensure_materialized_d1_bundle_for_flight(state)?;
    let patch_path = state.model_patch_path();

    let mut ephemeral_fork_image_to_rm: Option<String> = None;
    let finalizer = match &state.target {
        FlightTargetSpec::LocalWorkspace {
            workspace_root,
            base_git_rev,
            ..
        } => {
            if workspace_root.join(".jj").is_dir() {
                let disposable = DisposableSandboxDir::open_existing(workspace_root).map_err(|detail| {
                    GymError::ExoHarness(portia_exo::HarnessInternalError::InvalidStateTransition {
                        detail,
                    })
                })?;
                let port = InProcessGuestPort::new(disposable);
                let _ = port
                    .exec_guest_op(GuestOp::Vcs(VcsGuestOp::FinalizeToGitHead))
                    .await;
            }
            GymEpisodeFinalizer::new(
                state.target.task_id(),
                "",
                base_git_rev.as_str(),
                &patch_path,
            )
            .with_local_workspace(workspace_root)
        }
        FlightTargetSpec::DeepSweContainer {
            task,
            container_id,
            ephemeral_fork_image,
            ..
        } => {
            ephemeral_fork_image_to_rm = ephemeral_fork_image.clone();
            let mut fin = GymEpisodeFinalizer::new(
                &task.task_id,
                container_id.as_str(),
                task.base_git_rev.as_deref().unwrap_or(""),
                &patch_path,
            )
            .with_workdir(&task.workdir);
            if let Some(sb) = container_sandbox {
                fin = fin.with_sandbox(sb);
            }
            fin
        }
    };

    let patch_receipt = finalizer.finalize_shielded().await?;

    if let Some(img_id) = ephemeral_fork_image_to_rm {
        let _ = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new("docker")
                .args(["image", "rm", "-f", img_id.trim()])
                .kill_on_drop(true)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await;
    }

    if let Some(ref mut w) = worker_opt {
        cleanup_episode_kv_slots(*w, Some(&state.kv_slot_prefix), &state.turn_records);
    }

    let verifier_receipt = if verify {
        match &state.target {
            FlightTargetSpec::DeepSweContainer {
                task,
                deepswe_tasks_dir,
                ..
            } => {
                let eff_dir = deepswe_tasks_dir_override.or(deepswe_tasks_dir.as_deref());
                let verifier_spec = task.held_out_verifier_spec();
                Some(
                    run_separate_verifier_container_with_tasks_dir(
                        &verifier_spec,
                        &patch_receipt.patch_path,
                        eff_dir,
                    )
                    .await?,
                )
            }
            FlightTargetSpec::LocalWorkspace {
                workspace_root,
                test_cmd,
                ..
            } => {
                let cmd_str = test_cmd
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        GymError::Io(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "bisect / local --verify requires --test-cmd <CMD>",
                        ))
                    })?;
                let started = std::time::Instant::now();
                let disposable = DisposableSandboxDir::open_existing(workspace_root).map_err(|detail| {
                    GymError::ExoHarness(portia_exo::HarnessInternalError::InvalidStateTransition {
                        detail,
                    })
                })?;
                let guest_port = InProcessGuestPort::new(disposable);
                let reply = guest_port
                    .exec_guest_op(GuestOp::BashCommand(GuestBashRequest {
                        cmd: cmd_str.to_string(),
                        cwd: ".".to_string(),
                        env: std::collections::BTreeMap::new(),
                        timeout_ms: GUEST_TEST_CMD_TIMEOUT_MS,
                        turn_index: 0,
                        max_inline_lines: 128,
                        preview_edge_lines: 32,
                    }))
                    .await?;
                let (passed, exit_code, out_tail, err_tail) = match reply {
                    GuestOpReply::CommandDone(exec_out) => (
                        exec_out.exit_code == Some(0) && !exec_out.timed_out,
                        exec_out.exit_code,
                        exec_out.stdout,
                        exec_out.stderr,
                    ),
                    other => (false, None, format!("unexpected reply: {other:?}"), String::new()),
                };
                Some(GymVerifierReceipt {
                    task_id: state.target.task_id().to_string(),
                    verdict: if passed {
                        GymVerifierVerdict::Passed
                    } else {
                        GymVerifierVerdict::Failed
                    },
                    reward: if passed { 1.0 } else { 0.0 },
                    exit_code,
                    duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(0),
                    verifier_stdout_tail: out_tail,
                    verifier_stderr_tail: err_tail,
                })
            }
        }
    } else {
        None
    };

    let turns_executed = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);
    let trace_deck =
        GymTraceDeck::open(Some(&state.turns_jsonl_path()), Some(&state.sqlite_db_path())).await?;
    let (reward_opt, verdict_str) = match &verifier_receipt {
        Some(vr) => (
            Some(vr.reward),
            Some(match vr.verdict {
                GymVerifierVerdict::Passed => "passed",
                GymVerifierVerdict::Failed => "failed",
            }),
        ),
        None => (None, None),
    };
    trace_deck
        .finish_episode(
            &state.flight_id,
            turns_executed,
            state.root_epistemic.posture,
            reward_opt,
            verdict_str,
        )
        .await?;

    if let Some(ref vr) = verifier_receipt {
        let h0_pass = vr.verdict == GymVerifierVerdict::Passed;
        let _ = backfill_episode_h0_pass_parquet(
            &bundle_dir,
            Some(state.target.task_id()),
            Some(&state.flight_id),
            h0_pass,
        )?;
    }

    let mut packet = build_gym_forensic_packet(
        state.target.task_id(),
        turns_executed,
        state.root_epistemic.clone(),
        patch_receipt,
        verifier_receipt,
        None,
    );
    if let Some(ref ps) = state.persisted_scheduler_state {
        packet.initial_root_episode_state = Some(ps.initial_root_episode_state.clone());
        let mut tapes = std::collections::BTreeMap::new();
        for (nid, pn) in &ps.nodes {
            tapes.insert(nid.actor_id().clone(), pn.replay_tape.clone());
        }
        if let Some(rt) = tapes.get(ps.root_id.actor_id()).cloned() {
            packet.replay_tape = Some(rt.clone());
            packet.root_replay_tape = Some(rt);
        }
        packet.episode_replay_tapes = tapes;
    }
    packet.actor_turn_records = state.turn_records.clone();

    state.status = FlightStatusKind::Stopped;
    state.keep_warm = false;
    state.save_atomic()?;

    if let Some(out_p) = out_json_opt {
        write_json_atomic_persist(out_p, &packet)
            .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    }
    Ok(packet)
}
