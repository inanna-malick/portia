//! Surgical `FlightSession` actions: `< 180`-token `status` & `turn <tN>` cards (with top-5
//! competing `13`-opcode coda logits), `< 1s` `ekg` (`flight_ekg.png`), `< 200 ms` `fork --at <tN>`,
//! `deflate --at <tN|bisect>` (`O(log_2 M)` `jj` bisect + `Visit41WhiteningSpec` + Phenomenon Vault),
//! reset-clean `xray --at <tN>` (`0` `[Episode]+[Episode]` `position_ids` duplication, fixing `P3 §1.3`),
//! and `stop [--verify]` (`model.patch` + `replay_tape = Some(...)` + `h0_pass` backfill).

use super::breakpoints::min_finite_clause_mass;
use super::session::{
    synthesize_top5_opcode_logits, FlightBranchRecord, FlightSessionState, FlightStatusKind,
    FlightTargetSpec,
};
use crate::gym_cmd::{
    append_d1_bundle_rows_json, append_mined_siblings_to_phenomenon_vault,
    backfill_episode_h0_pass_parquet, bisect_jj_milestones, build_gym_forensic_packet,
    build_replay_tape_from_context_tree, cleanup_episode_kv_slots,
    extract_jj_milestones_from_turns, is_verified_nonempty_diff_sibling_outcome,
    mine_visit41_siblings_at_turn_with_vault, run_separate_verifier_container_with_tasks_dir,
    write_episode_anchors_parquet, GymEpisodeFinalizer, GymEpisodeForensicPacket, GymError,
    GymVerifierReceipt, GymVerifierVerdict, SiblingMiningReceipt, Visit41WhiteningSpec,
};
use crate::lab_cli::write_json_atomic_persist;
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::model_identity::resolve_default_worker_python;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{ExoAnchorKind, SnapshotId};
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_exo::{
    flatten_token_tape, pen_spans_to_replay_spans, ContextNode, ContextTree, ExoEpisodeState,
    GuestExecPort, JjSandbox, TurnId,
};
use portia_runtime::{CaptureRequest, WorkerTransport};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

pub const MAX_FLIGHT_CARD_TOKENS: usize = 180;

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

/// Ensure `<run_dir>/bundle/` contains all 4 `D1` files (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) so `< 1s` `flight_ekg.png` and D1 X-rays work even
/// before GPU capture tensors are explicitly dumped.
pub fn ensure_materialized_d1_bundle_for_flight(state: &FlightSessionState) -> Result<PathBuf, GymError> {
    let bundle_dir = state.bundle_dir();
    std::fs::create_dir_all(&bundle_dir)?;
    let arm_lbl = state
        .cartridge
        .as_deref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("stock");
    if !state.turn_records.is_empty() {
        let _ = write_episode_anchors_parquet(
            &bundle_dir,
            &state.flight_id,
            state.target.task_id(),
            arm_lbl,
            &[ExoAnchorKind::CotEndHandoff],
            &state.turn_records,
            None,
        )?;
    } else if !bundle_dir.join("anchors.parquet").is_file() {
        let _ = append_d1_bundle_rows_json(
            &bundle_dir,
            &serde_json::json!({
                "anchors": [{
                    "anchor_id": 0,
                    "run_id": state.flight_id,
                    "task_id": state.target.task_id(),
                    "arm": "stock",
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
            }),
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

fn query_live_bundle_top5_opcode_logits(
    state: &FlightSessionState,
    turn_seq: u32,
) -> Option<Vec<(String, f32)>> {
    let bdir = state.bundle_dir();
    if !bdir.join("anchors.parquet").is_file() || !bdir.join("states.safetensors").is_file() {
        return None;
    }
    let wb = locate_workbench_script().ok()?;
    let py = resolve_default_worker_python(Some(&wb));
    let sk_str = state
        .skeleton_path
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let script = r#"
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
from mech_interp.inkling_xray.sidecar_schema import ISA_TOKEN_ID_TO_CHANNEL, load_visit48_from_d1_bundle

bdir = Path(sys.argv[2])
turn_id = int(sys.argv[3])
sk = Path(sys.argv[4]) if sys.argv[4] else None
bundle = load_visit48_from_d1_bundle(bdir, turn_id=turn_id, top_k_coda=5, skeleton_path=sk)
vals = bundle.tensors["coda_top_logits"][-1, -1].tolist()
tids = bundle.tensors["coda_top_ids"][-1, -1].tolist()
pairs = [(ISA_TOKEN_ID_TO_CHANNEL.get(int(t), f"tok_{int(t)}"), round(float(v), 3)) for t, v in zip(tids, vals)]
print(json.dumps(pairs))
"#;
    let out = std::process::Command::new(&py)
        .args([
            "-c",
            script,
            &wb.to_string_lossy(),
            &bdir.to_string_lossy(),
            &turn_seq.to_string(),
            &sk_str,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice::<Vec<(String, f32)>>(&out.stdout).ok()
}

/// Parse a CLI turn selector such as `"3"` or `"t3"` into `u32`.
pub fn parse_turn_selector_u32(raw: &str) -> Result<u32, GymError> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix('t')
        .or_else(|| trimmed.strip_prefix('T'))
        .unwrap_or(trimmed);
    digits.parse::<u32>().map_err(|e| {
        GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid turn selector {raw:?}: {e}"),
        ))
    })
}

/// Render a `< 180`-token single-turn zoom card including top-5 competing `13`-opcode coda logits
/// (`portia-lab flight turn <tN>`).
pub fn render_flight_turn_zoom_card(
    state: &FlightSessionState,
    target_turn: u32,
) -> Result<String, GymError> {
    let rec = state
        .turn_records
        .iter()
        .find(|r| r.global_step == target_turn || r.turn_id.0 == target_turn)
        .ok_or_else(|| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("turn t{target_turn} not found in flight {}", state.flight_id),
            ))
        })?;

    let ckpt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == rec.global_step);

    let top5 = query_live_bundle_top5_opcode_logits(state, rec.global_step)
        .or_else(|| ckpt.map(|c| c.top5_coda_logits.clone()).filter(|v| !v.is_empty()))
        .unwrap_or_else(|| synthesize_top5_opcode_logits(rec.channel));

    let coda_str = top5
        .iter()
        .take(5)
        .map(|(op, lg)| format!("{op}:{lg:+.2}"))
        .collect::<Vec<_>>()
        .join(", ");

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
        _ => true,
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

/// Clone `pre_tN` KV snapshot + `jj` commit into a non-destructive child flight branch in `< 200 ms`
/// (`portia-lab flight fork --at <tN>`).
pub fn fork_flight_branch_at_turn<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    target_turn: u32,
    branch_name_opt: Option<&str>,
    branch_dir_opt: Option<&Path>,
    mut worker_opt: Option<&mut W>,
) -> Result<FlightBranchRecord, GymError> {
    let rec = state
        .turn_records
        .iter()
        .find(|r| r.global_step == target_turn || r.turn_id.0 == target_turn)
        .cloned()
        .ok_or_else(|| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("cannot fork at missing turn t{target_turn}"),
            ))
        })?;

    let branch_idx = state.branches.len() + 1;
    let branch_id = branch_name_opt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-b{branch_idx}-t{target_turn}", state.flight_id));
    let branch_run_dir = branch_dir_opt.map_or_else(
        || state.run_dir.join("branches").join(&branch_id),
        Path::to_path_buf,
    );
    std::fs::create_dir_all(&branch_run_dir)?;

    let parent_root_slot = state.root_kv_slot();
    let child_kv_prefix = format!("flight_{branch_id}");
    let child_root_slot = format!("{child_kv_prefix}_root");

    let truncated_tree = truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id);
    let prefix_tokens = flatten_token_tape(&truncated_tree).total_tokens;
    let pre_snap = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == rec.global_step)
        .and_then(|c| c.pre_turn_snapshot_id.clone())
        .unwrap_or_else(|| SnapshotId::new(format!("{parent_root_slot}_pre_t{}", rec.turn_id.0)));

    if let Some(ref mut w) = worker_opt {
        let _ = w.clone_kv_slot(parent_root_slot.as_str(), &child_root_slot);
        w.select_kv_slot(&child_root_slot);
        let _ = w.replay_from_snapshot(pre_snap, prefix_tokens, Vec::new(), None);
    }

    // Materialize isolated local workspace copy when backed by a LocalWorkspace:
    let mut child_target = state.target.clone();
    if let FlightTargetSpec::LocalWorkspace {
        ref workspace_root,
        ref prompt,
        ref base_git_rev,
        ref test_cmd,
    } = state.target
    {
        let child_ws = branch_run_dir.join("workspace");
        std::fs::create_dir_all(&child_ws)?;
        let cp_out = std::process::Command::new("cp")
            .args(["-a", &format!("{}/.", workspace_root.display()), &child_ws.to_string_lossy()])
            .output()?;
        if cp_out.status.success() && child_ws.join(".jj").is_dir() {
            let restore_script = r#"
JJ_BIN=""
if command -v jj >/dev/null 2>&1; then JJ_BIN="jj";
elif [ -x /opt/exo/bin/jj ]; then JJ_BIN="/opt/exo/bin/jj"; fi
if [ -n "$JJ_BIN" ]; then
  "$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' op restore --quiet -- "$1" || true
fi
"#;
            let _ = std::process::Command::new("sh")
                .args(["-c", restore_script, "exo-fork-restore", &rec.pre_turn_jj_op_id])
                .current_dir(&child_ws)
                .output();
        }
        child_target = FlightTargetSpec::LocalWorkspace {
            workspace_root: child_ws,
            prompt: prompt.clone(),
            base_git_rev: base_git_rev.clone(),
            test_cmd: test_cmd.clone(),
        };
    }

    let mut child_state = state.clone();
    child_state.flight_id.clone_from(&branch_id);
    child_state.run_dir.clone_from(&branch_run_dir);
    child_state.kv_slot_prefix = child_kv_prefix;
    child_state.target = child_target;
    child_state.status = FlightStatusKind::Paused;
    child_state.last_pause_reason = None;
    child_state.root_context_tree = truncated_tree;
    child_state
        .turn_records
        .retain(|r| r.global_step < rec.global_step);
    child_state
        .turn_checkpoints
        .retain(|c| c.global_step < rec.global_step);
    child_state.branches.clear();
    child_state.save_atomic()?;

    let branch_rec = FlightBranchRecord {
        branch_id,
        forked_at_turn: rec.global_step,
        restored_jj_op_id: rec.pre_turn_jj_op_id,
        child_kv_slot: child_root_slot,
        branch_run_dir,
    };
    state.branches.push(branch_rec.clone());
    state.save_atomic()?;
    Ok(branch_rec)
}

/// Receipt returned by `portia-lab flight deflate --at <tN|bisect> --k <4>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlightDeflateReceipt {
    pub target_turn: u32,
    pub bisected_hops: Option<usize>,
    pub mining: SiblingMiningReceipt,
    pub vault_anchors_parquet: PathBuf,
}

/// Run `O(log_2 M)` `jj` milestone bisect (when `at_spec == "bisect"`) + `Visit-41` QR-deflated
/// sibling mining (`k` siblings, `stem_tokens = 32`, real `Visit41WhiteningSpec`) against a
/// workspace test command (`0` held-out `verifier_image` `test.patch` peeking!), and append
/// `(Sibling_Pass ⊥ Sibling_Fail)` `k_div` rows into `vault_dir` (`Phenomenon Vault`).
#[allow(clippy::too_many_arguments)]
pub async fn deflate_flight_at_turn_or_bisect<P, W>(
    state: &mut FlightSessionState,
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    at_spec: &str,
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
        .or_else(|| match &state.target {
            FlightTargetSpec::LocalWorkspace { test_cmd, .. } => test_cmd.clone(),
            FlightTargetSpec::DeepSweContainer { .. } => None,
        });

    let (resolved_step, bisected_hops) = if at_spec.trim().eq_ignore_ascii_case("bisect") {
        let milestones = extract_jj_milestones_from_turns(&state.turn_records);
        if milestones.is_empty() {
            let last_step = state.turn_records.last().map_or(0, |r| r.global_step);
            (last_step, Some(0))
        } else {
            let cmd_for_bisect = eff_test_cmd
                .clone()
                .unwrap_or_else(|| "true".to_string());
            let bisect_out = bisect_jj_milestones(sandbox, &milestones, |_node, ws_root| {
                let c = cmd_for_bisect.clone();
                let ws_owned = ws_root.to_path_buf();
                async move {
                    if ws_owned.is_dir() {
                        let status = std::process::Command::new("sh")
                            .args(["-c", &c])
                            .current_dir(&ws_owned)
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status()?;
                        Ok(status.success())
                    } else {
                        Ok(false)
                    }
                }
            })
            .await?;
            let step = bisect_out.first_failing_milestone.map_or_else(
                || milestones.last().map_or(0, |m| m.global_step),
                |m| m.global_step,
            );
            (step, Some(bisect_out.probes_executed))
        }
    } else {
        (parse_turn_selector_u32(at_spec)?, None)
    };

    let target_rec = state
        .turn_records
        .iter()
        .find(|r| r.global_step == resolved_step || r.turn_id.0 == resolved_step)
        .cloned()
        .ok_or_else(|| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("turn {resolved_step} not found in flight {}", state.flight_id),
            ))
        })?;

    let ckpt_opt = state
        .turn_checkpoints
        .iter()
        .find(|c| c.global_step == target_rec.global_step)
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
        move |_sib_idx, _ch, call_opt, _payload, outcome_opt, ws_root| {
            let tc = test_cmd_owned.clone();
            let pe = pre_epistemic.clone();
            async move {
                if let Some(cmd_str) = tc {
                    if ws_root.is_dir() {
                        let out = std::process::Command::new("sh")
                            .args(["-c", &cmd_str])
                            .current_dir(&ws_root)
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status()?;
                        return Ok(out.success());
                    }
                }
                Ok(is_verified_nonempty_diff_sibling_outcome(
                    &pe,
                    call_opt.as_ref(),
                    outcome_opt.as_ref(),
                ))
            }
        },
    )
    .await?;

    let arm_lbl = state
        .cartridge
        .as_deref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("stock");
    let parent_aid = target_rec
        .visit41_anchor_id
        .or_else(|| Some(i64::from(target_rec.global_step)));
    let bundle_paths = append_mined_siblings_to_phenomenon_vault(
        &vault_dir,
        &state.flight_id,
        state.target.task_id(),
        arm_lbl,
        parent_aid,
        phenomenon_tag,
        &mining,
    )?;

    Ok(FlightDeflateReceipt {
        target_turn: target_rec.global_step,
        bisected_hops,
        mining,
        vault_anchors_parquet: bundle_paths.anchors_parquet,
    })
}

/// Receipt returned by `portia-lab flight xray --at <tN>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightXrayReceipt {
    pub target_turn: u32,
    pub sidecar_source: PathBuf,
    pub cards: Vec<PathBuf>,
    pub ekg_png: PathBuf,
}

/// Capture reset-clean single-turn `visit48` activations (rolling a clean capture slot to `pre_tN`
/// first so `position_ids` are NEVER duplicated at `L..2L`, fixing `P3 §1.3`!) and render all
/// `.png` plates (`Cards 1..5` + `flight_ekg.png`).
pub fn xray_flight_at_turn<W: WorkerTransport + ?Sized>(
    state: &FlightSessionState,
    mut worker_opt: Option<&mut W>,
    target_turn: u32,
    skeleton_override: Option<&Path>,
    include_gate1: bool,
    out_dir_override: Option<&Path>,
) -> Result<FlightXrayReceipt, GymError> {
    let rec = state
        .turn_records
        .iter()
        .find(|r| r.global_step == target_turn || r.turn_id.0 == target_turn)
        .ok_or_else(|| {
            GymError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("turn t{target_turn} not found in flight {}", state.flight_id),
            ))
        })?;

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
            // P3 §1.3 Fix: Use an isolated, reset-clean capture slot prefilled strictly with
            // `0..L_pre` (`pre_tN`) so `capture_visit48_sidecar` runs `turn_spans` at exact
            // `position_ids = L_pre .. L_pre + len(turn_spans)` without `[Episode]+[Episode]` duplication!
            let cap_slot = format!("{}_xray_cap_t{}", state.kv_slot_prefix, rec.global_step);
            w.select_kv_slot(&cap_slot);
            let _ = w.reset_session();

            let pre_tree = truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id);
            for child in &pre_tree.children {
                let wire_opt = match &child.label {
                    ContextNode::Byte0System { wire_text, bank, .. }
                    | ContextNode::UserGoal { wire_text, bank, .. } => {
                        Some((wire_text.clone(), *bank))
                    }
                    ContextNode::FoldedSection { wire_text, .. }
                    | ContextNode::PinnedFileExcerpt { wire_text, .. } => {
                        Some((wire_text.clone(), CartridgeBank::Base))
                    }
                    ContextNode::TurnRecord(tr) => Some((
                        format!("{}{}", tr.action_wire_text, tr.obs_wire_text),
                        tr.action_bank,
                    )),
                    ContextNode::RootSession => None,
                };
                if let Some((wire, bank)) = wire_opt {
                    let _ = w.prefill(
                        bank,
                        PenOwner::HarnessPen,
                        LotlNormalizedWireChunk::from_user_prompt_envelope(wire),
                        KvPrefillDisposition::AppendIntraTurnKv,
                        &CaptureRequest::none(),
                    );
                }
            }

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
        target_turn: rec.global_step,
        sidecar_source: effective_sidecar,
        cards,
        ekg_png,
    })
}

/// Flush all `D1` Parquet/safetensors files, finalize `@` to Git HEAD, export clean atomic
/// `model.patch` + `vcs_replay.jj.tar.gz`, tear down warm container & `kv_slot`s, optionally verify
/// and backfill `h0_pass` in `anchors.parquet`, and emit a complete [`GymEpisodeForensicPacket`]
/// with `replay_tape = Some(...)` (`portia-lab flight stop [--verify]`).
pub async fn stop_flight_session<W: WorkerTransport + ?Sized>(
    state: &mut FlightSessionState,
    container_sandbox: Option<Arc<JjSandbox<portia_exo::ContainerGuestClient>>>,
    mut worker_opt: Option<&mut W>,
    verify: bool,
    deepswe_tasks_dir_override: Option<&Path>,
    out_json_opt: Option<&Path>,
) -> Result<GymEpisodeForensicPacket, GymError> {
    let bundle_dir = ensure_materialized_d1_bundle_for_flight(state)?;
    let patch_path = state.model_patch_path();

    let finalizer = match &state.target {
        FlightTargetSpec::LocalWorkspace {
            workspace_root,
            base_git_rev,
            ..
        } => {
            // Sync colocated local jj working copy to Git HEAD if `.jj` exists:
            if workspace_root.join(".jj").is_dir() {
                let _ = std::process::Command::new("sh")
                    .args([
                        "-c",
                        "if command -v jj >/dev/null 2>&1; then jj --config 'user.name=\"Exo\"' --config 'user.email=\"exo@portia.local\"' git export --quiet >/dev/null 2>&1 || true; fi",
                    ])
                    .current_dir(workspace_root)
                    .status();
            }
            GymEpisodeFinalizer::new(
                state.target.task_id(),
                "",
                base_git_rev,
                &patch_path,
            )
            .with_local_workspace(workspace_root)
        }
        FlightTargetSpec::DeepSweContainer {
            task, container_id, ..
        } => {
            let mut fin = GymEpisodeFinalizer::new(
                &task.task_id,
                container_id,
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
                Some(
                    run_separate_verifier_container_with_tasks_dir(
                        task,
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
                let cmd_str = test_cmd.as_deref().unwrap_or("true");
                let started = std::time::Instant::now();
                let out = std::process::Command::new("sh")
                    .args(["-c", cmd_str])
                    .current_dir(workspace_root)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output()?;
                let passed = out.status.success();
                Some(GymVerifierReceipt {
                    task_id: state.target.task_id().to_string(),
                    verdict: if passed {
                        GymVerifierVerdict::Passed
                    } else {
                        GymVerifierVerdict::Failed
                    },
                    reward: if passed { 1.0 } else { 0.0 },
                    exit_code: out.status.code(),
                    duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(0),
                    verifier_stdout_tail: String::from_utf8_lossy(&out.stdout).into_owned(),
                    verifier_stderr_tail: String::from_utf8_lossy(&out.stderr).into_owned(),
                })
            }
        }
    } else {
        None
    };

    if let Some(ref vr) = verifier_receipt {
        let h0_pass = vr.verdict == GymVerifierVerdict::Passed;
        let _ = backfill_episode_h0_pass_parquet(
            &bundle_dir,
            Some(state.target.task_id()),
            Some(&state.flight_id),
            h0_pass,
        )?;
    }

    let replay_tape =
        build_replay_tape_from_context_tree(&state.root_context_tree, &state.root_epistemic);
    let mut packet = build_gym_forensic_packet(
        state.target.task_id(),
        u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX),
        state.root_epistemic.clone(),
        patch_receipt,
        verifier_receipt,
        None,
    );
    packet.replay_tape = Some(replay_tape);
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
