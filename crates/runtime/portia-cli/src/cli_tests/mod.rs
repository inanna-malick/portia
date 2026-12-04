use crate::*;
use portia_compiler::cartridge_compile::{MountTarget, PipeSlotObligationSpec, SlotRange};
use portia_core::{CartridgeBank, Mode, MountPolicy};
use std::path::Path;

mod dispatch;
#[cfg(feature = "tui")]
mod interactive;
mod session;

pub(super) fn quantize_f64_to_bf16_f64(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

pub(super) fn spawn_test_stdio_worker_for_turns(
    turns: &[(Mode, &str, &str)],
) -> StdioQwenWorkerClient {
    let mut py_turns = Vec::with_capacity(turns.len());
    for (mode, plan, payload) in turns {
        let mode_tid = 100;
        let mode_piece = format!(" {}", mode.as_str());
        let plan_piece = format!(" {}\n", plan.trim());
        let close_tag = mode.route_tag().close_tag();
        let payload_piece = format!("{}\n{}", payload.trim(), close_tag);
        py_turns.push(serde_json::json!([
            [mode_tid, mode_piece],
            [60, "]"],
            [1001, plan_piece],
            [2001, payload_piece],
        ]));
    }
    let turns_json = serde_json::to_string(&py_turns).unwrap();
    let py_code = format!(
        r#"import json, sys
turns = json.loads({turns_json:?})
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill"):
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "generate_raw_tokens":
        resp = {{"status": "unknown_op", "op": "generate_raw_tokens"}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}}
    elif op == "sample_token":
        if turn_idx >= len(turns):
            resp = {{"status": "error", "message": "exhausted test worker turns"}}
        else:
            tid, piece = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#
    );
    let script_file = tempfile::Builder::new()
        .prefix("portia_test_worker_")
        .suffix(".py")
        .tempfile()
        .unwrap();
    let (_, script_path) = script_file.keep().unwrap();
    std::fs::write(&script_path, py_code).unwrap();
    let cmd = format!("python3 {:?}", script_path);
    StdioQwenWorkerClient::spawn_shell(&cmd).unwrap()
}

/// Write a deterministic 6-mode (`Probe, Read, Ask, Write, Result, Abstain`) Layer-22 capture
/// fixture with explicit [`PipeSlotObligationSpec`] records on `OrientTrunk`.
pub(super) fn write_test_capture_json(path: &Path) {
    let d = 16usize;
    let modes = Mode::ALL;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(modes.len() * 2 + 4);

    for (m_idx, _) in modes.iter().enumerate() {
        for sample in 0..2 {
            let mut r = vec![0.0; d];
            r[0] = 2.0;
            r[1..7].fill(-0.55);
            r[1 + m_idx] = 2.8;
            r[7] = -0.8;
            r[8] = if sample == 0 { 0.08 } else { -0.08 };
            rows.push(r.into_iter().map(quantize_f64_to_bf16_f64).collect());
        }
    }
    for bg_idx in 0..4 {
        let mut r = vec![0.0; d];
        r[0] = 2.0;
        r[1..7].fill(-1.2);
        r[7] = 1.8 - 0.1 * (bg_idx as f64);
        r[8] = -0.2 - 0.03 * (bg_idx as f64);
        rows.push(r.into_iter().map(quantize_f64_to_bf16_f64).collect());
    }

    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| quantize_f64_to_bf16_f64(v * 4.0)).collect())
        .collect();

    let bg_indices: Vec<usize> = (12..16).collect();
    let obligations: Vec<PipeSlotObligationSpec> = modes
        .iter()
        .enumerate()
        .map(|(m_idx, &mode)| {
            let pos = vec![2 * m_idx, 2 * m_idx + 1];
            let neg: Vec<usize> = (0..12).filter(|&i| i / 2 != m_idx).collect();
            let mut v_target = vec![0.0; d];
            v_target[9 + m_idx] = 1.0;
            PipeSlotObligationSpec {
                organ: None,
                readout_contrast: None,
                obligation_id: format!("orient_{}", mode.typed_name().to_ascii_lowercase()),
                mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
                expected_mode: Some(mode),
                layer: portia_core::LayerIndex::new(22),
                slots: SlotRange::pair(m_idx),
                positive_prompt_indices: pos,
                negative_prompt_indices: neg,
                background_prompt_indices: bg_indices.clone(),
                v_target,
                theta_rad: 0.65,
                gate_target: 3.4,
                gate_neg_target: -8.0,
            }
        })
        .collect();

    let spec = serde_json::json!({
        "status": "activations",
        "activations": {
            "22": rows
        },
        "residuals": {
            "22": residuals
        },
        "obligations": obligations,
    });
    std::fs::write(path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
}

pub(super) fn make_test_session_event(
    mode: Mode,
    payload: &str,
    action: portia_core::relay::TypedTurnAction,
    ok: bool,
    rows_affected: usize,
) -> SessionEvent {
    SessionEvent {
        mode,
        route: mode.route_tag(),
        thinking: String::new(),
        plan: "test plan".to_string(),
        payload: payload.to_string(),
        action,
        observation: if ok {
            let tv = std::collections::BTreeMap::new();
            let wc = portia_core::WriteConfirmState::Ready;
            match mode {
                Mode::Probe => {
                    DriverObservation::ok_probe("ev-test", 0, tv, Vec::new(), Vec::new(), wc, "-- (0 tables)".into())
                        .with_rows_affected(rows_affected)
                }
                Mode::Read => DriverObservation::ok_read(
                    "ev-test",
                    0,
                    tv,
                    vec!["id".into()],
                    (0..rows_affected)
                        .map(|id| vec![serde_json::json!(id)])
                        .collect(),
                    None,
                    wc,
                ),
                Mode::Write => DriverObservation::ok_committed_write(
                    "ev-test",
                    tv,
                    None,
                    wc,
                    portia_sql::WriteCommitReceipt {
                        op: None, target_table: None, db_version_before: 0, db_version_after: u64::from(rows_affected > 0),
                        rows_affected, effect_coverage: Default::default(), mutated_tables: Default::default(),
                    },
                ),
                Mode::Ask => DriverObservation::ok_ask(
                    "ev-test",
                    0,
                    tv,
                    Vec::new(),
                    Vec::new(),
                    rows_affected,
                    None,
                    portia_sql::AskUserReply::YieldedToUser,
                    wc,
                ),
                Mode::Result | Mode::Abstain => {
                    DriverObservation::ok_terminal("ev-test", mode, 0, tv, None, wc)
                        .with_rows_affected(rows_affected)
                }
            }
        } else {
            DriverObservation::domain_err(
                "ev-test",
                mode,
                0,
                std::collections::BTreeMap::new(),
                "domain_error",
                None,
                portia_core::WriteConfirmState::Ready,
            )
            .with_rows_affected(rows_affected)
        },
        ask_widget: None,
    }
}
