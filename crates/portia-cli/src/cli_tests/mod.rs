use crate::*;
use portia_core::pocket_dsl::canonical_compile_fixture_row_states;
use portia_core::Mode;
use std::path::Path;

#[cfg(feature = "tui")]
mod ask_pathway_tests;
mod batch_warm_worker_tests;
mod cli_dispatch_tests;
mod compile_bundle_tests;
mod driver_sql_tests;
mod error_and_regime_guard_tests;
#[cfg(feature = "tui")]
mod repl_slash_tests;
#[cfg(feature = "tui")]
mod confirm_coroutine_tests;
#[cfg(feature = "tui")]
mod confirm_xhard_tests;
#[cfg(feature = "tui")]
mod tui_ooda_wrap_tests;
#[cfg(feature = "tui")]
mod tui_render_tests;
mod worker_session_tests;
#[cfg(feature = "tui")]
mod worker_stateful_tests;

pub(super) fn quantize_f64_to_bf16_f64(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

pub(super) fn spawn_test_stdio_worker_for_turns(
    turns: &[(Mode, &str, &str)],
) -> StdioQwenWorkerClient {
    let mut py_turns = Vec::with_capacity(turns.len());
    for (mode, plan, payload) in turns {
        let mode_tid = mode.qwen35_first_token_id();
        let mode_piece = format!(" {}", mode.as_str());
        let plan_piece = format!("{}\n", plan.trim());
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
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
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

pub(super) fn write_test_capture_json(path: &Path) {
    let d = 16usize;
    let row_states = canonical_compile_fixture_row_states();
    let fork_count = row_states.iter().filter(|s| s.is_some()).count().max(1);
    let bg_start = 1 + fork_count.min(d.saturating_sub(3).max(1));
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(row_states.len());
    let mut fork_ordinal = 0usize;
    let mut bg_ordinal = 0usize;

    for state_opt in &row_states {
        let mut r = vec![0.0; d];
        r[0] = 2.0;
        if state_opt.is_some() {
            let decision_end = bg_start.min(d);
            if decision_end > 1 {
                r[1..decision_end].fill(-0.45);
            }
            let active_coord = 1 + (fork_ordinal % (bg_start.saturating_sub(1).max(1)));
            if active_coord < d {
                r[active_coord] = 2.6;
            }
            let bg_end = d.saturating_sub(1);
            if bg_end > bg_start {
                r[bg_start..bg_end].fill(-0.8);
            }
            if d > 1 {
                r[d - 1] = 0.1 + 0.01 * (fork_ordinal as f64);
            }
            fork_ordinal += 1;
        } else {
            let decision_end = bg_start.min(d);
            if decision_end > 1 {
                r[1..decision_end].fill(-1.1);
            }
            let bg_span = d.saturating_sub(1).saturating_sub(bg_start).max(1);
            let bg_end = d.saturating_sub(1);
            if bg_end > bg_start {
                r[bg_start..bg_end].fill(-0.3);
            }
            let bg_coord = bg_start + (bg_ordinal % bg_span);
            if bg_coord < d {
                r[bg_coord] = 1.8;
            }
            if d > 1 {
                r[d - 1] = -0.2 - 0.02 * (bg_ordinal as f64);
            }
            bg_ordinal += 1;
        }
        rows.push(r.into_iter().map(quantize_f64_to_bf16_f64).collect());
    }

    let residuals: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&v| quantize_f64_to_bf16_f64(v * 4.0)).collect())
        .collect();
    let spec = serde_json::json!({
        "status": "activations",
        "activations": {
            "22": rows
        },
        "residuals": {
            "22": residuals
        },
        "row_states": row_states,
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
        plan: "test plan".to_string(),
        payload: payload.to_string(),
        action,
        observation: if ok {
            let tv = std::collections::BTreeMap::new();
            let wc = portia_core::WriteConfirmState::Ready;
            match mode {
                Mode::Probe => {
                    DriverObservation::ok_probe("ev-test", 0, tv, Vec::new(), Vec::new(), wc)
                        .with_rows_affected(rows_affected)
                }
                Mode::Read => DriverObservation::ok_read(
                    "ev-test",
                    0,
                    tv,
                    Vec::new(),
                    Vec::new(),
                    None,
                    wc,
                )
                .with_rows_affected(rows_affected),
                Mode::Write => DriverObservation::ok_write(
                    "ev-test",
                    0,
                    tv,
                    rows_affected,
                    None,
                    wc,
                ),
                Mode::Ask => DriverObservation::ok_ask(
                    "ev-test",
                    0,
                    tv,
                    Vec::new(),
                    Vec::new(),
                    rows_affected,
                    None,
                    None,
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
