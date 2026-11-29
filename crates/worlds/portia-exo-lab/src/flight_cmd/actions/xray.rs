use super::*;

/// Receipt returned by `portia-lab flight xray --at <selector>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightXrayReceipt {
    pub target_turn: GlobalStep,
    pub sidecar_source: PathBuf,
    pub cards: Vec<PathBuf>,
    pub ekg_png: PathBuf,
}

/// Capture single-turn `visit48` activations after rebuilding the prefix with its recorded interventions.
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

            let pre_tree = state
                .turn_checkpoints
                .iter()
                .find(|c| c.global_step == target_step)
                .and_then(|c| c.pre_turn_episode_state.as_ref())
                .map(|ep| ep.context_tree.clone())
                .unwrap_or_else(|| {
                    truncate_context_tree_before_turn(&state.root_context_tree, rec.turn_id)
                });
            if let Err(err) = prefill_context_tree_spans(*w, &pre_tree) {
                let _ = w.drop_kv_slot(&cap_slot);
                return Err(err);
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
    let pinned_bundle_dir = portia_compiler::inkling::resolve_d1_bundle_read_paths(&bundle_dir)
        .anchors_parquet
        .parent()
        .map_or_else(|| bundle_dir.clone(), Path::to_path_buf);
    let use_d1_filter = sidecar_input_path.is_none();
    let effective_sidecar = sidecar_input_path.unwrap_or_else(|| pinned_bundle_dir.clone());

    let wb = locate_workbench_script()?;
    let py = resolve_default_worker_python(Some(&wb));
    let sk_file_opt = skeleton_override
        .or(state.skeleton_path.as_deref())
        .filter(|sk| sk.is_file());

    // B11: Render Cards 1..4 first without `--cartridge` / `--include-gate1` so a standalone
    // `xrays/t{k}/t{k}.visit48.safetensors` capture (or an ungraded mid-flight D1 bundle) always
    // preserves the 4 valid X-ray cards, then evaluate Card 5 against the pinned immutable D1 generation!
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
    if let Some(sk) = sk_file_opt {
        cmd.args(["--skeleton", &sk.to_string_lossy()]);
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
    let mut cards: Vec<PathBuf> = parsed
        .get("cards")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default();

    let cart_file_opt = match state.cartridge_request_spec() {
        CartridgeRequestSpec::ExplicitFile(p) if p.is_file() => Some(p),
        CartridgeRequestSpec::ExplicitFile(_)
        | CartridgeRequestSpec::AutoDefaultForModel
        | CartridgeRequestSpec::UnpatchedBase => None,
    };
    if include_gate1 || cart_file_opt.is_some() {
        let gate1_tmp = tempfile::tempdir()?;
        let mut g1_cmd = std::process::Command::new(&py);
        g1_cmd.arg(&wb).args([
            "visit48-xray",
            "--sidecar",
            &pinned_bundle_dir.to_string_lossy(),
            "--turn-id",
            &rec.global_step.to_string(),
            "--include-gate1",
            "--out-dir",
            &gate1_tmp.path().to_string_lossy(),
        ]);
        if let Some(ref cart) = cart_file_opt {
            g1_cmd.args(["--cartridge", &cart.to_string_lossy()]);
        }
        if let Some(sk) = sk_file_opt {
            g1_cmd.args(["--skeleton", &sk.to_string_lossy()]);
        }
        let g1_out = g1_cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()?;
        if g1_out.status.success() {
            let src_card5 = gate1_tmp.path().join("card5_gate1_diode_router_wake.png");
            if src_card5.is_file() {
                let dst_card5 = out_dir.join("card5_gate1_diode_router_wake.png");
                std::fs::copy(&src_card5, &dst_card5)?;
                cards.push(dst_card5);
            }
        } else if include_gate1 {
            return Err(GymError::Io(std::io::Error::other(format!(
                "`visit48-xray --include-gate1` failed: {}",
                String::from_utf8_lossy(&g1_out.stderr).trim()
            ))));
        }
    }

    let ekg_png = render_flight_ekg(state, skeleton_override, None)?;
    Ok(FlightXrayReceipt {
        target_turn: target_step,
        sidecar_source: effective_sidecar,
        cards,
        ekg_png,
    })
}
