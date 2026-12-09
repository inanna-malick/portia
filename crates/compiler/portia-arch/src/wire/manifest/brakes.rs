use super::{
    InklingAntitiltSpec, InklingBrakes, InklingPhaseBrakeSpec, InklingRouterNudgeSpec,
    InklingRouterRepointSpec, V2CompilerError,
};
use crate::inkling::{
    INKLING_CODA_FINAL_LAYER, INKLING_HIDDEN_SIZE, INKLING_NUM_EXPERTS, INKLING_NUM_LAYERS,
};
use portia_core::CartridgeBank;
use safetensors_surgeon::inkling::{
    InklingAlcovePayload, InklingDormantAlcoveSpec, L23AttentionGeodesicPatchSpec,
    UPSTREAM_QUIET_ALCOVES,
};
use std::collections::{BTreeMap, BTreeSet};

const INKLING_NUM_ATTENTION_HEADS: usize = 24;
const INKLING_HEAD_DIM: usize = 128;
const SWA_EXIT_ANTITILT_LAYERS: [usize; 4] = [5, 11, 17, 23];

/// Certified `L20..=22` MXFP8 deep-vault alcoves on `Inkling-2-Mini` with stock
/// `e_score_correction_bias <= -0.25` (`W0_HARDWARE_DATASHEET.json`: `L21.e21 = -0.4826`,
/// `L22.e36 = -0.6623`, `L22.e123 = -0.9773`).
pub const CERTIFIED_DEEP_VAULT_ALCOVES: [(usize, usize); 3] = [(21, 21), (22, 36), (22, 123)];

fn invalid(reason: &str) -> V2CompilerError {
    V2CompilerError::WireIntegrity(format!("invalid Inkling brakes: {reason}"))
}

fn check_row(row: &[f32], width: usize) -> Result<(), V2CompilerError> {
    if width == 0 || row.len() != width || row.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "coefficient row has the wrong width or a nonfinite value",
        ));
    }
    Ok(())
}

fn check_or_infer_row(row: &[f32], inferred_width: &mut Option<usize>) -> Result<usize, V2CompilerError> {
    let width = *inferred_width.get_or_insert(row.len());
    check_row(row, width)?;
    Ok(width)
}

fn is_allowed_alcove(layer_index: usize, expert_index: usize) -> bool {
    UPSTREAM_QUIET_ALCOVES
        .iter()
        .any(|site| (site.layer_index().get(), site.expert_index().as_usize()) == (layer_index, expert_index))
        || CERTIFIED_DEEP_VAULT_ALCOVES.contains(&(layer_index, expert_index))
}

fn is_valid_valve_mode(mode: &str) -> bool {
    matches!(
        mode,
        "sink_only" | "output_gate_only" | "coupled_both" | "coupled_both_any_layer"
    )
}

struct BrakeOverlayRef<'a> {
    alcoves: &'a [InklingDormantAlcoveSpec],
    antitilt: Option<&'a L23AttentionGeodesicPatchSpec>,
    antitilts: &'a [InklingAntitiltSpec],
    router_nudges: &'a [InklingRouterNudgeSpec],
    router_repoints: &'a [InklingRouterRepointSpec],
}

impl<'a> BrakeOverlayRef<'a> {
    fn is_empty(&self) -> bool {
        self.alcoves.is_empty()
            && self.antitilt.is_none()
            && self.antitilts.is_empty()
            && self.router_nudges.is_empty()
            && self.router_repoints.is_empty()
    }

    fn verify(
        &self,
        intermediate_size: usize,
        inferred_width: &mut Option<usize>,
    ) -> Result<(), V2CompilerError> {
        let mut seen_alcoves = BTreeSet::new();
        for alcove in self.alcoves {
            let coord = (alcove.layer_index.get(), alcove.expert_index.as_usize());
            if !is_allowed_alcove(coord.0, coord.1) || !seen_alcoves.insert(coord) {
                return Err(invalid(
                    "duplicate expert or expert outside certified quiet/deep-vault alcoves",
                ));
            }
            let width = check_or_infer_row(&alcove.router_row, inferred_width)?;
            if !alcove.router_bias.is_finite() || alcove.router_bias <= -1.0 {
                return Err(invalid("nonfinite or deadlocked post-sigmoid router bias"));
            }
            let (slices, rows) = match &alcove.payload {
                InklingAlcovePayload::SingleSlot {
                    w_gate,
                    w_up,
                    w_down,
                } => (1, [w_gate, w_up, w_down]),
                InklingAlcovePayload::MultiSlice {
                    active_slices,
                    w_gate,
                    w_up,
                    w_down,
                } => (active_slices.get(), [w_gate, w_up, w_down]),
            };
            if slices > intermediate_size {
                return Err(invalid(
                    "active expert slices exceed native intermediate width",
                ));
            }
            let coefficients = width
                .checked_mul(slices)
                .ok_or_else(|| invalid("expert coefficient dimensions overflow"))?;
            for row in rows {
                check_row(row, coefficients)?;
            }
        }

        let mut seen_nudges = BTreeSet::new();
        for nudge in self.router_nudges {
            if nudge.layer_index >= INKLING_NUM_LAYERS || nudge.expert_index >= INKLING_NUM_EXPERTS {
                return Err(invalid("router_nudges layer or expert index out of bounds"));
            }
            if !nudge.bias_delta.is_finite() || nudge.bias_delta.abs() > 2.0 {
                return Err(invalid(
                    "router_nudges bias_delta must be finite with |bias_delta| <= 2.0",
                ));
            }
            let key = (nudge.layer_index, nudge.expert_index);
            if seen_alcoves.contains(&key) || !seen_nudges.insert(key) {
                return Err(invalid("duplicate or alcove-conflicting router_nudge"));
            }
        }

        let mut seen_repoints = BTreeSet::new();
        for repoint in self.router_repoints {
            if repoint.layer_index >= INKLING_NUM_LAYERS
                || repoint.expert_index >= INKLING_NUM_EXPERTS
            {
                return Err(invalid(
                    "router_repoints layer or expert index out of bounds",
                ));
            }
            let key = (repoint.layer_index, repoint.expert_index);
            if seen_alcoves.contains(&key)
                || seen_nudges.contains(&key)
                || !seen_repoints.insert(key)
            {
                return Err(invalid("duplicate or conflicting router_repoint"));
            }
            check_or_infer_row(&repoint.router_row, inferred_width)?;
            if let Some(rb) = repoint.router_bias {
                if !rb.is_finite() || rb.abs() > 10.0 {
                    return Err(invalid(
                        "router_repoints router_bias must be finite with |router_bias| <= 10.0",
                    ));
                }
            }
        }

        let mut seen_tilt_layers = BTreeSet::new();
        if let Some(tilt) = self.antitilt {
            let heads = &tilt.sink_proj_rows;
            let gates = &tilt.o_gate_proj_rows;
            if tilt.layer_index != INKLING_CODA_FINAL_LAYER
                || heads.is_empty()
                || !heads
                    .keys()
                    .copied()
                    .eq(InklingBrakes::L23_COPY_HEADS.into_iter().take(heads.len()))
                || gates.is_empty()
                || !gates.len().is_multiple_of(heads.len())
            {
                return Err(invalid("invalid L23 sink or output gate head coordinates"));
            }
            seen_tilt_layers.insert(tilt.layer_index);
            let first_row = heads
                .values()
                .next()
                .ok_or_else(|| invalid("empty L23 sink_proj_rows"))?;
            let width = check_or_infer_row(first_row, inferred_width)?;
            let head_dim = gates.len() / heads.len();
            if width == INKLING_HIDDEN_SIZE
                && (heads.len() != InklingBrakes::L23_COPY_HEADS.len() || head_dim != INKLING_HEAD_DIM)
            {
                return Err(invalid("invalid Inkling-2-Mini L23 head geometry"));
            }
            // There are heads.len() * head_dim unique gate rows. Membership in the
            // selected head blocks therefore proves complete coverage of every block.
            if gates
                .keys()
                .any(|row| !heads.contains_key(&(row / head_dim)))
            {
                return Err(invalid(
                    "L23 output gate rows must cover the selected sink heads",
                ));
            }
            for row in heads.values().chain(gates.values()) {
                check_row(row, width)?;
            }
        }

        for item in self.antitilts {
            if item.layer_index >= INKLING_NUM_LAYERS || !seen_tilt_layers.insert(item.layer_index) {
                return Err(invalid("antitilts layer_index out of bounds or duplicate"));
            }
            let valve_mode = item.valve_mode.as_deref();
            if let Some(vm) = valve_mode {
                if !is_valid_valve_mode(vm) {
                    return Err(invalid("invalid antitilts valve_mode"));
                }
            }
            if item.sink_proj_rows.as_ref().is_some_and(BTreeMap::is_empty)
                || item.o_gate_proj_rows.as_ref().is_some_and(BTreeMap::is_empty)
                || item.geodesic_heads.as_ref().is_some_and(Vec::is_empty)
            {
                return Err(invalid("antitilts collections must be non-empty when present"));
            }
            if item.sink_proj_rows.is_none()
                && item.o_gate_proj_rows.is_none()
                && item.geodesic_heads.is_none()
            {
                return Err(invalid(
                    "antitilts requires sink_proj_rows, o_gate_proj_rows, or geodesic_heads",
                ));
            }
            if item.geodesic_heads.is_some()
                && (item.sink_proj_rows.is_some() || item.o_gate_proj_rows.is_some())
            {
                return Err(invalid(
                    "antitilts cannot mix geodesic_heads with explicit row maps",
                ));
            }

            if let Some(geo_heads) = &item.geodesic_heads {
                let mut seen_gh = BTreeSet::new();
                for gh in geo_heads {
                    if gh.head >= INKLING_NUM_ATTENTION_HEADS || !seen_gh.insert(gh.head) {
                        return Err(invalid("geodesic_heads head out of bounds or duplicate"));
                    }
                    check_or_infer_row(&gh.tangent_dir, inferred_width)?;
                    let norm = gh
                        .tangent_dir
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        .sqrt();
                    if !norm.is_finite() || norm <= 1e-9 {
                        return Err(invalid("geodesic_heads tangent_dir norm must exceed 1e-9"));
                    }
                    if let Some(sa) = gh.sink_angle_deg {
                        if !sa.is_finite() || sa <= 0.0 {
                            return Err(invalid("geodesic_heads sink_angle_deg must be finite > 0"));
                        }
                    }
                    if let Some(ga) = gh.o_gate_angle_deg {
                        if !ga.is_finite() || ga <= 0.0 {
                            return Err(invalid(
                                "geodesic_heads o_gate_angle_deg must be finite > 0",
                            ));
                        }
                    }
                    match (gh.sink_angle_deg.is_some(), gh.o_gate_angle_deg.is_some()) {
                        (false, false) => {
                            return Err(invalid(
                                "geodesic_heads requires sink_angle_deg and/or o_gate_angle_deg",
                            ));
                        }
                        (true, true) => {
                            if !matches!(
                                valve_mode,
                                None | Some("coupled_both" | "coupled_both_any_layer")
                            ) {
                                return Err(invalid(
                                    "geodesic_heads coupled angles mismatch valve_mode",
                                ));
                            }
                            if valve_mode != Some("coupled_both_any_layer")
                                && !SWA_EXIT_ANTITILT_LAYERS.contains(&item.layer_index)
                            {
                                return Err(invalid(
                                    "coupled geodesic_heads layer_index must be in {5, 11, 17, 23}",
                                ));
                            }
                        }
                        (true, false) => {
                            if !matches!(valve_mode, None | Some("sink_only")) {
                                return Err(invalid(
                                    "geodesic_heads sink_only angle mismatches valve_mode",
                                ));
                            }
                        }
                        (false, true) => {
                            if !matches!(valve_mode, None | Some("output_gate_only")) {
                                return Err(invalid(
                                    "geodesic_heads output_gate_only angle mismatches valve_mode",
                                ));
                            }
                        }
                    }
                }
                continue;
            }

            let inferred_mode = match (item.sink_proj_rows.is_some(), item.o_gate_proj_rows.is_some())
            {
                (true, true) => "coupled_both",
                (true, false) => "sink_only",
                (false, true) => "output_gate_only",
                (false, false) => unreachable!(),
            };
            if inferred_mode == "coupled_both" {
                if !matches!(
                    valve_mode,
                    None | Some("coupled_both" | "coupled_both_any_layer")
                ) {
                    return Err(invalid("antitilts coupled rows mismatch valve_mode"));
                }
                if valve_mode != Some("coupled_both_any_layer")
                    && !SWA_EXIT_ANTITILT_LAYERS.contains(&item.layer_index)
                {
                    return Err(invalid(
                        "coupled_both antitilts layer_index must be in {5, 11, 17, 23}",
                    ));
                }
            } else if let Some(vm) = valve_mode {
                if vm != inferred_mode {
                    return Err(invalid("antitilts rows mismatch valve_mode"));
                }
            }

            let mut width_here = None;
            if let Some(sink_rows) = &item.sink_proj_rows {
                for (&head, row) in sink_rows {
                    if head >= INKLING_NUM_ATTENTION_HEADS {
                        return Err(invalid("antitilts sink_proj_rows head out of bounds"));
                    }
                    width_here = Some(check_or_infer_row(row, inferred_width)?);
                }
            }
            if let Some(gate_rows) = &item.o_gate_proj_rows {
                for row in gate_rows.values() {
                    width_here = Some(check_or_infer_row(row, inferred_width)?);
                }
                let width = width_here.unwrap_or(INKLING_HIDDEN_SIZE);
                if width == INKLING_HIDDEN_SIZE {
                    let mut gate_heads = BTreeSet::new();
                    for &g_idx in gate_rows.keys() {
                        if g_idx >= INKLING_NUM_ATTENTION_HEADS * INKLING_HEAD_DIM {
                            return Err(invalid("antitilts o_gate_proj_rows row out of bounds"));
                        }
                        gate_heads.insert(g_idx / INKLING_HEAD_DIM);
                    }
                    let expected_heads: BTreeSet<usize> = match &item.sink_proj_rows {
                        Some(sr) => sr.keys().copied().collect(),
                        None => gate_heads.clone(),
                    };
                    if expected_heads.is_empty()
                        || gate_heads != expected_heads
                        || gate_rows.len() != expected_heads.len() * INKLING_HEAD_DIM
                    {
                        return Err(invalid("incomplete or mismatched copy-head rows"));
                    }
                } else if let Some(sink_rows) = &item.sink_proj_rows {
                    if !gate_rows.len().is_multiple_of(sink_rows.len()) {
                        return Err(invalid("incomplete or mismatched copy-head rows"));
                    }
                    let head_dim = gate_rows.len() / sink_rows.len();
                    if head_dim == 0
                        || gate_rows
                            .keys()
                            .any(|row| !sink_rows.contains_key(&(row / head_dim)))
                    {
                        return Err(invalid("o_gate_proj_rows must cover selected sink heads"));
                    }
                }
            }
        }
        Ok(())
    }
}

impl InklingPhaseBrakeSpec {
    fn as_overlay_ref(&self) -> BrakeOverlayRef<'_> {
        BrakeOverlayRef {
            alcoves: &self.alcoves,
            antitilt: self.antitilt.as_ref(),
            antitilts: &self.antitilts,
            router_nudges: &self.router_nudges,
            router_repoints: &self.router_repoints,
        }
    }
}

impl InklingBrakes {
    pub const L23_COPY_HEADS: [usize; 5] = [1, 3, 9, 12, 13];

    fn direct_overlay_ref(&self) -> BrakeOverlayRef<'_> {
        BrakeOverlayRef {
            alcoves: &self.alcoves,
            antitilt: self.antitilt.as_ref(),
            antitilts: &self.antitilts,
            router_nudges: &self.router_nudges,
            router_repoints: &self.router_repoints,
        }
    }

    /// Returns the common passive width for verification against slot and vocabulary rows.
    pub(super) fn verify(&self, intermediate_size: usize) -> Result<usize, V2CompilerError> {
        let direct = self.direct_overlay_ref();
        if direct.is_empty() && self.phase_brakes.is_empty() {
            return Err(invalid("empty brake overlay"));
        }
        let mut inferred_width = None;
        if !direct.is_empty() {
            direct.verify(intermediate_size, &mut inferred_width)?;
        }
        for (bank_key, pb_spec) in &self.phase_brakes {
            if bank_key.bank() == CartridgeBank::Base {
                return Err(invalid(
                    "phase_brakes bank 'Base' is forbidden; use top-level inkling_brakes",
                ));
            }
            let pb_ref = pb_spec.as_overlay_ref();
            if pb_ref.is_empty() {
                return Err(invalid("empty phase_brakes overlay"));
            }
            pb_ref.verify(intermediate_size, &mut inferred_width)?;
        }
        Ok(inferred_width.unwrap_or(INKLING_HIDDEN_SIZE))
    }
}

#[cfg(test)]
mod tests {
    use crate::wire::WireSiteCartridgeManifestJson;
    use serde_json::{json, Value};

    fn alcove() -> Value {
        json!({
            "layer_index": 22, "expert_index": 113, "router_row": [0.5, 0.1], "router_bias": -0.4,
            "payload": {"MultiSlice": {
                "active_slices": 2, "w_gate": [1, 0, 0, 1], "w_up": [1, 0, 0, 1], "w_down": [1, 0, 0, 1]
            }}
        })
    }

    fn manifest() -> Value {
        json!({
            "model_id": "thinkingmachines/Inkling-2-Mini", "base_intermediate_size": 2,
            "widened_slots": 0,
            "inkling_brakes": {"alcoves": [alcove()], "antitilt": {
                "layer_index": 23, "sink_proj_rows": {"1": [1, 0]}, "o_gate_proj_rows": {"2": [1, 0], "3": [1, 0]}
            }}
        })
    }

    #[test]
    fn brake_overlay_validates_before_mount() {
        let valid = manifest();
        WireSiteCartridgeManifestJson::from_json_str(&valid.to_string()).unwrap();
        for (pointer, value) in [
            ("/model_id", json!("Qwen/Qwen3.5-0.8B")),
            ("/inkling_brakes", json!({})),
            ("/inkling_brakes/alcoves", json!([alcove(), alcove()])),
            ("/inkling_brakes/alcoves/0/expert_index", json!(114)),
            ("/inkling_brakes/alcoves/0/router_bias", json!(-1.0)),
            (
                "/inkling_brakes/alcoves/0/payload/MultiSlice/active_slices",
                json!(3),
            ),
            (
                "/inkling_brakes/alcoves/0/payload/MultiSlice/w_up",
                json!([1, 0, 0]),
            ),
            ("/inkling_brakes/antitilt/layer_index", json!(22)),
            (
                "/inkling_brakes/antitilt/sink_proj_rows",
                json!({"2": [1, 0]}),
            ),
            (
                "/inkling_brakes/antitilt/o_gate_proj_rows",
                json!({"2": [1, 0], "4": [1, 0]}),
            ),
            ("/inkling_brakes/antitilt/o_gate_proj_rows/2", json!([1])),
        ] {
            let mut changed = valid.clone();
            *changed.pointer_mut(pointer).unwrap() = value;
            assert!(
                WireSiteCartridgeManifestJson::from_json_str(&changed.to_string()).is_err(),
                "{pointer}"
            );
        }
        let mut parsed = WireSiteCartridgeManifestJson::from_json_str(&valid.to_string()).unwrap();
        parsed.inkling_brakes.as_mut().unwrap().alcoves[0].router_row[0] = f32::NAN;
        assert!(parsed.verify_schema_integrity().is_err());
    }

    #[test]
    fn brake_width_must_match_passive_and_active_rows() {
        let mut candidate = manifest();
        candidate["widened_slots"] = json!(1);
        candidate["banks"] = json!({"ExoPayload:read": {"23": [{
            "slot_lo": 2, "slot_hi": 3, "w_gate": [[1, 0]], "w_up": [[1, 0]],
            "w_down": [[1], [0]], "post_conv_calibrated": true
        }]}});
        WireSiteCartridgeManifestJson::from_json_str(&candidate.to_string()).unwrap();
        let entry = &mut candidate["banks"]["ExoPayload:read"]["23"][0];
        entry["w_gate"] = json!([[1, 0, 0]]);
        entry["w_up"] = json!([[1, 0, 0]]);
        entry["w_down"] = json!([[1], [0], [0]]);
        assert!(WireSiteCartridgeManifestJson::from_json_str(&candidate.to_string()).is_err());
    }

    fn phase_brakes_fixture() -> Value {
        let single_alcove = |layer: usize, expert: usize| {
            json!({
                "layer_index": layer,
                "expert_index": expert,
                "router_row": [0.5, 0.25],
                "router_bias": -0.05,
                "payload": {
                    "SingleSlot": {
                        "w_gate": [1.0, 0.0],
                        "w_up": [0.0, 1.0],
                        "w_down": [0.5, -0.5]
                    }
                }
            })
        };
        json!({
            "schema_version": "portia-cartridge-manifest-v1",
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "header": {
                "model_family": "thinkingmachines/Inkling-2-Mini",
                "hidden_dim": 2,
                "base_intermediate_size": 2
            },
            "base_intermediate_size": 2,
            "widened_slots": 0,
            "softcapped_swiglu": {"gate_softcap": 4.0, "up_softcap": 25.0},
            "inkling_brakes": {
                "phase_brakes": {
                    "Prefill:ToolObsError": {
                        "antitilts": [{
                            "layer_index": 2,
                            "valve_mode": "sink_only",
                            "geodesic_heads": [{
                                "head": 18,
                                "tangent_dir": [1.0, 0.0],
                                "sink_angle_deg": 3.0,
                                "enforce_unit_sphere": true
                            }]
                        }]
                    },
                    "ExoRole:coordinator": {
                        "alcoves": [single_alcove(21, 21)],
                        "router_nudges": [{"layer_index": 7, "expert_index": 115, "bias_delta": 0.02}],
                        "router_repoints": [{
                            "layer_index": 11,
                            "expert_index": 127,
                            "router_row": [0.3, -0.4],
                            "router_bias": 0.05
                        }]
                    },
                    "ExoRole:implementer": {
                        "alcoves": [single_alcove(22, 123)],
                        "router_nudges": [{"layer_index": 8, "expert_index": 10, "bias_delta": -0.5}]
                    },
                    "OrientTrunk": {
                        "alcoves": [single_alcove(22, 36)],
                        "antitilts": [{
                            "layer_index": 7,
                            "valve_mode": "coupled_both_any_layer",
                            "geodesic_heads": [{
                                "head": 4,
                                "tangent_dir": [0.0, 1.0],
                                "sink_angle_deg": 1.5,
                                "o_gate_angle_deg": 2.0
                            }]
                        }]
                    },
                    "ExoPayload:edit": {
                        "antitilts": [{
                            "layer_index": 23,
                            "valve_mode": "output_gate_only",
                            "geodesic_heads": [{
                                "head": 0,
                                "tangent_dir": [0.6, 0.8],
                                "o_gate_angle_deg": 2.5,
                                "enforce_unit_sphere": true
                            }]
                        }]
                    }
                }
            }
        })
    }

    #[test]
    fn phase_brakes_deep_vaults_geodesics_and_steered_banks_validate() {
        use crate::wire::WireCartridgeManifestJson;
        use std::path::Path;

        let fixture = phase_brakes_fixture();
        let parsed_l = WireCartridgeManifestJson::from_json_str(&fixture.to_string()).unwrap();
        let parsed_s = WireSiteCartridgeManifestJson::from_json_str(&fixture.to_string()).unwrap();
        assert_eq!(parsed_l.effective_steered_banks().len(), 5);
        assert_eq!(parsed_s.effective_steered_banks().len(), 5);

        // Reject forbidden Base bank, empty phase overlay, nudge/repoint/alcove collisions, and valve mismatches.
        let mut bad_base = fixture.clone();
        bad_base["inkling_brakes"]["phase_brakes"]["Base"] =
            json!({"router_nudges": [{"layer_index": 1, "expert_index": 1, "bias_delta": 0.1}]});
        assert!(WireSiteCartridgeManifestJson::from_json_str(&bad_base.to_string()).is_err());

        let mut bad_empty_pb = fixture.clone();
        bad_empty_pb["inkling_brakes"]["phase_brakes"]["ExoPayload:edit"] = json!({});
        assert!(WireSiteCartridgeManifestJson::from_json_str(&bad_empty_pb.to_string()).is_err());

        let mut bad_nested_pb = fixture.clone();
        bad_nested_pb["inkling_brakes"]["phase_brakes"]["ExoPayload:edit"]["phase_brakes"] =
            json!({});
        assert!(WireSiteCartridgeManifestJson::from_json_str(&bad_nested_pb.to_string()).is_err());

        let mut bad_nudge_conflict = fixture.clone();
        bad_nudge_conflict["inkling_brakes"]["phase_brakes"]["ExoRole:coordinator"]["router_nudges"]
            [0] = json!({"layer_index": 21, "expert_index": 21, "bias_delta": 0.1});
        assert!(
            WireSiteCartridgeManifestJson::from_json_str(&bad_nudge_conflict.to_string()).is_err()
        );

        let mut bad_nudge_mag = fixture.clone();
        bad_nudge_mag["inkling_brakes"]["phase_brakes"]["ExoRole:coordinator"]["router_nudges"][0]
            ["bias_delta"] = json!(2.5);
        assert!(WireSiteCartridgeManifestJson::from_json_str(&bad_nudge_mag.to_string()).is_err());

        let mut bad_coupled_layer = fixture.clone();
        bad_coupled_layer["inkling_brakes"]["phase_brakes"]["OrientTrunk"]["antitilts"][0]
            ["valve_mode"] = json!("coupled_both");
        assert!(
            WireSiteCartridgeManifestJson::from_json_str(&bad_coupled_layer.to_string()).is_err()
        );

        let mut bad_zero_tangent = fixture;
        bad_zero_tangent["inkling_brakes"]["phase_brakes"]["ExoPayload:edit"]["antitilts"][0]
            ["geodesic_heads"][0]["tangent_dir"] = json!([0.0, 0.0]);
        assert!(
            WireSiteCartridgeManifestJson::from_json_str(&bad_zero_tangent.to_string()).is_err()
        );

        // Nudges-only overlay infers INKLING_HIDDEN_SIZE (2304).
        let nudges_only = json!({
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 1152,
            "widened_slots": 0,
            "inkling_brakes": {
                "router_nudges": [{"layer_index": 7, "expert_index": 115, "bias_delta": 0.02}]
            }
        });
        assert!(WireSiteCartridgeManifestJson::from_json_str(&nudges_only.to_string()).is_ok());

        // When present on swarm-01, validate all 5 real v1 manifests on disk.
        for (name, expected_banks) in [
            ("cartridge_v1_full_nominal.json", 5usize),
            ("cartridge_v1_full_gentle.json", 5usize),
            ("cartridge_v1_organ1_crash_sink_only.json", 1usize),
            (
                "cartridge_v1_organ2_orient_jop_and_desksaver_only.json",
                3usize,
            ),
            ("cartridge_v1_organ3_edit_copy_dimmer_only.json", 1usize),
        ] {
            let path = Path::new("/srv/swarm/argon/cartridges_v1").join(name);
            if path.is_file() {
                let raw = std::fs::read_to_string(&path).expect("read v1 cartridge manifest");
                let m_layer =
                    WireCartridgeManifestJson::from_json_str(&raw).expect("layer parse v1");
                let m_site =
                    WireSiteCartridgeManifestJson::from_json_str(&raw).expect("site parse v1");
                assert_eq!(m_layer.effective_steered_banks().len(), expected_banks, "{name}");
                assert_eq!(m_site.effective_steered_banks().len(), expected_banks, "{name}");
            }
        }
    }
}
