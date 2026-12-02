use super::{InklingBrakes, V2CompilerError};
use crate::inkling::{INKLING_CODA_FINAL_LAYER, INKLING_HIDDEN_SIZE};
use safetensors_surgeon::inkling::{InklingAlcovePayload, UPSTREAM_QUIET_ALCOVES};
use std::collections::BTreeSet;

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

impl InklingBrakes {
    pub const L23_COPY_HEADS: [usize; 5] = [1, 3, 9, 12, 13];

    /// Returns the common passive width for verification against slot and vocabulary rows.
    pub(super) fn verify(&self, intermediate_size: usize) -> Result<usize, V2CompilerError> {
        let width = self
            .alcoves
            .first()
            .map(|alcove| alcove.router_row.len())
            .or_else(|| {
                self.antitilt
                    .as_ref()?
                    .sink_proj_rows
                    .values()
                    .next()
                    .map(Vec::len)
            })
            .ok_or_else(|| invalid("empty brake overlay"))?;
        let mut seen = BTreeSet::new();
        for alcove in &self.alcoves {
            let coord = (alcove.layer_index, alcove.expert_index);
            if !UPSTREAM_QUIET_ALCOVES
                .iter()
                .any(|site| (site.layer_index(), site.expert_index()) == coord)
                || !seen.insert(coord)
            {
                return Err(invalid(
                    "duplicate expert or expert outside upstream quiet alcoves",
                ));
            }
            check_row(&alcove.router_row, width)?;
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
        if let Some(tilt) = &self.antitilt {
            let heads = &tilt.sink_proj_rows;
            let gates = &tilt.o_gate_proj_rows;
            if tilt.layer_index != INKLING_CODA_FINAL_LAYER
                || heads.is_empty()
                || !heads
                    .keys()
                    .copied()
                    .eq(Self::L23_COPY_HEADS.into_iter().take(heads.len()))
                || gates.is_empty()
                || !gates.len().is_multiple_of(heads.len())
            {
                return Err(invalid("invalid L23 sink or output gate head coordinates"));
            }
            let head_dim = gates.len() / heads.len();
            if width == INKLING_HIDDEN_SIZE
                && (heads.len() != Self::L23_COPY_HEADS.len() || head_dim != 128)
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
        Ok(width)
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
}
