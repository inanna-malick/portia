//! Option 2A `Gated-DeltaNet` Neural-MMU per-bank recurrent span-gate wire (`recurrent_span_gates`).

use crate::error::V2CompilerError;
use portia_core::coords::CanonicalLayerMapWire;
use portia_core::{CartridgeBank, LayerIndex, WireBankKey};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

/// Per-`v_head` additive pre-activation biases `(in_proj_a_bias, in_proj_b_bias)` on one
/// `Gated-DeltaNet` layer (`alpha = exp(-exp(A_log) * softplus(a_raw + dt_bias + da))`,
/// `beta = sigmoid(b_raw + db)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireDeltaNetHeadGateBiasJson {
    pub in_proj_a_bias: Vec<f32>,
    pub in_proj_b_bias: Vec<f32>,
}

impl WireDeltaNetHeadGateBiasJson {
    #[inline]
    #[must_use]
    pub fn num_v_heads(&self) -> usize {
        self.in_proj_a_bias.len()
    }

    #[must_use]
    pub fn has_nonzero_bias(&self) -> bool {
        self.in_proj_a_bias
            .iter()
            .chain(&self.in_proj_b_bias)
            .any(|&v| v != 0.0)
    }

    pub fn verify_integrity(
        &self,
        expected_v_heads: Option<usize>,
    ) -> Result<usize, V2CompilerError> {
        let n = self.in_proj_a_bias.len();
        if n == 0 {
            return Err(V2CompilerError::WireIntegrity(
                "WireDeltaNetHeadGateBiasJson must have num_v_heads > 0".into(),
            ));
        }
        if self.in_proj_b_bias.len() != n {
            return Err(V2CompilerError::DimensionMismatch {
                context: "WireDeltaNetHeadGateBiasJson::in_proj_b_bias",
                expected: n,
                actual: self.in_proj_b_bias.len(),
            });
        }
        if let Some(exp) = expected_v_heads {
            if n != exp {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "WireDeltaNetHeadGateBiasJson::num_v_heads",
                    expected: exp,
                    actual: n,
                });
            }
        }
        if self
            .in_proj_a_bias
            .iter()
            .chain(&self.in_proj_b_bias)
            .any(|v| !v.is_finite())
        {
            return Err(V2CompilerError::NonFiniteValue {
                context: "WireDeltaNetHeadGateBiasJson",
            });
        }
        Ok(n)
    }
}

/// Per-bank layer-keyed `Gated-DeltaNet` span-gate table
/// (`{"0": {"in_proj_a_bias": [...], "in_proj_b_bias": [...]}}`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WireRecurrentSpanGateJson {
    pub layers: BTreeMap<LayerIndex, WireDeltaNetHeadGateBiasJson>,
}

impl WireRecurrentSpanGateJson {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Serialize for WireRecurrentSpanGateJson {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        crate::wire::layer::keyed_by_layer::serialize(&self.layers, serializer)
    }
}

impl<'de> Deserialize<'de> for WireRecurrentSpanGateJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        CanonicalLayerMapWire::<WireDeltaNetHeadGateBiasJson>::deserialize(deserializer)
            .map(|w| Self { layers: w.0 })
    }
}

/// Top-level per-bank recurrent span-gate map on [`super::WireCartridgeManifest`].
pub type WireRecurrentSpanGatesJson = BTreeMap<WireBankKey, WireRecurrentSpanGateJson>;

pub fn verify_recurrent_span_gates(
    gates: &WireRecurrentSpanGatesJson,
    is_qwen3_dense: bool,
    is_inkling: bool,
) -> Result<(), V2CompilerError> {
    if gates.is_empty() {
        return Ok(());
    }
    if is_qwen3_dense || is_inkling {
        return Err(V2CompilerError::WireIntegrity(
            "recurrent_span_gates requires a hybrid Gated-DeltaNet model family (Qwen3.5)".into(),
        ));
    }
    let mut v_heads_by_layer: BTreeMap<LayerIndex, usize> = BTreeMap::new();
    for (bank_key, span_gate) in gates {
        if bank_key.bank() == CartridgeBank::Base {
            return Err(V2CompilerError::WireIntegrity(
                "Base bank is forbidden in recurrent_span_gates (ColdSeam4 Base passthrough must have exact zero recurrent bias)".into(),
            ));
        }
        if span_gate.layers.is_empty() {
            return Err(V2CompilerError::WireIntegrity(format!(
                "recurrent_span_gates bank {bank_key} carries an empty layer map"
            )));
        }
        for (&layer, bias) in &span_gate.layers {
            let expected = v_heads_by_layer.get(&layer).copied();
            let n = bias.verify_integrity(expected)?;
            v_heads_by_layer.entry(layer).or_insert(n);
            if !bias.has_nonzero_bias() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "recurrent_span_gates bank {bank_key} layer {layer} carries an all-zero no-op bias vector"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::WireCartridgeManifestJson;
    use portia_core::{Mode, PrefillSegmentKind};

    fn sample_gate(layer: usize, da: &[f32], db: &[f32]) -> WireRecurrentSpanGateJson {
        WireRecurrentSpanGateJson {
            layers: BTreeMap::from([(
                LayerIndex::new(layer),
                WireDeltaNetHeadGateBiasJson {
                    in_proj_a_bias: da.to_vec(),
                    in_proj_b_bias: db.to_vec(),
                },
            )]),
        }
    }

    #[test]
    fn recurrent_span_gates_round_trip_and_preserve_legacy_manifest_compat() {
        // [control]: legacy manifest without `recurrent_span_gates` omits the key and keeps exact SHA-256.
        let legacy_json = r#"{"model_id":"Qwen/Qwen3.5-0.8B-Base","base_intermediate_size":3584,"widened_slots":1,"permanent_static":{"0":[{"slot_lo":3584,"slot_hi":3585,"w_gate":[[0.1,0.2]],"w_up":[[0.3,0.4]],"w_down":[[0.5],[0.6]]}]}}"#;
        let parsed_legacy = WireCartridgeManifestJson::from_json_str(legacy_json).expect("legacy");
        assert!(parsed_legacy.recurrent_span_gates.is_empty());
        let serialized_legacy = parsed_legacy.to_json_compact().expect("compact");
        assert!(!serialized_legacy.contains("recurrent_span_gates"));
        let legacy_sha = parsed_legacy.physical_executable_sha256().expect("sha");

        // [witness]: MMU-only manifest (`widened_slots == 0`) with ThinkingStance, ModePlan:Read, and Prefill:ToolObsError.
        let mut mmu_only = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 3584,
            widened_slots: 0,
            ..Default::default()
        };
        mmu_only.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            sample_gate(0, &[0.0, 0.0, 0.0, 0.0], &[-3.5, -3.5, -3.5, -3.5]),
        );
        mmu_only.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ModePlan(Mode::Read)),
            sample_gate(0, &[0.0, 0.0, 0.0, 0.0], &[-3.0, -3.0, -3.0, -3.0]),
        );
        mmu_only.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::PrefillSegment(
                PrefillSegmentKind::ToolObsError,
            )),
            sample_gate(0, &[2.5, 2.5, 0.0, 0.0], &[-5.0, -5.0, -5.0, -5.0]),
        );
        mmu_only
            .verify_compiled_circuit_integrity()
            .expect("MMU-only cartridge is a valid compiled circuit");
        let raw = mmu_only.to_json_compact().expect("serialize mmu_only");
        assert!(raw.contains("\"Prefill:ToolObsError\""));
        let reparsed = WireCartridgeManifestJson::from_json_str(&raw).expect("reparse mmu_only");
        assert_eq!(reparsed, mmu_only);

        let mut with_gate = parsed_legacy.clone();
        with_gate.recurrent_span_gates = mmu_only.recurrent_span_gates.clone();
        assert_ne!(
            with_gate.physical_executable_sha256().expect("with_gate sha"),
            legacy_sha
        );
    }

    #[test]
    fn recurrent_span_gates_reject_base_bank_nonfinite_and_mismatched_heads() {
        let base_manifest = || WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 3584,
            widened_slots: 0,
            ..Default::default()
        };

        // 1. `Base` bank is strictly forbidden.
        let mut bad_base = base_manifest();
        bad_base.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::Base),
            sample_gate(0, &[0.0, 0.0], &[-2.0, -2.0]),
        );
        assert!(bad_base.verify_schema_integrity().is_err());

        // 2. All-zero no-op layer bias is rejected.
        let mut bad_zero = base_manifest();
        bad_zero.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            sample_gate(0, &[0.0, 0.0], &[0.0, 0.0]),
        );
        assert!(bad_zero.verify_schema_integrity().is_err());

        // 3. Mismatched `in_proj_a_bias` vs `in_proj_b_bias` length is rejected.
        let mut bad_len = base_manifest();
        bad_len.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            sample_gate(0, &[0.0, 0.0], &[-2.0]),
        );
        assert!(bad_len.verify_schema_integrity().is_err());

        // 4. Cross-bank `num_v_heads` mismatch on the same layer is rejected.
        let mut bad_cross = base_manifest();
        bad_cross.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            sample_gate(0, &[0.0, 0.0], &[-2.0, -2.0]),
        );
        bad_cross.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::PrefillSegment(
                PrefillSegmentKind::ToolObsError,
            )),
            sample_gate(0, &[1.0, 1.0, 1.0, 1.0], &[-4.0, -4.0, -4.0, -4.0]),
        );
        assert!(bad_cross.verify_schema_integrity().is_err());

        // 5. Non-finite (`-inf` / `NaN`) biases are rejected.
        let mut bad_inf = base_manifest();
        bad_inf.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            sample_gate(0, &[0.0, f32::NEG_INFINITY], &[-2.0, -2.0]),
        );
        assert!(bad_inf.verify_schema_integrity().is_err());

        // 6. Dense Qwen3 and Inkling families reject `recurrent_span_gates`.
        for model in ["Qwen/Qwen3-4B", "thinkingmachines/Inkling-2-Mini"] {
            let mut bad_fam = base_manifest();
            bad_fam.model_id = Some(model.into());
            bad_fam.recurrent_span_gates.insert(
                WireBankKey(CartridgeBank::ThinkingStance),
                sample_gate(0, &[0.0, 0.0], &[-2.0, -2.0]),
            );
            assert!(bad_fam.verify_schema_integrity().is_err(), "{model}");
        }
    }
}
