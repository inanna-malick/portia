//! Prop-erased `Sealed<T>` publication witness (`S0 : Prop ⊥ S1 : Type`) and
//! explicit `RapidUnsealed<T>` diagnostic escape hatch (`WindTunnelRapid`).

use crate::concolic::sham_c1::{
    compile_placement_matched_sham_c1, ShamC1ControlReceipt, ShamC1PlacementSpec,
};
use crate::error::V2CompilerError;
use crate::numerics::{l2_norm, SplitMix64};
use crate::wire::fitting::{CompilationMode, FitDisposition};
use crate::wire::WireCartridgeManifestJson;
use serde::Serialize;
use std::ops::Deref;

/// Maximum permitted post-`f32`-quantization `|cos(ΔW_sham, ΔW_active)|` when sealing a release.
pub const MAX_SEALED_SHAM_COSINE_TOL: f64 = 1e-4;

/// Default deterministic seed for publication-gate `sham_c1` verification.
pub const DEFAULT_SEAL_SHAM_SEED: u64 = 0x5EA1_C100_2026_0001;

/// Zero-sized `S0 : Prop` proof token erased at runtime. Private field prevents external forgery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ErasedGuardProp(());

/// Worst-world `BF16` + `sham_c1` guard obligation (`S0 : Prop`) required to mint [`Sealed`].
#[derive(Debug, Clone, PartialEq)]
pub enum SealGuardEvidence {
    /// Tensor- or gate-bearing cartridge verified under worst-world `BF16` leakage ceiling and `sham_c1`.
    VerifiedTensorGuards {
        /// Observed worst-world `BF16` off/background L2 leakage across disjoint Guard worlds.
        worst_world_bf16_off_l2: f64,
        /// Hard ceiling (`<= 0.35 * s_d` / `leak_ceiling`) satisfied by `worst_world_bf16_off_l2`.
        bf16_ceiling_l2: f64,
        /// Placement-matched `sham_c1` control receipt (`|cos(ΔW_sham, ΔW_active)|` & norm parity).
        sham_c1_receipt: ShamC1ControlReceipt,
        /// Held-out active-over-sham guard margin (`> 0.0`).
        active_minus_sham_guard_margin: f64,
    },
    /// Authenticated zero-tensor `GrammarOnly` release (`widened_slots == 0` and zero weight/gate edits).
    GrammarOnlyZeroWeights,
}

/// Prop-erased `S1 : Type` manifest witness (`SealedCartridge`).
///
/// Serializes transparently as `T` (`0` runtime JSON schema overhead) and intentionally omits
/// `Deserialize` and `Default` so unverified JSON bytes can never coerce into `Sealed<T>`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Sealed<T = WireCartridgeManifestJson> {
    inner: T,
    #[serde(skip)]
    _prop: ErasedGuardProp,
}

impl<T> Sealed<T> {
    #[inline]
    #[must_use]
    pub fn as_inner(&self) -> &T {
        &self.inner
    }

    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T> Deref for Sealed<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T> AsRef<T> for Sealed<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        &self.inner
    }
}

/// Explicit diagnostic escape hatch for `CompilationMode::WindTunnelRapid` artifacts.
///
/// Refuses to wrap any manifest claiming `CompilationMode::ReleaseSealed`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct RapidUnsealed<T = WireCartridgeManifestJson>(T);

impl RapidUnsealed<WireCartridgeManifestJson> {
    pub fn try_new(manifest: WireCartridgeManifestJson) -> Result<Self, V2CompilerError> {
        manifest.verify_schema_integrity()?;
        if manifest
            .compilation
            .as_ref()
            .is_some_and(|r| r.mode == CompilationMode::ReleaseSealed)
        {
            return Err(V2CompilerError::WireIntegrity(
                "RapidUnsealed cannot wrap a ReleaseSealed manifest; verify guards to mint Sealed<WireCartridgeManifestJson>".into(),
            ));
        }
        Ok(Self(manifest))
    }
}

impl<T> RapidUnsealed<T> {
    #[inline]
    #[must_use]
    pub fn as_inner(&self) -> &T {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for RapidUnsealed<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> AsRef<T> for RapidUnsealed<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        &self.0
    }
}

/// Exhaustive two-mode compiler publication outcome (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum PublishedCartridge<T = WireCartridgeManifestJson> {
    ReleaseSealed(Sealed<T>),
    WindTunnelRapid(RapidUnsealed<T>),
}

impl<T> PublishedCartridge<T> {
    #[inline]
    #[must_use]
    pub const fn is_release_sealed(&self) -> bool {
        matches!(self, Self::ReleaseSealed(_))
    }

    #[inline]
    #[must_use]
    pub fn as_manifest(&self) -> &T {
        match self {
            Self::ReleaseSealed(s) => s.as_inner(),
            Self::WindTunnelRapid(r) => r.as_inner(),
        }
    }

    #[inline]
    #[must_use]
    pub fn into_manifest(self) -> T {
        match self {
            Self::ReleaseSealed(s) => s.into_inner(),
            Self::WindTunnelRapid(r) => r.into_inner(),
        }
    }
}

/// Crate-internal minting gate called exclusively by the verified guard and publication pipeline.
pub(crate) fn seal_verified_manifest(
    manifest: WireCartridgeManifestJson,
    evidence: &SealGuardEvidence,
) -> Result<Sealed<WireCartridgeManifestJson>, V2CompilerError> {
    manifest.verify_compiled_circuit_integrity()?;
    let receipt = manifest.compilation.as_ref().ok_or_else(|| {
        V2CompilerError::WireIntegrity(
            "Sealed<WireCartridgeManifestJson> requires a CompilationReceipt".into(),
        )
    })?;
    if receipt.mode != CompilationMode::ReleaseSealed {
        return Err(V2CompilerError::WireIntegrity(
            "Sealed<WireCartridgeManifestJson> requires CompilationMode::ReleaseSealed".into(),
        ));
    }
    match evidence {
        SealGuardEvidence::GrammarOnlyZeroWeights => {
            let is_pure_grammar = receipt.stages.len() == 1
                && matches!(
                    receipt.stages.values().next(),
                    Some(FitDisposition::GrammarOnly { .. })
                )
                && manifest.widened_slots == 0
                && manifest.effective_steered_banks().is_empty()
                && manifest.banks.is_empty()
                && manifest.permanent_static.is_empty()
                && manifest.recurrent_span_gates.is_empty()
                && manifest.native_slot_replacements.is_empty()
                && manifest.pin_intents.is_empty()
                && manifest.vocab_patches.is_empty();
            if !is_pure_grammar {
                return Err(V2CompilerError::WireIntegrity(
                    "GrammarOnlyZeroWeights seal rejected: manifest carries non-empty weight or recurrent gate edits".into(),
                ));
            }
        }
        SealGuardEvidence::VerifiedTensorGuards {
            worst_world_bf16_off_l2,
            bf16_ceiling_l2,
            sham_c1_receipt,
            active_minus_sham_guard_margin,
        } => {
            if !worst_world_bf16_off_l2.is_finite()
                || !bf16_ceiling_l2.is_finite()
                || *worst_world_bf16_off_l2 < 0.0
                || *bf16_ceiling_l2 <= 0.0
                || *worst_world_bf16_off_l2 > *bf16_ceiling_l2
            {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "BF16 worst-world guard leak {worst_world_bf16_off_l2:.6} exceeds ceiling {bf16_ceiling_l2:.6}"
                )));
            }
            if !sham_c1_receipt.target_frobenius_norm.is_finite()
                || !sham_c1_receipt.emitted_frobenius_norm.is_finite()
                || sham_c1_receipt.target_frobenius_norm <= 0.0
                || (sham_c1_receipt.emitted_frobenius_norm - sham_c1_receipt.target_frobenius_norm)
                    .abs()
                    > 1e-2 * sham_c1_receipt.target_frobenius_norm.max(1e-6)
                || !sham_c1_receipt.max_cosine_with_active.is_finite()
                || sham_c1_receipt.max_cosine_with_active.abs() > MAX_SEALED_SHAM_COSINE_TOL
                || !sham_c1_receipt.protected_subspace_leak_l2.is_finite()
                || !active_minus_sham_guard_margin.is_finite()
                || *active_minus_sham_guard_margin <= 0.0
            {
                return Err(V2CompilerError::WireIntegrity(
                    "sham_c1 guard verification failed norm parity, cosine orthogonality, or active-over-sham margin".into(),
                ));
            }
            if let Some(bisim) = &manifest.bisimulation_receipt {
                if !bisim.bisimulation_holds() {
                    return Err(V2CompilerError::WireIntegrity(
                        "Sealed manifest carries a failing bisimulation_receipt".into(),
                    ));
                }
            }
        }
    }
    Ok(Sealed {
        inner: manifest,
        _prop: ErasedGuardProp(()),
    })
}

/// Synthesize placement-matched `sham_c1` orthogonality evidence across a candidate manifest's
/// active parameters (`WidenedSwiglu`, `NativeSlotReplace`, `PinIntent`, `VocabPatches`, or `RecurrentSpanGates`).
pub(crate) fn synthesize_manifest_sham_c1_receipt(
    manifest: &WireCartridgeManifestJson,
    seed: u64,
) -> Result<ShamC1ControlReceipt, V2CompilerError> {
    if manifest.widened_slots > 0
        && (!manifest.permanent_static.is_empty() || !manifest.banks.is_empty())
    {
        let mut slot_only = manifest.clone();
        slot_only.vocab_patches.clear();
        slot_only.native_slot_replacements.clear();
        slot_only.pin_intents.clear();
        slot_only.recurrent_span_gates.clear();
        slot_only.bisimulation_receipt = None;
        slot_only.compilation = None;
        slot_only.bank_release = None;
        let (_, _, rcpt) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::WidenedSwiglu {
                active_manifest: Box::new(slot_only),
            },
            None,
            seed,
        )?;
        return Ok(rcpt);
    }

    // Flatten remaining non-widened active parameter vectors (native replacements, pin intents,
    // recurrent span gates, or vocab patches) and synthesize an exact orthogonal norm-matched sham.
    let mut active_flat: Vec<f64> = Vec::new();
    for edit in &manifest.native_slot_replacements {
        active_flat.extend(
            edit.gate_rows
                .iter()
                .chain(&edit.up_rows)
                .chain(&edit.down_cols)
                .map(|&v| f64::from(v)),
        );
    }
    for pin in &manifest.pin_intents {
        if let crate::wire::RailInitPolicy::FittedSemantic(fit) = &pin.rail_init {
            for slot in fit.slots.values() {
                for row in &slot.controls {
                    active_flat.extend(row.iter().map(|&v| f64::from(v)));
                }
                active_flat.extend(slot.readout.iter().map(|&v| f64::from(v)));
            }
        }
    }
    for gate in manifest.recurrent_span_gates.values() {
        for bias in gate.layers.values() {
            active_flat.extend(
                bias.in_proj_a_bias
                    .iter()
                    .chain(&bias.in_proj_b_bias)
                    .map(|&v| f64::from(v)),
            );
        }
    }
    for vp in &manifest.vocab_patches {
        active_flat.extend(vp.embed_row.iter().map(|&v| f64::from(v)));
        if let Some(u) = &vp.unembed_row {
            active_flat.extend(u.iter().map(|&v| f64::from(v)));
        }
    }
    let target_norm = l2_norm(&active_flat);
    if active_flat.len() < 2 || target_norm <= 0.0 {
        return Err(V2CompilerError::WireIntegrity(
            "cannot synthesize sham_c1 control for empty or 1-D non-grammar manifest".into(),
        ));
    }
    let mut rng = SplitMix64::new(seed);
    let mut cand = rng.randn_vec(active_flat.len());
    let inv = 1.0 / target_norm;
    let ah: Vec<f64> = active_flat.iter().map(|&v| v * inv).collect();
    for _ in 0..3 {
        let dot: f64 = cand.iter().zip(&ah).map(|(a, b)| a * b).sum();
        for (c, &u) in cand.iter_mut().zip(&ah) {
            *c -= dot * u;
        }
    }
    let cn = l2_norm(&cand);
    if cn <= 1e-12 {
        return Err(V2CompilerError::WireIntegrity(
            "degenerate sham_c1 orthogonalization".into(),
        ));
    }
    let scale = target_norm / cn;
    for c in &mut cand {
        *c *= scale;
    }
    let emitted = l2_norm(&cand);
    let cos = (cand
        .iter()
        .zip(&active_flat)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / (emitted * target_norm))
        .abs();
    Ok(ShamC1ControlReceipt {
        seed,
        placement_kind: "manifest_active_parameters".into(),
        target_frobenius_norm: target_norm,
        emitted_frobenius_norm: emitted,
        max_cosine_with_active: cos,
        protected_subspace_leak_l2: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::fitting::{CompilationReceipt, WorldFolds};
    use crate::wire::{
        ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireDeltaNetHeadGateBiasJson,
        WireRecurrentSpanGateJson, WireSlotEntryJson, DEFAULT_SWIGLU_LEAK_CEILING,
    };
    use portia_core::{CartridgeBank, LayerIndex, WireBankKey};
    use std::collections::{BTreeMap, BTreeSet};

    fn twelve_worlds(prefix: &str) -> BTreeSet<String> {
        (0..12).map(|i| format!("{prefix}_{i:02}")).collect()
    }

    fn sealed_test_manifest(mode: CompilationMode) -> WireCartridgeManifestJson {
        let mut m = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 32,
            widened_slots: 1,
            ..Default::default()
        };
        m.banks
            .entry(WireBankKey(CartridgeBank::OrientTrunk))
            .or_default()
            .insert(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: 32,
                    slot_hi: 33,
                    w_gate: vec![vec![0.25; 8]],
                    w_up: vec![vec![0.5; 8]],
                    w_down: vec![vec![0.125]; 8],
                    ..Default::default()
                }],
            );
        m.bisimulation_receipt = Some(WireBisimulationReceipt {
            headwind_audits: Vec::new(),
            margin_assists: Vec::new(),
            total_leaves_verified: 1,
            positive_rows_checked: 12,
            negative_rows_checked: 12,
            min_positive_gate_pre_silu: 1.25,
            max_negative_gate_pre_silu: -8.0,
            max_negative_swiglu_leak_l2: 0.01,
            leak_ceiling: DEFAULT_SWIGLU_LEAK_CEILING,
            min_positive_chordal_cosine: 0.92,
            mode_decode: ModeDecodeAudit::Unchecked,
            residual_source: ResidualSource::ObservedResiduals,
            post_bf16_forbidden_leak_rad: Some(0.005),
            post_bf16_forbidden_leak_tan: Some(0.005),
            epistemic_bridges: Vec::new(),
            deltanet_controls: Vec::new(),
            reflex_clamps: Vec::new(),
        });
        let folds = WorldFolds {
            fit: twelve_worlds("fit_w"),
            guard: twelve_worlds("guard_w"),
        };
        let sha = "a".repeat(64);
        let exec_sha = m.physical_executable_sha256().unwrap();
        m.compilation = Some(CompilationReceipt {
            native_origin: None,
            mode,
            plan_sha256: sha.clone(),
            capture_sha256: sha.clone(),
            fit_knobs_sha256: None,
            rapid_selection: None,
            numerical: Some(crate::wire::fitting::NumericalFitTransaction {
                request_sha256: sha.clone(),
                response_sha256: sha.clone(),
                coefficients_sha256: sha,
            }),
            executable_sha256: exec_sha,
            interference: None,
            measurements: BTreeMap::new(),
            required_packs: BTreeSet::from(["sql_core".to_string()]),
            packs: BTreeMap::from([("sql_core".to_string(), folds.clone())]),
            stages: BTreeMap::from([(
                "orient_0".to_string(),
                FitDisposition::Fitted { worlds: folds },
            )]),
        });
        m
    }

    #[test]
    fn sealed_witness_erases_prop_on_wire_and_rejects_violated_guards() {
        let candidate = sealed_test_manifest(CompilationMode::ReleaseSealed);
        let sham_rcpt =
            synthesize_manifest_sham_c1_receipt(&candidate, DEFAULT_SEAL_SHAM_SEED).expect("sham");
        let good_ev = SealGuardEvidence::VerifiedTensorGuards {
            worst_world_bf16_off_l2: 0.04,
            bf16_ceiling_l2: 0.25,
            sham_c1_receipt: sham_rcpt.clone(),
            active_minus_sham_guard_margin: 0.38,
        };

        // [control]: valid BF16 + sham_c1 evidence mints `Sealed` and serializes identically to `T`.
        let sealed = seal_verified_manifest(candidate.clone(), &good_ev).expect("mint sealed");
        let sealed_json = serde_json::to_string(&sealed).expect("serialize sealed");
        let raw_json = serde_json::to_string(&candidate).expect("serialize raw");
        assert_eq!(sealed_json, raw_json);

        // `RapidUnsealed` refuses to wrap a `ReleaseSealed` manifest.
        assert!(RapidUnsealed::try_new(candidate.clone()).is_err());

        // [witness 1]: worst-world BF16 leakage exceeding ceiling fails closed.
        let bad_bf16 = SealGuardEvidence::VerifiedTensorGuards {
            worst_world_bf16_off_l2: 0.26,
            bf16_ceiling_l2: 0.25,
            sham_c1_receipt: sham_rcpt.clone(),
            active_minus_sham_guard_margin: 0.38,
        };
        assert!(seal_verified_manifest(candidate.clone(), &bad_bf16).is_err());

        // [witness 2]: non-orthogonal sham_c1 or non-positive active-over-sham margin fails closed.
        let mut collinear_sham = sham_rcpt.clone();
        collinear_sham.max_cosine_with_active = 0.25;
        let bad_cos = SealGuardEvidence::VerifiedTensorGuards {
            worst_world_bf16_off_l2: 0.04,
            bf16_ceiling_l2: 0.25,
            sham_c1_receipt: collinear_sham,
            active_minus_sham_guard_margin: 0.38,
        };
        assert!(seal_verified_manifest(candidate.clone(), &bad_cos).is_err());

        let bad_margin = SealGuardEvidence::VerifiedTensorGuards {
            worst_world_bf16_off_l2: 0.04,
            bf16_ceiling_l2: 0.25,
            sham_c1_receipt: sham_rcpt.clone(),
            active_minus_sham_guard_margin: 0.0,
        };
        assert!(seal_verified_manifest(candidate.clone(), &bad_margin).is_err());

        // [witness 3]: `GrammarOnlyZeroWeights` rejects any manifest carrying tensor or MMU gate weights.
        assert!(
            seal_verified_manifest(candidate, &SealGuardEvidence::GrammarOnlyZeroWeights).is_err()
        );

        // [witness 4]: `WindTunnelRapid` manifest wraps in `RapidUnsealed` and cannot mint `Sealed`.
        let rapid_manifest = sealed_test_manifest(CompilationMode::WindTunnelRapid);
        assert!(seal_verified_manifest(rapid_manifest.clone(), &good_ev).is_err());
        let rapid = RapidUnsealed::try_new(rapid_manifest).expect("rapid escape hatch");
        let published = PublishedCartridge::WindTunnelRapid(rapid);
        assert!(!published.is_release_sealed());

        // [witness 5]: MMU-only `recurrent_span_gates` manifest synthesizes orthogonal `sham_c1`.
        let mut mmu = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            base_intermediate_size: 32,
            widened_slots: 0,
            ..Default::default()
        };
        mmu.recurrent_span_gates.insert(
            WireBankKey(CartridgeBank::ThinkingStance),
            WireRecurrentSpanGateJson {
                layers: BTreeMap::from([(
                    LayerIndex::new(0),
                    WireDeltaNetHeadGateBiasJson {
                        in_proj_a_bias: vec![0.0, 0.0, 0.0, 0.0],
                        in_proj_b_bias: vec![-3.5, -3.5, -3.5, -3.5],
                    },
                )]),
            },
        );
        let mmu_sham =
            synthesize_manifest_sham_c1_receipt(&mmu, DEFAULT_SEAL_SHAM_SEED).expect("mmu sham");
        assert!(mmu_sham.max_cosine_with_active <= MAX_SEALED_SHAM_COSINE_TOL);

        // [witness 6]: `build_release_seal_evidence` synthesizes `positive_margin = 1.0` for pure
        // MMU-only manifests, but refuses to synthesize positive guard margin when co-mounted
        // alongside unverified SwiGLU / static / native / vocab weight edits.
        let mmu_ev =
            crate::cartridge_compile::gpu_fit::publish::build_release_seal_evidence(&mmu)
                .expect("mmu seal evidence");
        assert!(matches!(
            mmu_ev,
            SealGuardEvidence::VerifiedTensorGuards {
                active_minus_sham_guard_margin,
                ..
            } if (active_minus_sham_guard_margin - 1.0).abs() < 1e-12
        ));
        let mut co_mounted = sealed_test_manifest(CompilationMode::ReleaseSealed);
        co_mounted.bisimulation_receipt = None;
        co_mounted.recurrent_span_gates = mmu.recurrent_span_gates.clone();
        co_mounted.compilation.as_mut().unwrap().executable_sha256 =
            co_mounted.physical_executable_sha256().unwrap();
        let co_mounted_ev =
            crate::cartridge_compile::gpu_fit::publish::build_release_seal_evidence(&co_mounted)
                .expect("co-mounted seal evidence");
        assert!(matches!(
            co_mounted_ev,
            SealGuardEvidence::VerifiedTensorGuards {
                active_minus_sham_guard_margin,
                ..
            } if active_minus_sham_guard_margin == 0.0
        ));
        assert!(
            seal_verified_manifest(co_mounted, &co_mounted_ev).is_err(),
            "co-mounting recurrent_span_gates alongside unverified SwiGLU slots must never bypass guard margin"
        );
    }
}
