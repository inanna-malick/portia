//! An exhaustive phase-bank routing contract for one installed native checkpoint.
mod rapid;
pub use rapid::{PhysicalGroupRecord, RapidBankProjection};
pub mod recurrent;
mod shard_cache;
mod substrate;
#[cfg(test)]
mod tests;
use super::manifest::{ManifestCoordKey, WireCartridgeManifest};
use crate::error::V2CompilerError;
use portia_core::exo::ExoChannel;
use portia_core::{CartridgeBank, ExoRoleStance, Mode, PrefillSegmentKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
pub use shard_cache::{verify_resident_shard_stamps, with_resident_shard_cache};
pub use substrate::InstalledSubstrate;

fn invalid(e: impl std::fmt::Display) -> V2CompilerError {
    V2CompilerError::WireIntegrity(e.to_string())
}
fn hash_record(domain: &[u8], value: &impl Serialize) -> Result<String, V2CompilerError> {
    let mut h = Sha256::new();
    h.update(domain);
    h.update([0]);
    serde_json::to_writer(&mut h, value).map_err(invalid)?;
    Ok(format!("{:x}", h.finalize()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BankProtocol {
    QwenPreThinkWithPlan,
    QwenPostThinkDirect,
    InklingExo,
}

impl BankProtocol {
    pub fn for_family(family: &portia_core::ModelFamily) -> Option<Self> {
        use portia_core::ModelFamily;
        match family {
            ModelFamily::Inkling2Mini => Some(Self::InklingExo),
            ModelFamily::Qwen3 { .. } | ModelFamily::Qwen3_5 { .. } => {
                Some(match family.default_qwen_wire_style() {
                    portia_core::QwenTurnWireStyle::PreThinkWithPlan => Self::QwenPreThinkWithPlan,
                    portia_core::QwenTurnWireStyle::PostThinkDirect => Self::QwenPostThinkDirect,
                })
            }
            ModelFamily::CustomRepo(_) => None,
        }
    }

    pub fn reachable_banks(self) -> BTreeSet<CartridgeBank> {
        use CartridgeBank as B;
        let mut set = BTreeSet::from([B::Base, B::OrientTrunk]);
        match self {
            Self::InklingExo => {
                set.extend(ExoRoleStance::ALL.map(B::ExoRole));
                set.extend(ExoChannel::ALL.map(B::ExoPayload));
                set.extend(ExoChannel::ALL.map(B::ExoPlan));
            }
            Self::QwenPreThinkWithPlan | Self::QwenPostThinkDirect => {
                set.extend(
                    [
                        PrefillSegmentKind::User,
                        PrefillSegmentKind::Schema,
                        PrefillSegmentKind::ToolObs,
                    ]
                    .map(B::PrefillSegment),
                );
                set.extend(Mode::ALL.map(B::ModePayload));
                if self == Self::QwenPreThinkWithPlan {
                    set.extend(Mode::ALL.map(B::ModePlan));
                } else {
                    set.insert(B::ThinkingStance);
                }
            }
        }
        set
    }
}

/// Phase policy from the declarative plan; each reachable phase has exactly one disposition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BankRoutingPlan {
    pub protocol: BankProtocol,
    #[serde(deserialize_with = "distinct_banks")]
    pub steered_banks: BTreeSet<CartridgeBank>,
    #[serde(deserialize_with = "distinct_banks")]
    pub declared_base_passthrough_banks: BTreeSet<CartridgeBank>,
}

fn distinct_banks<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeSet<CartridgeBank>, D::Error> {
    let input = Vec::<CartridgeBank>::deserialize(d)?;
    let size = input.len();
    let banks: BTreeSet<_> = input.into_iter().collect();
    if banks.len() != size {
        return Err(serde::de::Error::custom("duplicate declared bank"));
    }
    Ok(banks)
}

impl BankRoutingPlan {
    /// Identify both the native turn grammar and all explicit per-mode overrides.
    pub fn grammar_sha256(
        &self,
        mode_grammars: &std::collections::BTreeMap<Mode, portia_core::GrammarCartridgeSpec>,
    ) -> Result<String, V2CompilerError> {
        hash_record(
            b"portia.native.grammar-program.v1",
            &(self.protocol, mode_grammars),
        )
    }

    pub fn validate(&self) -> Result<(), V2CompilerError> {
        if self.steered_banks.contains(&CartridgeBank::Base)
            || !self
                .declared_base_passthrough_banks
                .is_disjoint(&self.steered_banks)
            || self
                .steered_banks
                .union(&self.declared_base_passthrough_banks)
                .copied()
                .collect::<BTreeSet<_>>()
                != self.protocol.reachable_banks()
        {
            return Err(invalid(
                "steered and passthrough banks must partition every reachable phase",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicBankRelease {
    #[serde(flatten)]
    pub routing: BankRoutingPlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rapid_projection: Option<RapidBankProjection>,
    pub mode: super::fitting::CompilationMode,
    pub compute_dtype: portia_core::ComputeDtype,
    pub installed_substrate: InstalledSubstrate,
    pub widened_slots: usize,
    pub bank_payloads_sha256: String,
    /// Binds the physical brakes to the fit, folds and measured co-mounted writers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headwind_audits_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutters: Option<recurrent::VerifiedShutterReplay>,
    /// Original native compilation, installed projection and physical guard cohort.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_origin_sha256: Option<String>,
    pub replay_sha256: String,
}
impl DynamicBankRelease {
    pub fn resolve(&self, requested: CartridgeBank) -> Result<CartridgeBank, V2CompilerError> {
        if self.routing.steered_banks.contains(&requested) {
            Ok(requested)
        } else if self
            .routing
            .declared_base_passthrough_banks
            .contains(&requested)
        {
            Ok(CartridgeBank::Base)
        } else {
            Err(invalid(format!(
                "bank {requested} is unreachable under {:?}",
                self.routing.protocol
            )))
        }
    }

    fn replay_digest(&self) -> Result<String, V2CompilerError> {
        let overlay = hash_record(
            b"portia.dynamic_release.v1",
            &(
                self.routing.protocol,
                self.widened_slots,
                self.mode,
                self.compute_dtype,
                &self.routing.steered_banks,
                &self.routing.declared_base_passthrough_banks,
                &self.installed_substrate.sha256,
                &self.bank_payloads_sha256,
            ),
        )?;
        let overlay = if let Some(projection) = &self.rapid_projection {
            hash_record(b"portia.dynamic_release.rapid_projection.v1", &(overlay, projection))?
        } else { overlay };
        let overlay = if let Some(sha) = &self.headwind_audits_sha256 {
            if !portia_core::provenance::is_valid_sha256_hex(sha) {
                return Err(invalid("invalid bank headwind audit commitment"));
            }
            hash_record(b"portia.dynamic_release.headwinds.v1", &(overlay, sha))?
        } else { overlay };
        match (self.recurrent_shutter_sha256()?, &self.native_origin_sha256) {
            (Some(proof), Some(origin)) if portia_core::provenance::is_valid_sha256_hex(origin) => {
                hash_record(
                    b"portia.dynamic_release.recurrent.v2",
                    &(overlay, proof, origin),
                )
            }
            (None, None) => Ok(overlay),
            _ => Err(invalid(
                "a recurrent release requires its original native compilation and shutter proof",
            )),
        }
    }

    pub fn recurrent_shutter_sha256(&self) -> Result<Option<String>, V2CompilerError> {
        self.recurrent_shutters
            .as_ref()
            .map(|proof| hash_record(b"portia.recurrent.shutter.replay.v1", proof))
            .transpose()
    }

    /// Verify the worker-reported content commitment before admitting a remote mount.
    pub fn verify_commitment(&self) -> Result<(), V2CompilerError> {
        self.routing.validate()?;
        if let Some(projection) = &self.rapid_projection {
            if self.mode != super::fitting::CompilationMode::WindTunnelRapid || self.routing != projection.effective_routing()? {
                return Err(invalid("bank policy differs from its measured Rapid projection"));
            }
        }
        self.installed_substrate.validate()?;
        if self
            .installed_substrate
            .recurrent_host
            .as_ref()
            .is_some_and(|host| {
                matches!(
                    host.native_source,
                    recurrent::NativeSourceCommitment::StageProjection { .. }
                )
            })
        {
            return Err(invalid(
                "a private staged projection cannot authorize a bank release",
            ));
        }
        match (
            &self.installed_substrate.recurrent_host,
            &self.recurrent_shutters,
        ) {
            (Some(host), Some(proof)) => proof.validate(
                host,
                &self.routing,
                &self.installed_substrate.sha256,
                &self.bank_payloads_sha256,
            )?,
            (None, None) => (),
            _ => {
                return Err(invalid(
                    "resident recurrent host and verified shutter replay must be present together",
                ))
            }
        }
        if !portia_core::provenance::is_valid_sha256_hex(&self.bank_payloads_sha256)
            || self.replay_digest()? != self.replay_sha256
        {
            return Err(invalid("invalid dynamic bank release replay commitment"));
        }
        Ok(())
    }

    fn validate<K: ManifestCoordKey>(
        &self,
        cart: &WireCartridgeManifest<K>,
    ) -> Result<(), V2CompilerError> {
        self.verify_commitment()?;
        if self.headwind_audits_sha256 != cart.headwind_audits_sha256()? {
            return Err(invalid("bank release differs from its measured headwind audits"));
        }
        if cart.bisimulation_receipt.as_ref().is_some_and(|observed| {
            !observed.headwind_audits.is_empty() && !observed.compute_acceptance().headwind_ok
        }) {
            return Err(invalid("bank release carries a failed headwind control"));
        }
        cart.verify_headwind_targets()?;
        cart.verify_physical_executable()?;
        let archive_protocol = cart
            .model_family()?
            .and_then(|id| portia_core::ModelFamily::parse_flexible(id).ok())
            .as_ref()
            .and_then(BankProtocol::for_family);
        if archive_protocol.is_some_and(|p| p != self.routing.protocol) {
            return Err(invalid(
                "declared bank routing protocol differs from the checkpoint family",
            ));
        }
        let receipt = cart
            .compilation
            .as_ref()
            .ok_or_else(|| invalid("a dynamic bank release requires its compilation receipt"))?;
        let sparse = receipt.interference.as_ref().is_some_and(|proof| !proof.omitted_groups.is_empty());
        if sparse != self.rapid_projection.is_some() {
            return Err(invalid("sparse bank replay must retain its declared source policy"));
        }
        if let Some(projection) = &self.rapid_projection {
            projection.verify_compilation(receipt)?;
        }
        match (
            &self.installed_substrate.recurrent_host,
            &receipt.native_origin,
        ) {
            (Some(host), Some(origin)) => {
                origin.validate_for_overlay(&self.installed_substrate.sha256, host, receipt)?;
                if self.native_origin_sha256.as_ref() != Some(&origin.physical_sha256()?) {
                    return Err(invalid("native origin differs from the release commitment"));
                }
            }
            (None, None) => {}
            _ => {
                return Err(invalid(
                    "an installed recurrent host requires its original native compilation",
                ))
            }
        }
        let grammar_only = receipt.stages.len() == 1
            && matches!(
                receipt.stages.values().next(),
                Some(super::fitting::FitDisposition::GrammarOnly { .. })
            );
        if let Some(super::fitting::FitDisposition::GrammarOnly { grammar_sha256 }) =
            receipt.stages.values().next()
        {
            if grammar_sha256 != &self.routing.grammar_sha256(&cart.mode_grammars)? {
                return Err(invalid(
                    "grammar-only release differs from the executable native grammar",
                ));
            }
        }
        let inkling_global_overlay = !grammar_only
            && self.routing.protocol == BankProtocol::InklingExo
            && archive_protocol == Some(BankProtocol::InklingExo)
            && (!cart.vocab_patches.is_empty() || cart.inkling_brakes.is_some());
        if cart
            .checkpoint_compatibility
            .as_ref()
            .map_or(portia_core::ComputeDtype::Bfloat16, |k| k.compute_dtype())
            != self.compute_dtype
            || receipt.mode != self.mode
            || (self.routing.steered_banks.is_empty() != grammar_only && !inkling_global_overlay)
            || (grammar_only && self.mode != super::fitting::CompilationMode::ReleaseSealed)
        {
            return Err(invalid(
                "bank routing does not implement the declared fitted or grammar-only disposition",
            ));
        }
        let available: BTreeSet<_> = cart.banks.keys().map(|k| k.bank()).collect();
        if self.routing.steered_banks != available
            || cart.banks.values().any(|l| l.values().all(Vec::is_empty))
        {
            return Err(invalid("release bank payloads and declared passthrough must partition every reachable phase"));
        }
        if !cart.native_slot_replacements.is_empty()
            || !cart.permanent_static.is_empty()
            || !cart.pin_intents.is_empty()
            || (!cart.vocab_patches.is_empty() && !inkling_global_overlay)
            || (cart.inkling_brakes.is_some() && !inkling_global_overlay)
        {
            return Err(invalid("install native, recurrent and vocabulary edits in the checkpoint before sealing a dynamic release"));
        }
        if cart.base_intermediate_size != self.installed_substrate.base_intermediate_size
            || self.widened_slots != cart.widened_slots
            || cart.physical_executable_sha256()? != self.bank_payloads_sha256
        {
            return Err(invalid(
                "dynamic bank release width, executable or replay digest changed",
            ));
        }
        if let Some(proof) = &self.recurrent_shutters {
            verify_shutter_drivers(cart, proof)?;
        }
        Ok(())
    }
}

/// Hash one physical dynamic-bank driver including its phase, layer and exact emitted slot matrix.
pub fn shutter_driver_sha256(
    bank: CartridgeBank,
    layer: portia_core::LayerIndex,
    entry: &super::WireSlotEntryJson,
) -> Result<String, V2CompilerError> {
    hash_record(b"portia.recurrent.shutter.driver.v1", &(bank, layer, entry))
}

fn verify_shutter_drivers<K: ManifestCoordKey>(
    cart: &WireCartridgeManifest<K>,
    proof: &recurrent::VerifiedShutterReplay,
) -> Result<(), V2CompilerError> {
    let entries = |bank, layer| {
        cart.banks
            .get(&portia_core::WireBankKey(bank))
            .into_iter()
            .flat_map(move |layers| {
                layers
                    .iter()
                    .filter(move |(k, _)| k.as_layer_index() == Some(layer))
                    .flat_map(|(_, values)| values)
            })
    };
    for phase in &proof.probes {
        if let Some(driver) = &phase.driver {
            let mut matches = entries(phase.bank, driver.layer)
                .filter(|e| e.slot_lo < driver.slot_hi && driver.slot_lo < e.slot_hi);
            let entry = matches
                .next()
                .ok_or_else(|| invalid("missing shutter bank driver"))?;
            if matches.next().is_some()
                || entry.slot_lo != driver.slot_lo
                || entry.slot_hi != driver.slot_hi
                || shutter_driver_sha256(phase.bank, driver.layer, entry)?
                    != driver.coefficients_sha256
            {
                return Err(invalid(
                    "shutter driver differs from the actual phase bank coefficients",
                ));
            }
            for peer in &proof.probes {
                if peer.bank == phase.bank
                    && peer.slot != phase.slot
                    && peer.driver.as_ref().is_some_and(|d| {
                        d.layer == driver.layer
                            && d.slot_lo < driver.slot_hi
                            && driver.slot_lo < d.slot_hi
                            && !(d.slot_lo == driver.slot_lo && d.slot_hi == driver.slot_hi
                                && d.coefficients_sha256 == driver.coefficients_sha256
                                && driver.layer.get() == 0
                                && super::dark_frame::is_homogeneous_producer(entry))
                    })
                {
                    return Err(invalid(
                        "independent shutter slots claim overlapping drivers",
                    ));
                }
                if peer.slot == phase.slot
                    && peer.driver.is_none()
                    && entries(peer.bank, driver.layer)
                        .any(|e| e.slot_lo < driver.slot_hi && driver.slot_lo < e.slot_hi)
                {
                    return Err(invalid(
                        "off phase carries an active recurrent shutter slot",
                    ));
                }
            }
        }
    }
    Ok(())
}

impl<K: ManifestCoordKey> WireCartridgeManifest<K> {
    fn headwind_audits_sha256(&self) -> Result<Option<String>, V2CompilerError> {
        let Some(observed) = self.bisimulation_receipt.as_ref().filter(|r| !r.headwind_audits.is_empty()) else {
            return Ok(None);
        };
        let compilation = self.compilation.as_ref()
            .ok_or_else(|| invalid("dynamic headwind release requires its measured compilation"))?;
        // The same staged executable can have different numerical transactions, held-out
        // worlds and measured Fisher effects. Bind the evidence for every sibling.
        hash_record(b"portia.headwind.audits.v2", &(&observed.headwind_audits, compilation)).map(Some)
    }

    pub fn verify_dynamic_bank_release(&self) -> Result<(), V2CompilerError> {
        if let Some(release) = &self.bank_release {
            release.validate(self)?;
        } else if self
            .compilation
            .as_ref()
            .is_some_and(|receipt| receipt.native_origin.is_some())
        {
            return Err(invalid("native origin requires an exhaustive bank release for its installed recurrent host"));
        }
        Ok(())
    }

    /// Seal the exhaustive phase routing and its measured evidence against the installed substrate.
    pub fn bind_dynamic_bank_release(
        &mut self,
        routing: &BankRoutingPlan,
        installed_substrate: InstalledSubstrate,
        proof: Option<recurrent::VerifiedShutterReplay>,
        rapid_projection: Option<RapidBankProjection>,
    ) -> Result<(), V2CompilerError> {
        let receipt = self
            .compilation
            .as_ref()
            .ok_or_else(|| invalid("bind compilation receipt before bank routing"))?;
        let mut release = DynamicBankRelease {
            routing: routing.clone(),
            rapid_projection,
            compute_dtype: self
                .checkpoint_compatibility
                .as_ref()
                .map_or(portia_core::ComputeDtype::Bfloat16, |k| k.compute_dtype()),
            mode: receipt.mode,
            native_origin_sha256: receipt
                .native_origin
                .as_ref()
                .map(|origin| origin.physical_sha256())
                .transpose()?,
            installed_substrate,
            widened_slots: self.widened_slots,
            bank_payloads_sha256: self.physical_executable_sha256()?,
            headwind_audits_sha256: self.headwind_audits_sha256()?,
            replay_sha256: String::new(),
            recurrent_shutters: proof,
        };
        release.replay_sha256 = release.replay_digest()?;
        release.validate(self)?;
        if self
            .bank_release
            .as_ref()
            .is_some_and(|old| old != &release)
        {
            return Err(invalid("attempt to rebind a sealed bank release"));
        }
        self.bank_release = Some(release);
        Ok(())
    }
}
