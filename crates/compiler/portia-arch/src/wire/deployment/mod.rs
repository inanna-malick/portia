//! An exhaustive phase-bank routing contract for one installed native checkpoint.
mod substrate;
use super::manifest::{ManifestCoordKey, WireCartridgeManifest};
use crate::error::V2CompilerError;
use portia_core::exo::ExoChannel;
use portia_core::{CartridgeBank, ExoRoleStance, Mode, PrefillSegmentKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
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
    pub installed_substrate: InstalledSubstrate,
    pub bank_payloads_sha256: String,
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
        hash_record(
            b"portia.dynamic_release.v1",
            &(
                self.routing.protocol,
                &self.routing.steered_banks,
                &self.routing.declared_base_passthrough_banks,
                &self.installed_substrate.sha256,
                &self.bank_payloads_sha256,
            ),
        )
    }

    fn validate<K: ManifestCoordKey>(
        &self,
        cart: &WireCartridgeManifest<K>,
    ) -> Result<(), V2CompilerError> {
        self.installed_substrate.validate()?;
        let available: BTreeSet<_> = cart.banks.keys().map(|k| k.bank()).collect();
        self.routing.validate()?;
        if self.routing.steered_banks != available
            || cart.banks.values().any(|l| l.values().all(Vec::is_empty))
        {
            return Err(invalid("release bank payloads and declared passthrough must partition every reachable phase"));
        }
        if !cart.native_slot_replacements.is_empty()
            || !cart.pin_intents.is_empty()
            || !cart.vocab_patches.is_empty()
        {
            return Err(invalid("install native, recurrent and vocabulary edits in the checkpoint before sealing a dynamic release"));
        }
        if cart.base_intermediate_size != self.installed_substrate.base_intermediate_size
            || cart.physical_executable_sha256()? != self.bank_payloads_sha256
            || self.replay_digest()? != self.replay_sha256
        {
            return Err(invalid(
                "dynamic bank release width, executable or replay digest changed",
            ));
        }
        Ok(())
    }
}

impl<K: ManifestCoordKey> WireCartridgeManifest<K> {
    pub fn verify_dynamic_bank_release(&self) -> Result<(), V2CompilerError> {
        if let Some(release) = &self.bank_release {
            release.validate(self)?;
        }
        Ok(())
    }

    /// The recipe must enumerate both sides of the phase policy. Never infer
    /// passthrough by subtracting missing payloads during loading or sealing.
    pub fn bind_dynamic_bank_release(
        &mut self,
        routing: &BankRoutingPlan,
        installed_substrate: InstalledSubstrate,
    ) -> Result<(), V2CompilerError> {
        let mut release = DynamicBankRelease {
            routing: routing.clone(),
            installed_substrate,
            bank_payloads_sha256: self.physical_executable_sha256()?,
            replay_sha256: String::new(),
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
