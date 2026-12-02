//! Physical checkpoint and projection identity at the Rust/tensor-worker boundary.
use super::{bad, CaptureHistory, V2CompilerError, WireCartridgeManifestJson};
use crate::ir::regalloc::RegisterAllocationPlan;
use portia_arch::wire::deployment::{BankRoutingPlan, InstalledSubstrate};
use serde::{Deserialize, Serialize};
use std::{borrow::Borrow, collections::BTreeSet, path::PathBuf};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct StageSha256(String);

impl TryFrom<String> for StageSha256 {
    type Error = V2CompilerError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        if !portia_core::provenance::is_valid_sha256_hex(&value) {
            return Err(bad("stage identity must be a lowercase SHA-256 digest"));
        }
        Ok(Self(value))
    }
}

impl StageSha256 {
    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// The issuer retains the complete authenticated descriptor, including physically installed
/// recurrent ports and their phase roles. The worker independently reopens it by digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubstrateMount(InstalledSubstrate);

impl SubstrateMount {
    pub fn read(dir: &std::path::Path) -> Result<Self, V2CompilerError> {
        let installed = InstalledSubstrate::read(dir)?;
        installed.validate()?;
        Ok(Self(installed))
    }

    pub fn installed(&self) -> &InstalledSubstrate {
        &self.0
    }

    pub fn sha256(&self) -> &str {
        &self.0.sha256
    }
}

impl Serialize for SubstrateMount {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.sha256())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<usize>")]
pub struct NonEmptyStageGroups(BTreeSet<usize>);

impl TryFrom<Vec<usize>> for NonEmptyStageGroups {
    type Error = V2CompilerError;
    fn try_from(groups: Vec<usize>) -> Result<Self, Self::Error> {
        if groups.is_empty() || groups.windows(2).any(|w| w[0] >= w[1]) {
            return Err(bad(
                "overlay groups must be nonempty and strictly increasing",
            ));
        }
        Ok(Self(groups.into_iter().collect()))
    }
}

/// An authored routing policy also constrains requested phases when the substrate is bare.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StagePlacement<P> {
    PermanentStatic {},
    Routed { bank_routing_plan: P },
}
impl<'a> From<Option<&'a BankRoutingPlan>> for StagePlacement<&'a BankRoutingPlan> {
    fn from(plan: Option<&'a BankRoutingPlan>) -> Self {
        match plan {
            Some(bank_routing_plan) => Self::Routed { bank_routing_plan },
            None => Self::PermanentStatic {},
        }
    }
}
impl<P: Borrow<BankRoutingPlan>> StagePlacement<P> {
    pub(super) fn verify<M: Borrow<WireCartridgeManifestJson>>(
        &self,
        mount: &StageMount<M>,
        histories: &[CaptureHistory],
    ) -> Result<(), V2CompilerError> {
        let banks = super::super::replay::installed_banks(mount.manifest());
        match self {
            Self::PermanentStatic {} if !banks.is_empty() => Err(bad(
                "dynamic stage requires an explicit bank routing policy",
            )),
            Self::PermanentStatic {} => Ok(()),
            Self::Routed { bank_routing_plan } => {
                let routing = bank_routing_plan.borrow();
                routing.validate()?;
                if !banks.is_subset(&routing.steered_banks) {
                    return Err(bad(
                        "physical stage mounts a bank outside the registered routing",
                    ));
                }
                for history in histories {
                    history.verify_requested_banks(routing)?;
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum OverlayRealization {
    Runtime {},
    InstalledNative {
        path: PathBuf,
        installed_substrate_sha256: StageSha256,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayMount<M> {
    groups: NonEmptyStageGroups,
    executable_sha256: StageSha256,
    manifest: M,
    realization: OverlayRealization,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StageMount<M> {
    Substrate {},
    Overlay(OverlayMount<M>),
}

impl<'a> StageMount<&'a WireCartridgeManifestJson> {
    /// This is the boundary between a scheduler projection and a transportable mount.
    /// Only a native clipboard needs an exported checkpoint before the worker starts.
    pub fn from_projection(
        allocation: &RegisterAllocationPlan,
        groups: &BTreeSet<usize>,
        manifest: Option<&'a WireCartridgeManifestJson>,
        install_native: impl FnOnce(&WireCartridgeManifestJson) -> Result<PathBuf, V2CompilerError>,
    ) -> Result<Self, V2CompilerError> {
        let Some(manifest) = manifest else {
            return if groups.is_empty() {
                Ok(Self::Substrate {})
            } else {
                Err(bad("mounted groups require a projected executable"))
            };
        };
        let groups = NonEmptyStageGroups::try_from(groups.iter().copied().collect::<Vec<_>>())?;
        let executable_sha256 = allocated_digest(manifest, &groups, allocation)?;
        let realization = if manifest.pin_intents.is_empty() {
            OverlayRealization::Runtime {}
        } else {
            let path = install_native(manifest)?
                .canonicalize()
                .map_err(|e| bad(format!("cannot open installed native stage: {e}")))?;
            let installed = InstalledSubstrate::read(&path)?;
            OverlayRealization::InstalledNative {
                path,
                installed_substrate_sha256: installed.sha256.try_into()?,
            }
        };
        Ok(Self::Overlay(OverlayMount {
            groups,
            executable_sha256,
            manifest,
            realization,
        }))
    }
}

impl<M: Borrow<WireCartridgeManifestJson>> StageMount<M> {
    pub fn manifest(&self) -> Option<&WireCartridgeManifestJson> {
        match self {
            Self::Substrate {} => None,
            Self::Overlay(o) => Some(o.manifest.borrow()),
        }
    }
    pub fn executable_sha256(&self) -> Option<&str> {
        match self {
            Self::Substrate {} => None,
            Self::Overlay(o) => Some(&o.executable_sha256.0),
        }
    }
    pub fn has_groups(&self, groups: &BTreeSet<usize>) -> bool {
        match self {
            Self::Substrate {} => groups.is_empty(),
            Self::Overlay(o) => o.groups.0 == *groups,
        }
    }
    pub(super) fn verify_realization(&self) -> Result<(), V2CompilerError> {
        let Self::Overlay(o) = self else {return Ok(());};
        if matches!(&o.realization, OverlayRealization::InstalledNative { path, .. } if !path.is_absolute())
            || o.manifest.borrow().pin_intents.is_empty() != matches!(o.realization, OverlayRealization::Runtime {})
        {
            return Err(bad("physical stage executable or realization differs from its allocated projection"));
        }
        Ok(())
    }
    pub(super) fn verify_projection(
        &self,
        allocation: &RegisterAllocationPlan,
    ) -> Result<(), V2CompilerError> {
        self.verify_realization()?;
        if let Self::Overlay(o)=self {
            if allocated_digest(o.manifest.borrow(), &o.groups, allocation)? != o.executable_sha256 {
                return Err(bad("physical stage executable or realization differs from its allocated projection"));
            }
        }
        Ok(())
    }
    pub(super) fn identity(&self, substrate: &StageSha256) -> ObservedMount {
        match self {
            Self::Substrate {} => ObservedMount::Substrate { installed_substrate_sha256: substrate.clone() },
            Self::Overlay(o) => ObservedMount::Overlay {
                groups: o.groups.clone(),
                executable_sha256: o.executable_sha256.clone(),
                installed_substrate_sha256: match &o.realization {
                    OverlayRealization::Runtime {} => substrate.clone(),
                    OverlayRealization::InstalledNative { installed_substrate_sha256, .. } => installed_substrate_sha256.clone(),
                },
            }
        }
    }

    pub(super) fn observed(&self, substrate: &str, actual: &ObservedMount) -> bool {
        StageSha256::try_from(substrate.to_owned()).is_ok_and(|source| self.identity(&source) == *actual)
    }

}

// Reproject even archived requests. Only the coefficients at the requested global groups
// may contribute to the executable hash, including for purely permanent stage manifests.
fn allocated_digest(
    manifest: &WireCartridgeManifestJson,
    groups: &NonEmptyStageGroups,
    allocation: &RegisterAllocationPlan,
) -> Result<StageSha256, V2CompilerError> {
    let projection = crate::lowering::project_stage_manifest(manifest, allocation, &groups.0)?
        .ok_or_else(|| bad("overlay is missing its physical projection"))?;
    let digest = manifest.physical_executable_sha256()?;
    if projection.physical_executable_sha256()? != digest {
        return Err(bad(
            "stage manifest contains physical edits outside its allocated groups",
        ));
    }
    digest.try_into()
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservedMount {
    Substrate {
        installed_substrate_sha256: StageSha256,
    },
    Overlay {
        groups: NonEmptyStageGroups,
        executable_sha256: StageSha256,
        installed_substrate_sha256: StageSha256,
    },
}

impl ObservedMount {
    /// Logical consumers may share an allocated span. Only the installed checkpoint and
    /// address-bearing executable affect the forward; the original response keeps its groups.
    pub(super) fn physical(&self) -> (Option<&StageSha256>, &StageSha256) {
        match self {
            Self::Substrate { installed_substrate_sha256 } => (None, installed_substrate_sha256),
            Self::Overlay { executable_sha256, installed_substrate_sha256, .. } => {
                (Some(executable_sha256), installed_substrate_sha256)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{regalloc::allocate_neural_registers, Locus, Organ};
    use crate::numerics::sod::ChordalAngleRad;
    use crate::wire::WireSlotEntryJson;
    use portia_core::LayerIndex;
    use serde_json::{json, Value};

    #[test]
    fn mounted_response_requires_the_observed_checkpoint_executable_and_exact_groups(
    ) -> anyhow::Result<()> {
        let source = "8".repeat(64);
        let stage = Locus::new().drives(Organ::MarginAssist {
            layer: LayerIndex::new(1),
            angle: ChordalAngleRad::new(4f64.to_radians()),
            target_dir: vec![],
        });
        let alloc = allocate_neural_registers(&stage, 2)?;
        let build = |groups, projected| {
            StageMount::from_projection(&alloc, groups, projected, |_| {
                Err(bad(
                    "static stage unexpectedly requested a native checkpoint",
                ))
            })
        };
        let empty = BTreeSet::new();
        let original = build(&empty, None)?;
        let stock_response = json!({"kind":"substrate","installed_substrate_sha256":source});
        assert!(original.observed(&source, &serde_json::from_value(stock_response.clone())?));
        let mut crossed = stock_response;
        crossed["groups"] = json!([0]);
        assert!(serde_json::from_value::<ObservedMount>(crossed).is_err());

        let entries = vec![serde_json::from_value::<WireSlotEntryJson>(json!({
            "slot_lo":8,"slot_hi":10,"w_gate":[[1.],[0.]],"w_up":[[0.],[1.]],"w_down":[[1.,0.]]
        }))?];
        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 8,
            widened_slots: 2,
            ..Default::default()
        };
        manifest
            .permanent_static
            .insert(LayerIndex::new(1), entries.clone());
        let group = BTreeSet::from([0]);
        assert!(build(&group, None).is_err());
        assert!(build(&empty, Some(&manifest)).is_err());
        let unknown_group = BTreeSet::from([1]);
        assert!(build(&unknown_group, Some(&manifest)).is_err());
        let overlay = build(&group, Some(&manifest))?;
        let observed = json!({
            "kind":"overlay","groups":[0],"installed_substrate_sha256":source,
            "executable_sha256":manifest.physical_executable_sha256()?,
        });
        assert!(overlay.observed(&source, &serde_json::from_value(observed.clone())?));
        assert!(!original.observed(&source, &serde_json::from_value(observed.clone())?));
        for (field, replacement) in [
            ("groups", json!([1])),
            ("executable_sha256", json!("3".repeat(64))),
            ("installed_substrate_sha256", json!("7".repeat(64))),
        ] {
            let mut swapped = observed.clone();
            swapped[field] = replacement;
            assert!(!overlay.observed(&source, &serde_json::from_value(swapped)?));
        }
        for (field, invalid) in [
            ("groups", json!([])),
            ("groups", json!([0, 0])),
            ("groups", json!([2, 1])),
            ("groups", Value::Null),
            ("executable_sha256", json!("BAD")),
            ("executable_sha256", Value::Null),
        ] {
            let mut malformed = observed.clone();
            malformed[field] = invalid;
            assert!(serde_json::from_value::<ObservedMount>(malformed).is_err());
        }
        let serialized = serde_json::to_value(&overlay)?;
        assert_eq!(serialized["realization"], json!({"kind":"runtime"}));
        let archived: StageMount<WireCartridgeManifestJson> =
            serde_json::from_value(serialized.clone())?;
        archived.verify_projection(&alloc)?;
        let mut tainted = serialized;
        tainted["executable_sha256"] = json!("1".repeat(64));
        assert!(
            serde_json::from_value::<StageMount<WireCartridgeManifestJson>>(tainted)?
                .verify_projection(&alloc)
                .is_err()
        );
        let mut unrelated = manifest.clone();
        unrelated
            .permanent_static
            .insert(LayerIndex::new(2), entries);
        assert!(build(&group, Some(&unrelated)).is_err());
        Ok(())
    }
}
