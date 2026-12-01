//! A fitted native program carried forward into an independently recaptured bank overlay.
use super::{CompilationMode, CompilationReceipt};
use crate::{
    error::V2CompilerError,
    ir_id::ClipboardSlotId,
    wire::deployment::recurrent::{NativeSourceCommitment, RecurrentHost},
};
use portia_core::provenance::is_valid_sha256_hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeOrigin {
    pub source_substrate_sha256: String,
    pub installed_substrate_sha256: String,
    pub source_manifest_sha256: String,
    pub host: RecurrentHost,
    pub slot_stages: BTreeMap<ClipboardSlotId, String>,
    pub compilation: Box<CompilationReceipt>,
}
impl NativeOrigin {
    /// Includes the original fit and guard disposition, omissions and the native executable.
    pub fn physical_sha256(&self) -> Result<String, V2CompilerError> {
        let mut h = Sha256::new();
        h.update(b"portia.compiled.native-origin.v1\0");
        serde_json::to_writer(&mut h, self)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        Ok(format!("{:x}", h.finalize()))
    }

    pub fn validate_for_overlay(
        &self,
        installed_sha256: &str,
        host: &RecurrentHost,
        overlay: &CompilationReceipt,
    ) -> Result<(), V2CompilerError> {
        let invalid = |s: &str| V2CompilerError::WireIntegrity(s.into());
        host.validate()?;
        let native = &self.compilation;
        if ![
            &self.source_substrate_sha256,
            &self.installed_substrate_sha256,
            &self.source_manifest_sha256,
        ]
        .iter()
        .all(|s| is_valid_sha256_hex(s))
            || installed_sha256 != self.installed_substrate_sha256
            || self.source_substrate_sha256 == self.installed_substrate_sha256
            || host != &self.host
            || native.executable_sha256 != host.pin_executable_sha256
            || native.native_origin.is_some()
            || native.numerical.is_none()
            || native.interference.is_none()
            || native.plan_sha256 == overlay.plan_sha256
            || native.capture_sha256 == overlay.capture_sha256
            || (overlay.mode == CompilationMode::ReleaseSealed
                && native.mode != CompilationMode::ReleaseSealed)
        {
            return Err(invalid("native fit, substrate transition, source/overlay separation or compilation mode is unverified"));
        }
        let upstream = NativeSourceCommitment::published(
            self.source_substrate_sha256.clone(),
            self.source_manifest_sha256.clone(),
            native,
            &self.slot_stages,
        )?;
        if upstream != host.native_source {
            return Err(invalid(
                "original fitting receipt or source differs from the installed native commitment",
            ));
        }
        let active = host.slots.iter().map(|s| s.slot).collect::<BTreeSet<_>>();
        let physical = active
            .iter()
            .copied()
            .chain(host.protected_siblings.iter().map(|s| s.id))
            .collect::<BTreeSet<_>>();
        let fitted = self.slot_stages.keys().copied().collect::<BTreeSet<_>>();
        if !active.is_subset(&fitted) || !fitted.is_subset(&physical) {
            return Err(invalid(
                "installed register census differs from the native compilation's fitted duties",
            ));
        }
        let mut assignments = BTreeMap::new();
        for origin in [native.as_ref(), overlay] {
            for (pack, folds) in &origin.packs {
                for (guard, worlds) in [(false, &folds.fit), (true, &folds.guard)] {
                    for world in worlds {
                        let assignment = (pack, guard);
                        if assignments
                            .insert(world, assignment)
                            .is_some_and(|previous| previous != assignment)
                        {
                            return Err(invalid("native and overlay evidence assign a physical world to different packs or folds"));
                        }
                    }
                }
            }
        }
        if overlay.mode == CompilationMode::ReleaseSealed
            && native
                .packs
                .iter()
                .any(|(p, f)| overlay.packs.get(p).is_some_and(|g| g != f))
        {
            return Err(invalid(
                "native and overlay have different release rosters in a shared pack",
            ));
        }
        Ok(())
    }
}
