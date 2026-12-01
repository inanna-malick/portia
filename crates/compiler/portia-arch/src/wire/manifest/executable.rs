//! Canonical full-executable bindings for measured margin and headwind receipts.
use super::*;

impl<K: ManifestCoordKey> WireCartridgeManifest<K> {
    /// A physical margin/headwind receipt certifies the complete executable it measured.
    pub fn has_physical_audit(&self) -> bool {
        self.bisimulation_receipt
            .as_ref()
            .is_some_and(|r| !r.headwind_audits.is_empty() || !r.margin_assists.is_empty())
    }

    /// Digest of the executable coefficients and controls used to measure physical effects.
    pub fn physical_executable_sha256(&self) -> Result<String, V2CompilerError> {
        use sha2::{Digest, Sha256};
        fn canonical_layers<K: ManifestCoordKey>(
            source: &BTreeMap<K, Vec<WireSlotEntryJson>>,
        ) -> BTreeMap<String, &[WireSlotEntryJson]> {
            source
                .iter()
                .map(|(coord, entries)| {
                    let name = coord
                        .as_layer_index()
                        .map_or_else(|| coord.to_canonical_wire_key(), |l| l.get().to_string());
                    (name, entries.as_slice())
                })
                .collect()
        }
        let permanent = canonical_layers(&self.permanent_static);
        let banks = self
            .banks
            .iter()
            .map(|(bank, map)| (bank, canonical_layers(map)))
            .collect::<BTreeMap<_, _>>();
        let mut hash = Sha256::new();
        hash.update(b"portia.physical.executable.v1");
        serde_json::to_writer(
            &mut hash,
            &(
                self.base_intermediate_size,
                self.widened_slots,
                &permanent,
                &banks,
                &self.native_slot_replacements,
                self.pin_intents.iter().map(super::super::PinIntentSpec::executable).collect::<Vec<_>>(),
                &self.vocab_patches,
                &self.softcapped_swiglu,
                &self.mode_grammars,
            ),
        )
        .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        Ok(format!("{:x}", hash.finalize()))
    }

    /// Finalize newly measured receipts once; previously certified bytes must still match.
    pub fn seal_physical_executable(&mut self) -> Result<(), V2CompilerError> {
        if !self.has_physical_audit() {
            return Ok(());
        }
        let digest = self.physical_executable_sha256()?;
        if let Some(r) = &mut self.bisimulation_receipt {
            if r.headwind_audits
                .iter()
                .map(|a| &a.executable_sha256)
                .chain(r.margin_assists.iter().map(|a| &a.executable_sha256))
                .any(|b| !b.is_empty() && *b != digest)
            {
                return Err(V2CompilerError::WireIntegrity(
                    "physical executable changed after audit".into(),
                ));
            }
            for binding in r
                .headwind_audits
                .iter_mut()
                .map(|a| &mut a.executable_sha256)
                .chain(
                    r.margin_assists
                        .iter_mut()
                        .map(|a| &mut a.executable_sha256),
                )
            {
                binding.clone_from(&digest);
            }
        }
        Ok(())
    }

    pub fn verify_physical_executable(&self) -> Result<(), V2CompilerError> {
        if !self.has_physical_audit() {
            return Ok(());
        }
        let digest = self.physical_executable_sha256()?;
        if let Some(r) = &self.bisimulation_receipt {
            if r.headwind_audits
                .iter()
                .map(|a| &a.executable_sha256)
                .chain(r.margin_assists.iter().map(|a| &a.executable_sha256))
                .any(|sha| *sha != digest)
            {
                return Err(V2CompilerError::WireIntegrity(
                    "physical executable differs from its measured receipt".into(),
                ));
            }
        }
        Ok(())
    }
}
