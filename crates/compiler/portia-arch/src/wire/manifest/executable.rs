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
        if let Some(brakes) = &self.inkling_brakes {
            hash.update(b"portia.inkling.brakes.v1");
            serde_json::to_writer(&mut hash, brakes)
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        }
        if !self.recurrent_span_gates.is_empty() {
            hash.update(b"portia.recurrent_span_gates.v1");
            serde_json::to_writer(&mut hash, &self.recurrent_span_gates)
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    pub(crate) fn verify_headwind_targets(&self) -> Result<(), V2CompilerError> {
        use crate::wire::HeadwindTarget;
        use portia_core::{MountPolicy, WireBankKey, provenance::is_valid_sha256_hex};
        let Some(receipt) = &self.bisimulation_receipt else {
            return Ok(());
        };
        let invalid = |msg: &str| V2CompilerError::WireIntegrity(msg.into());
        let mut native_layers = BTreeSet::new();
        let mut intervals: BTreeSet<_> = receipt
            .margin_assists
            .iter()
            .map(|a| (a.bank, a.layer, a.slot_lo))
            .collect();
        let mut replay_groups = BTreeSet::new();
        for audit in &receipt.headwind_audits {
            if audit
                .channels
                .iter()
                .any(|&c| c >= self.base_intermediate_size)
            {
                return Err(invalid("headwind channel lies outside the native MLP"));
            }
            match audit.target {
                HeadwindTarget::NativeProjection => {
                    if !native_layers.insert(audit.layer)
                        || !self.native_slot_replacements.iter().any(|edit| {
                            edit.layer_index == audit.layer
                                && edit.slot_indices == audit.channels
                                && is_valid_sha256_hex(&edit.expected_base_triplet_sha256)
                        })
                    {
                        return Err(invalid(
                            "headwind requires its unique measured native layer replacement",
                        ));
                    }
                }
                HeadwindTarget::Conditional { mount, slot_lo } => {
                    let bank = match mount {
                        MountPolicy::PermanentStatic => None,
                        MountPolicy::DynamicBank(bank) => Some(WireBankKey(bank)),
                    };
                    let layers = match bank {
                        None => Some(&self.permanent_static),
                        Some(key) => self.banks.get(&key),
                    };
                    let lo = slot_lo.get();
                    let hi = lo
                        .checked_add(2)
                        .ok_or_else(|| invalid("conditional headwind pair overflows"))?;
                    let mut matches = layers
                        .into_iter()
                        .flatten()
                        .filter(|(coord, _)| {
                            coord
                                .as_layer_index()
                                .is_some_and(|l| l.get() == audit.layer)
                        })
                        .flat_map(|(_, entries)| entries.iter())
                        .filter(|entry| entry.slot_lo < hi && lo < entry.slot_hi);
                    if matches.next().is_none_or(|entry| entry.slot_lo != lo || entry.slot_hi != hi)
                        || matches.next().is_some()
                        || !intervals.insert((bank, audit.layer, lo))
                    {
                        return Err(invalid(
                            "conditional headwind requires its own two-slot entry in its measured mount and layer",
                        ));
                    }
                    if self.compilation.as_ref().is_some_and(|r| {
                        r.mode == crate::wire::fitting::CompilationMode::ReleaseSealed
                    }) && audit.replay.is_none()
                    {
                        return Err(invalid(
                            "sealed conditional headwind lacks a deployed stage replay",
                        ));
                    }
                }
            }
            if let Some(replay) = &audit.replay {
                if !replay_groups.insert(replay.group_id)
                    || [
                        &replay.native_executable_sha256,
                        &replay.native_evidence_sha256,
                        &replay.deployed_inputs_sha256,
                    ]
                    .iter()
                    .any(|s| !is_valid_sha256_hex(s))
                {
                    return Err(invalid("invalid conditional headwind replay binding"));
                }
                if let Some(compilation) = &self.compilation {
                    let measured = compilation.interference.as_ref().and_then(|report| {
                        report
                            .stages
                            .iter()
                            .find(|s| s.receiver_groups.contains(&replay.group_id))
                    });
                    if measured
                        .is_none_or(|s| s.deployed_inputs_sha256 != replay.deployed_inputs_sha256)
                    {
                        return Err(invalid(
                            "headwind replay differs from its deployed stage inputs",
                        ));
                    }
                }
            }
        }
        Ok(())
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
