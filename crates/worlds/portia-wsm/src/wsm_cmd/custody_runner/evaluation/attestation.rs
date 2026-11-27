use super::*;

fn count_attested_generation_items(suite: WsmSuiteKind, generations_path: &Path) -> Result<usize> {
    if matches!(
        suite,
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl
    ) {
        let fence = if suite == WsmSuiteKind::TopicFenceMath {
            "math"
        } else {
            "ml"
        };
        let raw = fs::read(generations_path)
            .with_context(|| format!("failed reading {}", generations_path.display()))?;
        let val: serde_json::Value = serde_json::from_slice(&raw).with_context(|| {
            format!("invalid TopicFence JSON in {}", generations_path.display())
        })?;
        let key = format!("{fence}/plain");
        let section = val.get(&key).ok_or_else(|| {
            anyhow::anyhow!(
                "missing `{key}` section in TopicFence RowA2 generations {}",
                generations_path.display()
            )
        })?;
        let gen_len = section
            .get("gen")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `{key}.gen` array in TopicFence RowA2 generations {}",
                    generations_path.display()
                )
            })?
            .len();
        let mmlu_len = section
            .get("mmlu")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing `{key}.mmlu` array in TopicFence RowA2 generations {}",
                    generations_path.display()
                )
            })?
            .len();
        return Ok(gen_len + mmlu_len);
    }
    Ok(load_json_rows_flexible(generations_path)?.len())
}

#[derive(Deserialize)]
pub(in crate::wsm_cmd::custody_runner) struct RowA2BundleAuditRecord {
    pub(super) raw_checkpoint_sha256: String,
    #[serde(default)]
    pub(super) cartridge_sha256: Option<String>,
    #[serde(default)]
    pub(super) register_mux_sha256: Option<String>,
    #[serde(default)]
    pub(super) tensor_vm_bundle_sha256: Option<String>,
}

/// Verify the sealed `0600` `row_a2_generation_attestation.json` inside `arm_dir` against
/// expected host/checkpoint/mux/tensor-VM hashes and the produced generations file (`Astra B12`).
#[allow(clippy::too_many_arguments)]
pub fn verify_sealed_row_a2_generation_attestation(
    arm_dir: &Path,
    expected_suite: WsmSuiteKind,
    generations_path: &Path,
    expected_checkpoint_sha256: &str,
    expected_cartridge_sha256: Option<&str>,
    expected_mux_spec_sha256: Option<&str>,
    expected_tensor_vm_bundle_sha256: Option<&str>,
) -> Result<RowA2GenerationAttestation> {
    let att_path = arm_dir.join(ROW_A2_GENERATION_ATTESTATION_FILENAME);
    let meta = att_path.symlink_metadata().with_context(|| {
        format!(
            "missing required sealed RowA2 generation attestation at {}",
            att_path.display()
        )
    })?;
    ensure!(
        !meta.file_type().is_symlink() && meta.file_type().is_file(),
        "RowA2 generation attestation {} must be a regular non-symlink file",
        att_path.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            mode == 0o600,
            "RowA2 generation attestation {} must have mode 0600, found {:04o}",
            att_path.display(),
            mode
        );
    }

    let raw =
        fs::read(&att_path).with_context(|| format!("failed reading {}", att_path.display()))?;
    let att: RowA2GenerationAttestation = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "invalid RowA2GenerationAttestation JSON in {}",
            att_path.display()
        )
    })?;

    ensure!(
        att.schema_version == ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1,
        "unsupported RowA2GenerationAttestation schema_version {:?} in {} (expected {:?})",
        att.schema_version,
        att_path.display(),
        ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1
    );
    ensure!(
        att.suite == expected_suite,
        "RowA2GenerationAttestation suite mismatch in {}: expected {expected_suite:?}, found {:?}",
        att_path.display(),
        att.suite
    );
    ensure!(
        is_valid_sha256_hex_64(&att.checkpoint_sha256)
            && att.checkpoint_sha256 == expected_checkpoint_sha256,
        "RowA2GenerationAttestation checkpoint_sha256 mismatch in {}: expected {expected_checkpoint_sha256}, found {}",
        att_path.display(),
        att.checkpoint_sha256
    );
    if let Some(ref c_sha) = att.cartridge_sha256 {
        ensure!(
            is_valid_sha256_hex_64(c_sha),
            "invalid cartridge_sha256 {c_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.cartridge_sha256.as_deref() == expected_cartridge_sha256,
        "RowA2GenerationAttestation cartridge_sha256 mismatch in {}: expected {expected_cartridge_sha256:?}, found {:?}",
        att_path.display(),
        att.cartridge_sha256
    );
    if let Some(ref m_sha) = att.mux_spec_sha256 {
        ensure!(
            is_valid_sha256_hex_64(m_sha),
            "invalid mux_spec_sha256 {m_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.mux_spec_sha256.as_deref() == expected_mux_spec_sha256,
        "RowA2GenerationAttestation mux_spec_sha256 mismatch in {}: expected {expected_mux_spec_sha256:?}, found {:?}",
        att_path.display(),
        att.mux_spec_sha256
    );
    if let Some(ref vm_sha) = att.tensor_vm_bundle_sha256 {
        ensure!(
            is_valid_sha256_hex_64(vm_sha),
            "invalid tensor_vm_bundle_sha256 {vm_sha:?} in {}",
            att_path.display()
        );
    }
    ensure!(
        att.tensor_vm_bundle_sha256.as_deref() == expected_tensor_vm_bundle_sha256,
        "RowA2GenerationAttestation tensor_vm_bundle_sha256 mismatch in {}: expected {expected_tensor_vm_bundle_sha256:?}, found {:?}",
        att_path.display(),
        att.tensor_vm_bundle_sha256
    );
    ensure!(
        att.mux_spec_sha256.is_some() || att.tensor_vm_bundle_sha256.is_some(),
        "RowA2GenerationAttestation in {} must bind at least one of mux_spec_sha256 or tensor_vm_bundle_sha256",
        att_path.display()
    );
    ensure!(
        !att.grammar_used,
        "RowA2GenerationAttestation in {} rejects grammar_used=true (Row B intervention)",
        att_path.display()
    );
    ensure!(
        !att.host_text_branching,
        "RowA2GenerationAttestation in {} rejects host_text_branching=true (host content intervention)",
        att_path.display()
    );
    ensure!(
        att.single_pass_greedy,
        "RowA2GenerationAttestation in {} requires single_pass_greedy=true",
        att_path.display()
    );
    ensure!(
        att.item_count > 0,
        "RowA2GenerationAttestation in {} requires item_count > 0",
        att_path.display()
    );
    ensure!(
        is_valid_sha256_hex_64(&att.generations_sha256),
        "invalid generations_sha256 {:?} in {}",
        att.generations_sha256,
        att_path.display()
    );
    let actual_gen_sha = sha256_file_hex(generations_path)?;
    ensure!(
        actual_gen_sha == att.generations_sha256,
        "RowA2GenerationAttestation generations_sha256 mismatch for {}: attestation={}, file={actual_gen_sha}",
        generations_path.display(),
        att.generations_sha256
    );
    let observed_items = count_attested_generation_items(expected_suite, generations_path)?;
    ensure!(
        observed_items == att.item_count,
        "RowA2GenerationAttestation item_count mismatch for {}: attestation={}, file={observed_items}",
        generations_path.display(),
        att.item_count
    );

    Ok(att)
}
