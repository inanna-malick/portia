use super::*;

#[derive(Debug, Clone, Deserialize)]
struct WireLowRankFactorsJson {
    rank: NonZeroUsize,
    left_rows_by_rank: Vec<f32>,
    right_rank_by_cols: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireDenseDeltaSourceJson {
    ExternallyTagged(WireDenseDeltaSourceExternalJson),
    InternallyTagged(WireDenseDeltaSourceTaggedJson),
    FlatRowMajor(Vec<f32>),
}

#[derive(Debug, Clone, Deserialize)]
enum WireDenseDeltaSourceExternalJson {
    #[serde(alias = "materialized_row_major")]
    MaterializedRowMajor(Vec<f32>),
    #[serde(alias = "low_rank_factors")]
    LowRankFactors(WireLowRankFactorsJson),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WireDenseDeltaSourceTaggedJson {
    #[serde(alias = "MaterializedRowMajor")]
    MaterializedRowMajor {
        #[serde(alias = "values", alias = "delta_row_major")]
        data: Vec<f32>,
    },
    #[serde(alias = "LowRankFactors")]
    LowRankFactors {
        rank: NonZeroUsize,
        left_rows_by_rank: Vec<f32>,
        right_rank_by_cols: Vec<f32>,
    },
}

impl From<WireDenseDeltaSourceJson> for DenseDeltaSource2D {
    fn from(wire: WireDenseDeltaSourceJson) -> Self {
        match wire {
            WireDenseDeltaSourceJson::ExternallyTagged(ext) => match ext {
                WireDenseDeltaSourceExternalJson::MaterializedRowMajor(v) => {
                    Self::MaterializedRowMajor(v)
                }
                WireDenseDeltaSourceExternalJson::LowRankFactors(lr) => Self::LowRankFactors {
                    rank: lr.rank,
                    left_rows_by_rank: lr.left_rows_by_rank,
                    right_rank_by_cols: lr.right_rank_by_cols,
                },
            },
            WireDenseDeltaSourceJson::InternallyTagged(tag) => match tag {
                WireDenseDeltaSourceTaggedJson::MaterializedRowMajor { data } => {
                    Self::MaterializedRowMajor(data)
                }
                WireDenseDeltaSourceTaggedJson::LowRankFactors {
                    rank,
                    left_rows_by_rank,
                    right_rank_by_cols,
                } => Self::LowRankFactors {
                    rank,
                    left_rows_by_rank,
                    right_rank_by_cols,
                },
            },
            WireDenseDeltaSourceJson::FlatRowMajor(v) => Self::MaterializedRowMajor(v),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireProtectedSubspaceJson {
    Subspace(crate::numerics::subspace::OrthonormalSubspace),
    BasisRows(Vec<Vec<f64>>),
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct WireProjectedDenseEditJson {
    tensor_name: String,
    rows: usize,
    cols: usize,
    #[serde(default)]
    source: Option<WireDenseDeltaSourceJson>,
    #[serde(default)]
    delta_row_major: Option<Vec<f32>>,
    #[serde(default)]
    rank: Option<NonZeroUsize>,
    #[serde(default)]
    left_rows_by_rank: Option<Vec<f32>>,
    #[serde(default)]
    right_rank_by_cols: Option<Vec<f32>>,
    #[serde(default, alias = "protected_basis_rows")]
    protected_input_subspace: Option<WireProtectedSubspaceJson>,
    #[serde(default)]
    protected_input_basis_rows: Option<Vec<f64>>,
    #[serde(default)]
    q_rank: Option<usize>,
}

impl WireProjectedDenseEditJson {
    pub(super) fn into_spec(self) -> Result<ProjectedDenseEditSpec> {
        let source = if let Some(src) = self.source {
            DenseDeltaSource2D::from(src)
        } else if let Some(flat) = self.delta_row_major {
            DenseDeltaSource2D::MaterializedRowMajor(flat)
        } else if let (Some(rank), Some(left_rows_by_rank), Some(right_rank_by_cols)) =
            (self.rank, self.left_rows_by_rank, self.right_rank_by_cols)
        {
            DenseDeltaSource2D::LowRankFactors {
                rank,
                left_rows_by_rank,
                right_rank_by_cols,
            }
        } else {
            bail!(
                "projected_dense_edits entry on {:?} missing `source` / `delta_row_major` / low-rank factors",
                self.tensor_name
            );
        };

        let protected_input_subspace = match self.protected_input_subspace {
            Some(WireProtectedSubspaceJson::Subspace(sub)) => sub,
            Some(WireProtectedSubspaceJson::BasisRows(rows_2d)) => {
                if rows_2d.is_empty() {
                    crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                } else {
                    for r in &rows_2d {
                        if r.len() != self.cols {
                            bail!(
                                "projected_dense_edits on {:?}: basis row len ({}) != cols ({})",
                                self.tensor_name,
                                r.len(),
                                self.cols
                            );
                        }
                    }
                    let mat = StateMatrix::from_rows("projected_dense_edit_basis", &rows_2d)?;
                    crate::numerics::subspace::OrthonormalSubspace::from_row_space_svd(
                        "projected_dense_edit_basis",
                        &mat,
                        1e-9,
                        rows_2d.len().min(self.cols),
                    )?
                }
            }
            None => {
                if let Some(flat_basis) = self.protected_input_basis_rows {
                    if flat_basis.is_empty() {
                        crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                    } else {
                        if self.cols == 0 || flat_basis.len() % self.cols != 0 {
                            bail!(
                                "projected_dense_edits on {:?}: protected_input_basis_rows len ({}) is not a multiple of cols ({})",
                                self.tensor_name,
                                flat_basis.len(),
                                self.cols
                            );
                        }
                        let inferred_r = flat_basis.len() / self.cols;
                        if let Some(qr) = self.q_rank {
                            if qr != inferred_r {
                                bail!(
                                    "projected_dense_edits on {:?}: q_rank ({qr}) != basis rows ({inferred_r})",
                                    self.tensor_name
                                );
                            }
                        }
                        let mat = StateMatrix::try_new(
                            "projected_dense_edit_basis_flat",
                            inferred_r,
                            self.cols,
                            flat_basis,
                        )?;
                        crate::numerics::subspace::OrthonormalSubspace::from_row_space_svd(
                            "projected_dense_edit_basis_flat",
                            &mat,
                            1e-9,
                            inferred_r.min(self.cols),
                        )?
                    }
                } else {
                    crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                }
            }
        };

        Ok(ProjectedDenseEditSpec {
            tensor_name: self.tensor_name,
            rows: self.rows,
            cols: self.cols,
            source,
            protected_input_subspace,
        })
    }
}

fn infer_local_snapshot_revision(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

pub(super) fn inspect_native_slot_manifest_pre_widen_guard(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    raw_bytes: &[u8],
    raw_str: &str,
    launch_options: &WorkerLaunchOptions,
) -> Result<(RuntimeProvenance, WireCartridgeManifestJson)> {
    let model_str = checkpoint_dir.to_string_lossy();
    let family = resolve_model_family(&model_str, launch_options.model_family.as_deref())?;
    let local_revision = infer_local_snapshot_revision(checkpoint_dir);
    let compat_res = checkpoint_dir.is_dir().then(|| {
        compute_snapshot_compatibility_key(
            checkpoint_dir,
            family
                .as_ref()
                .map(portia_core::ModelFamily::canonical_id)
                .as_deref(),
            ComputeDtype::Bfloat16,
            None,
        )
    });

    let mut manifest: WireCartridgeManifestJson = serde_json::from_str(raw_str)
        .with_context(|| format!("invalid cartridge JSON at {}", cartridge_json.display()))?;
    // Legacy options-only and projected-dense payloads have no corresponding MLP slots.
    let declared_slots = manifest.widened_slots;
    if declared_slots == 0
        && manifest.banks.is_empty()
        && manifest.permanent_static.is_empty()
        && manifest.native_slot_replacements.is_empty()
        && manifest.pin_intents.is_empty()
        && manifest.vocab_patches.is_empty()
    {
        manifest.widened_slots = 1;
    }
    manifest
        .verify_schema_integrity_allowing_identity()
        .with_context(|| format!("invalid cartridge manifest at {}", cartridge_json.display()))?;
    manifest.widened_slots = declared_slots;

    let artifact_family =
        crate::model_identity::parse_recorded_model_family(manifest.model_family()?)?;
    let cart_compat = manifest.checkpoint_compatibility.clone();
    let cart_prov_rec = manifest.provenance_record.clone();
    let cart_rev_opt = manifest
        .header
        .as_ref()
        .and_then(|h| h.checkpoint_revision.clone());

    let mut result = RuntimeProvenance {
        requested_model: model_str.into_owned(),
        resolved_model_family: family.clone(),
        model_mismatch_override: launch_options.allow_cartridge_model_mismatch,
        checkpoint_revision: local_revision.clone(),
        resolved_model_path: checkpoint_dir
            .is_dir()
            .then(|| checkpoint_dir.to_string_lossy().into_owned()),
        ..Default::default()
    };

    let has_compat_attestation = cart_prov_rec.is_some() || cart_compat.is_some();
    result.compatibility_key = match compat_res {
        Some(Ok(key)) => Some(Box::new(key)),
        Some(Err(err))
            if !launch_options.allow_cartridge_model_mismatch && has_compat_attestation =>
        {
            return Err(err);
        }
        Some(Err(err))
            if !launch_options.allow_cartridge_model_mismatch
                && matches!(
                    err.downcast_ref::<SnapshotProvenanceError>(),
                    Some(
                        SnapshotProvenanceError::InvalidSafetensorsHeader { .. }
                            | SnapshotProvenanceError::InvalidWeightIndex { .. }
                            | SnapshotProvenanceError::MissingWeightShard { .. }
                    )
                ) =>
        {
            return Err(err);
        }
        Some(Err(_)) | None => None,
    };

    if !launch_options.allow_cartridge_model_mismatch {
        if family.is_none() {
            return Err(ModelIdentityError::UnknownModelFamily {
                model: checkpoint_dir.to_string_lossy().into_owned(),
            }
            .into());
        }
        if artifact_family != family {
            return Err(ModelIdentityError::CartridgeModelMismatch {
                requested: family.map(String::from),
                cartridge: artifact_family.map(String::from),
                path: cartridge_json.display().to_string(),
            }
            .into());
        }
        if let (Some(runtime_rev), Some(cart_rev)) =
            (local_revision.as_deref(), cart_rev_opt.as_deref())
        {
            if !cart_rev.trim().is_empty() && !runtime_rev.eq_ignore_ascii_case(cart_rev.trim()) {
                return Err(SnapshotProvenanceError::CartridgeRevisionMismatch {
                    runtime_rev: runtime_rev.to_string(),
                    cartridge_rev: cart_rev.to_string(),
                    path: cartridge_json.display().to_string(),
                }
                .into());
            }
        }
        if let Some(runtime_key) = result.compatibility_key.as_deref() {
            if let Some(record) = &cart_prov_rec {
                if record.artifact_kind() != ArtifactKind::CompiledCartridge {
                    bail!(
                        "cartridge provenance_record artifact_kind must be compiled_cartridge, got {}",
                        record.artifact_kind().as_str()
                    );
                }
                let cart_key = record
                    .attestation()
                    .require_compatibility()
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
            if let Some(cart_key) = &cart_compat {
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
        }
    }

    result.cartridge_path = Some(cartridge_json.display().to_string());
    result.cartridge_sha256 = Some(format!("{:x}", Sha256::digest(raw_bytes)));
    result.cartridge_model_family = artifact_family;
    Ok((result, manifest))
}

pub(super) struct ManifestEdits {
    pub(super) manifest_projected_dense_edits: Vec<ProjectedDenseEditSpec>,
    pub(super) manifest_declares_zero_widen_identity: bool,
    pub(super) pre_inspected_native: Option<(RuntimeProvenance, WireCartridgeManifestJson)>,
}

/// Extract optional `projected_dense_edits` (`DenseDeltaSource2D::LowRankFactors` or flat row-major)
/// from a capture or compiled cartridge JSON document for single-pass `Edge 5` dual lowering.
pub fn parse_projected_dense_edits_from_json_file(
    json_path: &Path,
) -> Result<Vec<ProjectedDenseEditSpec>> {
    let bytes =
        std::fs::read(json_path).with_context(|| format!("reading {}", json_path.display()))?;
    let doc: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("invalid JSON in {}", json_path.display()))?;
    match doc.get("projected_dense_edits").filter(|v| !v.is_null()) {
        Some(value) => serde_json::from_value::<Vec<WireProjectedDenseEditJson>>(value.clone())
            .with_context(|| format!("invalid projected_dense_edits in {}", json_path.display()))?
            .into_iter()
            .map(WireProjectedDenseEditJson::into_spec)
            .collect(),
        None => Ok(Vec::new()),
    }
}

pub(super) fn inspect_manifest_edits(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    options: &ExportSafetensorsOptions,
    is_inkling_ckpt: bool,
) -> Result<ManifestEdits> {
    let bytes = std::fs::read(cartridge_json)
        .with_context(|| format!("reading {}", cartridge_json.display()))?;
    let text = std::str::from_utf8(&bytes)?;
    let doc: serde_json::Value = serde_json::from_str(text)
        .with_context(|| format!("invalid cartridge JSON in {}", cartridge_json.display()))?;
    let manifest_declares_zero_widen_identity = doc["placement_kind"] == "zero_widen_identity";
    let manifest_projected_dense_edits =
        match doc.get("projected_dense_edits").filter(|v| !v.is_null()) {
            Some(value) => serde_json::from_value::<Vec<WireProjectedDenseEditJson>>(value.clone())
                .with_context(|| {
                    format!(
                        "invalid projected_dense_edits in {}",
                        cartridge_json.display()
                    )
                })?
                .into_iter()
                .map(WireProjectedDenseEditJson::into_spec)
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
    // Projected and options-only native payloads predate the typed manifest. Authenticate
    // the same bytes while allowing those payloads to carry zero widened slots.
    let declares_native = doc["native_slot_replacements"]
        .as_array()
        .is_some_and(|v| !v.is_empty());
    let has_external_edits =
        !options.native_slot_edits.is_empty() || !options.projected_dense_edits.is_empty();
    let pre_inspected_native = if !is_inkling_ckpt
        && !matches!(
            options.placement,
            Some(QwenExportPlacement::ZeroWidenIdentity { .. })
        )
        && (has_external_edits || !manifest_projected_dense_edits.is_empty() || declares_native)
    {
        Some(
            inspect_native_slot_manifest_pre_widen_guard(
                checkpoint_dir,
                cartridge_json,
                &bytes,
                text,
                &options.launch_options,
            )
            .context(
                "checkpoint and physical cartridge provenance verification failed before export",
            )?,
        )
    } else {
        None
    };
    Ok(ManifestEdits {
        manifest_projected_dense_edits,
        manifest_declares_zero_widen_identity,
        pre_inspected_native,
    })
}
