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
            family.as_ref().map(portia_core::ModelFamily::canonical_id).as_deref(),
            ComputeDtype::Bfloat16,
            None,
        )
    });

    let manifest: WireCartridgeManifestJson = serde_json::from_str(raw_str)
        .with_context(|| format!("invalid cartridge JSON at {}", cartridge_json.display()))?;
    // Validate full schema integrity while relaxing `widened_slots == 0 && vocab_patches.is_empty()`
    // because native-slot replacements carry zero widened slots (`tensor_byte_delta == 0`).
    let mut schema_probe = manifest.clone();
    if schema_probe.widened_slots == 0 {
        schema_probe.widened_slots = 1;
    }
    schema_probe
        .verify_schema_integrity_allowing_identity()
        .with_context(|| format!("invalid cartridge manifest at {}", cartridge_json.display()))?;

    let artifact_family = crate::model_identity::parse_recorded_model_family(manifest.model_family()?)?;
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
    pub(super) manifest_wire_native_edits: Vec<WireNativeMlpReplaceSpecJson>,
    pub(super) manifest_native_slot_edits: Vec<LayerNativeMlpReplaceSpec>,
    pub(super) manifest_projected_dense_edits: Vec<ProjectedDenseEditSpec>,
    pub(super) manifest_declares_zero_widen_identity: bool,
    pub(super) pre_inspected_native: Option<(RuntimeProvenance, WireCartridgeManifestJson)>,
}
pub(super) fn inspect_manifest_edits(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    options: &ExportSafetensorsOptions,
    is_inkling_ckpt: bool,
) -> Result<ManifestEdits> {
    let mut manifest_wire_native_edits: Vec<WireNativeMlpReplaceSpecJson> = Vec::new();
    let mut manifest_native_slot_edits: Vec<LayerNativeMlpReplaceSpec> = Vec::new();
    let mut manifest_projected_dense_edits: Vec<ProjectedDenseEditSpec> = Vec::new();
    let mut manifest_declares_zero_widen_identity = false;
    let mut pre_inspected_native: Option<(RuntimeProvenance, WireCartridgeManifestJson)> = None;

    if !is_unpatched_base_cartridge_sentinel(cartridge_json) {
        if let Ok(raw_bytes) = std::fs::read(cartridge_json) {
            if let Ok(raw_str) = std::str::from_utf8(&raw_bytes) {
                if let Ok(raw_val) = serde_json::from_str::<serde_json::Value>(raw_str) {
                    if raw_val
                        .get("placement_kind")
                        .and_then(serde_json::Value::as_str)
                        == Some("zero_widen_identity")
                    {
                        manifest_declares_zero_widen_identity = true;
                    }
                    if let Some(pd_val) = raw_val
                        .get("projected_dense_edits")
                        .filter(|v| !v.is_null())
                    {
                        let parsed_pd: Vec<WireProjectedDenseEditJson> =
                            serde_json::from_value(pd_val.clone()).with_context(|| {
                                format!(
                                    "invalid `projected_dense_edits` in {}",
                                    cartridge_json.display()
                                )
                            })?;
                        manifest_projected_dense_edits = parsed_pd
                            .into_iter()
                            .map(WireProjectedDenseEditJson::into_spec)
                            .collect::<Result<Vec<_>>>()
                            .with_context(|| {
                                format!(
                                    "invalid `projected_dense_edits` entry in {}",
                                    cartridge_json.display()
                                )
                            })?;
                    }
                    if !is_inkling_ckpt {
                        if let Some(ns_val) = raw_val
                            .get("native_slot_replacements")
                            .filter(|v| !v.is_null())
                        {
                            let parsed_wire: Vec<WireNativeMlpReplaceSpecJson> =
                                serde_json::from_value(ns_val.clone()).with_context(|| {
                                    format!(
                                        "invalid `native_slot_replacements` in {}",
                                        cartridge_json.display()
                                    )
                                })?;
                            manifest_wire_native_edits = parsed_wire.clone();
                            manifest_native_slot_edits = parsed_wire
                                .into_iter()
                                .map(LayerNativeMlpReplaceSpec::from)
                                .collect();
                        }
                    }
                }
                if !is_inkling_ckpt {
                    let has_native_edits = !manifest_native_slot_edits.is_empty()
                        || !options.native_slot_edits.is_empty();
                    let has_proj_edits = !options.projected_dense_edits.is_empty()
                        || !manifest_projected_dense_edits.is_empty();
                    let is_native_placement = matches!(
                        options.placement,
                        Some(QwenExportPlacement::NativeSlotReplace)
                    ) || (options.placement.is_none()
                        && has_native_edits);
                    let is_zero_slot_aux_export = !matches!(
                        options.placement,
                        Some(QwenExportPlacement::ZeroWidenIdentity { .. })
                    ) && has_proj_edits;
                    if (is_native_placement && (has_native_edits || has_proj_edits))
                        || is_zero_slot_aux_export
                    {
                        let (prov, cart) = inspect_native_slot_manifest_pre_widen_guard(
                            checkpoint_dir,
                            cartridge_json,
                            &raw_bytes,
                            raw_str,
                            &options.launch_options,
                        )
                        .context(
                            "checkpoint <-> zero-widen-delta cartridge provenance verification failed before safetensors export",
                        )?;
                        pre_inspected_native = Some((prov, cart));
                    }
                }
            }
        }
    }
    Ok(ManifestEdits {
        manifest_wire_native_edits,
        manifest_native_slot_edits,
        manifest_projected_dense_edits,
        manifest_declares_zero_widen_identity,
        pre_inspected_native,
    })
}
