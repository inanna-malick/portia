use super::*;

/// Single-read resolved cartridge identity shared across worker launch argv, `CustomShellStdio`
/// fail-closed digest handshakes, startup banners, and evaluation/capture receipts.
#[derive(Debug, Clone)]
pub struct ResolvedWorkerCartridge {
    pub effective_spec: CartridgeRequestSpec,
    pub resolved_path: PathBuf,
    pub display_label: String,
    pub expected_mounted: bool,
    pub expected_sha256: Option<String>,
    pub inspected: InspectedCartridge,
    pub mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    pub available_banks: BTreeSet<CartridgeBank>,
}

impl ResolvedWorkerCartridge {
    #[inline]
    #[must_use]
    pub const fn provenance(&self) -> &RuntimeProvenance {
        self.inspected.provenance()
    }

    #[must_use]
    pub fn mounted_cartridge_state(&self) -> MountedCartridgeState {
        match &self.inspected {
            InspectedCartridge::UnpatchedBase { .. } => MountedCartridgeState::UnpatchedBaseTrunk,
            InspectedCartridge::Layer { .. } | InspectedCartridge::Site { .. } => {
                MountedCartridgeState::LoadedManifest {
                    available_banks: self.available_banks.clone(),
                }
            }
        }
    }

    #[must_use]
    pub fn report_cartridge_path(&self) -> Option<String> {
        match &self.inspected {
            InspectedCartridge::UnpatchedBase { .. } => None,
            InspectedCartridge::Layer { provenance, .. }
            | InspectedCartridge::Site { provenance, .. } => provenance
                .cartridge_path
                .clone()
                .or_else(|| Some(self.resolved_path.display().to_string())),
        }
    }
}

/// Resolve `request_spec` (honoring `PORTIA_CARTRIDGE_JSON` and shipped model defaults) and inspect
/// the resolved cartridge once so worker launch, handshake expectations, and report metadata cannot drift.
pub fn resolve_and_inspect_worker_cartridge(
    model: &str,
    request_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<ResolvedWorkerCartridge> {
    let roots = candidate_asset_roots();
    resolve_and_inspect_worker_cartridge_with_roots(&roots, model, request_spec, options)
}

pub(super) fn resolve_and_inspect_worker_cartridge_with_roots(
    roots: &[PathBuf],
    model: &str,
    request_spec: &CartridgeRequestSpec,
    options: &WorkerLaunchOptions,
) -> Result<ResolvedWorkerCartridge> {
    let norm_opts = normalize_launch_options_family(options);
    let effective_spec = resolve_effective_cartridge_request_spec(request_spec);
    let resolved_path =
        resolve_worker_cartridge_path_from_spec(roots, model, &effective_spec, &norm_opts)?;
    let mut inspected = inspect_cartridge(model, &resolved_path, &norm_opts)
        .map_err(RuntimeError::from_env_error)?;
    let (expected_mounted, expected_sha256, mode_grammars, available_banks) = match &mut inspected {
        InspectedCartridge::UnpatchedBase { provenance } => {
            provenance.cartridge_mounted = false;
            (false, None, BTreeMap::new(), BTreeSet::new())
        }
        InspectedCartridge::Layer {
            provenance,
            manifest,
        } => {
            let mounted = !manifest.banks.is_empty() || !manifest.permanent_static.is_empty();
            provenance.cartridge_mounted = mounted;
            let sha = provenance.cartridge_sha256.clone();
            let banks = manifest
                .banks
                .keys()
                .map(|k| k.bank())
                .filter(|b| *b != CartridgeBank::Base)
                .collect();
            (mounted, sha, manifest.mode_grammars.clone(), banks)
        }
        InspectedCartridge::Site {
            provenance,
            manifest,
        } => {
            let mounted = !manifest.banks.is_empty()
                || !manifest.permanent_static.is_empty()
                || !manifest.vocab_patches.is_empty();
            provenance.cartridge_mounted = mounted;
            let sha = provenance.cartridge_sha256.clone();
            let banks = manifest
                .banks
                .keys()
                .map(|k| k.bank())
                .filter(|b| *b != CartridgeBank::Base)
                .collect();
            (mounted, sha, manifest.mode_grammars.clone(), banks)
        }
    };
    let display_label = match (&request_spec, &effective_spec) {
        (CartridgeRequestSpec::UnpatchedBase, _) => "none (Base W_0)".to_string(),
        (_, CartridgeRequestSpec::UnpatchedBase) => "none (Base W_0, env)".to_string(),
        (CartridgeRequestSpec::ExplicitFile(p), _) => p.display().to_string(),
        (CartridgeRequestSpec::AutoDefaultForModel, CartridgeRequestSpec::ExplicitFile(p)) => {
            format!("{} (env)", p.display())
        }
        (CartridgeRequestSpec::AutoDefaultForModel, CartridgeRequestSpec::AutoDefaultForModel) => {
            if is_unpatched_base_or_stock_sentinel(&resolved_path) {
                "none (Base W_0, default)".to_string()
            } else {
                let fname = resolved_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_else(|| resolved_path.to_str().unwrap_or("cartridge.json"));
                format!("{fname} (default)")
            }
        }
    };
    Ok(ResolvedWorkerCartridge {
        effective_spec,
        resolved_path,
        display_label,
        expected_mounted,
        expected_sha256,
        inspected,
        mode_grammars,
        available_banks,
    })
}
