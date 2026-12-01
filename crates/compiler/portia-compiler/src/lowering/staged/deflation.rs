//! Exact intervention applied to a sibling's predecision forward. The original
//! basis is shared by all lanes of a root; lane k uses only preceding valid rows.
use super::CaptureHistory;
use anyhow::{Context, Result, ensure};
use portia_core::relay::protocol::sibling_deflation::{LayerHookPoint, QwenInterventionSiteSpec};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

/// The reference and first stochastic lane both use zero columns, but their
/// provenance differs. Both share the worker's split prefill and serial stem.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum SiblingForward {
    Reference { reference_prompt_tokens: usize },
    Deflated(RecordedDeflation),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedDeflation {
    pub basis_sha256: String,
    pub site: QwenInterventionSiteSpec,
    /// First stem observation is at the last token of this prefix.
    pub prompt_tokens: usize,
    /// Exclusive row limit before applying rank_valid_mask. Lane zero uses no columns.
    pub preceding_siblings: usize,
}

pub struct DeflationBasis {
    site: QwenInterventionSiteSpec,
    prompt_sha256: String,
    rank_valid: Vec<bool>,
}

impl DeflationBasis {
    pub fn filename(digest: &str) -> Result<String> {
        ensure!(
            portia_core::exo::is_valid_lowercase_sha256_hex(digest),
            "invalid deflation basis SHA-256"
        );
        Ok(format!("{digest}.deflation.safetensors"))
    }

    fn read(bytes: &[u8], digest: &str) -> Result<Self> {
        ensure!(
            format!("{:x}", Sha256::digest(bytes)) == digest,
            "deflation basis SHA-256 mismatch"
        );
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let fields = header
            .metadata()
            .as_ref()
            .context("missing deflation basis metadata")?;
        let field = |key: &str| {
            fields
                .get(key)
                .with_context(|| format!("missing deflation metadata {key}"))
        };
        ensure!(
            field("schema_version")? == "portia-deflation-basis-v2"
                && field("arm")? == "deflated"
                && field("unit_deflation")? == "true"
                && field("hook_point")? == "pre_mlp_normalized",
            "unsupported sibling intervention"
        );
        let site = QwenInterventionSiteSpec {
            layer: field("site")?.parse()?,
            stem_lo: field("stem_lo")?.parse()?,
            stem_hi: field("stem_hi")?.parse()?,
            hook_point: LayerHookPoint::PreMlpNormalized,
        };
        site.validate("measured sibling basis")?;
        let tensors = SafeTensors::deserialize(bytes)?;
        let basis = tensors.tensor("basis")?;
        let [lanes, width] = *basis.shape() else {
            anyhow::bail!("expected deflation basis [siblings,width]");
        };
        ensure!(
            lanes > 0 && width > 0 && basis.dtype() == Dtype::F64,
            "deflation replay needs the original F64 projection columns"
        );
        ensure!(
            basis
                .data()
                .chunks_exact(8)
                .all(|v| f64::from_le_bytes(v.try_into().unwrap()).is_finite()),
            "non-finite deflation column"
        );
        let mask = |name: &str, len| -> Result<Vec<bool>> {
            let t = tensors.tensor(name)?;
            ensure!(
                t.dtype() == Dtype::U8 && t.shape() == [len] && t.data().iter().all(|b| *b <= 1),
                "invalid {name} deflation mask"
            );
            Ok(t.data().iter().map(|b| *b == 1).collect())
        };
        let rank_valid = mask("rank_valid_mask", lanes)?;
        mask("retained_mask", width)?;
        ensure!(
            tensors.names().len() == 3,
            "unit unwhitened deflation may contain only basis and masks"
        );
        let prompt_sha256 = field("prompt_tokens_sha256")?.clone();
        ensure!(
            portia_core::exo::is_valid_lowercase_sha256_hex(&prompt_sha256),
            "invalid deflation prompt digest"
        );
        Ok(Self {
            site,
            prompt_sha256,
            rank_valid,
        })
    }

    fn matches_prompt(&self, prompt: impl IntoIterator<Item = u32>) -> bool {
        let mut h = Sha256::new();
        for token in prompt {
            h.update(token.to_le_bytes());
        }
        format!("{:x}", h.finalize()) == self.prompt_sha256
    }

    /// The worker returned one measured basis for this root. Retain an immutable
    /// copy beside the capture, allowing the whole bundle to move together.
    pub fn publish(
        source: &Path,
        capture: &Path,
        digest: &str,
        site: QwenInterventionSiteSpec,
        prompt: &[u32],
        rank_valid: &[bool],
    ) -> Result<()> {
        let filename = Self::filename(digest)?;
        let bytes = fs::read(source)?;
        let basis = Self::read(&bytes, digest)?;
        ensure!(
            basis.site == site
                && basis.rank_valid == rank_valid
                && basis.matches_prompt(prompt.iter().copied()),
            "sibling basis differs from the recorded prompt, projection site or rank-valid columns"
        );
        let parent = capture
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let dest = parent.join(filename);
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.write_all(&bytes)?;
        tmp.as_file().sync_all()?;
        match tmp.persist_noclobber(&dest) {
            Ok(_) => (),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                ensure!(
                    fs::read(dest)? == bytes,
                    "existing content-addressed deflation basis changed"
                );
            }
            Err(e) => return Err(e.error.into()),
        }
        Ok(())
    }

    /// Verify the archived bytes once per root, and the prompt/site/column limit
    /// on every use. Only local content-addressed siblings enter worker requests.
    pub fn resolve(
        capture: &Path,
        histories: &[CaptureHistory],
    ) -> Result<BTreeMap<String, PathBuf>> {
        let dir = capture.parent().unwrap_or(Path::new("."));
        let mut checked = BTreeMap::new();
        let mut paths = BTreeMap::new();
        for h in histories {
            let len = h.spans.iter().map(|s| s.token_ids.len()).sum::<usize>();
            let replay = match &h.intervention {
                None => continue,
                Some(SiblingForward::Reference { reference_prompt_tokens }) => {
                    ensure!((1..=len).contains(reference_prompt_tokens), "invalid sibling reference prefill boundary");
                    continue;
                }
                Some(SiblingForward::Deflated(replay)) => replay,
            };
            if !checked.contains_key(&replay.basis_sha256) {
                let path = dir
                    .join(Self::filename(&replay.basis_sha256)?)
                    .canonicalize()
                    .context("opening recorded deflation basis")?;
                checked.insert(
                    replay.basis_sha256.clone(),
                    Self::read(&fs::read(&path)?, &replay.basis_sha256)?,
                );
                paths.insert(replay.basis_sha256.clone(), path);
            }
            let basis = &checked[&replay.basis_sha256];
            ensure!(
                replay.site == basis.site
                    && replay.preceding_siblings < basis.rank_valid.len()
                    && (1..=len).contains(&replay.prompt_tokens)
                    && basis.matches_prompt(
                        h.spans
                            .iter()
                            .flat_map(|s| s.token_ids.iter().copied())
                            .take(replay.prompt_tokens)
                    ),
                "intervention does not reproduce its recorded prompt, lane or site on {}",
                h.world_id
            );
        }
        Ok(paths)
    }
}
