//! Reopen the published numerical transaction using local copies of its original operands.
use super::{detached_file, file_sha};
use crate::cartridge_compile::gpu_fit::{FitRequest, FitResponse, PreparedFit};
use crate::wire::fitting::NumericalFitTransaction;
use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, path::{Component, Path, PathBuf}};

const REQUEST: &str = "final/fit-request.json";
const RESPONSE: &str = "final/fit-response.json";

pub struct FrozenNumerical {
    root: PathBuf,
    pub(crate) receipt: NumericalFitTransaction,
}

impl FrozenNumerical {
    pub(super) fn new(root: &Path, receipt: NumericalFitTransaction) -> Self {
        Self { root: root.to_owned(), receipt }
    }

    pub(super) fn members(&self, files: &mut BTreeMap<PathBuf, String>) -> Result<()> {
        let response: FitResponse = serde_json::from_reader(std::fs::File::open(detached_file(&self.root, Path::new(RESPONSE))?)?)?;
        let coefficient = &response.coefficients;
        ensure!(response.schema_version == "portia-circuit-fit-response-v1"
                && response.request_sha256 == self.receipt.request_sha256
                && coefficient.sha256 == self.receipt.coefficients_sha256
                && !coefficient.path.as_os_str().is_empty()
                && coefficient.path.components().all(|c| matches!(c, Component::Normal(_))),
            "detached numerical response differs from the published transaction");
        for (member, sha) in [
            (PathBuf::from(REQUEST), &self.receipt.request_sha256),
            (PathBuf::from(RESPONSE), &self.receipt.response_sha256),
            (Path::new("final").join(&coefficient.path), &coefficient.sha256),
        ] {
            ensure!(&file_sha(&detached_file(&self.root, &member)?)? == sha, "detached numerical transaction changed");
            ensure!(files.insert(member, sha.clone()).is_none(), "overlapping detached numerical files");
        }
        Ok(())
    }

    /// Keep the original request/response bytes and their published identities. Verification
    /// and publication read the newly prepared capture paths on the current filesystem.
    pub fn bind(self, prepared: &mut PreparedFit) -> Result<(PathBuf, PathBuf)> {
        ensure!(!prepared.partial && prepared.stage_replay.is_some() && !prepared.request.stages.is_empty(),
            "frozen numerical results require the completed staged fit");
        let files = (detached_file(&self.root, Path::new(REQUEST))?, detached_file(&self.root, Path::new(RESPONSE))?);
        prepared.frozen_numerical = Some(self);
        Ok(files)
    }

    /// Absolute filenames address different copies on different hosts. Every relocated
    /// member retains its raw content identity. The publisher then compares the full JSON.
    pub(crate) fn relocate(&self, incoming: &mut serde_json::Value, local: &FitRequest) -> Result<()> {
        let mut relocate = |field: &str, path: &Path, sha: &str| -> Result<()> {
            let object = incoming.get_mut(field).context("frozen request lacks its registered operand")?;
            ensure!(object["path"].as_str().is_some_and(|p| Path::new(p).is_absolute())
                && object["sha256"].as_str() == Some(sha) && path.is_absolute() && file_sha(path)? == sha,
                "relocated numerical operand {field} differs from its verified source");
            object["path"] = serde_json::to_value(path)?;
            Ok(())
        };
        relocate("capture", &local.capture.path, &local.capture.sha256)?;
        for (field, file) in [("supplemental", &local.supplemental), ("operands", &local.operands),
            ("recurrent_shutter_request", &local.recurrent_shutter_request)] {
            if let Some(file) = file {
                relocate(field, &file.path, &file.sha256)?;
            }
        }
        Ok(())
    }
}
