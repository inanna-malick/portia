use crate::{export_safetensors::{export_cartridge_to_safetensors_dir_with_receipt,ExportSafetensorsOptions},wire::WireCartridgeManifestJson};
use anyhow::{ensure, Context,Result};
use portia_arch::wire::deployment::InstalledSubstrate;
use serde::Serialize;
use std::path::Path;

/// The loaded native path may differ from the original checkpoint when a stage
/// requires a preinstalled head or vocabulary. Both physical identities are kept.
#[derive(Serialize)]
pub struct StageForwardFingerprint {
    pub source_substrate_sha256:String,
    pub source_config_sha256:String,
    pub installed_substrate_sha256:String,
    pub checkpoint_config_sha256:String,
    pub executable_sha256:Option<String>,
}

fn read_stage_executable(path: &Path) -> Result<(WireCartridgeManifestJson, String)> {
    let cart: WireCartridgeManifestJson = serde_json::from_reader(std::fs::File::open(path)?)?;
    cart.verify_compiled_circuit_integrity()?;
    let digest = cart.physical_executable_sha256()?;
    Ok((cart, digest))
}

/// Verify the executable alone. This does not attest a checkpoint or a native export.
pub fn verify_stage_executable(path: &Path) -> Result<String> {
    Ok(read_stage_executable(path)?.1)
}

/// A readback of ordinary MLP slots can be verified directly by the live worker.
/// A native head must also survive streaming compilation from the specified W0.
pub fn verify_stage_forward(source:&Path,manifest:Option<&Path>,native:Option<&Path>)->Result<StageForwardFingerprint>{
    let base=InstalledSubstrate::read(source)?;
    let mut actual=base.clone();
    let mut executable=None;
    if let Some(path)=manifest {
        let (cart, sha) = read_stage_executable(path)?;
        if let Some(native)=native {
            let receipt:super::ExportSafetensorsReceipt=serde_json::from_reader(std::fs::File::open(native.join("portia_export_receipt.json"))?)?;
            ensure!(receipt.emitted_banks.iter().all(|b|matches!(b.as_str(),"permanent_static"|"vocab_patches")),"native precursor already incorporates dynamic bank payloads");
            actual=InstalledSubstrate::read(native)?;
            ensure!(receipt.installed_substrate.as_ref()==Some(&actual),"loaded native checkpoint differs from export receipt");
            // Replay the existing bounded-memory exporter independently. Receipts
            // adjacent to a checkpoint alone cannot prove who produced its bytes.
            let temp=tempfile::tempdir().context("allocate independent native stage verification")?;
            let options=ExportSafetensorsOptions{static_only:true,
                launch_options:crate::model_identity::WorkerLaunchOptions{model_family:cart.model_id.clone(),..Default::default()},..Default::default()};
            let regenerated=export_cartridge_to_safetensors_dir_with_receipt(source,path,&temp.path().join("witness"),&[],false,&options)?;
            ensure!(regenerated.installed_substrate.as_ref()==Some(&actual) && regenerated.clipboard_slots==receipt.clipboard_slots,"native stage differs from independent source-to-executable replay");
        } else {
            ensure!(cart.pin_intents.is_empty() && cart.vocab_patches.is_empty() && cart.softcapped_swiglu.is_none(),"stock native export required to realize recurrent or vocabulary operands");
        }
        executable=Some(sha);
    } else { ensure!(native.is_none(),"native stage requires its population manifest"); }
    Ok(StageForwardFingerprint{source_config_sha256:base.files["config.json"].clone(),source_substrate_sha256:base.sha256,checkpoint_config_sha256:actual.files["config.json"].clone(),installed_substrate_sha256:actual.sha256,executable_sha256:executable})
}

