//! Fresh stock execution for the native recurrent substrate and its phase-switched SwiGLU drivers.
use anyhow::{ensure,Context,Result};
use portia_arch::{ir_id::ClipboardSlotId,wire::{deployment::{BankRoutingPlan,InstalledSubstrate,recurrent::{RecurrentHost,ShutterDriver,ShutterMetric,ShutterPhaseProof,VerifiedShutterReplay}},WireCartridgeManifestJson}};
use portia_core::CartridgeBank;
use serde::{Deserialize,Serialize};
use sha2::{Digest,Sha256};
use std::{collections::BTreeSet,fs::File,io::{BufRead,BufReader},path::Path,process::Command};

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {bank:CartridgeBank,tokens:Vec<u32>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    slot:ClipboardSlotId,bank:CartridgeBank,driver:Option<ShutterDriver>,
    positive_token:u32,negative_token:u32,
    prime_open:Vec<Span>,prime_clear:Vec<Span>,latch:Vec<u32>,clear:Vec<u32>,read:Vec<u32>,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    schema_version:String,installed_substrate_sha256:String,bank_payloads_sha256:String,
    cases:Vec<Case>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transition {
    before:Vec<f32>, after:Vec<f32>,
    siblings_before:Vec<Vec<f32>>, siblings_after:Vec<Vec<f32>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    slot:ClipboardSlotId,bank:CartridgeBank,latch:Transition,clear:Transition,
    read_open_effect:Vec<f32>,read_clear_effect:Vec<f32>,cold_effect:Vec<f32>,
}
fn sha(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
fn maximum(values:impl IntoIterator<Item=f32>)->Result<f32>{
    let mut max=0f32;
    for x in values{ensure!(x.is_finite(),"nonfinite stock projection");max=max.max(x.abs());}
    Ok(max)
}
fn delta(a:&[f32],b:&[f32])->Result<f32>{
    ensure!(a.len()>=2 && a.len()==b.len(),"truncated physical state pair");
    maximum(a.iter().zip(b).map(|(x,y)|x-y))
}
fn sibling(t:&Transition,n:usize)->Result<f32>{
    ensure!(t.siblings_before.len()==n && t.siblings_after.len()==n,"missing physical sibling");
    let mut output=0f32;
    for (a,b) in t.siblings_before.iter().zip(&t.siblings_after){output=output.max(delta(a,b)?);}
    Ok(output)
}
fn metric(x:f32)->Result<ShutterMetric>{ShutterMetric::try_from(x).map_err(anyhow::Error::msg)}
fn reduce(case:&Case,r:Raw,phys_vocab:usize,hosts:usize)->Result<ShutterPhaseProof>{
    ensure!(r.slot==case.slot && r.bank==case.bank,"stock shutter case identity mismatch");
    let role=case.driver.as_ref().map(|d|d.role);
    let mut write_gain:Option<f32>=None;
    let mut forbidden=0f32;
    for (t,allow,sign) in [(&r.latch,role.is_some_and(|r|r.latch()),1.),(&r.clear,role.is_some_and(|r|r.clear()),-1.)] {
        let change=delta(&t.before,&t.after)?;
        if allow {
            let gain=sign*(t.after[0]-t.after[1]);
            write_gain=Some(write_gain.map_or(gain,|v|v.min(gain)));
        }else{forbidden=forbidden.max(change);}
    }
    for v in [&r.read_open_effect,&r.read_clear_effect,&r.cold_effect]{ensure!(v.len()==phys_vocab,"incomplete physical logit evidence");}
    let off_read=maximum(r.read_open_effect.iter().chain(&r.read_clear_effect).copied())?;
    let sibling_max=sibling(&r.latch,hosts-1)?.max(sibling(&r.clear,hosts-1)?);
    let p=usize::try_from(case.positive_token)?;
    let n=usize::try_from(case.negative_token)?;
    ensure!(p<phys_vocab && n<phys_vocab && p!=n,"invalid causal readout labels");
    let code=|v:&[f32]| v[0]-v[1];
    ensure!(code(&r.latch.before)< -1. && code(&r.clear.before)>1.,"paired probes lack opposite armed baselines");
    Ok(ShutterPhaseProof{slot:r.slot,bank:r.bank,driver:case.driver.clone(),
        write_gain:metric(write_gain.unwrap_or(0.).max(0.))?,
        read_gain:metric((r.read_open_effect[p]-r.read_open_effect[n]).min(r.read_clear_effect[n]-r.read_clear_effect[p]).max(0.))?,
        off_write_max_abs:metric(forbidden)?,off_read_max_abs:metric(off_read)?,sibling_max_abs:metric(sibling_max)?,disarmed_logits_max_abs:metric(maximum(r.cold_effect)?)?})
}

/// The caller supplies an immutable operator registration; raw logits and state
/// evidence are produced afresh by the stock driver before Rust binds a release.
pub fn replay(checkpoint:&Path,manifest:&WireCartridgeManifestJson,routing:&BankRoutingPlan,request:&Path,expected_request_sha256:&str)->Result<VerifiedShutterReplay>{
    use portia_arch::model_identity::EffectiveTokenizer;
    let bytes=std::fs::read(request)?;
    ensure!(sha(&bytes)==expected_request_sha256,"shutter registration digest mismatch");
    let p:Probe=serde_json::from_slice(&bytes)?;
    let installed=InstalledSubstrate::read(checkpoint)?;
    let config:serde_json::Value=serde_json::from_reader(File::open(checkpoint.join("config.json"))?)?;
    let host:RecurrentHost=serde_json::from_value(config.get("portia_recurrent_host").context("missing installed recurrent host")?.clone())?;
    host.validate()?;
    let executable=manifest.physical_executable_sha256()?;
    ensure!(p.schema_version=="portia-recurrent-shutter-v1" && p.installed_substrate_sha256==installed.sha256 && p.bank_payloads_sha256==executable,"shutter registration differs from actual physical executable");
    let reachable=routing.protocol.reachable_banks();
    let vocab=EffectiveTokenizer::read(checkpoint)?.effective_vocab_size();
    let cfg=config.get("text_config").unwrap_or(&config);
    let physical=usize::try_from(cfg["vocab_size"].as_u64().context("missing physical vocab_size")?)?;
    let mut required:BTreeSet<_>=host.slots.iter().flat_map(|s|reachable.iter().map(move|&b|(s.slot,b))).collect();
    for c in &p.cases{
        ensure!(required.remove(&(c.slot,c.bank)) && c.positive_token!=c.negative_token && (c.positive_token as usize)<vocab && (c.negative_token as usize)<vocab,"duplicate or nonphysical case");
        for spans in [&c.prime_open,&c.prime_clear]{
            ensure!(!spans.is_empty() && spans.iter().all(|p|reachable.contains(&p.bank) && !p.tokens.is_empty() && p.tokens.iter().all(|&t|(t as usize)<vocab)),"unregistered input row in prime history");
        }
        for v in [&c.latch,&c.clear,&c.read]{ensure!(!v.is_empty() && v.iter().all(|&t|(t as usize)<vocab),"invalid stock pulse input");}
    }
    ensure!(required.is_empty(),"stock registration omits slot/phase");
    let temp=tempfile::tempdir()?;
    let cart=temp.path().join("overlay.json");let raw=temp.path().join("evidence.jsonl");
    std::fs::write(&cart,serde_json::to_vec(manifest)?)?;
    let scripts=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let module=scripts.join("mech_interp/circuit_gpu_fitter/stage_forward/shutter.py");
    let runner_digest=sha(&std::fs::read(&module)?);
    let python=std::env::var_os("PORTIA_PYTHON").unwrap_or_else(||"python3".into());
    let status=Command::new(python).args(["-m","mech_interp.circuit_gpu_fitter.stage_forward.shutter"])
        .arg(checkpoint).arg(&cart).arg(request).arg(&raw).env("PYTHONPATH",&scripts).env("HF_HUB_OFFLINE","1").status()?;
    ensure!(status.success(),"stock recurrent shutter replay failed");
    ensure!(std::fs::read(request)?==bytes && InstalledSubstrate::read(checkpoint)?==installed && sha(&std::fs::read(&module)?)==runner_digest,"source changed during recurrent shutter replay");
    let mut probes=Vec::new();
    let mut digest=Sha256::new();
    let mut reader=BufReader::new(File::open(&raw)?);
    let mut line=Vec::new();
    for case in &p.cases{
        line.clear();ensure!(reader.read_until(b'\n',&mut line)?>0,"stock runner omitted a probe");digest.update(&line);
        probes.push(reduce(case,serde_json::from_slice(&line)?,physical,host.slots.len())?);
    }
    ensure!(reader.fill_buf()?.is_empty(),"extra shutter cases");
    let result=VerifiedShutterReplay{installed_substrate_sha256:installed.sha256.clone(),pin_executable_sha256:host.pin_executable_sha256.clone(),bank_payloads_sha256:executable.clone(),request_sha256:expected_request_sha256.to_string(),runner_sha256:runner_digest,raw_rows_sha256:format!("{:x}",digest.finalize()),probes};
    result.validate(&host,routing,&installed.sha256,&executable)?;
    Ok(result)
}

