//! Fresh stock execution for the native recurrent substrate and its phase-switched SwiGLU drivers.
mod anchor;
use anyhow::{ensure, Context, Result};
use portia_arch::{
    ir_id::ClipboardSlotId,
    wire::{
        deployment::{
            recurrent::{
                RecurrentHost, ShutterDriver, ShutterMetric, ShutterPhaseProof,
                VerifiedShutterReplay,
            },
            BankRoutingPlan, InstalledSubstrate,
        },
        WireCartridgeManifestJson,
    },
};
use portia_core::CartridgeBank;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    process::Command,
};

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Span {
    bank: CartridgeBank,
    tokens: Vec<u32>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    slot: ClipboardSlotId,
    bank: CartridgeBank,
    driver: Option<ShutterDriver>,
    positive_token: u32,
    negative_token: u32,
    prime_open: Vec<Span>,
    prime_clear: Vec<Span>,
    latch: Vec<u32>,
    clear: Vec<u32>,
    read: Vec<u32>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    schema_version: String,
    installed_substrate_sha256: String,
    bank_payloads_sha256: String,
    cases: Vec<Case>,
    #[serde(default)]
    turn_anchors: Vec<anchor::Registration>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transition {
    before: Vec<f32>,
    after: Vec<f32>,
    siblings_before: Vec<Vec<f32>>,
    siblings_after: Vec<Vec<f32>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    slot: ClipboardSlotId,
    bank: CartridgeBank,
    latch: Transition,
    clear: Transition,
    read_open_effect: Vec<f32>,
    read_clear_effect: Vec<f32>,
    cold_effect: Vec<f32>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
#[serde(rename_all = "snake_case")]
enum Boundary {
    SessionStart,
    UserPrefill,
    NewUserTask,
    AssistantFraming,
    SqlClose,
    ThinkingCarry,
}

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Cursor {
    case: usize,
    open: bool,
    span: usize,
    offset: usize,
    token: u32,
    boundary: Boundary,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TimingRow {
    cursor: Cursor,
    before: Vec<f32>,
    after: Vec<f32>,
    logits_effect: Vec<f32>,
}

fn post_timing(
    cases: &[Case],
    host: &RecurrentHost,
    tokenizer: &portia_arch::bpe_encoder::HfPlainBpeEncoder,
) -> Result<Vec<Cursor>> {
    use portia_core::PrefillSegmentKind;
    let mut seen = std::collections::BTreeMap::new();
    let mut cursors = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        if let Some(&idx) = seen.get(&case.slot) {
            let previous: &Case = &cases[idx];
            ensure!(
                case.prime_open == previous.prime_open && case.prime_clear == previous.prime_clear,
                "phase probes must share the same warm prehistory"
            );
            continue;
        }
        seen.insert(case.slot, i);
        let user_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::User);
        let task_scoped = host
            .slots
            .iter()
            .find(|slot| slot.slot == case.slot)
            .is_some_and(|slot| {
                slot.phase_roles.get(&user_bank)
                    == Some(&portia_arch::wire::deployment::recurrent::ShutterRole::ClearOnly)
            });
        for (open, spans) in [(true, &case.prime_open), (false, &case.prime_clear)] {
            let mut found = BTreeSet::new();
            for (j, span) in spans.iter().enumerate() {
                let text = tokenizer.decode_checkpoint_wire(&span.tokens)?;
                let next = spans.get(j + 1).map(|next| next.bank);
                let boundary = match span.bank {
                    CartridgeBank::Base if j == 0 => {
                        ensure!(
                            text.starts_with("<|im_start|>"),
                            "token-zero probe must consume the real ChatML opener"
                        );
                        Boundary::SessionStart
                    }
                    CartridgeBank::Base if text.contains("</sql>") => Boundary::SqlClose,
                    CartridgeBank::Base if next == Some(CartridgeBank::ThinkingStance) => {
                        Boundary::AssistantFraming
                    }
                    CartridgeBank::PrefillSegment(PrefillSegmentKind::User) => {
                        Boundary::UserPrefill
                    }
                    CartridgeBank::ThinkingStance => Boundary::ThinkingCarry,
                    _ => continue,
                };
                let new_task = boundary == Boundary::UserPrefill
                    && task_scoped
                    && text
                        .strip_prefix("<|im_start|>user\n")
                        .and_then(|s| s.strip_suffix("<|im_end|>\n"))
                        .is_some_and(|body| {
                            !body.trim().is_empty()
                                && portia_core::format_user_prompt_envelope(body) == text
                        });
                found.insert(boundary);
                for (k, &token) in span.tokens.iter().enumerate() {
                    cursors.push(Cursor {
                        case: i,
                        open,
                        span: j,
                        offset: k,
                        token,
                        boundary: if new_task && k == 0 {
                            Boundary::NewUserTask
                        } else {
                            boundary
                        },
                    });
                }
            }
            ensure!(found.len()==5 && spans.last().is_some_and(|p|p.bank==CartridgeBank::ThinkingStance),"incomplete PostThinkDirect control timing; require socket, user, framing, Base SQL close and warm thinking carry");
        }
    }
    Ok(cursors)
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn maximum(values: impl IntoIterator<Item = f32>) -> Result<f32> {
    let mut max = 0f32;
    for x in values {
        ensure!(x.is_finite(), "nonfinite stock projection");
        max = max.max(x.abs());
    }
    Ok(max)
}
fn delta(a: &[f32], b: &[f32]) -> Result<f32> {
    ensure!(
        a.len() >= 2 && a.len() == b.len(),
        "truncated physical state pair"
    );
    maximum(a.iter().zip(b).map(|(x, y)| x - y))
}
fn sibling(t: &Transition, n: usize) -> Result<f32> {
    ensure!(
        t.siblings_before.len() == n && t.siblings_after.len() == n,
        "missing physical sibling"
    );
    let mut output = 0f32;
    for (a, b) in t.siblings_before.iter().zip(&t.siblings_after) {
        ensure!(
            maximum(a.iter().copied())? >= 1.,
            "protected sibling is unarmed during its interference probe"
        );
        output = output.max(delta(a, b)?);
    }
    Ok(output)
}
fn metric(x: f32) -> Result<ShutterMetric> {
    ShutterMetric::try_from(x).map_err(anyhow::Error::msg)
}
fn reduce(case: &Case, r: Raw, phys_vocab: usize, hosts: usize) -> Result<ShutterPhaseProof> {
    ensure!(
        r.slot == case.slot && r.bank == case.bank,
        "stock shutter case identity mismatch"
    );
    let role = case.driver.as_ref().map(|d| d.role);
    let mut write_gain: Option<f32> = None;
    let mut forbidden = 0f32;
    for (t, allow, sign) in [
        (&r.latch, role.is_some_and(|r| r.latch()), 1.),
        (&r.clear, role.is_some_and(|r| r.clear()), -1.),
    ] {
        let change = delta(&t.before, &t.after)?;
        if allow {
            let gain = sign * (t.after[0] - t.after[1]);
            write_gain = Some(write_gain.map_or(gain, |v| v.min(gain)));
        } else {
            forbidden = forbidden.max(change);
        }
    }
    for v in [&r.read_open_effect, &r.read_clear_effect, &r.cold_effect] {
        ensure!(v.len() == phys_vocab, "incomplete physical logit evidence");
    }
    let off_read = maximum(
        r.read_open_effect
            .iter()
            .chain(&r.read_clear_effect)
            .copied(),
    )?;
    let sibling_max = sibling(&r.latch, hosts - 1)?.max(sibling(&r.clear, hosts - 1)?);
    let p = usize::try_from(case.positive_token)?;
    let n = usize::try_from(case.negative_token)?;
    ensure!(
        p < phys_vocab && n < phys_vocab && p != n,
        "invalid causal readout labels"
    );
    let code = |v: &[f32]| v[0] - v[1];
    ensure!(
        code(&r.latch.before) < -1. && code(&r.clear.before) > 1.,
        "paired probes lack opposite armed baselines"
    );
    Ok(ShutterPhaseProof {
        slot: r.slot,
        bank: r.bank,
        driver: case.driver.clone(),
        write_gain: metric(write_gain.unwrap_or(0.).max(0.))?,
        read_gain: metric(
            (r.read_open_effect[p] - r.read_open_effect[n])
                .min(r.read_clear_effect[n] - r.read_clear_effect[p])
                .max(0.),
        )?,
        off_write_max_abs: metric(forbidden)?,
        off_read_max_abs: metric(off_read)?,
        sibling_max_abs: metric(sibling_max)?,
        disarmed_logits_max_abs: metric(maximum(r.cold_effect)?)?,
    })
}

/// The caller supplies an immutable operator registration; raw logits and state
/// evidence are produced afresh by the stock driver before Rust binds a release.
pub fn replay(
    checkpoint: &Path,
    manifest: &WireCartridgeManifestJson,
    routing: &BankRoutingPlan,
    request: &Path,
    expected_request_sha256: &str,
) -> Result<VerifiedShutterReplay> {
    replay_with_stock(
        checkpoint,
        manifest,
        routing,
        request,
        expected_request_sha256,
        |args| {
            let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
            let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
            let status = Command::new(python)
                .args(["-m", "mech_interp.circuit_gpu_fitter.stage_forward.shutter"])
                .args(args)
                .env("PYTHONPATH", scripts)
                .env("HF_HUB_OFFLINE", "1")
                .status()?;
            ensure!(status.success(), "stock recurrent shutter replay failed");
            Ok(())
        },
    )
}

/// The bounded test uses the same stock runner and verifier while keeping
/// the Torch import resident across independent checkpoint installations.
pub(in crate::export_safetensors) fn replay_with_stock(
    checkpoint: &Path,
    manifest: &WireCartridgeManifestJson,
    routing: &BankRoutingPlan,
    request: &Path,
    expected_request_sha256: &str,
    run: impl FnOnce([&Path; 5]) -> Result<()>,
) -> Result<VerifiedShutterReplay> {
    use portia_arch::model_identity::EffectiveTokenizer;
    let bytes = std::fs::read(request)?;
    ensure!(
        sha(&bytes) == expected_request_sha256,
        "shutter registration digest mismatch"
    );
    let p: Probe = serde_json::from_slice(&bytes)?;
    let installed = InstalledSubstrate::read(checkpoint)?;
    let config: serde_json::Value =
        serde_json::from_reader(File::open(checkpoint.join("config.json"))?)?;
    let host: RecurrentHost = serde_json::from_value(
        config
            .get("portia_recurrent_host")
            .context("missing installed recurrent host")?
            .clone(),
    )?;
    host.validate()?;
    let executable = manifest.physical_executable_sha256()?;
    ensure!(
        p.schema_version == "portia-recurrent-shutter-v1"
            && p.installed_substrate_sha256 == installed.sha256
            && p.bank_payloads_sha256 == executable,
        "shutter registration differs from actual physical executable"
    );
    let reachable = routing.protocol.reachable_banks();
    let tokenizer = EffectiveTokenizer::read(checkpoint)?;
    let vocab = tokenizer.effective_vocab_size();
    let cfg = config.get("text_config").unwrap_or(&config);
    let physical = usize::try_from(
        cfg["vocab_size"]
            .as_u64()
            .context("missing physical vocab_size")?,
    )?;
    let mut required: BTreeSet<_> = host
        .slots
        .iter()
        .flat_map(|s| reachable.iter().map(move |&b| (s.slot, b)))
        .collect();
    for c in &p.cases {
        ensure!(
            required.remove(&(c.slot, c.bank))
                && c.positive_token != c.negative_token
                && (c.positive_token as usize) < vocab
                && (c.negative_token as usize) < vocab,
            "duplicate or nonphysical case"
        );
        for spans in [&c.prime_open, &c.prime_clear] {
            ensure!(
                !spans.is_empty()
                    && spans.iter().all(|p| reachable.contains(&p.bank)
                        && !p.tokens.is_empty()
                        && p.tokens.iter().all(|&t| (t as usize) < vocab)),
                "unregistered input row in prime history"
            );
        }
        for v in [&c.latch, &c.clear, &c.read] {
            ensure!(
                !v.is_empty() && v.iter().all(|&t| (t as usize) < vocab),
                "invalid stock pulse input"
            );
        }
    }
    ensure!(required.is_empty(), "stock registration omits slot/phase");
    let temp = tempfile::tempdir()?;
    let encoder = tokenizer.encoder()?;
    let cursors =
        if routing.protocol == portia_arch::wire::deployment::BankProtocol::QwenPostThinkDirect {
            post_timing(&p.cases, &host, &encoder)?
        } else {
            Vec::new()
        };
    let timeline = temp.path().join("timing.json");
    let anchors = anchor::trials(
        &p.turn_anchors,
        &p.cases,
        &host,
        &encoder,
        routing.protocol,
        vocab.min(physical),
    )?;
    std::fs::write(
        &timeline,
        serde_json::to_vec(&serde_json::json!({"timing":cursors, "turn_anchors":anchors}))?,
    )?;
    let cart = temp.path().join("overlay.json");
    let raw = temp.path().join("evidence.jsonl");
    std::fs::write(&cart, serde_json::to_vec(manifest)?)?;
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let hash_runner = || -> Result<String> {
        let mut hash = Sha256::new();
        for relative in [
            "mech_interp/circuit_gpu_fitter/stage_forward/shutter.py",
            "mech_interp/circuit_gpu_fitter/stage_forward/mount.py",
            "mech_interp/model_hooks/__init__.py",
            "mech_interp/model_hooks/mount.py",
            "mech_interp/model_hooks/activations.py",
            "mech_interp/model_hooks/validation.py",
            "worker_common/banks.py",
        ] {
            hash.update(relative.as_bytes());
            hash.update([0]);
            std::io::copy(&mut File::open(scripts.join(relative))?, &mut hash)?;
        }
        Ok(format!("{:x}", hash.finalize()))
    };
    let runner_digest = hash_runner()?;
    run([checkpoint, &cart, request, &timeline, &raw])?;
    ensure!(
        std::fs::read(request)? == bytes
            && InstalledSubstrate::read(checkpoint)? == installed
            && hash_runner()? == runner_digest,
        "source changed during recurrent shutter replay"
    );
    let mut probes = Vec::new();
    let mut digest = Sha256::new();
    let mut reader = BufReader::new(File::open(&raw)?);
    let mut line = Vec::new();
    for case in &p.cases {
        line.clear();
        ensure!(
            reader.read_until(b'\n', &mut line)? > 0,
            "stock runner omitted a probe"
        );
        digest.update(&line);
        probes.push(reduce(
            case,
            serde_json::from_slice(&line)?,
            physical,
            host.slots.len() + host.protected_siblings.len(),
        )?);
    }
    for expected in &cursors {
        line.clear();
        ensure!(
            reader.read_until(b'\n', &mut line)? > 0,
            "stock runner omitted a registered timing cursor"
        );
        digest.update(&line);
        let row: TimingRow = serde_json::from_slice(&line)?;
        ensure!(
            &row.cursor == expected && row.logits_effect.len() == physical,
            "stock timing row does not cover the registered cursor/full output"
        );
        let drift = delta(&row.before, &row.after)?;
        let state_ok = if expected.boundary == Boundary::NewUserTask {
            let blank = maximum(row.before.iter().copied())? <= 1e-6 && drift <= 1e-6;
            blank || row.after[1] - row.after[0] >= 1.
        } else {
            drift <= 1e-6
        };
        ensure!(
            state_ok && maximum(row.logits_effect)? <= 1e-3,
            "private register observable at off-phase {:?} (case {}, span {}, token {})",
            expected.boundary,
            expected.case,
            expected.span,
            expected.offset
        );
    }
    let mut turn_anchors = std::collections::BTreeMap::new();
    for trial in &anchors {
        line.clear();
        ensure!(
            reader.read_until(b'\n', &mut line)? > 0,
            "stock runner omitted a turn anchor"
        );
        digest.update(&line);
        let proof = anchor::reduce(
            trial,
            &p.cases[trial.case],
            &line,
            physical,
            host.slots.len() + host.protected_siblings.len(),
        )?;
        turn_anchors.insert(p.cases[trial.case].slot, proof);
    }
    ensure!(reader.fill_buf()?.is_empty(), "extra shutter cases");
    let result = VerifiedShutterReplay {
        installed_substrate_sha256: installed.sha256.clone(),
        pin_executable_sha256: host.pin_executable_sha256.clone(),
        bank_payloads_sha256: executable.clone(),
        request_sha256: expected_request_sha256.to_string(),
        runner_sha256: runner_digest,
        raw_rows_sha256: format!("{:x}", digest.finalize()),
        probes,
        turn_anchors,
    };
    result.validate(&host, routing, &installed.sha256, &executable)?;
    // Keep the observed arrays for independent reproduction and inspection.
    // Another process may have published this identical replay concurrently.
    let parent = request
        .parent()
        .context("missing shutter registration parent")?;
    let name = request
        .file_stem()
        .and_then(|p| p.to_str())
        .context("invalid shutter request name")?;
    let archive = parent.join(format!("{name}.{}.jsonl", result.raw_rows_sha256));
    let mut archive_tmp = tempfile::NamedTempFile::new_in(parent)?;
    std::io::copy(&mut File::open(&raw)?, &mut archive_tmp)?;
    archive_tmp.as_file().sync_all()?;
    if let Err(err) = archive_tmp.persist_noclobber(&archive) {
        if err.error.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err.into());
        }
        let mut hash = Sha256::new();
        std::io::copy(&mut File::open(&archive)?, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()) == result.raw_rows_sha256,
            "existing shutter evidence differs from its content address"
        );
    }
    Ok(result)
}
