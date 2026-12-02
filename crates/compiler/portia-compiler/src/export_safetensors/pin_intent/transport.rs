use anyhow::{ensure, Context, Result};
use half::bf16;
use portia_arch::wire::{DarkReadoutClaim, RailConsumerWitness};
use portia_tensor_vm::in_weight::ports::LexicalReceiver;
use safetensors::Dtype;
use safetensors_surgeon::{
    read_checkpoint_tensor_f64, read_safetensors_header, resolve_checkpoint_tensor_shard,
    Qwen35GeometryWitness,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
};

fn hash_file(path: &Path) -> Result<String> {
    let mut sum = Sha256::new();
    std::io::copy(&mut BufReader::new(File::open(path)?), &mut sum)?;
    Ok(format!("{:x}", sum.finalize()))
}

fn validate_guard_target(
    guard: portia_arch::wire::RailGuard,
    baseline: &portia_arch::wire::deployment::InstalledSubstrate,
    producer: &portia_arch::wire::deployment::InstalledSubstrate,
    layer: usize,
) -> Result<()> {
    if let portia_arch::wire::RailGuard::DisarmInstalledReadout { slot } = guard {
        let registered = baseline
            .recurrent_host
            .as_ref()
            .and_then(|host| host.slots.iter().find(|s| s.slot == slot))
            .context("disarmed rail guard must name a registered native slot")?;
        ensure!(
            producer.recurrent_host == baseline.recurrent_host && registered.layer.get() == layer,
            "disarmed rail guard must retain the same native host and target receiver layer"
        );
    }
    Ok(())
}

struct RegisteredRailCapture {
    path: PathBuf,
    layer: portia_core::LayerIndex,
}

impl RegisteredRailCapture {
    fn open(dir: &Path, witness: &RailConsumerWitness) -> Result<Self> {
        let name = Path::new(&witness.capture_file);
        ensure!(name.components().count() == 1 && matches!(name.components().next(), Some(Component::Normal(_))),
            "invalid consumer capture filename");
        let base = dir.canonicalize()?;
        let path = base.join(name).canonicalize()?;
        ensure!(path.starts_with(&base), "physical rail capture escaped custody");
        ensure!(hash_file(&path)? == witness.capture_sha256, "native receiver capture digest mismatch");

        let (_, header) = read_safetensors_header(&path)?;
        let metadata = header.metadata().as_ref().context("missing physical consumer provenance")?;
        let captured_guard: portia_arch::wire::RailGuard = serde_json::from_str(
            metadata.get("guard").context("missing physical rail guard scope")?
        )?;
        ensure!(captured_guard == witness.guard, "rail guard scope differs from its capture");
        witness.producer.validate()?;
        witness.baseline.validate()?;
        ensure!(metadata.get("producer_sha256") == Some(&witness.producer.sha256)
            && metadata.get("baseline_sha256") == Some(&witness.baseline.sha256)
            && witness.producer.sha256 != witness.baseline.sha256,
            "rail capture checkpoint identities differ from the registered operands");
        ensure!(portia_core::provenance::is_valid_sha256_hex(&witness.request_sha256)
            && metadata.get("request_sha256") == Some(&witness.request_sha256), "rail request SHA mismatch");
        let prefixes: Vec<Vec<u32>> = serde_json::from_str(metadata.get("prefixes").context("capture prefix evidence missing")?)?;
        ensure!(prefixes == witness.consumer_prefixes, "capture prefix/layer custody mismatch");
        let layer = metadata.get("consumer_layer").context("missing physical rail layer")?.parse()?;
        validate_guard_target(witness.guard, &witness.baseline, &witness.producer, layer)?;
        Ok(Self { path, layer: portia_core::LayerIndex::new(layer) })
    }
}

/// Recover the physical consumer layer from its authenticated capture.
pub fn receiver_rail_capture_layer(dir: &Path, witness: &RailConsumerWitness) -> Result<portia_core::LayerIndex> {
    Ok(RegisteredRailCapture::open(dir, witness)?.layer)
}

/// Check the native rail producer against the same checkpoint inventory that
/// attests mounted banks; verified pre-MLP or Delta rows must still come from
/// their respective consumption site.
pub fn verify_installed_rail_producer(source: &Path, witness: &RailConsumerWitness) -> Result<()> {
    let identity = portia_arch::wire::deployment::InstalledSubstrate::read(source)?;
    ensure!(
        identity == witness.producer,
        "rail consumer archive does not match its complete physical source"
    );
    let geometry = Qwen35GeometryWitness::read(source)?;
    check_producer_rows(
        source,
        &witness.frame,
        witness.producer_slot_lo,
        witness.probe_count,
        witness.amplitude,
        &geometry,
    )
}

pub fn prepare_rail_capture(
    plan: &portia_arch::wire::RailCapturePlan,
    relative_to: &Path,
) -> Result<portia_arch::wire::RailCaptureRequest> {
    use portia_arch::{
        model_identity::EffectiveTokenizer,
        wire::{deployment::InstalledSubstrate, RailCaptureRequest},
    };
    let source = relative_to.join(&plan.producer_checkpoint);
    let base = relative_to.join(&plan.baseline_checkpoint);
    super::phase::check_consumer_window(&source, plan.layer)?;
    let original = Qwen35GeometryWitness::read(&base)?;
    let installed = Qwen35GeometryWitness::read(&source)?;
    let tokenizer = EffectiveTokenizer::read(&source)?;
    let effective = tokenizer.effective_vocab_size();
    ensure!(
        tokenizer == EffectiveTokenizer::read(&base)?
            && original.hidden_size() == installed.hidden_size()
            && original.layer_types().eq(installed.layer_types())
            && plan.layer > 0
            && installed.layer_type(plan.layer).is_some(),
        "rail capture baseline/producer geometry or tokenizer mismatch"
    );
    let base_words = Matrix::checkpoint(&base, "embed_tokens.weight")?;
    let words = Matrix::checkpoint(&source, "embed_tokens.weight")?;
    ensure!(
        words.rows >= effective
            && words.rows == base_words.rows
            && words.cols == installed.hidden_size()
            && base_words.cols == words.cols,
        "rail capture physical word table mismatch"
    );
    ensure!(
        plan.consumer_prefixes.first().is_some_and(Vec::is_empty)
            && plan.consumer_prefixes.len() >= 2
            && plan.consumer_prefixes.iter().collect::<BTreeSet<_>>().len()
                == plan.consumer_prefixes.len()
            && plan
                .consumer_prefixes
                .iter()
                .flatten()
                .all(|&t| (t as usize) < effective),
        "rail capture requires a cold and distinct effective-token warm prefix"
    );
    let baseline = InstalledSubstrate::read(&base)?;
    let producer = InstalledSubstrate::read(&source)?;
    ensure!(
        baseline.sha256 != producer.sha256,
        "rail gain must be compared against a distinct baseline"
    );
    validate_guard_target(plan.guard, &baseline, &producer, plan.layer)?;
    check_producer_rows(
        &source,
        &plan.frame,
        plan.producer_slot_lo,
        plan.probe_count,
        plan.amplitude,
        &installed,
    )?;
    Ok(RailCaptureRequest {
        guard: plan.guard,
        schema_version: "portia-rail-capture-v1",
        baseline,
        producer,
        layer: plan.layer,
        effective_vocab: effective,
        physical_vocab: words.rows,
        hidden_size: words.cols,
        guard_input_ids: RailConsumerWitness::guard_tokens(effective)?,
        consumer_prefixes: plan.consumer_prefixes.clone(),
        frame: plan.frame.clone(),
        producer_slot_lo: plan.producer_slot_lo,
        probe_count: plan.probe_count,
        amplitude: plan.amplitude,
    })
}

pub fn prepare_rail_frame(
    plan: &portia_arch::wire::RailFramePlan,
    relative: &Path,
) -> Result<portia_arch::wire::RailFrameRequest> {
    use portia_arch::wire::{
        deployment::InstalledSubstrate, CoactiveFrameOperand, RailFrameRequest,
    };
    let checkpoint = relative.join(&plan.baseline_checkpoint);
    let base = InstalledSubstrate::read(&checkpoint)?;
    let geometry = Qwen35GeometryWitness::read(&checkpoint)?;
    let h = geometry.hidden_size();
    ensure!(
        plan.rank > 0
            && plan.rank <= h
            && plan.probe_count > 0
            && plan.probe_count <= h
            && plan.probe_count <= portia_core::TOTAL_RESERVED_SLOTS / 2
            && [
                plan.amplitude,
                plan.max_word_projection,
                plan.max_reader_norm
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.)
            && (0.0..=1.0).contains(&plan.max_coactive_projection)
            && !plan.consumer_layers.is_empty()
            && plan
                .consumer_layers
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                == plan.consumer_layers.len(),
        "invalid rail rank, probe count, consumer assignment or preregistered bounds"
    );
    let config: serde_json::Value =
        serde_json::from_reader(File::open(checkpoint.join("config.json"))?)?;
    ensure!(
        config
            .get("text_config")
            .and_then(|c| c.get("tie_word_embeddings"))
            .or_else(|| config.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            == Some(true),
        "rail spectral proposal requires a physically tied checkpoint"
    );
    crate::numerics::checkpoint::io::verify_tied_vocab_tensors_equal(&checkpoint)?;
    let locate = |suffix: &str| -> Result<_> {
        let keys =
            ["model.", "model.language_model.", "model.llm."].map(|p| format!("{p}{suffix}"));
        let (_, key, _, info) = resolve_checkpoint_tensor_shard(&checkpoint, &keys)?;
        Ok((key, info))
    };
    let (word_tensor, word) = locate("embed_tokens.weight")?;
    let (final_norm_tensor, gain) = locate("norm.weight")?;
    ensure!(
        word.dtype == Dtype::BF16
            && word.shape.len() == 2
            && word.shape[1] == h
            && gain.shape == [h],
        "invalid tied-word table or final gain"
    );
    let mut consumer_norm_tensors = Vec::new();
    for l in &plan.consumer_layers {
        ensure!(
            *l > 0 && geometry.layer_type(*l).is_some(),
            "rail receiver must be a physical layer downstream of the producer"
        );
        let (name, info) = locate(&format!("layers.{l}.input_layernorm.weight"))?;
        ensure!(info.shape == [h], "invalid native receiver gain");
        consumer_norm_tensors.push(name);
    }
    let mut seen = BTreeSet::new();
    for op in &plan.coactive_operands {
        let (name, index, reader) = match op {
            CoactiveFrameOperand::Reader {
                tensor,
                index,
                norm_tensor,
            } => {
                let (_, _, _, gamma) =
                    resolve_checkpoint_tensor_shard(&checkpoint, &[norm_tensor])?;
                ensure!(
                    gamma.shape == [h],
                    "co-active reader RMS gain shape mismatch"
                );
                (tensor, *index, true)
            }
            CoactiveFrameOperand::Writer { tensor, index } => (tensor, *index, false),
        };
        let (_, _, _, matrix) = resolve_checkpoint_tensor_shard(&checkpoint, &[name])?;
        ensure!(
            seen.insert((name, index, reader))
                && matrix.shape.len() == 2
                && if reader {
                    matrix.shape[1] == h && index < matrix.shape[0]
                } else {
                    matrix.shape[0] == h && index < matrix.shape[1]
                },
            "invalid or duplicate physical coactive frame operand"
        );
    }
    Ok(RailFrameRequest {
        schema_version: "portia-rail-frame-v1",
        baseline: base,
        rank: plan.rank,
        hidden_size: h,
        physical_vocab: word.shape[0],
        word_tensor,
        final_norm_tensor,
        consumer_norm_tensors,
        coactive_operands: plan.coactive_operands.clone(),
        max_word_projection: plan.max_word_projection,
        max_reader_norm: plan.max_reader_norm,
        max_coactive_projection: plan.max_coactive_projection,
        amplitude: plan.amplitude,
        probe_count: plan.probe_count,
    })
}

struct Matrix {
    file: BufReader<File>,
    start: u64,
    rows: usize,
    cols: usize,
}
impl Matrix {
    fn checkpoint(path: &Path, suffix: &str) -> Result<Self> {
        let names =
            ["model.", "model.language_model.", "model.llm."].map(|p| format!("{p}{suffix}"));
        let (file, _, base, info) = resolve_checkpoint_tensor_shard(path, &names)?;
        Self::open(&file, base, &info)
    }
    fn capture(path: &Path, name: &str) -> Result<Self> {
        let (base, meta) = read_safetensors_header(path)?;
        Self::open(
            path,
            base,
            meta.info(name)
                .with_context(|| format!("missing stock evidence {name}"))?,
        )
    }
    fn open(path: &Path, base: u64, info: &safetensors::tensor::TensorInfo) -> Result<Self> {
        ensure!(
            info.dtype == Dtype::BF16 && info.shape.len() == 2 && !info.shape.contains(&0),
            "expected nonempty BF16 matrix"
        );
        Ok(Self {
            file: BufReader::new(File::open(path)?),
            start: base
                .checked_add(info.data_offsets.0 as u64)
                .context("tensor offset overflow")?,
            rows: info.shape[0],
            cols: info.shape[1],
        })
    }
    fn receiver_rows(path: &Path, prefixes: usize, vocab: usize, hidden: usize) -> Result<Self> {
        let (base, header) = read_safetensors_header(path)?;
        let mut info = header
            .info("consumer")
            .context("missing native receiver")?
            .clone();
        ensure!(
            info.shape == [prefixes, vocab, hidden],
            "native receiver cursor extent mismatch"
        );
        info.shape = vec![
            prefixes
                .checked_mul(vocab)
                .context("receiver extent overflow")?,
            hidden,
        ];
        Self::open(path, base, &info)
    }
    fn row_slice(&mut self, r: usize, c: usize, out: &mut [u8]) -> Result<()> {
        ensure!(
            out.len().is_multiple_of(2)
                && r < self.rows
                && c.checked_add(out.len() / 2).is_some_and(|n| n <= self.cols),
            "transport tensor slice exceeds shape"
        );
        let byte_offset = (r as u64)
            .checked_mul(self.cols as u64)
            .and_then(|x| x.checked_add(c as u64))
            .and_then(|x| x.checked_mul(2))
            .and_then(|x| x.checked_add(self.start))
            .context("transport tensor offset overflow")?;
        self.file.seek(SeekFrom::Start(byte_offset))?;
        self.file.read_exact(out)?;
        Ok(())
    }
}
fn numbers(row: &[u8]) -> impl Iterator<Item = f32> + '_ {
    row.chunks_exact(2)
        .map(|x| bf16::from_le_bytes([x[0], x[1]]).to_f32())
}

pub(super) fn check_producer_rows(
    source: &Path,
    frame: &portia_arch::wire::OmegaDarkFrame,
    producer_slot_lo: usize,
    probe_count: usize,
    amplitude: f32,
    g: &Qwen35GeometryWitness,
) -> Result<()> {
    let gamma_names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.0.post_attention_layernorm.weight"));
    let (_, gamma) = read_checkpoint_tensor_f64(source, &gamma_names)?;
    let expected = frame.bootstrap_slots(
        &gamma.into_iter().map(|x| x as f32).collect::<Vec<_>>(),
        probe_count,
        amplitude,
    )?;
    let k = probe_count
        .checked_mul(2)
        .context("probe footprint overflow")?;
    let h = g.hidden_size();
    ensure!(
        producer_slot_lo
            .checked_add(k)
            .is_some_and(|x| x <= g.intermediate_size()),
        "producer outside native MLP"
    );
    for (name, values) in [
        ("gate_proj", &expected.gate_rows),
        ("up_proj", &expected.up_rows),
        ("down_proj", &expected.down_cols),
    ] {
        let mut matrix = Matrix::checkpoint(source, &format!("layers.0.mlp.{name}.weight"))?;
        let down = name == "down_proj";
        let (rows, cols) = if down { (h, k) } else { (k, h) };
        let mut raw = vec![0; 2 * cols];
        for r in 0..rows {
            matrix.row_slice(
                if down { r } else { r + producer_slot_lo },
                if down { producer_slot_lo } else { 0 },
                &mut raw,
            )?;
            ensure!(
                numbers(&raw)
                    .zip(&values[r * cols..(r + 1) * cols])
                    .all(|(x, &y)| x == bf16::from_f32(y).to_f32()),
                "layer-0 rail producer readback disagrees on {name} row {r}"
            );
        }
    }
    Ok(())
}

/// Every stored coefficient is a dyadic rational. Sum E*u + E*u*gamma
/// in exponent bins: a rounded floating dot can cancel a nonzero middle term.
fn exact_linear_null(word: impl Iterator<Item = f32>, gamma: &[f64], axis: &[f32]) -> Result<bool> {
    fn split(x: f32) -> Result<(i128, i32)> {
        ensure!(x.is_finite(), "nonfinite exact readout operand");
        let bits = x.to_bits();
        let exp = (bits >> 23) & 255;
        let mantissa = bits & 0x7fffff;
        let sign = if bits >> 31 == 0 { 1 } else { -1 };
        Ok(if exp == 0 {
            (sign * i128::from(mantissa), -149)
        } else {
            (sign * i128::from(mantissa | 0x800000), exp as i32 - 150)
        })
    }
    // Three finite f32 factors have actual exponents in [-447, 312].
    let mut bins = [0i128; 760];
    for ((e, &g), &u) in word.zip(gamma).zip(axis) {
        let gf = g as f32;
        ensure!(f64::from(gf) == g, "unsupported exact final norm precision");
        let (e, ee) = split(e)?;
        let (u, eu) = split(u)?;
        let (g, eg) = split(gf)?;
        for (coefficient, exponent) in [(e * u, ee + eu), (e * u * g, ee + eu + eg)] {
            let bin = &mut bins[(exponent + 447) as usize];
            *bin = bin
                .checked_add(coefficient)
                .context("exact readout sum overflow")?;
        }
    }
    let mut carry = 0i128;
    for n in bins {
        let v = n
            .checked_add(carry)
            .context("exact readout carry overflow")?;
        if v % 2 != 0 {
            return Ok(false);
        }
        carry = v / 2;
    }
    Ok(carry == 0)
}

fn check_readout(
    source: &Path,
    capture: &Path,
    w: &RailConsumerWitness,
    vocab: usize,
    use_case: RailCaptureUse,
) -> Result<()> {
    let config: serde_json::Value =
        serde_json::from_reader(File::open(source.join("config.json"))?)?;
    let cfg = config.get("text_config").unwrap_or(&config);
    ensure!(
        cfg["tie_word_embeddings"] == true
            || cfg.get("tie_word_embeddings").is_none() && config["tie_word_embeddings"] == true,
        "dark frame requires a witnessed tied word table"
    );
    crate::numerics::checkpoint::io::verify_tied_vocab_tensors_equal(source)?;
    let (_, gamma) = read_checkpoint_tensor_f64(
        source,
        &[
            "model.norm.weight",
            "model.language_model.norm.weight",
            "model.llm.norm.weight",
        ],
    )?;
    let mut word = Matrix::checkpoint(source, "embed_tokens.weight")?;
    ensure!(
        gamma.len() == word.cols && word.rows >= vocab,
        "final norm/word table geometry mismatch"
    );
    // A linear null claim includes the entire physical word table (even padded
    // rows). It is independent of the finite stock nonlinear transport probe.
    if w.frame.claim == DarkReadoutClaim::ExactLinearNull {
        let mut raw = vec![0; 2 * word.cols];
        for i in 0..word.rows {
            word.row_slice(i, 0, &mut raw)?;
            for u in std::iter::once(&w.frame.rail).chain(&w.frame.wires) {
                ensure!(
                    exact_linear_null(numbers(&raw), &gamma, u)?,
                    "claimed exact dark column is observable at word row {i}"
                );
            }
        }
    }
    let (_, meta) = read_safetensors_header(capture)?;
    let tags = meta
        .metadata()
        .as_ref()
        .context("missing physical guard metadata")?;
    let tokens: Vec<u32> = serde_json::from_str(
        tags.get("guard_input_ids")
            .context("missing registered guard input cursors")?,
    )?;
    ensure!(
        tokens == RailConsumerWitness::guard_tokens(vocab)?,
        "guard input IDs differ from the registered checkpoint grid"
    );
    let rows = w
        .consumer_prefixes
        .len()
        .checked_mul(tokens.len())
        .context("guard cursor extent overflow")?;
    let expected_digest = tags
        .get("ordered_guard_sha256")
        .context("missing ordered guard cursor digest")?;
    let mut guards = Sha256::new();
    guards.update(b"portia.rail.guard.bf16.v1");
    let mut before = Matrix::capture(capture, "base_guard_logits")?;
    let mut after = Matrix::capture(capture, "producer_guard_logits")?;
    ensure!(
        before.rows == rows
            && after.rows == before.rows
            && after.cols == before.cols
            && after.cols == word.rows,
        "require matched disarmed full-vocabulary guard logits"
    );
    let mut consumer = Matrix::receiver_rows(capture, w.consumer_prefixes.len(), vocab, word.cols)?;
    let mut hidden = vec![0; word.cols * 2];
    let mut a = vec![0; before.cols * 2];
    let mut b = vec![0; before.cols * 2];
    let mut range = (f32::INFINITY, f32::NEG_INFINITY);
    for r in 0..before.rows {
        before.row_slice(r, 0, &mut a)?;
        after.row_slice(r, 0, &mut b)?;
        let prefix = &w.consumer_prefixes[r / tokens.len()];
        guards.update((prefix.len() as u64).to_le_bytes());
        for token in prefix {
            guards.update(token.to_le_bytes());
        }
        guards.update(tokens[r % tokens.len()].to_le_bytes());
        let cursor = (r / tokens.len()) * vocab + tokens[r % tokens.len()] as usize;
        consumer.row_slice(cursor, 0, &mut hidden)?;
        guards.update(&hidden);
        guards.update(&a);
        guards.update(&b);
        for (x, y) in numbers(&a).zip(numbers(&b)) {
            ensure!(
                x.is_finite() && y.is_finite() && (matches!(use_case, RailCaptureUse::CalibrateTeardown) || (x - y).abs() <= 1e-3),
                "stock disarmed guard logit drift exceeds 1e-3"
            );
            range = (range.0.min(x), range.1.max(x));
        }
    }
    ensure!(
        &format!("{:x}", guards.finalize()) == expected_digest,
        "ordered guard row/cursor evidence mismatch"
    );
    ensure!(range.1 - range.0 > 0.05, "vacuous disarmed guard output");
    Ok(())
}

pub(in crate::export_safetensors) fn receiver(
    source: &Path,
    evidence_dir: &Path,
    w: &RailConsumerWitness,
    layer: usize,
    g: &Qwen35GeometryWitness,
    vocab: usize,
) -> Result<LexicalReceiver> {
    ensure!(w.guard.admits(None), "a native input rail requires whole-model disarmed outputs");
    receiver_rows(source, evidence_dir, w, layer, g, vocab)
}

pub(super) fn receiver_rows(
    source: &Path,
    evidence_dir: &Path,
    w: &RailConsumerWitness,
    layer: usize,
    g: &Qwen35GeometryWitness,
    vocab: usize,
) -> Result<LexicalReceiver> {
    load_receiver(source, evidence_dir, w, layer, g, vocab, RailCaptureUse::VerifyConsumer)
}

#[derive(Copy, Clone)]
enum RailCaptureUse {
    VerifyConsumer,
    // The uncompensated precursor can exceed the release limit. It supplies
    // receiver rows only; the finished checkpoint gets its own full output gate.
    CalibrateTeardown,
}

pub(super) fn exit_reader(
    source: &Path, evidence_dir: &Path, w: &RailConsumerWitness, layer: usize,
    g: &Qwen35GeometryWitness, vocab: usize,
) -> Result<Vec<f32>> {
    Ok(load_receiver(source, evidence_dir, w, layer, g, vocab, RailCaptureUse::CalibrateTeardown)?
        .normalized_transported_reader()?)
}

fn load_receiver(
    source: &Path, evidence_dir: &Path, w: &RailConsumerWitness, layer: usize,
    g: &Qwen35GeometryWitness, vocab: usize, use_case: RailCaptureUse,
) -> Result<LexicalReceiver> {
    w.frame.validate(g.hidden_size())?;
    super::phase::check_consumer_window(source, layer)?;
    ensure!(
        layer > 0,
        "token-zero SwiGLU producer must precede DeltaNet consumer"
    );
    verify_installed_rail_producer(source, w)?;
    let capture = RegisteredRailCapture::open(evidence_dir, w)?;
    ensure!(capture.layer == portia_core::LayerIndex::new(layer), "capture prefix/layer custody mismatch");
    ensure!(
        w.consumer_prefixes.len() >= 2
            && w.consumer_prefixes.first().is_some_and(Vec::is_empty)
            && w.consumer_prefixes.iter().collect::<BTreeSet<_>>().len()
                == w.consumer_prefixes.len()
            && w.consumer_prefixes
                .iter()
                .flatten()
                .all(|&t| (t as usize) < vocab),
        "capture needs a cold and distinct warm effective-token prefix"
    );
    check_readout(source, &capture.path, w, vocab, use_case)?;
    let gamma_names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.{layer}.input_layernorm.weight"));
    let (_, gamma) = read_checkpoint_tensor_f64(source, &gamma_names)?;
    let rail = w
        .frame
        .rail_reader(&gamma.into_iter().map(|x| x as f32).collect::<Vec<_>>())?;
    LexicalReceiver::from_consumer_capture(&capture.path, "consumer", vocab, w.consumer_prefixes.len(), rail)
        .map_err(Into::into)
}

#[cfg(test)]
mod exact_tests {
    use super::exact_linear_null;
    #[test]
    fn tied_table_checks_unequal_exponents_before_cancellation() {
        let e = [2f32.powi(120), 1., -2f32.powi(120)];
        assert!(!exact_linear_null(e.into_iter(), &[0.; 3], &[1.; 3]).unwrap());
        assert!(exact_linear_null(e.into_iter(), &[0., -1., 0.], &[1.; 3]).unwrap());
        assert!(exact_linear_null([1., 1.].into_iter(), &[0.25, 0.25], &[0.5, -0.5]).unwrap());
    }
}
