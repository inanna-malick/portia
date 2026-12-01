use anyhow::{ensure, Context, Result};
use half::bf16;
use portia_arch::wire::{DarkReadoutClaim, RailConsumerWitness};
use portia_tensor_vm::in_weight::ports::LexicalReceiver;
use safetensors::Dtype;
use safetensors_surgeon::{
    discover_checkpoint_shards, read_checkpoint_tensor_f64, read_safetensors_header,
    resolve_checkpoint_tensor_shard, Qwen35GeometryWitness,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Component, Path},
};

fn hash_file(path: &Path) -> Result<String> {
    let mut sum = Sha256::new();
    std::io::copy(&mut BufReader::new(File::open(path)?), &mut sum)?;
    Ok(format!("{:x}", sum.finalize()))
}

/// Bind all source shards, the architecture and effective-tokenizer sources,
/// including the exact upstream GQA, gated-DeltaNet and feed-forward writers.
pub(super) fn source_identity(path: &Path) -> Result<BTreeMap<String, String>> {
    let mut names = discover_checkpoint_shards(path)?.shard_filenames;
    names.extend(["config.json".to_string(), "tokenizer.json".to_string()]);
    for optional in ["tokenizer_config.json", "model.safetensors.index.json"] {
        if path.join(optional).is_file() {
            names.insert(optional.into());
        }
    }
    names
        .into_iter()
        .map(|s| Ok((s.clone(), hash_file(&path.join(&s))?)))
        .collect()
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

fn check_producer(source: &Path, w: &RailConsumerWitness, g: &Qwen35GeometryWitness) -> Result<()> {
    let gamma_names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.0.post_attention_layernorm.weight"));
    let (_, gamma) = read_checkpoint_tensor_f64(source, &gamma_names)?;
    let expected = w.frame.bootstrap_slots(
        &gamma.into_iter().map(|x| x as f32).collect::<Vec<_>>(),
        w.probe_count,
        w.amplitude,
    )?;
    let k = w
        .probe_count
        .checked_mul(2)
        .context("probe footprint overflow")?;
    let h = g.hidden_size();
    ensure!(
        w.producer_slot_lo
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
                if down { r } else { r + w.producer_slot_lo },
                if down { w.producer_slot_lo } else { 0 },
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

fn check_readout(
    source: &Path,
    capture: &Path,
    w: &RailConsumerWitness,
    vocab: usize,
) -> Result<()> {
    let config: serde_json::Value =
        serde_json::from_reader(File::open(source.join("config.json"))?)?;
    let cfg = config.get("text_config").unwrap_or(&config);
    ensure!(
        cfg["tie_word_embeddings"] == true
            || cfg.get("tie_word_embeddings").is_none() && config["tie_word_embeddings"] == true,
        "dark frame requires a witnessed tied word table"
    );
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
                let proj: f64 = numbers(&raw)
                    .zip(&gamma)
                    .zip(u)
                    .map(|((e, g), u)| f64::from(e) * (1. + g) * f64::from(*u))
                    .sum();
                ensure!(
                    proj == 0.,
                    "claimed exact dark column is observable at word row {i}"
                );
            }
        }
    }
    let mut before = Matrix::capture(capture, "base_guard_logits")?;
    let mut after = Matrix::capture(capture, "producer_guard_logits")?;
    ensure!(
        before.rows >= 2
            && after.rows == before.rows
            && after.cols == before.cols
            && after.cols == word.rows,
        "require matched disarmed full-vocabulary guard logits"
    );
    let mut a = vec![0; before.cols * 2];
    let mut b = vec![0; before.cols * 2];
    let mut range = (f32::INFINITY, f32::NEG_INFINITY);
    for r in 0..before.rows {
        before.row_slice(r, 0, &mut a)?;
        after.row_slice(r, 0, &mut b)?;
        for (x, y) in numbers(&a).zip(numbers(&b)) {
            ensure!(
                x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-3,
                "stock disarmed guard logit drift exceeds 1e-3"
            );
            range = (range.0.min(x), range.1.max(x));
        }
    }
    ensure!(range.1 - range.0 > 0.05, "vacuous disarmed guard output");
    Ok(())
}

pub(super) fn receiver(
    source: &Path,
    evidence_dir: &Path,
    w: &RailConsumerWitness,
    layer: usize,
    g: &Qwen35GeometryWitness,
    vocab: usize,
) -> Result<LexicalReceiver> {
    w.frame.validate(g.hidden_size())?;
    ensure!(
        layer > 0,
        "token-zero SwiGLU producer must precede DeltaNet consumer"
    );
    ensure!(
        w.source_files == source_identity(source)?,
        "rail consumer archive does not match its complete physical source"
    );
    ensure!(
        Path::new(&w.capture_file).components().count() == 1
            && matches!(
                Path::new(&w.capture_file).components().next(),
                Some(Component::Normal(_))
            ),
        "invalid consumer capture filename"
    );
    let capture = evidence_dir.join(&w.capture_file);
    ensure!(
        hash_file(&capture)? == w.capture_sha256,
        "native receiver capture digest mismatch"
    );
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
    let (_, meta) = read_safetensors_header(&capture)?;
    let metadata = meta
        .metadata()
        .as_ref()
        .context("missing physical consumer provenance")?;
    let tagged: Vec<Vec<u32>> = serde_json::from_str(
        metadata
            .get("prefixes")
            .context("capture prefix evidence missing")?,
    )?;
    ensure!(
        tagged == w.consumer_prefixes && metadata.get("consumer_layer") == Some(&layer.to_string()),
        "capture prefix/layer custody mismatch"
    );
    let inventory: BTreeMap<String, String> = serde_json::from_str(
        metadata
            .get("source_files")
            .context("missing source inventory")?,
    )?;
    ensure!(
        inventory == w.source_files,
        "capture source provenance mismatch"
    );
    check_producer(source, w, g)?;
    check_readout(source, &capture, w, vocab)?;
    let gamma_names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.{layer}.input_layernorm.weight"));
    let (_, gamma) = read_checkpoint_tensor_f64(source, &gamma_names)?;
    let rail = w
        .frame
        .rail_reader(&gamma.into_iter().map(|x| x as f32).collect::<Vec<_>>())?;
    LexicalReceiver::from_consumer_capture(&capture, "consumer", vocab, tagged.len(), rail)
        .map_err(Into::into)
}
