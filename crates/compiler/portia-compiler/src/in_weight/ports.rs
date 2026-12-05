//! Bind a lexical register directly to a private first-layer head. All
//! effective rows are checked at their stock BF16 input-RMSNorm boundary.
use super::{invalid, RegisterControls};
use super::InWeightError;
use half::bf16;
use safetensors::Dtype;
use safetensors_surgeon::{
    read_checkpoint_tensor_f64, resolve_checkpoint_tensor_shard, Qwen35GeometryWitness,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

pub struct LexicalReceiver {
    file: PathBuf,
    start: u64,
    rows: usize,
    hidden: usize,
    effective_vocab: usize,
    input: ReceiverInput,
}

enum ReceiverInput {
    Embedding { epsilon: f32, gains: Vec<f32> },
    PostNorm { rail_reader: Vec<f32> },
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn rounded(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

impl LexicalReceiver {
    pub fn open(
        source: &Path,
        g: &Qwen35GeometryWitness,
        effective_vocab: usize,
    ) -> Result<Self, InWeightError> {
        let candidates = [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed_tokens.weight",
        ];
        let (file, name, base, info) = resolve_checkpoint_tensor_shard(source, &candidates)?;
        if info.dtype != Dtype::BF16
            || info.shape.len() != 2
            || info.shape[1] != g.hidden_size()
            || effective_vocab == 0
            || effective_vocab > info.shape[0]
        {
            return Err(invalid("native lexical receiver requires a BF16 checkpoint embedding spanning the effective vocabulary"));
        }
        let prefix = name.trim_end_matches("embed_tokens.weight");
        let (shape, gamma) = read_checkpoint_tensor_f64(
            source,
            &[format!("{prefix}layers.0.input_layernorm.weight")],
        )?;
        if shape != [g.hidden_size()]
            || gamma
                .iter()
                .any(|w| !w.is_finite() || (1. + w).abs() < 1e-6)
        {
            return Err(invalid(
                "invalid Qwen input RMSNorm gain at the lexical receiver",
            ));
        }
        let start = base
            .checked_add(info.data_offsets.0 as u64)
            .ok_or_else(|| invalid("embedding offset overflow"))?;
        Ok(Self {
            file,
            start,
            rows: effective_vocab,
            hidden: g.hidden_size(),
            effective_vocab,
            input: ReceiverInput::Embedding {
                epsilon: g.rms_norm_eps(),
                gains: gamma.iter().map(|w| (1. + w) as f32).collect(),
            },
        })
    }

    /// Read the verified stock consumer after the complete upstream producer. Each
    /// prefix block has exactly one BF16 row for each effective tokenizer ID.
    pub fn from_consumer_capture(
        path: &Path,
        tensor: &str,
        effective_vocab: usize,
        prefix_count: usize,
        rail_reader: Vec<f32>,
    ) -> Result<Self, InWeightError> {
        let (base, header) = safetensors_surgeon::read_safetensors_header(path)?;
        let info = header
            .info(tensor)
            .ok_or_else(|| invalid("missing transported receiver in capture"))?;
        let hidden = rail_reader.len();
        if prefix_count < 2
            || effective_vocab == 0
            || hidden == 0
            || info.dtype != Dtype::BF16
            || info.shape != [prefix_count, effective_vocab, hidden]
        {
            return Err(invalid(
                "transported receiver requires cold and warm full-effective-vocabulary BF16 rows",
            ));
        }
        let start = base
            .checked_add(info.data_offsets.0 as u64)
            .ok_or_else(|| invalid("capture offset overflow"))?;
        Ok(Self {
            file: path.to_owned(),
            start,
            rows: effective_vocab
                .checked_mul(prefix_count)
                .ok_or_else(|| invalid("capture row overflow"))?,
            effective_vocab,
            hidden,
            input: ReceiverInput::PostNorm { rail_reader },
        })
    }

    fn visit(
        &self,
        mut f: impl FnMut(u32, &[f32]) -> Result<(), InWeightError>,
    ) -> Result<(), InWeightError> {
        let io = |source| InWeightError::Io {
            path: self.file.clone(),
            source,
        };
        let mut stream = BufReader::with_capacity(256 * 1024, File::open(&self.file).map_err(io)?);
        stream.seek(SeekFrom::Start(self.start)).map_err(io)?;
        let mut bytes = vec![0; 2 * self.hidden];
        let mut row = vec![0.; self.hidden];
        for id in 0..self.rows {
            stream.read_exact(&mut bytes).map_err(io)?;
            for (x, cell) in row.iter_mut().zip(bytes.chunks_exact(2)) {
                *x = bf16::from_le_bytes([cell[0], cell[1]]).to_f32();
            }
            if let ReceiverInput::Embedding { epsilon, gains } = &self.input {
                let rms = (dot(&row, &row) / self.hidden as f32 + epsilon).sqrt();
                for (x, g) in row.iter_mut().zip(gains) {
                    *x = rounded(*x / rms * g);
                }
            }
            if row.iter().any(|w| !w.is_finite()) {
                return Err(invalid("non-finite native lexical row"));
            }
            f(
                u32::try_from(id % self.effective_vocab)
                    .map_err(|_| invalid("native lexical row index overflow"))?,
                &row,
            )?;
        }
        Ok(())
    }

    /// Normalize the measured physical phase signal once, then test the
    /// rounded reader independently on every cold/warm effective-token row.
    pub fn verify_transported_presence(&self) -> Result<(), InWeightError> {
        self.normalized_transported_reader().map(drop)
    }

    /// Rounded reader with positive, unit-mean response on the registered stock grid.
    pub fn normalized_transported_reader(&self) -> Result<Vec<f32>, InWeightError> {
        let ReceiverInput::PostNorm { rail_reader } = &self.input else {
            return Err(invalid(
                "phase presence requires the measured post-norm hook",
            ));
        };
        let mut total = 0f64;
        self.visit(|_, row| {
            total += f64::from(dot(rail_reader, row));
            Ok(())
        })?;
        let mean = (total / self.rows as f64) as f32;
        if !mean.is_finite() || mean < 1e-8 {
            return Err(invalid("no measured positive phase rail"));
        }
        let installed: Vec<f32> = rail_reader.iter().map(|x| rounded(x / mean)).collect();
        self.verify_positive_rail(&installed)?;
        Ok(installed)
    }

    /// Independently check a deployed positive BF16 reference across every
    /// effective token and every witnessed prefix at its true consumer.
    pub fn verify_positive_rail(&self, rail: &[f32]) -> Result<(), InWeightError> {
        if rail.len() != self.hidden {
            return Err(invalid("wrong positive rail width"));
        }
        self.visit(|_, x| {
            if !(0.25..=4.).contains(&rounded(dot(rail, x))) {
                return Err(invalid("fitted rail fails on observed effective token"));
            }
            Ok(())
        })
    }

    pub fn cards(
        &self,
        commands: &[LexicalCommands],
    ) -> Result<Vec<RegisterControls>, InWeightError> {
        let triggers: BTreeSet<_> = commands
            .iter()
            .flat_map(|c| c.write_ids().chain(c.read.iter().copied()))
            .collect();
        if triggers.iter().any(|&x| x as usize >= self.effective_vocab) {
            return Err(invalid("lexical command outside effective vocabulary"));
        }
        let mut mean = vec![0f64; self.hidden];
        let mut observed = BTreeMap::new();
        let mut asserted = BTreeMap::<u32, Vec<Vec<f32>>>::new();
        self.visit(|id, row| {
            for (s, &x) in mean.iter_mut().zip(row) {
                *s += f64::from(x);
            }
            if triggers.contains(&id) {
                observed.entry(id).or_insert_with(|| row.to_vec());
                asserted.entry(id).or_default().push(row.to_vec());
            }
            Ok(())
        })?;
        let mean: Vec<f32> = mean
            .into_iter()
            .map(|x| (x / self.rows as f64) as f32)
            .collect();
        let reference = match &self.input {
            ReceiverInput::Embedding { .. } => &mean,
            ReceiverInput::PostNorm { rail_reader } => rail_reader,
        };
        let norm = dot(reference, &mean);
        if norm < 1e-8 || !norm.is_finite() {
            return Err(invalid("no positive homogeneous rail at consumer"));
        }
        let rail: Vec<_> = reference.iter().map(|x| rounded(x / norm)).collect();
        let mut candidates: Vec<_> = commands
            .iter()
            .map(|c| {
                let writes = c.write_ids().collect::<BTreeSet<_>>();
                Ok((
                    Cap::new(writes, &observed, &rail)?,
                    Cap::new(c.read.clone(), &observed, &rail)?,
                ))
            })
            .collect::<Result<_, InWeightError>>()?;
        self.visit(|id, row| {
            let r = dot(&rail, row);
            if !(0.25..=4.).contains(&r) {
                return Err(invalid(
                    "homogeneous positive rail fails at an effective token",
                ));
            }
            for (w, q) in &mut candidates {
                w.observe(id, row, r);
                q.observe(id, row, r);
            }
            Ok(())
        })?;
        let mut result = Vec::with_capacity(commands.len());
        for ((write, read), cmd) in candidates.into_iter().zip(commands) {
            let signed: Vec<_> = cmd
                .write_ids()
                .flat_map(|id| {
                    let sign = if cmd.latch.contains(&id) { 1. } else { -1. };
                    asserted[&id].iter().map(move |v| (v.as_slice(), sign))
                })
                .collect();
            result.push(RegisterControls {
                write: write.finish(&rail, self)?,
                read: read.finish(&rail, self)?,
                rail: rail.clone(),
                latch: interpolate(&signed)?,
            });
        }
        // Verify the *quantized* projection of every active and dormant control at its physical source.
        self.visit(|id, row| {
            for (card, cmd) in result.iter().zip(commands) {
                let w = cmd.latch.contains(&id) || cmd.clear.contains(&id);
                let q = cmd.read.contains(&id);
                card.verify_deployed_read_gate(row, q)?;
                let score = |v: &[f32]| rounded(dot(v, row));
                if score(&card.write) * (if w { 1. } else { -1. }) < 1.
                    || score(&card.read) * (if q { 1. } else { -1. }) < 1.
                    || (w
                        && (score(&card.latch) - (if cmd.latch.contains(&id) { 1. } else { -1. }))
                            .abs()
                            > 0.05)
                {
                    return Err(InWeightError::InvalidConfig(format!(
                        "quantized consumer token {id} fails read {}, write {} or state {} margin",
                        score(&card.read),
                        score(&card.write),
                        score(&card.latch)
                    )));
                }
            }
            Ok(())
        })?;
        Ok(result)
    }
}

pub struct LexicalCommands {
    pub latch: BTreeSet<u32>,
    pub clear: BTreeSet<u32>,
    pub read: BTreeSet<u32>,
}

impl LexicalCommands {
    fn write_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.latch.union(&self.clear).copied()
    }
}

struct Cap {
    active: BTreeSet<u32>,
    normal: Vec<f32>,
    active_min: f32,
    background_max: f32,
}

impl Cap {
    fn new(
        ids: BTreeSet<u32>,
        rows: &BTreeMap<u32, Vec<f32>>,
        rail: &[f32],
    ) -> Result<Self, InWeightError> {
        // Remove common-mode energy before constructing the spherical cap. This
        // keeps the exhaustive negative margin independent of the reference rail.
        let r2 = dot(rail, rail);
        let centered: Vec<Vec<_>> = ids
            .iter()
            .map(|id| {
                let row = &rows[id];
                let a = dot(row, rail) / r2;
                row.iter().zip(rail).map(|(x, r)| x - a * r).collect()
            })
            .collect();
        let target: Vec<_> = centered
            .iter()
            .zip(&ids)
            .map(|(c, id)| (c.as_slice(), dot(&rows[id], rail)))
            .collect();
        Ok(Self {
            normal: interpolate(&target)?,
            active: ids,
            active_min: f32::INFINITY,
            background_max: f32::NEG_INFINITY,
        })
    }
    fn observe(&mut self, id: u32, row: &[f32], r: f32) {
        let hit = dot(&self.normal, row) / r;
        if self.active.contains(&id) {
            self.active_min = self.active_min.min(hit);
        } else {
            self.background_max = self.background_max.max(hit);
        }
    }
    fn finish(&self, rail: &[f32], receiver: &LexicalReceiver) -> Result<Vec<f32>, InWeightError> {
        let gap = self.active_min - self.background_max;
        if !gap.is_finite() {
            return Err(invalid("lexical cap needs positive and negative support"));
        }
        if gap < 0.04 {
            // A union of several command rows can need a different hyperplane
            // than their centroid. Project onto the actual linear inequalities.
            // Keep only one candidate vector regardless of vocabulary size.
            let rr = dot(rail, rail);
            let mut normal = self.normal.clone();
            let mut intercept = -self.active_min;
            for _ in 0..128 {
                let mut changes = 0;
                receiver.visit(|id, row| {
                    let r = dot(rail, row);
                    let sign = if self.active.contains(&id) { 1. } else { -1. };
                    // Project in centered coordinates with a separately scaled affine
                    // intercept; a strong checkpoint mean otherwise hides the controls.
                    let norm2 = (dot(row, row) / (r * r) - 1. / rr).max(0.) + 1.;
                    let response = dot(&normal, row) / r - dot(&normal, rail) / rr + intercept;
                    let slack = 2. / r - sign * response;
                    if slack > 0.01 {
                        let step = sign * (slack + 0.1) / norm2;
                        for ((w, x), u) in normal.iter_mut().zip(row).zip(rail) {
                            *w += step * (x / r - u / rr);
                        }
                        intercept += step;
                        changes += 1;
                    }
                    Ok(())
                })?;
                if changes == 0 {
                    let bias = intercept - dot(&normal, rail) / rr;
                    return Ok(normal
                        .iter()
                        .zip(rail)
                        .map(|(x, r)| rounded(x + bias * r))
                        .collect());
                }
            }
            return Err(invalid(
                "no separated lexical detector across effective rows",
            ));
        }
        let midpoint = (self.active_min + self.background_max) * 0.5;
        Ok(self
            .normal
            .iter()
            .zip(rail)
            .map(|(n, r)| rounded(8.5 / gap * (n - midpoint * r)))
            .collect())
    }
}

/// Modified Gram-Schmidt fits the small group of asserted lexical rows. It
/// holds O(commands * hidden), regardless of the checkpoint word-table size.
fn interpolate(points: &[(&[f32], f32)]) -> Result<Vec<f32>, InWeightError> {
    let h = points
        .first()
        .ok_or_else(|| invalid("empty lexical command set"))?
        .0
        .len();
    let mut answer = vec![0.; h];
    let mut basis: Vec<Vec<f32>> = Vec::new();
    for &(x, y) in points {
        let mut u = x.to_vec();
        for b in &basis {
            let p = dot(&u, b);
            for (a, s) in u.iter_mut().zip(b) {
                *a -= p * s;
            }
        }
        let un = dot(&u, &u).sqrt();
        if un < 1e-5 && (y - dot(x, &answer)).abs() < 1e-4 {
            continue;
        }
        if !un.is_finite() || un < 1e-5 {
            return Err(invalid("dependent lexical command inputs"));
        }
        for e in &mut u {
            *e /= un;
        }
        let gain = (y - dot(x, &answer)) / dot(x, &u);
        for (a, v) in answer.iter_mut().zip(&u) {
            *a += gain * v;
        }
        basis.push(u);
    }
    Ok(answer.into_iter().map(rounded).collect())
}
