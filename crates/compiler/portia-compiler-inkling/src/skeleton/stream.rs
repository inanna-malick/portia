use super::*;

pub(super) fn read_exact_span(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, InklingCompilerError> {
    let mut file =
        File::open(path).map_err(|e| skel_io_err(path, format!("opening shard: {e}")))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| skel_io_err(path, format!("seeking to {offset}: {e}")))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .map_err(|e| skel_io_err(path, format!("reading {len} bytes at {offset}: {e}")))?;
    Ok(buf)
}

fn decode_raw_floats_f32(
    raw: &[u8],
    dtype: Dtype,
    path: &Path,
    name: &str,
) -> Result<Vec<f32>, InklingCompilerError> {
    match dtype {
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_bf16",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let v = f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f16",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f32",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        Dtype::F8_E4M3 => {
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                let v = safetensors_surgeon::decode_f8_e4m3fn(b);
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::decode_f8_e4m3",
                    });
                }
                out.push(v);
            }
            Ok(out)
        }
        other => Err(skel_io_err(
            path,
            format!("unsupported dtype {other:?} on {name}"),
        )),
    }
}

pub(super) fn convert_dense_rows_to_bf16_bytes(
    raw: &[u8],
    dtype: Dtype,
    scale_raw: Option<&[u8]>,
    path: &Path,
    name: &str,
) -> Result<Vec<u8>, InklingCompilerError> {
    if dtype == Dtype::F8_E4M3 {
        if let Some(sc_bytes) = scale_raw {
            let deq = safetensors_surgeon::dequantize_mxfp8_1x32(raw, sc_bytes).map_err(|e| {
                skel_io_err(path, format!("MXFP8 vocab dequantize failed on {name}: {e}"))
            })?;
            let mut out = Vec::with_capacity(deq.len() * 2);
            for v in deq {
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "extract_inkling_skeleton::special_vocab_mxfp8",
                    });
                }
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            return Ok(out);
        }
    }
    if dtype == Dtype::BF16 {
        for ch in raw.chunks_exact(2) {
            let v = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "extract_inkling_skeleton::special_vocab_bf16",
                });
            }
        }
        return Ok(raw.to_vec());
    }
    let vals = decode_raw_floats_f32(raw, dtype, path, name)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

pub(super) fn merge_tml_raw_message_queries(
    q_info: &TensorInfo,
    q_bytes: &[u8],
    kv_info: &TensorInfo,
    kv_bytes: &[u8],
    ckpt_dir: &Path,
) -> Result<(Dtype, Vec<usize>, Vec<u8>), InklingCompilerError> {
    if q_info.shape.len() != 2 || kv_info.shape != q_info.shape {
        return Err(skel_io_err(
            ckpt_dir,
            format!(
                "middle_cycle_cross_pass_{{queries,kv_queries}} shape mismatch: {:?} vs {:?}",
                q_info.shape, kv_info.shape
            ),
        ));
    }
    let two_l = q_info.shape[0];
    let d = q_info.shape[1];
    if two_l < 2 || !two_l.is_multiple_of(2) || d == 0 {
        return Err(skel_io_err(
            ckpt_dir,
            format!(
                "invalid middle_cycle_cross_pass_queries shape {:?}: expected [2 * num_loop_layers, D]",
                q_info.shape
            ),
        ));
    }
    let num_loop = two_l / 2;

    // `Inkling2LoopMergeMessageQueries`: per loop layer i, `queries` holds `[q_i, mlp_i]`
    // and `kv_queries` holds `[k_i, v_i]`; merged row order is `[q_i, k_i, v_i, mlp_i]` -> `[num_loop, 4, D]`.
    if q_info.dtype == kv_info.dtype {
        let elem_sz = q_info.dtype.bitsize() / 8;
        let row_bytes = d * elem_sz;
        if q_bytes.len() == two_l * row_bytes && kv_bytes.len() == two_l * row_bytes {
            let mut merged = Vec::with_capacity(num_loop * 4 * row_bytes);
            for i in 0..num_loop {
                let q_row = &q_bytes[(2 * i) * row_bytes..(2 * i + 1) * row_bytes];
                let mlp_row = &q_bytes[(2 * i + 1) * row_bytes..(2 * i + 2) * row_bytes];
                let k_row = &kv_bytes[(2 * i) * row_bytes..(2 * i + 1) * row_bytes];
                let v_row = &kv_bytes[(2 * i + 1) * row_bytes..(2 * i + 2) * row_bytes];
                merged.extend_from_slice(q_row);
                merged.extend_from_slice(k_row);
                merged.extend_from_slice(v_row);
                merged.extend_from_slice(mlp_row);
            }
            return Ok((q_info.dtype, vec![num_loop, 4, d], merged));
        }
    }

    let q_f32 = decode_raw_floats_f32(
        q_bytes,
        q_info.dtype,
        ckpt_dir,
        "middle_cycle_cross_pass_queries",
    )?;
    let kv_f32 = decode_raw_floats_f32(
        kv_bytes,
        kv_info.dtype,
        ckpt_dir,
        "middle_cycle_cross_pass_kv_queries",
    )?;
    let mut merged = Vec::with_capacity(num_loop * 4 * d * 4);
    for i in 0..num_loop {
        let q_row = &q_f32[(2 * i) * d..(2 * i + 1) * d];
        let mlp_row = &q_f32[(2 * i + 1) * d..(2 * i + 2) * d];
        let k_row = &kv_f32[(2 * i) * d..(2 * i + 1) * d];
        let v_row = &kv_f32[(2 * i + 1) * d..(2 * i + 2) * d];
        for v in q_row.iter().chain(k_row).chain(v_row).chain(mlp_row) {
            merged.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((Dtype::F32, vec![num_loop, 4, d], merged))
}

pub(super) fn select_canonical_lexical_token_ids(
    checkpoint_dir: &Path,
    v_rows: usize,
    special_lo: usize,
) -> Vec<u32> {
    let lex_upper = if special_lo > 0 {
        special_lo.min(v_rows)
    } else {
        v_rows
    }
    .min(INKLING_UNPADDED_VOCAB_SIZE);
    if lex_upper == 0 {
        return Vec::new();
    }
    let mut selected = BTreeSet::new();
    let tok_path = checkpoint_dir.join("tokenizer.json");
    if tok_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&tok_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(vocab_obj) = val
                    .get("model")
                    .and_then(|m| m.get("vocab"))
                    .and_then(serde_json::Value::as_object)
                {
                    let mut seeds: Vec<&str> =
                        ExoChannel::ALL.iter().map(|c| c.semantic_tint_word()).collect();
                    seeds.extend(ExoRoleEnvelope::ALL.iter().map(|r| r.as_str()));
                    seeds.extend([
                        "{", "{\"", "```", "---\n", "+++", "import", "def", "fn", "test",
                        "pytest", "cargo", "git", "diff",
                    ]);
                    for word in seeds {
                        for cand in [
                            word.to_owned(),
                            format!("Ġ{word}"),
                            format!(" {word}"),
                            format!("_{word}"),
                        ] {
                            if let Some(id_u64) =
                                vocab_obj.get(&cand).and_then(serde_json::Value::as_u64)
                            {
                                let id = id_u64 as usize;
                                if id < lex_upper && selected.len() < MAX_SKELETON_LEXICAL_ROWS {
                                    selected.insert(id as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for tid in 0..lex_upper {
        if selected.len() >= MAX_SKELETON_LEXICAL_ROWS {
            break;
        }
        selected.insert(tid as u32);
    }
    selected.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_sparse_rows_as_bf16_bytes(
    checkpoint_dir: &Path,
    headers_by_shard: &BTreeMap<String, ParsedShardHeader>,
    owner_by_key: &BTreeMap<String, (String, TensorInfo)>,
    tensor_key: &str,
    shard_name: &str,
    info: &TensorInfo,
    d: usize,
    row_ids: &[u32],
) -> Result<Vec<u8>, InklingCompilerError> {
    let elem_sz = info.dtype.bitsize() / 8;
    let row_bytes = d * elem_sz;
    let shard_path = checkpoint_dir.join(shard_name);
    let data_base = headers_by_shard[shard_name].data_start + (info.data_offsets.0 as u64);
    let scale_key = format!("{tensor_key}_scale");
    let scale_owner = if info.dtype == Dtype::F8_E4M3 && d.is_multiple_of(32) {
        owner_by_key.get(&scale_key)
    } else {
        None
    };

    let mut raw_concat = Vec::with_capacity(row_ids.len() * row_bytes);
    let mut sc_concat = scale_owner
        .as_ref()
        .map(|_| Vec::with_capacity(row_ids.len() * (d / 32)));
    for &tid in row_ids {
        let r = tid as usize;
        let off = data_base + ((r * row_bytes) as u64);
        raw_concat.extend_from_slice(&read_exact_span(&shard_path, off, row_bytes)?);
        if let (Some((sc_shard, sc_info)), Some(sc_buf)) = (scale_owner, sc_concat.as_mut()) {
            let sc_row_bytes = d / 32;
            let sc_off = headers_by_shard[sc_shard].data_start
                + (sc_info.data_offsets.0 as u64)
                + ((r * sc_row_bytes) as u64);
            sc_buf.extend_from_slice(&read_exact_span(
                &checkpoint_dir.join(sc_shard),
                sc_off,
                sc_row_bytes,
            )?);
        }
    }
    convert_dense_rows_to_bf16_bytes(
        &raw_concat,
        info.dtype,
        sc_concat.as_deref(),
        &shard_path,
        tensor_key,
    )
}

pub(super) fn is_expert_tensor_key(raw_k: &str) -> bool {
    raw_k.contains(".mlp.experts.") || raw_k.ends_with(".mlp.experts")
}

#[derive(Debug, Clone)]
pub(super) enum PlannedSkeletonTensorSource {
    ShardSlice {
        shard_path: PathBuf,
        byte_offset: u64,
        byte_len: usize,
    },
    InMemory(Vec<u8>),
}

#[derive(Debug, Clone)]
pub(super) struct PlannedSkeletonTensor {
    pub(super) dtype: Dtype,
    pub(super) shape: Vec<usize>,
    pub(super) source: PlannedSkeletonTensorSource,
}

impl PlannedSkeletonTensor {
    #[inline]
    fn byte_len(&self) -> usize {
        match &self.source {
            PlannedSkeletonTensorSource::ShardSlice { byte_len, .. } => *byte_len,
            PlannedSkeletonTensorSource::InMemory(buf) => buf.len(),
        }
    }
}

struct AtomicSkeletonTempFile {
    tmp_path: PathBuf,
    file: Option<File>,
    persisted: bool,
}

impl AtomicSkeletonTempFile {
    fn create_for(dest: &Path) -> Result<Self, InklingCompilerError> {
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .map_err(|e| skel_io_err(parent, format!("creating parent dir: {e}")))?;
        let base_name = dest
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling_skeleton.safetensors");
        let tid = format!("{:?}", std::thread::current().id());
        let tid_clean: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
        for _ in 0..64 {
            let seq = SKELETON_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = parent.join(format!(
                ".{base_name}.tmp.{}.{tid_clean}.{seq}",
                std::process::id()
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => {
                    return Ok(Self {
                        tmp_path,
                        file: Some(file),
                        persisted: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(skel_io_err(
                        &tmp_path,
                        format!("creating temp skeleton file: {e}"),
                    ));
                }
            }
        }
        Err(skel_io_err(
            dest,
            "exhausted temporary filename attempts for atomic skeleton write",
        ))
    }

    fn take_file(&mut self) -> File {
        self.file.take().expect("temp file taken once")
    }

    fn persist(mut self, file: File, dest: &Path) -> Result<(), InklingCompilerError> {
        file.sync_all()
            .map_err(|e| skel_io_err(&self.tmp_path, format!("fsync skeleton temp file: {e}")))?;
        drop(file);
        std::fs::rename(&self.tmp_path, dest).map_err(|e| {
            skel_io_err(
                dest,
                format!("renaming {} -> {}: {e}", self.tmp_path.display(), dest.display()),
            )
        })?;
        self.persisted = true;
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Ok(dir_f) = File::open(parent) {
                let _ = dir_f.sync_all();
            }
        }
        Ok(())
    }
}

impl Drop for AtomicSkeletonTempFile {
    fn drop(&mut self) {
        let _ = self.file.take();
        if !self.persisted {
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

pub(super) fn validate_tensor_byte_len(
    dtype: Dtype,
    shape: &[usize],
    actual_bytes: usize,
    path: &Path,
    name: &str,
) -> Result<(), InklingCompilerError> {
    let elem_bytes = dtype.bitsize() / 8;
    let expected = shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| skel_io_err(path, format!("shape byte length overflow on {name}")))?;
    if expected != actual_bytes {
        return Err(skel_io_err(
            path,
            format!(
                "byte length mismatch on {name} ({dtype:?} {shape:?}): expected {expected}, got {actual_bytes}"
            ),
        ));
    }
    Ok(())
}

pub(super) fn stream_planned_skeleton_safetensors(
    planned: &BTreeMap<String, PlannedSkeletonTensor>,
    metadata: &BTreeMap<String, String>,
    output_safetensors_path: &Path,
) -> Result<(), InklingCompilerError> {
    // Sort in canonical safetensors order: descending Dtype alignment rank, then ascending key name.
    let mut ordered: Vec<(&str, &PlannedSkeletonTensor)> =
        planned.iter().map(|(k, v)| (k.as_str(), v)).collect();
    ordered.sort_by(|(lk, lt), (rk, rt)| rt.dtype.cmp(&lt.dtype).then_with(|| lk.cmp(rk)));

    // Pass 1: Build JSON header (`__metadata__` + ordered tensor descriptors) & pad to 8-byte alignment.
    let mut header_buf = Vec::with_capacity(ordered.len() * 96 + 512);
    header_buf.extend_from_slice(b"{\"__metadata\":");
    // Exact key required by safetensors format is `"__metadata__"`:
    header_buf.clear();
    header_buf.extend_from_slice(b"{\"__metadata__\":");
    serde_json::to_writer(&mut header_buf, metadata).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("serializing safetensors __metadata__: {e}"),
        )
    })?;

    let mut byte_cursor: usize = 0;
    for &(name, tensor) in &ordered {
        validate_tensor_byte_len(
            tensor.dtype,
            &tensor.shape,
            tensor.byte_len(),
            output_safetensors_path,
            name,
        )?;
        let next_cursor = byte_cursor.checked_add(tensor.byte_len()).ok_or_else(|| {
            skel_io_err(
                output_safetensors_path,
                format!("safetensors cumulative offset overflow at {name}"),
            )
        })?;
        header_buf.push(b',');
        serde_json::to_writer(&mut header_buf, name).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing tensor key {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b":{\"dtype\":");
        serde_json::to_writer(&mut header_buf, dtype_label(tensor.dtype)).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing dtype for {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b",\"shape\":");
        serde_json::to_writer(&mut header_buf, &tensor.shape).map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("serializing shape for {name}: {e}"),
            )
        })?;
        header_buf.extend_from_slice(b",\"data_offsets\":[");
        header_buf.extend_from_slice(byte_cursor.to_string().as_bytes());
        header_buf.push(b',');
        header_buf.extend_from_slice(next_cursor.to_string().as_bytes());
        header_buf.extend_from_slice(b"]}");
        byte_cursor = next_cursor;
    }
    header_buf.push(b'}');
    let pad = (8 - (header_buf.len() % 8)) % 8;
    header_buf.resize(header_buf.len() + pad, b' ');

    let mut tmp = AtomicSkeletonTempFile::create_for(output_safetensors_path)?;
    let raw_out = tmp.take_file();
    let mut writer = BufWriter::with_capacity(SKELETON_STREAM_CHUNK_BYTES, raw_out);
    writer
        .write_all(&(header_buf.len() as u64).to_le_bytes())
        .map_err(|e| {
            skel_io_err(
                output_safetensors_path,
                format!("writing safetensors header length: {e}"),
            )
        })?;
    writer.write_all(&header_buf).map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("writing safetensors JSON header: {e}"),
        )
    })?;
    drop(header_buf);

    // Pass 2: Stream each tensor slice in 256 KiB chunks (`< 4 MiB` peak RSS), sync_all(), and persist.
    let mut chunk_buf = vec![0u8; SKELETON_STREAM_CHUNK_BYTES];
    let mut cached_shard: Option<(PathBuf, File)> = None;

    for &(name, tensor) in &ordered {
        match &tensor.source {
            PlannedSkeletonTensorSource::InMemory(bytes) => {
                writer.write_all(bytes).map_err(|e| {
                    skel_io_err(
                        output_safetensors_path,
                        format!("streaming derived tensor {name}: {e}"),
                    )
                })?;
            }
            PlannedSkeletonTensorSource::ShardSlice {
                shard_path,
                byte_offset,
                byte_len,
            } => {
                let reuse_open = cached_shard
                    .as_ref()
                    .is_some_and(|(open_p, _)| open_p == shard_path);
                if !reuse_open {
                    let f = File::open(shard_path).map_err(|e| {
                        skel_io_err(shard_path, format!("opening shard for {name}: {e}"))
                    })?;
                    cached_shard = Some((shard_path.clone(), f));
                }
                let (_, shard_file) = cached_shard.as_mut().expect("cached shard open");
                shard_file
                    .seek(SeekFrom::Start(*byte_offset))
                    .map_err(|e| {
                        skel_io_err(
                            shard_path,
                            format!("seeking to {byte_offset} for {name}: {e}"),
                        )
                    })?;
                let mut remaining = *byte_len;
                while remaining > 0 {
                    let n = remaining.min(SKELETON_STREAM_CHUNK_BYTES);
                    shard_file.read_exact(&mut chunk_buf[..n]).map_err(|e| {
                        skel_io_err(
                            shard_path,
                            format!("reading {n} bytes for {name} at offset {byte_offset}: {e}"),
                        )
                    })?;
                    writer.write_all(&chunk_buf[..n]).map_err(|e| {
                        skel_io_err(
                            output_safetensors_path,
                            format!("writing {n} bytes for {name}: {e}"),
                        )
                    })?;
                    remaining -= n;
                }
            }
        }
    }

    let inner_file = writer.into_inner().map_err(|e| {
        skel_io_err(
            output_safetensors_path,
            format!("flushing skeleton BufWriter: {}", e.error()),
        )
    })?;
    tmp.persist(inner_file, output_safetensors_path)
}
