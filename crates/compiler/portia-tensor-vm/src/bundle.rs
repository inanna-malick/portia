//! `TensorVmBundle` Compiler, `.safetensors` Serializer, & Verified Loader (`tensor_vm::bundle`).

use crate::{
    alu::{
        CompiledAluTables, FRAC_LIMBS, MAX_EMIT_TOKENS, NUM_LIMBS, STACK_DEPTH, STACK_WIDTH,
    },
    automaton::{
        compile_mealy_automaton, CompiledMealyTables, BASE_LAYOUT_COUNTERS, NUM_AUX_COUNTERS,
        NUM_IFEVAL_EMIT_ROWS, NUM_IFEVAL_TOK_COLS, NUM_LAYOUT_COUNTERS, NUM_STRUCT_COUNTERS,
    },
    lexer::{
        attach_mealy_classes_to_lexer, compile_bpe_chunk_lexer, parse_hf_tokenizer_json_entries,
        CompiledLexerTables, DigitEmitTables, VocabTokenEntry, EMIT_ROW_WIDTH, MICRO_SLOTS,
        NUM_BOOL_KW_STATES, NUM_LEX_ATTRS, NUM_SYMBOL_EMIT_ROWS,
    },
    TensorVmConfig, TensorVmError, TensorVmManifest, VmMode,
};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub const TENSOR_VM_SCHEMA_VERSION: &str = "portia-tensor-vm-v1";
pub const MANIFEST_FILENAME: &str = "manifest.json";
pub const TABLES_SAFETENSORS_FILENAME: &str = "tables.safetensors";

/// Self-contained compiled Tensor-Register VM artifact (`manifest.json` + `tables.safetensors`).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorVmBundle {
    pub manifest: TensorVmManifest,
    pub lexer: CompiledLexerTables,
    pub alu: CompiledAluTables,
    pub mealy: CompiledMealyTables,
    pub safetensors_bytes: Vec<u8>,
}

fn i32_slice_as_le_bytes(data: &[i32]) -> Cow<'_, [u8]> {
    // safetensors writes little-endian values. On native little-endian hosts
    // the serialized view can borrow the compiled table through publication.
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(data))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(data.iter().flat_map(|n| n.to_le_bytes()).collect())
    }
}

fn i32_slice_as_i16_le_bytes(data: &[i32], name: &str) -> Result<Vec<u8>, TensorVmError> {
    let mut bytes = vec![0u8; data.len() * 2];
    for (dst, &v) in bytes.chunks_exact_mut(2).zip(data) {
        let sv = i16::try_from(v).map_err(|_| TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("entry {v} exceeds i16 range"),
        })?;
        dst.copy_from_slice(&sv.to_le_bytes());
    }
    Ok(bytes)
}

fn read_i16_or_i32_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<i32>, TensorVmError> {
    let view = st
        .tensor(name)
        .map_err(|e| TensorVmError::Safetensors {
            context: format!("missing tensor {name:?}"),
            detail: e.to_string(),
        })?;
    if view.shape() != expected_shape {
        return Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected shape {expected_shape:?}, found {:?}", view.shape()),
        });
    }
    let raw = view.data();
    if view.dtype() == Dtype::I16 {
        Ok(raw
            .chunks_exact(2)
            .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])))
            .collect())
    } else if view.dtype() == Dtype::I32 {
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    } else {
        Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected Dtype::I16 or Dtype::I32, found {:?}", view.dtype()),
        })
    }
}

fn read_i32_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<i32>, TensorVmError> {
    let view = st
        .tensor(name)
        .map_err(|e| TensorVmError::Safetensors {
            context: format!("missing tensor {name:?}"),
            detail: e.to_string(),
        })?;
    if view.dtype() != Dtype::I32 {
        return Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected Dtype::I32, found {:?}", view.dtype()),
        });
    }
    if view.shape() != expected_shape {
        return Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected shape {expected_shape:?}, found {:?}", view.shape()),
        });
    }
    let raw = view.data();
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_u8_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>, TensorVmError> {
    let view = st
        .tensor(name)
        .map_err(|e| TensorVmError::Safetensors {
            context: format!("missing tensor {name:?}"),
            detail: e.to_string(),
        })?;
    if view.dtype() != Dtype::U8 {
        return Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected Dtype::U8, found {:?}", view.dtype()),
        });
    }
    if view.shape() != expected_shape {
        return Err(TensorVmError::BundleIntegrity {
            tensor: name.to_string(),
            detail: format!("expected shape {expected_shape:?}, found {:?}", view.shape()),
        });
    }
    Ok(view.data().to_vec())
}

fn serialize_bundle_safetensors(
    lexer: &CompiledLexerTables,
    alu: &CompiledAluTables,
    mealy: &CompiledMealyTables,
) -> Result<(Vec<u8>, usize), TensorVmError> {
    let k_eff = mealy.num_keywords.max(1);
    let named_specs = vec![
        (
            "lexer_table",
            vec![lexer.vocab_size, NUM_LEX_ATTRS],
            i32_slice_as_le_bytes(&lexer.lexer_table),
        ),
        (
            "bool_kw_trans",
            vec![NUM_BOOL_KW_STATES, lexer.num_bool_chunk_classes],
            i32_slice_as_le_bytes(&lexer.bool_kw_trans),
        ),
        (
            "emit_head_nospace",
            vec![1000, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&lexer.digit_emit.head_nospace),
        ),
        (
            "emit_head_space",
            vec![1000, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&lexer.digit_emit.head_space),
        ),
        (
            "emit_full3",
            vec![1000, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&lexer.digit_emit.full3),
        ),
        (
            "emit_frac_tail",
            vec![1000, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&lexer.digit_emit.frac_tail),
        ),
        (
            "emit_symbols",
            vec![NUM_SYMBOL_EMIT_ROWS, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&lexer.digit_emit.symbols),
        ),
        (
            "alu_div_mod_3000",
            vec![3000, 2],
            i32_slice_as_le_bytes(&alu.div_mod_3000),
        ),
        (
            "alu_limb_digits_3",
            vec![1000, 3],
            i32_slice_as_le_bytes(&alu.limb_digits_3),
        ),
        (
            "alu_pow10",
            vec![5],
            i32_slice_as_le_bytes(&alu.pow10_table),
        ),
        (
            "alu_frac_scale",
            vec![7],
            i32_slice_as_le_bytes(&alu.frac_scale_table),
        ),
        (
            "alu_op_prec",
            vec![9],
            i32_slice_as_le_bytes(&alu.op_prec),
        ),
        (
            "alu_uop_fsm",
            vec![112, 38, 9],
            i32_slice_as_le_bytes(&alu.uop_fsm),
        ),
        (
            "layout_next_state",
            vec![mealy.num_layout_states, mealy.num_layout_classes],
            i32_slice_as_le_bytes(&mealy.layout_next_state),
        ),
        (
            "layout_deltas",
            vec![
                mealy.num_layout_states,
                mealy.num_layout_classes,
                BASE_LAYOUT_COUNTERS,
            ],
            i32_slice_as_le_bytes(&mealy.layout_deltas),
        ),
        (
            "layout_stop_sentence_bonus",
            vec![mealy.num_layout_states],
            i32_slice_as_le_bytes(&mealy.layout_stop_sentence_bonus),
        ),
        (
            "layout_state_flags",
            vec![mealy.num_layout_states],
            i32_slice_as_le_bytes(&mealy.layout_state_flags),
        ),
        (
            "kw_next_state",
            vec![mealy.num_kw_states, mealy.num_kw_classes],
            i32_slice_as_le_bytes(&mealy.kw_next_state),
        ),
        (
            "kw_deltas",
            vec![mealy.num_kw_states, mealy.num_kw_classes, k_eff],
            i32_slice_as_le_bytes(&mealy.kw_deltas),
        ),
        (
            "struct_next_state",
            vec![mealy.num_struct_states, mealy.num_struct_classes],
            i32_slice_as_le_bytes(&mealy.struct_next_state),
        ),
        (
            "struct_deltas",
            vec![
                mealy.num_struct_states,
                mealy.num_struct_classes,
                NUM_STRUCT_COUNTERS,
            ],
            i32_slice_as_le_bytes(&mealy.struct_deltas),
        ),
        (
            "struct_state_flags",
            vec![mealy.num_struct_states],
            i32_slice_as_le_bytes(&mealy.struct_state_flags),
        ),
        (
            "aux_next_state",
            vec![mealy.num_aux_states, mealy.num_aux_classes],
            i32_slice_as_le_bytes(&mealy.aux_next_state),
        ),
        (
            "aux_deltas",
            vec![
                mealy.num_aux_states,
                mealy.num_aux_classes,
                NUM_AUX_COUNTERS,
            ],
            i32_slice_as_le_bytes(&mealy.aux_deltas),
        ),
        (
            "aux_stop_bonuses",
            vec![mealy.num_aux_states, 4],
            i32_slice_as_le_bytes(&mealy.aux_stop_bonuses),
        ),
        (
            "json_next_state",
            vec![mealy.num_json_states, mealy.num_json_classes],
            i32_slice_as_le_bytes(&mealy.json_next_state),
        ),
        (
            "json_valid_stop",
            vec![mealy.num_json_states],
            i32_slice_as_le_bytes(&mealy.json_valid_stop),
        ),
        (
            "turn_next_state",
            vec![mealy.num_turn_states, mealy.num_turn_classes],
            i32_slice_as_le_bytes(&mealy.turn_next_state),
        ),
        (
            "turn_events",
            vec![mealy.num_turn_states, mealy.num_turn_classes],
            i32_slice_as_le_bytes(&mealy.turn_events),
        ),
        (
            "turn_state_flags",
            vec![mealy.num_turn_states],
            i32_slice_as_le_bytes(&mealy.turn_state_flags),
        ),
        (
            "prompt_int_act",
            vec![mealy.num_prompt_int_states, mealy.num_prompt_int_classes, 5],
            i32_slice_as_le_bytes(&mealy.prompt_int_act),
        ),
        (
            "ifeval_emit_prefixes",
            vec![NUM_IFEVAL_EMIT_ROWS, EMIT_ROW_WIDTH],
            i32_slice_as_le_bytes(&mealy.ifeval_emit_prefixes),
        ),
        (
            "tok_constraint_bits",
            vec![lexer.vocab_size],
            i32_slice_as_le_bytes(&mealy.tok_constraint_bits),
        ),
        (
            "tok_ifeval_cls",
            vec![lexer.vocab_size, NUM_IFEVAL_TOK_COLS],
            i32_slice_as_le_bytes(&mealy.tok_ifeval_cls),
        ),
    ];

    let pl_next_bytes =
        i32_slice_as_i16_le_bytes(&mealy.prompt_latch_next_state, "prompt_latch_next_state")?;
    let mut hit_palette_map: HashMap<[i32; 2], i32> = HashMap::new();
    let mut hit_palette: Vec<i32> = vec![0, 0];
    hit_palette_map.insert([0, 0], 0);
    let mut hit_indices: Vec<i32> =
        Vec::with_capacity(mealy.num_prompt_latch_states * mealy.num_prompt_latch_classes);
    for pair in mealy.prompt_latch_rule_hits.chunks_exact(2) {
        let key = [pair[0], pair[1]];
        if key == [0, 0] {
            hit_indices.push(0);
            continue;
        }
        let idx = *hit_palette_map.entry(key).or_insert_with(|| {
            let id = (hit_palette.len() / 2) as i32;
            hit_palette.push(key[0]);
            hit_palette.push(key[1]);
            id
        });
        hit_indices.push(idx);
    }
    let pl_hit_idx_bytes = i32_slice_as_i16_le_bytes(&hit_indices, "prompt_latch_hit_idx")?;
    let pl_hit_pal_bytes = i32_slice_as_le_bytes(&hit_palette);
    let num_hit_pal = hit_palette.len() / 2;

    let core_vm_tables_bytes: usize = named_specs
        .iter()
        .filter(|(name, _, _)| {
            *name != "lexer_table"
                && *name != "tok_constraint_bits"
                && *name != "tok_ifeval_cls"
        })
        .map(|(_, _, buf)| buf.len())
        .sum::<usize>()
        + pl_next_bytes.len()
        + pl_hit_idx_bytes.len()
        + pl_hit_pal_bytes.len();

    fn mk_view<'a>(
        dt: Dtype,
        sh: Vec<usize>,
        b: &'a [u8],
        n: &str,
    ) -> Result<TensorView<'a>, TensorVmError> {
        TensorView::new(dt, sh, b).map_err(|e| TensorVmError::Safetensors {
            context: format!("TensorView::new({n})"),
            detail: e.to_string(),
        })
    }
    let mut views: BTreeMap<&str, TensorView<'_>> = BTreeMap::new();
    for (name, shape, buf) in &named_specs {
        views.insert(*name, mk_view(Dtype::I32, shape.clone(), buf, name)?);
    }
    let pl_shape = vec![
        mealy.num_prompt_latch_states,
        mealy.num_prompt_latch_classes,
    ];
    views.insert(
        "prompt_latch_next_state",
        mk_view(Dtype::I16, pl_shape.clone(), &pl_next_bytes, "prompt_latch_next_state")?,
    );
    views.insert(
        "prompt_latch_hit_idx",
        mk_view(Dtype::I16, pl_shape, &pl_hit_idx_bytes, "prompt_latch_hit_idx")?,
    );
    views.insert(
        "prompt_latch_hit_palette",
        mk_view(Dtype::I32, vec![num_hit_pal, 2], &pl_hit_pal_bytes, "prompt_latch_hit_palette")?,
    );
    views.insert(
        "token_letter_counts",
        mk_view(Dtype::U8, vec![26, lexer.vocab_size], &mealy.token_letter_counts, "token_letter_counts")?,
    );

    let bytes = safetensors::tensor::serialize(views, None).map_err(|e| {
        TensorVmError::Safetensors {
            context: "serialize".to_string(),
            detail: e.to_string(),
        }
    })?;
    Ok((bytes, core_vm_tables_bytes))
}

/// Compile a complete [`TensorVmBundle`] from raw [`VocabTokenEntry`] items and [`TensorVmConfig`].
pub fn compile_tensor_vm_bundle(
    entries: &[VocabTokenEntry],
    config: TensorVmConfig,
) -> Result<TensorVmBundle, TensorVmError> {
    let mut lexer = compile_bpe_chunk_lexer(entries, None)?;
    let mut is_stop_by_id = vec![false; lexer.vocab_size];
    for e in entries {
        is_stop_by_id[e.token_id as usize] = e.is_stop;
    }
    for &extra_id in &config.extra_stop_token_ids {
        if (extra_id as usize) < lexer.vocab_size {
            is_stop_by_id[extra_id as usize] = true;
        }
    }

    let mealy = compile_mealy_automaton(
        &lexer.piece_bytes_by_id,
        &lexer.is_special_by_id,
        &is_stop_by_id,
        &config.mealy,
        config.enable_ifeval_prompt_latches,
        config.mode == VmMode::Auto,
    );
    attach_mealy_classes_to_lexer(&mut lexer, &mealy)?;
    let alu = CompiledAluTables::new(config.mode);

    let (safetensors_bytes, core_vm_tables_bytes) =
        serialize_bundle_safetensors(&lexer, &alu, &mealy)?;
    let mut hasher = Sha256::new();
    hasher.update(&safetensors_bytes);
    let tables_safetensors_sha256 = format!("{:x}", hasher.finalize());

    let manifest = TensorVmManifest {
        schema_version: TENSOR_VM_SCHEMA_VERSION.to_string(),
        vocab_size: lexer.vocab_size,
        num_lex_attrs: NUM_LEX_ATTRS,
        micro_slots: MICRO_SLOTS,
        stack_depth: STACK_DEPTH,
        stack_width: STACK_WIDTH,
        num_limbs: NUM_LIMBS,
        frac_limbs: FRAC_LIMBS,
        max_emit_tokens: MAX_EMIT_TOKENS,
        emit_row_width: EMIT_ROW_WIDTH,
        num_layout_states: mealy.num_layout_states,
        num_layout_classes: mealy.num_layout_classes,
        num_layout_counters: NUM_LAYOUT_COUNTERS,
        num_kw_states: mealy.num_kw_states,
        num_kw_classes: mealy.num_kw_classes,
        num_keywords: mealy.num_keywords,
        num_struct_states: mealy.num_struct_states,
        num_struct_classes: mealy.num_struct_classes,
        num_aux_states: mealy.num_aux_states,
        num_aux_classes: mealy.num_aux_classes,
        num_ifeval_emit_rows: NUM_IFEVAL_EMIT_ROWS,
        num_json_states: mealy.num_json_states,
        num_json_classes: mealy.num_json_classes,
        json_invalid_state: mealy.json_invalid_state,
        num_turn_states: mealy.num_turn_states,
        num_turn_classes: mealy.num_turn_classes,
        turn_asst_after_imstart_state: mealy.turn_asst_after_imstart_state,
        turn_asst_locked_state: mealy.turn_asst_locked_state,
        num_prompt_int_states: mealy.num_prompt_int_states,
        num_prompt_int_classes: mealy.num_prompt_int_classes,
        num_prompt_latch_states: mealy.num_prompt_latch_states,
        num_prompt_latch_classes: mealy.num_prompt_latch_classes,
        num_prompt_latch_rules: mealy.num_prompt_latch_rules,
        config,
        tables_safetensors_sha256,
        core_vm_tables_bytes,
        total_safetensors_bytes: safetensors_bytes.len(),
    };

    Ok(TensorVmBundle {
        manifest,
        lexer,
        alu,
        mealy,
        safetensors_bytes,
    })
}

/// Compile a [`TensorVmBundle`] directly from a HuggingFace `tokenizer.json` file.
pub fn compile_tensor_vm_from_tokenizer_json(
    tokenizer_json_path: &Path,
    config: TensorVmConfig,
) -> Result<TensorVmBundle, TensorVmError> {
    let entries =
        parse_hf_tokenizer_json_entries(tokenizer_json_path, &config.extra_stop_token_ids)?;
    compile_tensor_vm_bundle(&entries, config)
}

impl TensorVmBundle {
    /// Write `manifest.json` and `tables.safetensors` into `out_dir`.
    pub fn save_to_dir(&self, out_dir: &Path) -> Result<(), TensorVmError> {
        std::fs::create_dir_all(out_dir).map_err(|source| TensorVmError::Io {
            path: out_dir.to_path_buf(),
            source,
        })?;
        let st_path = out_dir.join(TABLES_SAFETENSORS_FILENAME);
        std::fs::write(&st_path, &self.safetensors_bytes).map_err(|source| TensorVmError::Io {
            path: st_path,
            source,
        })?;
        let manifest_bytes =
            serde_json::to_vec_pretty(&self.manifest).map_err(|source| TensorVmError::Json {
                context: "TensorVmManifest::save_to_dir".to_string(),
                source,
            })?;
        let mf_path = out_dir.join(MANIFEST_FILENAME);
        std::fs::write(&mf_path, manifest_bytes).map_err(|source| TensorVmError::Io {
            path: mf_path,
            source,
        })?;
        Ok(())
    }

    /// Load and SHA-256-verify a [`TensorVmBundle`] from disk (`manifest.json` + `tables.safetensors`).
    pub fn load_from_dir(dir: &Path) -> Result<Self, TensorVmError> {
        let mf_path = dir.join(MANIFEST_FILENAME);
        let mf_raw = std::fs::read_to_string(&mf_path).map_err(|source| TensorVmError::Io {
            path: mf_path.clone(),
            source,
        })?;
        let manifest: TensorVmManifest =
            serde_json::from_str(&mf_raw).map_err(|source| TensorVmError::Json {
                context: mf_path.display().to_string(),
                source,
            })?;
        if manifest.schema_version != TENSOR_VM_SCHEMA_VERSION {
            return Err(TensorVmError::BundleIntegrity {
                tensor: "manifest.schema_version".to_string(),
                detail: format!(
                    "expected {TENSOR_VM_SCHEMA_VERSION:?}, got {:?}",
                    manifest.schema_version
                ),
            });
        }

        let st_path = dir.join(TABLES_SAFETENSORS_FILENAME);
        let safetensors_bytes = std::fs::read(&st_path).map_err(|source| TensorVmError::Io {
            path: st_path.clone(),
            source,
        })?;
        let mut hasher = Sha256::new();
        hasher.update(&safetensors_bytes);
        let actual_sha = format!("{:x}", hasher.finalize());
        if actual_sha != manifest.tables_safetensors_sha256 {
            return Err(TensorVmError::BundleIntegrity {
                tensor: TABLES_SAFETENSORS_FILENAME.to_string(),
                detail: format!(
                    "SHA-256 mismatch: expected {}, got {actual_sha}",
                    manifest.tables_safetensors_sha256
                ),
            });
        }

        let st = SafeTensors::deserialize(&safetensors_bytes).map_err(|e| {
            TensorVmError::Safetensors {
                context: st_path.display().to_string(),
                detail: e.to_string(),
            }
        })?;

        let v = manifest.vocab_size;
        let lexer_table = read_i32_tensor(&st, "lexer_table", &[v, NUM_LEX_ATTRS])?;
        let bool_view = st
            .tensor("bool_kw_trans")
            .map_err(|e| TensorVmError::Safetensors {
                context: "bool_kw_trans".to_string(),
                detail: e.to_string(),
            })?;
        let num_bool_cls = bool_view.shape().get(1).copied().unwrap_or(0);
        let bool_kw_trans =
            read_i32_tensor(&st, "bool_kw_trans", &[NUM_BOOL_KW_STATES, num_bool_cls])?;

        let digit_emit = DigitEmitTables {
            head_nospace: read_i32_tensor(&st, "emit_head_nospace", &[1000, EMIT_ROW_WIDTH])?,
            head_space: read_i32_tensor(&st, "emit_head_space", &[1000, EMIT_ROW_WIDTH])?,
            full3: read_i32_tensor(&st, "emit_full3", &[1000, EMIT_ROW_WIDTH])?,
            frac_tail: read_i32_tensor(&st, "emit_frac_tail", &[1000, EMIT_ROW_WIDTH])?,
            symbols: read_i32_tensor(
                &st,
                "emit_symbols",
                &[NUM_SYMBOL_EMIT_ROWS, EMIT_ROW_WIDTH],
            )?,
        };

        let div_mod_3000 = read_i32_tensor(&st, "alu_div_mod_3000", &[3000, 2])?;
        let limb_digits_3 = read_i32_tensor(&st, "alu_limb_digits_3", &[1000, 3])?;
        let pow10_vec = read_i32_tensor(&st, "alu_pow10", &[5])?;
        let frac_vec = read_i32_tensor(&st, "alu_frac_scale", &[7])?;
        let prec_vec = read_i32_tensor(&st, "alu_op_prec", &[9])?;
        let uop_fsm = read_i32_tensor(&st, "alu_uop_fsm", &[112, 38, 9])?;
        let alu = CompiledAluTables {
            div_mod_3000,
            limb_digits_3,
            pow10_table: pow10_vec.try_into().expect("len 5"),
            frac_scale_table: frac_vec.try_into().expect("len 7"),
            op_prec: prec_vec.try_into().expect("len 9"),
            uop_fsm,
        };

        let k_eff = manifest.num_keywords.max(1);
        let layout_next_state = read_i32_tensor(
            &st,
            "layout_next_state",
            &[manifest.num_layout_states, manifest.num_layout_classes],
        )?;
        let layout_deltas = read_i32_tensor(
            &st,
            "layout_deltas",
            &[
                manifest.num_layout_states,
                manifest.num_layout_classes,
                BASE_LAYOUT_COUNTERS,
            ],
        )?;
        let layout_stop_sentence_bonus = read_i32_tensor(
            &st,
            "layout_stop_sentence_bonus",
            &[manifest.num_layout_states],
        )?;
        let layout_state_flags =
            read_i32_tensor(&st, "layout_state_flags", &[manifest.num_layout_states])?;
        let kw_next_state = read_i32_tensor(
            &st,
            "kw_next_state",
            &[manifest.num_kw_states, manifest.num_kw_classes],
        )?;
        let kw_deltas = read_i32_tensor(
            &st,
            "kw_deltas",
            &[manifest.num_kw_states, manifest.num_kw_classes, k_eff],
        )?;
        let struct_next_state = read_i32_tensor(
            &st,
            "struct_next_state",
            &[manifest.num_struct_states, manifest.num_struct_classes],
        )?;
        let struct_deltas = read_i32_tensor(
            &st,
            "struct_deltas",
            &[
                manifest.num_struct_states,
                manifest.num_struct_classes,
                NUM_STRUCT_COUNTERS,
            ],
        )?;
        let struct_state_flags =
            read_i32_tensor(&st, "struct_state_flags", &[manifest.num_struct_states])?;
        let aux_next_state = read_i32_tensor(
            &st,
            "aux_next_state",
            &[manifest.num_aux_states, manifest.num_aux_classes],
        )?;
        let aux_deltas = read_i32_tensor(
            &st,
            "aux_deltas",
            &[
                manifest.num_aux_states,
                manifest.num_aux_classes,
                NUM_AUX_COUNTERS,
            ],
        )?;
        let aux_stop_bonuses =
            read_i32_tensor(&st, "aux_stop_bonuses", &[manifest.num_aux_states, 4])?;
        let json_next_state = read_i32_tensor(
            &st,
            "json_next_state",
            &[manifest.num_json_states, manifest.num_json_classes],
        )?;
        let json_valid_stop = read_i32_tensor(&st, "json_valid_stop", &[manifest.num_json_states])?;
        let turn_next_state = read_i32_tensor(
            &st,
            "turn_next_state",
            &[manifest.num_turn_states, manifest.num_turn_classes],
        )?;
        let turn_events = read_i32_tensor(
            &st,
            "turn_events",
            &[manifest.num_turn_states, manifest.num_turn_classes],
        )?;
        let turn_state_flags =
            read_i32_tensor(&st, "turn_state_flags", &[manifest.num_turn_states])?;
        let prompt_int_act = read_i32_tensor(
            &st,
            "prompt_int_act",
            &[
                manifest.num_prompt_int_states,
                manifest.num_prompt_int_classes,
                5,
            ],
        )?;
        let prompt_latch_next_state = read_i16_or_i32_tensor(
            &st,
            "prompt_latch_next_state",
            &[
                manifest.num_prompt_latch_states,
                manifest.num_prompt_latch_classes,
            ],
        )?;
        let hit_idx_flat = read_i16_or_i32_tensor(
            &st,
            "prompt_latch_hit_idx",
            &[
                manifest.num_prompt_latch_states,
                manifest.num_prompt_latch_classes,
            ],
        )?;
        let pal_view = st
            .tensor("prompt_latch_hit_palette")
            .map_err(|e| TensorVmError::Safetensors {
                context: "prompt_latch_hit_palette".to_string(),
                detail: e.to_string(),
            })?;
        let pal_rows = pal_view.shape().first().copied().unwrap_or(0);
        let hit_pal =
            read_i32_tensor(&st, "prompt_latch_hit_palette", &[pal_rows, 2])?;
        let mut prompt_latch_rule_hits = Vec::with_capacity(hit_idx_flat.len() * 2);
        for &pidx in &hit_idx_flat {
            let u = pidx as usize;
            if pidx < 0 || u >= pal_rows {
                return Err(TensorVmError::BundleIntegrity {
                    tensor: "prompt_latch_hit_idx".to_string(),
                    detail: format!("palette index {pidx} out of range 0..{pal_rows}"),
                });
            }
            prompt_latch_rule_hits.push(hit_pal[u * 2]);
            prompt_latch_rule_hits.push(hit_pal[u * 2 + 1]);
        }
        let emit_rows = if manifest.num_ifeval_emit_rows > 0 {
            manifest.num_ifeval_emit_rows
        } else {
            NUM_IFEVAL_EMIT_ROWS
        };
        let ifeval_emit_prefixes =
            read_i32_tensor(&st, "ifeval_emit_prefixes", &[emit_rows, EMIT_ROW_WIDTH])?;
        let token_letter_counts = read_u8_tensor(&st, "token_letter_counts", &[26, v])?;
        let tok_constraint_bits = read_i32_tensor(&st, "tok_constraint_bits", &[v])?;
        let tok_ifeval_cls =
            read_i32_tensor(&st, "tok_ifeval_cls", &[v, NUM_IFEVAL_TOK_COLS])?;

        let mut tok_layout_class = Vec::with_capacity(v);
        let mut tok_kw_class = Vec::with_capacity(v);
        for tid in 0..v {
            let base = tid * NUM_LEX_ATTRS;
            tok_layout_class
                .push(lexer_table[base + crate::lexer::COL_LAYOUT_MEALY_CLASS]);
            tok_kw_class.push(lexer_table[base + crate::lexer::COL_KW_MEALY_CLASS]);
        }

        let mealy = CompiledMealyTables {
            num_layout_states: manifest.num_layout_states,
            num_layout_classes: manifest.num_layout_classes,
            layout_next_state,
            layout_deltas,
            layout_stop_sentence_bonus,
            layout_state_flags,
            num_kw_states: manifest.num_kw_states,
            num_kw_classes: manifest.num_kw_classes,
            num_keywords: manifest.num_keywords,
            kw_next_state,
            kw_deltas,
            num_struct_states: manifest.num_struct_states,
            num_struct_classes: manifest.num_struct_classes,
            struct_next_state,
            struct_deltas,
            struct_state_flags,
            num_aux_states: manifest.num_aux_states,
            num_aux_classes: manifest.num_aux_classes,
            aux_next_state,
            aux_deltas,
            aux_stop_bonuses,
            num_json_states: manifest.num_json_states,
            num_json_classes: manifest.num_json_classes,
            json_invalid_state: manifest.json_invalid_state,
            json_next_state,
            json_valid_stop,
            num_turn_states: manifest.num_turn_states,
            num_turn_classes: manifest.num_turn_classes,
            turn_asst_after_imstart_state: manifest.turn_asst_after_imstart_state,
            turn_asst_locked_state: manifest.turn_asst_locked_state,
            turn_next_state,
            turn_events,
            turn_state_flags,
            num_prompt_int_states: manifest.num_prompt_int_states,
            num_prompt_int_classes: manifest.num_prompt_int_classes,
            prompt_int_act,
            num_prompt_latch_states: manifest.num_prompt_latch_states,
            num_prompt_latch_classes: manifest.num_prompt_latch_classes,
            num_prompt_latch_rules: manifest.num_prompt_latch_rules,
            prompt_latch_next_state,
            prompt_latch_rule_hits,
            ifeval_emit_prefixes,
            token_letter_counts,
            tok_constraint_bits,
            tok_layout_class,
            tok_kw_class,
            tok_ifeval_cls,
        };

        let lexer = CompiledLexerTables {
            vocab_size: v,
            lexer_table,
            bool_kw_trans,
            num_bool_chunk_classes: num_bool_cls,
            digit_emit,
            piece_bytes_by_id: vec![Vec::new(); v],
            is_special_by_id: vec![false; v],
        };

        Ok(Self {
            manifest,
            lexer,
            alu,
            mealy,
            safetensors_bytes,
        })
    }
}
