use super::{compile_bpe_chunk_lexer, CompiledLexerTables, VocabTokenEntry, STANDARD_STOP_STRINGS};

use crate::TensorVmError;
use safetensors_surgeon::{read_checkpoint_tokenizer_value, validate_effective_tokenizer};
use serde_json::Value;
use std::path::Path;

use std::collections::HashSet;

/// Build the inverse GPT-2 byte-level BPE `char -> u8` lookup table.
fn build_gpt2_unicode_to_byte_lut() -> [Option<u8>; 512] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let bu8 = b as u8;
        if !bs.contains(&bu8) {
            bs.push(bu8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut lut = [None; 512];
    for (&b, &cp) in bs.iter().zip(cs.iter()) {
        if (cp as usize) < lut.len() {
            lut[cp as usize] = Some(b);
        }
    }
    lut
}

fn decode_hf_token_piece(
    raw: &str,
    uses_byte_level: bool,
    uses_metaspace: bool,
    gpt2_lut: &[Option<u8>; 512],
) -> Vec<u8> {
    if raw.len() == 6 && raw.starts_with("<0x") && raw.ends_with('>') {
        if let Ok(byte_val) = u8::from_str_radix(&raw[3..5], 16) {
            return vec![byte_val];
        }
    }
    if uses_byte_level {
        // Printable ASCII bytes map to themselves, including after the
        // standard GPT-2 space/newline markers. Avoid decoding a Unicode
        // scalar at a time for these common complete token pieces.
        if raw.is_ascii() {
            return raw.as_bytes().to_vec();
        }
        if let Some((prefix, rest)) = raw
            .strip_prefix('Ġ')
            .map(|s| (b' ', s))
            .or_else(|| raw.strip_prefix('Ċ').map(|s| (b'\n', s)))
        {
            if rest.as_bytes().iter().all(u8::is_ascii_graphic) {
                let mut bytes = Vec::with_capacity(rest.len() + 1);
                bytes.push(prefix);
                bytes.extend_from_slice(rest.as_bytes());
                return bytes;
            }
        }
        let mut out = Vec::with_capacity(raw.len());
        let mut all_mapped = true;
        for ch in raw.chars() {
            let cp = ch as usize;
            if cp < gpt2_lut.len() {
                if let Some(b) = gpt2_lut[cp] {
                    out.push(b);
                    continue;
                }
            }
            if ch == '▁' && uses_metaspace {
                out.push(b' ');
                continue;
            }
            all_mapped = false;
            break;
        }
        if all_mapped {
            return out;
        }
    }
    if uses_metaspace && raw.contains('▁') {
        return raw.replace('▁', " ").into_bytes();
    }
    raw.as_bytes().to_vec()
}

/// Read both halves of a checkpoint tokenizer before compiling its lexical rows.
pub fn parse_hf_tokenizer_json_entries(
    path: &Path,
    extra_stop_ids: &[u32],
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    entries_from_effective(&read_checkpoint_tokenizer_value(path)?, extra_stop_ids)
}

/// Read a standalone, effective backend supplied by a live worker.
pub fn parse_hf_tokenizer_json_str(
    raw_json: &str,
    extra_stop_ids: &[u32],
    context_label: &str,
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let doc = serde_json::from_str(raw_json).map_err(|source| TensorVmError::Json {
        context: context_label.into(),
        source,
    })?;
    validate_effective_tokenizer(&doc)?;
    entries_from_effective(&doc, extra_stop_ids)
}

fn component_has_type(node: &Value, kind: &str) -> bool {
    node["type"].as_str() == Some(kind)
        || node.as_object().is_some_and(|obj| {
            obj.values()
                .filter_map(Value::as_array)
                .flatten()
                .any(|nested| component_has_type(nested, kind))
        })
}

fn entries_from_effective(
    doc: &Value,
    extra_stop_ids: &[u32],
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let vocab = &doc["model"]["vocab"];
    let invalid = || TensorVmError::InvalidVocabulary("invalid effective token binding".into());
    let components = [&doc["decoder"], &doc["pre_tokenizer"]];
    let is_component = |kind| components.iter().any(|node| component_has_type(node, kind));
    let byte_level = is_component("ByteLevel");
    // HF SentencePiece BPE models commonly implement metaspace decoding as explicit
    // Replace(ByteFallback) steps instead of a named Metaspace component.
    let metaspace = is_component("Metaspace")
        || doc["decoder"]["decoders"].as_array().is_some_and(|steps| {
            steps.iter().any(|s| {
                s["type"] == "Replace" && s["pattern"]["String"] == "▁" && s["content"] == " "
            })
        });
    let lut = build_gpt2_unicode_to_byte_lut();
    let stops: HashSet<_> = extra_stop_ids.iter().copied().collect();
    let added = doc["added_tokens"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let base_size = match vocab {
        Value::Object(map) => map.len(),
        Value::Array(rows) => rows.len(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => return Err(invalid()),
    };
    let mut slots = vec![None; base_size];
    let mut set = |id: u32, piece: &str, added: bool, special: bool| -> Result<(), TensorVmError> {
        let is_stop = stops.contains(&id)
            || (piece.starts_with('<') && STANDARD_STOP_STRINGS.contains(&piece));
        let entry = Some(VocabTokenEntry {
            token_id: id,
            piece_bytes: if added || is_stop {
                piece.as_bytes().to_vec()
            } else {
                decode_hf_token_piece(piece, byte_level, metaspace, &lut)
            },
            is_stop,
            is_special: special || is_stop,
        });
        if id as usize == slots.len() {
            slots.push(entry);
        } else {
            *slots.get_mut(id as usize).ok_or_else(invalid)? = entry;
        }
        Ok(())
    };
    match vocab {
        Value::Object(map) => {
            for (piece, id) in map {
                set(id.as_u64().ok_or_else(invalid)? as u32, piece, false, false)?;
            }
        }
        Value::Array(rows) => {
            for (id, row) in rows.iter().enumerate() {
                set(
                    id as u32,
                    row[0].as_str().ok_or_else(invalid)?,
                    false,
                    false,
                )?;
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => return Err(invalid()),
    }
    for token in added {
        set(
            token["id"].as_u64().ok_or_else(invalid)? as u32,
            token["content"].as_str().ok_or_else(invalid)?,
            true,
            token["special"].as_bool().unwrap_or(false),
        )?;
    }
    slots
        .into_iter()
        .map(|entry| entry.ok_or_else(invalid))
        .collect()
}
/// Compile [`CompiledLexerTables`] directly from a HuggingFace `tokenizer.json` file.
pub fn compile_bpe_chunk_lexer_from_tokenizer_json(
    tokenizer_json_path: &Path,
    extra_stop_ids: &[u32],
) -> Result<CompiledLexerTables, TensorVmError> {
    let entries = parse_hf_tokenizer_json_entries(tokenizer_json_path, extra_stop_ids)?;
    compile_bpe_chunk_lexer(&entries, None)
}

fn push_unique_tokens(
    entries: &mut Vec<VocabTokenEntry>,
    seen: &mut HashSet<Vec<u8>>,
    pieces: impl IntoIterator<Item = String>,
) {
    for p in pieces {
        let b = p.into_bytes();
        if seen.insert(b.clone()) {
            let tid = entries.len() as u32;
            entries.push(VocabTokenEntry {
                token_id: tid,
                piece_bytes: b,
                is_special: false,
                is_stop: false,
            });
        }
    }
}

fn base_ascii_and_stop_entries() -> (Vec<VocabTokenEntry>, HashSet<Vec<u8>>) {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    // Single-byte printable ASCII + newline + tab so any arbitrary text encodes cleanly.
    for b in [b'\n', b'\r', b'\t'].into_iter().chain(0x20u8..=0x7Eu8) {
        seen.insert(vec![b]);
        entries.push(VocabTokenEntry {
            token_id: entries.len() as u32,
            piece_bytes: vec![b],
            is_special: false,
            is_stop: false,
        });
    }
    for stop in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] {
        entries.push(VocabTokenEntry {
            token_id: entries.len() as u32,
            piece_bytes: stop.as_bytes().to_vec(),
            is_special: true,
            is_stop: true,
        });
    }
    (entries, seen)
}

/// Synthetic Tokenizer 1 (`Qwen3`-style): strictly single-digit `"0".."9"` (zero multi-digit or
/// space-digit merges), merged space-prefixed words/operators (`" +"`, `" -"`, `" *"`, `" ="`,
/// `"(("`, `"))"`, `"\n\n"`, `"***"`, `" True"`, `" False"`, `" and"`, `" or"`, `" not"`).
#[must_use]
pub fn build_qwen_single_digit_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let merges = [
        " +", " -", " *", " /", " //", "//", " %", " =", " (", " )", "((", "))", "([", "])", "{}",
        "\n\n", "***", "\n- ", "\n* ", ", ", ". ", "P.S.", " True", "True", " False", "False",
        " and", "and", " or", "or", " not", "not", " valid", "valid", " invalid", "invalid",
        " Step", "Step", " Item", "Item", " Total", "Total", " quantum", " straw", "berry",
    ];
    push_unique_tokens(
        &mut entries,
        &mut seen,
        merges.into_iter().map(str::to_string),
    );
    entries
}

/// Synthetic Tokenizer 2 (`Falcon3`-style): space-glued single digits (`" 0".." 9"`), space-glued
/// operators (`" + "`, `"= "`, `" ="`), and split/glued word subwords (`" Tr"`, `"ue"`, `" Fa"`, `"lse"`).
#[must_use]
pub fn build_falcon_space_glued_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let mut merges: Vec<String> = (0..=9).map(|d| format!(" {d}")).collect();
    merges.extend(
        [
            " +", "+ ", " -", "- ", " *", "* ", " /", "/ ", " //", " %", "% ", " =", "= ", " (",
            " )", ", ", ". ", ".50", ".00", ",000", "/car", "ft", "\n\n", "***", "P.", "S.", " Tr",
            "Tr", "ue", " Fa", "Fa", "lse", " an", " not", " or", " valid", " invalid", " Item",
            " Step", " Total:", " st", "raw", "ber", "ry",
        ]
        .into_iter()
        .map(str::to_string),
    );
    push_unique_tokens(&mut entries, &mut seen, merges);
    entries
}

/// Synthetic Tokenizer 3 (`Phi-4` / `SmolLM3`-style): `1..3`-digit BPE chunks (`"00".."99"`,
/// `"000".."999"`, `" 0".." 999"`, plus selected 4-digit year chunks `"2024".."2028"`).
#[must_use]
pub fn build_phi_multidigit_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let mut merges = Vec::new();
    for v in 0..100u32 {
        merges.push(format!("{v:02}"));
        merges.push(format!(" {v}"));
    }
    for v in 0..1000u32 {
        merges.push(format!("{v:03}"));
        if v >= 100 {
            merges.push(format!(" {v}"));
        }
    }
    for yr in 2024..=2028u32 {
        merges.push(yr.to_string());
        merges.push(format!(" {yr}"));
    }
    merges.extend(
        [
            " +",
            " -",
            " *",
            " /",
            " //",
            " %",
            " =",
            " (",
            " )",
            "((",
            "))",
            "([",
            "])",
            "\n\n",
            "***",
            ", ",
            ". ",
            " True",
            " False",
            " and",
            " or",
            " not",
            " valid",
            " invalid",
            "strawberry",
            " strawberry",
            "quantum",
            " quantum",
        ]
        .into_iter()
        .map(str::to_string),
    );
    push_unique_tokens(&mut entries, &mut seen, merges);
    entries
}
