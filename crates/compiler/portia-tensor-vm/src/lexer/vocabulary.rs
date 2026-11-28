use super::{compile_bpe_chunk_lexer, CompiledLexerTables, VocabTokenEntry, STANDARD_STOP_STRINGS};

use crate::TensorVmError;
use serde::Deserialize;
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

/// Parse a HuggingFace `tokenizer.json` file into [`VocabTokenEntry`] records in `< 0.2s`.
pub fn parse_hf_tokenizer_json_entries(
    tokenizer_json_path: &Path,
    extra_stop_ids: &[u32],
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let raw = std::fs::read_to_string(tokenizer_json_path).map_err(|source| TensorVmError::Io {
        path: tokenizer_json_path.to_path_buf(),
        source,
    })?;
    parse_hf_tokenizer_json_str(
        &raw,
        extra_stop_ids,
        &tokenizer_json_path.display().to_string(),
    )
}

#[derive(Deserialize)]
struct FastHfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

struct StreamingHfVocab(Vec<(u32, String)>);

impl<'de> Deserialize<'de> for StreamingHfVocab {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct VocabVisitor;
        impl<'de> serde::de::Visitor<'de> for VocabVisitor {
            type Value = StreamingHfVocab;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a BPE vocab map or Unigram vocab array")
            }
            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut out = Vec::with_capacity(map.size_hint().unwrap_or(1024));
                while let Some((tok_str, tid)) = map.next_entry::<String, u32>()? {
                    out.push((tid, tok_str));
                }
                Ok(StreamingHfVocab(out))
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(1024));
                let mut idx = 0u32;
                while let Some((tok_str, _)) =
                    seq.next_element::<(String, serde::de::IgnoredAny)>()?
                {
                    out.push((idx, tok_str));
                    idx += 1;
                }
                Ok(StreamingHfVocab(out))
            }
        }
        deserializer.deserialize_any(VocabVisitor)
    }
}

#[derive(Deserialize)]
struct FastHfModel {
    vocab: Option<StreamingHfVocab>,
}

#[derive(Deserialize)]
struct FastHfTokenizerDoc {
    model: Option<FastHfModel>,
    #[serde(default)]
    added_tokens: Vec<FastHfAddedToken>,
}

/// Parse an in-memory HuggingFace `tokenizer.json` string into [`VocabTokenEntry`] records.
pub fn parse_hf_tokenizer_json_str(
    raw_json: &str,
    extra_stop_ids: &[u32],
    context_label: &str,
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let uses_byte_level = raw_json.contains("\"ByteLevel\"")
        || raw_json.contains("Ġ")
        || raw_json.contains("\\u0120");
    let uses_metaspace = raw_json.contains("\"Metaspace\"")
        || raw_json.contains('▁')
        || raw_json.contains("\\u2581");
    let doc: FastHfTokenizerDoc =
        serde_json::from_str(raw_json).map_err(|source| TensorVmError::Json {
            context: context_label.to_string(),
            source,
        })?;
    let gpt2_lut = build_gpt2_unicode_to_byte_lut();
    let extra_stops: HashSet<u32> = extra_stop_ids.iter().copied().collect();

    let mut max_id = 0usize;
    let mut raw_pairs: Vec<(u32, String, bool, bool)> = Vec::new();
    if let Some(model) = doc.model {
        if let Some(StreamingHfVocab(pairs)) = model.vocab {
            raw_pairs.reserve(pairs.len() + doc.added_tokens.len());
            for (tid, tok_str) in pairs {
                max_id = max_id.max(tid as usize);
                let is_stop =
                    extra_stops.contains(&tid) || STANDARD_STOP_STRINGS.contains(&tok_str.as_str());
                raw_pairs.push((tid, tok_str, is_stop, is_stop));
            }
        }
    }
    for item in doc.added_tokens {
        max_id = max_id.max(item.id as usize);
        let is_stop = extra_stops.contains(&item.id)
            || STANDARD_STOP_STRINGS.contains(&item.content.as_str());
        let is_special = item.special || is_stop;
        raw_pairs.push((item.id, item.content, is_special, is_stop));
    }

    if raw_pairs.is_empty() {
        return Ok(Vec::new());
    }
    let mut slots: Vec<Option<VocabTokenEntry>> = vec![None; max_id + 1];
    for (tid, tok_str, is_special, is_stop) in raw_pairs {
        let piece_bytes = if is_special {
            tok_str.into_bytes()
        } else {
            decode_hf_token_piece(&tok_str, uses_byte_level, uses_metaspace, &gpt2_lut)
        };
        slots[tid as usize] = Some(VocabTokenEntry {
            token_id: tid,
            piece_bytes,
            is_special,
            is_stop,
        });
    }
    Ok(slots.into_iter().flatten().collect())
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
            " )", ", ", ". ", ".50", ".00", ",000", "/car", "ft", "\n\n", "***", "P.", "S.",
            " Tr", "Tr", "ue", " Fa", "Fa", "lse", " an", " not", " or", " valid", " invalid",
            " Item", " Step", " Total:", " st", "raw", "ber", "ry",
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
