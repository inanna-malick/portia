use super::{exists, io_error, json};
use crate::SurgeonError;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

const MATCH_FLAGS: [&str; 5] = ["special", "single_word", "lstrip", "rstrip", "normalized"];

struct CheckpointTokenizer {
    effective: Value,
    unchanged_bytes: Option<Vec<u8>>,
}

/// Load a checkpoint's vocabulary plus its sibling added-token decoder. Standalone backend
/// exports already contain the effective settings. Unchanged files retain their exact bytes.
pub fn read_checkpoint_tokenizer(path: &Path) -> Result<Vec<u8>, SurgeonError> {
    let tokenizer = load(path)?;
    match tokenizer.unchanged_bytes {
        Some(bytes) => Ok(bytes),
        None => serde_json::to_vec(&tokenizer.effective).map_err(|source| SurgeonError::Json {
            path: path.to_owned(),
            source,
        }),
    }
}

/// Read the same validated backend as a JSON value for checkpoint profile consumers.
pub fn read_checkpoint_tokenizer_value(path: &Path) -> Result<Value, SurgeonError> {
    Ok(load(path)?.effective)
}

fn load(path: &Path) -> Result<CheckpointTokenizer, SurgeonError> {
    let file = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_owned()
    };
    let bytes = std::fs::read(&file).map_err(|e| io_error(&file, e))?;
    let mut effective: Value =
        serde_json::from_slice(&bytes).map_err(|source| SurgeonError::Json {
            path: file.clone(),
            source,
        })?;
    let mut unchanged_bytes = Some(bytes);
    let config = file.with_file_name("tokenizer_config.json");
    if file
        .file_name()
        .is_some_and(|name| name == "tokenizer.json")
        && exists(&config)?
    {
        let mut config_doc = json(&config)?;
        let invalid = |detail: String| {
            SurgeonError::TokenizerMismatch(format!("{}: {detail}", config.display()))
        };
        let fields = config_doc
            .as_object_mut()
            .ok_or_else(|| invalid("expected a tokenizer config object".into()))?;
        if let Some(decoder) = fields.remove("added_tokens_decoder") {
            let Value::Object(entries) = decoder else {
                return Err(invalid("expected an added_tokens_decoder object".into()));
            };
            if !entries.is_empty() {
                merge_decoder(&mut effective, entries).map_err(invalid)?;
                unchanged_bytes = None;
            }
        }
    }
    validate_effective_tokenizer(&effective)?;
    Ok(CheckpointTokenizer {
        effective,
        unchanged_bytes,
    })
}

fn token_id(token: &Value) -> Result<u32, String> {
    token["id"]
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| "invalid added token ID".to_owned())
}

fn merge_decoder(doc: &mut Value, entries: Map<String, Value>) -> Result<(), String> {
    let doc = doc
        .as_object_mut()
        .ok_or_else(|| "expected tokenizer object".to_owned())?;
    let mut by_id = BTreeMap::new();
    if let Some(added) = doc.remove("added_tokens") {
        let Value::Array(tokens) = added else {
            return Err("expected an added_tokens array".into());
        };
        for token in tokens {
            let id = token_id(&token)?;
            if by_id.insert(id, token).is_some() {
                return Err(format!("duplicate added token ID {id}"));
            }
        }
    }
    for (key, token) in entries {
        let id = key
            .parse::<u32>()
            .map_err(|_| format!("invalid decoder ID {key:?}"))?;
        if id.to_string() != key {
            return Err(format!("noncanonical decoder ID {key:?}"));
        }
        let Value::Object(mut fields) = token else {
            return Err(format!("expected token object at {id}"));
        };
        let content = fields
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("missing decoder token content at {id}"))?;
        if let Some(old) = by_id.get(&id) {
            if old["content"].as_str() != Some(content) {
                return Err(format!(
                    "decoder token {content:?} conflicts with checkpoint ID {id}"
                ));
            }
            for flag in MATCH_FLAGS {
                if let Some(original) = old.get(flag) {
                    if fields.get(flag).is_some_and(|other| other != original) {
                        return Err(format!("conflicting {flag} at token {id}"));
                    }
                    fields.insert(flag.into(), original.clone());
                }
            }
        }
        if fields
            .get("id")
            .is_some_and(|other| other.as_u64() != Some(u64::from(id)))
        {
            return Err(format!("decoder token has conflicting ID at {id}"));
        }
        fields.insert("id".into(), id.into());
        for flag in MATCH_FLAGS {
            let default = flag == "normalized" && fields["special"] == Value::Bool(false);
            fields.entry(flag).or_insert(Value::Bool(default));
        }
        by_id.insert(id, fields.into());
    }
    doc.insert(
        "added_tokens".into(),
        Value::Array(by_id.into_values().collect()),
    );
    Ok(())
}

/// Validate the embedding-row assignments of an effective Hugging Face tokenizer,
/// including a standalone worker-exported backend received in memory.
pub fn validate_effective_tokenizer(doc: &Value) -> Result<(), SurgeonError> {
    validate_bindings(doc).map_err(SurgeonError::TokenizerMismatch)
}

fn validate_bindings(doc: &Value) -> Result<(), String> {
    let vocab = &doc["model"]["vocab"];
    let base_size = match vocab {
        Value::Object(entries) => entries.len(),
        Value::Array(entries) => entries.len(),
        _ => return Err("missing model vocabulary".to_owned()),
    };
    let mut next_id = base_size;
    let mut added_ids = HashMap::new();
    let mut added_names = HashMap::new();
    if let Some(tokens) = doc.get("added_tokens") {
        let tokens = tokens
            .as_array()
            .ok_or_else(|| "expected an added_tokens array".to_owned())?;
        for token in tokens {
            let id = token_id(token)?;
            let name = token["content"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("missing token content at {id}"))?;
            // Hugging Face assigns new rows in array order when loading a backend.
            if id as usize >= base_size {
                if id as usize != next_id {
                    return Err(format!("added token {id} would be assigned ID {next_id}"));
                }
                next_id += 1;
            }
            if added_ids.insert(id, name).is_some() || added_names.insert(name, id).is_some() {
                return Err(format!(
                    "duplicate added token ID or spelling at {id} ({name:?})"
                ));
            }
            for flag in MATCH_FLAGS {
                if token.get(flag).is_some_and(|v| !v.is_boolean()) {
                    return Err(format!("added token {id} {flag} must be a boolean"));
                }
            }
        }
    }

    match vocab {
        Value::Object(vocab) => {
            // Only the added spellings can conflict. With a bijective model
            // vocabulary, checking these few direct lookups proves both the
            // ID and the spelling agree without hashing every model piece.
            for (&piece, &id) in &added_names {
                match vocab.get(piece) {
                    Some(raw) if raw.as_u64() == Some(u64::from(id)) => (),
                    None if id as usize >= base_size => (),
                    _ => {
                        return Err(format!(
                            "model token {piece:?} conflicts with added token ID {id}"
                        ))
                    }
                }
            }
            let mut used = vec![false; vocab.len()];
            for (piece, id) in vocab {
                let id = id
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| format!("invalid model token ID for {piece:?}"))?;
                let slot = used.get_mut(id as usize).ok_or_else(|| {
                    format!(
                        "model token ID {id} exceeds vocabulary of {} entries",
                        vocab.len()
                    )
                })?;
                if std::mem::replace(slot, true) {
                    return Err(format!("duplicate model token ID {id}"));
                }
            }
        }
        Value::Array(vocab) => {
            let mut names = HashSet::with_capacity(vocab.len());
            for (id, entry) in vocab.iter().enumerate() {
                let piece = entry[0]
                    .as_str()
                    .ok_or_else(|| "invalid unigram vocabulary entry".to_owned())?;
                if !names.insert(piece) {
                    return Err(format!("duplicate unigram piece {piece:?}"));
                }
                let id = u32::try_from(id).map_err(|_| "unigram ID exceeds u32".to_owned())?;
                if added_names.get(piece).is_some_and(|other| *other != id)
                    || added_ids.get(&id).is_some_and(|other| *other != piece)
                {
                    return Err(format!(
                        "unigram model token {piece:?} at {id} conflicts with added token bindings"
                    ));
                }
            }
        }
        _ => return Err("missing model vocabulary".to_owned()),
    };

    Ok(())
}
