use super::{exists, io_error, json};
use crate::SurgeonError;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Load a Hugging Face tokenizer from a checkpoint directory, its `tokenizer.json`, or a
/// standalone backend export. The checkpoint's decoder may extend its vocabulary and specify
/// token matching flags. A separately named export already includes those settings.
pub fn read_checkpoint_tokenizer(path: &Path) -> Result<Vec<u8>, SurgeonError> {
    let file = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_owned()
    };
    let bytes = std::fs::read(&file).map_err(|e| io_error(&file, e))?;
    let config = file.with_file_name("tokenizer_config.json");
    if file.file_name().is_none_or(|s| s != "tokenizer.json") || !exists(&config)? {
        return Ok(bytes);
    }
    let mut config_doc = json(&config)?;
    let invalid = |message: String| {
        SurgeonError::TokenizerMismatch(format!("{}: {message}", config.display()))
    };
    let config_fields = config_doc
        .as_object_mut()
        .ok_or_else(|| invalid("expected a tokenizer config object".into()))?;
    let Some(decoder) = config_fields.remove("added_tokens_decoder") else {
        return Ok(bytes);
    };
    let Value::Object(entries) = decoder else {
        return Err(invalid("expected an added_tokens_decoder object".into()));
    };
    if entries.is_empty() {
        return Ok(bytes);
    }
    let mut doc: Value = serde_json::from_slice(&bytes).map_err(|source| SurgeonError::Json {
        path: file.clone(),
        source,
    })?;
    let added = merge_decoder(&mut doc, entries).map_err(invalid)?;
    validate_bindings(&doc["model"]["vocab"], &added).map_err(invalid)?;
    doc["added_tokens"] = Value::Array(added.into_values().collect());
    serde_json::to_vec(&doc).map_err(|source| SurgeonError::Json { path: file, source })
}

fn merge_decoder(
    doc: &mut Value,
    entries: Map<String, Value>,
) -> Result<BTreeMap<u32, Value>, String> {
    let mut by_id = BTreeMap::new();
    if let Some(added) = doc.get_mut("added_tokens") {
        let added = added
            .as_array_mut()
            .ok_or_else(|| "expected an added_tokens array".to_owned())?;
        for token in std::mem::take(added) {
            let id = token["id"]
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| "invalid added token ID".to_owned())?;
            if by_id.insert(id, token).is_some() {
                return Err(format!("duplicate added token ID {id}"));
            }
        }
    }
    for (key, mut token) in entries {
        let id = key
            .parse::<u32>()
            .map_err(|_| format!("invalid decoder ID {key:?}"))?;
        if id.to_string() != key {
            return Err(format!("noncanonical decoder ID {key:?}"));
        }
        let fields = token
            .as_object_mut()
            .ok_or_else(|| format!("expected token object at {id}"))?;
        let content = fields
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("missing token content at {id}"))?;
        if by_id
            .get(&id)
            .is_some_and(|old| old["content"].as_str() != Some(content))
        {
            return Err(format!(
                "decoder token {content:?} conflicts with checkpoint ID {id}"
            ));
        }
        if fields
            .get("id")
            .is_some_and(|other| other.as_u64() != Some(u64::from(id)))
        {
            return Err(format!("decoder token has conflicting ID at {id}"));
        }
        fields.insert("id".into(), id.into());
        let special = bool_field(fields, "special", false)?;
        for field in ["single_word", "lstrip", "rstrip", "normalized"] {
            bool_field(fields, field, field == "normalized" && !special)?;
        }
        by_id.insert(id, token);
    }

    Ok(by_id)
}

// tokenizers assigns missing pieces in numeric order when deserializing. A gap or a
// spelling at two different IDs would silently select a different embedding row.
fn validate_bindings(vocab: &Value, by_id: &BTreeMap<u32, Value>) -> Result<(), String> {
    let mut content_ids = BTreeMap::new();
    for (&id, token) in by_id {
        let content = token["content"]
            .as_str()
            .ok_or_else(|| format!("missing token content at {id}"))?;
        if content_ids.insert(content, id).is_some() {
            return Err(format!("duplicate added token spelling {content:?}"));
        }
    }
    let mut in_model = BTreeSet::new();
    let mut check_model_piece = |piece: &str, id: u64| -> Result<(), String> {
        let id = u32::try_from(id).map_err(|_| "model token ID overflows u32".to_owned())?;
        if let Some(expected) = content_ids.get(piece) {
            if *expected != id {
                return Err(format!(
                    "model assigns {piece:?} to {id}, decoder assigns {expected}"
                ));
            }
            in_model.insert(id);
        } else if by_id.contains_key(&id) {
            return Err(format!(
                "model token {piece:?} conflicts with added token at {id}"
            ));
        }
        Ok(())
    };
    let mut next_id = match vocab {
        Value::Object(vocab) => {
            for (piece, id) in vocab {
                check_model_piece(
                    piece,
                    id.as_u64()
                        .ok_or_else(|| "invalid model token ID".to_owned())?,
                )?;
            }
            vocab.len()
        }
        Value::Array(vocab) => {
            for (id, entry) in vocab.iter().enumerate() {
                let piece = entry[0]
                    .as_str()
                    .ok_or_else(|| "invalid unigram vocabulary entry".to_owned())?;
                check_model_piece(piece, id as u64)?;
            }
            vocab.len()
        }
        _ => return Err("missing model vocabulary".to_owned()),
    };
    for &id in by_id.keys().filter(|id| !in_model.contains(id)) {
        if id as usize != next_id {
            return Err(format!("added token {id} would be assigned ID {next_id}"));
        }
        next_id += 1;
    }
    Ok(())
}

fn bool_field(fields: &mut Map<String, Value>, name: &str, default: bool) -> Result<bool, String> {
    fields
        .entry(name)
        .or_insert(Value::Bool(default))
        .as_bool()
        .ok_or_else(|| format!("added token {name} must be a boolean"))
}
