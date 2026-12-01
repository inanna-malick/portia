//! The loaded tokenizer is authoritative for embedding row identity. Optional snapshot
//! metadata supplies generation policy and templates, never replacement vocabulary IDs.

use crate::bpe_encoder::{HfPlainBpeEncoder, NaturalVocabCeiling, NaturalVocabulary};
use anyhow::{ensure, Context, Result};
use portia_core::{MeasuredWorkerHello, ModelFamily, QwenTuningVariant};
use serde_json::Value;
use std::{collections::BTreeSet, path::Path};

#[derive(Debug, PartialEq)]
pub struct EffectiveTokenizer(Value);

impl EffectiveTokenizer {
    pub fn read(path: &Path) -> Result<Self> {
        Ok(Self(safetensors_surgeon::read_checkpoint_tokenizer_value(
            path,
        )?))
    }

    pub fn from_worker(bytes: &[u8]) -> Result<Self> {
        let value = serde_json::from_slice(bytes).context("invalid effective worker tokenizer")?;
        safetensors_surgeon::validate_effective_tokenizer(&value)?;
        Ok(Self(value))
    }

    pub fn encoder(self) -> Result<HfPlainBpeEncoder> {
        let reserved = self.reserved_ids();
        Ok(HfPlainBpeEncoder::from_tokenizer(
            serde_json::from_value(self.0)?,
            reserved,
        )?)
    }

    fn added(&self) -> impl Iterator<Item = &Value> {
        self.0["added_tokens"].as_array().into_iter().flatten()
    }

    /// Qwen marks several protocol tokens as ordinary AddedTokens. Identify its ChatML
    /// vocabulary by its authenticated framing entries, then resolve those protocol rows
    /// by spelling. Numerical ranges would reject ordinary extensions above the framing.
    fn reserved_ids(&self) -> BTreeSet<u32> {
        let mut reserved: BTreeSet<_> = self
            .added()
            .filter(|t| t["special"] == true)
            .filter_map(|t| t["id"].as_u64().and_then(|n| u32::try_from(n).ok()))
            .collect();
        if ["<|im_start|>", "<|im_end|>"].iter().all(|piece| {
            self.token_id(piece)
                .is_some_and(|id| reserved.contains(&id))
        }) {
            const QWEN_CONTROL: [&str; 12] = [
                "<tool_call>",
                "</tool_call>",
                "<|fim_prefix|>",
                "<|fim_middle|>",
                "<|fim_suffix|>",
                "<|fim_pad|>",
                "<|repo_name|>",
                "<|file_sep|>",
                "<tool_response>",
                "</tool_response>",
                "<think>",
                "</think>",
            ];
            reserved.extend(QWEN_CONTROL.iter().filter_map(|piece| self.token_id(piece)));
        }
        reserved
    }

    /// The validated backend can contain a BPE/WordLevel map or an ordered Unigram vocabulary.
    pub fn token_id(&self, spelling: &str) -> Option<u32> {
        if let Some(token) = self
            .added()
            .find(|t| t["content"].as_str() == Some(spelling))
        {
            return u32::try_from(token["id"].as_u64()?).ok();
        }
        let vocab = &self.0["model"]["vocab"];
        if let Some(id) = vocab.get(spelling).and_then(Value::as_u64) {
            u32::try_from(id).ok()
        } else {
            u32::try_from(
                vocab
                    .as_array()?
                    .iter()
                    .position(|t| t[0].as_str() == Some(spelling))?,
            )
            .ok()
        }
    }

    pub fn effective_vocab_size(&self) -> usize {
        let vocab = &self.0["model"]["vocab"];
        let base = vocab
            .as_object()
            .map_or_else(|| vocab.as_array().map_or(0, Vec::len), |m| m.len());
        self.added()
            .filter_map(|t| t["id"].as_u64())
            .map(|id| id as usize + 1)
            .fold(base, usize::max)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleBoundaryRequirement {
    StopTokensOnly,
    GradeDecoded,
    StopOnRoleToken,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RoleBoundary {
    Atomic { marker: String, id: u32 },
    Split(String),
}

#[derive(Clone, Debug)]
pub struct ResolvedStopProfile {
    end_of_text: Vec<u32>,
    message_ends: Vec<u32>,
    roles: Vec<RoleBoundary>,
    tool_call_open: Option<u32>,
    tool_call_close: Option<u32>,
    natural: NaturalVocabulary,
    chat_template: Option<super::CheckpointChatTemplate>,
    has_tokenizer_config: bool,
}

fn metadata(dir: Option<&Path>, file: &str) -> Result<Value> {
    let Some(path) = dir.map(|p| p.join(file)) else {
        return Ok(Value::Null);
    };
    match std::fs::read(&path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("reading {}", path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Null),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

fn spelling(value: &Value) -> Option<&str> {
    value.as_str().or_else(|| value["content"].as_str())
}

fn push_unique(ids: &mut Vec<u32>, id: u32) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

impl ResolvedStopProfile {
    pub fn from_checkpoint(
        directory: Option<&Path>,
        effective: Option<&[u8]>,
        hello: Option<&MeasuredWorkerHello>,
        requirement: RoleBoundaryRequirement,
    ) -> Result<Self> {
        let tokenizer = match effective {
            Some(bytes) => EffectiveTokenizer::from_worker(bytes)?,
            None => EffectiveTokenizer::read(directory.context("missing checkpoint tokenizer")?)?,
        };
        Self::resolve(&tokenizer, directory, hello, None, requirement)
    }

    pub fn resolve(
        tokenizer: &EffectiveTokenizer,
        directory: Option<&Path>,
        hello: Option<&MeasuredWorkerHello>,
        family_hint: Option<&ModelFamily>,
        requirement: RoleBoundaryRequirement,
    ) -> Result<Self> {
        let cfg = metadata(directory, "tokenizer_config.json")?;
        let special = metadata(directory, "special_tokens_map.json")?;
        let generation = metadata(directory, "generation_config.json")?;
        let config = metadata(directory, "config.json")?;
        let text = config.get("text_config").unwrap_or(&config);
        let effective = tokenizer.effective_vocab_size();
        let physical = hello
            .map(|h| h.vocab_size)
            .or_else(|| text["vocab_size"].as_u64().map(|n| n as usize));
        ensure!(
            physical.is_none_or(|n| effective <= n),
            "effective vocabulary exceeds checkpoint logits width"
        );
        let mut reserved = tokenizer.reserved_ids();
        let lookup_special = |piece: &str| {
            let id = tokenizer.token_id(piece)?;
            let declared = [&cfg, &special].iter().any(|doc| {
                doc["additional_special_tokens"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|t| spelling(t) == Some(piece))
            });
            (declared || reserved.contains(&id)).then_some(id)
        };
        let mut end_of_text = hello.map_or_else(Vec::new, |h| h.eos_token_ids.clone());
        if end_of_text.is_empty() {
            if let Some(eos) = generation
                .get("eos_token_id")
                .filter(|v| !v.is_null())
                .or_else(|| text.get("eos_token_id").filter(|v| !v.is_null()))
            {
                for n in eos
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or(std::slice::from_ref(eos))
                {
                    push_unique(
                        &mut end_of_text,
                        u32::try_from(n.as_u64().context("invalid checkpoint eos_token_id")?)?,
                    );
                }
            }
        }
        if let Some(piece) = spelling(&cfg["eos_token"]).or_else(|| spelling(&special["eos_token"]))
        {
            push_unique(
                &mut end_of_text,
                tokenizer.token_id(piece).with_context(|| {
                    format!("declared EOS {piece:?} absent from effective tokenizer")
                })?,
            );
        }
        if let Some(id) = lookup_special("<|endoftext|>") {
            push_unique(&mut end_of_text, id);
        }
        ensure!(
            end_of_text.iter().all(|&id| (id as usize) < effective),
            "EOS outside effective vocabulary"
        );
        let message_ends: Vec<_> = ["<|im_end|>", "<|end|>", "<|eot_id|>"]
            .into_iter()
            .filter_map(lookup_special)
            .collect();
        let chat_template = super::checkpoint_chat_template(directory, &cfg)?
            .map(|source| super::CheckpointChatTemplate::compile(&source, Some(&cfg)))
            .transpose()?;
        let role_surfaces = chat_template
            .as_ref()
            .map(super::CheckpointChatTemplate::role_boundary_surfaces)
            .transpose()?
            .unwrap_or_default();
        let mut roles = Vec::new();
        for marker in [
            "<|im_start|>",
            "<|user|>",
            "<|assistant|>",
            "<|system|>",
            "<|tool|>",
            "<|start_header_id|>",
        ] {
            if let Some(id) = lookup_special(marker) {
                roles.push(RoleBoundary::Atomic {
                    marker: marker.into(),
                    id,
                });
            } else if role_surfaces.iter().any(|surface| surface.contains(marker)) {
                ensure!(
                    requirement != RoleBoundaryRequirement::StopOnRoleToken,
                    "atomic early stop unsupported for split role delimiter {marker:?}"
                );
                roles.push(RoleBoundary::Split(marker.into()));
            }
        }
        let tool_call_open = tokenizer
            .token_id("<tool_call>")
            .or_else(|| lookup_special("<|tool_call|>"));
        let tool_call_close = tokenizer
            .token_id("</tool_call>")
            .or_else(|| lookup_special("<|/tool_call|>"));
        reserved.extend(tool_call_open);
        reserved.extend(tool_call_close);
        reserved.extend(end_of_text.iter().chain(&message_ends).copied());
        reserved.extend(roles.iter().filter_map(|role| match role {
            RoleBoundary::Atomic { id, .. } => Some(*id),
            RoleBoundary::Split(_) => None,
        }));
        let natural = NaturalVocabulary::from_effective_width(effective, reserved)?;
        if roles.is_empty() && requirement != RoleBoundaryRequirement::StopTokensOnly {
            let family = hello
                .and_then(|h| ModelFamily::parse_flexible(&h.canonical_model_family).ok())
                .or_else(|| family_hint.cloned())
                .or_else(|| {
                    config["_name_or_path"]
                        .as_str()
                        .and_then(|s| ModelFamily::parse_flexible(s).ok())
                });
            let role_free_base = match family {
                Some(ModelFamily::Qwen3 { variant, .. } | ModelFamily::Qwen3_5 { variant, .. }) => {
                    variant == QwenTuningVariant::Base
                }
                Some(ModelFamily::CustomRepo(id)) => {
                    id.as_str().eq_ignore_ascii_case("tiiuae/Falcon3-3B-Base")
                }
                Some(ModelFamily::Inkling2Mini) | None => false,
            };
            ensure!(cfg.is_object() && chat_template.is_none() && role_free_base,
                "role-boundary evidence unavailable; supply a matching checkpoint and its chat template or attested Base profile");
        }
        let profile = Self {
            end_of_text,
            message_ends,
            roles,
            tool_call_open,
            tool_call_close,
            natural,
            chat_template,
            has_tokenizer_config: cfg.is_object(),
        };
        ensure!(
            !profile.stop_ids(false).is_empty(),
            "checkpoint tokenizer and worker metadata declare no termination token"
        );
        Ok(profile)
    }

    pub fn chat_template(&self) -> Option<&super::CheckpointChatTemplate> {
        self.chat_template.as_ref()
    }
    pub fn has_tokenizer_config(&self) -> bool {
        self.has_tokenizer_config
    }
    pub fn tool_call_open(&self) -> Option<u32> {
        self.tool_call_open
    }
    pub fn tool_call_close(&self) -> Option<u32> {
        self.tool_call_close
    }
    pub fn is_message_end(&self, id: u32) -> bool {
        self.message_ends.contains(&id)
    }
    pub fn is_end_of_text(&self, id: u32) -> bool {
        self.end_of_text.contains(&id)
    }
    pub fn effective_vocab_size(&self) -> usize {
        self.natural.effective_width()
    }
    pub fn natural_vocab_ceiling(&self) -> NaturalVocabCeiling {
        self.natural.ceiling()
    }
    pub fn is_plain(&self, id: u32) -> bool {
        self.natural.contains(id)
    }
    pub fn role_token_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.roles.iter().filter_map(|role| match role {
            RoleBoundary::Atomic { id, .. } => Some(*id),
            RoleBoundary::Split(_) => None,
        })
    }
    pub fn role_markers(&self) -> impl Iterator<Item = &str> {
        self.roles.iter().map(|role| match role {
            RoleBoundary::Atomic { marker, .. } | RoleBoundary::Split(marker) => marker.as_str(),
        })
    }
    pub fn stop_ids(&self, include_role_starts: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        for id in self
            .end_of_text
            .iter()
            .chain(&self.message_ends)
            .copied()
            .chain(self.role_token_ids())
        {
            if include_role_starts || !self.role_token_ids().any(|role| role == id) {
                push_unique(&mut ids, id);
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe_encoder::PlainBpeEncoder;
    use serde_json::json;
    use tokenizers::{AddedToken, Tokenizer};

    #[test]
    fn qwen_protocol_rows_are_reserved_even_with_ordinary_hf_flags() {
        let mut backend = Tokenizer::from_bytes(
            serde_json::to_vec(&json!({
                "model": { "type": "WordLevel", "vocab": {"ordinary": 0}, "unk_token": "ordinary" }
            }))
            .unwrap(),
        )
        .unwrap();
        for piece in ["<|im_start|>", "<|im_end|>"] {
            backend.add_special_tokens(&[AddedToken::from(piece, true)]);
        }
        for piece in ["<think>", "</think>", "<tool_response>", "<|fim_prefix|>"] {
            backend.add_tokens(&[AddedToken::from(piece, false)]);
        }
        for tail in [None, Some("ordinary-extension")] {
            if let Some(piece) = tail {
                backend.add_tokens(&[AddedToken::from(piece, false)]);
            }
            let t = EffectiveTokenizer::from_worker(backend.to_string(false).unwrap().as_bytes())
                .unwrap();
            let profile = ResolvedStopProfile::resolve(
                &t,
                None,
                None,
                None,
                RoleBoundaryRequirement::StopTokensOnly,
            )
            .unwrap();
            let encoder = t.encoder().unwrap();
            assert_eq!(profile.natural_vocab_ceiling().get(), tail.map_or(1, |_| 8));
            for piece in ["<think>", "</think>", "<tool_response>", "<|fim_prefix|>"] {
                let id = backend.token_to_id(piece).unwrap();
                assert!(!profile.is_plain(id));
                assert!(!encoder
                    .encode_plain(piece)
                    .unwrap()
                    .as_slice()
                    .contains(&id));
                assert_eq!(encoder.encode_checkpoint_wire(piece).unwrap(), [id]);
            }
            if let Some(piece) = tail {
                let id = backend.token_to_id(piece).unwrap();
                assert!(profile.is_plain(id));
                assert_eq!(encoder.encode_plain(piece).unwrap().as_slice(), [id]);
            }
        }
    }
}
