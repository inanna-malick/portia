//! Checkpoint-bound prompt rendering for epoch, harvest and custody runs.

use anyhow::{bail, Context, Result};
use portia_arch::model_identity::ChatMessage;
use portia_arch::model_identity::{
    checkpoint_chat_template, CheckpointChatTemplate, ResolvedStopProfile,
};
use portia_core::{ModelFamily, QwenTuningVariant};
use serde_json::Value;
use std::{fs, io, path::Path};

/// Default non-thinking surface for an attested Qwen chat model without local template metadata.
const QWEN_CHAT: &str = r#"{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{% endfor %}{{ '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}"#;

pub(crate) enum CheckpointChatTemplateStyle {
    RawBase,
    Chat(CheckpointChatTemplate),
}

impl CheckpointChatTemplateStyle {
    pub(crate) fn from_profile(
        profile: &ResolvedStopProfile,
        family: Option<&str>,
    ) -> Result<Self> {
        Self::new(
            profile.chat_template().cloned(),
            profile.has_tokenizer_config(),
            family,
        )
    }

    pub(crate) fn read(dir: &Path, family: Option<&str>) -> Result<Self> {
        let path = dir.join("tokenizer_config.json");
        let config: Option<Value> = match fs::read(&path) {
            Ok(bytes) => Some(
                serde_json::from_slice(&bytes)
                    .with_context(|| format!("parsing {}", path.display()))?,
            ),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let source = checkpoint_chat_template(Some(dir), config.as_ref().unwrap_or(&Value::Null))?;
        let compiled = source
            .as_deref()
            .map(|s| CheckpointChatTemplate::compile(s, config.as_ref()))
            .transpose()?;
        Self::new(compiled, config.is_some(), family)
    }

    pub(super) fn new(
        template: Option<CheckpointChatTemplate>,
        has_tokenizer_config: bool,
        family: Option<&str>,
    ) -> Result<Self> {
        if let Some(template) = template {
            return Ok(Self::Chat(template));
        }
        match family.and_then(|f| ModelFamily::parse_flexible(f).ok()) {
            Some(ModelFamily::Qwen3 { variant, .. } | ModelFamily::Qwen3_5 { variant, .. }) => match variant {
                QwenTuningVariant::Base => Ok(Self::RawBase),
                QwenTuningVariant::Instruct => Ok(Self::Chat(CheckpointChatTemplate::compile(QWEN_CHAT, None)?)),
            },
            Some(ModelFamily::CustomRepo(id)) if id.as_str().eq_ignore_ascii_case("tiiuae/Falcon3-3B-Base") => Ok(Self::RawBase),
            // Older copied Qwen snapshots declare their generic family and have no chat template.
            Some(ModelFamily::CustomRepo(id)) if has_tokenizer_config && matches!(id.as_str(), "custom/qwen3" | "custom/qwen3-base") => Ok(Self::RawBase),
            _ => bail!("prompt framing requires a matching checkpoint chat template or an attested Base or Qwen family"),
        }
    }

    pub(crate) fn render_chat(&self, messages: &[ChatMessage<'_>]) -> Result<String> {
        let Self::Chat(template) = self else {
            bail!("chat evaluation requires a checkpoint with a chat template")
        };
        template.render_chat(messages)
    }

    pub(crate) fn render_single_chat(&self, user: &str) -> Result<String> {
        self.render_chat(&[ChatMessage {
            role: "user",
            content: user,
        }])
    }

    pub(crate) fn render_prompt(&self, user: &str, assistant_prefix: &str) -> Result<String> {
        let mut rendered = match self {
            Self::RawBase => {
                let mut raw = user.to_owned();
                if !assistant_prefix.is_empty()
                    && !user.ends_with('\n')
                    && !assistant_prefix.starts_with('\n')
                {
                    raw.push('\n');
                }
                raw
            }
            Self::Chat(_) => self.render_single_chat(user)?,
        };
        rendered.push_str(assistant_prefix);
        Ok(rendered)
    }
}
