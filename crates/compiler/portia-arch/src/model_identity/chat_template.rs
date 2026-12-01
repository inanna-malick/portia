//! Select the Hugging Face default chat template from authenticated checkpoint metadata.

use anyhow::{bail, Context, Result};
use minijinja::{context, Environment, Error, ErrorKind as TemplateErrorKind};
use serde::Serialize;
use serde_json::Value;
use std::sync::Arc;
use std::{fs, io::ErrorKind, path::Path};

/// Named sidecars override templates from tokenizer_config.json as a collection.
pub(super) fn named_template_files(dir: &Path) -> Result<Vec<String>> {
    let named_dir = dir.join("chat_templates");
    let entries = match fs::read_dir(&named_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", named_dir.display())),
    };
    let mut names = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "jinja") && path.is_file() {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .context("invalid UTF-8 chat template name")?;
            names.push(format!("chat_templates/{name}"));
        }
    }
    names.sort();
    Ok(names)
}

/// A standalone default Jinja file overrides the older inline tokenizer configuration.
/// A named collection must declare its default when no tools or template name are requested.
pub fn checkpoint_chat_template(
    dir: Option<&Path>,
    tokenizer_config: &Value,
) -> Result<Option<String>> {
    if let Some(dir) = dir {
        for name in ["chat_templates/default.jinja", "chat_template.jinja"] {
            let path = dir.join(name);
            match fs::read_to_string(&path) {
                Ok(template) => {
                    anyhow::ensure!(
                        !template.trim().is_empty(),
                        "empty chat template {}",
                        path.display()
                    );
                    return Ok(Some(template));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
            }
        }
        anyhow::ensure!(
            named_template_files(dir)?.is_empty(),
            "no default chat template in {}",
            dir.display()
        );
    }
    let raw = &tokenizer_config["chat_template"];
    let source = match raw {
        Value::Null => return Ok(None),
        Value::String(s) if s.trim().is_empty() => return Ok(None),
        Value::String(s) => s.as_str(),
        Value::Array(entries) if entries.is_empty() => return Ok(None),
        Value::Array(entries) => {
            let mut defaults = entries.iter().filter(|entry| entry["name"] == "default");
            let template = defaults
                .next()
                .and_then(|entry| entry["template"].as_str())
                .context("no default chat template")?;
            anyhow::ensure!(defaults.next().is_none(), "duplicate default chat template");
            template
        }
        Value::Object(entries) if entries.is_empty() => return Ok(None),
        Value::Object(entries) => entries
            .get("default")
            .and_then(Value::as_str)
            .context("no default chat template")?,
        _ => bail!("invalid chat_template in tokenizer_config.json"),
    };
    anyhow::ensure!(!source.trim().is_empty(), "empty default chat template");
    Ok(Some(source.to_owned()))
}

/// The default checkpoint chat template, compiled once and shared with the prompt renderer.
#[derive(Clone, Debug)]
pub struct CheckpointChatTemplate(Arc<Environment<'static>>);

#[derive(Serialize)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

impl CheckpointChatTemplate {
    pub fn compile(source: &str, config: Option<&Value>) -> Result<Self> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(TemplateErrorKind::InvalidOperation, message))
            },
        );
        if let Some(fields) = config.and_then(Value::as_object) {
            for (key, val) in fields {
                if key.ends_with("_token") {
                    if let Some(spelling) = val.as_str().or_else(|| val["content"].as_str()) {
                        env.add_global(key.clone(), spelling.to_owned());
                    }
                }
            }
        }
        env.add_template_owned("chat", source.to_owned())
            .context("invalid checkpoint chat template")?;
        Ok(Self(Arc::new(env)))
    }

    pub fn render_chat(&self, messages: &[ChatMessage<'_>]) -> Result<String> {
        let rendered = self
            .0
            .get_template("chat")?
            .render(context! {
                messages => messages, add_generation_prompt => true, enable_thinking => false,
                tools => Option::<()>::None, documents => Option::<()>::None,
            })
            .context("rendering checkpoint chat template")?;
        Ok(rendered)
    }

    /// Probe ordinary chat without caller-provided tools or text that could look like a delimiter.
    /// Optional roles can be rejected by a template's own conversation contract.
    pub fn role_boundary_surfaces(&self) -> Result<Vec<String>> {
        const CONTENT: &str = "PortiaNeutralMessage";
        let mut surfaces = Vec::new();
        for (roles, required) in [
            (&["user"][..], true),
            (&["user", "assistant", "user"][..], true),
            (&["system", "user"][..], false),
            (&["user", "assistant", "tool"][..], false),
        ] {
            let messages: Vec<_> = roles
                .iter()
                .map(|role| ChatMessage {
                    role,
                    content: CONTENT,
                })
                .collect();
            match self.render_chat(&messages) {
                Ok(output) => surfaces.extend(
                    output
                        .split(CONTENT)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                ),
                Err(err) if required => {
                    return Err(err).context("probing checkpoint chat role boundaries")
                }
                Err(_) => {}
            }
        }
        Ok(surfaces)
    }
}
