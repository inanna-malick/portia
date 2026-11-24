//! Structured Markdown CoT DOM couplers (`MarkdownDoc`, `MarkdownSection`, `BracketKey`,
//! `ThinkingLensOp`) for retained `<|content_thinking|>` deliberation and `FOLD` section surgery.

use portia_core::exo::ExoChannel;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Optional bracketed section anchor key on a Markdown heading (`## [explore] Parser AST` -> `"explore"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BracketKey(pub String);

impl BracketKey {
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BracketKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Single `##` / `###` Markdown section inside a retained `<|content_thinking|>` trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownSection {
    pub heading_level: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bracket_key: Option<BracketKey>,
    pub title: String,
    pub body_markdown: String,
}

/// Lens operation editing a retained [`MarkdownDoc`] during `FOLD` Context-as-Mutable-State compaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ThinkingLensOp {
    KeepSection {
        key: BracketKey,
    },
    DropSection {
        key: BracketKey,
    },
    SummarizeSection {
        key: BracketKey,
        summary_markdown: String,
    },
    KeepPreamble,
    DropPreamble,
}

/// Parsed Markdown Chain-of-Thought document with optional `Next: <opcode>` footer.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownDoc {
    pub preamble_markdown: String,
    pub sections: Vec<MarkdownSection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_action_footer: Option<ExoChannel>,
}

fn parse_heading_line(line: &str) -> Option<(u8, Option<BracketKey>, String)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = line[hashes..].strip_prefix(' ')?;
    let trimmed = rest.trim();
    if let Some(after_open) = trimmed.strip_prefix('[') {
        if let Some((key_raw, after_close)) = after_open.split_once(']') {
            let key_trimmed = key_raw.trim();
            if !key_trimmed.is_empty() {
                return Some((
                    hashes as u8,
                    Some(BracketKey::new(key_trimmed)),
                    after_close.trim().to_string(),
                ));
            }
        }
    }
    Some((hashes as u8, None, trimmed.to_string()))
}

fn parse_next_footer(line: &str) -> Option<ExoChannel> {
    let rest = line.trim().strip_prefix("Next:")?;
    let token = rest
        .trim()
        .trim_matches('`')
        .split_whitespace()
        .next()
        .unwrap_or_default();
    ExoChannel::parse_flexible(token)
}

impl MarkdownDoc {
    /// Parse raw `<|content_thinking|>` Markdown into preamble, `## [key] Title` sections, and
    /// optional trailing `Next: <opcode>` footer while respecting fenced code blocks.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let mut lines: Vec<&str> = raw.lines().collect();
        let mut next_action_footer = None;
        if let Some(last_nonempty_idx) = lines
            .iter()
            .enumerate()
            .rev()
            .find(|(_, l)| !l.trim().is_empty())
            .map(|(i, _)| i)
        {
            if let Some(ch) = parse_next_footer(lines[last_nonempty_idx]) {
                next_action_footer = Some(ch);
                lines.truncate(last_nonempty_idx);
            }
        }

        let mut preamble_lines: Vec<&str> = Vec::new();
        let mut sections: Vec<MarkdownSection> = Vec::new();
        let mut current: Option<(u8, Option<BracketKey>, String, Vec<&str>)> = None;
        let mut in_fence = false;

        for line in lines {
            let trimmed_start = line.trim_start();
            if trimmed_start.starts_with("```") {
                in_fence = !in_fence;
            }
            if !in_fence {
                if let Some((lvl, bkey, title)) = parse_heading_line(line) {
                    if let Some((prev_lvl, prev_key, prev_title, prev_body)) = current.take() {
                        sections.push(MarkdownSection {
                            heading_level: prev_lvl,
                            bracket_key: prev_key,
                            title: prev_title,
                            body_markdown: prev_body.join("\n").trim().to_string(),
                        });
                    }
                    current = Some((lvl, bkey, title, Vec::new()));
                    continue;
                }
            }
            match &mut current {
                Some((_, _, _, body)) => body.push(line),
                None => preamble_lines.push(line),
            }
        }
        if let Some((prev_lvl, prev_key, prev_title, prev_body)) = current {
            sections.push(MarkdownSection {
                heading_level: prev_lvl,
                bracket_key: prev_key,
                title: prev_title,
                body_markdown: prev_body.join("\n").trim().to_string(),
            });
        }

        Self {
            preamble_markdown: preamble_lines.join("\n").trim().to_string(),
            sections,
            next_action_footer,
        }
    }

    /// Render `self` back to canonical Markdown text.
    #[must_use]
    pub fn render(&self) -> String {
        let mut blocks: Vec<String> = Vec::new();
        if !self.preamble_markdown.is_empty() {
            blocks.push(self.preamble_markdown.clone());
        }
        for sec in &self.sections {
            let hashes = "#".repeat(usize::from(sec.heading_level.clamp(1, 6)));
            let header = match (&sec.bracket_key, sec.title.is_empty()) {
                (Some(k), true) => format!("{hashes} [{k}]"),
                (Some(k), false) => format!("{hashes} [{k}] {}", sec.title),
                (None, _) => format!("{hashes} {}", sec.title),
            };
            if sec.body_markdown.is_empty() {
                blocks.push(header);
            } else {
                blocks.push(format!("{header}\n{}", sec.body_markdown));
            }
        }
        if let Some(ch) = self.next_action_footer {
            blocks.push(format!("Next: {}", ch.as_str()));
        }
        blocks.join("\n\n")
    }

    /// Apply a sequence of [`ThinkingLensOp`] edits to `self`.
    #[must_use]
    pub fn apply_lenses(&self, ops: &[ThinkingLensOp]) -> Self {
        let mut next = self.clone();
        for op in ops {
            match op {
                ThinkingLensOp::KeepPreamble | ThinkingLensOp::KeepSection { .. } => {}
                ThinkingLensOp::DropPreamble => {
                    next.preamble_markdown.clear();
                }
                ThinkingLensOp::DropSection { key } => {
                    next.sections
                        .retain(|s| s.bracket_key.as_ref() != Some(key));
                }
                ThinkingLensOp::SummarizeSection {
                    key,
                    summary_markdown,
                } => {
                    for sec in &mut next.sections {
                        if sec.bracket_key.as_ref() == Some(key) {
                            sec.body_markdown = summary_markdown.clone();
                        }
                    }
                }
            }
        }
        next
    }
}
