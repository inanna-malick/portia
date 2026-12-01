//! Structured Markdown CoT Rose-Tree AST (`MarkdownDoc`, `MarkdownSection`, `MarkdownSectionFrame`,
//! `BracketKey`, `PyBracketSelector`, `ThinkingLensOp`) for retained `<|content_thinking|>`
//! deliberation, child `BOOT_TRIM`, and `FOLD` section surgery (`ADR-08`, `0` I/O).

use portia_core::exo::ExoChannel;
use recursion::{Collapsible, CollapsibleExt, MappableFrame};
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

/// Python-style bracket selector (`[i]` index or `[lo:hi]` slice with signed negative offsets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PyBracketSelector {
    Index(isize),
    Slice {
        lo: Option<isize>,
        hi: Option<isize>,
    },
}

/// Explicit outcome of a targeted [`MarkdownDoc`] edit (`|Type| == |ValidStates|`, replacing `(Self, bool)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomEditOutcome<T> {
    Applied(T),
    NoTargetMatched(T),
}

impl<T> DomEditOutcome<T> {
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        match self {
            Self::Applied(inner) | Self::NoTargetMatched(inner) => inner,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_inner(&self) -> &T {
        match self {
            Self::Applied(inner) | Self::NoTargetMatched(inner) => inner,
        }
    }

    #[inline]
    #[must_use]
    pub const fn was_applied(&self) -> bool {
        matches!(self, Self::Applied(_))
    }
}

/// Resolve a signed Python index (`-len .. len`) to `0 .. len`, returning `None` if out of range.
#[must_use]
pub fn resolve_py_index(len: usize, idx: isize) -> Option<usize> {
    let n = isize::try_from(len).ok()?;
    let eff = if idx < 0 { n.checked_add(idx)? } else { idx };
    if eff >= 0 && eff < n {
        usize::try_from(eff).ok()
    } else {
        None
    }
}

/// Resolve a signed Python slice `seq[lo:hi]` into clamped `(start, end)` bounds in `0..=len` with `start <= end`.
#[must_use]
pub fn resolve_py_slice(len: usize, lo: Option<isize>, hi: Option<isize>) -> (usize, usize) {
    let n = isize::try_from(len).unwrap_or(isize::MAX);
    let clamp = |v: isize| -> usize {
        let shifted = if v < 0 { n.saturating_add(v) } else { v };
        let clamped = shifted.clamp(0, n);
        usize::try_from(clamped).unwrap_or(0)
    };
    let start = lo.map_or(0, clamp);
    let end = hi.map_or(len, clamp);
    if end < start {
        (start, start)
    } else {
        (start, end)
    }
}

/// Parse `[idx]` or `[lo:hi]` into a [`PyBracketSelector`].
#[must_use]
pub fn parse_py_bracket_selector(seg: &str) -> Option<PyBracketSelector> {
    let inner = seg.trim().strip_prefix('[')?.strip_suffix(']')?;
    if let Some((lhs, rhs)) = inner.split_once(':') {
        if rhs.contains(':') {
            return None;
        }
        let lo = if lhs.trim().is_empty() {
            None
        } else {
            Some(lhs.trim().parse::<isize>().ok()?)
        };
        let hi = if rhs.trim().is_empty() {
            None
        } else {
            Some(rhs.trim().parse::<isize>().ok()?)
        };
        Some(PyBracketSelector::Slice { lo, hi })
    } else {
        let trimmed = inner.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(PyBracketSelector::Index(trimmed.parse::<isize>().ok()?))
    }
}

/// Normalize a Markdown heading or anchor label (`"Dead Ends & Traps"`) into canonical snake_case (`"dead_ends_traps"`).
#[must_use]
pub fn normalize_markdown_slug(heading: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in heading.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '_' {
            out.push(lower);
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    while out.starts_with('_') {
        out.remove(0);
    }
    if out.is_empty() {
        "section".to_string()
    } else {
        out
    }
}

/// Split Markdown body lines into `\n\n`-separated paragraphs while keeping fenced code blocks intact.
#[must_use]
pub fn split_markdown_paragraphs(body: &str) -> Vec<String> {
    if body.trim().is_empty() {
        return Vec::new();
    }
    let mut paragraphs = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut in_fence = false;

    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            cur_lines.push(line);
            continue;
        }
        if !in_fence && line.trim().is_empty() {
            if !cur_lines.is_empty() {
                let joined = cur_lines.join("\n").trim().to_string();
                if !joined.is_empty() {
                    paragraphs.push(joined);
                }
                cur_lines.clear();
            }
            continue;
        }
        cur_lines.push(line);
    }
    if !cur_lines.is_empty() {
        let joined = cur_lines.join("\n").trim().to_string();
        if !joined.is_empty() {
            paragraphs.push(joined);
        }
    }
    paragraphs
}

/// Base functor frame for recursive `#`..`######` Markdown section trees (`recursion::MappableFrame`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownSectionFrame<A> {
    pub heading_level: u8,
    pub bracket_key: Option<BracketKey>,
    pub title: String,
    pub slug: String,
    pub body_markdown: String,
    pub paragraphs: Vec<String>,
    pub subsections: Vec<A>,
}

impl MappableFrame for MarkdownSectionFrame<recursion::PartiallyApplied> {
    type Frame<X> = MarkdownSectionFrame<X>;

    fn map_frame<A, B>(input: Self::Frame<A>, f: impl FnMut(A) -> B) -> Self::Frame<B> {
        MarkdownSectionFrame {
            heading_level: input.heading_level,
            bracket_key: input.bracket_key,
            title: input.title,
            slug: input.slug,
            body_markdown: input.body_markdown,
            paragraphs: input.paragraphs,
            subsections: input.subsections.into_iter().map(f).collect(),
        }
    }
}

/// Single `#`..`######` Markdown section node (with recursive `subsections` and `\n\n` `paragraphs`)
/// inside a retained `<|content_thinking|>` trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownSection {
    pub heading_level: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bracket_key: Option<BracketKey>,
    pub title: String,
    #[serde(default)]
    pub slug: String,
    pub body_markdown: String,
    #[serde(default)]
    pub paragraphs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subsections: Vec<MarkdownSection>,
}

impl Collapsible for &MarkdownSection {
    type FrameToken = MarkdownSectionFrame<recursion::PartiallyApplied>;

    fn into_frame(self) -> MarkdownSectionFrame<Self> {
        MarkdownSectionFrame {
            heading_level: self.heading_level,
            bracket_key: self.bracket_key.clone(),
            title: self.title.clone(),
            slug: self.slug.clone(),
            body_markdown: self.body_markdown.clone(),
            paragraphs: self.paragraphs.clone(),
            subsections: self.subsections.iter().collect(),
        }
    }
}

impl Collapsible for MarkdownSection {
    type FrameToken = MarkdownSectionFrame<recursion::PartiallyApplied>;

    fn into_frame(self) -> MarkdownSectionFrame<Self> {
        MarkdownSectionFrame {
            heading_level: self.heading_level,
            bracket_key: self.bracket_key,
            title: self.title,
            slug: self.slug,
            body_markdown: self.body_markdown,
            paragraphs: self.paragraphs,
            subsections: self.subsections,
        }
    }
}

impl MarkdownSection {
    /// Construct a normalized `MarkdownSection` computing canonical `slug` and `\n\n` `paragraphs`.
    #[must_use]
    pub fn new(
        heading_level: u8,
        bracket_key: Option<BracketKey>,
        title: impl Into<String>,
        body_markdown: impl Into<String>,
        subsections: Vec<Self>,
    ) -> Self {
        let title_s = title.into();
        let body_s = body_markdown.into();
        let slug = match &bracket_key {
            Some(k) => normalize_markdown_slug(k.as_str()),
            None => normalize_markdown_slug(&title_s),
        };
        let paragraphs = split_markdown_paragraphs(&body_s);
        Self {
            heading_level: heading_level.clamp(1, 6),
            bracket_key,
            title: title_s,
            slug,
            body_markdown: body_s,
            paragraphs,
            subsections,
        }
    }

    /// True if `query` matches either `bracket_key` (exact or normalized) or the section's normalized `slug` / `title`.
    #[must_use]
    pub fn matches_slug(&self, query: &str) -> bool {
        let q_norm = normalize_markdown_slug(query);
        if !self.slug.is_empty() && self.slug == q_norm {
            return true;
        }
        if let Some(k) = &self.bracket_key {
            if k.as_str() == query.trim() || normalize_markdown_slug(k.as_str()) == q_norm {
                return true;
            }
        }
        normalize_markdown_slug(&self.title) == q_norm
    }

    /// Render `self` and all nested `subsections` via `recursion::CollapsibleExt::collapse_frames`.
    #[must_use]
    pub fn render(&self) -> String {
        self.collapse_frames(|frame: MarkdownSectionFrame<String>| {
            let hashes = "#".repeat(usize::from(frame.heading_level.clamp(1, 6)));
            let header = match (&frame.bracket_key, frame.title.is_empty()) {
                (Some(k), true) => format!("{hashes} [{k}]"),
                (Some(k), false) => format!("{hashes} [{k}] {}", frame.title),
                (None, _) => format!("{hashes} {}", frame.title),
            };
            let body = if !frame.paragraphs.is_empty() {
                frame.paragraphs.join("\n\n")
            } else {
                frame.body_markdown.trim().to_string()
            };
            let mut parts = Vec::with_capacity(2 + frame.subsections.len());
            if body.is_empty() {
                parts.push(header);
            } else {
                parts.push(format!("{header}\n{body}"));
            }
            for sub in frame.subsections {
                if !sub.is_empty() {
                    parts.push(sub);
                }
            }
            parts.join("\n\n")
        })
    }

    fn set_body_summary(&mut self, summary_markdown: &str) {
        let trimmed = summary_markdown.trim().to_string();
        self.paragraphs = split_markdown_paragraphs(&trimmed);
        self.body_markdown = self.paragraphs.join("\n\n");
    }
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
    ReplaceSection {
        slug: String,
        summary_markdown: String,
    },
    DropSectionsExcept {
        keep_slugs: Vec<String>,
    },
    SliceSections {
        lo: Option<isize>,
        hi: Option<isize>,
    },
    SliceSectionParagraphs {
        slug: Option<String>,
        lo: Option<isize>,
        hi: Option<isize>,
    },
    KeepPreamble,
    DropPreamble,
}

/// Parsed Markdown Chain-of-Thought document with `# / ##` section slug lenses, `\n\n` paragraph
/// indexing, optional `Next: <opcode>` footer, and lossless round-trip on untouched open CoT text.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MarkdownDoc {
    pub preamble_markdown: String,
    #[serde(default)]
    pub preamble_paragraphs: Vec<String>,
    pub sections: Vec<MarkdownSection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_action_footer: Option<ExoChannel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lossless_raw_source: Option<String>,
}

impl PartialEq for MarkdownDoc {
    fn eq(&self, other: &Self) -> bool {
        self.preamble_markdown == other.preamble_markdown
            && self.sections == other.sections
            && self.next_action_footer == other.next_action_footer
    }
}

impl Eq for MarkdownDoc {}

fn parse_heading_line(line: &str) -> Option<(u8, Option<BracketKey>, String)> {
    let trimmed_end = line.trim_end();
    let hashes = trimmed_end.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = trimmed_end[hashes..].strip_prefix(' ')?;
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(after_open) = trimmed.strip_prefix('[') {
        if let Some((key_raw, after_close)) = after_open.split_once(']') {
            let key_trimmed = key_raw.trim();
            if !key_trimmed.is_empty() {
                return Some((
                    u8::try_from(hashes).unwrap_or(6),
                    Some(BracketKey::new(key_trimmed)),
                    after_close.trim().to_string(),
                ));
            }
        }
    }
    Some((
        u8::try_from(hashes).unwrap_or(6),
        None,
        trimmed.to_string(),
    ))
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

fn nest_sections(
    flat: &[(u8, Option<BracketKey>, String, String)],
    mut idx: usize,
    min_level: u8,
) -> (Vec<MarkdownSection>, usize) {
    let mut built = Vec::new();
    while idx < flat.len() {
        let (lvl, ref bkey, ref title, ref body) = flat[idx];
        if lvl < min_level {
            break;
        }
        idx += 1;
        let next_min = lvl.saturating_add(1);
        let (subs, next_idx) = if lvl < 6 {
            nest_sections(flat, idx, next_min)
        } else {
            (Vec::new(), idx)
        };
        idx = next_idx;
        built.push(MarkdownSection::new(
            lvl,
            bkey.clone(),
            title.clone(),
            body.clone(),
            subs,
        ));
    }
    (built, idx)
}

fn drop_matching_sections(secs: &[MarkdownSection], query: &str) -> (Vec<MarkdownSection>, bool) {
    let mut out = Vec::new();
    let mut removed = false;
    for sec in secs {
        if sec.matches_slug(query) {
            removed = true;
            continue;
        }
        let (next_subs, sub_removed) = drop_matching_sections(&sec.subsections, query);
        removed |= sub_removed;
        let mut cloned = sec.clone();
        cloned.subsections = next_subs;
        out.push(cloned);
    }
    (out, removed)
}

fn replace_matching_sections(
    secs: &[MarkdownSection],
    query: &str,
    summary_markdown: &str,
) -> (Vec<MarkdownSection>, bool) {
    let mut out = Vec::with_capacity(secs.len());
    let mut matched = false;
    for sec in secs {
        if sec.matches_slug(query) {
            matched = true;
            let mut updated = sec.clone();
            updated.set_body_summary(summary_markdown);
            updated.subsections.clear();
            out.push(updated);
        } else {
            let (next_subs, sub_matched) =
                replace_matching_sections(&sec.subsections, query, summary_markdown);
            matched |= sub_matched;
            let mut updated = sec.clone();
            updated.subsections = next_subs;
            out.push(updated);
        }
    }
    (out, matched)
}

fn retain_sections_matching_any(secs: &[MarkdownSection], keep_norms: &[String]) -> Vec<MarkdownSection> {
    let mut out = Vec::new();
    for sec in secs {
        let self_kept = keep_norms.iter().any(|k| sec.matches_slug(k));
        if self_kept {
            out.push(sec.clone());
        } else {
            let kept_subs = retain_sections_matching_any(&sec.subsections, keep_norms);
            if !kept_subs.is_empty() {
                let mut shell = sec.clone();
                shell.body_markdown.clear();
                shell.paragraphs.clear();
                shell.subsections = kept_subs;
                out.push(shell);
            }
        }
    }
    out
}

fn slice_section_paragraphs_rec(
    secs: &[MarkdownSection],
    query: &str,
    lo: Option<isize>,
    hi: Option<isize>,
) -> (Vec<MarkdownSection>, bool) {
    let mut out = Vec::with_capacity(secs.len());
    let mut matched = false;
    for sec in secs {
        if sec.matches_slug(query) {
            matched = true;
            let mut updated = sec.clone();
            let (start, end) = resolve_py_slice(updated.paragraphs.len(), lo, hi);
            updated.paragraphs = updated.paragraphs[start..end].to_vec();
            updated.body_markdown = updated.paragraphs.join("\n\n");
            out.push(updated);
        } else {
            let (subs, sub_m) = slice_section_paragraphs_rec(&sec.subsections, query, lo, hi);
            matched |= sub_m;
            let mut updated = sec.clone();
            updated.subsections = subs;
            out.push(updated);
        }
    }
    (out, matched)
}

impl MarkdownDoc {
    /// The document language mounted on every live Inkling orient and plan span.
    pub const GENERATION_LARK: &'static str = include_str!(
        "../../../../../scripts/inkling_worker/markdown_doc.lark"
    );

    /// Parse raw `<|content_thinking|>` Markdown into preamble paragraphs, nested `# / ## / ###`
    /// sections with normalized slugs, and optional trailing `Next: <opcode>` footer while
    /// preserving fenced code blocks and lossless untouched round-trip fidelity.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let mut lines: Vec<&str> = raw.lines().collect();
        let mut next_action_footer = None;

        // Check whether the final non-empty line is outside a code fence and carries `Next: <op>`.
        let mut fence_parity = false;
        let mut last_nonempty_outside_fence: Option<usize> = None;
        for (idx, line) in lines.iter().enumerate() {
            if line.trim_start().starts_with("```") {
                fence_parity = !fence_parity;
            }
            if !fence_parity && !line.trim().is_empty() {
                last_nonempty_outside_fence = Some(idx);
            }
        }
        if let Some(last_idx) = last_nonempty_outside_fence {
            if let Some(ch) = parse_next_footer(lines[last_idx]) {
                next_action_footer = Some(ch);
                lines.truncate(last_idx);
            }
        }

        let mut preamble_lines: Vec<&str> = Vec::new();
        let mut flat_sections: Vec<(u8, Option<BracketKey>, String, String)> = Vec::new();
        let mut current: Option<(u8, Option<BracketKey>, String, Vec<&str>)> = None;
        let mut in_fence = false;

        for line in lines {
            if line.trim_start().starts_with("```") {
                in_fence = !in_fence;
            }
            if !in_fence {
                if let Some((lvl, bkey, title)) = parse_heading_line(line) {
                    if let Some((prev_lvl, prev_key, prev_title, prev_body)) = current.take() {
                        flat_sections.push((
                            prev_lvl,
                            prev_key,
                            prev_title,
                            prev_body.join("\n").trim().to_string(),
                        ));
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
            flat_sections.push((
                prev_lvl,
                prev_key,
                prev_title,
                prev_body.join("\n").trim().to_string(),
            ));
        }

        let raw_preamble = preamble_lines.join("\n").trim().to_string();
        let preamble_paragraphs = split_markdown_paragraphs(&raw_preamble);
        let preamble_markdown = if preamble_paragraphs.is_empty() {
            String::new()
        } else {
            preamble_paragraphs.join("\n\n")
        };
        let (sections, _) = nest_sections(&flat_sections, 0, 1);

        Self {
            preamble_markdown,
            preamble_paragraphs,
            sections,
            next_action_footer,
            lossless_raw_source: Some(raw.to_string()),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.preamble_markdown.is_empty()
            && self.sections.is_empty()
            && self.next_action_footer.is_none()
    }

    /// Render `self` back to Markdown text (exact byte-for-byte round-trip when untouched;
    /// canonical `# / ##` + `\n\n` Markdown after lens edits).
    #[must_use]
    pub fn render(&self) -> String {
        if let Some(raw) = &self.lossless_raw_source {
            return raw.clone();
        }
        self.render_canonical()
    }

    /// Render canonical `# / ##` + `\n\n` Markdown unconditionally.
    #[must_use]
    pub fn render_canonical(&self) -> String {
        let mut blocks: Vec<String> = Vec::new();
        let preamble = if !self.preamble_paragraphs.is_empty() {
            self.preamble_paragraphs.join("\n\n")
        } else {
            self.preamble_markdown.trim().to_string()
        };
        if !preamble.is_empty() {
            blocks.push(preamble);
        }
        for sec in &self.sections {
            blocks.push(sec.render());
        }
        if let Some(ch) = self.next_action_footer {
            blocks.push(format!("Next: {}", ch.as_str()));
        }
        blocks.join("\n\n")
    }

    /// Signed Python `[i]` lookup over top-level sections (`doc.get_section(-1)` returns the last section).
    #[must_use]
    pub fn get_section(&self, idx: isize) -> Option<&MarkdownSection> {
        let pos = resolve_py_index(self.sections.len(), idx)?;
        self.sections.get(pos)
    }

    /// Signed Python `[lo:hi]` slice over top-level sections (`doc.slice_sections(Some(-2), None)`).
    #[must_use]
    pub fn slice_sections(&self, lo: Option<isize>, hi: Option<isize>) -> Self {
        let (start, end) = resolve_py_slice(self.sections.len(), lo, hi);
        Self {
            preamble_markdown: self.preamble_markdown.clone(),
            preamble_paragraphs: self.preamble_paragraphs.clone(),
            sections: self.sections[start..end].to_vec(),
            next_action_footer: self.next_action_footer,
            lossless_raw_source: None,
        }
    }

    /// Signed Python `[i]` paragraph lookup inside `section_slug` (`None` indexes preamble paragraphs).
    #[must_use]
    pub fn get_paragraph(&self, section_slug: Option<&str>, idx: isize) -> Option<&str> {
        match section_slug {
            None => {
                let pos = resolve_py_index(self.preamble_paragraphs.len(), idx)?;
                self.preamble_paragraphs.get(pos).map(String::as_str)
            }
            Some(slug) => {
                let sec = self.sections.iter().find(|s| s.matches_slug(slug))?;
                let pos = resolve_py_index(sec.paragraphs.len(), idx)?;
                sec.paragraphs.get(pos).map(String::as_str)
            }
        }
    }

    /// Signed Python `[lo:hi]` paragraph slice inside `section_slug` (`None` slices preamble paragraphs;
    /// empty `0..0` preambles return [`DomEditOutcome::NoTargetMatched`]).
    #[must_use]
    pub fn slice_paragraphs(
        &self,
        section_slug: Option<&str>,
        lo: Option<isize>,
        hi: Option<isize>,
    ) -> DomEditOutcome<Self> {
        match section_slug {
            None => {
                if self.preamble_paragraphs.is_empty() {
                    return DomEditOutcome::NoTargetMatched(self.clone());
                }
                let (start, end) = resolve_py_slice(self.preamble_paragraphs.len(), lo, hi);
                let paras = self.preamble_paragraphs[start..end].to_vec();
                let pre_md = paras.join("\n\n");
                DomEditOutcome::Applied(Self {
                    preamble_markdown: pre_md,
                    preamble_paragraphs: paras,
                    sections: self.sections.clone(),
                    next_action_footer: self.next_action_footer,
                    lossless_raw_source: None,
                })
            }
            Some(slug) => {
                let (new_secs, matched) =
                    slice_section_paragraphs_rec(&self.sections, slug, lo, hi);
                let updated = Self {
                    preamble_markdown: self.preamble_markdown.clone(),
                    preamble_paragraphs: self.preamble_paragraphs.clone(),
                    sections: new_secs,
                    next_action_footer: self.next_action_footer,
                    lossless_raw_source: if matched {
                        None
                    } else {
                        self.lossless_raw_source.clone()
                    },
                };
                if matched {
                    DomEditOutcome::Applied(updated)
                } else {
                    DomEditOutcome::NoTargetMatched(updated)
                }
            }
        }
    }

    /// Replace the body of every section matching `slug` (by `BracketKey` or normalized heading slug)
    /// with `summary`, returning [`DomEditOutcome`]. Special slug `"*"` / `"all"` replaces
    /// the entire preamble + sections with a single summary preamble, and `"preamble"` replaces
    /// non-empty `preamble_markdown`.
    #[must_use]
    pub fn replace_section(&self, slug: &str, summary: &str) -> DomEditOutcome<Self> {
        let trimmed_slug = slug.trim();
        if matches!(trimmed_slug, "*" | "all") {
            let paras = split_markdown_paragraphs(summary);
            let pre_md = paras.join("\n\n");
            return DomEditOutcome::Applied(Self {
                preamble_markdown: pre_md,
                preamble_paragraphs: paras,
                sections: Vec::new(),
                next_action_footer: self.next_action_footer,
                lossless_raw_source: None,
            });
        }
        if normalize_markdown_slug(trimmed_slug) == "preamble" && !self.preamble_markdown.is_empty()
        {
            let paras = split_markdown_paragraphs(summary);
            let pre_md = paras.join("\n\n");
            return DomEditOutcome::Applied(Self {
                preamble_markdown: pre_md,
                preamble_paragraphs: paras,
                sections: self.sections.clone(),
                next_action_footer: self.next_action_footer,
                lossless_raw_source: None,
            });
        }
        let (new_secs, matched) = replace_matching_sections(&self.sections, trimmed_slug, summary);
        let updated = Self {
            preamble_markdown: self.preamble_markdown.clone(),
            preamble_paragraphs: self.preamble_paragraphs.clone(),
            sections: new_secs,
            next_action_footer: self.next_action_footer,
            lossless_raw_source: if matched {
                None
            } else {
                self.lossless_raw_source.clone()
            },
        };
        if matched {
            DomEditOutcome::Applied(updated)
        } else {
            DomEditOutcome::NoTargetMatched(updated)
        }
    }

    /// Drop preamble and all sections except those whose `BracketKey` or normalized heading slug
    /// matches `keep_slugs` (preserving `next_action_footer`).
    #[must_use]
    pub fn drop_sections_except(&self, keep_slugs: &[&str]) -> Self {
        let keep_norms: Vec<String> = keep_slugs
            .iter()
            .map(|s| normalize_markdown_slug(s))
            .collect();
        let keep_preamble = keep_norms.iter().any(|k| k == "preamble");
        let new_secs = retain_sections_matching_any(&self.sections, &keep_norms);
        Self {
            preamble_markdown: if keep_preamble {
                self.preamble_markdown.clone()
            } else {
                String::new()
            },
            preamble_paragraphs: if keep_preamble {
                self.preamble_paragraphs.clone()
            } else {
                Vec::new()
            },
            sections: new_secs,
            next_action_footer: self.next_action_footer,
            lossless_raw_source: None,
        }
    }

    /// Trim a section inside retained `<|content_thinking|>` (if `summary` is empty, drops the section;
    /// otherwise replaces its body with `summary`).
    #[must_use]
    pub fn trim_thinking(&self, slug: &str, summary: &str) -> DomEditOutcome<Self> {
        if summary.trim().is_empty() && !matches!(slug.trim(), "*" | "all") {
            let (new_secs, removed) = drop_matching_sections(&self.sections, slug.trim());
            if removed {
                return DomEditOutcome::Applied(Self {
                    preamble_markdown: self.preamble_markdown.clone(),
                    preamble_paragraphs: self.preamble_paragraphs.clone(),
                    sections: new_secs,
                    next_action_footer: self.next_action_footer,
                    lossless_raw_source: None,
                });
            }
        }
        self.replace_section(slug, summary)
    }

    /// Child `BOOT_TRIM` helper (`Spec 01 §3`): keep only `keep_slugs` (when non-empty) and apply
    /// `(slug, summary)` replacements to shed parent exploration irrelevant to a forked child's lease.
    #[must_use]
    pub fn trim_for_child_boot(&self, keep_slugs: &[&str], replacements: &[(&str, &str)]) -> Self {
        let mut cur = if keep_slugs.is_empty() {
            let mut copy = self.clone();
            copy.lossless_raw_source = None;
            copy
        } else {
            self.drop_sections_except(keep_slugs)
        };
        for &(slug, summary) in replacements {
            cur = cur.trim_thinking(slug, summary).into_inner();
        }
        cur
    }

    /// Apply a sequence of [`ThinkingLensOp`] edits to `self`.
    #[must_use]
    pub fn apply_lenses(&self, ops: &[ThinkingLensOp]) -> Self {
        if ops.is_empty() {
            return self.clone();
        }
        let mut next = self.clone();
        next.lossless_raw_source = None;
        for op in ops {
            match op {
                ThinkingLensOp::KeepPreamble | ThinkingLensOp::KeepSection { .. } => {}
                ThinkingLensOp::DropPreamble => {
                    next.preamble_markdown.clear();
                    next.preamble_paragraphs.clear();
                }
                ThinkingLensOp::DropSection { key } => {
                    let (secs, _) = drop_matching_sections(&next.sections, key.as_str());
                    next.sections = secs;
                }
                ThinkingLensOp::SummarizeSection {
                    key,
                    summary_markdown,
                } => {
                    next = next
                        .replace_section(key.as_str(), summary_markdown)
                        .into_inner();
                }
                ThinkingLensOp::ReplaceSection {
                    slug,
                    summary_markdown,
                } => {
                    next = next.trim_thinking(slug, summary_markdown).into_inner();
                }
                ThinkingLensOp::DropSectionsExcept { keep_slugs } => {
                    let refs: Vec<&str> = keep_slugs.iter().map(String::as_str).collect();
                    next = next.drop_sections_except(&refs);
                }
                ThinkingLensOp::SliceSections { lo, hi } => {
                    next = next.slice_sections(*lo, *hi);
                }
                ThinkingLensOp::SliceSectionParagraphs { slug, lo, hi } => {
                    next = next
                        .slice_paragraphs(slug.as_deref(), *lo, *hi)
                        .into_inner();
                }
            }
        }
        next
    }
}
