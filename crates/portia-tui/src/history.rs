//! Interactive composer buffer, prompt history (`Up` / `Down` with live draft preservation),
//! and extended-grapheme-cluster line-editing operations (`Ctrl+A`, `Ctrl+E`, `Ctrl+U`, `Ctrl+W`,
//! `Left`, `Right`, `Backspace`, `Delete`, bracketed paste).

use portia_rpc::sanitize_terminal_single_line;
use unicode_segmentation::UnicodeSegmentation;

/// Single-line UTF-8 text + extended-grapheme-boundary byte cursor for the TUI composer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ComposerBuffer {
    pub text: String,
    pub cursor: usize,
}

impl ComposerBuffer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
    }

    pub fn set_text_at_end(&mut self, next: String) {
        let sanitized = sanitize_terminal_single_line(&next);
        self.cursor = sanitized.len();
        self.text = sanitized;
    }

    pub fn insert_char(&mut self, ch: char) {
        if matches!(ch, '\r' | '\n' | '\t') {
            let pos = clamp_grapheme_boundary(&self.text, self.cursor);
            self.text.insert(pos, ' ');
            self.cursor = clamp_grapheme_boundary(&self.text, pos + 1);
            return;
        }
        if (ch as u32) < 0x20 || ch == '\x7f' || ('\u{0080}'..='\u{009f}').contains(&ch) {
            self.cursor = clamp_grapheme_boundary(&self.text, self.cursor);
            return;
        }
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        self.text.insert(pos, ch);
        let raw_next = pos + ch.len_utf8();
        self.cursor = if is_grapheme_boundary(&self.text, raw_next) {
            raw_next
        } else {
            next_grapheme_boundary(&self.text, pos)
        };
    }

    pub fn insert_pasted(&mut self, pasted: &str) {
        let normalized = sanitize_terminal_single_line(pasted);
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        if normalized.is_empty() {
            self.cursor = pos;
            return;
        }
        self.text.insert_str(pos, &normalized);
        let raw_next = pos + normalized.len();
        self.cursor = if is_grapheme_boundary(&self.text, raw_next) {
            raw_next
        } else {
            clamp_grapheme_boundary(&self.text, raw_next)
        };
    }

    pub fn backspace(&mut self) {
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        if pos == 0 {
            self.cursor = 0;
            return;
        }
        let prev = prev_grapheme_boundary(&self.text, pos);
        self.text.replace_range(prev..pos, "");
        self.cursor = clamp_grapheme_boundary(&self.text, prev);
    }

    pub fn delete_forward(&mut self) {
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        if pos >= self.text.len() {
            self.cursor = self.text.len();
            return;
        }
        let next = next_grapheme_boundary(&self.text, pos);
        self.text.replace_range(pos..next, "");
        self.cursor = clamp_grapheme_boundary(&self.text, pos);
    }

    pub fn move_left(&mut self) {
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        self.cursor = if pos > 0 {
            prev_grapheme_boundary(&self.text, pos)
        } else {
            0
        };
    }

    pub fn move_right(&mut self) {
        let pos = clamp_grapheme_boundary(&self.text, self.cursor);
        self.cursor = if pos < self.text.len() {
            next_grapheme_boundary(&self.text, pos)
        } else {
            self.text.len()
        };
    }

    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor = self.text.len();
    }

    pub fn delete_to_start(&mut self) {
        let (next_txt, next_cur) = delete_to_line_start(&self.text, self.cursor);
        self.text = next_txt;
        self.cursor = next_cur;
    }

    pub fn delete_word_back(&mut self) {
        let (next_txt, next_cur) = delete_prev_word(&self.text, self.cursor);
        self.text = next_txt;
        self.cursor = next_cur;
    }
}

/// Stateful prompt/command history ring for the TUI composer (`Up` / `Down`).
#[derive(Debug, Clone, Default)]
pub struct PromptHistory {
    entries: Vec<String>,
    cursor: Option<usize>,
    saved_draft: String,
}

impl PromptHistory {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn push(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            self.cursor = None;
            self.saved_draft.clear();
            return;
        }
        if self.entries.last().map(String::as_str) != Some(trimmed) {
            self.entries.push(trimmed.to_string());
        }
        self.cursor = None;
        self.saved_draft.clear();
    }

    pub fn prev(&mut self, current_input: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let next_idx = match self.cursor {
            None => {
                self.saved_draft = current_input.to_string();
                self.entries.len() - 1
            }
            Some(0) => return None,
            Some(idx) => idx - 1,
        };
        self.cursor = Some(next_idx);
        Some(self.entries[next_idx].clone())
    }

    pub fn next_entry(&mut self) -> Option<String> {
        let idx = self.cursor?;
        if idx + 1 < self.entries.len() {
            let next_idx = idx + 1;
            self.cursor = Some(next_idx);
            Some(self.entries[next_idx].clone())
        } else {
            self.cursor = None;
            Some(self.saved_draft.clone())
        }
    }

    pub fn reset_navigation(&mut self) {
        self.cursor = None;
    }
}

fn clamp_char_boundary(text: &str, byte_offset: usize) -> usize {
    let mut idx = byte_offset.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Return `true` iff `byte_offset` lies on an extended grapheme cluster boundary of `text`.
#[must_use]
pub fn is_grapheme_boundary(text: &str, byte_offset: usize) -> bool {
    if byte_offset == 0 || byte_offset == text.len() {
        return true;
    }
    if byte_offset > text.len() || !text.is_char_boundary(byte_offset) {
        return false;
    }
    text.grapheme_indices(true).any(|(idx, _)| idx == byte_offset)
}

pub(crate) fn clamp_grapheme_boundary(text: &str, byte_offset: usize) -> usize {
    let clamped = clamp_char_boundary(text, byte_offset);
    if clamped >= text.len() {
        return text.len();
    }
    text.grapheme_indices(true)
        .take_while(|&(idx, _)| idx <= clamped)
        .last()
        .map_or(0, |(idx, _)| idx)
}

fn prev_grapheme_boundary(text: &str, byte_offset: usize) -> usize {
    let clamped = clamp_char_boundary(text, byte_offset);
    text[..clamped]
        .grapheme_indices(true)
        .next_back()
        .map_or(0, |(idx, _)| idx)
}

pub(crate) fn next_grapheme_boundary(text: &str, byte_offset: usize) -> usize {
    let clamped = clamp_char_boundary(text, byte_offset);
    if clamped >= text.len() {
        return text.len();
    }
    for (idx, g) in text.grapheme_indices(true) {
        let end = idx + g.len();
        if end > clamped {
            return end;
        }
    }
    text.len()
}

/// Delete from `cursor_byte_offset` back to byte `0` (`Ctrl+U`), returning `(new_text, new_cursor)`.
#[must_use]
pub fn delete_to_line_start(text: &str, cursor_byte_offset: usize) -> (String, usize) {
    let cut = clamp_grapheme_boundary(text, cursor_byte_offset);
    (text[cut..].to_string(), 0)
}

/// Delete the word immediately preceding `cursor_byte_offset` (`Ctrl+W`), returning `(new_text, new_cursor)`.
#[must_use]
pub fn delete_prev_word(text: &str, cursor_byte_offset: usize) -> (String, usize) {
    let end = clamp_grapheme_boundary(text, cursor_byte_offset);
    if end == 0 {
        return (text.to_string(), 0);
    }
    let head = &text[..end];
    let trimmed_ws = head.trim_end_matches(char::is_whitespace);
    let cut = trimmed_ws
        .grapheme_indices(true)
        .rev()
        .find(|&(_, g)| g.chars().all(char::is_whitespace))
        .map_or(0, |(idx, g)| idx + g.len());
    let mut out = String::with_capacity(text.len() - (end - cut));
    out.push_str(&text[..cut]);
    out.push_str(&text[end..]);
    (out, cut)
}
