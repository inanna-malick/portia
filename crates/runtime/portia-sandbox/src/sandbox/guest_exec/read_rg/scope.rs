use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use tree_sitter::{Language, Parser};

const MAX_PARSE_BYTES: u64 = 2 << 20;
const MAX_BREADCRUMB_BYTES: usize = 240;

/// Maximum UTF-8 byte budget (`~15` BPE tokens) for a `1`-line `git diff @@`-style
/// enclosing-scope header suffix on interior `Read` slices (`lo > 1`).
pub const MAX_ENCLOSING_SCOPE_HEADER_BYTES: usize = 96;

/// Canonical `git diff @@`-style header separator appended to `# path:lo-hi (of total)`
/// when `lo > 1` and an enclosing declaration scope is inferred.
pub const READ_SCOPE_HEADER_PREFIX: &str = " | in: ";

/// Pure, zero-I/O `git diff @@`-style enclosing-scope extractor for interior `Read` slices.
///
/// Given `lines_before_lo` (`lines[..lo - 1]`, empty when `lo <= 1`) and workspace-relative
/// `path`, returns a single-line enclosing class/impl/trait/struct/fn/def/func declaration
/// signature (`<= MAX_ENCLOSING_SCOPE_HEADER_BYTES`, control-character-free) when `lo > 1`,
/// or `None` when `lo <= 1` or no enclosing scope precedes `lo`.
#[must_use]
pub fn infer_enclosing_scope_header(lines_before_lo: &[&str], path: &str) -> Option<String> {
    if lines_before_lo.is_empty() {
        return None;
    }
    let _ = path;
    for raw_line in lines_before_lo.iter().rev() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let is_decl = trimmed.starts_with("fn ")
            || trimmed.starts_with("pub fn ")
            || trimmed.starts_with("pub(crate) fn ")
            || trimmed.starts_with("async fn ")
            || trimmed.starts_with("pub async fn ")
            || trimmed.starts_with("impl ")
            || trimmed.starts_with("impl<")
            || trimmed.starts_with("trait ")
            || trimmed.starts_with("pub trait ")
            || trimmed.starts_with("def ")
            || trimmed.starts_with("async def ")
            || trimmed.starts_with("class ")
            || trimmed.starts_with("func ");
        if !is_decl {
            continue;
        }
        let clean: String = trimmed
            .trim_end_matches(|ch: char| ch == '{' || ch == ':' || ch.is_ascii_whitespace())
            .chars()
            .filter(|ch| !ch.is_control())
            .collect();
        if clean.is_empty() {
            continue;
        }
        let bounded = super::truncate_utf8_prefix(&clean, MAX_ENCLOSING_SCOPE_HEADER_BYTES);
        return Some(bounded.to_string());
    }
    None
}

pub(super) fn open(
    path: &Path,
    meta: &Metadata,
    lo: usize,
) -> io::Result<(BufReader<File>, Option<String>)> {
    let language = match path.extension().and_then(|ext| ext.to_str()) {
        Some("py") => Some(tree_sitter_python::LANGUAGE.into()),
        Some("rs") => Some(tree_sitter_rust::LANGUAGE.into()),
        Some(_) | None => None,
    };
    let language = language.filter(|_| meta.is_file() && meta.len() <= MAX_PARSE_BYTES);
    let capacity = language
        .as_ref()
        .map_or(64 << 10, |_| (meta.len() as usize + 1).max(64 << 10));
    let mut reader = BufReader::with_capacity(capacity, File::open(path)?);
    let scope = if let Some(language) = language {
        let bytes = reader.fill_buf()?;
        std::str::from_utf8(bytes)
            .ok()
            .filter(|text| text.len() as u64 == meta.len())
            .and_then(|text| breadcrumb(language, text, lo))
    } else {
        None
    };
    Ok((reader, scope))
}

fn breadcrumb(language: Language, source: &str, lo: usize) -> Option<String> {
    let mut lines = source.split_inclusive('\n');
    let start: usize = lines.by_ref().take(lo.checked_sub(1)?).map(str::len).sum();
    let line = lines.next()?;
    let byte = start
        + line
            .bytes()
            .position(|b| !b.is_ascii_whitespace())
            .unwrap_or(0);
    let mut parser = Parser::new();
    parser.set_language(&language).ok()?;
    let tree = parser.parse(source, None)?;
    let root = tree.root_node();
    if root.has_error() {
        return None;
    }
    let mut cursor = root.descendant_for_byte_range(byte, byte + 1);
    let mut scopes = Vec::new();
    while let Some(node) = cursor {
        cursor = node.parent();
        let end = match node.kind() {
            "class_definition" | "function_definition" => {
                let mut walk = node.walk();
                let colon = node.children(&mut walk).find(|child| child.kind() == ":")?;
                colon.start_byte()
            }
            "impl_item" | "struct_item" | "trait_item" | "function_item" => node
                .child_by_field_name("body")
                .map_or(node.end_byte(), |body| body.start_byte()),
            _ => continue,
        };
        let header = &source[node.start_byte()..end];
        let mut signature: String = header
            .lines()
            .map(str::trim)
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .filter(|ch| !ch.is_control())
            .take(120)
            .collect();
        signature.truncate(super::truncate_utf8_prefix(&signature, MAX_BREADCRUMB_BYTES).len());
        scopes.push(signature);
    }
    scopes.reverse();
    let first = scopes.first()?;
    if scopes.iter().map(String::len).sum::<usize>() + (scopes.len() - 1) * 3 > MAX_BREADCRUMB_BYTES
    {
        let gap = " > … > ";
        let room = MAX_BREADCRUMB_BYTES - gap.len();
        let last = scopes.last()?;
        let outer = super::truncate_utf8_prefix(first, room - last.len().min(room / 2));
        let inner = super::truncate_utf8_prefix(last, room - outer.len());
        Some(format!("{outer}{gap}{inner}"))
    } else {
        Some(scopes.join(" > "))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn controls_do_not_reach_the_breadcrumb_or_consume_its_budget() {
        let controls = "\r\x1b".repeat(140);
        let source = format!("fn run(/*a{controls}b*/value: bool) {{\n    call();\n}}");
        let crumb = super::breadcrumb(tree_sitter_rust::LANGUAGE.into(), &source, 2);
        assert_eq!(crumb.as_deref(), Some("fn run(/*ab*/value: bool)"));
    }
}
