use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use tree_sitter::{Language, Parser};

const MAX_PARSE_BYTES: u64 = 2 << 20;
const MAX_BREADCRUMB_BYTES: usize = 240;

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
