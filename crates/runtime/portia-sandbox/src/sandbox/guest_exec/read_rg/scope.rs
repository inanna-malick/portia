//! Zero-I/O `git diff @@`-style enclosing-scope inference for interior `Read` slices (`lo > 1`).
//!
//! `infer_enclosing_scope_header` is a syntax-error-tolerant `xfuncname` scope-stack tracker: it
//! walks the source lines preceding `lo`, keeps a stack of the enclosing `class`/`impl`/`trait`/
//! `struct`/`fn`/`def`/`func` declarations, and renders the innermost chain as one bounded line.
//! Python/Ruby suites close on dedent, every other supported extension closes on brace depth, so
//! partially written or syntactically broken files still yield a clean enclosing header.

use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader, Seek};
use std::path::Path;

/// Upper bound on the leading source prefix scanned for one interior `Read`.
const MAX_SCOPE_PREFIX_BYTES: u64 = 2 << 20;
/// Upper bound on one accumulated (possibly multi-line) declaration signature.
const MAX_SIGNATURE_BYTES: usize = 320;
/// Upper bound on continuation lines folded into one multi-line declaration signature.
const MAX_SIGNATURE_LINES: usize = 6;
/// Separator between nested enclosing declarations.
const SCOPE_SEPARATOR: &str = " > ";
/// Separator used when the enclosing chain does not fit into the header budget.
const ELIDED_SEPARATOR: &str = " > … > ";

/// Maximum UTF-8 byte budget (`~15` BPE tokens) for a `1`-line `git diff @@`-style
/// enclosing-scope header suffix on interior `Read` slices (`lo > 1`).
pub const MAX_ENCLOSING_SCOPE_HEADER_BYTES: usize = 96;

/// Canonical `git diff @@`-style header separator appended to `# path:lo-hi (of total)`
/// when `lo > 1` and an enclosing declaration scope is inferred.
pub const READ_SCOPE_HEADER_PREFIX: &str = " | in: ";

/// Declaration syntax families with distinct scope-closing rules.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Syntax {
    /// `def` / `class` suites closed by dedent (`.py`).
    Python,
    /// `def` / `class` / `module` suites closed by dedent or `end` (`.rb`).
    Ruby,
    /// Brace-delimited `fn` / `impl` / `trait` / `struct` declarations (`.rs`).
    Rust,
    /// Brace-delimited JavaScript/TypeScript declarations (`.ts`, `.tsx`, `.js`).
    Js,
    /// `func` / `type` declarations (`.go`).
    Go,
    /// C declarations and definitions (`.c`, `.h`).
    C,
    /// C++ declarations and definitions (`.cpp`, `.cc`, `.hpp`, ...).
    Cpp,
    /// Java declarations and methods (`.java`).
    Java,
    /// POSIX shell function definitions (`.sh`, `.bash`).
    Shell,
}

impl Syntax {
    /// Maps a workspace-relative path onto its declaration syntax family.
    fn from_path(path: &str) -> Option<Self> {
        let (_, ext) = path.rsplit_once('.')?;
        Some(match ext {
            "py" | "pyi" => Self::Python,
            "rb" => Self::Ruby,
            "rs" => Self::Rust,
            "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Self::Js,
            "go" => Self::Go,
            "c" | "h" => Self::C,
            "cc" | "cpp" | "cxx" | "hpp" | "hh" | "hxx" | "ino" => Self::Cpp,
            "java" => Self::Java,
            "sh" | "bash" | "zsh" => Self::Shell,
            _ => return None,
        })
    }

    /// Whether the language closes its bodies with braces rather than indentation.
    fn brace_delimited(self) -> bool {
        !matches!(self, Self::Python | Self::Ruby)
    }

    /// Whether `line` (already sanitized and trimmed) starts an enclosing declaration.
    fn is_declaration(self, line: &str) -> bool {
        let head = strip_modifiers(line);
        let word = first_word(head);
        match self {
            Self::Python => matches!(word, "def" | "class"),
            Self::Ruby => matches!(word, "def" | "class" | "module"),
            Self::Rust => matches!(
                word,
                "fn" | "impl" | "trait" | "struct" | "enum" | "mod" | "union"
            ),
            Self::Js => matches!(word, "function" | "class" | "interface" | "namespace")
                || function_like(head),
            Self::Go => matches!(word, "func" | "type"),
            Self::C | Self::Cpp => {
                matches!(
                    word,
                    "class" | "struct" | "union" | "enum" | "namespace" | "interface"
                ) || function_like(head)
            }
            Self::Java => {
                matches!(
                    word,
                    "class" | "enum" | "interface" | "record" | "@interface"
                ) || function_like(head)
            }
            Self::Shell => shell_function(line),
        }
    }

    /// Whether the accumulated signature already opened its body (`:` suite or `{` block).
    fn opens_body(self, signature: &str) -> bool {
        if !brackets_balanced(signature) {
            return false;
        }
        let tail = signature.trim_end();
        if self.brace_delimited() {
            return signature.contains('{');
        }
        if self == Self::Python {
            return tail.ends_with(':');
        }
        !tail.ends_with([',', '(', '\\', '=', '+', '|', '&'])
    }
}

/// One enclosing declaration still open at the `Read` offset.
#[derive(Debug)]
struct Frame {
    /// Collapsed, control-character-free declaration signature.
    signature: String,
    /// Indentation width of the declaration line.
    indent: usize,
    /// Net brace depth before the declaration line.
    base_braces: i32,
    /// Whether this frame closes on brace depth instead of on dedent.
    brace_delimited: bool,
}

/// A declaration whose body-opening token has not been seen yet.
#[derive(Debug)]
struct Candidate {
    signature: String,
    indent: usize,
    base_braces: i32,
    lines: usize,
}

const MODIFIERS: &[&str] = &[
    "pub", "async", "unsafe", "extern", "const", "static", "export", "default", "public",
    "private", "protected", "internal", "final", "abstract", "sealed", "synchronized", "inline",
    "virtual", "override", "template", "typename", "inline_crate", "readonly", "declare",
];

/// Words that can never name an enclosing function despite containing a parameter list.
const CONTROL_WORDS: &[&str] = &[
    "if", "else", "for", "foreach", "while", "switch", "match", "when", "return", "catch", "do",
    "try", "finally", "throw", "new", "delete", "sizeof", "decltype", "assert", "lock", "using",
    "case", "goto", "loop", "await", "yield", "synchronized", "with", "unless", "until", "elif",
    "then", "fi", "esac", "done",
];

/// Pure, zero-I/O `git diff @@`-style enclosing-scope extractor for interior `Read` slices.
///
/// Given `lines_before_lo` (`lines[..lo - 1]`, empty when `lo <= 1`) and a workspace-relative
/// `path`, returns the innermost enclosing declaration chain (for example
/// `class OrderBook > def cancel_order(self, order_id: str)`) as a single-line, control-free
/// string of at most `MAX_ENCLOSING_SCOPE_HEADER_BYTES` bytes, or `None` when no supported
/// declaration encloses the next line.
#[must_use]
pub fn infer_enclosing_scope_header(lines_before_lo: &[&str], path: &str) -> Option<String> {
    let syntax = Syntax::from_path(path)?;
    let mut frames: Vec<Frame> = Vec::new();
    let mut pending: Option<Candidate> = None;
    let mut braces: i32 = 0;

    for raw in lines_before_lo {
        let sanitized = sanitize_line(raw);
        let line = sanitized.trim();
        let indent = indent_width(raw);
        let delta = brace_delta(raw);

        if let Some(candidate) = pending.take() {
            if continues_declaration(syntax, &candidate, line) {
                let mut candidate = candidate;
                candidate.lines += 1;
                append_segment(&mut candidate.signature, line);
                if syntax.opens_body(&candidate.signature) {
                    push_frame(&mut frames, syntax, candidate);
                } else {
                    pending = Some(candidate);
                }
                braces += delta;
                close_brace_frames(&mut frames, braces);
                continue;
            }
            push_best_effort(&mut frames, syntax, candidate);
        }

        if !line.is_empty() {
            close_indent_frames(&mut frames, indent);
        }
        if !line.is_empty() && syntax.is_declaration(line) {
            let candidate = Candidate {
                signature: line.to_string(),
                indent,
                base_braces: braces,
                lines: 1,
            };
            if syntax.opens_body(&candidate.signature) {
                push_frame(&mut frames, syntax, candidate);
            } else {
                pending = Some(candidate);
            }
        }
        braces += delta;
        close_brace_frames(&mut frames, braces);
    }

    if let Some(candidate) = pending {
        push_best_effort(&mut frames, syntax, candidate);
    }
    render(&frames)
}

pub(super) fn open(
    path: &Path,
    meta: &Metadata,
    lo: usize,
) -> io::Result<(BufReader<File>, Option<String>)> {
    let mut reader = BufReader::with_capacity(64 << 10, File::open(path)?);
    let scope = if lo > 1 && meta.is_file() && meta.len() <= MAX_SCOPE_PREFIX_BYTES {
        enclosing_header(&mut reader, path, lo)?
    } else {
        None
    };
    Ok((reader, scope))
}

/// Reads lines `1..lo - 1`, rewinds the reader, and infers the enclosing declaration chain.
fn enclosing_header(
    reader: &mut BufReader<File>,
    path: &Path,
    lo: usize,
) -> io::Result<Option<String>> {
    let mut scratch = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut scanned: u64 = 0;
    while lines.len() + 1 < lo && scanned < MAX_SCOPE_PREFIX_BYTES {
        scratch.clear();
        let read = reader.read_until(b'\n', &mut scratch)?;
        if read == 0 {
            break;
        }
        scanned += read as u64;
        lines.push(String::from_utf8_lossy(&scratch).into_owned());
    }
    reader.seek(io::SeekFrom::Start(0))?;
    let borrowed: Vec<&str> = lines.iter().map(String::as_str).collect();
    Ok(infer_enclosing_scope_header(
        &borrowed,
        path.to_str().unwrap_or_default(),
    ))
}

/// Drops control characters (keeping tabs as separators) so scanning never sees raw escapes.
fn sanitize_line(raw: &str) -> String {
    raw.chars()
        .map(|ch| if ch == '\t' { ' ' } else { ch })
        .filter(|ch| !ch.is_control())
        .collect()
}

/// Leading indentation width of `raw` with `8`-column tabs.
fn indent_width(raw: &str) -> usize {
    let mut width = 0;
    for ch in raw.chars() {
        match ch {
            ' ' => width += 1,
            '\t' => width += 8,
            _ => break,
        }
    }
    width
}

/// Appends one already-trimmed continuation line to a signature, collapsing whitespace runs.
fn append_segment(signature: &mut String, line: &str) {
    if signature.len() >= MAX_SIGNATURE_BYTES {
        return;
    }
    for word in line.split_whitespace() {
        if !signature.ends_with(' ') && !signature.is_empty() {
            signature.push(' ');
        }
        signature.push_str(word);
    }
}

/// Whether `line` still belongs to the unterminated `candidate` declaration.
fn continues_declaration(syntax: Syntax, candidate: &Candidate, line: &str) -> bool {
    if line.is_empty()
        || candidate.lines >= MAX_SIGNATURE_LINES
        || candidate.signature.len() >= MAX_SIGNATURE_BYTES
        || syntax.opens_body(&candidate.signature)
        || candidate.signature.ends_with(';')
        || syntax.is_declaration(line)
    {
        return false;
    }
    if !brackets_balanced(&candidate.signature) {
        return true;
    }
    syntax.brace_delimited()
        && (line.starts_with('{') || line.starts_with(')') || line.starts_with("]: "))
}

/// Pushes a completed (body-opening) declaration onto the stack.
fn push_frame(frames: &mut Vec<Frame>, syntax: Syntax, candidate: Candidate) {
    let signature = normalize_signature(&candidate.signature);
    if signature.is_empty() {
        return;
    }
    frames.push(Frame {
        signature,
        indent: candidate.indent,
        base_braces: candidate.base_braces,
        brace_delimited: syntax.brace_delimited(),
    });
}

/// Pushes a declaration that never opened its body, when the language can still infer it.
///
/// Python/Ruby suites are dedent-delimited, so a broken signature such as `def f(self)` still
/// encloses the following lines; brace-delimited signatures that never reached `{` never opened a
/// body and are discarded so prototypes and `type X int` aliases cannot leak into the header.
fn push_best_effort(frames: &mut Vec<Frame>, syntax: Syntax, candidate: Candidate) {
    if syntax.brace_delimited() && !candidate.signature.contains('{') {
        return;
    }
    push_frame(frames, syntax, candidate);
}

/// Pops indentation-delimited frames closed by the dedent of `line`.
fn close_indent_frames(frames: &mut Vec<Frame>, indent: usize) {
    while let Some(frame) = frames.last() {
        if frame.brace_delimited || indent > frame.indent {
            break;
        }
        frames.pop();
    }
}

/// Pops brace-delimited frames whose body has been closed at the current brace depth.
fn close_brace_frames(frames: &mut Vec<Frame>, braces: i32) {
    while let Some(frame) = frames.last() {
        if !frame.brace_delimited || braces > frame.base_braces {
            break;
        }
        frames.pop();
    }
}

/// Collapses whitespace, drops trailing body delimiters, and guarantees control-free text.
fn normalize_signature(signature: &str) -> String {
    let collapsed: Vec<&str> = signature.split_whitespace().collect();
    let joined = collapsed.join(" ");
    let trimmed = joined.trim_end_matches(['{', ':', ';', ',']).trim_end();
    trimmed
        .chars()
        .filter(|ch| !ch.is_control())
        .collect::<String>()
}

/// Renders the enclosing chain into one bounded, single-line header.
fn render(frames: &[Frame]) -> Option<String> {
    let signatures: Vec<&str> = frames
        .iter()
        .map(|frame| frame.signature.as_str())
        .filter(|signature| !signature.is_empty())
        .collect();
    let innermost = *signatures.last()?;
    if signatures.len() == 1 {
        return Some(
            super::truncate_utf8_prefix(innermost, MAX_ENCLOSING_SCOPE_HEADER_BYTES).to_string(),
        );
    }
    let joined = signatures.join(SCOPE_SEPARATOR);
    if joined.len() <= MAX_ENCLOSING_SCOPE_HEADER_BYTES {
        return Some(joined);
    }
    let separator = if signatures.len() > 2 {
        ELIDED_SEPARATOR
    } else {
        SCOPE_SEPARATOR
    };
    let room = MAX_ENCLOSING_SCOPE_HEADER_BYTES.saturating_sub(separator.len());
    let outermost = *signatures.first()?;
    let outer = super::truncate_utf8_prefix(
        outermost,
        room.saturating_sub(innermost.len().min(room / 2)),
    );
    let inner = super::truncate_utf8_prefix(innermost, room.saturating_sub(outer.len()));
    Some(format!("{outer}{separator}{inner}"))
}

/// Whether `signature` has no unterminated `(`/`[` parameter or index list.
fn brackets_balanced(signature: &str) -> bool {
    let mut depth: i32 = 0;
    for ch in signature.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
    }
    depth == 0
}

/// Net `{` minus `}` count of `line`, ignoring quoted literals and comments.
fn brace_delta(line: &str) -> i32 {
    let chars: Vec<char> = line.chars().collect();
    let mut delta: i32 = 0;
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        match ch {
            '/' if chars.get(index + 1) == Some(&'/') => break,
            '/' if chars.get(index + 1) == Some(&'*') => {
                let mut scan = index + 2;
                while scan + 1 < chars.len() && !(chars[scan] == '*' && chars[scan + 1] == '/') {
                    scan += 1;
                }
                index = (scan + 2).min(chars.len());
                continue;
            }
            '"' | '`' => {
                index = skip_quoted(&chars, index, ch);
                continue;
            }
            '\'' if is_char_literal(&chars, index) => {
                index = skip_quoted(&chars, index, '\'');
                continue;
            }
            '{' => delta += 1,
            '}' => delta -= 1,
            _ => {}
        }
        index += 1;
    }
    delta
}

/// Whether the `'` at `index` opens a character literal rather than a Rust lifetime.
fn is_char_literal(chars: &[char], index: usize) -> bool {
    chars.get(index + 1) == Some(&'\\') || chars.get(index + 2) == Some(&'\'')
}

/// Index just past the quoted literal opened at `index`.
fn skip_quoted(chars: &[char], index: usize, quote: char) -> usize {
    let mut scan = index + 1;
    while scan < chars.len() {
        match chars[scan] {
            '\\' => scan += 2,
            ch if ch == quote => return scan + 1,
            _ => scan += 1,
        }
    }
    chars.len()
}

/// Strips declaration modifiers and their attached attribute group (`pub(crate)`, `public`, ...).
fn strip_modifiers(line: &str) -> &str {
    let mut rest = line;
    loop {
        let end = rest
            .find(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '@'))
            .unwrap_or(rest.len());
        let word = &rest[..end];
        if word.is_empty() || !MODIFIERS.contains(&word) {
            return rest;
        }
        rest = rest[end..].trim_start();
        if let Some(after) = rest.strip_prefix('(') {
            match after.find(')') {
                Some(close) => rest = after[close + 1..].trim_start(),
                None => return rest,
            }
        }
    }
}

/// Leading identifier of an already sanitized, trimmed line.
fn first_word(line: &str) -> &str {
    let end = line
        .find(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '@'))
        .unwrap_or(line.len());
    &line[..end]
}

/// Whether `head` declares a function/method definition rather than a control statement or call.
fn function_like(head: &str) -> bool {
    let Some(paren) = head.find('(') else {
        return false;
    };
    if head.ends_with(';') || head[..paren].contains('=') || head[..paren].contains("//") {
        return false;
    }
    let name = head[..paren].trim_end();
    let Some(last) = name.chars().last() else {
        return false;
    };
    (last.is_alphanumeric() || matches!(last, '_' | '>' | ']' | '*' | '&' | '~'))
        && !CONTROL_WORDS.contains(&first_word(head))
}

/// Whether `line` declares a POSIX shell function (`name() {` or `function name {`).
fn shell_function(line: &str) -> bool {
    if let Some(rest) = line.strip_prefix("function ") {
        return !first_word(rest).is_empty() && !CONTROL_WORDS.contains(&first_word(rest));
    }
    let Some(paren) = line.find('(') else {
        return false;
    };
    let name = line[..paren].trim_end();
    !name.is_empty()
        && name
            .chars()
            .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '-' | ':' | '.'))
        && line[paren + 1..].trim_start().starts_with(')')
        && !CONTROL_WORDS.contains(&name)
}

#[cfg(test)]
mod tests {
    #[test]
    fn controls_do_not_reach_the_header_or_consume_its_budget() {
        let controls = "\r\x1b".repeat(140);
        let line = format!("fn run(/*a{controls}b*/value: bool) {{");
        assert_eq!(
            super::infer_enclosing_scope_header(&[line.as_str()], "src/a.rs").as_deref(),
            Some("fn run(/*ab*/value: bool)")
        );
    }

    #[test]
    fn supported_extensions_infer_their_innermost_enclosing_declaration() {
        for (path, lines, expected) in [
            (
                "src/order_book.py",
                &["class OrderBook:", "    def cancel_order(self, order_id: str):"][..],
                Some("class OrderBook > def cancel_order(self, order_id: str)"),
            ),
            (
                "src/lib.rs",
                &[
                    "impl OrderBook {",
                    "    pub fn cancel(&self, id: u64) -> Result<(), Error> {",
                ][..],
                Some("impl OrderBook > pub fn cancel(&self, id: u64) -> Result<(), Error>"),
            ),
            (
                "src/store.ts",
                &["export class Store {", "  async save(order: Order): Promise<void> {"][..],
                Some("export class Store > async save(order: Order): Promise<void>"),
            ),
            (
                "src/panel.tsx",
                &["export function Panel({ title }: Props) {"][..],
                Some("export function Panel({ title }: Props)"),
            ),
            (
                "src/legacy.js",
                &["function render(props) {"][..],
                Some("function render(props)"),
            ),
            (
                "src/server.go",
                &["func (s *Srv) Serve(w http.ResponseWriter) {"][..],
                Some("func (s *Srv) Serve(w http.ResponseWriter)"),
            ),
            (
                "src/add.c",
                &["static int add(int a, int b)", "{"][..],
                Some("static int add(int a, int b)"),
            ),
            (
                "src/widget.cpp",
                &["class Widget : public QObject {", "  void paint() {"][..],
                Some("class Widget : public QObject > void paint()"),
            ),
            (
                "src/Book.java",
                &["public final class Book {", "    public BigDecimal price() {"][..],
                Some("public final class Book > public BigDecimal price()"),
            ),
            (
                "src/order_book.rb",
                &["class OrderBook", "  def cancel(order)"][..],
                Some("class OrderBook > def cancel(order)"),
            ),
            (
                "scripts/deploy.sh",
                &["cancel() {", "  local id=$1"][..],
                Some("cancel()"),
            ),
            ("README.md", &["# Title", "text"][..], None),
            ("notes", &["fn not_a_scope() {"][..], None),
            ("src/empty.py", &[][..], None),
        ] {
            assert_eq!(
                super::infer_enclosing_scope_header(lines, path).as_deref(),
                expected,
                "{path}"
            );
        }
    }

    #[test]
    fn closed_and_prototype_only_declarations_do_not_enclosing_hide_the_body() {
        let closed = ["impl Foo {", "    fn done() {", "    }", "}", "    fn live() {"];
        assert_eq!(
            super::infer_enclosing_scope_header(&closed, "src/a.rs").as_deref(),
            Some("fn live()")
        );
        let prototypes = ["fn f(&self);", "type Alias = u8;", "struct Empty { }"];
        assert_eq!(super::infer_enclosing_scope_header(&prototypes, "src/a.rs"), None);
        let broken = ["impl Foo {", "    fn half(&self", "        let x = ;"];
        assert_eq!(
            super::infer_enclosing_scope_header(&broken, "src/a.rs").as_deref(),
            Some("impl Foo")
        );
    }

    #[test]
    fn deep_chains_are_elided_inside_the_header_budget() {
        let inner: Vec<String> = (0..300).map(|index| format!("fn scoped_{index}() {{")).collect();
        let lines: Vec<&str> = inner.iter().map(String::as_str).collect();
        let header = super::infer_enclosing_scope_header(&lines, "src/deep.rs").unwrap();
        assert!(header.len() <= super::MAX_ENCLOSING_SCOPE_HEADER_BYTES, "{header}");
        assert!(
            header.starts_with("fn scoped_0()") && header.ends_with("fn scoped_299()"),
            "{header}"
        );
        assert!(header.contains('…') && !header.chars().any(char::is_control), "{header}");
    }

    #[test]
    fn interior_open_rewinds_and_skips_the_first_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lib.rs");
        std::fs::write(
            &path,
            "impl OrderBook {\n    fn cancel(&self) {\n        call();\n    }\n}\n",
        )
        .unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        let (mut reader, scope) = super::open(&path, &meta, 3).unwrap();
        assert_eq!(scope.as_deref(), Some("impl OrderBook > fn cancel(&self)"));
        let mut first = String::new();
        std::io::BufRead::read_line(&mut reader, &mut first).unwrap();
        assert_eq!(first, "impl OrderBook {\n");
        let (_, head) = super::open(&path, &meta, 1).unwrap();
        assert_eq!(head, None);
        let (_, empty) = super::open(&path, &meta, 0).unwrap();
        assert_eq!(empty, None);
    }
}
