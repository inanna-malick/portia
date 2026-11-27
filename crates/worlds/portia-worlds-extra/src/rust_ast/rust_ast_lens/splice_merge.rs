//! Exoskeleton-safe `todo!("...")` leaf hole splicer and hylomorphic octo-merger.

use portia_core::hylo::{try_expand_and_collapse, PartiallyApplied, RoseFrame};
use portia_core::CoreProtocolError;

use super::cst_extract::{
    extract_rust_todo_holes, parse_and_validate_rust_cst_and_ast, parse_rust_fn_items,
};
use super::span::ExtractedRustTodoHole;

const FORBIDDEN_SANDBOX_MACROS: [&str; 7] = [
    "include",
    "include_str",
    "include_bytes",
    "env",
    "option_env",
    "asm",
    "global_asm",
];

const FORBIDDEN_STD_SUBMODULES: [&str; 3] = ["process", "fs", "net"];

fn check_forbidden_path_segments(segments: &[String], scope: &str) -> Result<(), CoreProtocolError> {
    if segments.first().is_some_and(|s| s == "std") {
        for seg in &segments[1..] {
            if FORBIDDEN_STD_SUBMODULES.contains(&seg.as_str()) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "sandbox violation in {scope}: forbidden `std::{seg}` path access"
                )));
            }
        }
    }
    if segments.len() >= 3
        && matches!(segments[0].as_str(), "core" | "std")
        && segments[1] == "arch"
        && matches!(segments[2].as_str(), "asm" | "global_asm")
    {
        return Err(CoreProtocolError::BoundaryViolation(format!(
            "sandbox violation in {scope}: forbidden inline assembly `{}`",
            segments.join("::")
        )));
    }
    Ok(())
}

fn check_use_tree_sandbox(
    prefix: &mut Vec<String>,
    tree: &syn::UseTree,
    scope: &str,
) -> Result<(), CoreProtocolError> {
    match tree {
        syn::UseTree::Path(p) => {
            prefix.push(p.ident.to_string());
            check_forbidden_path_segments(prefix, scope)?;
            let res = check_use_tree_sandbox(prefix, &p.tree, scope);
            prefix.pop();
            res
        }
        syn::UseTree::Name(n) => {
            prefix.push(n.ident.to_string());
            let res = check_forbidden_path_segments(prefix, scope);
            prefix.pop();
            res
        }
        syn::UseTree::Rename(r) => {
            prefix.push(r.ident.to_string());
            let res = check_forbidden_path_segments(prefix, scope);
            prefix.pop();
            res
        }
        syn::UseTree::Glob(_) => check_forbidden_path_segments(prefix, scope),
        syn::UseTree::Group(g) => {
            for item in &g.items {
                check_use_tree_sandbox(prefix, item, scope)?;
            }
            Ok(())
        }
    }
}

fn meta_contains_path_attr(meta: &syn::Meta) -> bool {
    if meta.path().is_ident("path")
        || meta
            .path()
            .segments
            .last()
            .is_some_and(|seg| seg.ident == "path")
    {
        return true;
    }
    if meta.path().is_ident("cfg_attr") {
        if let syn::Meta::List(list) = meta {
            if let Ok(nested) = list.parse_args_with(
                syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
            ) {
                return nested.iter().skip(1).any(meta_contains_path_attr);
            }
            // Fail closed on unparseable `#[cfg_attr(...)]` containing `path`:
            return list.tokens.to_string().contains("path");
        }
    }
    false
}

fn mod_attrs_contain_path(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| meta_contains_path_attr(&attr.meta))
}

struct SandboxAstVisitor<'a> {
    scope: &'a str,
    forbid_items: bool,
    forbid_todo: bool,
    violation: Option<CoreProtocolError>,
}

impl<'a> SandboxAstVisitor<'a> {
    fn record_err(&mut self, msg: String) {
        if self.violation.is_none() {
            self.violation = Some(CoreProtocolError::BoundaryViolation(msg));
        }
    }
}

impl<'ast> syn::visit::Visit<'ast> for SandboxAstVisitor<'_> {
    fn visit_expr_unsafe(&mut self, i: &'ast syn::ExprUnsafe) {
        self.record_err(format!(
            "sandbox violation in {}: `unsafe` blocks are forbidden",
            self.scope
        ));
        syn::visit::visit_expr_unsafe(self, i);
    }

    fn visit_type_bare_fn(&mut self, i: &'ast syn::TypeBareFn) {
        if i.unsafety.is_some() {
            self.record_err(format!(
                "sandbox violation in {}: `unsafe fn` pointer types are forbidden",
                self.scope
            ));
        }
        syn::visit::visit_type_bare_fn(self, i);
    }

    fn visit_item(&mut self, i: &'ast syn::Item) {
        if self.forbid_items {
            let item_kind = match i {
                syn::Item::Struct(_) => "struct",
                syn::Item::Enum(_) => "enum",
                syn::Item::Trait(_) => "trait",
                syn::Item::Fn(_) => "fn",
                syn::Item::Impl(_) => "impl",
                syn::Item::Mod(_) => "mod",
                syn::Item::Use(_) => "use",
                syn::Item::ExternCrate(_) => "extern crate",
                syn::Item::ForeignMod(_) => "extern",
                syn::Item::Static(_) => "static",
                syn::Item::Const(_) => "const",
                syn::Item::Type(_) => "type",
                syn::Item::Macro(_) => "macro_rules!",
                syn::Item::Union(_) => "union",
                syn::Item::TraitAlias(_) => "trait alias",
                syn::Item::Verbatim(_) => "verbatim item",
                _ => "item",
            };
            self.record_err(format!(
                "exoskeleton violation: leaf hole patch for {} attempted `{item_kind}` item injection",
                self.scope
            ));
            return;
        }
        match i {
            syn::Item::Fn(f) if f.sig.unsafety.is_some() => {
                self.record_err(format!(
                    "sandbox violation in {}: `unsafe fn` declarations are forbidden",
                    self.scope
                ));
            }
            syn::Item::Impl(imp) if imp.unsafety.is_some() => {
                self.record_err(format!(
                    "sandbox violation in {}: `unsafe impl` declarations are forbidden",
                    self.scope
                ));
            }
            syn::Item::Trait(tr) if tr.unsafety.is_some() => {
                self.record_err(format!(
                    "sandbox violation in {}: `unsafe trait` declarations are forbidden",
                    self.scope
                ));
            }
            syn::Item::ForeignMod(_) => {
                self.record_err(format!(
                    "sandbox violation in {}: `extern` foreign blocks are forbidden",
                    self.scope
                ));
            }
            syn::Item::ExternCrate(_) => {
                self.record_err(format!(
                    "sandbox violation in {}: `extern crate` declarations are forbidden",
                    self.scope
                ));
            }
            syn::Item::Mod(m) => {
                if m.content.is_none() {
                    self.record_err(format!(
                        "sandbox violation in {}: external `mod {};` file loads are forbidden",
                        self.scope, m.ident
                    ));
                } else if mod_attrs_contain_path(&m.attrs) {
                    self.record_err(format!(
                        "sandbox violation in {}: `#[path = ...]` attribute on `mod {}` is forbidden",
                        self.scope, m.ident
                    ));
                }
            }
            syn::Item::Use(u) => {
                let mut prefix = Vec::new();
                if let Err(err) = check_use_tree_sandbox(&mut prefix, &u.tree, self.scope) {
                    if self.violation.is_none() {
                        self.violation = Some(err);
                    }
                }
            }
            _ => {}
        }
        syn::visit::visit_item(self, i);
    }

    fn visit_macro(&mut self, i: &'ast syn::Macro) {
        if let Some(last_seg) = i.path.segments.last() {
            let ident_str = last_seg.ident.to_string();
            if self.forbid_todo && ident_str == "todo" {
                self.record_err(format!(
                    "replacement body for {} still contains an un-filled `todo!(...)` macro",
                    self.scope
                ));
            } else if FORBIDDEN_SANDBOX_MACROS.contains(&ident_str.as_str()) {
                self.record_err(format!(
                    "sandbox violation in {}: macro `{ident_str}!` is forbidden",
                    self.scope
                ));
            }
        }
        syn::visit::visit_macro(self, i);
    }

    fn visit_path(&mut self, i: &'ast syn::Path) {
        let segs: Vec<String> = i.segments.iter().map(|s| s.ident.to_string()).collect();
        if let Err(err) = check_forbidden_path_segments(&segs, self.scope) {
            if self.violation.is_none() {
                self.violation = Some(err);
            }
        }
        syn::visit::visit_path(self, i);
    }
}

fn collect_cst_leaf_tokens<'a>(
    node: tree_sitter::Node<'_>,
    src: &'a [u8],
    out: &mut Vec<&'a str>,
) {
    if node.child_count() == 0 {
        if !matches!(node.kind(), "line_comment" | "block_comment") {
            if let Ok(txt) = std::str::from_utf8(&src[node.byte_range()]) {
                let trimmed = txt.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed);
                }
            }
        }
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_cst_leaf_tokens(child, src, out);
    }
}

fn scan_cst_macro_token_trees(
    rust_source: &str,
    scope: &str,
    forbid_todo: bool,
) -> Result<(), CoreProtocolError> {
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .map_err(|e| CoreProtocolError::BoundaryViolation(format!("tree-sitter init error: {e}")))?;
    let Some(tree) = parser.parse(rust_source, None) else {
        return Err(CoreProtocolError::BoundaryViolation(format!(
            "tree-sitter failed parsing {scope}"
        )));
    };
    let bytes = rust_source.as_bytes();
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        if node.kind() == "token_tree" {
            let mut toks = Vec::new();
            collect_cst_leaf_tokens(node, bytes, &mut toks);
            for (idx, &tok) in toks.iter().enumerate() {
                if tok == "unsafe" {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "sandbox violation in {scope}: `unsafe` inside macro token tree is forbidden"
                    )));
                }
                if tok == "extern" && toks.get(idx + 1).copied() == Some("crate") {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "sandbox violation in {scope}: `extern crate` inside macro token tree is forbidden"
                    )));
                }
                if toks.get(idx + 1).copied() == Some("!") {
                    if forbid_todo && tok == "todo" {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "replacement body for {scope} still contains an un-filled `todo!(...)` macro"
                        )));
                    }
                    if FORBIDDEN_SANDBOX_MACROS.contains(&tok) {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "sandbox violation in {scope}: macro `{tok}!` inside macro token tree is forbidden"
                        )));
                    }
                }
                if tok == "std" && toks.get(idx + 1).copied() == Some("::") {
                    let mut segs = vec!["std".to_string()];
                    let mut cursor = idx + 1;
                    while toks.get(cursor).copied() == Some("::") {
                        if let Some(&next_ident) = toks.get(cursor + 1) {
                            segs.push(next_ident.to_string());
                            cursor += 2;
                        } else {
                            break;
                        }
                    }
                    check_forbidden_path_segments(&segs, scope)?;
                }
            }
            continue;
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            stack.push(child);
        }
    }
    Ok(())
}

/// Validate an entire Rust source module against the cleanroom AST sandbox rules (`0` `unsafe`,
/// `0` `include_str!`/`include_bytes!`/`env!`/`option_env!`, and `0` `std::{process, fs, net}`).
pub fn validate_rust_module_sandbox_ast(rust_source: &str) -> Result<(), CoreProtocolError> {
    use syn::visit::Visit;

    let parsed_file = syn::parse_file(rust_source).map_err(|e| {
        CoreProtocolError::BoundaryViolation(format!("Rust module failed syn::parse_file: {e}"))
    })?;
    let mut visitor = SandboxAstVisitor {
        scope: "module",
        forbid_items: false,
        forbid_todo: false,
        violation: None,
    };
    visitor.visit_file(&parsed_file);
    if let Some(err) = visitor.violation {
        return Err(err);
    }
    scan_cst_macro_token_trees(rust_source, "module", false)
}

/// Validate a candidate hole replacement body via `syn::parse_str::<syn::Block>` and verify that
/// its AST statements contain zero forbidden `syn::Item` declarations, zero un-filled `todo!(...)`
/// macros, zero `unsafe` constructs, zero `include_str!`/`include_bytes!`/`env!`/`option_env!`
/// compile-time host reads, and zero `std::{process, fs, net}` host effects.
pub fn validate_hole_replacement_block_ast(
    target_fn_name: &str,
    body_inner: &str,
) -> Result<(), CoreProtocolError> {
    use syn::visit::Visit;

    let wrapped_block = format!("{{ {body_inner} }}");
    let parsed_block = syn::parse_str::<syn::Block>(&wrapped_block).map_err(|e| {
        CoreProtocolError::BoundaryViolation(format!(
            "replacement body for `{target_fn_name}` failed syn::Block parse: {e}"
        ))
    })?;
    let scope_label = format!("`{target_fn_name}`");
    let mut visitor = SandboxAstVisitor {
        scope: &scope_label,
        forbid_items: true,
        forbid_todo: true,
        violation: None,
    };
    visitor.visit_block(&parsed_block);
    if let Some(err) = visitor.violation {
        return Err(err);
    }
    let wrapped_fn = format!("fn __hole_guard() {wrapped_block}");
    scan_cst_macro_token_trees(&wrapped_fn, &scope_label, true)
}

/// Exoskeleton-safe leaf hole splicer: replaces only the `todo!("...")` macro
/// invocation (or block body) inside `target_fn_name`, validates `new_body_inner` via `syn::Block`,
/// rejects top-level `syn::Item` injection outside the hole, and verifies the resulting file with
/// both `tree-sitter-rust` and `syn::parse_file`.
pub fn splice_rust_todo_hole_body(
    rust_source: &str,
    target_fn_name: &str,
    new_body_inner: &str,
) -> Result<String, CoreProtocolError> {
    let trimmed_body = new_body_inner.trim();
    if trimmed_body.is_empty() {
        return Err(CoreProtocolError::BoundaryViolation(
            "replacement body for todo! hole cannot be empty".to_string(),
        ));
    }
    validate_hole_replacement_block_ast(target_fn_name, trimmed_body)?;

    let clean_target = target_fn_name.trim().trim_matches('`');
    let fn_items = parse_rust_fn_items(rust_source)?;
    let item = fn_items
        .into_iter()
        .find(|f| f.fn_name == clean_target)
        .ok_or_else(|| {
            CoreProtocolError::BoundaryViolation(format!(
                "target function `{clean_target}` not found in module"
            ))
        })?;

    let (replace_start, replace_end) = if let Some((todo_span, _)) = item.todo_macro {
        (todo_span.start(), todo_span.end())
    } else {
        (item.body_open_brace + 1, item.body_close_brace)
    };

    let mut spliced = String::with_capacity(
        rust_source.len() - (replace_end - replace_start) + trimmed_body.len() + 16,
    );
    spliced.push_str(&rust_source[..replace_start]);
    if item.todo_macro.is_some() {
        spliced.push_str(trimmed_body);
    } else {
        spliced.push_str("\n        ");
        spliced.push_str(trimmed_body);
        spliced.push_str("\n    ");
    }
    spliced.push_str(&rust_source[replace_end..]);

    let _ = parse_and_validate_rust_cst_and_ast(&spliced)?;
    Ok(spliced)
}

/// Use [`portia_core::hylo::try_expand_and_collapse`] (`RoseFrame`) to unfold `skeleton_source` into its
/// [`ExtractedRustTodoHole`] leaves, validate each `(fn_name, body_patch)` in isolation, and
/// collapse/splice all verified leaf patches back into `skeleton_source`.
pub fn hylo_octo_merge_rust_holes(
    skeleton_source: &str,
    leaf_patches: &[(String, String)],
) -> Result<String, CoreProtocolError> {
    #[derive(Clone)]
    enum OctoSeed {
        Root {
            skeleton: String,
            patches: Vec<(String, String)>,
        },
        Leaf {
            hole: ExtractedRustTodoHole,
            patch_body: String,
        },
    }

    #[derive(Clone)]
    enum OctoCollapsed {
        Skeleton(String),
        VerifiedPatch { fn_name: String, body: String },
    }

    let out = try_expand_and_collapse::<
        RoseFrame<OctoCollapsed, PartiallyApplied>,
        OctoSeed,
        OctoCollapsed,
        CoreProtocolError,
    >(
        OctoSeed::Root {
            skeleton: skeleton_source.to_string(),
            patches: leaf_patches.to_vec(),
        },
        |seed| match seed {
            OctoSeed::Root { skeleton, patches } => {
                let holes = extract_rust_todo_holes(&skeleton)?;
                let mut children = Vec::with_capacity(patches.len());
                for (fn_name, patch_body) in patches {
                    let clean_name = fn_name.trim().trim_matches('`');
                    let hole = holes
                        .iter()
                        .find(|h| h.fn_name == clean_name)
                        .cloned()
                        .ok_or_else(|| {
                            CoreProtocolError::BoundaryViolation(format!(
                                "octo-merge target hole `{clean_name}` not found in skeleton"
                            ))
                        })?;
                    children.push(OctoSeed::Leaf { hole, patch_body });
                }
                Ok(RoseFrame {
                    label: OctoCollapsed::Skeleton(skeleton),
                    children,
                })
            }
            OctoSeed::Leaf { hole, patch_body } => {
                let _isolated =
                    splice_rust_todo_hole_body(skeleton_source, &hole.fn_name, &patch_body)?;
                Ok(RoseFrame {
                    label: OctoCollapsed::VerifiedPatch {
                        fn_name: hole.fn_name,
                        body: patch_body,
                    },
                    children: Vec::new(),
                })
            }
        },
        |frame| match frame.label {
            OctoCollapsed::VerifiedPatch { fn_name, body } => {
                Ok(OctoCollapsed::VerifiedPatch { fn_name, body })
            }
            OctoCollapsed::Skeleton(mut current_source) => {
                for child in frame.children {
                    if let OctoCollapsed::VerifiedPatch { fn_name, body } = child {
                        current_source =
                            splice_rust_todo_hole_body(&current_source, &fn_name, &body)?;
                    }
                }
                Ok(OctoCollapsed::Skeleton(current_source))
            }
        },
    )?;

    match out {
        OctoCollapsed::Skeleton(merged) => Ok(merged),
        OctoCollapsed::VerifiedPatch { body, .. } => Ok(body),
    }
}
