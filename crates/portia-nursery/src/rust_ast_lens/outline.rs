//! Compact `[AST ...]` header formatter from `tree-sitter-rust` CST nodes.

use portia_core::CoreProtocolError;

use super::cst_extract::{collect_rust_fn_items_from_cst, parse_and_validate_rust_cst_and_ast};

/// Format a compact, rule-free `[AST ...]` header from a Rust module (`struct`, `enum`, `trait`,
/// `fn`, `#[test] fn`) using `tree-sitter-rust` CST nodes.
pub fn format_rust_ast_outline(
    module_name: &str,
    rust_source: &str,
) -> Result<String, CoreProtocolError> {
    let (tree, _syn_file) = parse_and_validate_rust_cst_and_ast(rust_source)?;
    let root = tree.root_node();

    let mut lines = Vec::new();
    lines.push(format!("[Module `{module_name}`]"));

    for i in 0..root.named_child_count() {
        let Some(node) = root.named_child(i) else {
            continue;
        };
        match node.kind() {
            "struct_item" => {
                let Some(name_node) = node.child_by_field_name("name") else {
                    continue;
                };
                let struct_name = rust_source[name_node.byte_range()].trim();
                let mut fields = Vec::new();
                if let Some(body_node) = node.child_by_field_name("body") {
                    for j in 0..body_node.named_child_count() {
                        if let Some(field_node) = body_node.named_child(j) {
                            if field_node.kind() == "field_declaration" {
                                if let (Some(fname), Some(ftype)) = (
                                    field_node.child_by_field_name("name"),
                                    field_node.child_by_field_name("type"),
                                ) {
                                    fields.push(format!(
                                        "`{}: {}`",
                                        rust_source[fname.byte_range()].trim(),
                                        rust_source[ftype.byte_range()].trim()
                                    ));
                                }
                            }
                        }
                    }
                }
                lines.push(format!("[Struct `{struct_name}` ({})]", fields.join(", ")));
            }
            "enum_item" => {
                let Some(name_node) = node.child_by_field_name("name") else {
                    continue;
                };
                let enum_name = rust_source[name_node.byte_range()].trim();
                let mut variants = Vec::new();
                if let Some(body_node) = node.child_by_field_name("body") {
                    for j in 0..body_node.named_child_count() {
                        if let Some(var_node) = body_node.named_child(j) {
                            if var_node.kind() == "enum_variant" {
                                let v_txt = rust_source[var_node.byte_range()]
                                    .split_whitespace()
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                variants.push(format!("`{v_txt}`"));
                            }
                        }
                    }
                }
                lines.push(format!("[Enum `{enum_name}` ({})]", variants.join(", ")));
            }
            "trait_item" => {
                let Some(name_node) = node.child_by_field_name("name") else {
                    continue;
                };
                let trait_name = rust_source[name_node.byte_range()].trim();
                let mut methods = Vec::new();
                if let Some(body_node) = node.child_by_field_name("body") {
                    for j in 0..body_node.named_child_count() {
                        if let Some(m_node) = body_node.named_child(j) {
                            if m_node.kind() == "function_signature_item"
                                || m_node.kind() == "function_item"
                            {
                                let m_raw = rust_source[m_node.byte_range()]
                                    .trim()
                                    .trim_end_matches(';');
                                let m_clean = m_raw
                                    .split('{')
                                    .next()
                                    .unwrap_or(m_raw)
                                    .split_whitespace()
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                methods.push(format!("`{m_clean}`"));
                            }
                        }
                    }
                }
                lines.push(format!("[Trait `{trait_name}` ({})]", methods.join(", ")));
            }
            _ => {}
        }
    }

    let mut fn_items = Vec::new();
    collect_rust_fn_items_from_cst(root, rust_source, &mut fn_items);
    let mut hole_counter = 0usize;
    for item in fn_items {
        let sig_after_name = item
            .signature
            .find(&item.fn_name)
            .map(|pos| item.signature[pos + item.fn_name.len()..].trim())
            .unwrap_or("");
        let tag = if item.is_test { "TestFn" } else { "Fn" };
        if let Some((_span, intent)) = item.todo_macro {
            let idx = hole_counter;
            hole_counter += 1;
            lines.push(format!(
                "[{tag} `{}`{} [TODO_HOLE #{idx}: \"{intent}\"]]",
                item.fn_name, sig_after_name
            ));
        } else {
            lines.push(format!(
                "[{tag} `{}`{} [IMPLEMENTED]]",
                item.fn_name, sig_after_name
            ));
        }
    }

    Ok(lines.join("\n"))
}
