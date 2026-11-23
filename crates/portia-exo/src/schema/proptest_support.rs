//! Shared adversarial `proptest` leaf strategies and `collapse_frames` key-permuted tool wire
//! generators for `portia-exo` (`ADR-06`, `ADR-15`).
//!
//! Exposes hostile string, `ActorId`, `WorkspaceRelPath`, `LoopSiteCoord`, and permuted tool-wire
//! JSON generators so downstream `Tests_i` worktrees never fall back to sanitized `[a-z0-9_]+` toy inputs.

pub use portia_core::coords::proptest_support::{
    arb_hostile_json_string, arb_hostile_tml_string, arb_loop_site_coord,
};

use super::defs::{TURN_ID_SLUG_PATTERN, WORKSPACE_REL_PATH_PATTERN};
use super::{JsonSchemaFrame, ToolSchemaDef};
use crate::types::{ActorId, TurnId, WorkspaceRelPath};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use recursion::CollapsibleExt;

/// Adversarial valid [`ActorId`] generator covering `"root"`, `-`/`_` boundaries, and nested `/` hierarchies (`ADR-02`, `ADR-15`).
pub fn arb_actor_id() -> BoxedStrategy<ActorId> {
    let seg = "[A-Za-z0-9][A-Za-z0-9_-]{0,11}";
    prop_oneof![
        2 => Just(ActorId::root()),
        5 => proptest::collection::vec(seg, 1..=4).prop_map(|parts| {
            let joined = parts.join("/");
            ActorId::new(joined).unwrap_or_else(|_| ActorId::root())
        }),
    ]
    .boxed()
}

/// Adversarial valid [`WorkspaceRelPath`] generator covering `"."`, nested directories, spaces,
/// punctuation, hidden files, and unicode segments (`ADR-15`).
pub fn arb_workspace_rel_path() -> BoxedStrategy<WorkspaceRelPath> {
    let seg = prop_oneof![
        "[a-zA-Z0-9_-]{1,12}",
        "\\.[a-zA-Z0-9_-]{1,10}",
        "[a-zA-Z0-9]{1,6} [a-zA-Z0-9_-]{1,6}\\.py",
        "mod_[\\u{00e9}\\u{03b1}\\u{03b2}a-z]{1,6}\\.rs",
    ];
    prop_oneof![
        1 => Just(WorkspaceRelPath::root_dot()),
        6 => proptest::collection::vec(seg, 1..=4).prop_map(|parts| {
            let joined = parts.join("/");
            WorkspaceRelPath::new(joined).unwrap_or_else(|_| WorkspaceRelPath::root_dot())
        }),
    ]
    .boxed()
}

#[derive(Debug, Clone)]
enum GeneratedJsonNode {
    Null,
    Bool(bool),
    Int(i64),
    /// `(decoded_string, wire_json_literal)` supporting both `serde_json` escapes and raw `\uXXXX` / surrogate pairs.
    Str {
        decoded: String,
        wire: String,
    },
    Array(Vec<String>),
    Object(String),
}

impl GeneratedJsonNode {
    fn into_wire(self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => if b { "true" } else { "false" }.to_string(),
            Self::Int(n) => n.to_string(),
            Self::Str { wire, .. } => wire,
            Self::Array(items) => format!("[{}]", items.join(",")),
            Self::Object(raw) => raw,
        }
    }
}

fn arb_surrogate_safe_wire_string(nonempty: bool) -> BoxedStrategy<(String, String)> {
    let base = arb_hostile_json_string().prop_map(move |mut s| {
        s.retain(|c| c != '\0');
        if nonempty && s.is_empty() {
            s.push('x');
        }
        let wire = serde_json::to_string(&s).unwrap_or_else(|_| "\"x\"".to_string());
        (s, wire)
    });
    let explicit_hex_escapes = prop_oneof![
        Just((
            "<tag>".to_string(),
            "\"\\u003ctag\\u003e\"".to_string(),
        )),
        Just((
            "rocket:\u{1f680}".to_string(),
            "\"rocket:\\ud83d\\ude80\"".to_string(),
        )),
        Just((
            "<|end_message|>".to_string(),
            "\"<|end_message|>\"".to_string(),
        )),
    ];
    prop_oneof![5 => base, 2 => explicit_hex_escapes].boxed()
}

/// Lower `def` via `collapse_frames` into an adversarial key-permuted outbound JSON wire strategy
/// (`{"name":"<tool>","args": ...}`) covering optional property subsets, key permutations,
/// JSON whitespace variations, hostile `tml_v0` substrings, and valid UTF-16 surrogate pairs (`ADR-06`, `ADR-15`).
pub fn arbitrary_permuted_tool_wire_json(def: &ToolSchemaDef) -> BoxedStrategy<String> {
    let tool_name = def.tool.as_str().to_string();
    let args_strat = (&def.args_schema).collapse_frames(
        |frame: JsonSchemaFrame<BoxedStrategy<GeneratedJsonNode>>| -> BoxedStrategy<GeneratedJsonNode> {
            match frame {
                JsonSchemaFrame::Null => Just(GeneratedJsonNode::Null).boxed(),
                JsonSchemaFrame::ConstString { value } => {
                    let wire = serde_json::to_string(&value).unwrap_or_else(|_| "\"\"".to_string());
                    Just(GeneratedJsonNode::Str {
                        decoded: value,
                        wire,
                    })
                    .boxed()
                }
                JsonSchemaFrame::Boolean { .. } => any::<bool>().prop_map(GeneratedJsonNode::Bool).boxed(),
                JsonSchemaFrame::Integer {
                    minimum, maximum, ..
                } => {
                    let lo = minimum.unwrap_or(-1_000);
                    let hi = maximum.unwrap_or_else(|| lo.saturating_add(10_000));
                    (lo..=hi).prop_map(GeneratedJsonNode::Int).boxed()
                }
                JsonSchemaFrame::String {
                    min_length,
                    pattern,
                    enum_values,
                    ..
                } => {
                    if let Some(vals) = enum_values {
                        proptest::sample::select(vals)
                            .prop_map(|s| {
                                let wire =
                                    serde_json::to_string(&s).unwrap_or_else(|_| "\"\"".to_string());
                                GeneratedJsonNode::Str { decoded: s, wire }
                            })
                            .boxed()
                    } else if let Some(pat) = pattern {
                        if pat == WORKSPACE_REL_PATH_PATTERN {
                            arb_workspace_rel_path()
                                .prop_map(|p| {
                                    let decoded = p.as_str().to_string();
                                    let wire = serde_json::to_string(&decoded)
                                        .unwrap_or_else(|_| "\".\"".to_string());
                                    GeneratedJsonNode::Str { decoded, wire }
                                })
                                .boxed()
                        } else if pat == TURN_ID_SLUG_PATTERN {
                            (0u32..500)
                                .prop_map(|idx| {
                                    let decoded = TurnId(idx).to_slug();
                                    let wire = format!("\"{decoded}\"");
                                    GeneratedJsonNode::Str { decoded, wire }
                                })
                                .boxed()
                        } else {
                            arb_surrogate_safe_wire_string(true)
                                .prop_map(|(decoded, wire)| GeneratedJsonNode::Str { decoded, wire })
                                .boxed()
                        }
                    } else {
                        let nonempty = min_length.unwrap_or(0) >= 1;
                        arb_surrogate_safe_wire_string(nonempty)
                            .prop_map(|(decoded, wire)| GeneratedJsonNode::Str { decoded, wire })
                            .boxed()
                    }
                }
                JsonSchemaFrame::Array {
                    items, min_items, ..
                } => {
                    let lo = min_items.unwrap_or(0);
                    let hi = (lo + 3).max(1);
                    proptest::collection::vec(items, lo..=hi)
                        .prop_map(|vals| {
                            GeneratedJsonNode::Array(
                                vals.into_iter().map(GeneratedJsonNode::into_wire).collect(),
                            )
                        })
                        .boxed()
                }
                JsonSchemaFrame::Object {
                    properties,
                    min_properties,
                    ..
                } => {
                    let n = properties.len();
                    let prop_names: Vec<String> =
                        properties.iter().map(|p| p.name.clone()).collect();
                    let required_flags: Vec<bool> =
                        properties.iter().map(|p| p.required).collect();
                    let value_strats: Vec<BoxedStrategy<GeneratedJsonNode>> =
                        properties.into_iter().map(|p| p.schema).collect();
                    let include_flags = proptest::collection::vec(any::<bool>(), n);
                    let ws_choice = prop::sample::select(vec!["", " ", "\n  "]);

                    (value_strats, include_flags, any::<u64>(), ws_choice)
                        .prop_map(move |(mut vals, inc, perm_seed, ws)| {
                            let mut active_indices: Vec<usize> = (0..n)
                                .filter(|&i| required_flags[i] || inc[i])
                                .collect();
                            for candidate in 0..n {
                                if active_indices.len() >= min_properties {
                                    break;
                                }
                                if !active_indices.contains(&candidate) {
                                    active_indices.push(candidate);
                                }
                            }

                            // Maintain domain cross-field invariants (`lo <= hi` and `old != new`).
                            if let (Some(lo_i), Some(hi_i)) = (
                                prop_names.iter().position(|k| k == "lo"),
                                prop_names.iter().position(|k| k == "hi"),
                            ) {
                                if active_indices.contains(&lo_i) && active_indices.contains(&hi_i)
                                {
                                    if let (
                                        GeneratedJsonNode::Int(lo_v),
                                        GeneratedJsonNode::Int(hi_v),
                                    ) = (&vals[lo_i], &vals[hi_i])
                                    {
                                        if lo_v > hi_v {
                                            vals.swap(lo_i, hi_i);
                                        }
                                    }
                                }
                            }
                            if let (Some(old_i), Some(new_i)) = (
                                prop_names.iter().position(|k| k == "old"),
                                prop_names.iter().position(|k| k == "new"),
                            ) {
                                if let (
                                    GeneratedJsonNode::Str {
                                        decoded: old_s, ..
                                    },
                                    GeneratedJsonNode::Str {
                                        decoded: new_s, ..
                                    },
                                ) = (&vals[old_i], &vals[new_i])
                                {
                                    if old_s == new_s {
                                        let updated = format!("{new_s}_edited");
                                        let wire = serde_json::to_string(&updated)
                                            .unwrap_or_else(|_| "\"_edited\"".to_string());
                                        vals[new_i] = GeneratedJsonNode::Str {
                                            decoded: updated,
                                            wire,
                                        };
                                    }
                                }
                            }

                            // Deterministic Fisher-Yates shuffle driven by `perm_seed`.
                            let mut state = perm_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                            for idx in (1..active_indices.len()).rev() {
                                state ^= state >> 12;
                                state ^= state << 25;
                                state ^= state >> 27;
                                let pick =
                                    (state.wrapping_mul(0x2545_f491_4f6c_dd1d) as usize) % (idx + 1);
                                active_indices.swap(idx, pick);
                            }

                            let mut pairs = Vec::with_capacity(active_indices.len());
                            let mut maybe_vals: Vec<Option<GeneratedJsonNode>> =
                                vals.into_iter().map(Some).collect();
                            for idx in active_indices {
                                if let Some(val_node) = maybe_vals[idx].take() {
                                    let key_wire = serde_json::to_string(&prop_names[idx])
                                        .unwrap_or_else(|_| "\"k\"".to_string());
                                    pairs.push(format!(
                                        "{ws}{key_wire}:{ws}{}",
                                        val_node.into_wire()
                                    ));
                                }
                            }
                            GeneratedJsonNode::Object(format!("{{{pairs_joined}{ws}}}", pairs_joined = pairs.join(",")))
                        })
                        .boxed()
                }
                JsonSchemaFrame::AnyOf { variants, .. } => {
                    proptest::strategy::Union::new(variants).boxed()
                }
            }
        },
    );

    (args_strat, prop::sample::select(vec!["", " "]))
        .prop_map(move |(args_node, outer_ws)| {
            format!(
                "{{\"name\":\"{tool_name}\",\"args\":{outer_ws}{}}}",
                args_node.into_wire()
            )
        })
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automaton::parse_tool_invoke_json;
    use crate::schema::declare_algebra::{
        arbitrary_permuted_tool_wire_json as declare_arb_wire, render_wave1_tool_declare_json,
        EXO_WAVE1_TOOL_DECLARE_JSON,
    };
    use crate::schema::all_wave1_tool_schemas;

    #[test]
    fn wave1_declare_json_matches_canonical_byte0_const() {
        assert_eq!(render_wave1_tool_declare_json(), EXO_WAVE1_TOOL_DECLARE_JSON);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_actor_id_and_rel_path_bijections_hold(
            actor in arb_actor_id(),
            rel in arb_workspace_rel_path(),
        ) {
            let bookmark = actor.to_jj_bookmark();
            prop_assert_eq!(ActorId::from_jj_bookmark(&bookmark), Ok(actor.clone()));
            let slug = actor.to_workspace_slug();
            prop_assert_eq!(ActorId::from_workspace_slug(&slug), Ok(actor));
            prop_assert_eq!(WorkspaceRelPath::new(rel.as_str()), Ok(rel));
        }

        #[test]
        fn prop_schema_collapsed_permuted_wire_decodes_strictly(
            wire in proptest::strategy::Union::new(
                all_wave1_tool_schemas()
                    .iter()
                    .map(declare_arb_wire)
                    .collect::<Vec<_>>()
            )
        ) {
            prop_assert!(parse_tool_invoke_json(&wire).is_ok(), "rejected wire: {wire}");
        }
    }
}
