//! `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`] into Byte-0 `tool_declare`
//! JSON and (`#[cfg(any(test, feature = "proptest-support"))]`) key-permuted `proptest` payload
//! generators.

use super::defs::{
    is_trivial_verify_cmd, ACTOR_ID_PATTERN, REASONING_EFFORT_WIRE_PATTERN, TURN_ID_SLUG_PATTERN,
    WORKSPACE_REL_PATH_PATTERN,
};
use super::{all_exo_tool_schemas, JsonSchemaFrame, ToolSchemaDef};
use crate::types::TurnId;
use portia_core::exo::{ExoChannel, EXO_TOOL_DECLARE_XML};
use recursion::CollapsibleExt;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Canonical Byte-0 `13`-channel `tool_declare` JSON payload.
pub const EXO_TOOL_DECLARE_JSON: &str = EXO_TOOL_DECLARE_XML;

#[derive(Debug, Clone)]
enum DeclareCollapsed {
    Value(Value),
    Object {
        properties: BTreeMap<String, Value>,
        required: Vec<String>,
    },
}

impl DeclareCollapsed {
    fn into_property_value(self) -> Value {
        match self {
            Self::Value(val) => val,
            Self::Object {
                properties,
                required,
            } => Self::build_object_json(properties, required),
        }
    }

    fn build_object_json(properties: BTreeMap<String, Value>, required: Vec<String>) -> Value {
        let mut props_map = Map::new();
        for (k, v) in properties {
            props_map.insert(k, v);
        }
        let mut obj = Map::new();
        obj.insert("properties".to_string(), Value::Object(props_map));
        if !required.is_empty() {
            obj.insert(
                "required".to_string(),
                Value::Array(required.into_iter().map(Value::String).collect()),
            );
        }
        obj.insert("type".to_string(), Value::String("object".to_string()));
        Value::Object(obj)
    }

    fn merge_object_variants(variants: Vec<DeclareCollapsed>) -> (BTreeMap<String, Value>, Vec<String>) {
        let mut merged_props: BTreeMap<String, Value> = BTreeMap::new();
        let mut common_required: Option<Vec<String>> = None;
        for var in variants {
            if let DeclareCollapsed::Object {
                properties,
                required,
            } = var
            {
                for (k, v) in properties {
                    merged_props
                        .entry(k)
                        .and_modify(|existing| {
                            if let (Some(ex_arr), Some(new_arr)) = (
                                existing.get_mut("enum").and_then(Value::as_array_mut),
                                v.get("enum").and_then(Value::as_array),
                            ) {
                                for item in new_arr {
                                    if !ex_arr.contains(item) {
                                        ex_arr.push(item.clone());
                                    }
                                }
                            }
                        })
                        .or_insert(v);
                }
                common_required = Some(match common_required {
                    None => required,
                    Some(prev) => prev
                        .into_iter()
                        .filter(|k| required.contains(k))
                        .collect(),
                });
            }
        }
        (merged_props, common_required.unwrap_or_default())
    }
}

fn lower_tool_parameters_json(def: &ToolSchemaDef) -> Value {
    if def.channel == ExoChannel::Fold {
        return json!({
            "description": "Plain-text fold script (ctx.keep_goal()...build() or del ctx.t0..=t2); emit script directly without JSON wrapper.",
            "type": "string"
        });
    }
    let collapsed =
        (&def.args_schema).collapse_frames(|frame: JsonSchemaFrame<DeclareCollapsed>| match frame {
            JsonSchemaFrame::Null => DeclareCollapsed::Value(json!({ "type": "null" })),
            JsonSchemaFrame::ConstString { value } => {
                DeclareCollapsed::Value(json!({ "enum": [value], "type": "string" }))
            }
            JsonSchemaFrame::String { enum_values, .. } => match enum_values {
                Some(vals) if !vals.is_empty() => {
                    DeclareCollapsed::Value(json!({ "enum": vals, "type": "string" }))
                }
                Some(_) | None => DeclareCollapsed::Value(json!({ "type": "string" })),
            },
            JsonSchemaFrame::Boolean { .. } => {
                DeclareCollapsed::Value(json!({ "type": "boolean" }))
            }
            JsonSchemaFrame::Integer { .. } => {
                DeclareCollapsed::Value(json!({ "type": "integer" }))
            }
            JsonSchemaFrame::Array { items, .. } => DeclareCollapsed::Value(json!({
                "items": items.into_property_value(),
                "type": "array"
            })),
            JsonSchemaFrame::Object { properties, .. } => {
                let mut prop_map = BTreeMap::new();
                let mut req_list = Vec::new();
                for prop in properties {
                    if prop.required {
                        req_list.push(prop.name.clone());
                    }
                    prop_map.insert(prop.name, prop.schema.into_property_value());
                }
                DeclareCollapsed::Object {
                    properties: prop_map,
                    required: req_list,
                }
            }
            JsonSchemaFrame::AnyOf { variants, .. } => {
                let all_objects = !variants.is_empty()
                    && variants
                        .iter()
                        .all(|v| matches!(v, DeclareCollapsed::Object { .. }));
                if all_objects {
                    let (properties, required) = DeclareCollapsed::merge_object_variants(variants);
                    DeclareCollapsed::Object {
                        properties,
                        required,
                    }
                } else {
                    let mut collapsed_variants: Vec<Value> = Vec::new();
                    let mut obj_variants: Vec<DeclareCollapsed> = Vec::new();
                    for var in variants {
                        match var {
                            obj @ DeclareCollapsed::Object { .. } => obj_variants.push(obj),
                            DeclareCollapsed::Value(v) => collapsed_variants.push(v),
                        }
                    }
                    if !obj_variants.is_empty() {
                        let (properties, required) =
                            DeclareCollapsed::merge_object_variants(obj_variants);
                        collapsed_variants
                            .push(DeclareCollapsed::build_object_json(properties, required));
                    }
                    DeclareCollapsed::Value(json!({ "anyOf": collapsed_variants }))
                }
            }
        });
    collapsed.into_property_value()
}

/// Lower [`super::all_exo_tool_schemas`] via `collapse_frames` into the Byte-0 `tool_declare` JSON array.
#[must_use]
pub fn render_exo_tool_declare_json() -> String {
    let mut schemas = all_exo_tool_schemas();
    schemas.sort_by_key(|def| def.channel.as_str());
    let entries: Vec<Value> = schemas
        .iter()
        .map(|def| {
            let params = lower_tool_parameters_json(def);
            let mut entry = Map::new();
            entry.insert(
                "description".to_string(),
                Value::String(def.description.to_string()),
            );
            entry.insert(
                "name".to_string(),
                Value::String(def.channel.as_str().to_string()),
            );
            entry.insert("parameters".to_string(), params);
            entry.insert("type".to_string(), Value::String("function".to_string()));
            Value::Object(entry)
        })
        .collect();
    serde_json::to_string(&Value::Array(entries)).unwrap_or_else(|_| "[]".to_string())
}

#[derive(Debug, Clone)]
enum SampledJsonNode {
    Null,
    Bool(bool),
    Int(i64),
    Str { decoded: String, wire: String },
    Array(Vec<String>),
    Object(String),
}

impl SampledJsonNode {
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

fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn sample_wire_string(state: &mut u64, pool: &[String], nonempty: bool) -> (String, String) {
    match splitmix_next(state) % 7 {
        0 => (
            "<tag>".to_string(),
            "\"\\u003ctag\\u003e\"".to_string(),
        ),
        1 => (
            "rocket:\u{1f680}".to_string(),
            "\"rocket:\\ud83d\\ude80\"".to_string(),
        ),
        2 => (
            "<|end_message|>".to_string(),
            "\"<|end_message|>\"".to_string(),
        ),
        _ => {
            let mut s = if pool.is_empty() {
                format!("s_{}", splitmix_next(state) % 997)
            } else {
                let idx = (splitmix_next(state) as usize) % pool.len();
                pool[idx].clone()
            };
            s.retain(|c| c != '\0');
            if nonempty && s.trim().is_empty() {
                s.push('x');
            }
            let wire = serde_json::to_string(&s).unwrap_or_else(|_| "\"x\"".to_string());
            (s, wire)
        }
    }
}

fn sample_rel_path_wire(state: &mut u64) -> (String, String) {
    const SAMPLES: &[&str] = &[
        ".",
        "src/lib.rs",
        ".hidden/cfg.json",
        "pkg/mod_\u{03b1}.rs",
        "sub dir/test_a.py",
    ];
    let base = SAMPLES[(splitmix_next(state) as usize) % SAMPLES.len()];
    let shaped = match (base, splitmix_next(state) % 4) {
        (".", 1) => "./".to_string(),
        (".", _) => ".".to_string(),
        (s, 1) => format!("./{s}"),
        (s, 2) => format!("{s}/"),
        (s, 3) => format!("./{s}/"),
        (s, _) => s.to_string(),
    };
    let wire = serde_json::to_string(&shaped).unwrap_or_else(|_| "\".\"".to_string());
    (base.to_string(), wire)
}

type NodeSampler<'a> = Box<dyn Fn(&mut u64, &'a [String]) -> SampledJsonNode + 'a>;

/// Deterministic `collapse_frames` catamorphism sampling adversarial key-permuted direct JSON
/// tool wire payloads (`{...}`, optional `null` fields, `./` & trailing `/` paths, `OwnedPathSet`
/// `anyOf` variants, and valid UTF-16 surrogate pairs) from `(seed, hostile_pool)`.
#[must_use]
pub fn sample_permuted_tool_wire_json(
    def: &ToolSchemaDef,
    seed: u64,
    hostile_pool: &[String],
) -> String {
    let sampler: NodeSampler<'_> = (&def.args_schema).collapse_frames(
        |frame: JsonSchemaFrame<NodeSampler<'_>>| -> NodeSampler<'_> {
            match frame {
                JsonSchemaFrame::Null => Box::new(|_, _| SampledJsonNode::Null),
                JsonSchemaFrame::ConstString { value } => Box::new(move |_, _| {
                    let wire = serde_json::to_string(&value).unwrap_or_else(|_| "\"\"".to_string());
                    SampledJsonNode::Str {
                        decoded: value.clone(),
                        wire,
                    }
                }),
                JsonSchemaFrame::Boolean { .. } => {
                    Box::new(|rng, _| SampledJsonNode::Bool(splitmix_next(rng) & 1 == 1))
                }
                JsonSchemaFrame::Integer {
                    minimum, maximum, ..
                } => Box::new(move |rng, _| {
                    let lo = minimum.unwrap_or(-1_000);
                    let hi = maximum.unwrap_or_else(|| lo.saturating_add(10_000));
                    let span = (hi.saturating_sub(lo) as u64).saturating_add(1).max(1);
                    let val = lo.saturating_add((splitmix_next(rng) % span) as i64);
                    SampledJsonNode::Int(val)
                }),
                JsonSchemaFrame::String {
                    min_length,
                    pattern,
                    enum_values,
                    ..
                } => Box::new(move |rng, pool| {
                    if let Some(ref vals) = enum_values {
                        let s = if vals.is_empty() {
                            String::new()
                        } else {
                            vals[(splitmix_next(rng) as usize) % vals.len()].clone()
                        };
                        let wire = serde_json::to_string(&s).unwrap_or_else(|_| "\"\"".to_string());
                        SampledJsonNode::Str { decoded: s, wire }
                    } else if let Some(ref pat) = pattern {
                        if pat == WORKSPACE_REL_PATH_PATTERN {
                            let (decoded, wire) = sample_rel_path_wire(rng);
                            SampledJsonNode::Str { decoded, wire }
                        } else if pat == TURN_ID_SLUG_PATTERN {
                            let decoded = TurnId((splitmix_next(rng) % 500) as u32).to_slug();
                            let wire = format!("\"{decoded}\"");
                            SampledJsonNode::Str { decoded, wire }
                        } else if pat == ACTOR_ID_PATTERN {
                            let a = splitmix_next(rng) % 1_000_000;
                            let b = splitmix_next(rng) % 1_000_000;
                            let decoded = format!("impl_{a}/sub-{b}");
                            let wire = format!("\"{decoded}\"");
                            SampledJsonNode::Str { decoded, wire }
                        } else if pat == REASONING_EFFORT_WIRE_PATTERN {
                            const EFFORT_SAMPLES: &[&str] =
                                &["none", "low", "0.2", "0.95", "xhigh"];
                            let decoded = EFFORT_SAMPLES
                                [(splitmix_next(rng) as usize) % EFFORT_SAMPLES.len()]
                            .to_string();
                            let wire = format!("\"{decoded}\"");
                            SampledJsonNode::Str { decoded, wire }
                        } else {
                            let (decoded, wire) = sample_wire_string(rng, pool, true);
                            SampledJsonNode::Str { decoded, wire }
                        }
                    } else {
                        let nonempty = min_length.unwrap_or(0) >= 1;
                        let (decoded, wire) = sample_wire_string(rng, pool, nonempty);
                        SampledJsonNode::Str { decoded, wire }
                    }
                }),
                JsonSchemaFrame::Array {
                    items, min_items, ..
                } => Box::new(move |rng, pool| {
                    let lo = min_items.unwrap_or(0);
                    let len = lo + ((splitmix_next(rng) as usize) % 3);
                    let mut out = Vec::with_capacity(len);
                    for _ in 0..len {
                        out.push(items(rng, pool).into_wire());
                    }
                    SampledJsonNode::Array(out)
                }),
                JsonSchemaFrame::Object {
                    properties,
                    min_properties,
                    ..
                } => Box::new(move |rng, pool| {
                    let n = properties.len();
                    let mut vals = Vec::with_capacity(n);
                    let mut active_indices = Vec::with_capacity(n);
                    for (i, p) in properties.iter().enumerate() {
                        let draw = splitmix_next(rng) % 5;
                        let mut node = (p.schema)(rng, pool);
                        if matches!(
                            (def.channel, p.name.as_str()),
                            (ExoChannel::Fold, "script") | (ExoChannel::Fork, "boot_trim_script")
                        ) {
                            if let SampledJsonNode::Str { decoded, wire } = &mut node {
                                *decoded = format!("ctx.h2('Notes', {wire}).build()");
                                *wire = Value::String(decoded.clone()).to_string();
                            }
                        }
                        if p.required || draw >= 2 {
                            if !p.required && draw == 4 {
                                node = SampledJsonNode::Null;
                            }
                            active_indices.push(i);
                        }
                        vals.push(node);
                    }
                    for candidate in 0..n {
                        if active_indices.len() >= min_properties {
                            break;
                        }
                        if !active_indices.contains(&candidate) {
                            active_indices.push(candidate);
                        }
                    }

                    if let (Some(lo_i), Some(hi_i)) = (
                        properties.iter().position(|p| p.name == "lo"),
                        properties.iter().position(|p| p.name == "hi"),
                    ) {
                        if active_indices.contains(&lo_i) && active_indices.contains(&hi_i) {
                            if let (SampledJsonNode::Int(lo_v), SampledJsonNode::Int(hi_v)) =
                                (&vals[lo_i], &vals[hi_i])
                            {
                                if lo_v > hi_v {
                                    vals.swap(lo_i, hi_i);
                                }
                            }
                        }
                    }
                    if let (Some(old_i), Some(new_i)) = (
                        properties.iter().position(|p| p.name == "old"),
                        properties.iter().position(|p| p.name == "new"),
                    ) {
                        if let (
                            SampledJsonNode::Str { decoded: old_s, .. },
                            SampledJsonNode::Str { decoded: new_s, .. },
                        ) = (&vals[old_i], &vals[new_i])
                        {
                            if old_s == new_s {
                                let updated = format!("{new_s}_edited");
                                let wire = serde_json::to_string(&updated)
                                    .unwrap_or_else(|_| "\"_edited\"".to_string());
                                vals[new_i] = SampledJsonNode::Str {
                                    decoded: updated,
                                    wire,
                                };
                            }
                        }
                    }
                    // `cached_clone` children inherit the parent `Thinking effort level:` from the
                    // cloned Byte-0 KV prefix, so an explicit `effort` there is a strict decode error.
                    if let (Some(bm_i), Some(eff_i)) = (
                        properties.iter().position(|p| p.name == "boot_mode"),
                        properties.iter().position(|p| p.name == "effort"),
                    ) {
                        let cached_clone = matches!(
                            &vals[bm_i],
                            SampledJsonNode::Object(raw) if raw.contains("cached_clone")
                        );
                        if cached_clone {
                            active_indices.retain(|&idx| idx != eff_i);
                        }
                    }
                    if let Some(vc_i) = properties.iter().position(|p| p.name == "verify_cmd") {
                        if let SampledJsonNode::Array(ref mut items) = vals[vc_i] {
                            let decoded_argv: Vec<String> = items
                                .iter()
                                .filter_map(|w| serde_json::from_str::<String>(w).ok())
                                .collect();
                            if is_trivial_verify_cmd(&decoded_argv) {
                                if let Some(first) = items.first_mut() {
                                    *first = "\"pytest\"".to_string();
                                } else {
                                    items.push("\"pytest\"".to_string());
                                }
                            }
                        }
                    }

                    for idx in (1..active_indices.len()).rev() {
                        let pick = (splitmix_next(rng) as usize) % (idx + 1);
                        active_indices.swap(idx, pick);
                    }
                    let ws = match splitmix_next(rng) % 3 {
                        0 => "",
                        1 => " ",
                        _ => "\n  ",
                    };
                    let mut maybe_vals: Vec<Option<SampledJsonNode>> =
                        vals.into_iter().map(Some).collect();
                    let mut pairs = Vec::with_capacity(active_indices.len());
                    for idx in active_indices {
                        if let Some(val_node) = maybe_vals[idx].take() {
                            let key_wire = serde_json::to_string(&properties[idx].name)
                                .unwrap_or_else(|_| "\"k\"".to_string());
                            pairs.push(format!("{ws}{key_wire}:{ws}{}", val_node.into_wire()));
                        }
                    }
                    SampledJsonNode::Object(format!("{{{joined}{ws}}}", joined = pairs.join(",")))
                }),
                JsonSchemaFrame::AnyOf { variants, .. } => Box::new(move |rng, pool| {
                    if variants.is_empty() {
                        SampledJsonNode::Null
                    } else {
                        let idx = (splitmix_next(rng) as usize) % variants.len();
                        variants[idx](rng, pool)
                    }
                }),
            }
        },
    );

    let mut rng = seed;
    let body = sampler(&mut rng, hostile_pool).into_wire();
    if splitmix_next(&mut rng) & 1 == 1 {
        format!(" {body}")
    } else {
        body
    }
}

#[cfg(any(test, feature = "proptest-support"))]
pub fn arbitrary_permuted_tool_wire_json(
    def: &ToolSchemaDef,
) -> proptest::strategy::BoxedStrategy<String> {
    super::proptest_support::arbitrary_permuted_tool_wire_json(def)
}
