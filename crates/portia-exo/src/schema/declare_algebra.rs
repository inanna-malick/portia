//! `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`] into Byte-0 `tool_declare`
//! JSON and (`#[cfg(any(test, feature = "proptest-support"))]`) key-permuted `proptest` payload
//! generators.

use super::{all_exo_tool_schemas, JsonSchemaFrame, ToolSchemaDef};
use portia_core::exo::EXO_TOOL_DECLARE_XML;
use recursion::CollapsibleExt;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Canonical Byte-0 `13`-channel `tool_declare` JSON payload.
pub const EXO_TOOL_DECLARE_JSON: &str = EXO_TOOL_DECLARE_XML;

#[derive(Debug, Clone)]
enum DeclareCollapsed {
    Scalar(&'static str),
    Object {
        properties: BTreeMap<String, Value>,
        required: Vec<String>,
    },
}

impl DeclareCollapsed {
    fn into_property_value(self) -> Value {
        match self {
            Self::Scalar(ty) => json!({ "type": ty }),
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
}

fn lower_tool_parameters_json(def: &ToolSchemaDef) -> Value {
    let collapsed =
        (&def.args_schema).collapse_frames(|frame: JsonSchemaFrame<DeclareCollapsed>| match frame {
            JsonSchemaFrame::Null => DeclareCollapsed::Scalar("null"),
            JsonSchemaFrame::ConstString { .. } | JsonSchemaFrame::String { .. } => {
                DeclareCollapsed::Scalar("string")
            }
            JsonSchemaFrame::Boolean { .. } => DeclareCollapsed::Scalar("boolean"),
            JsonSchemaFrame::Integer { .. } => DeclareCollapsed::Scalar("integer"),
            JsonSchemaFrame::Array { .. } => DeclareCollapsed::Scalar("array"),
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
                let mut merged_props: BTreeMap<String, Value> = BTreeMap::new();
                let mut common_required: Option<Vec<String>> = None;
                let mut all_objects = !variants.is_empty();
                for var in variants {
                    match var {
                        DeclareCollapsed::Object {
                            properties,
                            required,
                        } => {
                            for (k, v) in properties {
                                merged_props.entry(k).or_insert(v);
                            }
                            common_required = Some(match common_required {
                                None => required,
                                Some(prev) => prev
                                    .into_iter()
                                    .filter(|k| required.contains(k))
                                    .collect(),
                            });
                        }
                        DeclareCollapsed::Scalar(_) => {
                            all_objects = false;
                        }
                    }
                }
                if all_objects {
                    DeclareCollapsed::Object {
                        properties: merged_props,
                        required: common_required.unwrap_or_default(),
                    }
                } else {
                    DeclareCollapsed::Scalar("string")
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

#[cfg(any(test, feature = "proptest-support"))]
pub fn arbitrary_permuted_tool_wire_json(
    def: &ToolSchemaDef,
) -> proptest::strategy::BoxedStrategy<String> {
    super::proptest_support::arbitrary_permuted_tool_wire_json(def)
}
