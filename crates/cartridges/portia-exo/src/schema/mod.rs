//! `JsonSchemaFrame<A>: recursion::MappableFrame` recursive functor and `SchemaNode` fixpoint
//! powering single-source `13`-channel tool declarations, Held-Karp $2^N$ `.lark` grammars, and
//! `proptest` payload generators (`0` I/O).

pub mod declare_algebra;
pub mod defs;
pub mod lark_algebra;
#[cfg(any(test, feature = "proptest-support"))]
pub mod proptest_support;
pub mod wire_codec;

pub use declare_algebra::{
    render_exo_tool_declare_json, sample_permuted_tool_wire_json, EXO_TOOL_DECLARE_JSON,
};
pub use defs::{all_exo_tool_schemas, exo_tool_schema, is_trivial_verify_cmd};
pub use lark_algebra::{
    compile_fold_fluent_lark, compile_tool_unordered_lark, FoldFluentLark, UnorderedJsonObjectLark,
};
pub use wire_codec::{
    CliFlagArity, CliFlagSpec, CliFlagsSpec, CompiledChannelWire, ConflictPatchSpec, FileLocusSpec,
    FluentChainSpec, JsonObjectCodec, JsonTool, RawCommandSpec, SectionHeaderSpec, ToolsetHList,
    TrailerBlockSpec, TypedChannelTool, UnescapedBodySpec, WireCodecAst, WireFormatCodec,
};

use crate::error::ModelVisibleToolError;
use portia_core::exo::ExoChannel;
use recursion::{Collapsible, MappableFrame};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Named property inside [`JsonSchemaFrame::Object`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectProperty<A> {
    pub name: String,
    pub description: Option<String>,
    pub required: bool,
    pub schema: A,
}

impl<A> ObjectProperty<A> {
    pub fn map_schema<B>(self, mut f: impl FnMut(A) -> B) -> ObjectProperty<B> {
        ObjectProperty {
            name: self.name,
            description: self.description,
            required: self.required,
            schema: f(self.schema),
        }
    }
}

/// Base functor for JSON Schema ASTs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsonSchemaFrame<A> {
    Null,
    ConstString {
        value: String,
    },
    Boolean {
        description: Option<String>,
    },
    Integer {
        minimum: Option<i64>,
        maximum: Option<i64>,
        description: Option<String>,
    },
    String {
        min_length: Option<usize>,
        max_length: Option<usize>,
        pattern: Option<String>,
        enum_values: Option<Vec<String>>,
        description: Option<String>,
    },
    Array {
        items: A,
        min_items: Option<usize>,
        max_items: Option<usize>,
        description: Option<String>,
    },
    Object {
        properties: Vec<ObjectProperty<A>>,
        min_properties: usize,
        additional_properties: bool,
        description: Option<String>,
    },
    AnyOf {
        variants: Vec<A>,
        description: Option<String>,
    },
}

impl MappableFrame for JsonSchemaFrame<recursion::PartiallyApplied> {
    type Frame<X> = JsonSchemaFrame<X>;

    fn map_frame<A, B>(input: Self::Frame<A>, mut f: impl FnMut(A) -> B) -> Self::Frame<B> {
        match input {
            JsonSchemaFrame::Null => JsonSchemaFrame::Null,
            JsonSchemaFrame::ConstString { value } => JsonSchemaFrame::ConstString { value },
            JsonSchemaFrame::Boolean { description } => JsonSchemaFrame::Boolean { description },
            JsonSchemaFrame::Integer {
                minimum,
                maximum,
                description,
            } => JsonSchemaFrame::Integer {
                minimum,
                maximum,
                description,
            },
            JsonSchemaFrame::String {
                min_length,
                max_length,
                pattern,
                enum_values,
                description,
            } => JsonSchemaFrame::String {
                min_length,
                max_length,
                pattern,
                enum_values,
                description,
            },
            JsonSchemaFrame::Array {
                items,
                min_items,
                max_items,
                description,
            } => JsonSchemaFrame::Array {
                items: f(items),
                min_items,
                max_items,
                description,
            },
            JsonSchemaFrame::Object {
                properties,
                min_properties,
                additional_properties,
                description,
            } => JsonSchemaFrame::Object {
                properties: properties
                    .into_iter()
                    .map(|prop| prop.map_schema(&mut f))
                    .collect(),
                min_properties,
                additional_properties,
                description,
            },
            JsonSchemaFrame::AnyOf {
                variants,
                description,
            } => JsonSchemaFrame::AnyOf {
                variants: variants.into_iter().map(f).collect(),
                description,
            },
        }
    }
}

/// Recursive fixpoint over [`JsonSchemaFrame`], collapsible via `recursion::CollapsibleExt::collapse_frames`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaNode(pub Box<JsonSchemaFrame<SchemaNode>>);

impl SchemaNode {
    #[must_use]
    pub fn new(frame: JsonSchemaFrame<Self>) -> Self {
        Self(Box::new(frame))
    }
}

impl Collapsible for &SchemaNode {
    type FrameToken = JsonSchemaFrame<recursion::PartiallyApplied>;

    fn into_frame(self) -> JsonSchemaFrame<Self> {
        match &*self.0 {
            JsonSchemaFrame::Null => JsonSchemaFrame::Null,
            JsonSchemaFrame::ConstString { value } => JsonSchemaFrame::ConstString {
                value: value.clone(),
            },
            JsonSchemaFrame::Boolean { description } => JsonSchemaFrame::Boolean {
                description: description.clone(),
            },
            JsonSchemaFrame::Integer {
                minimum,
                maximum,
                description,
            } => JsonSchemaFrame::Integer {
                minimum: *minimum,
                maximum: *maximum,
                description: description.clone(),
            },
            JsonSchemaFrame::String {
                min_length,
                max_length,
                pattern,
                enum_values,
                description,
            } => JsonSchemaFrame::String {
                min_length: *min_length,
                max_length: *max_length,
                pattern: pattern.clone(),
                enum_values: enum_values.clone(),
                description: description.clone(),
            },
            JsonSchemaFrame::Array {
                items,
                min_items,
                max_items,
                description,
            } => JsonSchemaFrame::Array {
                items,
                min_items: *min_items,
                max_items: *max_items,
                description: description.clone(),
            },
            JsonSchemaFrame::Object {
                properties,
                min_properties,
                additional_properties,
                description,
            } => JsonSchemaFrame::Object {
                properties: properties
                    .iter()
                    .map(|p| ObjectProperty {
                        name: p.name.clone(),
                        description: p.description.clone(),
                        required: p.required,
                        schema: &p.schema,
                    })
                    .collect(),
                min_properties: *min_properties,
                additional_properties: *additional_properties,
                description: description.clone(),
            },
            JsonSchemaFrame::AnyOf {
                variants,
                description,
            } => JsonSchemaFrame::AnyOf {
                variants: variants.iter().collect(),
                description: description.clone(),
            },
        }
    }
}

impl Collapsible for SchemaNode {
    type FrameToken = JsonSchemaFrame<recursion::PartiallyApplied>;

    fn into_frame(self) -> JsonSchemaFrame<Self> {
        *self.0
    }
}

/// Complete single-source tool schema pairing [`ExoChannel`] identity with its argument [`SchemaNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSchemaDef {
    pub channel: ExoChannel,
    pub description: &'static str,
    pub args_schema: SchemaNode,
}

/// Unified single-source contract binding every `ExoChannel` opcode's Byte-0 `tool_declare` entry,
/// Held-Karp $2^N$ `.lark` grammar, strict duplicate-key-rejecting parser, and `proptest` generator.
pub trait ExoToolSpec: Sized {
    const CHANNEL: ExoChannel;
    const DESCRIPTION: &'static str;

    fn args_schema() -> SchemaNode;

    #[must_use]
    fn schema_def() -> ToolSchemaDef {
        ToolSchemaDef {
            channel: Self::CHANNEL,
            description: Self::DESCRIPTION,
            args_schema: Self::args_schema(),
        }
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError>;
}
