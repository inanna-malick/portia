//! `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`] into Byte-0 `tool_declare`
//! JSON and (`#[cfg(test)]`) key-permuted `proptest` payload generators (`ADR-06`).

use portia_core::exo::EXO_TOOL_DECLARE_XML;

/// Canonical Byte-0 Wave-1 `tool_declare` JSON payload.
pub const EXO_WAVE1_TOOL_DECLARE_JSON: &str = EXO_TOOL_DECLARE_XML;

/// Lower [`super::all_wave1_tool_schemas`] via `collapse_frames` into the Byte-0 `tool_declare` JSON array.
#[must_use]
pub fn render_wave1_tool_declare_json() -> String {
    todo!("@scaffold: Station 2")
}

#[cfg(test)]
pub fn arbitrary_permuted_tool_wire_json(
    _def: &super::ToolSchemaDef,
) -> proptest::strategy::BoxedStrategy<String> {
    todo!("@scaffold: Station 2")
}
