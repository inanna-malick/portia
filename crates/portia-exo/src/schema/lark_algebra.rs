//! Held-Karp $2^N$ subset-DFA `collapse_frames` catamorphism lowering [`super::ToolSchemaDef`]
//! into key-order-agnostic `.lark` grammars (`ADR-06`).

use super::ToolSchemaDef;
use crate::error::HarnessInternalError;
use crate::types::ExoTool;
use portia_core::GrammarCartridgeSpec;
use serde::{Deserialize, Serialize};

/// Compiled Held-Karp powerset-DFA `.lark` grammar for a single Wave-1 tool's
/// `{"name":"<tool>","args":{...}}` / `{"args":{...},"name":"<tool>"}` wire payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnorderedJsonObjectLark {
    pub tool: ExoTool,
    pub subset_rule_count: usize,
    pub lark_source: String,
}

impl UnorderedJsonObjectLark {
    #[must_use]
    pub fn to_grammar_cartridge_spec(&self) -> GrammarCartridgeSpec {
        GrammarCartridgeSpec::LarkGrammar(self.lark_source.clone())
    }
}

/// Lower `def` via `collapse_frames` into a Held-Karp $2^N$ subset-DFA [`UnorderedJsonObjectLark`].
pub fn compile_tool_unordered_lark(
    _def: &ToolSchemaDef,
) -> Result<UnorderedJsonObjectLark, HarnessInternalError> {
    todo!("@scaffold: Station 2")
}
