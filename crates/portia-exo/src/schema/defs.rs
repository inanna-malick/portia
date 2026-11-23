//! Single-source [`ExoToolSpec`] implementations and [`ToolSchemaDef`] dispatch for all 8 Wave-1
//! `ExoTool`s (`ADR-02`, `ADR-06`, `ADR-13`).

use super::{ExoToolSpec, SchemaNode, ToolSchemaDef};
use crate::error::ModelVisibleToolError;
use crate::types::{
    BashRequest, CommitRequest, EditRequest, ExoTool, FoldRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest,
};
use serde_json::{Map, Value};

impl ExoToolSpec for ReadRequest {
    const TOOL: ExoTool = ExoTool::Read;
    const DESCRIPTION: &'static str = "Read file line range or list directory entries.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for RgRequest {
    const TOOL: ExoTool = ExoTool::Rg;
    const DESCRIPTION: &'static str = "Regex search across workspace files.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for EditRequest {
    const TOOL: ExoTool = ExoTool::Edit;
    const DESCRIPTION: &'static str = "Apply exact old->new text edit or file write.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for BashRequest {
    const TOOL: ExoTool = ExoTool::Bash;
    const DESCRIPTION: &'static str = "Execute shell command (e.g. pytest -q) in workspace.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for FoldRequest {
    const TOOL: ExoTool = ExoTool::Fold;
    const DESCRIPTION: &'static str = "Prune stale context spans via fold retention lenses.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for CommitRequest {
    const TOOL: ExoTool = ExoTool::Commit;
    const DESCRIPTION: &'static str = "Run verify_cmd and seal jj checkpoint.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for RewindRequest {
    const TOOL: ExoTool = ExoTool::Rewind;
    const DESCRIPTION: &'static str =
        "Restore jj workspace to prior checkpoint and crop dead-end turns.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

impl ExoToolSpec for RespondRequest {
    const TOOL: ExoTool = ExoTool::Respond;
    const DESCRIPTION: &'static str =
        "Deliver final verified summary after green pytest or commit.";

    fn args_schema() -> SchemaNode {
        todo!("@scaffold: Station 2")
    }

    fn decode_strict(_args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        todo!("@scaffold: Station 2")
    }
}

/// Return the canonical [`ToolSchemaDef`] for `tool`.
#[must_use]
pub fn wave1_tool_schema(tool: ExoTool) -> ToolSchemaDef {
    match tool {
        ExoTool::Read => ReadRequest::schema_def(),
        ExoTool::Rg => RgRequest::schema_def(),
        ExoTool::Edit => EditRequest::schema_def(),
        ExoTool::Bash => BashRequest::schema_def(),
        ExoTool::Fold => FoldRequest::schema_def(),
        ExoTool::Commit => CommitRequest::schema_def(),
        ExoTool::Rewind => RewindRequest::schema_def(),
        ExoTool::Respond => RespondRequest::schema_def(),
    }
}

/// Return all 8 Wave-1 tool schema definitions in deterministic [`ExoTool::ALL`] order.
#[must_use]
pub fn all_wave1_tool_schemas() -> [ToolSchemaDef; 8] {
    ExoTool::ALL.map(wave1_tool_schema)
}
