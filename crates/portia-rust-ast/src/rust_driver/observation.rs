use portia_core::Mode;
use portia_runtime::{EpisodeObservation, ObservationWireChunk};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RustFnName(pub String);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "message")]
pub enum AstTurnEffect {
    Outline { module: String, outline: String },
    ReadFn { function: String, window: String },
    Spliced(String),
    Terminal(String),
    Clarified(String),
    Vetoed,
    ChatContinuation,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustAstObservation {
    pub event_id: String,
    pub mode: Mode,
    pub effect: AstTurnEffect,
    pub ast_version: u64,
    pub fn_versions: BTreeMap<RustFnName, u64>,
}
impl RustAstObservation {
    pub fn message(&self) -> Option<&str> {
        match &self.effect {
            AstTurnEffect::Outline { outline: msg, .. }
            | AstTurnEffect::ReadFn { window: msg, .. }
            | AstTurnEffect::Spliced(msg)
            | AstTurnEffect::Terminal(msg)
            | AstTurnEffect::Clarified(msg) => Some(msg),
            AstTurnEffect::Vetoed => Some("DENIED"),
            AstTurnEffect::Failed(_) | AstTurnEffect::ChatContinuation => None,
        }
    }
}
impl EpisodeObservation for RustAstObservation {
    fn event_id(&self) -> &str {
        &self.event_id
    }
    fn mode(&self) -> Mode {
        self.mode
    }
    fn is_ok(&self) -> bool {
        !matches!(self.effect, AstTurnEffect::Failed(_))
    }
    fn error_message(&self) -> Option<&str> {
        if let AstTurnEffect::Failed(e) = &self.effect {
            Some(e)
        } else {
            None
        }
    }
    fn rows_affected(&self) -> usize {
        usize::from(self.mode == Mode::Write && self.is_ok())
    }
    fn has_ask_reply(&self) -> bool {
        matches!(
            self.effect,
            AstTurnEffect::Clarified(_) | AstTurnEffect::Vetoed
        )
    }
    fn is_chat_continuation(&self) -> bool {
        matches!(self.effect, AstTurnEffect::ChatContinuation)
    }
    fn format_wire_chunk(
        &self,
    ) -> std::result::Result<ObservationWireChunk, portia_runtime::BoxedEnvError> {
        let body = match &self.effect {
            AstTurnEffect::Failed(error) => {
                serde_json::json!({"status":"ERROR","event_id":self.event_id,"mode":self.mode.as_str(),"error":error})
            }
            AstTurnEffect::Outline { module, outline } => {
                serde_json::json!({"columns":[{"module":module,"ast_outline":outline}],"purpose":"schema_probe","status":"OK"})
            }
            AstTurnEffect::ReadFn { function, window } => {
                serde_json::json!({"purpose":"AST_READ_FN","row_count":1,"rows":[{"fn_name":function,"fn_window":window}],"hint":window,"status":"OK"})
            }
            AstTurnEffect::Spliced(_) => {
                serde_json::json!({"operation":"AST_SPLICE_HOLE","rows_affected":1,"status":"APPLIED"})
            }
            AstTurnEffect::Terminal(_) => serde_json::json!({"status":"OK"}),
            AstTurnEffect::Clarified(answer) => {
                serde_json::json!({"status":"CLARIFIED","clarification":answer})
            }
            AstTurnEffect::Vetoed => {
                serde_json::json!({"status":"REJECTED_BY_OPERATOR","rows_affected":0})
            }
            AstTurnEffect::ChatContinuation => serde_json::json!({"status":"OK"}),
        };
        Ok(ObservationWireChunk::from_tool_response_json(
            self.mode,
            &body.to_string(),
        ))
    }
}
