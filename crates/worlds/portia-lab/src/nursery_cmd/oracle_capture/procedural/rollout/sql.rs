use super::{
    EvidenceTurn, LiveSqlSessionDriver, PublicRoomEvidence, Result, RolloutCorrection,
    ScenarioBranchNode, ScenarioBranchTree,
};
use crate::nursery_cmd::scenario_tree::CompactNodeTranscriptTurn;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(super) fn correction(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    driver: &LiveSqlSessionDriver,
    pre_sqlite: &Path,
    inherited: &[PublicRoomEvidence],
    earlier: &[EvidenceTurn],
    turn: &CompactNodeTranscriptTurn,
    next: Option<&CompactNodeTranscriptTurn>,
    payload: &str,
) -> Result<Option<RolloutCorrection>> {
    if turn.action.text().trim() != payload.trim() || turn.operator_reply.is_some() {
        return Ok(None);
    }
    let observed = EvidenceTurn::from_recorded(turn.action.clone(), &turn.observation);
    Ok(
        portia_nursery::procedural_sql::verified_sql_payload_correction(
            tree,
            node,
            driver,
            pre_sqlite,
            inherited,
            earlier,
            &observed,
            next.map(|next| &next.action),
        )?
        .map(|(reference, property)| RolloutCorrection {
            reference_payload: reference.to_owned(),
            property: property.to_owned(),
        }),
    )
}
