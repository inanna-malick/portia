use super::ScenarioBranchNode;
use crate::procedural_sql::{
    ProceduralSqlWorld, PromptContract, ReferenceTurnStep, SqlPromptLexemeScanner, StepDriverEffect,
};
use anyhow::bail;
use portia_core::Mode;
use std::collections::BTreeSet;

impl ScenarioBranchNode {
    /// Bind rewritten display text to the same causal turn. SQL probes, result payloads and
    /// world changes stay with the reconstructed SQLite world.
    pub fn retain_displayed_surfaces(
        &mut self,
        source: &Self,
        original_steps: &[ReferenceTurnStep],
    ) -> bool {
        if self.coord != source.coord
            || self.task_kind != source.task_kind
            || self.reference_steps.len() != original_steps.len()
        {
            return false;
        }
        self.user_prompt.clone_from(&source.user_prompt);
        for (original, replay) in original_steps.iter().zip(&mut self.reference_steps) {
            if original.mode != replay.mode || original.harvest_role != replay.harvest_role {
                return false;
            }
            match (&original.driver_effect, &mut replay.driver_effect) {
                (
                    StepDriverEffect::Execute { ask_reply: a },
                    StepDriverEffect::Execute { ask_reply: b },
                ) if a.as_ref().map(std::mem::discriminant)
                    == b.as_ref().map(std::mem::discriminant) =>
                {
                    b.clone_from(a);
                }
                (
                    StepDriverEffect::InterceptOperatorRevise { operator_note: a },
                    StepDriverEffect::InterceptOperatorRevise { operator_note: b },
                ) => b.clone_from(a),
                (
                    StepDriverEffect::InterceptOperatorVeto,
                    StepDriverEffect::InterceptOperatorVeto,
                )
                | (StepDriverEffect::ChitchatYield, StepDriverEffect::ChitchatYield) => {}
                _ => return false,
            }
            if replay.mode == Mode::Ask {
                replay.payload.clone_from(&original.payload);
            } else if replay.mode.route_tag() == portia_core::RouteTag::ToDatabase
                && replay.payload != original.payload
            {
                return false;
            }
        }
        true
    }

    pub fn validate_disclosure(
        &self,
        world: &ProceduralSqlWorld,
        trimmed: &str,
    ) -> anyhow::Result<()> {
        if self.is_blind_schema() {
            let inv = world.identifier_inventory();
            let all_idents = inv.all_identifiers_lower();
            let disclosed = BTreeSet::new();
            let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                trimmed,
                &all_idents,
                &disclosed,
            );
            if let Some(first) = leaked.first() {
                bail!("blind_schema utterance leaked raw SQL identifier {first:?}: {trimmed:?}");
            }
            let low_prose = trimmed.to_lowercase();
            for spaced_col in inv.columns_lower.iter().filter(|c| c.contains(' ')) {
                if low_prose.contains(&format!("\"{spaced_col}\""))
                    || low_prose.contains(&format!("`{spaced_col}`"))
                {
                    bail!(
                    "blind_schema utterance leaked raw SQL column identifier {spaced_col:?}: {trimmed:?}"
                );
                }
            }
        }

        if !self.prompt_contract.forbidden_literals.is_empty() {
            let forbidden_only = PromptContract {
                required_identifiers: Vec::new(),
                required_literals: Vec::new(),
                forbidden_literals: self.prompt_contract.forbidden_literals.clone(),
                target_cardinality: self.prompt_contract.target_cardinality,
            };
            SqlPromptLexemeScanner::verify_prompt_contract(&forbidden_only, trimmed)
                .map_err(|msg| anyhow::anyhow!("{msg} on {}", self.task_kind.slug()))?;
        }
        Ok(())
    }
}
