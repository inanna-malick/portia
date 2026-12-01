//! Token readouts authored for Qwen SQL recipes. Spaces and newlines are part of a piece.

use super::LoweredSqlCircuitPlan;
use anyhow::{anyhow, ensure, Context, Result};
use portia_core::{bpe::PLAN_NEWLINE_FAMILY, TokenId};
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Clone, Copy)]
pub(super) struct Piece {
    pub id: TokenId,
    text: &'static str,
}

const fn piece(id: u32, text: &'static str) -> Piece {
    Piece {
        id: TokenId::new(id),
        text,
    }
}

pub(super) struct Contrast {
    pub promote: Piece,
    suppress: &'static [Piece],
}

impl Contrast {
    pub(super) fn suppress_ids(&self) -> Vec<TokenId> {
        self.suppress.iter().map(|p| p.id).collect()
    }
}

const SPACE_I: Piece = piece(353, " I");
const CONFIRM: Piece = piece(32_451, " Confirm");
pub(super) const PLAN_ABSTAIN: Contrast = Contrast {
    promote: piece(216_473, " Abst"),
    suppress: &[
        SPACE_I,
        piece(561, " The"),
        piece(39_424, " Proceed"),
        piece(2_488, " Set"),
        piece(5_376, " Update"),
        CONFIRM,
    ],
};
pub(super) const PAYLOAD_ABSTAIN: Contrast = Contrast {
    promote: piece(760, "The"),
    suppress: &[piece(4_703, "SELECT"), WRITE_OPENERS[0], WRITE_OPENERS[1], WRITE_OPENERS[2]],
};
pub(super) const RESULT_ROWS: Contrast = Contrast {
    promote: piece(6_761, " rows"),
    suppress: &[piece(4_147, " empty")],
};
pub(super) const READONLY_RETURN: Contrast = Contrast {
    promote: piece(3_301, " Return"),
    suppress: &[CONFIRM, piece(24_624, " Verify"), SPACE_I],
};
pub(super) const WRITE_OPENERS: [Piece; 3] = [
    piece(8_966, "UPDATE"),
    piece(12_334, "INSERT"),
    piece(14_011, "DELETE"),
];
pub(super) const NEWLINES: [Piece; 3] = [
    piece(PLAN_NEWLINE_FAMILY[0], "\n"),
    piece(PLAN_NEWLINE_FAMILY[1], "\n\n"),
    piece(PLAN_NEWLINE_FAMILY[2], " \n"),
];

// Older captures retain these authored readouts for the refusal and explicit JSON result forms.
const HISTORICAL: [Piece; 9] = [
    piece(238_998, "Abst"),
    piece(40, "I"),
    piece(5_328, "Please"),
    piece(1_591, "Set"),
    piece(4_149, "Update"),
    piece(16_928, "Cannot"),
    piece(64_331, "\":[{\""),
    piece(8_631, "\":["),
    piece(763, "\":"),
];

fn authored_piece(id: TokenId) -> Option<Piece> {
    [PLAN_ABSTAIN, PAYLOAD_ABSTAIN, RESULT_ROWS, READONLY_RETURN]
        .into_iter()
        .flat_map(|c| std::iter::once(c.promote).chain(c.suppress.iter().copied()))
        .chain(WRITE_OPENERS)
        .chain(NEWLINES)
        .chain(HISTORICAL)
        .find(|p| p.id == id)
}

fn verify_piece(tokenizer: &Tokenizer, id: u32, expected: &str) -> Result<()> {
    let observed = tokenizer
        .decode(&[id], false)
        .map_err(|e| anyhow!("decoding token {id}: {e}"))?;
    ensure!(
        observed == expected,
        "token {id}: expected {expected:?}, decoded {observed:?}"
    );
    Ok(())
}

/// Verify the tokenizer against the effective SQL plan before publishing its readouts.
pub fn verify_sql_plan_tokenizer(plan: &LoweredSqlCircuitPlan, path: &Path) -> Result<()> {
    let bytes = safetensors_surgeon::read_checkpoint_tokenizer(path)?;
    let tokenizer = Tokenizer::from_bytes(bytes)
        .map_err(|e| anyhow!("loading SQL plan tokenizer {}: {e}", path.display()))?;
    let verify_id = |id: TokenId| -> Result<()> {
        let piece = authored_piece(id)
            .with_context(|| format!("no authored SQL spelling for token {id}"))?;
        verify_piece(&tokenizer, id.get(), piece.text)
    };

    for ledge in plan
        .shared_induction_ledges
        .iter()
        .chain(&plan.step_zero_induction_ledges)
    {
        for &id in std::iter::once(&ledge.promote_token_id).chain(&ledge.suppress_token_ids) {
            verify_id(id).with_context(|| format!("induction ledge {:?}", ledge.name))?;
        }
    }
    for (name, diode) in [
        (
            "result_array_open_diode",
            &plan.payload_diodes.result_array_open_diode,
        ),
        (
            "readonly_plan_step0_diode",
            &plan.payload_diodes.readonly_plan_step0_diode,
        ),
    ] {
        if let Some(diode) = diode {
            for &id in std::iter::once(&diode.promote_token_id).chain(&diode.suppress_token_ids) {
                verify_id(id).context(name)?;
            }
        }
    }
    let period = &plan.sentence_period_diode;
    for &id in std::iter::once(&period.promote_token_id).chain(&period.newline_family_token_ids) {
        verify_id(id).context("sentence_period_diode")?;
    }
    for opener in WRITE_OPENERS {
        verify_id(opener.id).context("payload_write_opener")?;
    }
    if plan.payload_diodes.include_closers {
        verify_id(NEWLINES[0].id).context("payload closer")?;
    }

    for obligation in &plan.step_zero_obligation_diodes {
        for text in
            std::iter::once(&obligation.promote_starter).chain(&obligation.suppress_starters)
        {
            let encoding = tokenizer.encode(text.as_str(), false).map_err(|e| {
                anyhow!(
                    "encoding SQL starter {text:?} for {}: {e}",
                    obligation.obligation_id
                )
            })?;
            let ids = encoding.get_ids();
            let [id] = ids else {
                anyhow::bail!(
                    "{}: expected one token for starter {text:?}, encoded {ids:?}",
                    obligation.obligation_id
                );
            };
            verify_piece(&tokenizer, *id, text)
                .with_context(|| format!("starter for {}", obligation.obligation_id))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::elaborate_sql_scale_circuit_plan;

    #[test]
    #[ignore = "requires a Qwen3.5 tokenizer.json at PORTIA_SQL_PLAN_TEST_TOKENIZER"]
    fn live_qwen_sql_plan_readouts_and_starters() -> Result<()> {
        let path = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER")
            .context("set PORTIA_SQL_PLAN_TEST_TOKENIZER to the tokenizer.json path")?;
        let path = Path::new(&path);
        let mut plan = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-0.8B-Base"),
            1024,
            Some(15),
            22,
            None,
        )?;
        verify_sql_plan_tokenizer(&plan, path)?;

        // Old captures may name readouts that today's default plan no longer emits.
        plan.shared_induction_ledges[0]
            .suppress_token_ids
            .extend(HISTORICAL.map(|p| p.id));
        verify_sql_plan_tokenizer(&plan, path)?;

        let ledge = &mut plan.shared_induction_ledges[0];
        ledge.suppress_token_ids.push(TokenId::new(0));
        let err = verify_sql_plan_tokenizer(&plan, path).unwrap_err();
        assert!(format!("{err:#}").contains("no authored SQL spelling for token 0"));
        plan.shared_induction_ledges[0].suppress_token_ids.pop();

        plan.step_zero_obligation_diodes[0].promote_starter = "multiple starter tokens".into();
        let err = verify_sql_plan_tokenizer(&plan, path).unwrap_err();
        assert!(format!("{err:#}").contains("expected one token"));
        Ok(())
    }
}
