//! Structural SQL boundary and directive token resolution for a checkpoint vocabulary.
use super::LoweredSqlCircuitPlan;
use anyhow::{anyhow, ensure, Context, Result};
use portia_core::TokenId;
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug, Clone)]
pub(super) struct Contrast {
    pub promote: TokenId,
    pub suppress: Vec<TokenId>,
}

/// Structural token identities resolved against one effective checkpoint vocabulary.
#[derive(Debug, Clone)]
pub struct SqlRecipeTokens {
    pub(super) payload_abstain: Contrast,
    pub(super) result_rows: Contrast,
    pub(super) result_fork_offset: usize,
    pub(super) write_openers: [TokenId; 3],
    pub(super) newlines: [TokenId; 3],
}

fn starter(tokenizer: &Tokenizer, text: &str) -> Result<TokenId> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|err| anyhow!("encoding {text:?}: {err}"))?;
    let ids = encoding.get_ids();
    ensure!(!ids.is_empty(), "empty encoding for SQL token {text:?}");
    let decoded = tokenizer
        .decode(ids, true)
        .map_err(|err| anyhow!("decoding {text:?}: {err}"))?;
    ensure!(
        decoded == text,
        "SQL token {text:?} did not round-trip, decoded {decoded:?}"
    );
    Ok(TokenId::new(ids[0]))
}

impl SqlRecipeTokens {
    pub fn resolve(tokenizer: &Tokenizer) -> Result<Self> {
        let id = |text: &str| starter(tokenizer, text);
        let contrast = |promote: &str, suppress: &[&str]| -> Result<Contrast> {
            let promote = id(promote)?;
            let suppress: Vec<_> = suppress.iter().map(|t| id(t)).collect::<Result<_>>()?;
            ensure!(
                !suppress.contains(&promote),
                "SQL contrast has indistinguishable first token {promote}"
            );
            Ok(Contrast { promote, suppress })
        };
        let result = |directive: &str| -> Result<tokenizers::Encoding> {
            let wire = format!("RETURN {directive}\n");
            let enc = tokenizer
                .encode(wire.as_str(), false)
                .map_err(|err| anyhow!("encoding {wire:?}: {err}"))?;
            ensure!(
                tokenizer
                    .decode(enc.get_ids(), true)
                    .map_err(|err| anyhow!("{err}"))?
                    == wire,
                "unknown Result directive {wire:?}"
            );
            Ok(enc)
        };
        let (rows, empty) = (result("rows")?, result("empty")?);
        let result_fork_offset = rows
            .get_ids()
            .iter()
            .zip(empty.get_ids())
            .position(|(a, b)| a != b)
            .context("checkpoint has no distinguishing RETURN rows/empty token")?;
        for encoding in [&rows, &empty] {
            let &(lo, hi) = encoding
                .get_offsets()
                .get(result_fork_offset)
                .context("missing Result fork offset")?;
            ensure!(
                lo <= "RETURN ".len() && "RETURN ".len() < hi,
                "Result token diverges before its directive"
            );
        }
        Ok(Self {
            payload_abstain: contrast("The", &["SELECT", "UPDATE", "INSERT", "DELETE"])?,
            result_fork_offset,
            result_rows: Contrast {
                promote: TokenId::new(rows.get_ids()[result_fork_offset]),
                suppress: vec![TokenId::new(empty.get_ids()[result_fork_offset])],
            },
            write_openers: [id("UPDATE")?, id("INSERT")?, id("DELETE")?],
            newlines: [id("\n")?, id("\n\n")?, id(" \n")?],
        })
    }
}

pub fn load_sql_tokenizer(path: &Path) -> Result<Tokenizer> {
    let bytes = safetensors_surgeon::read_checkpoint_tokenizer(path)?;
    let mut tokenizer = Tokenizer::from_bytes(bytes)
        .map_err(|err| anyhow!("loading SQL tokenizer {}: {err}", path.display()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|err| anyhow!("disabling truncation: {err}"))?;
    Ok(tokenizer)
}

/// Check that recorded readouts agree with the structural tokens of the checkpoint.
pub fn verify_sql_plan_tokenizer(plan: &LoweredSqlCircuitPlan, path: &Path) -> Result<()> {
    let tokenizer = load_sql_tokenizer(path)?;
    verify_sql_plan_readouts(plan, &tokenizer)
}

pub(super) fn verify_sql_plan_readouts(plan: &LoweredSqlCircuitPlan, tokenizer: &Tokenizer) -> Result<()> {
    if let Some(stance) = &plan.stance {
        stance.verify_tokens(tokenizer)?;
    }
    let tokens = SqlRecipeTokens::resolve(tokenizer)?;
    let verify_contrast =
        |name: &str, promote, suppress: &[TokenId], expected: &Contrast| -> Result<()> {
            ensure!(
                promote == expected.promote && suppress == expected.suppress,
                "{name} readouts disagree with checkpoint vocabulary"
            );
            Ok(())
        };
    for ledge in &plan.shared_induction_ledges {
        if ledge.name == "payload_abstain_refusal_step0" {
            verify_contrast(
                &ledge.name,
                ledge.promote_token_id,
                &ledge.suppress_token_ids,
                &tokens.payload_abstain,
            )?;
        } else {
            for &id in std::iter::once(&ledge.promote_token_id).chain(&ledge.suppress_token_ids) {
                ensure!(
                    tokenizer.id_to_token(id.get()).is_some(),
                    "unknown token {id} in {}",
                    ledge.name
                );
            }
        }
    }
    let recipe = plan.turn_framing.plan();
    ensure!(
        recipe.sentence_period_diode.promote_token_id == tokens.newlines[0]
            && recipe.sentence_period_diode.newline_family_token_ids == tokens.newlines,
        "sentence boundary disagrees with checkpoint vocabulary"
    );
    ensure!(
        plan.payload_diodes.close_token_id == tokens.newlines[0],
        "SQL payload closer disagrees with checkpoint vocabulary"
    );
    if let Some(spec) = &plan.payload_diodes.result_array_open_diode {
        verify_contrast(
            "result_array_open_diode",
            spec.promote_token_id,
            &spec.suppress_token_ids,
            &tokens.result_rows,
        )?;
        ensure!(
            spec.fork_token_offset == tokens.result_fork_offset,
            "Result fork offset disagrees with checkpoint vocabulary"
        );
    }
    if !plan.payload_diodes.write_openers.is_empty() {
        ensure!(
            plan.payload_diodes.write_openers == tokens.write_openers,
            "SQL write openers disagree with checkpoint vocabulary"
        );
    }
    Ok(())
}
