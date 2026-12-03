//! Lexical SQL readouts, resolved at the generated BPE cursor of the loaded checkpoint.
use super::LoweredSqlCircuitPlan;
use anyhow::{anyhow, ensure, Context, Result};
use portia_core::{Mode, TokenId};
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug, Clone)]
pub(super) struct Contrast {
    pub promote: TokenId,
    pub suppress: Vec<TokenId>,
}

/// Token identities used by the SQL recipe for one effective checkpoint vocabulary.
#[derive(Debug, Clone)]
pub struct SqlRecipeTokens {
    pub(super) plan_abstain: Contrast,
    pub(super) payload_abstain: Contrast,
    pub(super) result_rows: Contrast,
    pub(super) result_fork_offset: usize,
    pub(super) readonly_return: Contrast,
    pub(super) write_openers: [TokenId; 3],
    pub(super) newlines: [TokenId; 3],
}

fn encode_starter(tokenizer: &Tokenizer, text: &str) -> Result<tokenizers::Encoding> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|err| anyhow!("encoding {text:?}: {err}"))?;
    let ids = encoding.get_ids();
    ensure!(!ids.is_empty(), "empty encoding for SQL starter {text:?}");
    let decoded = tokenizer
        .decode(ids, true)
        .map_err(|err| anyhow!("decoding {text:?}: {err}"))?;
    ensure!(
        decoded == text,
        "SQL starter {text:?} did not round-trip, decoded {decoded:?}"
    );
    Ok(encoding)
}

fn starter(tokenizer: &Tokenizer, text: &str) -> Result<TokenId> {
    Ok(TokenId::new(encode_starter(tokenizer, text)?.get_ids()[0]))
}

impl SqlRecipeTokens {
    pub fn resolve(tokenizer: &Tokenizer) -> Result<Self> {
        let id = |text: &str| starter(tokenizer, text);
        let contrast_for = |promote: TokenId, suppress: &[&str]| -> Result<Contrast> {
            let suppress: Vec<_> = suppress
                .iter()
                .map(|text| id(text))
                .collect::<Result<_>>()?;
            ensure!(
                !suppress.contains(&promote),
                "SQL contrast has indistinguishable first token {promote}"
            );
            Ok(Contrast { promote, suppress })
        };
        let contrast = |promote, suppress: &[&str]| contrast_for(id(promote)?, suppress);
        // The branch belongs to the complete Result directive: BPE may straddle the
        // separator or encode the shared prefix as several tokens.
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
        let hold = format!(" {}", Mode::Abstain.as_str());
        let hold_encoding = encode_starter(tokenizer, &hold)?;
        ensure!(hold_encoding.get_ids().len() == 1, "Plan Hold starter must be exactly one BPE");
        Ok(Self {
            plan_abstain: contrast_for(
                TokenId::new(hold_encoding.get_ids()[0]),
                &[" I", " The", " Proceed", " Set", " Update", " Confirm"],
            )?,
            payload_abstain: contrast("The", &["SELECT", "UPDATE", "INSERT", "DELETE"])?,
            result_fork_offset,
            result_rows: Contrast {
                promote: TokenId::new(rows.get_ids()[result_fork_offset]),
                suppress: vec![TokenId::new(empty.get_ids()[result_fork_offset])],
            },
            readonly_return: contrast(" Return", &[" Confirm", " Verify", " I"])?,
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

pub(crate) fn check_starter_texts(
    plan: &LoweredSqlCircuitPlan,
    tokenizer: &Tokenizer,
) -> Result<()> {
    for spec in plan
        .turn_framing
        .plan()
        .into_iter()
        .flat_map(|recipe| &recipe.step_zero_obligation_diodes)
    {
        let promote = starter(tokenizer, &spec.promote_starter)?;
        for suppress in &spec.suppress_starters {
            ensure!(
                promote != starter(tokenizer, suppress)?,
                "indistinguishable starters for {}",
                spec.obligation_id
            );
        }
    }
    Ok(())
}

/// Check that recorded readouts still agree with the lexical obligations of the checkpoint.
pub fn verify_sql_plan_tokenizer(plan: &LoweredSqlCircuitPlan, path: &Path) -> Result<()> {
    let tokenizer = load_sql_tokenizer(path)?;
    verify_sql_plan_readouts(plan, &tokenizer)
}

pub(super) fn verify_sql_plan_readouts(plan: &LoweredSqlCircuitPlan, tokenizer: &Tokenizer) -> Result<()> {
    if let Some(stance)=&plan.stance {stance.verify_tokens(tokenizer)?;}
    let tokens = SqlRecipeTokens::resolve(tokenizer)?;
    let verify_contrast =
        |name: &str, promote, suppress: &[TokenId], expected: &Contrast| -> Result<()> {
            ensure!(
                promote == expected.promote && suppress == expected.suppress,
                "{name} readouts disagree with checkpoint vocabulary"
            );
            Ok(())
        };
    for ledge in plan.shared_induction_ledges.iter().chain(
        plan.turn_framing
            .plan()
            .into_iter()
            .flat_map(|recipe| &recipe.step_zero_induction_ledges),
    ) {
        match ledge.name.as_str() {
            "plan_abstain_refusal_step0" => verify_contrast(
                &ledge.name,
                ledge.promote_token_id,
                &ledge.suppress_token_ids,
                &tokens.plan_abstain,
            )?,
            "payload_abstain_refusal_step0" => verify_contrast(
                &ledge.name,
                ledge.promote_token_id,
                &ledge.suppress_token_ids,
                &tokens.payload_abstain,
            )?,
            // Other ledges are authored overrides. A vocabulary cannot attest their meaning,
            // but it can reject IDs that do not exist in this checkpoint.
            _ => {
                for &id in std::iter::once(&ledge.promote_token_id).chain(&ledge.suppress_token_ids)
                {
                    ensure!(
                        tokenizer.id_to_token(id.get()).is_some(),
                        "unknown token {id} in {}",
                        ledge.name
                    );
                }
            }
        }
    }
    if let Some(recipe) = plan.turn_framing.plan() {
        if let Some(spec) = &recipe.readonly_plan_step0_diode {
            verify_contrast(
                "readonly_plan_step0_diode",
                spec.promote_token_id,
                &spec.suppress_token_ids,
                &tokens.readonly_return,
            )?;
        }
        ensure!(
            recipe.sentence_period_diode.promote_token_id == tokens.newlines[0]
                && recipe.sentence_period_diode.newline_family_token_ids == tokens.newlines,
            "sentence boundary disagrees with checkpoint vocabulary"
        );
    }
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
    check_starter_texts(plan, tokenizer)
}
