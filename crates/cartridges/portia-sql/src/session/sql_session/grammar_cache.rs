//! Session-local Lark specializations. The database driver still checks the live
//! catalog before calling this cache, including on servers without a schema cookie.
use crate::{
    compile_epistemic_span_grammar, CatalogDiscovery, EpistemicPhaseState,
    EpistemicSqlGrammarCartridge, SessionMutability, SqlDialectKind, TableName, TableSchema,
};
use anyhow::Result;
use portia_core::{GrammarCartridgeSpec, Mode};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};

/// Four recent turn states, with at most one successful specialization per legal mode.
const MAX_TURNS: usize = 4;

#[derive(Debug, PartialEq, Eq)]
enum CatalogKey {
    Undiscovered,
    PaginationEligible,
    Discovered([u8; 32]),
}

#[derive(Debug, PartialEq, Eq)]
struct TurnKey {
    dialect: SqlDialectKind,
    catalog: CatalogKey,
    surfaced: Vec<String>,
    has_unsurfaced_tables: bool,
    phase: EpistemicPhaseState,
    mutability: SessionMutability,
    reads: Vec<String>,
    pending: Vec<TableName>,
    rejected: Vec<crate::WriteRejection>,
}

#[derive(Default)]
pub(super) struct SessionGrammarCache {
    disclosed: Option<(Vec<TableSchema>, [u8; 32])>,
    turns: VecDeque<CachedTurn>,
}

struct CachedTurn {
    key: TurnKey,
    read_scope: Option<crate::grammar_trie::EpochReadScope>,
    specs: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl SessionGrammarCache {
    fn schema_digest(&mut self, schemas: &[TableSchema]) -> Result<[u8; 32]> {
        if let Some((stored, digest)) = &self.disclosed {
            if stored == schemas {
                return Ok(*digest);
            }
        }
        let mut hash = Sha256::new();
        serde_json::to_writer(&mut hash, schemas)?;
        let digest = hash.finalize().into();
        self.disclosed = Some((schemas.to_vec(), digest));
        Ok(digest)
    }

    pub(super) fn at<'cache, 'state>(
        &'cache mut self,
        cart: &'state EpistemicSqlGrammarCartridge<'state>,
    ) -> Result<TurnGrammars<'cache, 'state>> {
        // Destructure exhaustively so extending the automaton requires reviewing the cache key.
        let EpistemicSqlGrammarCartridge {
            dialect,
            surfaced_table_names,
            has_unsurfaced_tables,
            catalog,
            phase,
            mutability,
            executed_epoch_reads,
            pending_write_targets,
            rejected_epoch_writes,
        } = *cart;
        let catalog = match catalog {
            CatalogDiscovery::Undiscovered => CatalogKey::Undiscovered,
            CatalogDiscovery::PaginationEligible => CatalogKey::PaginationEligible,
            CatalogDiscovery::Discovered { probed } => {
                CatalogKey::Discovered(self.schema_digest(probed)?)
            }
        };
        let key = TurnKey {
            dialect,
            catalog,
            surfaced: surfaced_table_names.to_vec(),
            has_unsurfaced_tables,
            phase,
            mutability,
            reads: executed_epoch_reads.to_vec(),
            pending: pending_write_targets.to_vec(),
            rejected: rejected_epoch_writes.to_vec(),
        };
        let index = if let Some(index) = self.turns.iter().position(|turn| turn.key == key) {
            index
        } else {
            if self.turns.len() == MAX_TURNS {
                self.turns.pop_back();
            }
            self.turns.push_front(CachedTurn { key, read_scope: None, specs: BTreeMap::new() });
            0
        };
        self.turns.make_contiguous()[..=index].rotate_right(1);
        Ok(TurnGrammars {
            cart,
            turns: &mut self.turns,
        })
    }
}

pub(super) struct TurnGrammars<'cache, 'state> {
    cart: &'state EpistemicSqlGrammarCartridge<'state>,
    turns: &'cache mut VecDeque<CachedTurn>,
}

impl TurnGrammars<'_, '_> {
    pub(super) fn spec(&mut self, mode: Mode) -> Result<GrammarCartridgeSpec> {
        if let Some(spec) = self.turns[0].specs.get(&mode) {
            return Ok(spec.clone());
        }
        let spec = if mode == Mode::Read {
            // Validate the current turn even when the same emitted grammar was
            // used in an earlier turn. Consent and saturation can close Read.
            let scope = self.cart.read_grammar_scope()?;
            let key = &self.turns[0].key;
            let previous = self.turns.iter().skip(1).find_map(|turn| {
                (turn.key.dialect == key.dialect && turn.key.catalog == key.catalog
                    && turn.read_scope.as_ref() == Some(&scope))
                    .then(|| turn.specs.get(&mode)).flatten()
            });
            let source = previous.cloned().unwrap_or_else(|| self.cart.compile_scoped_read(&scope));
            self.turns[0].read_scope = Some(scope);
            source
        } else {
            compile_epistemic_span_grammar(self.cart, mode)?
        };
        self.turns[0].specs.insert(mode, spec.clone());
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LiveSqlSessionDriver;
    use portia_core::PayloadGrammarAutomaton;
    use std::time::{Duration, Instant};

    #[test]
    fn live_session_reuses_only_content_matching_specializations() -> Result<()> {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE accounts(id INTEGER PRIMARY KEY, name TEXT);\
             CREATE TABLE events(id INTEGER PRIMARY KEY, acct INTEGER REFERENCES accounts(id));",
            portia_core::SessionWritePolicy::ConfirmWrites,
        )?;
        driver.mark_all_tables_probed()?;
        let (_, compiled) = driver.prepare_all_legal_mode_grammars()?;
        let before = &compiled[&Mode::Read];
        let reacquired = driver.payload_grammar_spec(Mode::Read)?;
        let (GrammarCartridgeSpec::LarkGrammar(first), GrammarCartridgeSpec::LarkGrammar(second)) =
            (before, &reacquired)
        else {
            panic!("the READ payload must have a specialized Lark grammar");
        };
        assert!(std::sync::Arc::ptr_eq(first, second));

        driver.with_epistemic_cartridge(|cart| -> Result<()> {
            let mut cache = driver.grammar_cache.lock().unwrap();
            let warmed = cache.turns.len();
            let modes = cart.legal_modes();
            let mut samples = [Duration::ZERO; 31];
            for elapsed in &mut samples {
                let started = Instant::now();
                let mut turn = cache.at(cart)?;
                for &mode in &modes {
                    std::hint::black_box(turn.spec(mode)?);
                }
                *elapsed = started.elapsed();
            }
            samples.sort_unstable();
            eprintln!(
                "warm Rust lookup of all {} legal payloads: median {:?}",
                modes.len(),
                samples[15]
            );
            assert!(samples[15] < Duration::from_micros(50), "{samples:?}");
            assert_eq!(cache.turns.len(), warmed);

            let mut changed = cart.probed_schemas().to_vec();
            changed[0].columns[0].name = "renamed_cold_column".into();
            let changed_cart = EpistemicSqlGrammarCartridge {
                catalog: CatalogDiscovery::Discovered { probed: &changed },
                ..*cart
            };
            assert_ne!(&cache.at(&changed_cart)?.spec(Mode::Read)?, before);
            assert_eq!(&cache.at(cart)?.spec(Mode::Read)?, before);
            Ok(())
        })??;
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM accounts;", |_| unreachable!());
        assert!(read.ok);
        let after = driver.payload_grammar_spec(Mode::Read)?;
        assert_ne!(
            after, *before,
            "the wildcard fence must change at the same database version"
        );
        driver.set_read_only(true)?;
        assert!(driver.payload_grammar_spec(Mode::Write).is_err());
        Ok(())
    }
}
