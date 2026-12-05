//! Causal, prompt-blind `EpistemicSqlGrammarCartridge` mode lattice and `llguidance` span grammar compilation.

mod automaton;
mod evidence;
pub use evidence::{SqlDecisionEvidence, SqlOutlierReceipt, VerifiedSqlOutlier};
mod span_grammar;

pub use automaton::{
    compile_epistemic_span_grammar, sealed_mode_empty_payload_spec, CatalogDiscovery,
    DiscoveryPhase, EpistemicPhaseState, EpistemicSqlGrammarCartridge, PendingWriteObligation,
    SessionMutability, SqlIdentifierScopePolicy, TaskCommitState, WriteRejection,
};
