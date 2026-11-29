//! Causal, prompt-blind `EpistemicSqlGrammarCartridge` mode lattice and `llguidance` span grammar compilation.

mod automaton;
mod span_grammar;

pub use automaton::{
    compile_epistemic_span_grammar, compile_epistemic_span_grammar_with_tier,
    sealed_mode_empty_payload_spec, CatalogDiscovery, DiscoveryPhase, EpistemicPhaseState,
    EpistemicSqlGrammarCartridge, PendingWriteObligation, SessionMutability,
};
