//! Dual-Span (`OrientTrunk` `Plan:`/`<think>` + `ModePayload(Read)` `<sql>`) and Per-Mode
//! Two-Cartridge (`ThinkCartridge(Mode)` -> `</think>` swap -> `PayloadCartridge(Mode)`)
//! First-Class `EpistemicBridge` & Submerged Foreign-Key Pointer Lowering (`v2_pointer_bridge::dual_span`).

use crate::grammar_trie::compile_sqlite_lark_grammar_for_schemas;
use crate::relational_ast::{ForeignKeyEdge, RelationalSchemaGraph};
use crate::v2_pointer_bridge::{
    build_foreign_key_pointer_route_intent, build_sql_epistemic_bridge_intent,
    validate_fk_edge_in_schema, SqlBridgeHandles, SqlPointerBridgeConfig,
};
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::{Circuit, HostSpan, Locus, Organ};
use portia_compiler::V2CompilerError;
use portia_core::pocket_dsl::RegimeExpr;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, TableSchema};
use std::collections::BTreeMap;

/// Hygienic [`Locus`] handles for Dual-Span (`OrientTrunk` + `ModePayload`) SQL circuits.
///
/// Notice `1-to-many` fan-out: `plan_cursor` drives both the `OrientTrunk` `EpistemicBridge`
/// reader and every `OrientTrunk` FK pointer wire; `bridge.sql_reader` drives both the
/// `ModePayload` `EpistemicBridge` reader and every `ModePayload` FK pointer wire!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualSpanSqlHandles {
    pub bridge: SqlBridgeHandles,
    pub plan_cursor: Locus,
}

impl DualSpanSqlHandles {
    #[must_use]
    #[track_caller]
    pub fn mint() -> Self {
        Self {
            bridge: SqlBridgeHandles::mint(),
            plan_cursor: Locus::new(),
        }
    }
}

impl Default for DualSpanSqlHandles {
    fn default() -> Self {
        Self::mint()
    }
}

/// Disjoint per-mode Two-Cartridge lowering (`ThinkCartridge` ⊥ `PayloadCartridge`).
#[derive(Debug, Clone, PartialEq)]
pub struct PerModeThinkAndSqlPrograms {
    pub think_program: Circuit,
    pub payload_program: Circuit,
    pub payload_handles: SqlBridgeHandles,
    pub user_governance_stamp: Locus,
    pub think_cursor: Locus,
}

/// Plan-phase (`HostSpan`) `SubmergedPointer` wire driven by `trigger`.
pub fn build_bank_foreign_key_pointer_route_intent(
    trigger: Locus,
    span: HostSpan,
    rule_prefix: &str,
    edge: &ForeignKeyEdge,
    config: &SqlPointerBridgeConfig,
    query_passthrough_delta: Vec<f64>,
) -> Result<Circuit, V2CompilerError> {
    config.validate()?;
    if query_passthrough_delta.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "build_bank_foreign_key_pointer_route_intent",
            reason: "query_passthrough_delta must be non-empty".to_string(),
        });
    }
    let rule_name = format!(
        "{rule_prefix}_{}_{}_to_{}_{}",
        edge.child_table, edge.child_col, edge.parent_table, edge.parent_col
    );
    Ok(trigger
        .drives(Organ::SubmergedPointer {
            window: config.window,
            actuation: config.pointer_actuation(query_passthrough_delta)?,
            angle: config.pointer_route_angle,
        })
        .mounted_on(span)
        .named(rule_name))
}

/// Compile a [`RelationalSchemaGraph`] into a Dual-Span `v2` Pointer-ISA [`Circuit`] + [`DualSpanSqlHandles`].
pub fn build_dual_span_plan_and_sql_pointer_program(
    schema: &RelationalSchemaGraph,
    config: &SqlPointerBridgeConfig,
    fk_passthrough_deltas: &BTreeMap<ForeignKeyEdge, Vec<f64>>,
    plan_guard: RegimeExpr,
    read_guard: RegimeExpr,
) -> Result<(Circuit, DualSpanSqlHandles), V2CompilerError> {
    config.validate()?;
    let handles = DualSpanSqlHandles::mint();
    let tables_vec: Vec<TableSchema> = schema.tables.values().cloned().collect();
    let lark_grammar = if tables_vec.is_empty() {
        GrammarCartridgeSpec::Unconstrained
    } else {
        compile_sqlite_lark_grammar_for_schemas(&tables_vec, config.read_mode)
    };

    let _ = plan_guard;
    let bus = config.mint_epistemic_bus()?;
    let plan_reader = bus
        .read(
            EpistemicAxis::Provenance,
            handles.plan_cursor,
            config.read_asid_angle,
        )
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .named("plan_orient_asid_read_schema");
    let mut prog = build_sql_epistemic_bridge_intent(
        &bus,
        &handles.bridge,
        config,
        "sql_schema",
        lark_grammar,
    )?
    .and(plan_reader);

    for (edge, delta) in fk_passthrough_deltas {
        validate_fk_edge_in_schema(schema, edge)?;
        let plan_fk = build_bank_foreign_key_pointer_route_intent(
            handles.plan_cursor,
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk),
            "plan_fk_ptr",
            edge,
            config,
            delta.clone(),
        )?;
        let sql_fk = build_foreign_key_pointer_route_intent(
            handles.bridge.sql_reader,
            edge,
            config,
            delta.clone(),
            read_guard.clone(),
            GrammarCartridgeSpec::Unconstrained,
        )?;
        prog = prog.and(plan_fk).and(sql_fk);
    }
    Ok((prog, handles))
}

/// Build disjoint Per-Mode Thinking (`ThinkCartridge(read_mode)`) and SQL Payload
/// (`PayloadCartridge(read_mode)`) pointer circuits swapped cleanly at `</think>`.
pub fn build_per_mode_think_and_sql_pointer_programs(
    schema: &RelationalSchemaGraph,
    config: &SqlPointerBridgeConfig,
    fk_passthrough_deltas: &BTreeMap<ForeignKeyEdge, Vec<f64>>,
    plan_guard: RegimeExpr,
    read_guard: RegimeExpr,
) -> Result<PerModeThinkAndSqlPrograms, V2CompilerError> {
    config.validate()?;
    let _ = plan_guard;
    let payload_handles = SqlBridgeHandles::mint();
    let user_governance_stamp = Locus::new();
    let think_cursor = Locus::new();
    let mode_bank = CartridgeBank::ModePayload(config.read_mode);
    let think_span = HostSpan::dynamic_bank(mode_bank);
    let tables_vec: Vec<TableSchema> = schema.tables.values().cloned().collect();
    let lark_grammar = if tables_vec.is_empty() {
        GrammarCartridgeSpec::Unconstrained
    } else {
        compile_sqlite_lark_grammar_for_schemas(&tables_vec, config.read_mode)
    };

    let think_bus = config.mint_epistemic_bus()?;
    let think_static_stamps = think_bus
        .stamp(
            EpistemicAxis::Provenance,
            payload_handles.schema_stamp,
            config.write_asid_angle,
        )
        .named("stamp_provenance")
        .and(
            think_bus
                .stamp(
                    EpistemicAxis::Governance,
                    user_governance_stamp,
                    config.write_asid_angle,
                )
                .named("stamp_governance"),
        )
        .mounted_on(HostSpan::permanent_static());
    let think_dyn = think_bus
        .stamp(
            EpistemicAxis::Verification,
            payload_handles.scratchpad_stamp,
            config.write_asid_angle,
        )
        .named("stamp_verification")
        .and(
            think_bus
                .try_read(
                    EpistemicAxis::Provenance
                        - 0.5 * EpistemicAxis::Governance
                        - 0.5 * EpistemicAxis::Verification,
                    think_cursor,
                    config.read_asid_angle,
                )?
                .named("think_read"),
        )
        .mounted_on(think_span.clone());
    let mut think_program = think_static_stamps
        .and(think_dyn)
        .scoped("think_epistemic_bus");

    let payload_bus = config.mint_epistemic_bus()?;
    let mut payload_program = build_sql_epistemic_bridge_intent(
        &payload_bus,
        &payload_handles,
        config,
        "sql_schema",
        lark_grammar,
    )?;

    for (edge, delta) in fk_passthrough_deltas {
        validate_fk_edge_in_schema(schema, edge)?;
        let think_fk = build_bank_foreign_key_pointer_route_intent(
            think_cursor,
            think_span.clone(),
            "think_fk_ptr",
            edge,
            config,
            delta.clone(),
        )?;
        let sql_fk = build_foreign_key_pointer_route_intent(
            payload_handles.sql_reader,
            edge,
            config,
            delta.clone(),
            read_guard.clone(),
            GrammarCartridgeSpec::Unconstrained,
        )?;
        think_program = think_program.and(think_fk);
        payload_program = payload_program.and(sql_fk);
    }

    Ok(PerModeThinkAndSqlPrograms {
        think_program,
        payload_program,
        payload_handles,
        user_governance_stamp,
        think_cursor,
    })
}
