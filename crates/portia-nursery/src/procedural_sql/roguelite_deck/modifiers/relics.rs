//! World-scoped [`FloorRelic`] cards (`4` relics) and `proptest` floor-relic combinators.

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::super::acts::{NurseryAct, XHardFlavor};
use super::SchemaVisibility;
use crate::procedural_sql::schema::{
    ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, RelationalTopology,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, ReadSelectShape,
};
use crate::roguelite_lattice::RogueliteDimension;

/// World-level schema relic mutating [`ProceduralWorldSpec`] once and carried across all depths
/// `depth >= 0` on that database floor (`4` cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloorRelic {
    NullableTrap,
    SoftDeletedGhosts,
    AmbiguousDisplayClusters,
    LegacyDeprecatedColCruft,
}

impl FloorRelic {
    pub const MAIN_POOL: [Self; 3] = [
        Self::NullableTrap,
        Self::SoftDeletedGhosts,
        Self::AmbiguousDisplayClusters,
    ];
    pub const XHARD_POOL: [Self; 1] = [Self::LegacyDeprecatedColCruft];
    pub const ALL: [Self; 4] = [
        Self::NullableTrap,
        Self::SoftDeletedGhosts,
        Self::AmbiguousDisplayClusters,
        Self::LegacyDeprecatedColCruft,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::NullableTrap => "nullable_trap",
            Self::SoftDeletedGhosts => "soft_deleted_ghosts",
            Self::AmbiguousDisplayClusters => "ambiguous_display_clusters",
            Self::LegacyDeprecatedColCruft => "legacy_deprecated_col_cruft",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::NullableTrap | Self::SoftDeletedGhosts | Self::AmbiguousDisplayClusters => {
                NurseryAct::MainGame
            }
            Self::LegacyDeprecatedColCruft => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(self, act: NurseryAct) -> bool {
        match self {
            Self::LegacyDeprecatedColCruft => {
                matches!(act, NurseryAct::XHard(XHardFlavor::CursedEnterprise))
            }
            Self::NullableTrap | Self::SoftDeletedGhosts | Self::AmbiguousDisplayClusters => {
                act.tier_rank() >= 1
            }
        }
    }

    /// Enabled across all multi-turn depths `depth >= 0` (`0` cards on `Chitchat`).
    #[must_use]
    pub fn is_compatible_with_turn(
        self,
        _depth: usize,
        task: &BranchTaskKind,
        world: &ProceduralSqlWorld,
        visibility: SchemaVisibility,
    ) -> bool {
        if task.is_chitchat() {
            return false;
        }
        let is_pure_read = matches!(task, BranchTaskKind::ReadSelect(_));
        let touches_nullable_real = matches!(
            task,
            BranchTaskKind::ReadSelect(
                ReadSelectShape::IsNull
                    | ReadSelectShape::NullableCoalesce
                    | ReadSelectShape::EmptySubgroupCoalesce
                    | ReadSelectShape::NegativeRealThresholdOrder
            ) | BranchTaskKind::CommitDml {
                op: DmlOperationKind::NullOffsetBackfillUpdate | DmlOperationKind::NullDriftDelete,
                ..
            }
        );
        let touches_ambiguous_cluster = matches!(
            task,
            BranchTaskKind::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_)
            ) | BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate
                    | DmlOperationKind::UniqueHandleLookupUpdate,
                ..
            }
        );
        match self {
            Self::NullableTrap => world.spec.nullable_real && touches_nullable_real,
            Self::SoftDeletedGhosts => {
                world.spec.topology.has_ghost_rows()
                    && (!is_pure_read
                        || matches!(
                            task,
                            BranchTaskKind::ReadSelect(
                                ReadSelectShape::ActiveGroupMembers
                                    | ReadSelectShape::JunctionNoActiveLinks
                                    | ReadSelectShape::JunctionWeightRollup
                                    | ReadSelectShape::LeftJoinEmptyChild
                                    | ReadSelectShape::ThreeTableJoin
                            )
                        ))
            }
            Self::AmbiguousDisplayClusters => {
                world.sorted_candidate_ids().len() >= 2 && touches_ambiguous_cluster
            }
            Self::LegacyDeprecatedColCruft => {
                world.spec.decoy_column_count > 0
                    && !visibility.is_blind()
                    && world.spec.quoting != QuotingStyle::OpaqueGibberish
            }
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::NullableTrap => "Schema floor contains nullable real measurement columns.",
            Self::SoftDeletedGhosts => "Schema floor contains soft-deleted or voided historical rows.",
            Self::AmbiguousDisplayClusters => "Schema floor contains shared non-unique display handles across distinct PKs.",
            Self::LegacyDeprecatedColCruft => "Schema floor contains legacy deprecated sentinel columns alongside live columns.",
        }
    }

    pub fn apply_to_world_spec(self, spec: &mut ProceduralWorldSpec) {
        let act = spec.act;
        let arch = spec.schema_archetype;
        let mut target_topology = spec.topology;
        let existing_relics = spec.floor_relics.clone();
        let mut sv = spec.stress_vector;
        let mut nullable_real = spec.nullable_real;
        let mut changed = false;

        match self {
            Self::NullableTrap if act.tier_rank() >= 1 => {
                if !nullable_real {
                    nullable_real = true;
                    changed = true;
                }
            }
            Self::SoftDeletedGhosts if act.tier_rank() >= 1 => {
                if !target_topology.has_ghost_rows() {
                    target_topology = RelationalTopology::ThreeTableHierarchy;
                    sv.fk_chain_depth = sv.fk_chain_depth.max(3);
                    if sv.schema_graph_topology < 3 {
                        sv = sv.with_dimension(RogueliteDimension::SchemaGraphTopology, 3);
                    }
                    changed = true;
                }
            }
            Self::AmbiguousDisplayClusters if act.tier_rank() >= 1 => {
                if sv.ambiguity_cluster_cardinality < 2 {
                    sv = sv.with_dimension(RogueliteDimension::AmbiguityClusterCardinality, 2);
                    changed = true;
                }
                if sv.identifier_swarm_collision < 12 {
                    sv = sv.with_dimension(RogueliteDimension::IdentifierSwarmCollision, 12);
                    changed = true;
                }
            }
            Self::LegacyDeprecatedColCruft if act.tier_rank() >= 2 => {
                if sv.deprecated_decoy_columns < 2 {
                    sv.deprecated_decoy_columns = 2;
                    changed = true;
                }
                if sv.column_width_arity < 16 {
                    sv = sv.with_dimension(RogueliteDimension::ColumnWidthArity, 16);
                    changed = true;
                }
            }
            Self::NullableTrap
            | Self::SoftDeletedGhosts
            | Self::AmbiguousDisplayClusters
            | Self::LegacyDeprecatedColCruft => {}
        }

        if changed {
            *spec = ProceduralWorldSpec::from_stress_vector(
                spec.partition,
                spec.domain_index,
                sv,
                spec.pk_storage,
                spec.quoting,
                nullable_real,
                spec.seed,
            )
            .with_act_and_archetype(act, arch)
            .with_topology(target_topology);
            spec.floor_relics = existing_relics;
        }
    }
}

pub fn arb_floor_relics_for_act(act: NurseryAct) -> BoxedStrategy<Vec<FloorRelic>> {
    let pool: Vec<FloorRelic> = FloorRelic::ALL
        .into_iter()
        .filter(|r| r.is_eligible_in(act))
        .collect();
    match act {
        NurseryAct::EarlyGame => Just(Vec::new()).boxed(),
        NurseryAct::MainGame => prop::sample::subsequence(pool, 0..=1).boxed(),
        NurseryAct::XHard(_) => {
            let hi = pool.len().min(2);
            prop::sample::subsequence(pool, 1..=hi).boxed()
        }
    }
}

pub fn arb_floor_relics_for_topology(
    act: NurseryAct,
    topology: RelationalTopology,
) -> BoxedStrategy<Vec<FloorRelic>> {
    let pool: Vec<FloorRelic> = FloorRelic::ALL
        .into_iter()
        .filter(|r| {
            r.is_eligible_in(act) && (*r != FloorRelic::SoftDeletedGhosts || topology.has_ghost_rows())
        })
        .collect();
    match act {
        NurseryAct::EarlyGame => Just(Vec::new()).boxed(),
        NurseryAct::MainGame => prop::sample::subsequence(pool, 0..=1).boxed(),
        NurseryAct::XHard(_) => {
            let hi = pool.len().min(2);
            prop::sample::subsequence(pool, 1..=hi).boxed()
        }
    }
}
