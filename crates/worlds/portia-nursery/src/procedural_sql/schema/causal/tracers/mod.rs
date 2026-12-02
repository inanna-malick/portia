//! Partitioned physical projections of two operational event histories.
use crate::procedural_sql::{
    DbProjectionOp, DispatchFrontier, OperationalSqlWorld, PhysicalLexiconPack, ReceiptEvidence, WorldPartition,
};

mod certificate;
pub(crate) use certificate::verify_witnesses;
mod dispatch;
mod receiving;
pub(super) use receiving::postgres_triggers as receiving_postgres_triggers;
#[cfg(test)]
mod tests;

/// A reporting instruction revealed only after the operator sees a grounded question.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DispatchReportPolicy {
    CoveredSlice,
    AwaitClosingBatch,
}

impl DispatchReportPolicy {
    // One cycle preserves the physical hub and the independent closing event bit.
    pub(crate) const SITE_CYCLE: u64 = 180_000;

    pub(crate) const fn from_seed(seed: u64) -> Self {
        if (seed / Self::SITE_CYCLE) & 1 == 0 { Self::CoveredSlice } else { Self::AwaitClosingBatch }
    }
}

/// Names and dimensions used by both schema and story lowering. '$' introduces a
/// partition-scoped identifier or dispatch code in these static templates.
pub(crate) struct Tracer {
    pub projection: DbProjectionOp,
    pub disturbances: crate::procedural_sql::OperationalDisturbances,
    pub rows: u16,
    pub tag: u32,
    /// Numeric physical site key (a hub for dispatch, a bay for receiving).
    pub site: u32,
    peer_site: u32,
    prefix: &'static str,
    pack: PhysicalLexiconPack,
    hidden_upper: bool,
    pub dispatch_policy: DispatchReportPolicy,
}

impl Tracer {
    pub fn from_world(world: &OperationalSqlWorld) -> Self {
        let state = &world.state;
        let mut tracer = Self::new(
            world.partition,
            world.seed,
            state.projection,
            state.operational_rows.get(),
        );
        if matches!(state.projection, DbProjectionOp::Receiving { .. }) && world.uses_business_names() {
            // The low bit selects the hidden receipt history. Both completions unload
            // at the same dock. The public bay ranges are disjoint across partitions.
            let first_bay = match world.partition {
                WorldPartition::CalibrationTrain => 1,
                WorldPartition::HeldOutEval => 25,
            };
            let dock = crate::procedural_sql::lexicon::mix64(world.seed >> 1, 0x0042_4159);
            let offset = (dock % 24) as u32;
            tracer.site = first_bay + offset;
            tracer.peer_site = first_bay + (offset + 1) % 24;
        }
        tracer.pack = world.physical_pack;
        tracer.disturbances = state.disturbances;
        tracer
    }

    pub fn new(
        partition: WorldPartition,
        seed: u64,
        projection: DbProjectionOp,
        rows: u16,
    ) -> Self {
        let (prefix, tag_base) = match (partition, projection) {
            (WorldPartition::CalibrationTrain, DbProjectionOp::Dispatch { .. }) => {
                ("linehaul_", 100_000)
            }
            (WorldPartition::HeldOutEval, DbProjectionOp::Dispatch { .. }) => ("relay_", 200_000),
            (WorldPartition::CalibrationTrain, DbProjectionOp::Receiving { .. }) => {
                ("depot_", 300_000)
            }
            (WorldPartition::HeldOutEval, DbProjectionOp::Receiving { .. }) => {
                ("freight_", 400_000)
            }
            _ => unreachable!("this family uses a different projection"),
        };
        // Adjacent seeds select distinct hidden histories for the same public shipment.
        let tag = tag_base + ((seed % DispatchReportPolicy::SITE_CYCLE) >> 1) as u32;
        // Four event roles and one distractor must remain on even the smallest shrink.
        Self {
            projection,
            disturbances: Default::default(),
            rows: rows.max(5),
            tag,
            site: tag,
            peer_site: tag + 1_000_000,
            hidden_upper: seed & 1 != 0,
            dispatch_policy: DispatchReportPolicy::from_seed(seed),
            prefix,
            pack: PhysicalLexiconPack::Original,
        }
    }

    pub fn sql(&self, template: &str) -> String {
        if self.pack == PhysicalLexiconPack::Original {
            return template.replace('$', self.prefix);
        }
        let mut parts = template.split('$');
        let mut sql = String::from(parts.next().unwrap_or_default());
        for part in parts {
            let end = part.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(part.len());
            sql.push_str(&self.name(&part[..end]));
            sql.push_str(&part[end..]);
        }
        sql
    }
    pub fn name(&self, suffix: &str) -> String {
        let names = match self.projection {
            DbProjectionOp::Dispatch { .. } => dispatch::identifiers(suffix),
            DbProjectionOp::Receiving { .. } => receiving::identifiers(suffix),
            _ => unreachable!("tracer projection"),
        };
        let original = format!("{}{suffix}", self.prefix);
        // Public event codes and case labels are data shared by all four schema vocabularies.
        match names {
            Some([training, held_out]) => self.pack.select(original.as_str(), training, held_out).to_owned(),
            None => original,
        }
    }
    pub fn peer(&self) -> u32 {
        self.peer_site
    }
    pub fn receipt_a(&self) -> u32 {
        self.tag * 10
    }
    pub fn receipt_b(&self) -> u32 {
        self.receipt_a() + 1
    }
    pub fn movement(&self) -> u32 {
        self.receipt_a() + 9
    }
    pub fn realized_upper(&self) -> bool {
        self.hidden_upper
    }

    pub fn ddl(&self) -> String {
        match self.projection {
            DbProjectionOp::Dispatch { .. } => dispatch::ddl(self),
            DbProjectionOp::Receiving { .. } => receiving::ddl(self),
            _ => unreachable!(),
        }
    }

    pub fn seed(&self) -> String {
        match self.projection {
            DbProjectionOp::Dispatch { .. } => {
                dispatch::seed(self, self.dispatch_completion(self.realized_upper()))
            }
            DbProjectionOp::Receiving { .. } => {
                receiving::seed(self, self.receipt_completion(self.realized_upper()))
            }
            _ => unreachable!(),
        }
    }

    /// Admissible completions of the Boolean target. A complete append-only frontier excludes
    /// every unobserved miss in the shift; a visible miss establishes existence immediately.
    pub(crate) fn partial_cutoff(&self) -> i64 {
        if self.disturbances.lagging_frontier { 80 } else { 100 }
    }
    pub(crate) fn partial_cutoff_clock(&self) -> &'static str {
        if self.disturbances.lagging_frontier { "01:20" } else { "01:40" }
    }
    pub fn dispatch_completion(&self, upper: bool) -> DispatchHistory {
        let DbProjectionOp::Dispatch {
            frontier,
            observed_miss,
        } = self.projection
        else {
            unreachable!()
        };
        DispatchHistory {
            observed_miss,
            late_miss: (frontier == DispatchFrontier::IngestLagging && !observed_miss && upper)
                .then_some(DispatchEvent {
                    valid_minute: 240,
                    recorded_minute: 410,
                }),
        }
    }

    pub fn receipt_completion(&self, upper: bool) -> ReceiptHistory {
        let DbProjectionOp::Receiving { evidence } = self.projection else {
            unreachable!()
        };
        let target_posted = match evidence {
            ReceiptEvidence::LinkedPosted => true,
            ReceiptEvidence::LinkedMissing => false,
            ReceiptEvidence::UnlinkedMovement | ReceiptEvidence::OffDatabase => upper,
        };
        ReceiptHistory {
            receipt: if target_posted {
                self.receipt_a()
            } else {
                self.receipt_b()
            },
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DispatchEvent {
    pub valid_minute: u16,
    pub recorded_minute: u16,
}
#[derive(Clone, Copy)]
pub(crate) struct DispatchHistory {
    pub observed_miss: bool,
    pub late_miss: Option<DispatchEvent>,
}
impl DispatchHistory {
    pub fn any_miss(self) -> bool {
        self.observed_miss || self.late_miss.is_some_and(|e| e.valid_minute < 360)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct ReceiptHistory {
    pub receipt: u32,
}

pub(crate) fn ddl_sql(world: &OperationalSqlWorld) -> String {
    Tracer::from_world(world).ddl()
}
pub(crate) fn seed_sql(world: &OperationalSqlWorld) -> String {
    Tracer::from_world(world).seed()
}

pub(crate) fn domain_slug(world: &OperationalSqlWorld) -> String {
    let t = Tracer::from_world(world);
    let kind = match t.projection {
        DbProjectionOp::Dispatch { .. } => "hub",
        DbProjectionOp::Receiving { .. } if world.uses_business_names() => {
            return t.name(&format!("bay_{}_pallet_{}", t.site, t.tag));
        }
        DbProjectionOp::Receiving { .. } => "bay",
        _ => unreachable!(),
    };
    t.name(&format!("{kind}_{}", t.tag))
}
