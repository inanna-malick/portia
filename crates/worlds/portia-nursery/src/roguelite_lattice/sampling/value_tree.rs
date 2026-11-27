//! Stateful `ValueTree` binary-search shrinker and biased seed sampler for [`RogueliteStressVector`].

use portia_core::domain::{CollisionLocus, NeedleDepthBand};

use crate::roguelite_lattice::model::dimensions::{RogueliteDimension, NUM_ROGUELITE_DIMENSIONS};
use crate::roguelite_lattice::model::stress_vector::RogueliteStressVector;

const NUM_SHRINK_AXES: usize = NUM_ROGUELITE_DIMENSIONS + 4;

const fn get_shrink_axis(v: &RogueliteStressVector, cursor: usize) -> usize {
    if cursor < NUM_ROGUELITE_DIMENSIONS {
        v.get_dimension(RogueliteDimension::ALL[cursor])
    } else {
        match cursor - NUM_ROGUELITE_DIMENSIONS {
            0 => v.deprecated_decoy_columns,
            1 => v.fk_chain_depth,
            2 => v.needle_depth_rank(),
            _ => v.collision_locus_rank(),
        }
    }
}

const fn with_shrink_axis(
    v: &RogueliteStressVector,
    cursor: usize,
    raw: usize,
) -> RogueliteStressVector {
    if cursor < NUM_ROGUELITE_DIMENSIONS {
        v.with_dimension(RogueliteDimension::ALL[cursor], raw)
    } else {
        match cursor - NUM_ROGUELITE_DIMENSIONS {
            0 => v.with_deprecated_decoy_columns(raw),
            1 => v.with_fk_chain_depth(raw),
            2 => v.with_needle_depth_rank(raw),
            _ => v.with_collision_locus_rank(raw),
        }
    }
}

const fn min_usize(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}

/// Stateful `ValueTree` shrinker for [`RogueliteStressVector`] that shrinks any failing
/// coordinate monotonically toward `baseline.min(initial)` across all 9 stress axes (`0` upward mutation!).
#[derive(Debug, Clone)]
pub struct RogueliteValueTree {
    initial: RogueliteStressVector,
    baseline: RogueliteStressVector,
    current: RogueliteStressVector,
    active_dim_cursor: usize,
    lo_bound: usize,
    hi_fail: usize,
    probing: bool,
}

impl RogueliteValueTree {
    pub const fn new(initial: RogueliteStressVector) -> Self {
        Self::with_custom_baseline(initial, RogueliteStressVector::sweet_spot_baseline())
    }

    pub const fn with_custom_baseline(
        initial: RogueliteStressVector,
        baseline: RogueliteStressVector,
    ) -> Self {
        let hi0 = initial.row_haystack_size;
        let lo0 = min_usize(baseline.row_haystack_size, hi0);
        Self {
            initial,
            baseline,
            current: initial,
            active_dim_cursor: 0,
            lo_bound: lo0,
            hi_fail: hi0,
            probing: false,
        }
    }

    pub const fn current_vector(&self) -> RogueliteStressVector {
        self.current
    }

    pub const fn initial_vector(&self) -> RogueliteStressVector {
        self.initial
    }

    /// Attempt to simplify `current` one binary-search step closer to `baseline.min(current)` along the active axis.
    pub fn simplify_step(&mut self) -> bool {
        if self.active_dim_cursor >= NUM_SHRINK_AXES {
            return false;
        }

        if self.probing {
            self.hi_fail = get_shrink_axis(&self.current, self.active_dim_cursor);
            self.probing = false;
        }

        while self.active_dim_cursor < NUM_SHRINK_AXES {
            if self.lo_bound < self.hi_fail {
                let probe = self.lo_bound + (self.hi_fail - 1 - self.lo_bound) / 2;
                self.current = with_shrink_axis(&self.current, self.active_dim_cursor, probe);
                self.probing = true;
                return true;
            }
            self.current = with_shrink_axis(&self.current, self.active_dim_cursor, self.hi_fail);
            self.active_dim_cursor += 1;
            if self.active_dim_cursor < NUM_SHRINK_AXES {
                let cur_val = get_shrink_axis(&self.current, self.active_dim_cursor);
                let base_val = get_shrink_axis(&self.baseline, self.active_dim_cursor);
                self.lo_bound = base_val.min(cur_val);
                self.hi_fail = cur_val;
                self.probing = false;
            }
        }
        false
    }

    /// Called when the previous `simplify_step()` probe passed the test (`!fails(current)`),
    /// raising `lo_bound = probe + 1` and restoring `current` to `hi_fail`.
    pub fn complicate_step(&mut self) -> bool {
        if !self.probing || self.active_dim_cursor >= NUM_SHRINK_AXES {
            return false;
        }
        let passed_probe = get_shrink_axis(&self.current, self.active_dim_cursor);
        self.lo_bound = (passed_probe + 1).min(self.hi_fail);
        self.current = with_shrink_axis(&self.current, self.active_dim_cursor, self.hi_fail);
        self.probing = false;
        true
    }
}

/// Deterministic project-from-seed constructor for [`RogueliteStressVector`] honoring the
/// `65%` (`13/20`) sweet-spot, `25%` (`5/20`) deep-dungeon, and `10%` (`2/20`) boss-floor weights.
pub fn sample_biased_roguelite_stress_vector(
    band_tickets: [u8; NUM_ROGUELITE_DIMENSIONS],
    offset_seeds: [u64; NUM_ROGUELITE_DIMENSIONS],
    modifier_seed: u64,
) -> RogueliteStressVector {
    let mut vec = RogueliteStressVector::sweet_spot_baseline();
    for i in 0..NUM_ROGUELITE_DIMENSIONS {
        let dim = RogueliteDimension::ALL[i];
        let ticket = band_tickets[i] % 20;
        let val = dim.band_spec().sample_from_ticket(ticket, offset_seeds[i]);
        vec = vec.with_dimension(dim, val);
    }

    vec.needle_depth = NeedleDepthBand::ALL[(modifier_seed as usize) % 3];
    vec.collision_locus = CollisionLocus::ALL[((modifier_seed >> 8) as usize) % 3];
    let max_decoys = (vec.column_width_arity / 4).min(25);
    vec.deprecated_decoy_columns = if max_decoys == 0 {
        0
    } else {
        ((modifier_seed >> 16) as usize) % (max_decoys + 1)
    };
    let max_fk = vec.schema_graph_topology.clamp(1, 8);
    vec.fk_chain_depth = 1 + (((modifier_seed >> 24) as usize) % max_fk);
    vec
}
