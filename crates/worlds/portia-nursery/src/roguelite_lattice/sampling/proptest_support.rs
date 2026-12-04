//! `proptest` `ValueTree` and `Strategy` implementations for [`RogueliteStressVector`].

use proptest::prelude::*;
use proptest::strategy::{NewTree, Strategy, ValueTree};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

use crate::roguelite_lattice::model::dimensions::{
    arb_biased_three_band_range, RogueliteDimension, NUM_ROGUELITE_DIMENSIONS,
};
use crate::roguelite_lattice::model::stress_vector::RogueliteStressVector;
use super::value_tree::{sample_biased_roguelite_stress_vector, RogueliteValueTree};

impl ValueTree for RogueliteValueTree {
    type Value = RogueliteStressVector;

    fn current(&self) -> Self::Value {
        self.current_vector()
    }

    fn simplify(&mut self) -> bool {
        self.simplify_step()
    }

    fn complicate(&mut self) -> bool {
        self.complicate_step()
    }
}

/// Strategy for [`RogueliteStressVector`] that samples each dimension with the
/// `13 : 5 : 2` (`65%` sweet spot, `25%` deep dungeon, `10%` boss floor) bias
/// and shrinks via [`RogueliteValueTree`] toward [`RogueliteStressVector::sweet_spot_baseline`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RogueliteStressStrategy;

impl Strategy for RogueliteStressStrategy {
    type Tree = RogueliteValueTree;
    type Value = RogueliteStressVector;

    fn new_tree(&self, runner: &mut TestRunner) -> NewTree<Self> {
        let raw = (
            any::<[u8; NUM_ROGUELITE_DIMENSIONS]>(),
            any::<[u64; NUM_ROGUELITE_DIMENSIONS]>(),
            any::<u64>(),
        )
            .new_tree(runner)?;
        let (tickets, offsets, mod_seed) = raw.current();
        let vec = sample_biased_roguelite_stress_vector(tickets, offsets, mod_seed);
        Ok(RogueliteValueTree::new(vec))
    }
}

/// Construct a `proptest` strategy for a single [`RogueliteDimension`] using
/// [`arb_biased_three_band_range`] (`65% / 25% / 10%`).
pub fn dimension_biased_strategy(dim: RogueliteDimension) -> BoxedStrategy<usize> {
    let spec = dim.band_spec();
    arb_biased_three_band_range(
        spec.sweet_spot.0..=spec.sweet_spot.1,
        spec.deep_dungeon.0..=spec.deep_dungeon.1,
        spec.boss_floor.0..=spec.boss_floor.1,
    )
}

/// Canonical `proptest` strategy for [`RogueliteStressVector`].
pub fn roguelite_stress_vector_strategy() -> RogueliteStressStrategy {
    RogueliteStressStrategy
}

/// Build a deterministic `ChaCha` [`TestRunner`] from a 64-bit seed so CLI benchmark sweeps and
/// `proptest!` property suites execute the exact same [`Strategy`] combinators.
#[must_use]
pub fn seeded_test_runner(seed: u64) -> TestRunner {
    let mut seed_bytes = [0u8; 32];
    for (idx, chunk) in seed_bytes.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&crate::procedural_sql::mix64(seed, 0x9E37_0000 + idx as u64).to_le_bytes());
    }
    TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(RngAlgorithm::ChaCha, &seed_bytes),
    )
}

/// Draw one value from a constructive (rejection-free) `proptest` [`Strategy`] using `runner`.
pub fn draw_strategy<S: Strategy>(runner: &mut TestRunner, strategy: S) -> S::Value {
    draw_value_tree(runner, strategy).current()
}

/// Draw a live tree, retaining its native shrink state.
pub fn draw_value_tree<S: Strategy>(runner: &mut TestRunner, strategy: S) -> S::Tree {
    strategy
        .new_tree(runner)
        .expect("constructive proptest combinator cannot reject")
}
