use super::*;
pub use portia_core::language::ScenarioLanguage;
use serde::{Deserialize, Serialize};
use std::fmt;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RustDomain {
    BgpNoc,
    AlpineLevain,
    OrbitalConstellation,
    SolarisVault,
}

impl RustDomain {
    pub const ALL: [RustDomain; 4] = [
        RustDomain::BgpNoc,
        RustDomain::AlpineLevain,
        RustDomain::OrbitalConstellation,
        RustDomain::SolarisVault,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            RustDomain::BgpNoc => "bgp_noc",
            RustDomain::AlpineLevain => "alpine_levain",
            RustDomain::OrbitalConstellation => "orbital_constellation",
            RustDomain::SolarisVault => "solaris_vault",
        }
    }

    pub const fn primary_rust_module(self) -> &'static str {
        match self {
            RustDomain::BgpNoc => "bgp_route_dampener",
            RustDomain::AlpineLevain => "levain_kinetics_solver",
            RustDomain::OrbitalConstellation => "orbital_delta_v_planner",
            RustDomain::SolarisVault => "solaris_seal_verifier",
        }
    }

    pub const fn primary_rust_trait(self) -> &'static str {
        match self {
            RustDomain::BgpNoc => "RouteDampeningEnvelope",
            RustDomain::AlpineLevain => "FermentationSchedule",
            RustDomain::OrbitalConstellation => "BurnTrajectoryEnvelope",
            RustDomain::SolarisVault => "CryoSealIntegrity",
        }
    }

    pub const fn approved_ecosystem_crate(self) -> (&'static str, &'static str) {
        match self {
            RustDomain::BgpNoc => (
                "ipnet",
                "CIDR prefix parsing and longest-prefix aggregation without hand-rolled bitmasks",
            ),
            RustDomain::AlpineLevain => (
                "clarabel",
                "quadratic interior-point solver for hydration-temperature schedule constraints",
            ),
            RustDomain::OrbitalConstellation => (
                "nalgebra",
                "rigid-body state-vector and quaternion orbital frame transformations",
            ),
            RustDomain::SolarisVault => (
                "tree-sitter",
                "incremental AST parsing of vault access-manifest definitions",
            ),
        }
    }
}
impl fmt::Display for RustDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RustFixture {
    pub language: ScenarioLanguage,
    pub domain: RustDomain,
    pub hole_count: usize,
    pub seed: u64,
}
impl RustFixture {
    pub const fn new(
        language: ScenarioLanguage,
        domain: RustDomain,
        hole_count: usize,
        seed: u64,
    ) -> Self {
        Self {
            language,
            domain,
            hole_count,
            seed,
        }
    }
    /// Deterministic builder for a `RustAstHylo` specification (`AST-valid from Token 0`,
    /// $2 \times 2$ Cartridge Matrix, `N` `todo!("...")` typed holes, and `Vec<DialogicCodingAffordance>`).
    pub fn build_cleanroom_rust_hylo_spec(&self) -> CleanroomRustHyloSpec {
        let module_name = self.domain.primary_rust_module().to_string();
        let trait_name = self.domain.primary_rust_trait().to_string();
        let state_struct_name = format!("{}State", trait_name);
        let hole_count = self.hole_count.clamp(3, 16);

        let mut todo_holes = Vec::with_capacity(hole_count);
        let mut trait_methods = Vec::with_capacity(hole_count);
        let mut impl_methods = Vec::with_capacity(hole_count);
        let mut hole_names = Vec::with_capacity(hole_count);
        let mut test_assertions = Vec::with_capacity(hole_count);

        for idx in 0..hole_count {
            let fn_name = format!("{}_step_{:02}", self.domain.slug(), idx + 1);
            let signature = format!(
                "fn {}(&self, input_metric: u64, guard_clause: u32) -> Result<VerifiedDomainOutput, &'static str>",
                fn_name
            );
            let todo_stub = format!("todo!(\"{}::{}\")", module_name, fn_name);
            let invariant_contract = format!(
                "[{}] Enforce conservation clause #{} over `{}`",
                self.language.iso_code(),
                idx + 1,
                fn_name
            );
            trait_methods.push(format!("    {};", signature));
            impl_methods.push(format!(
                "    {} {{\n        {}\n    }}",
                signature, todo_stub
            ));
            test_assertions.push(format!(
                "        assert_eq!(state.{}(100, 10).map(|v| v.metric()), Ok(90 + {}u64));\n\
                 \x20       assert_eq!(state.{}(5, 20).map(|v| v.metric()), Ok({}u64));",
                fn_name, idx, fn_name, idx
            ));
            hole_names.push(fn_name.clone());
            todo_holes.push(RustTodoHoleSpec {
                hole_index: idx,
                fn_name,
                signature,
                todo_stub_literal: todo_stub,
                invariant_contract,
            });
        }

        let ast_valid_token_zero_skeleton = format!(
            "// AST-valid-from-token-0 skeleton ({} / {})\n\
             {}\n\n\
             pub struct {} {{\n\
             \x20   pub seed: u64,\n\
             \x20   pub predicate_arity: usize,\n\
             }}\n\n\
             pub trait {} {{\n\
             {}\n\
             }}\n\n\
             impl {} for {} {{\n\
             {}\n\
             }}\n\n\
             #[cfg(test)]\n\
             mod tests {{\n\
             \x20   use super::*;\n\n\
             \x20   #[test]\n\
             \x20   fn verify_cleanroom_holes_and_clarified_invariants() {{\n\
             \x20       let state = {} {{ seed: {}, predicate_arity: {} }};\n\
             {}\n\
             \x20   }}\n\
             }}\n",
            self.domain.slug(),
            self.language.iso_code(),
            render_sealed_witness_and_approved_crate_block(),
            state_struct_name,
            trait_name,
            trait_methods.join("\n"),
            trait_name,
            state_struct_name,
            impl_methods.join("\n\n"),
            state_struct_name,
            self.seed,
            hole_count,
            test_assertions.join("\n")
        );

        let (crate_name, crate_purpose) = self.domain.approved_ecosystem_crate();
        let dialogic_affordances = vec![
            DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                ambiguous_aspect: format!(
                    "{} boundary rounding & saturating underflow invariant (seed={})",
                    self.domain.slug(),
                    self.seed & 0xFFFF
                ),
                user_clarification: format!(
                    "{} Use saturating floor at 0 and reject negative drift with Err(\"underflow\").",
                    self.language.localized_task_preamble()
                ),
            },
            DialogicCodingAffordance::RequestEcosystemCrate {
                crate_name: crate_name.to_string(),
                purpose: crate_purpose.to_string(),
                approved: true,
            },
            DialogicCodingAffordance::ReviewScaffoldBeforeFanout {
                todo_hole_names: hole_names,
            },
        ];

        let pipeline_schedule = vec![
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::ForkFanout { hole_count },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::OctoMerge {
                merged_hole_count: hole_count,
            },
        ];

        CleanroomRustHyloSpec {
            coordinate: *self,
            module_name,
            trait_name,
            state_struct_name,
            ast_valid_token_zero_skeleton,
            todo_holes,
            pipeline_schedule,
            dialogic_affordances,
            has_contrived_decoy_functions: false,
        }
    }
}

pub fn arb_rust_fixture() -> impl proptest::strategy::Strategy<Value = RustFixture> {
    use proptest::prelude::*;
    (
        arb_scenario_language(),
        arb_domain(),
        3usize..=16,
        any::<u64>(),
    )
        .prop_map(|(lang, domain, holes, seed)| RustFixture::new(lang, domain, holes, seed))
}
pub fn arb_scenario_language() -> impl proptest::strategy::Strategy<Value = ScenarioLanguage> {
    proptest::sample::select(ScenarioLanguage::ALL.to_vec())
}
pub fn arb_domain() -> impl proptest::strategy::Strategy<Value = RustDomain> {
    proptest::sample::select(RustDomain::ALL.to_vec())
}
