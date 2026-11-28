//! `ChoiceTape`-driven minimal-diff `Hamming-1` word-problem twins (`FramingFlip`,
//! `MultilingualFlip`, `MagnitudePanic`, and `RedHerringDistractor`) with `0 ms` CPU replay.

use std::collections::BTreeMap;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::slots::choose_distinct_in_range;
use super::{
    draw_slot_values_for_shape, instantiate_word_problem_with_shell, InstantiatedWordProblem,
    WordProblemDagShape, WordProblemFraming, WordProblemMagnitudeBand, WordProblemShellBank,
    WordShellError, WordShellLanguage, WordShellMagnitudeProfile,
};
use crate::category::morphism::{
    compute_held_constant_digest, ReductionTwinKind, TwinMorphism, TwinPair,
};
use crate::category::reduction::{ShotRegime, SurfaceSkin};
use crate::category::tape::{
    CategoryDomainKind, CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage,
};
use crate::category::world::{CategoryWorldSpec, RationalValue, RenderedTwinPrompts};

/// Four counterfactual `Hamming-1` twin recipes over the parameterized `Luna` shell bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordShellTwinRecipe {
    FramingFlip,
    MultilingualFlip,
    MagnitudePanic,
    RedHerringDistractor,
}

impl WordShellTwinRecipe {
    pub const ALL: [Self; 4] = [
        Self::FramingFlip,
        Self::MultilingualFlip,
        Self::MagnitudePanic,
        Self::RedHerringDistractor,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::FramingFlip => "framing_flip",
            Self::MultilingualFlip => "multilingual_flip",
            Self::MagnitudePanic => "magnitude_panic",
            Self::RedHerringDistractor => "red_herring_distractor",
        }
    }

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::FramingFlip => 0,
            Self::MultilingualFlip => 1,
            Self::MagnitudePanic => 2,
            Self::RedHerringDistractor => 3,
        }
    }
}

/// Exact `Hamming-1` witness recording what varied across `(left, right)` while holding all other
/// algebraic/semantic axes invariant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "twin_kind", rename_all = "snake_case")]
pub enum WordShellTwinKind {
    FramingFlip {
        dag_shape: WordProblemDagShape,
        left_framing: WordProblemFraming,
        right_framing: WordProblemFraming,
        shared_expected_answer: i64,
    },
    MultilingualFlip {
        dag_shape: WordProblemDagShape,
        left_language: WordShellLanguage,
        right_language: WordShellLanguage,
        shared_expected_answer: i64,
    },
    MagnitudePanic {
        shared_shell_id: String,
        dag_shape: WordProblemDagShape,
        benign_band: WordProblemMagnitudeBand,
        panic_band: WordProblemMagnitudeBand,
        benign_answer: i64,
        panic_answer: i64,
    },
    RedHerringDistractor {
        dag_shape: WordProblemDagShape,
        language: WordShellLanguage,
        clean_shell_id: String,
        noisy_shell_id: String,
        distractor_u: i64,
        shared_expected_answer: i64,
    },
}

/// Paired `Hamming-1` word-problem twin with synchronized `ChoiceTape`s and prompt-free
/// `ReductionWorldSpec`s on both arms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordShellTwinPair {
    pub pair_id: String,
    pub root_id: LatentRootId,
    pub recipe: WordShellTwinRecipe,
    pub kind: WordShellTwinKind,
    pub left: InstantiatedWordProblem,
    pub right: InstantiatedWordProblem,
    pub left_tape: ChoiceTape,
    pub right_tape: ChoiceTape,
}

impl WordShellTwinPair {
    /// Deterministically replay this `WordShellTwinPair` from `(self.left_tape, self.right_tape)`.
    pub fn replay_from_tapes(&self) -> Result<Self, WordShellError> {
        let lt = self.left_tape.reset_for_replay();
        generate_word_shell_twin_from_tapes(lt, Some(&self.right_tape.forced_overrides))
    }

    /// Return the paired [`RenderedTwinPrompts`] for downstream worker evaluation.
    #[must_use]
    pub fn rendered_prompts(&self) -> RenderedTwinPrompts {
        RenderedTwinPrompts {
            pair_id: self.pair_id.clone(),
            renderer_id: super::LUNA_WORD_SHELL_RENDERER_ID.to_owned(),
            left: self.left.rendered_prompt.clone(),
            right: self.right.rendered_prompt.clone(),
        }
    }

    /// Lower this `WordShellTwinPair` into a prompt-free [`TwinPair`] (`CategoryDomainKind::Reduction`)
    /// preserving `left_tape` / `right_tape` (`replay_from_tapes` identity) and `StandardCategoryGrader`
    /// exact rational verification.
    #[must_use]
    pub fn to_category_twin_pair(&self) -> TwinPair {
        let left = CategoryWorldSpec::Reduction(Box::new(self.left.world_spec.clone()));
        let right = CategoryWorldSpec::Reduction(Box::new(self.right.world_spec.clone()));
        let morphism = match &self.kind {
            WordShellTwinKind::MagnitudePanic {
                benign_answer,
                panic_answer,
                ..
            } => TwinMorphism::Reduction(ReductionTwinKind::ScaleMorphismTwin {
                factor: RationalValue::from_int(1),
                degree_exp: 1,
                unscaled_value: RationalValue::from_int(*benign_answer),
                scaled_value: RationalValue::from_int(*panic_answer),
            }),
            WordShellTwinKind::FramingFlip { .. }
            | WordShellTwinKind::MultilingualFlip { .. }
            | WordShellTwinKind::RedHerringDistractor { .. } => {
                TwinMorphism::Reduction(ReductionTwinKind::SkinOrShotFlip {
                    left_skin: self.left.world_spec.skin,
                    right_skin: self.right.world_spec.skin,
                    left_shots: ShotRegime::ZeroShot,
                    right_shots: ShotRegime::ZeroShot,
                })
            }
        };
        let held_constant_digest = compute_held_constant_digest(&left, &right, &morphism);
        let stratum_key = format!(
            "luna_word_shells/{}/{}/{}/{}",
            self.recipe.slug(),
            self.left.language.iso_code(),
            self.left.dag_shape.slug(),
            self.right.magnitude_band.digit_count()
        );
        TwinPair {
            pair_id: self.pair_id.clone(),
            root_id: self.root_id.clone(),
            stratum_key,
            action_assignment_reversed: false,
            left,
            right,
            left_tape: self.left_tape.clone(),
            right_tape: self.right_tape.clone(),
            morphism,
            held_constant_digest,
        }
    }
}

fn fork_right_tape(
    left_tape: &ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> ChoiceTape {
    let mut right = left_tape.clone();
    if let Some(ro) = right_overrides {
        for (k, v) in ro {
            right.forced_overrides.insert(k.clone(), *v);
        }
    }
    right
}

/// Generate a `WordShellTwinPair` from `left_tape` (and optional `right_overrides`).
pub fn generate_word_shell_twin_from_tapes(
    mut left_tape: ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> Result<WordShellTwinPair, WordShellError> {
    let root_id = left_tape.root_id.clone();
    let partition = root_id.partition;
    if !partition.permits_primary_fit_or_dev_render() {
        return Err(WordShellError::ForbiddenPartition { partition });
    }
    let bank = WordProblemShellBank::embedded();

    let recipe_idx = left_tape.choose_index(
        ShrinkStage::FixedSemantic,
        "word_twin/recipe",
        WordShellTwinRecipe::ALL.len() as u64,
    );
    let recipe = WordShellTwinRecipe::ALL[recipe_idx];
    let dag_idx = left_tape.choose_index(
        ShrinkStage::FixedSemantic,
        "word_twin/dag_shape",
        WordProblemDagShape::ALL.len() as u64,
    );
    let dag_shape = WordProblemDagShape::ALL[dag_idx];

    match recipe {
        WordShellTwinRecipe::FramingFlip => {
            let band_idx = left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/band",
                WordProblemMagnitudeBand::ALL.len() as u64,
            );
            let band = WordProblemMagnitudeBand::ALL[band_idx];
            let active_bank = WordProblemShellBank::for_magnitude_band(band);

            let f_left_idx = left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "word_twin/framing_left",
                WordProblemFraming::CLEAN_FRAMINGS.len() as u64,
            );
            let f_right_off = left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "word_twin/framing_right_offset",
                (WordProblemFraming::CLEAN_FRAMINGS.len() - 1) as u64,
            );
            let f_left = WordProblemFraming::CLEAN_FRAMINGS[f_left_idx];
            let f_right = WordProblemFraming::CLEAN_FRAMINGS
                [(f_left_idx + 1 + f_right_off) % WordProblemFraming::CLEAN_FRAMINGS.len()];

            let left_pool = active_bank.shells_matching(
                partition,
                None,
                Some(f_left),
                Some(dag_shape),
                Some(false),
            )?;
            let right_pool = active_bank.shells_matching(
                partition,
                None,
                Some(f_right),
                Some(dag_shape),
                Some(false),
            )?;

            let l_pick = left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/left_shell_pick",
                left_pool.len() as u64,
            );
            let left_shell = left_pool[l_pick];

            // Prefer same-language right shell when available so ONLY framing flips!
            let same_lang_right: Vec<_> = right_pool
                .iter()
                .copied()
                .filter(|s| s.language == left_shell.language)
                .collect();
            let eff_right_pool = if same_lang_right.is_empty() {
                right_pool
            } else {
                same_lang_right
            };
            let r_pick = left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/right_shell_pick",
                eff_right_pool.len() as u64,
            );
            let right_shell = eff_right_pool[r_pick];

            let slots =
                draw_slot_values_for_shape(&mut left_tape, dag_shape, band, false, "word_twin/slots");
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);

            let mut left = instantiate_word_problem_with_shell(
                root_id.clone(),
                left_shell,
                band,
                slots,
                SurfaceSkin::DirectValueFreeform,
                &mut left_tape,
            )?;
            let mut right = instantiate_word_problem_with_shell(
                root_id.clone(),
                right_shell,
                band,
                slots,
                SurfaceSkin::DirectValueFreeform,
                &mut right_tape,
            )?;
            left.world_spec.spec_id.push_str("_framing_left");
            left.rendered_prompt.spec_id = left.world_spec.spec_id.clone();
            right.world_spec.spec_id.push_str("_framing_right");
            right.rendered_prompt.spec_id = right.world_spec.spec_id.clone();

            let shared_expected_answer = left.expected_answer;
            debug_assert_eq!(left.expected_answer, right.expected_answer);
            Ok(WordShellTwinPair {
                pair_id: format!(
                    "word_twin_{}_{:016x}_{}_framing_flip",
                    partition.as_str(),
                    root_id.root_seed,
                    root_id.root_index
                ),
                root_id,
                recipe,
                kind: WordShellTwinKind::FramingFlip {
                    dag_shape,
                    left_framing: f_left,
                    right_framing: f_right,
                    shared_expected_answer,
                },
                left,
                right,
                left_tape,
                right_tape,
            })
        }
        WordShellTwinRecipe::MultilingualFlip => {
            let band = WordProblemMagnitudeBand::ALL[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/band",
                WordProblemMagnitudeBand::ALL.len() as u64,
            )];
            let active_bank = WordProblemShellBank::for_magnitude_band(band);

            let l_idx = left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "word_twin/lang_left",
                WordShellLanguage::ALL.len() as u64,
            );
            let r_off = left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "word_twin/lang_right_offset",
                (WordShellLanguage::ALL.len() - 1) as u64,
            );
            let lang_left = WordShellLanguage::ALL[l_idx];
            let lang_right =
                WordShellLanguage::ALL[(l_idx + 1 + r_off) % WordShellLanguage::ALL.len()];

            let left_pool = active_bank.shells_matching(
                partition,
                Some(lang_left),
                None,
                Some(dag_shape),
                Some(false),
            )?;
            let right_pool = active_bank.shells_matching(
                partition,
                Some(lang_right),
                None,
                Some(dag_shape),
                Some(false),
            )?;

            let left_shell = left_pool[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/left_shell_pick",
                left_pool.len() as u64,
            )];
            let same_framing_right: Vec<_> = right_pool
                .iter()
                .copied()
                .filter(|s| s.framing == left_shell.framing)
                .collect();
            let eff_right_pool = if same_framing_right.is_empty() {
                right_pool
            } else {
                same_framing_right
            };
            let right_shell = eff_right_pool[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/right_shell_pick",
                eff_right_pool.len() as u64,
            )];

            let slots =
                draw_slot_values_for_shape(&mut left_tape, dag_shape, band, false, "word_twin/slots");
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);

            let mut left = instantiate_word_problem_with_shell(
                root_id.clone(),
                left_shell,
                band,
                slots,
                SurfaceSkin::DirectValueFreeform,
                &mut left_tape,
            )?;
            let mut right = instantiate_word_problem_with_shell(
                root_id.clone(),
                right_shell,
                band,
                slots,
                SurfaceSkin::DirectValueFreeform,
                &mut right_tape,
            )?;
            left.world_spec.spec_id.push_str("_lang_left");
            left.rendered_prompt.spec_id = left.world_spec.spec_id.clone();
            right.world_spec.spec_id.push_str("_lang_right");
            right.rendered_prompt.spec_id = right.world_spec.spec_id.clone();

            let shared_expected_answer = left.expected_answer;
            debug_assert_eq!(left.expected_answer, right.expected_answer);
            Ok(WordShellTwinPair {
                pair_id: format!(
                    "word_twin_{}_{:016x}_{}_multilingual_flip",
                    partition.as_str(),
                    root_id.root_seed,
                    root_id.root_index
                ),
                root_id,
                recipe,
                kind: WordShellTwinKind::MultilingualFlip {
                    dag_shape,
                    left_language: lang_left,
                    right_language: lang_right,
                    shared_expected_answer,
                },
                left,
                right,
                left_tape,
                right_tape,
            })
        }
        WordShellTwinRecipe::MagnitudePanic => {
            let pool = bank.shells_matching(partition, None, None, Some(dag_shape), None)?;
            let shell = pool[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/shared_shell_pick",
                pool.len() as u64,
            )];
            let benign_band = WordProblemMagnitudeBand::GSM8K_SMALL[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/benign_band",
                WordProblemMagnitudeBand::GSM8K_SMALL.len() as u64,
            )];
            let panic_band = WordProblemMagnitudeBand::GSM_HARD_LARGE[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/panic_band",
                WordProblemMagnitudeBand::GSM_HARD_LARGE.len() as u64,
            )];

            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let left_slots = draw_slot_values_for_shape(
                &mut left_tape,
                dag_shape,
                benign_band,
                shell.has_distractor,
                "word_twin/benign_slots",
            );
            let right_slots = draw_slot_values_for_shape(
                &mut right_tape,
                dag_shape,
                panic_band,
                shell.has_distractor,
                "word_twin/panic_slots",
            );

            let mut left = instantiate_word_problem_with_shell(
                root_id.clone(),
                shell,
                benign_band,
                left_slots,
                SurfaceSkin::DirectValueFreeform,
                &mut left_tape,
            )?;
            let mut right = instantiate_word_problem_with_shell(
                root_id.clone(),
                shell,
                panic_band,
                right_slots,
                SurfaceSkin::DirectValueFreeform,
                &mut right_tape,
            )?;
            left.world_spec.spec_id.push_str("_gsm8k_small");
            left.rendered_prompt.spec_id = left.world_spec.spec_id.clone();
            right.world_spec.spec_id.push_str("_gsm_hard_large");
            right.rendered_prompt.spec_id = right.world_spec.spec_id.clone();

            let benign_answer = left.expected_answer;
            let panic_answer = right.expected_answer;
            Ok(WordShellTwinPair {
                pair_id: format!(
                    "word_twin_{}_{:016x}_{}_magnitude_panic",
                    partition.as_str(),
                    root_id.root_seed,
                    root_id.root_index
                ),
                root_id,
                recipe,
                kind: WordShellTwinKind::MagnitudePanic {
                    shared_shell_id: shell.shell_id.clone(),
                    dag_shape,
                    benign_band,
                    panic_band,
                    benign_answer,
                    panic_answer,
                },
                left,
                right,
                left_tape,
                right_tape,
            })
        }
        WordShellTwinRecipe::RedHerringDistractor => {
            let band = WordProblemMagnitudeBand::ALL[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/band",
                WordProblemMagnitudeBand::ALL.len() as u64,
            )];
            let active_bank = WordProblemShellBank::for_magnitude_band(band);

            let noisy_pool = active_bank.shells_matching(
                partition,
                None,
                Some(WordProblemFraming::NoisyNarrativeRedHerring),
                Some(dag_shape),
                Some(true),
            )?;
            let noisy_shell = noisy_pool[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/noisy_shell_pick",
                noisy_pool.len() as u64,
            )];
            // Every `(partition, language, dag_shape)` cell is guaranteed >= 1 clean shell!
            let clean_pool = active_bank.shells_matching(
                partition,
                Some(noisy_shell.language),
                None,
                Some(dag_shape),
                Some(false),
            )?;
            let clean_shell = clean_pool[left_tape.choose_index(
                ShrinkStage::Leaf,
                "word_twin/clean_shell_pick",
                clean_pool.len() as u64,
            )];

            let clean_slots = draw_slot_values_for_shape(
                &mut left_tape,
                dag_shape,
                band,
                false,
                "word_twin/core_slots",
            );
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let (u_lo, u_hi) = band.inclusive_bounds();
            let ans = dag_shape
                .evaluate_exact(clean_slots.a, clean_slots.b, clean_slots.c, clean_slots.d)
                .unwrap_or(0);
            let mut u_forbidden = vec![clean_slots.a, clean_slots.b, clean_slots.c, ans];
            if let Some(dv) = clean_slots.d {
                u_forbidden.push(dv);
            }
            let distractor_u = choose_distinct_in_range(
                &mut right_tape,
                "word_twin/distractor_u",
                u_lo,
                u_hi,
                &u_forbidden,
            );
            let mut noisy_slots = clean_slots;
            noisy_slots.u_distractor = Some(distractor_u);

            let mut left = instantiate_word_problem_with_shell(
                root_id.clone(),
                clean_shell,
                band,
                clean_slots,
                SurfaceSkin::DirectValueFreeform,
                &mut left_tape,
            )?;
            let mut right = instantiate_word_problem_with_shell(
                root_id.clone(),
                noisy_shell,
                band,
                noisy_slots,
                SurfaceSkin::DirectValueFreeform,
                &mut right_tape,
            )?;
            left.world_spec.spec_id.push_str("_clean_no_herring");
            left.rendered_prompt.spec_id = left.world_spec.spec_id.clone();
            right.world_spec.spec_id.push_str("_noisy_red_herring");
            right.rendered_prompt.spec_id = right.world_spec.spec_id.clone();

            let shared_expected_answer = left.expected_answer;
            debug_assert_eq!(left.expected_answer, right.expected_answer);
            Ok(WordShellTwinPair {
                pair_id: format!(
                    "word_twin_{}_{:016x}_{}_red_herring",
                    partition.as_str(),
                    root_id.root_seed,
                    root_id.root_index
                ),
                root_id,
                recipe,
                kind: WordShellTwinKind::RedHerringDistractor {
                    dag_shape,
                    language: noisy_shell.language,
                    clean_shell_id: clean_shell.shell_id.clone(),
                    noisy_shell_id: noisy_shell.shell_id.clone(),
                    distractor_u,
                    shared_expected_answer,
                },
                left,
                right,
                left_tape,
                right_tape,
            })
        }
    }
}

/// Generate a `WordShellTwinPair` for an explicit `root_id` and `recipe`.
pub fn generate_word_shell_twin_pair(
    root_id: LatentRootId,
    recipe: WordShellTwinRecipe,
) -> Result<WordShellTwinPair, WordShellError> {
    let mut tape = ChoiceTape::new(root_id);
    tape.forced_overrides
        .insert("word_twin/recipe".to_owned(), recipe.index() as i64);
    generate_word_shell_twin_from_tapes(tape, None)
}

/// Generate a `WordShellTwinPair` stepped deterministically across `profile` (`standard` = `1..2`
/// digit `GSM8K`, `gsm-hard` = `5..7` digit `GSM-Hard`, `mixed` = all `4` recipes across `1..7` digits).
pub fn generate_word_shell_twin_in_profile(
    root_id: LatentRootId,
    step: usize,
    profile: WordShellMagnitudeProfile,
) -> Result<WordShellTwinPair, WordShellError> {
    const BAND_UNIFORM_RECIPES: [WordShellTwinRecipe; 3] = [
        WordShellTwinRecipe::FramingFlip,
        WordShellTwinRecipe::MultilingualFlip,
        WordShellTwinRecipe::RedHerringDistractor,
    ];
    let seed_mix = (root_id.mix_root_entropy() as usize).wrapping_add(step / 3);
    let mut tape = ChoiceTape::new(root_id);
    match profile {
        WordShellMagnitudeProfile::Standard => {
            let recipe = BAND_UNIFORM_RECIPES[step % BAND_UNIFORM_RECIPES.len()];
            let band_idx = seed_mix % 2; // 0 = Gsm8kOneDigit, 1 = Gsm8kTwoDigit
            tape.forced_overrides
                .insert("word_twin/recipe".to_owned(), recipe.index() as i64);
            tape.forced_overrides
                .insert("word_twin/band".to_owned(), band_idx as i64);
        }
        WordShellMagnitudeProfile::GsmHard => {
            let recipe = BAND_UNIFORM_RECIPES[step % BAND_UNIFORM_RECIPES.len()];
            let band_idx = 4 + (seed_mix % 3); // 4..=6 = GsmHard{Five,Six,Seven}Digit
            tape.forced_overrides
                .insert("word_twin/recipe".to_owned(), recipe.index() as i64);
            tape.forced_overrides
                .insert("word_twin/band".to_owned(), band_idx as i64);
        }
        WordShellMagnitudeProfile::Mixed => {
            let recipe = WordShellTwinRecipe::ALL[step % WordShellTwinRecipe::ALL.len()];
            tape.forced_overrides
                .insert("word_twin/recipe".to_owned(), recipe.index() as i64);
        }
    }
    generate_word_shell_twin_from_tapes(tape, None)
}

/// `proptest` strategy spanning all `4` `Hamming-1` `WordShellTwinRecipe`s (`FramingFlip`,
/// `MultilingualFlip`, `MagnitudePanic`, `RedHerringDistractor`) in `0 ms` on CPU.
pub fn arb_word_shell_twin_pair(
    partition: CategoryPartition,
) -> impl Strategy<Value = WordShellTwinPair> {
    assert!(
        partition.permits_primary_fit_or_dev_render(),
        "arb_word_shell_twin_pair requires CalibrationFit or InternalDev"
    );
    (
        any::<u64>(),
        0u64..100_000u64,
        0usize..WordShellTwinRecipe::ALL.len(),
    )
        .prop_map(move |(seed, idx, r_idx)| {
            let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
            generate_word_shell_twin_pair(root_id, WordShellTwinRecipe::ALL[r_idx])
                .expect("valid CalibrationFit/InternalDev WordShellTwinPair")
        })
}
