use super::{MagnitudeProfile, QuantitativeError, QuantitativeSeed, QuantitativeTwinFamily};
use crate::category::{
    compute_held_constant_digest, ChoiceTape, LatentRootId, ReductionTwinKind, RenderedTwinPrompts,
    TwinMorphism, TwinPair,
};

impl QuantitativeSeed {
    pub fn twin(
        &self,
        family: QuantitativeTwinFamily,
    ) -> Result<(TwinPair, RenderedTwinPrompts), QuantitativeError> {
        let mut left = self.clone();
        let mut right = self.clone();
        *left.intervention_mut(family) = false;
        *right.intervention_mut(family) = true;
        let (lw, lp) = left.instantiate()?;
        let (rw, rp) = right.instantiate()?;
        let morphism = TwinMorphism::Reduction(ReductionTwinKind::Quantitative {
            family,
            source: left.clone(),
        });
        let pair = TwinPair {
            pair_id: format!("{}/to/{:?}", lp.spec_id, family),
            root_id: self.root.clone(),
            stratum_key: format!(
                "quantitative/{:?}/{:?}/{:?}/{:?}/{:?}/{:?}",
                left.domain, left.language, left.framing, left.skin, left.dag, family
            ),
            action_assignment_reversed: false,
            held_constant_digest: compute_held_constant_digest(&lw, &rw, &morphism),
            left: lw,
            right: rw,
            left_tape: left.to_tape()?,
            right_tape: right.to_tape()?,
            morphism,
        };
        let rendered = RenderedTwinPrompts {
            pair_id: pair.pair_id.clone(),
            renderer_id: super::QUANTITATIVE_RENDERER_ID.to_owned(),
            left: lp,
            right: rp,
        };
        Ok((pair, rendered))
    }
}

/// Family order is balanced at each group of four steps. The root seed selects the
/// authorized domain, DAG, language, framing, and nuisance axes independently.
pub fn generate_quantitative_twin(
    root: LatentRootId,
    step: usize,
    band: MagnitudeProfile,
) -> Result<(TwinPair, RenderedTwinPrompts), QuantitativeError> {
    let mut seed = QuantitativeSeed::draw(&mut ChoiceTape::new(root))?;
    match band {
        MagnitudeProfile::Standard => seed.extreme = false,
        MagnitudeProfile::GsmHard => seed.extreme = true,
        MagnitudeProfile::Mixed => {}
    }
    seed.twin(QuantitativeTwinFamily::ALL[step % QuantitativeTwinFamily::ALL.len()])
}

pub(crate) fn rebuild_pair(
    pair: &TwinPair,
) -> Result<(TwinPair, RenderedTwinPrompts), QuantitativeError> {
    let TwinMorphism::Reduction(ReductionTwinKind::Quantitative { family, .. }) = pair.morphism
    else {
        return Err(QuantitativeError::Invalid("expected quantitative morphism"));
    };
    let seed = QuantitativeSeed::from_tape(&pair.left_tape)?;
    let (rebuilt, prompts) = seed.twin(family)?;
    if rebuilt.left_tape != pair.left_tape
        || rebuilt.right_tape != pair.right_tape
        || rebuilt.morphism != pair.morphism
    {
        return Err(QuantitativeError::Invalid(
            "endpoints do not match the declared intervention",
        ));
    }
    Ok((rebuilt, prompts))
}

pub fn replay_quantitative_twin(pair: &TwinPair) -> Result<RenderedTwinPrompts, QuantitativeError> {
    let (rebuilt, rendered) = rebuild_pair(pair)?;
    let expected = if pair.action_assignment_reversed {
        rebuilt.reverse_action_assignment()
    } else {
        rebuilt
    };
    if &expected != pair {
        return Err(QuantitativeError::Invalid(
            "persisted evidence disagrees with seed replay",
        ));
    }
    Ok(rendered)
}
